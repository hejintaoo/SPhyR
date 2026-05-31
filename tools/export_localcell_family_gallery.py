import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


FAMILY_ORDER = [
    "straight_diff",
    "width_step",
    "spacing_variation",
    "return_slot",
    "via_antipad_proxy",
    "stub_patch",
]


def _slug(text: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip()).strip("_") or "item"


def _as_float(row: Dict[str, object], key: str, default: float = float("nan")) -> float:
    try:
        value = row.get(key, default)
        if value == "":
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _score_near(value: float, target: float, tol: float) -> float:
    if not np.isfinite(value):
        return 0.0
    if tol <= 0:
        return 0.0
    return float(max(0.0, 1.0 - abs(value - target) / tol))


def _score_range(value: float, lo: float, hi: float, soft: float = 0.0) -> float:
    if not np.isfinite(value):
        return 0.0
    if lo <= value <= hi:
        return 1.0
    if soft <= 0:
        return 0.0
    if value < lo:
        return float(max(0.0, 1.0 - (lo - value) / soft))
    return float(max(0.0, 1.0 - (value - hi) / soft))


def _mean_score(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(v)]
    if not vals:
        return 0.0
    return float(np.mean(vals))


def _cst_like_cmap() -> LinearSegmentedColormap:
    colors = [
        (0.00, "#001060"),
        (0.15, "#0033cc"),
        (0.32, "#00bfff"),
        (0.50, "#00cc44"),
        (0.66, "#ffff00"),
        (0.82, "#ff7a00"),
        (1.00, "#b00000"),
    ]
    return LinearSegmentedColormap.from_list("cst_like_rainbow", colors, N=256)


def _read_manifest(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _load_metadata(sample_path: Path) -> Dict[str, object]:
    with np.load(sample_path, allow_pickle=True) as data:
        if "metadata_json" not in data:
            return {}
        raw = data["metadata_json"]
        if isinstance(raw, np.ndarray):
            raw = raw.reshape(-1)[0]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="ignore")
        try:
            return json.loads(str(raw))
        except Exception:
            return {}


def _augment_with_metadata(row: Dict[str, object], dataset_dir: Path) -> Dict[str, object]:
    out = dict(row)
    rel = str(out.get("file", "")).replace("\\", "/")
    sample_path = dataset_dir / rel
    out["_sample_path"] = str(sample_path)
    if sample_path.exists():
        meta = _load_metadata(sample_path)
        for key, value in meta.items():
            out.setdefault(key, value)
    return out


def _field_clarity_score(sample_path: Path) -> Tuple[float, Dict[str, float]]:
    with np.load(sample_path, allow_pickle=True) as data:
        ez = np.abs(data["fields"]).astype(np.float64)
        hy = np.abs(data["hy"]).astype(np.float64)

    def one_score(arr: np.ndarray, prefix: str) -> Tuple[float, Dict[str, float]]:
        values = arr[np.isfinite(arr)]
        values = values[values >= 0.0]
        if values.size == 0:
            return 0.0, {f"{prefix}_p995": 0.0, f"{prefix}_coverage": 0.0, f"{prefix}_std": 0.0}
        p995 = float(np.quantile(values, 0.995))
        if p995 <= 0.0:
            return 0.0, {f"{prefix}_p995": 0.0, f"{prefix}_coverage": 0.0, f"{prefix}_std": 0.0}
        display = np.clip(values / p995, 0.0, 1.0)
        coverage = float(np.mean(display > 0.08))
        std = float(np.std(display))
        hot_fraction = float(np.mean(display > 0.8))
        score = _mean_score(
            [
                _score_range(coverage, 0.055, 0.42, 0.08),
                _score_range(std, 0.08, 0.31, 0.06),
                _score_range(hot_fraction, 0.002, 0.075, 0.025),
            ]
        )
        return score, {
            f"{prefix}_p995": p995,
            f"{prefix}_coverage": coverage,
            f"{prefix}_std": std,
            f"{prefix}_hot_fraction": hot_fraction,
        }

    ez_score, ez_stats = one_score(ez, "ez")
    hy_score, hy_stats = one_score(hy, "hy")
    stats = dict(ez_stats)
    stats.update(hy_stats)
    return _mean_score([ez_score, hy_score]), stats


def _geometry_score(row: Dict[str, object], image_size: int) -> Tuple[float, Dict[str, float]]:
    h = w = float(image_size)
    family = str(row.get("family_name", "")).strip()

    y_top = _as_float(row, "y_top_px", _as_float(row, "y_top"))
    y_bot = _as_float(row, "y_bot_px", _as_float(row, "y_bot"))
    width_top = _as_float(row, "width_top")
    width_bot = _as_float(row, "width_bot")
    spacing = _as_float(row, "spacing_px")
    x_start = _as_float(row, "x_start")
    x_end = _as_float(row, "x_end")
    source_x = _as_float(row, "source_x_px", _as_float(row, "source_x"))
    load_x = _as_float(row, "load_x_px", _as_float(row, "load_x"))
    fill = _as_float(row, "geometry_fill")

    center_y = 0.5 * (y_top + y_bot)
    width_mean = 0.5 * (width_top + width_bot)
    width_balance = abs(width_top - width_bot)

    general = _mean_score(
        [
            _score_near(center_y, 0.5 * h, 5.0),
            _score_range(spacing, 9.5, 15.5, 3.5),
            _score_range(width_mean, 2.7, 4.7, 1.2),
            _score_range(width_balance, 0.0, 1.3, 1.2),
            _score_range(x_start, 7.0, 15.5, 4.0),
            _score_range(x_end, 78.5, 89.5, 5.0),
            _score_range(source_x, 10.5, 19.0, 4.0),
            _score_range(load_x, 75.0, 86.5, 5.0),
            _score_range(fill, 0.045, 0.32, 0.08),
        ]
    )

    special_values: List[float] = []
    if family == "width_step":
        step_x = _as_float(row, "step_x_px")
        step_top = _as_float(row, "step_scale_top")
        step_bot = _as_float(row, "step_scale_bot")
        visible_step = max(abs(step_top - 1.0), abs(step_bot - 1.0))
        not_extreme = max(abs(math.log(max(step_top, 1.0e-6))), abs(math.log(max(step_bot, 1.0e-6))))
        special_values = [
            _score_range(step_x, 40.0, 58.0, 8.0),
            _score_range(visible_step, 0.22, 0.70, 0.18),
            _score_range(not_extreme, 0.0, 0.62, 0.25),
        ]
    elif family == "spacing_variation":
        x_mid = _as_float(row, "x_mid_px")
        spacing_right = _as_float(row, "spacing_right_px")
        ratio = spacing_right / spacing if spacing > 0.0 else float("nan")
        visible_change = abs(math.log(max(ratio, 1.0e-6))) if np.isfinite(ratio) else float("nan")
        y_top_right = _as_float(row, "y_top_right_px")
        y_bot_right = _as_float(row, "y_bot_right_px")
        special_values = [
            _score_range(x_mid, 40.0, 58.0, 8.0),
            _score_range(visible_change, 0.16, 0.47, 0.18),
            _score_range(y_top_right, 33.0, 47.0, 8.0),
            _score_range(y_bot_right, 49.0, 63.0, 8.0),
        ]
    elif family == "return_slot":
        slot_x0 = _as_float(row, "slot_x0_px")
        slot_x1 = _as_float(row, "slot_x1_px")
        slot_y0 = _as_float(row, "slot_y0_px")
        slot_y1 = _as_float(row, "slot_y1_px")
        slot_w = slot_x1 - slot_x0
        slot_h = slot_y1 - slot_y0
        slot_center = 0.5 * (slot_x0 + slot_x1)
        special_values = [
            _score_range(slot_w, 15.0, 28.0, 8.0),
            _score_range(slot_h, 8.0, 18.0, 6.0),
            _score_range(slot_center, 47.0, 66.0, 10.0),
            _score_range(slot_y0, 70.0, 80.0, 5.0),
        ]
    elif family == "via_antipad_proxy":
        via_x = _as_float(row, "via_x_px")
        via_y = _as_float(row, "via_y_px")
        via_r = _as_float(row, "via_r_px")
        antipad_r = _as_float(row, "antipad_r_px")
        special_values = [
            _score_range(via_x, 43.0, 58.5, 8.0),
            _score_range(via_y, 55.0, 66.0, 6.0),
            _score_range(via_r, 1.8, 3.4, 1.0),
            _score_range(antipad_r, 5.8, 8.4, 1.6),
        ]
    elif family == "stub_patch":
        stub_x0 = _as_float(row, "stub_x0_px")
        stub_h = _as_float(row, "stub_h_px")
        patch_x0 = _as_float(row, "patch_x0_px")
        patch_y0 = _as_float(row, "patch_y0_px")
        patch_w = _as_float(row, "patch_w_px")
        patch_h = _as_float(row, "patch_h_px")
        special_values = [
            _score_range(stub_x0, 44.0, 62.5, 8.0),
            _score_range(stub_h, 10.0, 18.5, 6.0),
            _score_range(patch_x0, 40.0, 66.0, 10.0),
            _score_range(patch_y0, 25.0, 38.0, 8.0),
            _score_range(patch_w, 9.0, 15.5, 4.0),
            _score_range(patch_h, 4.5, 9.5, 3.0),
        ]

    special = _mean_score(special_values) if special_values else 1.0
    score = 0.72 * general + 0.28 * special
    return score, {
        "geometry_general_score": general,
        "geometry_special_score": special,
        "center_y_px": center_y,
        "width_mean_px": width_mean,
    }


def _field_display(arr: np.ndarray, q: float) -> np.ndarray:
    mag = np.abs(arr).astype(np.float64)
    values = mag[np.isfinite(mag)]
    if values.size == 0:
        return np.zeros_like(mag, dtype=np.float32)
    vmax = float(np.quantile(values, q))
    if vmax <= 0.0:
        vmax = float(np.max(values))
    if vmax <= 0.0:
        return np.zeros_like(mag, dtype=np.float32)
    return np.clip(mag / vmax, 0.0, 1.0).astype(np.float32)


def _load_maps(sample_path: Path, field_quantile: float) -> Dict[str, np.ndarray]:
    with np.load(sample_path, allow_pickle=True) as data:
        geometry = data["geometry"].astype(np.float32)
        port = data["port_mask"].astype(np.float32)
        excitation = data["excitation_mask"].astype(np.float32)
        ez = _field_display(data["fields"], field_quantile)
        hy = _field_display(data["hy"], field_quantile)
    overlay = np.zeros((*geometry.shape, 3), dtype=np.float32)
    overlay[..., 0] = np.clip(port, 0.0, 1.0)
    overlay[..., 1] = np.clip(excitation, 0.0, 1.0)
    return {
        "geometry": geometry,
        "port_excitation": overlay,
        "ez": ez,
        "hy": hy,
    }


def _imshow(ax: plt.Axes, image: np.ndarray, **kwargs):
    kwargs.setdefault("origin", "lower")
    kwargs.setdefault("interpolation", "nearest")
    kwargs.setdefault("resample", False)
    return ax.imshow(image, **kwargs)


def _save_single(path: Path, image: np.ndarray, title: str, dpi: int, cmap=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.1, 3.0), constrained_layout=True)
    if cmap is None:
        im = _imshow(ax, image)
    else:
        im = _imshow(ax, image, cmap=cmap, vmin=0.0, vmax=1.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.018)
        cbar.ax.tick_params(labelsize=7, length=2)
    ax.set_title(title, fontsize=8.5, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _save_panel(path: Path, maps: Dict[str, np.ndarray], title: str, dpi: int, cmap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = [
        ("Geometry", maps["geometry"], "gray"),
        ("Port + Excitation", maps["port_excitation"], None),
        ("|Ez| field", maps["ez"], cmap),
        ("|Hy| field", maps["hy"], cmap),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.0), constrained_layout=True)
    for ax, (panel_title, arr, panel_cmap) in zip(axes, panels):
        if panel_cmap is None:
            _imshow(ax, arr)
        else:
            im = _imshow(ax, arr, cmap=panel_cmap, vmin=0.0, vmax=1.0)
            if panel_title.startswith("|"):
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.018)
                cbar.ax.tick_params(labelsize=7, length=2)
        ax.set_title(panel_title, fontsize=8.5, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def _save_candidate_sheet(path: Path, candidates: List[Dict[str, object]], dpi: int, cmap, field_quantile: float) -> None:
    if not candidates:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(candidates)
    fig, axes = plt.subplots(n, 3, figsize=(7.8, max(2.0, 2.0 * n)), constrained_layout=True)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    for row_idx, row in enumerate(candidates):
        maps = _load_maps(Path(str(row["_sample_path"])), field_quantile)
        label = f"{row['sample_name']} score={float(row['_score']):.3f}"
        for col, (name, arr, panel_cmap) in enumerate(
            [
                (label, maps["geometry"], "gray"),
                ("|Ez|", maps["ez"], cmap),
                ("|Hy|", maps["hy"], cmap),
            ]
        ):
            ax = axes[row_idx, col]
            _imshow(ax, arr, cmap=panel_cmap, vmin=0.0, vmax=1.0)
            ax.set_title(name, fontsize=7.5, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def _rank_rows(rows: List[Dict[str, object]], dataset_dir: Path, image_size: int, prefer_freq_ghz: float) -> List[Dict[str, object]]:
    return _rank_rows_limited(rows, dataset_dir, image_size, prefer_freq_ghz, geometry_candidate_count=90)


def _rank_rows_limited(
    rows: List[Dict[str, object]],
    dataset_dir: Path,
    image_size: int,
    prefer_freq_ghz: float,
    geometry_candidate_count: int,
) -> List[Dict[str, object]]:
    geometry_ranked: List[Dict[str, object]] = []
    for raw_row in rows:
        row = dict(raw_row)
        rel = str(row.get("file", "")).replace("\\", "/")
        row["_sample_path"] = str(dataset_dir / rel)
        sample_path = Path(str(row["_sample_path"]))
        if not sample_path.exists():
            continue
        geometry_score, geometry_stats = _geometry_score(row, image_size)
        freq = _as_float(row, "freq_ghz")
        freq_score = _score_near(freq, prefer_freq_ghz, 2.5)
        pre_score = 0.86 * geometry_score + 0.14 * freq_score
        row.update(geometry_stats)
        row["_geometry_score"] = geometry_score
        row["_freq_score"] = freq_score
        row["_pre_score"] = pre_score
        geometry_ranked.append(row)

    candidates = sorted(geometry_ranked, key=lambda r: float(r["_pre_score"]), reverse=True)
    candidates = candidates[: max(1, int(geometry_candidate_count))]

    ranked: List[Dict[str, object]] = []
    for row in candidates:
        sample_path = Path(str(row["_sample_path"]))
        field_score, field_stats = _field_clarity_score(sample_path)
        geometry_score = float(row["_geometry_score"])
        freq_score = float(row["_freq_score"])
        score = 0.56 * geometry_score + 0.34 * field_score + 0.10 * freq_score
        row.update(field_stats)
        row["_field_score"] = field_score
        row["_score"] = score
        ranked.append(row)
    return sorted(ranked, key=lambda r: float(r["_score"]), reverse=True)


def _write_selected(path: Path, selected: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "family_name",
        "sample_name",
        "sample_index",
        "file",
        "freq_ghz",
        "_score",
        "_geometry_score",
        "_field_score",
        "_freq_score",
        "geometry_general_score",
        "geometry_special_score",
        "ez_coverage",
        "hy_coverage",
        "ez_std",
        "hy_std",
        "max_abs_ez",
        "max_abs_hy",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in selected:
            writer.writerow({key: row.get(key, "") for key in keys})


def main() -> None:
    parser = argparse.ArgumentParser(description="Export one clean LocalCell-v1 gallery group per family.")
    parser.add_argument("--dataset_dir", type=str, default="LocalCell_v1_pilot")
    parser.add_argument("--out_dir", type=str, default="runs/localcell_family_gallery/cst_300dpi")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--image_size", type=int, default=96)
    parser.add_argument("--prefer_freq_ghz", type=float, default=10.0)
    parser.add_argument("--field_quantile", type=float, default=0.995)
    parser.add_argument("--candidate_top_k", type=int, default=8)
    parser.add_argument("--geometry_candidate_count", type=int, default=90)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    manifest_path = dataset_dir / "manifest.csv"
    out_dir = Path(args.out_dir)
    cmap = _cst_like_cmap()

    rows = _read_manifest(manifest_path)
    buckets: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        family = str(row.get("family_name", "")).strip()
        if family:
            row["sample_name"] = Path(str(row.get("file", ""))).stem
            buckets[family].append(row)

    selected: List[Dict[str, object]] = []
    for family in sorted(buckets.keys(), key=lambda f: FAMILY_ORDER.index(f) if f in FAMILY_ORDER else 999):
        ranked = _rank_rows_limited(
            buckets[family],
            dataset_dir,
            int(args.image_size),
            float(args.prefer_freq_ghz),
            int(args.geometry_candidate_count),
        )
        if not ranked:
            continue
        chosen = ranked[0]
        selected.append(chosen)
        family_slug = _slug(family)
        sample_name = str(chosen["sample_name"])
        title = f"{family} | {sample_name} | {float(_as_float(chosen, 'freq_ghz')):.1f} GHz"
        maps = _load_maps(Path(str(chosen["_sample_path"])), float(args.field_quantile))

        _save_panel(
            out_dir / "panels" / f"{family_slug}__{sample_name}__gallery.png",
            maps,
            title,
            int(args.dpi),
            cmap,
        )
        _save_single(
            out_dir / "single_maps" / f"{family_slug}__{sample_name}__geometry.png",
            maps["geometry"],
            f"{family} | Geometry",
            int(args.dpi),
            "gray",
        )
        _save_single(
            out_dir / "single_maps" / f"{family_slug}__{sample_name}__port_excitation.png",
            maps["port_excitation"],
            f"{family} | Port + Excitation",
            int(args.dpi),
            None,
        )
        _save_single(
            out_dir / "single_maps" / f"{family_slug}__{sample_name}__Ez_field.png",
            maps["ez"],
            f"{family} | |Ez| field",
            int(args.dpi),
            cmap,
        )
        _save_single(
            out_dir / "single_maps" / f"{family_slug}__{sample_name}__Hy_field.png",
            maps["hy"],
            f"{family} | |Hy| field",
            int(args.dpi),
            cmap,
        )

        _save_candidate_sheet(
            out_dir / "candidates" / f"{family_slug}__top{int(args.candidate_top_k)}.png",
            ranked[: max(1, int(args.candidate_top_k))],
            int(args.dpi),
            cmap,
            float(args.field_quantile),
        )

    selected_json = []
    for row in selected:
        selected_json.append(
            {
                key: row.get(key)
                for key in sorted(row.keys())
                if not str(key).startswith("_sample_path")
            }
        )
    _write_selected(out_dir / "selected_samples.csv", selected)
    (out_dir / "selected_samples.json").write_text(json.dumps(selected_json, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"out_dir: {out_dir}")
    print(f"selected families: {len(selected)}")
    for row in selected:
        print(
            f"{row['family_name']}: {row['sample_name']} "
            f"freq={float(_as_float(row, 'freq_ghz')):.1f}GHz "
            f"score={float(row['_score']):.3f}"
        )


if __name__ == "__main__":
    main()
