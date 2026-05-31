import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from train_2d3d_hybrid import LayerPriorFNO, TwoDFieldDataset, configure_known_warnings, print_runtime_info


FAMILY_ORDER = [
    "straight_diff",
    "width_step",
    "spacing_variation",
    "return_slot",
    "via_antipad_proxy",
    "stub_patch",
]


def _safe_slug(text: object) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip())
    return slug.strip("_") or "item"


def _read_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_metrics(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"metrics csv not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _float(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except Exception:
        return float(default)


def _select_rows(rows: Iterable[Dict[str, str]], strategy: str) -> List[Dict[str, str]]:
    buckets: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        family = str(row.get("family_name", "")).strip()
        if family:
            buckets[family].append(row)

    selected: List[Dict[str, str]] = []
    for family in sorted(buckets.keys(), key=lambda x: FAMILY_ORDER.index(x) if x in FAMILY_ORDER else 999):
        family_rows = buckets[family]
        if strategy == "first":
            chosen = family_rows[0]
        elif strategy == "best":
            chosen = min(family_rows, key=lambda r: _float(r, "field_rmse_4ch_norm", float("inf")))
        elif strategy == "closest_mean":
            vals = [_float(r, "field_rmse_4ch_norm", float("nan")) for r in family_rows]
            vals = [v for v in vals if np.isfinite(v)]
            mean_val = float(np.mean(vals)) if vals else 0.0
            chosen = min(
                family_rows,
                key=lambda r: (
                    abs(_float(r, "field_rmse_4ch_norm", 0.0) - mean_val),
                    str(r.get("sample_name", "")),
                ),
            )
        else:
            raise ValueError(f"unknown selection strategy: {strategy}")
        selected.append(chosen)
    return selected


def _cst_like_cmap() -> LinearSegmentedColormap:
    # CST-style field plots are typically a blue-cyan-green-yellow-red ramp.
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


def _extract_prior_state_dict(obj: object) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in ("prior_fno", "prior_state_dict", "state_dict", "model_state_dict"):
            value = obj.get(key)
            if isinstance(value, dict):
                if key == "model_state_dict":
                    prefix = "prior_fno."
                    maybe_prior = {
                        k[len(prefix):]: v
                        for k, v in value.items()
                        if isinstance(k, str) and k.startswith(prefix)
                    }
                    if maybe_prior:
                        return maybe_prior
                return value
    if isinstance(obj, dict) and all(torch.is_tensor(v) for v in obj.values()):
        return obj
    raise RuntimeError("Unsupported checkpoint format: could not find prior FNO state dict")


def _load_stage1_model(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = obj.get("args", {}) if isinstance(obj, dict) else {}
    state_dict = _extract_prior_state_dict(obj)
    model = LayerPriorFNO(
        in_channels=3,
        out_channels=4,
        width=int(ckpt_args.get("prior_width", 48)),
        modes1=int(ckpt_args.get("prior_modes", 16)),
        modes2=int(ckpt_args.get("prior_modes", 16)),
        token_dim=int(ckpt_args.get("token_dim", 96)),
        cond_dim=int(ckpt_args.get("prior_cond_dim", 7)),
        output_activation=str(ckpt_args.get("prior_output_activation", "identity")),
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"[stage1_cst_export] loaded prior_fno keys={len(state_dict)} from {checkpoint}", flush=True)
    return model


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def _normalized_magnitude_maps(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, Dict[str, np.ndarray]]:
    pred_ez = torch.sqrt(pred[0] ** 2 + pred[1] ** 2)
    gt_ez = torch.sqrt(target[0] ** 2 + target[1] ** 2)
    pred_hy = torch.sqrt(pred[2] ** 2 + pred[3] ** 2)
    gt_hy = torch.sqrt(target[2] ** 2 + target[3] ** 2)

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for key, pred_mag, gt_mag in (
        ("Ez", pred_ez, gt_ez),
        ("Hy", pred_hy, gt_hy),
    ):
        pred_norm = pred_mag / pred_mag.amax().clamp_min(1.0e-8)
        gt_norm = gt_mag / gt_mag.amax().clamp_min(1.0e-8)
        err = torch.abs(pred_norm - gt_norm)
        out[key] = {
            "pred": _to_numpy(pred_norm),
            "gt": _to_numpy(gt_norm),
            "error": _to_numpy(err),
        }
    return out


def _save_single_map(
    arr: np.ndarray,
    save_path: Path,
    title: str,
    cmap: LinearSegmentedColormap,
    dpi: int,
    vmin: float,
    vmax: float,
    cbar_label: str,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.25, 3.05), constrained_layout=True)
    im = ax.imshow(
        arr,
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        resample=False,
    )
    ax.set_title(title, fontsize=8.5, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.018)
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.set_label(cbar_label, fontsize=7.5)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _write_manifest(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "family_name",
        "family_id",
        "sample_name",
        "dataset_index",
        "freq_ghz",
        "field",
        "kind",
        "path",
        "dpi",
        "field_rmse_4ch_norm",
        "ez_mag_rmse_norm",
        "hy_mag_rmse_norm",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Export Stage-1 LocalCell Pred/GT/Error single maps with CST-like colors.")
    p.add_argument("--eval_dir", type=str, default="runs/stage1_eval/stage1_localcell_eval_pilot")
    p.add_argument("--dataset_2d_dir", type=str, default="")
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--metrics_csv", type=str, default="")
    p.add_argument("--out_dir", type=str, default="")
    p.add_argument("--selection", type=str, default="closest_mean", choices=["closest_mean", "best", "first"])
    p.add_argument("--fields", type=str, default="both", choices=["ez", "hy", "both"])
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--no_npz", action="store_true")
    args = p.parse_args()

    configure_known_warnings()
    eval_dir = Path(args.eval_dir)
    summary = _read_json(eval_dir / "reports" / "stage1_eval_summary.json")

    dataset_dir = Path(args.dataset_2d_dir or str(summary.get("dataset_2d_dir", "")))
    checkpoint = Path(args.checkpoint or str(summary.get("checkpoint", "")))
    metrics_csv = Path(args.metrics_csv) if args.metrics_csv else eval_dir / "metrics" / "sample_metrics.csv"
    out_dir = Path(args.out_dir) if args.out_dir else eval_dir / "cst_single_300dpi"

    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset_2d_dir not found: {dataset_dir}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    rows = _read_metrics(metrics_csv)
    selected = _select_rows(rows, args.selection)
    selected_by_index = {int(float(r["dataset_index"])): r for r in selected}

    dataset = TwoDFieldDataset(str(dataset_dir))
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_runtime_info(device)
    model = _load_stage1_model(checkpoint, device)
    cmap = _cst_like_cmap()
    field_keys = ["Ez", "Hy"] if args.fields == "both" else [args.fields.upper().replace("EZ", "Ez").replace("HY", "Hy")]

    image_rows: List[Dict[str, object]] = []
    data_rows: List[Dict[str, object]] = []
    with torch.no_grad():
        for dataset_index in sorted(selected_by_index.keys()):
            row = selected_by_index[dataset_index]
            item = dataset[dataset_index]
            x = item["x"].unsqueeze(0).to(device)
            cond = item["cond"].unsqueeze(0).to(device)
            pred, _token = model(x, cond=cond)
            maps = _normalized_magnitude_maps(pred[0].cpu(), item["y"])

            family_name = str(row["family_name"])
            sample_name = str(row["sample_name"])
            freq_ghz = _float(row, "freq_ghz", 0.0)
            stem = f"{_safe_slug(family_name)}__{_safe_slug(sample_name)}"

            for field in field_keys:
                field_maps = maps[field]
                if not args.no_npz:
                    npz_path = out_dir / "data" / f"{stem}__{field}.npz"
                    npz_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        npz_path,
                        pred=field_maps["pred"],
                        gt=field_maps["gt"],
                        error=field_maps["error"],
                        family_name=family_name,
                        sample_name=sample_name,
                        dataset_index=int(dataset_index),
                        freq_ghz=float(freq_ghz),
                        field=field,
                    )
                    data_rows.append(
                        {
                            "family_name": family_name,
                            "sample_name": sample_name,
                            "dataset_index": int(dataset_index),
                            "freq_ghz": float(freq_ghz),
                            "field": field,
                            "path": str(npz_path),
                        }
                    )

                for kind, label in (("pred", "Pred"), ("gt", "GT"), ("error", "Error")):
                    arr = field_maps[kind]
                    if kind == "error":
                        vmax = max(float(np.max(arr)), 1.0e-8)
                        cbar_label = "abs error"
                    else:
                        vmax = 1.0
                        cbar_label = "norm. magnitude"
                    file_path = out_dir / "images" / f"{stem}__{field}__{kind}.png"
                    title = f"{family_name} | {sample_name} | |{field}| {label}"
                    _save_single_map(
                        arr=arr,
                        save_path=file_path,
                        title=title,
                        cmap=cmap,
                        dpi=int(args.dpi),
                        vmin=0.0,
                        vmax=vmax,
                        cbar_label=cbar_label,
                    )
                    image_rows.append(
                        {
                            "family_name": family_name,
                            "family_id": row.get("family_id", ""),
                            "sample_name": sample_name,
                            "dataset_index": int(dataset_index),
                            "freq_ghz": float(freq_ghz),
                            "field": field,
                            "kind": kind,
                            "path": str(file_path),
                            "dpi": int(args.dpi),
                            "field_rmse_4ch_norm": row.get("field_rmse_4ch_norm", ""),
                            "ez_mag_rmse_norm": row.get("ez_mag_rmse_norm", ""),
                            "hy_mag_rmse_norm": row.get("hy_mag_rmse_norm", ""),
                        }
                    )

    _write_manifest(out_dir / "manifest_images.csv", image_rows)
    (out_dir / "manifest_images.json").write_text(json.dumps(image_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "selected_samples.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    if data_rows:
        (out_dir / "manifest_data.json").write_text(json.dumps(data_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"out_dir: {out_dir}")
    print(f"selected families: {len(selected)}")
    print(f"images: {len(image_rows)}")
    print(f"data_npz: {len(data_rows)}")


if __name__ == "__main__":
    main()
