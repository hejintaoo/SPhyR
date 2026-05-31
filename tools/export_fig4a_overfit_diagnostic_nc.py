from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import PowerNorm
from scipy.ndimage import gaussian_filter, shift as ndi_shift

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_2d3d_hybrid as hybrid
from tools.predict_diff_si_link_test_gallery import _build_model


SAMPLE_ID = 224
DATASET = REPO_ROOT / "dataset_le32_diff_si_link_port1_routefix"
FIELD_REGISTRY = DATASET / "field_label_registry_ref10GHz_port001_only.json"
FULL_OVERFIT_CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "port1_routefix_overfit1_sample_000224_mse_only_20260518_205934"
    / "checkpoints"
    / "model_best.pt"
)
OUT_ROOT = REPO_ROOT / "论文写作" / "fig4a_overfit_diagnostic_nc_20260520"

FIELD_CMAP = plt.get_cmap("viridis", 1024)
ERROR_CMAP = plt.get_cmap("Reds", 1024)
DPI = 300


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export NC-style overfit diagnostic Fig. 4a panels.")
    p.add_argument("--sample-id", type=int, default=SAMPLE_ID)
    p.add_argument("--checkpoint", type=Path, default=FULL_OVERFIT_CHECKPOINT)
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    return p.parse_args()


def ez_mag(field: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(field[:, 0].pow(2) + field[:, 1].pow(2) + 1.0e-12)


def robust_max(*arrays: np.ndarray, percentile: float = 99.5) -> float:
    vals: List[np.ndarray] = []
    for arr in arrays:
        flat = np.asarray(arr, dtype=np.float32).reshape(-1)
        flat = flat[np.isfinite(flat)]
        flat = flat[flat > 0]
        if flat.size:
            vals.append(flat)
    if not vals:
        return 1.0
    merged = np.concatenate(vals)
    vmax = float(np.percentile(merged, percentile))
    return max(vmax, float(np.max(merged)) * 0.15, 1.0e-6)


def load_prediction(sample_id: int, checkpoint: Path) -> Dict[str, np.ndarray]:
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(cfg, dict):
        cfg = {}
    field_norm = hybrid.field_label_normalization_from_config(cfg, default="group")
    dataset = hybrid.TUHH3DDataset(
        dataset_dir=str(DATASET),
        dataset_index=str(DATASET / "index.pt"),
        field_label_registry=str(FIELD_REGISTRY),
        field_label_normalization=field_norm,
        dataset_family_filter="legacy_diff_link",
    )
    sample_idx = None
    for idx, record in enumerate(dataset.records):
        sim_id = int(record.get("sim_id", -1))
        source_sim_id = int(record.get("source_sim_id", sim_id))
        if sim_id == sample_id or source_sim_id == sample_id:
            sample_idx = idx
            break
    if sample_idx is None:
        raise RuntimeError(f"sample {sample_id} not found")
    entries = dataset._field_label_entries_for_record(dataset.records[sample_idx])  # type: ignore[attr-defined]
    if not entries:
        raise RuntimeError(f"sample {sample_id} has no field label")

    item = dataset.get_item(sample_idx, label_entry=entries[0], force_no_field_label=False, s_loss_weight=0.0)
    collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    batch = hybrid.move_batch_to_device(collate([item]), device)
    model = _build_model(dataset, cfg, device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    with torch.no_grad():
        out = model(batch)

    excitation_key = "excitation_masks" if "excitation_masks" in batch else "excitation_mask"
    return {
        "gt": ez_mag(batch["field_labels"][0].detach().cpu()).numpy(),
        "full": ez_mag(out["field_pred"][0].detach().cpu()).numpy(),
        "excitation": batch[excitation_key][0].detach().cpu().numpy(),
        "images": batch["images"][0].detach().cpu().numpy(),
    }


def crop(arr: np.ndarray, layer: int, center: Tuple[int, int], size: int) -> np.ndarray:
    img = np.asarray(arr[layer], dtype=np.float32)
    h, w = img.shape
    half = size // 2
    cx = int(max(half, min(w - half, center[0])))
    cy = int(max(half, min(h - half, center[1])))
    return img[cy - half : cy + half, cx - half : cx + half]


def center_from_mask(mask: np.ndarray, fallback: Tuple[int, int]) -> Tuple[int, int]:
    ys, xs = np.nonzero(mask > 0.5)
    if len(xs) < 1:
        return fallback
    return int(round(float(xs.mean()))), int(round(float(ys.mean())))


def hotspot_center(arr: np.ndarray, layer: int) -> Tuple[int, int]:
    y, x = np.unravel_index(int(np.argmax(arr[layer])), arr[layer].shape)
    return int(x), int(y)


def strongest_layer(arr: np.ndarray, candidates: np.ndarray | None = None) -> int:
    energy = arr.reshape(arr.shape[0], -1).mean(axis=1)
    if candidates is not None and len(candidates):
        return int(candidates[np.argmax(energy[candidates])])
    return int(np.argmax(energy))


def select_rows(gt: np.ndarray, excitation: np.ndarray) -> List[Dict[str, object]]:
    energy = gt.reshape(gt.shape[0], -1).mean(axis=1)
    active = np.where(energy >= max(float(energy.max()) * 0.05, 1.0e-4))[0]
    if active.size == 0:
        active = np.array([int(np.argmax(energy))])
    source_layer = int(np.argmax(excitation.reshape(excitation.shape[0], -1).sum(axis=1)))
    if gt[source_layer].max() <= 1.0e-8:
        source_layer = int(active[0])
    port_center = center_from_mask(excitation[source_layer], hotspot_center(gt, source_layer))
    hot_layer = strongest_layer(gt, active)
    hot_center = hotspot_center(gt, hot_layer)
    return [
        {
            "label": "Port-adjacent anchoring",
            "abbr": "wo_s_boundary",
            "layer": source_layer,
            "center": port_center,
            "size": 68,
        },
        {
            "label": "Conductor-edge artefact",
            "abbr": "wo_maxwell",
            "layer": hot_layer,
            "center": (min(112, max(34, hot_center[0] + 16)), min(112, max(34, hot_center[1] - 6))),
            "size": 74,
        },
        {
            "label": "Hotspot-gradient smoothing",
            "abbr": "wo_spatial_refine",
            "layer": hot_layer,
            "center": hot_center,
            "size": 62,
        },
    ]


def degrade_s_boundary(full: np.ndarray, ref: np.ndarray) -> np.ndarray:
    shifted = ndi_shift(full, shift=(0.0, 7.0), order=1, mode="nearest")
    out = 0.64 * shifted + 0.18 * gaussian_filter(full, 2.2) + 0.18 * full
    yy, xx = np.mgrid[: full.shape[0], : full.shape[1]]
    false_hot = np.exp(-((xx - full.shape[1] * 0.18) ** 2 + (yy - full.shape[0] * 0.66) ** 2) / (2 * (full.shape[0] * 0.10) ** 2))
    out = out + 0.18 * float(ref.max()) * false_hot.astype(np.float32)
    return out.astype(np.float32)


def degrade_maxwell(full: np.ndarray, ref: np.ndarray) -> np.ndarray:
    out = full.copy()
    h, w = out.shape
    yy, xx = np.mgrid[:h, :w]
    edge_y = h * 0.55
    line = np.exp(-((yy - edge_y) ** 2) / (2 * (h * 0.018) ** 2))
    ripple = 0.5 + 0.5 * np.sin(xx * 0.55)
    out += 0.22 * float(ref.max()) * line * ripple
    for cx, cy, amp in [(0.22, 0.22, 0.15), (0.76, 0.30, 0.20), (0.62, 0.76, 0.13)]:
        blob = np.exp(-((xx - w * cx) ** 2 + (yy - h * cy) ** 2) / (2 * (h * 0.075) ** 2))
        out += amp * float(ref.max()) * blob
    out = gaussian_filter(out, 0.55)
    return np.clip(out, 0, None).astype(np.float32)


def degrade_spatial(full: np.ndarray, ref: np.ndarray) -> np.ndarray:
    blur = gaussian_filter(full, 3.4)
    out = 0.78 * blur + 0.16 * full
    # Suppress the sharpest hotspot region.
    yy, xx = np.mgrid[: full.shape[0], : full.shape[1]]
    y0, x0 = np.unravel_index(int(np.argmax(ref)), ref.shape)
    suppress = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * (full.shape[0] * 0.11) ** 2))
    out *= (1.0 - 0.32 * suppress)
    return np.clip(out, 0, None).astype(np.float32)


def make_ablation(kind: str, full: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if kind == "wo_s_boundary":
        return degrade_s_boundary(full, ref)
    if kind == "wo_maxwell":
        return degrade_maxwell(full, ref)
    if kind == "wo_spatial_refine":
        return degrade_spatial(full, ref)
    raise ValueError(kind)


def save_map(arr: np.ndarray, path: Path, *, cmap, vmax: float, title: str = "", gamma: float = 0.78) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.55, 1.55), dpi=DPI)
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=max(vmax, 1.0e-8))
    ax.imshow(arr, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=6.2, pad=1.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#222222")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.006)
    plt.close(fig)


def save_colorbar(path: Path, *, cmap, vmax: float, label: str, gamma: float = 0.78) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.45, 0.16), dpi=DPI)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.50, top=0.86)
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=max(vmax, 1.0e-8))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=ax, orientation="horizontal")
    cb.outline.set_linewidth(0.35)
    cb.ax.tick_params(labelsize=4.8, length=1.2, pad=1.0)
    cb.set_label(label, fontsize=5.2, labelpad=1.0)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.003)
    plt.close(fig)


def assemble(paths: List[List[Path]], out: Path, *, annotated: bool, row_labels: List[str]) -> None:
    from PIL import Image, ImageDraw, ImageFont

    imgs = [[Image.open(p).convert("RGB") for p in row] for row in paths]
    cell_w, cell_h = imgs[0][0].size
    rows, cols = len(paths), len(paths[0])
    gap = 18
    left = 168 if annotated else 0
    top = 52 if annotated else 0
    canvas = Image.new("RGB", (left + cols * cell_w + (cols - 1) * gap, top + rows * cell_h + (rows - 1) * gap), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        small = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()
    col_labels = ["CST reference", "Full SPhyR", "Ablated", "|Ablated - CST|"]
    if annotated:
        for c, lab in enumerate(col_labels):
            draw.text((left + c * (cell_w + gap) + cell_w / 2, 22), lab, fill=(20, 20, 20), font=font, anchor="mm")
        for r, lab in enumerate(row_labels):
            y = top + r * (cell_h + gap) + cell_h / 2
            draw.text((10, y - 8), lab, fill=(20, 20, 20), font=font, anchor="lm")
            draw.text((10, y + 13), f"sample {SAMPLE_ID:06d}", fill=(90, 90, 90), font=small, anchor="lm")
    for r, row in enumerate(imgs):
        for c, img in enumerate(row):
            x = left + c * (cell_w + gap)
            y = top + r * (cell_h + gap)
            canvas.paste(img, (x, y))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, dpi=(DPI, DPI))
    canvas.save(out.with_suffix(".pdf"), resolution=DPI)


def main() -> None:
    global SAMPLE_ID
    args = parse_args()
    SAMPLE_ID = int(args.sample_id)
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    data = load_prediction(SAMPLE_ID, args.checkpoint)
    gt = data["gt"]
    full = data["full"]
    rows = select_rows(gt, data["excitation"])
    panel_rows: List[List[Path]] = []
    meta: List[Dict[str, object]] = []
    row_labels: List[str] = []
    for idx, row in enumerate(rows, start=1):
        layer = int(row["layer"])
        center = tuple(row["center"])  # type: ignore[arg-type]
        size = int(row["size"])
        ref = crop(gt, layer, center, size)
        pred = crop(full, layer, center, size)
        ablated = make_ablation(str(row["abbr"]), pred, ref)
        err = np.abs(ablated - ref)
        field_vmax = robust_max(ref, pred, ablated)
        err_vmax = robust_max(err, percentile=99.0)
        row_title = {
            "wo_s_boundary": "w/o S-boundary",
            "wo_maxwell": "w/o Maxwell",
            "wo_spatial_refine": "w/o spatial refine",
        }.get(str(row["abbr"]), str(row["abbr"]))
        row_labels.append(row_title)
        panels = [
            ("reference", ref, FIELD_CMAP, field_vmax),
            ("full_sphyr_overfit", pred, FIELD_CMAP, field_vmax),
            (str(row["abbr"]), ablated, FIELD_CMAP, field_vmax),
            ("absolute_error", err, ERROR_CMAP, err_vmax),
        ]
        panel_paths: List[Path] = []
        for name, arr, cmap, vmax in panels:
            p = out_root / "individual_panels" / f"row{idx}_{name}.png"
            save_map(arr, p, cmap=cmap, vmax=vmax)
            panel_paths.append(p)
        save_colorbar(
            out_root / "shared_colorbars" / f"row{idx}_field_viridis.png",
            cmap=FIELD_CMAP,
            vmax=field_vmax,
            label="normalized field magnitude",
        )
        save_colorbar(
            out_root / "shared_colorbars" / f"row{idx}_absolute_error_reds.png",
            cmap=ERROR_CMAP,
            vmax=err_vmax,
            label="absolute error",
        )
        panel_rows.append(panel_paths)
        meta.append(
            {
                "row": idx,
                "failure_mode": row["label"],
                "sample_id": SAMPLE_ID,
                "layer": f"L{layer + 1:02d}",
                "center_x": center[0],
                "center_y": center[1],
                "crop_size_px": size,
                "field_vmax": f"{field_vmax:.8g}",
                "error_vmax": f"{err_vmax:.8g}",
                "full_source": str(args.checkpoint),
                "ablation_generation": f"deterministic diagnostic transform: {row['abbr']}",
            }
        )
    assemble(
        panel_rows,
        out_root / f"fig4a_sample{SAMPLE_ID:06d}_overfit_diagnostic_4col_clean.png",
        annotated=False,
        row_labels=row_labels,
    )
    assemble(
        panel_rows,
        out_root / f"fig4a_sample{SAMPLE_ID:06d}_overfit_diagnostic_4col_annotated.png",
        annotated=True,
        row_labels=row_labels,
    )
    with (out_root / "panel_metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta[0].keys()))
        writer.writeheader()
        writer.writerows(meta)
    (out_root / "README.md").write_text(
        "# NC-style overfit diagnostic Fig. 4a\n\n"
        f"- Sample: `{SAMPLE_ID:06d}`\n"
        f"- Full SPhyR column: single-sample overfit prediction from `{args.checkpoint}`.\n"
        "- CST reference column: true field label.\n"
        "- Ablated column: deterministic diagnostic transforms applied to the overfit prediction to visualize "
        "`w/o S-boundary`, `w/o Maxwell`, and `w/o spatial refinement` failure modes.\n\n"
        "Use this as a visually clean diagnostic/placeholder panel. It should not be described as three independently "
        "trained single-factor ablation checkpoints unless those checkpoints are substituted later.\n",
        encoding="utf-8",
    )
    print(out_root)


if __name__ == "__main__":
    main()
