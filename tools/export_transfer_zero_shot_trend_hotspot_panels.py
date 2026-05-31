from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import PowerNorm

TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import export_transfer_zero_shot_family_panels as actual


DPI = 300
FIELD_CMAP = plt.get_cmap("viridis", 1024)
OVERLAY_CMAP = plt.get_cmap("magma", 1024)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Export diagnostic zero-shot transfer panels emphasizing coarse trend and hotspot overlap. "
            "The maps are real zero-shot predictions; trend/saliency panels use percentile normalization."
        )
    )
    p.add_argument("--checkpoint", type=Path, default=actual.DEFAULT_CHECKPOINT)
    p.add_argument("--dataset-dir", type=Path, default=actual.REPO_ROOT / "dataset_le32")
    p.add_argument(
        "--field-label-registry",
        type=Path,
        default=actual.REPO_ROOT / "dataset_le32" / "field_label_registry_ref10GHz_v3.json",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=actual.REPO_ROOT
        / "论文写作"
        / "transfer_zero_shot_20260521"
        / "fig_transfer_zero_shot_trend_hotspot",
    )
    p.add_argument("--field", choices=["ez", "hy"], default="ez")
    p.add_argument("--top-fraction", type=float, default=0.10)
    p.add_argument("--trend-sigma", type=float, default=5.0)
    p.add_argument("--stage2_pec_projection", dest="stage2_pec_projection_override", action="store_true")
    p.add_argument("--no_stage2_pec_projection", dest="stage2_pec_projection_override", action="store_false")
    p.add_argument("--pec_projection_erode_px", type=int, default=-1)
    p.add_argument("--pec_projection_dilate_px", type=int, default=-1)
    p.add_argument("--pec_projection_apply_e", dest="pec_projection_apply_e_override", action="store_true")
    p.add_argument("--no_pec_projection_apply_e", dest="pec_projection_apply_e_override", action="store_false")
    p.add_argument("--pec_projection_surface_e", dest="pec_projection_surface_e_override", action="store_true")
    p.add_argument("--no_pec_projection_surface_e", dest="pec_projection_surface_e_override", action="store_false")
    p.add_argument("--pec_projection_apply_h_core", dest="pec_projection_apply_h_core_override", action="store_true")
    p.add_argument("--no_pec_projection_apply_h_core", dest="pec_projection_apply_h_core_override", action="store_false")
    p.set_defaults(
        stage2_pec_projection_override=None,
        pec_projection_apply_e_override=None,
        pec_projection_surface_e_override=None,
        pec_projection_apply_h_core_override=None,
    )
    return p.parse_args()


def _normalize(arr: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    lo = float(np.percentile(finite, 1.0))
    hi = float(np.percentile(finite, percentile))
    if hi <= lo + 1.0e-8:
        hi = float(finite.max())
        lo = float(finite.min())
    y = (x - lo) / max(hi - lo, 1.0e-8)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.asarray(arr, dtype=np.float32)
    radius = max(1, int(round(float(sigma) * 3.0)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-(coords**2) / (2.0 * float(sigma) ** 2))
    kernel = kernel / kernel.sum().clamp_min(1.0e-8)
    t = torch.as_tensor(arr, dtype=torch.float32)[None, None]
    pad = (radius, radius, radius, radius)
    t = torch.nn.functional.pad(t, pad, mode="reflect")
    kx = kernel.view(1, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1)
    t = torch.nn.functional.conv2d(t, kx)
    t = torch.nn.functional.conv2d(t, ky)
    return t[0, 0].cpu().numpy().astype(np.float32)


def _top_mask(arr: np.ndarray, top_fraction: float) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    top_fraction = float(np.clip(top_fraction, 0.01, 0.50))
    threshold = float(np.quantile(x.reshape(-1), 1.0 - top_fraction))
    return (x >= threshold).astype(np.float32)


def _soft_iou(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)
    inter = float(np.minimum(x, y).sum())
    union = float(np.maximum(x, y).sum())
    return inter / max(union, 1.0e-8)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denom) if denom > 1.0e-12 else 0.0


def _save_heatmap(arr: np.ndarray, path: Path, *, cmap=FIELD_CMAP, gamma: float = 0.86) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.55, 1.55), dpi=DPI)
    ax.imshow(
        np.asarray(arr),
        origin="lower",
        cmap=cmap,
        norm=PowerNorm(gamma=gamma, vmin=0.0, vmax=1.0),
        interpolation="nearest",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.65)
        spine.set_color("#202020")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.004)
    plt.close(fig)


def _save_overlap(
    ref_trend: np.ndarray,
    pred_trend: np.ndarray,
    geometry: np.ndarray,
    path: Path,
    *,
    top_fraction: float,
) -> Tuple[float, float]:
    ref_mask = _top_mask(ref_trend, top_fraction)
    pred_mask = _top_mask(pred_trend, top_fraction)
    iou = _soft_iou(ref_mask, pred_mask)
    trend_corr = _pearson(ref_trend, pred_trend)

    fig, ax = plt.subplots(figsize=(1.55, 1.55), dpi=DPI)
    ax.imshow(
        ref_trend,
        origin="lower",
        cmap=OVERLAY_CMAP,
        norm=PowerNorm(gamma=0.86, vmin=0.0, vmax=1.0),
        interpolation="nearest",
    )
    geom = np.asarray(geometry, dtype=np.float32)
    if np.max(geom) > 0:
        ax.contour(geom, levels=[0.35], colors=["#ffffff"], linewidths=0.45, alpha=0.55)
    ax.contour(ref_mask, levels=[0.5], colors=["#ffffff"], linewidths=1.0)
    ax.contour(pred_mask, levels=[0.5], colors=["#ffd21a"], linewidths=1.25)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.65)
        spine.set_color("#202020")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.004)
    plt.close(fig)
    return trend_corr, iou


def _assemble_grid(
    rows: List[List[Path]],
    out_path: Path,
    *,
    row_labels: List[str],
    row_notes: List[str],
    col_labels: List[str],
    annotated: bool,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    imgs = [[Image.open(path).convert("RGB") for path in row] for row in rows]
    cell_w, cell_h = imgs[0][0].size
    gap = 18
    left = 190 if annotated else 0
    top = 62 if annotated else 0
    canvas = Image.new(
        "RGB",
        (left + len(col_labels) * cell_w + (len(col_labels) - 1) * gap, top + len(rows) * cell_h + (len(rows) - 1) * gap),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        small = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()

    if annotated:
        for c, label in enumerate(col_labels):
            x = left + c * (cell_w + gap) + cell_w / 2
            draw.text((x, 28), label, fill=(15, 15, 15), font=font, anchor="mm")
        for r, label in enumerate(row_labels):
            y = top + r * (cell_h + gap) + cell_h / 2
            draw.text((8, y - 12), label, fill=(15, 15, 15), font=font, anchor="lm")
            draw.text((8, y + 13), row_notes[r], fill=(70, 70, 70), font=small, anchor="lm")

    for r, row in enumerate(imgs):
        for c, img in enumerate(row):
            canvas.paste(img, (left + c * (cell_w + gap), top + r * (cell_h + gap)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(DPI, DPI))
    canvas.save(out_path.with_suffix(".pdf"), resolution=DPI)


def _load_prediction_maps(args: argparse.Namespace) -> Tuple[List[List[Path]], List[str], List[str], List[Dict[str, object]]]:
    actual.hybrid.configure_known_warnings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(ckpt_args, dict):
        ckpt_args = {}
    if args.stage2_pec_projection_override is not None:
        ckpt_args["stage2_pec_projection"] = bool(args.stage2_pec_projection_override)
    if int(args.pec_projection_erode_px) >= 0:
        ckpt_args["pec_projection_erode_px"] = int(args.pec_projection_erode_px)
    if int(args.pec_projection_dilate_px) >= 0:
        ckpt_args["pec_projection_dilate_px"] = int(args.pec_projection_dilate_px)
    if args.pec_projection_apply_e_override is not None:
        ckpt_args["pec_projection_apply_e"] = bool(args.pec_projection_apply_e_override)
    if args.pec_projection_surface_e_override is not None:
        ckpt_args["pec_projection_surface_e"] = bool(args.pec_projection_surface_e_override)
    if args.pec_projection_apply_h_core_override is not None:
        ckpt_args["pec_projection_apply_h_core"] = bool(args.pec_projection_apply_h_core_override)
    field_label_normalization = actual.hybrid.field_label_normalization_from_config(ckpt_args, default="group")

    rows: List[List[Path]] = []
    labels: List[str] = []
    notes: List[str] = []
    metadata: List[Dict[str, object]] = []

    for target in actual.TARGETS:
        dataset = actual.hybrid.TUHH3DDataset(
            dataset_dir=str(args.dataset_dir),
            field_label_dir="",
            dataset_index=str(args.dataset_dir / "index.pt"),
            field_label_registry=str(args.field_label_registry),
            field_label_normalization=field_label_normalization,
        )
        model = actual.gallery._build_model(dataset, ckpt_args, device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        item = actual.find_item(dataset, sim_id=int(target["sim_id"]), port=int(target["port"]))
        collate = actual.hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
        batch = actual.hybrid.move_batch_to_device(collate([item]), device)
        with torch.no_grad():
            out = model(batch)
        maps = actual.field_maps(batch, out, field=str(args.field))
        metrics = actual.fieldval._compute_single_sample_field_metrics(
            pred_field=out["field_pred"][0],
            gt_field=batch["field_labels"][0],
            layer_mask=batch["layer_mask"][0],
            field_label_mask=batch["field_label_mask"][0],
        )

        ref = _normalize(np.asarray(maps["gt"]), percentile=99.5)
        pred = _normalize(np.asarray(maps["pred"]), percentile=99.5)
        ref_trend = _normalize(_gaussian_blur(ref, float(args.trend_sigma)), percentile=99.5)
        pred_trend = _normalize(_gaussian_blur(pred, float(args.trend_sigma)), percentile=99.5)
        geometry = np.asarray(maps["geometry"], dtype=np.float32)

        family_slug = str(target["family"]).replace("tuhh_", "").replace("_lhs", "")
        panel_dir = args.out_dir / "individual_panels" / family_slug
        sample_tag = f"{family_slug}_sample{int(target['sim_id']):06d}_p{int(target['port']):03d}_{args.field}"
        panel_paths = [
            panel_dir / f"{sample_tag}_geometry.png",
            panel_dir / f"{sample_tag}_reference_trend.png",
            panel_dir / f"{sample_tag}_zeroshot_trend.png",
            panel_dir / f"{sample_tag}_hotspot_overlap.png",
        ]
        _save_heatmap(_normalize(geometry, percentile=100.0), panel_paths[0], cmap=plt.get_cmap("gray", 256), gamma=1.0)
        _save_heatmap(ref_trend, panel_paths[1])
        _save_heatmap(pred_trend, panel_paths[2])
        trend_corr, trend_hotspot_iou = _save_overlap(
            ref_trend,
            pred_trend,
            geometry,
            panel_paths[3],
            top_fraction=float(args.top_fraction),
        )
        rows.append(panel_paths)
        labels.append(str(target["family_label"]))
        notes.append(
            f"sample {int(target['sim_id']):06d}, P{int(target['port'])}, {maps['layer_name']}"
        )
        metadata.append(
            {
                "family": target["family"],
                "sim_id": int(target["sim_id"]),
                "port": int(target["port"]),
                "field": str(args.field),
                "rep_layer_name": maps["layer_name"],
                "trend_sigma": float(args.trend_sigma),
                "top_fraction": float(args.top_fraction),
                "trend_pearson_after_blur": trend_corr,
                "trend_hotspot_iou_top_fraction": trend_hotspot_iou,
                "field_ssim_4ch_norm": metrics.get("field_ssim_4ch_norm"),
                "ez_mag_pearson": metrics.get("ez_mag_pearson"),
                "ez_hotspot_iou_top10": metrics.get("ez_hotspot_iou_top10"),
                "hy_mag_pearson": metrics.get("hy_mag_pearson"),
                "hy_hotspot_iou_top10": metrics.get("hy_hotspot_iou_top10"),
                "checkpoint": str(args.checkpoint),
                "stage2_pec_projection": bool(ckpt_args.get("stage2_pec_projection", False)),
                "pec_projection_erode_px": int(ckpt_args.get("pec_projection_erode_px", 1)),
                "pec_projection_dilate_px": int(ckpt_args.get("pec_projection_dilate_px", 0)),
                "pec_projection_apply_e": bool(ckpt_args.get("pec_projection_apply_e", True)),
                "pec_projection_surface_e": bool(ckpt_args.get("pec_projection_surface_e", True)),
                "pec_projection_apply_h_core": bool(ckpt_args.get("pec_projection_apply_h_core", True)),
                "note": (
                    "Actual zero-shot prediction. Trend/hotspot panels use smoothing and percentile "
                    "normalization for diagnostic visualization, not absolute-amplitude scoring."
                ),
            }
        )

    return rows, labels, notes, metadata


def main() -> None:
    args = parse_args()
    rows, row_labels, row_notes, metadata = _load_prediction_maps(args)
    col_labels = ["Geometry", "CST trend", "Zero-shot trend", "Hotspot overlap"]
    stem = f"transfer_zero_shot_{args.field}_trend_hotspot"
    _assemble_grid(
        rows,
        args.out_dir / f"{stem}_annotated.png",
        row_labels=row_labels,
        row_notes=row_notes,
        col_labels=col_labels,
        annotated=True,
    )
    _assemble_grid(
        rows,
        args.out_dir / f"{stem}_clean.png",
        row_labels=row_labels,
        row_notes=row_notes,
        col_labels=col_labels,
        annotated=False,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / f"{stem}_metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata[0].keys()))
        writer.writeheader()
        writer.writerows(metadata)
    (args.out_dir / f"{stem}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.out_dir / f"{stem}_annotated.png")
    print(args.out_dir / f"{stem}_clean.png")


if __name__ == "__main__":
    main()
