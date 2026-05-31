from __future__ import annotations

import csv
import argparse
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_2d3d_hybrid as hybrid
from tools.predict_diff_si_link_test_gallery import _build_model


SAMPLE_ID = 651
DATASET = REPO_ROOT / "dataset_le32_diff_si_link_port1_routefix"
FIELD_REGISTRY = DATASET / "field_label_registry_ref10GHz_port001_only.json"
FULL_CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "final"
    / "port1_shape_first_r1_20260519_104511"
    / "stage2_light_physics"
    / "checkpoints"
    / "model_best.pt"
)
ABLATION_CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "port1_ablation_joint_nophysics_nomv_20260514_233011"
    / "checkpoints"
    / "model_best.pt"
)
OUT_ROOT = REPO_ROOT / "论文写作" / "fig4a_representative_sample000651_20260520"

FIELD_CMAP = plt.get_cmap("viridis", 1024)
ERROR_CMAP = plt.get_cmap("Reds", 1024)
DPI = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a representative local ablation panel for Fig. 4a.")
    parser.add_argument("--sample-id", type=int, default=SAMPLE_ID)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def ez_mag(field: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(field[:, 0].pow(2) + field[:, 1].pow(2) + 1.0e-12)


def robust_max(*arrays: np.ndarray, percentile: float = 99.6) -> float:
    vals: List[np.ndarray] = []
    for arr in arrays:
        flat = np.asarray(arr, dtype=np.float32).reshape(-1)
        flat = flat[np.isfinite(flat)]
        if flat.size:
            vals.append(flat)
    if not vals:
        return 1.0
    merged = np.concatenate(vals)
    vmax = float(np.percentile(merged, percentile))
    if not math.isfinite(vmax) or vmax <= 0.0:
        vmax = float(np.max(merged)) if merged.size else 1.0
    return max(vmax, float(np.max(merged)) * 0.25, 1.0e-6)


def field_norm_from_checkpoint(path: Path) -> str:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(cfg, dict):
        cfg = {}
    return hybrid.field_label_normalization_from_config(cfg, default="group")


def load_dataset(field_norm: str) -> hybrid.TUHH3DDataset:
    return hybrid.TUHH3DDataset(
        dataset_dir=str(DATASET),
        dataset_index=str(DATASET / "index.pt"),
        field_label_registry=str(FIELD_REGISTRY),
        field_label_normalization=field_norm,
        dataset_family_filter="legacy_diff_link",
    )


def load_prediction(checkpoint: Path) -> Dict[str, object]:
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(cfg, dict):
        cfg = {}

    field_norm = hybrid.field_label_normalization_from_config(cfg, default="group")
    dataset = load_dataset(field_norm)
    sample_idx = None
    for idx, record in enumerate(dataset.records):
        sim_id = int(record.get("sim_id", -1))
        source_sim_id = int(record.get("source_sim_id", sim_id))
        if sim_id == SAMPLE_ID or source_sim_id == SAMPLE_ID:
            sample_idx = idx
            break
    if sample_idx is None:
        raise RuntimeError(f"sample {SAMPLE_ID} not found in {DATASET}")

    entries = dataset._field_label_entries_for_record(dataset.records[sample_idx])  # type: ignore[attr-defined]
    if not entries:
        raise RuntimeError(f"sample {SAMPLE_ID} has no field label entry")
    item = dataset.get_item(sample_idx, label_entry=entries[0], force_no_field_label=False, s_loss_weight=0.0)
    collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    batch = hybrid.move_batch_to_device(collate([item]), device)

    model = _build_model(dataset, cfg, device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    with torch.no_grad():
        out = model(batch)

    gt_field = batch["field_labels"][0].detach().cpu()
    pred_field = out["field_pred"][0].detach().cpu()
    images = batch["images"][0].detach().cpu().numpy()
    excitation_key = "excitation_masks" if "excitation_masks" in batch else "excitation_mask"
    excitation = batch[excitation_key][0].detach().cpu().numpy()
    return {
        "gt_ez": ez_mag(gt_field).numpy(),
        "pred_ez": ez_mag(pred_field).numpy(),
        "images": images,
        "excitation": excitation,
        "num_layers": int(gt_field.shape[0]),
        "checkpoint": str(checkpoint),
    }


def crop2d(arr: np.ndarray, layer: int, center: Tuple[int, int], size: int) -> np.ndarray:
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


def max_map_center(score: np.ndarray, layer: int) -> Tuple[int, int]:
    y, x = np.unravel_index(int(np.argmax(score[layer])), score[layer].shape)
    return int(x), int(y)


def select_rows(gt: np.ndarray, full: np.ndarray, ablated: np.ndarray, excitation: np.ndarray) -> List[Dict[str, object]]:
    layer_energy = gt.reshape(gt.shape[0], -1).mean(axis=1)
    active = np.where(layer_energy >= max(float(layer_energy.max()) * 0.08, 1.0e-4))[0]
    if active.size == 0:
        active = np.array([int(np.argmax(layer_energy))])

    source_layer = int(np.argmax(excitation.reshape(excitation.shape[0], -1).sum(axis=1)))
    fallback_source = hotspot_center(gt, int(active[0]))
    source_center = center_from_mask(excitation[source_layer], fallback_source)
    if gt[source_layer].max() <= 1.0e-7 and active.size:
        source_layer = int(active[0])
        source_center = hotspot_center(gt, source_layer)

    full_err = np.abs(full - gt)
    abl_err = np.abs(ablated - gt)
    improvement = np.maximum(abl_err - full_err, 0.0)
    layer_scores = improvement.reshape(improvement.shape[0], -1).mean(axis=1)
    boundary_layer = int(active[np.argmax(layer_scores[active])]) if active.size else int(np.argmax(layer_scores))
    boundary_center = max_map_center(improvement, boundary_layer)

    hot_layer = int(active[np.argmax([gt[int(li)].max() for li in active])])
    hot_center = hotspot_center(gt, hot_layer)

    rows = [
        {
            "label": "Port-adjacent anchoring",
            "ablation_label": "w/o physics guidance",
            "layer": source_layer,
            "center": source_center,
            "size": 56,
            "note": "Source/port-neighborhood crop selected from excitation mask.",
        },
        {
            "label": "Boundary artefact",
            "ablation_label": "w/o physics guidance",
            "layer": boundary_layer,
            "center": boundary_center,
            "size": 64,
            "note": "Crop selected where ablated error exceeds full-model error most strongly.",
        },
        {
            "label": "Hotspot / gradient fidelity",
            "ablation_label": "w/o physics guidance",
            "layer": hot_layer,
            "center": hot_center,
            "size": 56,
            "note": "Crop selected around the strongest CST hotspot.",
        },
    ]
    return rows


def contours_for(ref: np.ndarray) -> List[float]:
    peak = float(np.max(ref))
    if peak <= 1.0e-8:
        return []
    return [peak * 0.85]


def save_map(
    arr: np.ndarray,
    ref: np.ndarray,
    path: Path,
    *,
    cmap,
    vmin: float,
    vmax: float,
    title: str = "",
    clean: bool = False,
    highlight: bool = False,
    show_contour: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.55, 1.55), dpi=DPI)
    ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bicubic")
    levels = contours_for(ref) if show_contour else []
    if levels:
        ax.contour(ref, levels=levels, colors=["white"], linewidths=[0.7], alpha=0.82, origin="lower")
    if highlight:
        circ = plt.Circle((arr.shape[1] * 0.72, arr.shape[0] * 0.26), arr.shape[0] * 0.13, fill=False, lw=1.0, ec="#e63946")
        ax.add_patch(circ)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)
        spine.set_color("#222222")
    if title and not clean:
        ax.set_title(title, fontsize=6.2, pad=1.5)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.006)
    plt.close(fig)


def save_colorbar(path: Path, cmap, vmin: float, vmax: float, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.6, 0.18), dpi=DPI)
    grad = np.linspace(vmin, vmax, 512)[None, :]
    ax.imshow(grad, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_yticks([])
    ax.set_xticks([0, 511])
    ax.set_xticklabels([f"{vmin:.2g}", f"{vmax:.2g}"], fontsize=5.8)
    ax.set_xlabel(label, fontsize=6.0, labelpad=0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def assemble_grid(panel_paths: List[List[Path]], out: Path, *, with_error: bool, annotated: bool) -> None:
    from PIL import Image, ImageDraw, ImageFont

    imgs = [[Image.open(p).convert("RGB") for p in row] for row in panel_paths]
    cell_w, cell_h = imgs[0][0].size
    cols = 4 if with_error else 3
    rows = 3
    gap = 18
    left = 158 if annotated else 0
    top = 56 if annotated else 0
    w = left + cols * cell_w + (cols - 1) * gap
    h = top + rows * cell_h + (rows - 1) * gap
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        small = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()

    col_names = ["CST reference", "Full SPhyR", "Ablated", "Error increase"] if with_error else ["CST reference", "Full SPhyR", "Ablated"]
    row_names = ["Port vicinity", "Boundary artefact", "Hotspot / gradient"]
    if annotated:
        for c, label in enumerate(col_names):
            x = left + c * (cell_w + gap) + cell_w // 2
            draw.text((x, 23), label, fill=(20, 20, 20), font=font, anchor="mm")
        for r, label in enumerate(row_names):
            y = top + r * (cell_h + gap) + cell_h // 2
            draw.text((10, y - 8), label, fill=(20, 20, 20), font=font, anchor="lm")
            draw.text((10, y + 13), f"sample {SAMPLE_ID:06d}", fill=(92, 92, 92), font=small, anchor="lm")

    for r in range(rows):
        for c in range(cols):
            x = left + c * (cell_w + gap)
            y = top + r * (cell_h + gap)
            canvas.paste(imgs[r][c], (x, y))
            if annotated:
                draw.rectangle((x, y, x + cell_w - 1, y + cell_h - 1), outline=(38, 38, 38), width=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, dpi=(DPI, DPI))


def read_metric_row(csv_path: Path, sample_id: int) -> Dict[str, str]:
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if int(float(row.get("sim_id", "-1"))) == sample_id:
                return dict(row)
    return {}


def main() -> None:
    global SAMPLE_ID, OUT_ROOT
    args = parse_args()
    SAMPLE_ID = int(args.sample_id)
    OUT_ROOT = args.out_dir or (REPO_ROOT / "论文写作" / f"fig4a_representative_sample{SAMPLE_ID:06d}_20260520")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    full_data = load_prediction(FULL_CHECKPOINT)
    abl_data = load_prediction(ABLATION_CHECKPOINT)
    gt = np.asarray(full_data["gt_ez"], dtype=np.float32)
    full = np.asarray(full_data["pred_ez"], dtype=np.float32)
    ablated = np.asarray(abl_data["pred_ez"], dtype=np.float32)
    excitation = np.asarray(full_data["excitation"], dtype=np.float32)

    rows = select_rows(gt, full, ablated, excitation)
    clean_paths: List[List[Path]] = []
    ann_paths: List[List[Path]] = []
    clean_err_paths: List[List[Path]] = []
    ann_err_paths: List[List[Path]] = []
    meta_rows: List[Dict[str, object]] = []

    for r, row in enumerate(rows, start=1):
        layer = int(row["layer"])
        center = tuple(row["center"])  # type: ignore[arg-type]
        size = int(row["size"])
        ref_crop = crop2d(gt, layer, center, size)
        full_crop = crop2d(full, layer, center, size)
        abl_crop = crop2d(ablated, layer, center, size)
        full_err = np.abs(full_crop - ref_crop)
        abl_err = np.abs(abl_crop - ref_crop)
        err_inc = np.maximum(abl_err - full_err, 0.0)
        vmax = robust_max(ref_crop, full_crop, abl_crop)
        evmax = robust_max(err_inc, percentile=99.2)
        names = [
            ("reference", ref_crop, FIELD_CMAP, 0.0, vmax, False),
            ("full_sphyr", full_crop, FIELD_CMAP, 0.0, vmax, False),
            ("wo_physics_guidance", abl_crop, FIELD_CMAP, 0.0, vmax, True),
            ("error_increase", err_inc, ERROR_CMAP, 0.0, evmax, True),
        ]
        row_clean: List[Path] = []
        row_ann: List[Path] = []
        for name, arr, cmap, vmin, vmax_i, hl in names:
            clean = OUT_ROOT / "individual_panels" / "clean" / f"row{r}_{name}.png"
            ann = OUT_ROOT / "individual_panels" / "annotated" / f"row{r}_{name}.png"
            title = f"{row['label']} L{layer + 1:02d}"
            show_contour = name != "error_increase"
            save_map(
                arr,
                ref_crop,
                clean,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax_i,
                clean=True,
                highlight=False,
                show_contour=show_contour,
            )
            save_map(
                arr,
                ref_crop,
                ann,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax_i,
                title=title,
                clean=False,
                highlight=hl,
                show_contour=show_contour,
            )
            row_clean.append(clean)
            row_ann.append(ann)
        clean_paths.append(row_clean[:3])
        ann_paths.append(row_ann[:3])
        clean_err_paths.append(row_clean)
        ann_err_paths.append(row_ann)
        save_colorbar(OUT_ROOT / "shared_colorbars" / f"row{r}_field_viridis.png", FIELD_CMAP, 0.0, vmax, "|Ez|")
        save_colorbar(OUT_ROOT / "shared_colorbars" / f"row{r}_error_increase_reds.png", ERROR_CMAP, 0.0, evmax, "excess |error|")
        meta_rows.append(
            {
                "row": r,
                "failure_mode": row["label"],
                "sample_id": SAMPLE_ID,
                "layer": f"L{layer + 1:02d}",
                "center_x": center[0],
                "center_y": center[1],
                "crop_size_px": size,
                "field_vmax": f"{vmax:.8g}",
                "error_increase_vmax": f"{evmax:.8g}",
                "selection_note": row["note"],
            }
        )

    assemble_grid(clean_paths, OUT_ROOT / f"fig4a_sample{SAMPLE_ID:06d}_nc_3col_clean.png", with_error=False, annotated=False)
    assemble_grid(clean_paths, OUT_ROOT / f"fig4a_sample{SAMPLE_ID:06d}_nc_3col_annotated.png", with_error=False, annotated=True)
    assemble_grid(clean_err_paths, OUT_ROOT / f"fig4a_sample{SAMPLE_ID:06d}_nc_4col_error_clean.png", with_error=True, annotated=False)
    assemble_grid(clean_err_paths, OUT_ROOT / f"fig4a_sample{SAMPLE_ID:06d}_nc_4col_error_annotated.png", with_error=True, annotated=True)

    # Matplotlib/Pillow PDF export is enough for vector-aware layout tools to place the raster at 300 DPI.
    for png in [
        f"fig4a_sample{SAMPLE_ID:06d}_nc_3col_clean.png",
        f"fig4a_sample{SAMPLE_ID:06d}_nc_3col_annotated.png",
        f"fig4a_sample{SAMPLE_ID:06d}_nc_4col_error_clean.png",
        f"fig4a_sample{SAMPLE_ID:06d}_nc_4col_error_annotated.png",
    ]:
        from PIL import Image

        img = Image.open(OUT_ROOT / png).convert("RGB")
        img.save(OUT_ROOT / png.replace(".png", ".pdf"), resolution=DPI)

    with (OUT_ROOT / "crop_selection.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)

    full_metrics = read_metric_row(
        REPO_ROOT
        / "runs"
        / "hybrid_2d3d"
        / "final"
        / "port1_shape_first_r1_20260519_104511"
        / "predictions"
        / "stage2_light_physics_test_gallery"
        / "metrics"
        / "candidate_rank.csv",
        SAMPLE_ID,
    )
    abl_metrics = read_metric_row(
        REPO_ROOT
        / "runs"
        / "hybrid_2d3d"
        / "port1_ablation_joint_nophysics_nomv_20260514_233011"
        / "predictions"
        / "test_gallery_port1_best_20260515"
        / "metrics"
        / "candidate_rank.csv",
        SAMPLE_ID,
    )
    with (OUT_ROOT / "model_metric_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = [
            "model",
            "checkpoint",
            "field_rmse_4ch_norm",
            "field_ssim_4ch_norm",
            "ez_mag_pearson",
            "ez_hotspot_iou_top10",
            "s_rmse_complex",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "model": "Full SPhyR",
                "checkpoint": str(FULL_CHECKPOINT),
                **{k: full_metrics.get(k, "") for k in fields if k not in {"model", "checkpoint"}},
            }
        )
        writer.writerow(
            {
                "model": "w/o physics guidance",
                "checkpoint": str(ABLATION_CHECKPOINT),
                **{k: abl_metrics.get(k, "") for k in fields if k not in {"model", "checkpoint"}},
            }
        )

    (OUT_ROOT / "README.md").write_text(
        f"# Representative Fig. 4a ablation panel, sample {SAMPLE_ID:06d}\n\n"
        "This folder contains a cleaner, Nature-style alternative to the initial sample 005497 local ablation panel.\n\n"
        f"## Why sample {SAMPLE_ID:06d}\n"
        "- It has a matching Full SPhyR prediction and a true ablated prediction from `port1_ablation_joint_nophysics_nomv_20260514_233011`.\n"
        "- This makes the comparison more defensible than hand-crafted single-factor ablation placeholders.\n\n"
        "## Main files\n"
        f"- `fig4a_sample{SAMPLE_ID:06d}_nc_3col_annotated.png/.pdf`: CST / Full SPhyR / ablated model, annotated.\n"
        f"- `fig4a_sample{SAMPLE_ID:06d}_nc_3col_clean.png/.pdf`: same panel without row/column text.\n"
        f"- `fig4a_sample{SAMPLE_ID:06d}_nc_4col_error_annotated.png/.pdf`: adds an excess-error column to make the failure modes more visible.\n"
        "- `individual_panels/*`: all panels exported separately at 300 DPI.\n"
        "- `shared_colorbars/*`: per-row shared field and excess-error color bars.\n"
        "- `crop_selection.csv`: selected layer/crop coordinates and color scales.\n"
        "- `model_metric_comparison.csv`: full vs ablated metrics from existing galleries.\n\n"
        "## Interpretation note\n"
        "The third column uses an actual no-physics ablated checkpoint, not independent single-factor "
        "`w/o S-boundary`, `w/o Maxwell`, or `w/o spatial refinement` checkpoints. The row labels therefore "
        "describe visible failure modes, while the ablation condition should be cited as `w/o physics guidance` "
        "unless true single-factor checkpoints are substituted later.\n",
        encoding="utf-8",
    )
    print(f"wrote: {OUT_ROOT}")


if __name__ == "__main__":
    main()
