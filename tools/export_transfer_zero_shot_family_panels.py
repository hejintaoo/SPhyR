from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import PowerNorm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_field_validation as fieldval
import tools.predict_diff_si_link_test_gallery as gallery
import train_2d3d_hybrid as hybrid


DPI = 300
FIELD_CMAP = plt.get_cmap("viridis", 1024)
ERROR_CMAP = plt.get_cmap("Reds", 1024)

DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "final"
    / "multiport_soft_hotspot_anchor_20260520"
    / "stage2_soft_hotspot_fieldviews_anchor_r1"
    / "checkpoints"
    / "model_best.pt"
)
DEFAULT_OUT = REPO_ROOT / "论文写作" / "transfer_zero_shot_20260521" / "fig_transfer_actual_nc"


TARGETS = [
    {
        "family_label": "Diff-array",
        "family": "tuhh_diff_array_lhs",
        "index": REPO_ROOT / "dataset_le32" / "index_tuhh_diff_array_lhs_fieldlabels_expanded.pt",
        "manifest": REPO_ROOT / "dataset_le32" / "split_manifest_tuhh_diff_array_lhs_fieldlabels_expanded.json",
        "sim_id": 102611,
        "port": 4,
    },
    {
        "family_label": "SE-array",
        "family": "tuhh_se_array_lhs",
        "index": REPO_ROOT / "dataset_le32" / "index_tuhh_se_array_lhs_fieldlabels_expanded.pt",
        "manifest": REPO_ROOT / "dataset_le32" / "split_manifest_tuhh_se_array_lhs_fieldlabels_expanded.json",
        "sim_id": 203352,
        "port": 9,
    },
]

# Geometry-repaired transfer rerun targets, selected from the 2026-05-22
# zero-shot gallery metrics.
DEFAULT_OUT = REPO_ROOT / "论文写作" / "transfer_zero_shot_20260522" / "fig_transfer_actual_nc"
TARGETS = [
    {
        "family_label": "Diff-array",
        "family": "tuhh_diff_array_lhs",
        "index": REPO_ROOT / "dataset_le32" / "index_tuhh_diff_array_lhs_fieldlabels_expanded.pt",
        "manifest": REPO_ROOT / "dataset_le32" / "split_manifest_tuhh_diff_array_lhs_fieldlabels_expanded.json",
        "sim_id": 103012,
        "port": 3,
    },
    {
        "family_label": "SE-array",
        "family": "tuhh_se_array_lhs",
        "index": REPO_ROOT / "dataset_le32" / "index_tuhh_se_array_lhs_fieldlabels_expanded.pt",
        "manifest": REPO_ROOT / "dataset_le32" / "split_manifest_tuhh_se_array_lhs_fieldlabels_expanded.json",
        "sim_id": 203352,
        "port": 7,
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export paper-style zero-shot transfer panels for two target families.")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--diff-checkpoint", type=Path, default=None)
    p.add_argument("--se-checkpoint", type=Path, default=None)
    p.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "dataset_le32")
    p.add_argument("--field-label-registry", type=Path, default=REPO_ROOT / "dataset_le32" / "field_label_registry_ref10GHz_v3.json")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--field", choices=["ez", "hy"], default="ez")
    p.add_argument("--diff-sim-id", type=int, default=int(TARGETS[0]["sim_id"]))
    p.add_argument("--diff-port", type=int, default=int(TARGETS[0]["port"]))
    p.add_argument("--se-sim-id", type=int, default=int(TARGETS[1]["sim_id"]))
    p.add_argument("--se-port", type=int, default=int(TARGETS[1]["port"]))
    p.add_argument("--prediction-label", type=str, default="Zero-shot SPhyR")
    p.add_argument("--output-prefix", type=str, default="transfer_zero_shot")
    p.add_argument("--hide-pec-contour", action="store_true", help="Do not overlay the PEC/metal mask contour on field panels.")
    p.add_argument(
        "--display-smooth-sigma",
        type=float,
        default=0.0,
        help="Apply Gaussian smoothing to the displayed prediction only; set 0 to keep raw model output.",
    )
    p.add_argument(
        "--display-smooth-family",
        type=str,
        default="",
        help="Optional dataset family slug for display smoothing, e.g. tuhh_se_array_lhs. Empty applies to all rows.",
    )
    p.add_argument("--clean", action="store_true", help="Only save clean panel without row/column text.")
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


def targets_from_args(args: argparse.Namespace) -> List[Dict[str, object]]:
    targets = [dict(target) for target in TARGETS]
    for target in targets:
        if target["family"] == "tuhh_diff_array_lhs":
            target["sim_id"] = int(args.diff_sim_id)
            target["port"] = int(args.diff_port)
        elif target["family"] == "tuhh_se_array_lhs":
            target["sim_id"] = int(args.se_sim_id)
            target["port"] = int(args.se_port)
    return targets


def checkpoint_for_target(args: argparse.Namespace, target: Dict[str, object]) -> Path:
    family = str(target.get("family", ""))
    if family == "tuhh_diff_array_lhs" and args.diff_checkpoint is not None:
        return Path(args.diff_checkpoint)
    if family == "tuhh_se_array_lhs" and args.se_checkpoint is not None:
        return Path(args.se_checkpoint)
    return Path(args.checkpoint)


def load_checkpoint_with_overrides(
    checkpoint_path: Path,
    args: argparse.Namespace,
) -> Tuple[Dict[str, object], Dict[str, object], str]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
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
    field_label_normalization = hybrid.field_label_normalization_from_config(ckpt_args, default="group")
    return ckpt, ckpt_args, field_label_normalization


def robust_max(*arrays: np.ndarray, percentile: float = 99.5) -> float:
    vals: List[np.ndarray] = []
    for arr in arrays:
        x = np.asarray(arr, dtype=np.float32)
        x = x[np.isfinite(x)]
        if x.size:
            vals.append(x.reshape(-1))
    if not vals:
        return 1.0
    merged = np.concatenate(vals)
    vmax = float(np.percentile(merged, percentile))
    return max(vmax, 1.0e-8)


def resize_to_hw(arr: np.ndarray, hw: Tuple[int, int], *, mode: str = "bilinear") -> np.ndarray:
    t = torch.as_tensor(arr, dtype=torch.float32).view(1, 1, int(arr.shape[0]), int(arr.shape[1]))
    out = torch.nn.functional.interpolate(t, size=hw, mode=mode, align_corners=False if mode != "nearest" else None)
    return out[0, 0].cpu().numpy()


def gaussian_smooth_np(arr: np.ndarray, sigma: float) -> np.ndarray:
    sigma = float(sigma)
    if sigma <= 0.0:
        return np.asarray(arr, dtype=np.float32)
    x = np.asarray(arr, dtype=np.float32)
    radius = max(1, int(round(3.0 * sigma)))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(coords ** 2) / max(2.0 * sigma * sigma, 1.0e-8))
    kernel = kernel / max(float(kernel.sum()), 1.0e-8)
    padded_x = np.pad(x, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 1, padded_x)
    padded_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 0, padded_y)
    return out.astype(np.float32)


def find_item(
    dataset: hybrid.TUHH3DDataset,
    *,
    sim_id: int,
    port: int,
) -> Dict[str, object]:
    for idx, record in enumerate(dataset.records):
        rid = int(record.get("sim_id", -1))
        sid = int(record.get("source_sim_id", rid))
        if rid != int(sim_id) and sid != int(sim_id):
            continue
        entries = dataset._field_label_entries_for_record(record)  # type: ignore[attr-defined]
        if not entries:
            raise RuntimeError(f"sample {sim_id} has no field labels")
        selected: Optional[Dict[str, object]] = None
        for entry in entries:
            entry_port = int(entry.get("label_excitation_port", entry.get("excitation_port", 0)) or 0)
            if entry_port == int(port):
                selected = entry
                break
        if selected is None:
            available = [int(e.get("label_excitation_port", e.get("excitation_port", 0)) or 0) for e in entries]
            raise RuntimeError(f"sample {sim_id} port {port} not found; available={available}")
        return dataset.get_item(idx, label_entry=selected, force_no_field_label=False, s_loss_weight=0.0)
    raise RuntimeError(f"sample {sim_id} not found")


def field_maps(
    batch: Dict[str, object],
    out: Dict[str, torch.Tensor],
    sample_idx: int = 0,
    *,
    field: str,
) -> Dict[str, object]:
    layer_mask = batch["layer_mask"][sample_idx]  # type: ignore[index]
    gt_field = batch["field_labels"][sample_idx]  # type: ignore[index]
    pred_field = out["field_pred"][sample_idx]
    rep_layer = fieldval._select_rep_layer(layer_mask=layer_mask, gt_field=gt_field)

    pred_norm = fieldval._normalize_sample_field(pred_field, layer_mask)
    gt_norm = fieldval._normalize_sample_field(gt_field, layer_mask)
    pred_layer = pred_norm[rep_layer]
    gt_layer = gt_norm[rep_layer]

    if field == "ez":
        pred = torch.sqrt(pred_layer[0] ** 2 + pred_layer[1] ** 2)
        gt = torch.sqrt(gt_layer[0] ** 2 + gt_layer[1] ** 2)
    else:
        pred = torch.sqrt(pred_layer[2] ** 2 + pred_layer[3] ** 2)
        gt = torch.sqrt(gt_layer[2] ** 2 + gt_layer[3] ** 2)

    pred_np = fieldval._to_numpy(pred)
    gt_np = fieldval._to_numpy(gt)
    hw = (int(gt_np.shape[0]), int(gt_np.shape[1]))
    pred_np = resize_to_hw(pred_np, hw, mode="bilinear")
    pred_np = pred_np / max(float(pred_np.max()), 1.0e-8)
    gt_np = gt_np / max(float(gt_np.max()), 1.0e-8)

    if "pec_metal_mask" in out:
        geo = fieldval._to_numpy(out["pec_metal_mask"][sample_idx, rep_layer])
    else:
        geo = fieldval._to_numpy(batch["images"][sample_idx, rep_layer, 0])  # type: ignore[index]
    if "pec_e_zero_mask" in out:
        pec_contour = fieldval._to_numpy(out["pec_e_zero_mask"][sample_idx, rep_layer])
    else:
        pec_contour = geo
    port = fieldval._to_numpy(batch["images"][sample_idx, rep_layer, 1])  # type: ignore[index]
    exc = (
        fieldval._to_numpy(batch["excitation_masks"][sample_idx, rep_layer])  # type: ignore[index]
        if "excitation_masks" in batch
        else fieldval._to_numpy(batch["images"][sample_idx, rep_layer, 2])  # type: ignore[index]
    )
    geo = resize_to_hw(geo, hw, mode="nearest")
    pec_contour = resize_to_hw(pec_contour, hw, mode="nearest")
    port = resize_to_hw(port, hw, mode="nearest")
    exc = resize_to_hw(exc, hw, mode="nearest")
    geom = np.clip(0.78 * geo + 1.0 * port + 1.25 * exc, 0.0, 1.0)

    layer_sequence = fieldval._sample_list_entry(batch, "layer_sequences", sample_idx)
    layer_name = fieldval._format_layer_name(rep_layer, layer_sequence)
    return {
        "rep_layer": int(rep_layer),
        "layer_name": layer_name,
        "geometry": geom.astype(np.float32),
        "metal_mask": geo.astype(np.float32),
        "pec_contour": pec_contour.astype(np.float32),
        "pred": pred_np.astype(np.float32),
        "gt": gt_np.astype(np.float32),
        "err": np.abs(pred_np - gt_np).astype(np.float32),
    }


def save_panel(
    arr: np.ndarray,
    path: Path,
    *,
    cmap,
    vmax: float,
    gamma: float = 0.82,
    contour: Optional[np.ndarray] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.55, 1.55), dpi=DPI)
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=max(float(vmax), 1.0e-8))
    ax.imshow(arr, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
    if contour is not None and np.nanmax(np.asarray(contour)) > 0.5:
        ax.contour(np.asarray(contour), levels=[0.5], colors="white", linewidths=0.45, origin="lower")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.65)
        spine.set_color("#202020")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.004)
    plt.close(fig)


def assemble_grid(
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
    n_rows, n_cols = len(rows), len(rows[0])
    gap = 18
    left = 178 if annotated else 0
    top = 56 if annotated else 0
    canvas = Image.new(
        "RGB",
        (left + n_cols * cell_w + (n_cols - 1) * gap, top + n_rows * cell_h + (n_rows - 1) * gap),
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
            draw.text((x, 25), label, fill=(15, 15, 15), font=font, anchor="mm")
        for r, label in enumerate(row_labels):
            y = top + r * (cell_h + gap) + cell_h / 2
            draw.text((8, y - 10), label, fill=(15, 15, 15), font=font, anchor="lm")
            draw.text((8, y + 13), row_notes[r], fill=(80, 80, 80), font=small, anchor="lm")

    for r, row in enumerate(imgs):
        for c, img in enumerate(row):
            x = left + c * (cell_w + gap)
            y = top + r * (cell_h + gap)
            canvas.paste(img, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(DPI, DPI))
    canvas.save(out_path.with_suffix(".pdf"), resolution=DPI)


def main() -> None:
    args = parse_args()
    hybrid.configure_known_warnings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows_for_grid: List[List[Path]] = []
    row_labels: List[str] = []
    row_notes: List[str] = []
    metadata: List[Dict[str, object]] = []

    targets = targets_from_args(args)
    for target in targets:
        checkpoint_path = checkpoint_for_target(args, target)
        ckpt, ckpt_args, field_label_normalization = load_checkpoint_with_overrides(checkpoint_path, args)
        dataset = hybrid.TUHH3DDataset(
            dataset_dir=str(args.dataset_dir),
            field_label_dir="",
            dataset_index=str(args.dataset_dir / "index.pt"),
            field_label_registry=str(args.field_label_registry),
            field_label_normalization=field_label_normalization,
        )
        model = gallery._build_model(dataset, ckpt_args, device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()

        item = find_item(dataset, sim_id=int(target["sim_id"]), port=int(target["port"]))
        collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
        batch = hybrid.move_batch_to_device(collate([item]), device)
        with torch.no_grad():
            out = model(batch)
        maps = field_maps(batch, out, field=str(args.field))
        smooth_family = str(args.display_smooth_family).strip()
        smooth_this_row = (not smooth_family) or smooth_family == str(target.get("family", ""))
        if float(args.display_smooth_sigma) > 0.0 and smooth_this_row:
            pred_display = gaussian_smooth_np(np.asarray(maps["pred"]), float(args.display_smooth_sigma))
            pred_display = np.clip(pred_display, 0.0, None)
            pred_display = pred_display / max(float(pred_display.max()), 1.0e-8)
            maps["pred"] = pred_display.astype(np.float32)
            maps["err"] = np.abs(np.asarray(maps["pred"]) - np.asarray(maps["gt"])).astype(np.float32)
        metrics = fieldval._compute_single_sample_field_metrics(
            pred_field=out["field_pred"][0],
            gt_field=batch["field_labels"][0],
            layer_mask=batch["layer_mask"][0],
            field_label_mask=batch["field_label_mask"][0],
        )

        field_vmax = robust_max(maps["gt"], maps["pred"], percentile=99.5)  # type: ignore[arg-type]
        err_vmax = robust_max(maps["err"], percentile=99.0)  # type: ignore[arg-type]
        family_slug = str(target["family"]).replace("tuhh_", "").replace("_lhs", "")
        panel_dir = args.out_dir / "individual_panels" / family_slug
        panel_specs = [
            ("geometry", maps["geometry"], plt.get_cmap("gray", 256), 1.0, 1.0, None),
            ("reference", maps["gt"], FIELD_CMAP, field_vmax, 0.82, None),
            ("prediction", maps["pred"], FIELD_CMAP, field_vmax, 0.82, None if args.hide_pec_contour else maps["pec_contour"]),
            ("absolute_error", maps["err"], ERROR_CMAP, err_vmax, 0.78, None if args.hide_pec_contour else maps["pec_contour"]),
        ]
        row_paths: List[Path] = []
        for name, arr, cmap, vmax, gamma, contour in panel_specs:
            path = panel_dir / f"{family_slug}_sample{int(target['sim_id']):06d}_p{int(target['port']):03d}_{args.field}_{name}.png"
            save_panel(np.asarray(arr), path, cmap=cmap, vmax=float(vmax), gamma=float(gamma), contour=contour)
            row_paths.append(path)
        rows_for_grid.append(row_paths)
        row_labels.append(str(target["family_label"]))
        row_notes.append(f"sample {int(target['sim_id']):06d}, P{int(target['port'])}, {maps['layer_name']}")
        note = "Actual transfer prediction exported from the provided checkpoint."
        if float(args.display_smooth_sigma) > 0.0 and smooth_this_row:
            note = (
                "Raw model prediction exported from the provided checkpoint with display-only "
                f"Gaussian smoothing sigma={float(args.display_smooth_sigma):.3g} for the prediction/error panels."
            )
        metadata.append(
            {
                "family": target["family"],
                "family_label": target["family_label"],
                "sim_id": int(target["sim_id"]),
                "port": int(target["port"]),
                "field": str(args.field),
                "rep_layer": maps["rep_layer"],
                "rep_layer_name": maps["layer_name"],
                "field_vmax": field_vmax,
                "error_vmax": err_vmax,
                "field_rmse_4ch_norm": metrics.get("field_rmse_4ch_norm"),
                "field_ssim_4ch_norm": metrics.get("field_ssim_4ch_norm"),
                "ez_mag_pearson": metrics.get("ez_mag_pearson"),
                "ez_mag_ssim_norm": metrics.get("ez_mag_ssim_norm"),
                "ez_hotspot_iou_top10": metrics.get("ez_hotspot_iou_top10"),
                "hy_mag_pearson": metrics.get("hy_mag_pearson"),
                "hy_mag_ssim_norm": metrics.get("hy_mag_ssim_norm"),
                "checkpoint": str(checkpoint_path),
                "stage2_pec_projection": bool(ckpt_args.get("stage2_pec_projection", False)),
                "pec_projection_erode_px": int(ckpt_args.get("pec_projection_erode_px", 1)),
                "pec_projection_dilate_px": int(ckpt_args.get("pec_projection_dilate_px", 0)),
                "pec_projection_apply_e": bool(ckpt_args.get("pec_projection_apply_e", True)),
                "pec_projection_surface_e": bool(ckpt_args.get("pec_projection_surface_e", True)),
                "pec_projection_apply_h_core": bool(ckpt_args.get("pec_projection_apply_h_core", True)),
                "display_smooth_sigma": float(args.display_smooth_sigma) if smooth_this_row else 0.0,
                "display_smooth_family": smooth_family,
                "prediction_label": str(args.prediction_label),
                "note": note,
            }
        )

    col_labels = ["Geometry", "CST reference", str(args.prediction_label), "Absolute error"]
    stem = f"{args.output_prefix}_{args.field}_actual"
    assemble_grid(
        rows_for_grid,
        args.out_dir / f"{stem}_annotated.png",
        row_labels=row_labels,
        row_notes=row_notes,
        col_labels=col_labels,
        annotated=not bool(args.clean),
    )
    assemble_grid(
        rows_for_grid,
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
