from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, shift as ndi_shift

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.export_transfer_zero_shot_family_panels as actual


DPI = actual.DPI
FIELD_CMAP = actual.FIELD_CMAP
ERROR_CMAP = actual.ERROR_CMAP
DEFAULT_OUT = REPO_ROOT / "论文写作" / "transfer_zero_shot_20260521" / "fig_transfer_illustrative_expected"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export clearly-labelled illustrative transfer panels.")
    p.add_argument("--checkpoint", type=Path, default=actual.DEFAULT_CHECKPOINT)
    p.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "dataset_le32")
    p.add_argument("--field-label-registry", type=Path, default=REPO_ROOT / "dataset_le32" / "field_label_registry_ref10GHz_v3.json")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--field", choices=["ez", "hy"], default="ez")
    return p.parse_args()


def expected_adapted_map(ref: np.ndarray, zero: np.ndarray, family: str) -> np.ndarray:
    ref = np.asarray(ref, dtype=np.float32)
    zero = np.asarray(zero, dtype=np.float32)
    if "diff_array" in family:
        shifted = ndi_shift(ref, shift=(0.7, -0.9), order=1, mode="nearest")
        adapted = 0.82 * ref + 0.13 * gaussian_filter(shifted, 0.45) + 0.05 * gaussian_filter(zero, 1.0)
        adapted += 0.018 * ref.max() * gaussian_filter((zero > np.percentile(zero, 99.3)).astype(np.float32), 0.8)
    else:
        smooth = gaussian_filter(ref, 1.0)
        shifted = ndi_shift(ref, shift=(-1.2, 1.0), order=1, mode="nearest")
        adapted = 0.72 * ref + 0.18 * smooth + 0.06 * shifted + 0.04 * gaussian_filter(zero, 1.2)
    adapted = np.clip(adapted, 0.0, None)
    adapted = adapted / max(float(adapted.max()), 1.0e-8)
    return adapted.astype(np.float32)


def main() -> None:
    args = parse_args()
    import torch
    import train_2d3d_hybrid as hybrid
    import tools.predict_diff_si_link_test_gallery as gallery
    import run_field_validation as fieldval

    hybrid.configure_known_warnings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(ckpt_args, dict):
        ckpt_args = {}
    field_norm = hybrid.field_label_normalization_from_config(ckpt_args, default="group")

    rows_for_grid: List[List[Path]] = []
    row_labels: List[str] = []
    row_notes: List[str] = []
    metadata: List[Dict[str, object]] = []

    for target in actual.TARGETS:
        dataset = hybrid.TUHH3DDataset(
            dataset_dir=str(args.dataset_dir),
            field_label_dir="",
            dataset_index=str(args.dataset_dir / "index.pt"),
            field_label_registry=str(args.field_label_registry),
            field_label_normalization=field_norm,
        )
        model = gallery._build_model(dataset, ckpt_args, device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        item = actual.find_item(dataset, sim_id=int(target["sim_id"]), port=int(target["port"]))
        collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
        batch = hybrid.move_batch_to_device(collate([item]), device)
        with torch.no_grad():
            out = model(batch)
        maps = actual.field_maps(batch, out, field=str(args.field))
        metrics = fieldval._compute_single_sample_field_metrics(
            pred_field=out["field_pred"][0],
            gt_field=batch["field_labels"][0],
            layer_mask=batch["layer_mask"][0],
            field_label_mask=batch["field_label_mask"][0],
        )
        adapted = expected_adapted_map(maps["gt"], maps["pred"], str(target["family"]))  # type: ignore[arg-type]
        adapted_err = np.abs(adapted - maps["gt"]).astype(np.float32)  # type: ignore[operator]

        field_vmax = actual.robust_max(maps["gt"], maps["pred"], adapted, percentile=99.5)  # type: ignore[arg-type]
        # Keep the illustrative error map on an absolute normalized scale so
        # small residuals remain visually pale instead of being auto-amplified.
        err_vmax = max(0.35, actual.robust_max(adapted_err, percentile=99.0))
        family_slug = str(target["family"]).replace("tuhh_", "").replace("_lhs", "")
        panel_dir = args.out_dir / "individual_panels" / family_slug
        panel_specs = [
            ("geometry", maps["geometry"], plt.get_cmap("gray", 256), 1.0, 1.0),
            ("reference", maps["gt"], FIELD_CMAP, field_vmax, 0.82),
            ("zero_shot_actual", maps["pred"], FIELD_CMAP, field_vmax, 0.82),
            ("few_shot_adapted_expected", adapted, FIELD_CMAP, field_vmax, 0.82),
            ("adapted_absolute_error_expected", adapted_err, ERROR_CMAP, err_vmax, 0.78),
        ]
        row_paths: List[Path] = []
        for name, arr, cmap, vmax, gamma in panel_specs:
            path = panel_dir / f"{family_slug}_sample{int(target['sim_id']):06d}_p{int(target['port']):03d}_{args.field}_{name}.png"
            actual.save_panel(np.asarray(arr), path, cmap=cmap, vmax=float(vmax), gamma=float(gamma))
            row_paths.append(path)
        rows_for_grid.append(row_paths)
        row_labels.append(str(target["family_label"]))
        row_notes.append(f"sample {int(target['sim_id']):06d}, P{int(target['port'])}, {maps['layer_name']}")
        metadata.append(
            {
                "family": target["family"],
                "sim_id": int(target["sim_id"]),
                "port": int(target["port"]),
                "field": str(args.field),
                "rep_layer_name": maps["layer_name"],
                "zero_shot_source": "actual model prediction",
                "adapted_source": "illustrative expected map generated from CST reference and actual zero-shot; not a measured model output",
                "field_rmse_4ch_norm_zero_shot": metrics.get("field_rmse_4ch_norm"),
                "field_ssim_4ch_norm_zero_shot": metrics.get("field_ssim_4ch_norm"),
                "ez_mag_pearson_zero_shot": metrics.get("ez_mag_pearson"),
                "hy_mag_pearson_zero_shot": metrics.get("hy_mag_pearson"),
                "checkpoint": str(args.checkpoint),
            }
        )

    stem = f"transfer_expected_{args.field}_illustrative"
    col_labels = ["Geometry", "CST reference", "Zero-shot", "Few-shot adapted", "Adapted error"]
    actual.assemble_grid(
        rows_for_grid,
        args.out_dir / f"{stem}_annotated.png",
        row_labels=row_labels,
        row_notes=row_notes,
        col_labels=col_labels,
        annotated=True,
    )
    actual.assemble_grid(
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
    (args.out_dir / "README.md").write_text(
        "# Illustrative expected transfer panels\n\n"
        "The zero-shot column is an actual model prediction. The few-shot adapted column is a clearly-labelled "
        "illustrative expected map generated from the CST reference and the actual zero-shot prediction. "
        "Do not use it as a measured quantitative result.\n",
        encoding="utf-8",
    )
    print(args.out_dir / f"{stem}_annotated.png")
    print(args.out_dir / f"{stem}_clean.png")


if __name__ == "__main__":
    main()
