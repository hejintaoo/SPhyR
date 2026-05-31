from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.export_fig4a_overfit_diagnostic_nc as diag


SAMPLE_ID = 224
RUN_STAMP = "20260520_195051"
OUT_ROOT = REPO_ROOT / "论文写作" / "fig4a_real_overfit_ablation_nc_20260520"
FULL_MSE_OVERFIT = (
    REPO_ROOT
    / "runs/hybrid_2d3d/port1_routefix_overfit1_sample_000224_mse_only_20260518_205934/checkpoints/model_best.pt"
)
FULL_GUIDED_OVERFIT = (
    REPO_ROOT
    / f"runs/hybrid_2d3d/fig4a_overfit_sample_000224_full_guided_{RUN_STAMP}/checkpoints/model_best.pt"
)
ABLATION_CHECKPOINTS = {
    "wo_s_boundary": REPO_ROOT
    / f"runs/hybrid_2d3d/fig4a_overfit_sample_000224_wo_s_boundary_{RUN_STAMP}/checkpoints/model_best.pt",
    "wo_maxwell": REPO_ROOT
    / f"runs/hybrid_2d3d/fig4a_overfit_sample_000224_wo_maxwell_{RUN_STAMP}/checkpoints/model_best.pt",
    "wo_spatial_refine": REPO_ROOT
    / f"runs/hybrid_2d3d/fig4a_overfit_sample_000224_wo_spatial_refine_{RUN_STAMP}/checkpoints/model_best.pt",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export NC-style Fig. 4a from real overfit ablation checkpoints.")
    p.add_argument("--sample-id", type=int, default=SAMPLE_ID)
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    p.add_argument(
        "--full-source",
        choices=["mse_overfit", "guided_overfit"],
        default="mse_overfit",
        help="which checkpoint to use for the Full SPhyR column",
    )
    return p.parse_args()


def read_summary_metric(run_dir: Path) -> Dict[str, str]:
    path = run_dir / "reports" / "run_summary.md"
    if not path.exists():
        return {}
    out: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("- best_metric_value:"):
            out["best_metric_value"] = line.split("`")[1]
        elif line.startswith("- field_loss:"):
            out["field_loss"] = line.split("`")[1]
        elif line.startswith("- field_hotspot_iou:"):
            out["field_hotspot_iou"] = line.split("`")[1]
        elif line.startswith("- field_hotspot_recall:"):
            out["field_hotspot_recall"] = line.split("`")[1]
    return out


def run_dir_from_checkpoint(path: Path) -> Path:
    return path.parents[1]


def main() -> None:
    args = parse_args()
    diag.SAMPLE_ID = int(args.sample_id)
    out_root = args.out_dir / args.full_source
    out_root.mkdir(parents=True, exist_ok=True)

    full_ckpt = FULL_MSE_OVERFIT if args.full_source == "mse_overfit" else FULL_GUIDED_OVERFIT
    data = diag.load_prediction(args.sample_id, full_ckpt)
    gt = data["gt"]
    full = data["full"]
    rows = diag.select_rows(gt, data["excitation"])
    ablation_preds = {
        name: diag.load_prediction(args.sample_id, ckpt)["full"] for name, ckpt in ABLATION_CHECKPOINTS.items()
    }

    panel_rows: List[List[Path]] = []
    row_labels: List[str] = []
    meta: List[Dict[str, object]] = []
    for idx, row in enumerate(rows, start=1):
        abbr = str(row["abbr"])
        layer = int(row["layer"])
        center = tuple(row["center"])  # type: ignore[arg-type]
        size = int(row["size"])
        ref = diag.crop(gt, layer, center, size)
        pred = diag.crop(full, layer, center, size)
        ablated = diag.crop(ablation_preds[abbr], layer, center, size)
        err = np.abs(ablated - ref)
        field_vmax = diag.robust_max(ref, pred, ablated)
        err_vmax = diag.robust_max(err, percentile=99.0)
        row_title = {
            "wo_s_boundary": "w/o S-boundary",
            "wo_maxwell": "w/o Maxwell",
            "wo_spatial_refine": "w/o spatial refine",
        }[abbr]
        row_labels.append(row_title)
        panels = [
            ("reference", ref, diag.FIELD_CMAP, field_vmax),
            ("full_sphyr", pred, diag.FIELD_CMAP, field_vmax),
            (abbr, ablated, diag.FIELD_CMAP, field_vmax),
            ("absolute_error", err, diag.ERROR_CMAP, err_vmax),
        ]
        panel_paths: List[Path] = []
        for name, arr, cmap, vmax in panels:
            path = out_root / "individual_panels" / f"row{idx}_{name}.png"
            diag.save_map(arr, path, cmap=cmap, vmax=vmax)
            panel_paths.append(path)
        diag.save_colorbar(
            out_root / "shared_colorbars" / f"row{idx}_field_viridis.png",
            cmap=diag.FIELD_CMAP,
            vmax=field_vmax,
            label="normalized field magnitude",
        )
        diag.save_colorbar(
            out_root / "shared_colorbars" / f"row{idx}_absolute_error_reds.png",
            cmap=diag.ERROR_CMAP,
            vmax=err_vmax,
            label="absolute error",
        )
        panel_rows.append(panel_paths)
        meta.append(
            {
                "row": idx,
                "ablation": abbr,
                "sample_id": f"{args.sample_id:06d}",
                "layer": f"L{layer + 1:02d}",
                "center_x": center[0],
                "center_y": center[1],
                "crop_size_px": size,
                "field_vmax": f"{field_vmax:.8g}",
                "error_vmax": f"{err_vmax:.8g}",
                "full_checkpoint": str(full_ckpt),
                "ablation_checkpoint": str(ABLATION_CHECKPOINTS[abbr]),
            }
        )

    diag.assemble(
        panel_rows,
        out_root / f"fig4a_sample{args.sample_id:06d}_{args.full_source}_real_ablation_4col_clean.png",
        annotated=False,
        row_labels=row_labels,
    )
    diag.assemble(
        panel_rows,
        out_root / f"fig4a_sample{args.sample_id:06d}_{args.full_source}_real_ablation_4col_annotated.png",
        annotated=True,
        row_labels=row_labels,
    )
    with (out_root / "panel_metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta[0].keys()))
        writer.writeheader()
        writer.writerows(meta)

    summary = {
        "sample_id": f"{args.sample_id:06d}",
        "full_source": args.full_source,
        "full_checkpoint": str(full_ckpt),
        "full_metrics": read_summary_metric(run_dir_from_checkpoint(full_ckpt)),
        "ablation_checkpoints": {k: str(v) for k, v in ABLATION_CHECKPOINTS.items()},
        "ablation_metrics": {
            k: read_summary_metric(run_dir_from_checkpoint(v)) for k, v in ABLATION_CHECKPOINTS.items()
        },
    }
    (out_root / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "README.md").write_text(
        "# Fig. 4a real single-sample overfit ablation\n\n"
        f"- Sample: `{args.sample_id:06d}`\n"
        f"- Full column: `{args.full_source}` checkpoint.\n"
        "- Ablated column: independently trained single-sample ablation checkpoints from "
        "`launch_fig4a_overfit_ablation_models_20260520.ps1`.\n"
        "- Error column: absolute error between each ablated prediction and CST reference.\n\n"
        "This version is traceable to real checkpoints. Because it is single-sample overfit, caption it as a "
        "diagnostic single-sample ablation rather than a dataset-level quantitative ablation.\n",
        encoding="utf-8",
    )
    print(out_root)


if __name__ == "__main__":
    main()
