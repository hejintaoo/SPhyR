import argparse
import sys
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from export_fig6_cst_reference_from_csv import (  # noqa: E402
    COPPER_DISPLAY_LABELS,
    _load_case_fields,
    _load_csv_aligned_geometry,
)


PAPER_DIR = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c"
ARCHIVE_DIR = REPO_ROOT / "\u91cd\u8981\u8d44\u6599\u5f52\u6863\u76ee\u5f55"
DEFAULT_CSV_ROOT = ARCHIVE_DIR / "first_line_Ez_Hy_CSV_6GHz"
DEFAULT_SAMPLE_ROOT = PAPER_DIR / "fig6_rf1_control_sphyr_samples_20260527"
DEFAULT_SOURCE_ROOT = Path("fabricated_cst_projects")
DEFAULT_PRED_ROOT = PAPER_DIR / "fig6_rf1_control_sphyr_predictions_calibrated_20260527"
DEFAULT_OUT_ROOT = PAPER_DIR / "fig6_rf1_control_sphyr_predictions_calibrated_20260527"
DEFAULT_RUN_DIR = "01_original_rf1_6ghz"
DEFAULT_SAMPLE_ID = 960000
DEFAULT_CASE_NAME = "rf1_differential_straight_control"


def _field_magnitude(field: torch.Tensor, component: str) -> np.ndarray:
    if component == "ez":
        arr = torch.sqrt(field[:, 0].pow(2) + field[:, 1].pow(2) + 1.0e-12)
    elif component == "hy":
        arr = torch.sqrt(field[:, 2].pow(2) + field[:, 3].pow(2) + 1.0e-12)
    else:
        raise ValueError(component)
    return arr.detach().cpu().numpy().astype(np.float32)


def _robust_vmax(layers: List[np.ndarray], percentile: float = 99.5) -> float:
    values = np.concatenate([np.asarray(layer, dtype=np.float32).ravel() for layer in layers])
    return max(float(np.percentile(values, percentile)), 1.0e-8)


def _save_grid(
    geometry: np.ndarray,
    ez_maps: np.ndarray,
    hy_maps: np.ndarray,
    path: Path,
    dpi: int,
    *,
    case_name: str,
) -> None:
    ez_vmax = _robust_vmax([ez_maps[idx] for idx in range(ez_maps.shape[0])])
    hy_vmax = _robust_vmax([hy_maps[idx] for idx in range(hy_maps.shape[0])])
    fig, axes = plt.subplots(3, 4, figsize=(9.0, 6.4), squeeze=False)
    for idx in range(4):
        axes[0, idx].imshow((geometry[idx] > 0.5).astype(np.float32), cmap="gray", origin="upper", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[1, idx].imshow(ez_maps[idx], cmap="viridis", origin="upper", vmin=0.0, vmax=ez_vmax, interpolation="nearest")
        axes[2, idx].imshow(hy_maps[idx], cmap="magma", origin="upper", vmin=0.0, vmax=hy_vmax, interpolation="nearest")
        axes[0, idx].set_title(COPPER_DISPLAY_LABELS[idx], fontsize=9)
    axes[0, 0].set_ylabel("Geometry", fontsize=9)
    axes[1, 0].set_ylabel("SPhyR |Ez|", fontsize=9)
    axes[2, 0].set_ylabel("SPhyR |Hy|", fontsize=9)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(f"{case_name}, CST-aligned geometry", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _save_panel(array: np.ndarray, path: Path, cmap: str, vmax: float, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(2.0, 2.0))
    axis.imshow(array, cmap=cmap, origin="upper", vmin=0.0, vmax=float(vmax), interpolation="nearest")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)


def _save_individual_panels(
    geometry: np.ndarray,
    ez_maps: np.ndarray,
    hy_maps: np.ndarray,
    out_root: Path,
    dpi: int,
    *,
    sample_id: int,
    case_name: str,
) -> None:
    ez_vmax = _robust_vmax([ez_maps[idx] for idx in range(ez_maps.shape[0])])
    hy_vmax = _robust_vmax([hy_maps[idx] for idx in range(hy_maps.shape[0])])
    panel_dir = out_root / "individual_panels_aligned_geometry"
    for idx, label in enumerate(COPPER_DISPLAY_LABELS):
        safe_label = label.replace(" ", "_")
        _save_panel(
            (geometry[idx] > 0.5).astype(np.float32),
            panel_dir / f"sample_{sample_id:06d}_{case_name}_{safe_label}_Geometry_cst_aligned.png",
            "gray",
            1.0,
            dpi,
        )
        _save_panel(
            ez_maps[idx],
            panel_dir / f"sample_{sample_id:06d}_{case_name}_{safe_label}_Ez_prediction_cst_aligned_geometry.png",
            "viridis",
            ez_vmax,
            dpi,
        )
        _save_panel(
            hy_maps[idx],
            panel_dir / f"sample_{sample_id:06d}_{case_name}_{safe_label}_Hy_prediction_cst_aligned_geometry.png",
            "magma",
            hy_vmax,
            dpi,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-render RF1 prediction grid with CST-aligned geometry.")
    parser.add_argument("--csv_root", type=Path, default=DEFAULT_CSV_ROOT)
    parser.add_argument("--sample_root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--source_root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--pred_root", type=Path, default=DEFAULT_PRED_ROOT)
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run_dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--sample_id", type=int, default=DEFAULT_SAMPLE_ID)
    parser.add_argument("--case_name", default=DEFAULT_CASE_NAME)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    stack, _, _ = _load_case_fields(args.csv_root / args.run_dir, int(args.image_size))
    geometry, _ = _load_csv_aligned_geometry(
        args.sample_root,
        args.source_root,
        int(args.sample_id),
        stack,
        int(args.image_size),
    )

    raw_path = args.pred_root / "raw_predictions" / f"sample_{int(args.sample_id):06d}_{args.case_name}.pt"
    payload = torch.load(raw_path, map_location="cpu", weights_only=False)
    field = payload["field_pred"].float()
    ez_maps = _field_magnitude(field, "ez")
    hy_maps = _field_magnitude(field, "hy")

    out_path = (
        args.out_root
        / "prediction_grids_aligned_geometry"
        / f"sample_{int(args.sample_id):06d}_{args.case_name}_prediction_grid_cst_aligned_geometry.png"
    )
    _save_grid(geometry, ez_maps, hy_maps, out_path, int(args.dpi), case_name=str(args.case_name))
    _save_individual_panels(
        geometry,
        ez_maps,
        hy_maps,
        args.out_root,
        int(args.dpi),
        sample_id=int(args.sample_id),
        case_name=str(args.case_name),
    )
    print(out_path)


if __name__ == "__main__":
    main()
