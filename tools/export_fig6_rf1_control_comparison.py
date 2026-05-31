import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from export_fig6_cst_reference_from_csv import (  # noqa: E402
    COPPER_DISPLAY_LABELS,
    COPPER_LAYER_IDS,
    _apply_geometry_mask,
    _load_case_fields,
    _load_csv_aligned_geometry,
)


DEFAULT_CSV_ROOT = REPO_ROOT / "重要资料归档目录" / "first_line_Ez_Hy_CSV_6GHz"
DEFAULT_SAMPLE_ROOT = REPO_ROOT / "论文写作" / "fig6_rf1_control_sphyr_samples_20260527"
DEFAULT_PRED_ROOT = REPO_ROOT / "论文写作" / "fig6_rf1_control_sphyr_predictions_20260527"
DEFAULT_OUT_ROOT = REPO_ROOT / "论文写作" / "fig6_rf1_control_comparison_20260527"
DEFAULT_SOURCE_ROOT = Path("fabricated_cst_projects")

RUN_DIR = "01_original_rf1_6ghz"
SAMPLE_ID = 960000
CASE_NAME = "rf1_differential_straight_control"


def _field_magnitude(field: torch.Tensor, component: str) -> np.ndarray:
    if component == "ez":
        arr = torch.sqrt(field[:, 0].pow(2) + field[:, 1].pow(2) + 1.0e-12)
    elif component == "hy":
        arr = torch.sqrt(field[:, 2].pow(2) + field[:, 3].pow(2) + 1.0e-12)
    else:
        raise ValueError(component)
    return arr.detach().cpu().numpy().astype(np.float32)


def _norm_layers(layers: List[np.ndarray], percentile: float = 99.5) -> List[np.ndarray]:
    values = np.concatenate([np.asarray(layer, dtype=np.float32).ravel() for layer in layers])
    vmax = max(float(np.percentile(values, percentile)), 1.0e-12)
    return [np.clip(np.asarray(layer, dtype=np.float32) / vmax, 0.0, 1.0) for layer in layers]


def _load_prediction(pred_root: Path) -> Tuple[np.ndarray, np.ndarray]:
    raw_path = pred_root / "raw_predictions" / f"sample_{SAMPLE_ID:06d}_{CASE_NAME}.pt"
    payload = torch.load(raw_path, map_location="cpu", weights_only=False)
    field = payload["field_pred"].float()
    return _field_magnitude(field, "ez"), _field_magnitude(field, "hy")


def _save_comparison_grid(
    geometry: np.ndarray,
    cst_ez: List[np.ndarray],
    cst_hy: List[np.ndarray],
    pred_ez: np.ndarray,
    pred_hy: np.ndarray,
    path: Path,
    dpi: int,
) -> None:
    cst_ez_n = _norm_layers(cst_ez)
    cst_hy_n = _norm_layers(cst_hy)
    pred_ez_n = _norm_layers([pred_ez[idx] for idx in range(pred_ez.shape[0])])
    pred_hy_n = _norm_layers([pred_hy[idx] for idx in range(pred_hy.shape[0])])

    row_labels = ("Geometry", "CST |Ez|", "SPhyR |Ez|", "CST |Hy|", "SPhyR |Hy|")
    fig, axes = plt.subplots(len(row_labels), 4, figsize=(9.0, 9.2), squeeze=False)
    for idx in range(4):
        axes[0, idx].imshow(geometry[idx], cmap="gray", origin="upper", vmin=0.0, vmax=1.0)
        axes[1, idx].imshow(cst_ez_n[idx], cmap="viridis", origin="upper", vmin=0.0, vmax=1.0)
        axes[2, idx].imshow(pred_ez_n[idx], cmap="viridis", origin="upper", vmin=0.0, vmax=1.0)
        axes[3, idx].imshow(cst_hy_n[idx], cmap="magma", origin="upper", vmin=0.0, vmax=1.0)
        axes[4, idx].imshow(pred_hy_n[idx], cmap="magma", origin="upper", vmin=0.0, vmax=1.0)
        axes[0, idx].set_title(COPPER_DISPLAY_LABELS[idx], fontsize=9)
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=9)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("RF1 differential straight-line control", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _save_active_layer_panel(
    geometry: np.ndarray,
    cst_ez: List[np.ndarray],
    cst_hy: List[np.ndarray],
    pred_ez: np.ndarray,
    pred_hy: np.ndarray,
    path: Path,
    dpi: int,
) -> None:
    layer_idx = 1
    cst_ez_n = _norm_layers([cst_ez[layer_idx]])[0]
    cst_hy_n = _norm_layers([cst_hy[layer_idx]])[0]
    pred_ez_n = _norm_layers([pred_ez[layer_idx]])[0]
    pred_hy_n = _norm_layers([pred_hy[layer_idx]])[0]
    panels = [
        (geometry[layer_idx], "Geometry", "gray"),
        (cst_ez_n, "CST |Ez|", "viridis"),
        (pred_ez_n, "SPhyR |Ez|", "viridis"),
        (cst_hy_n, "CST |Hy|", "magma"),
        (pred_hy_n, "SPhyR |Hy|", "magma"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(8.8, 2.1), squeeze=False)
    for axis, (array, title, cmap) in zip(axes[0], panels):
        axis.imshow(array, cmap=cmap, origin="upper", vmin=0.0, vmax=1.0)
        axis.set_title(title, fontsize=8.5)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render RF1 CST/SPhyR comparison panels for Fig.6 control board.")
    parser.add_argument("--csv_root", type=Path, default=DEFAULT_CSV_ROOT)
    parser.add_argument("--sample_root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--pred_root", type=Path, default=DEFAULT_PRED_ROOT)
    parser.add_argument("--source_root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    stack, ez_maps, hy_maps = _load_case_fields(args.csv_root / RUN_DIR, int(args.image_size))
    geometry, geometry_source = _load_csv_aligned_geometry(
        args.sample_root,
        args.source_root,
        SAMPLE_ID,
        stack,
        int(args.image_size),
    )
    cst_ez = [ez_maps[layer_id] for layer_id in COPPER_LAYER_IDS]
    cst_hy = [hy_maps[layer_id] for layer_id in COPPER_LAYER_IDS]
    cst_ez = _apply_geometry_mask(cst_ez, geometry)
    cst_hy = _apply_geometry_mask(cst_hy, geometry)
    pred_ez, pred_hy = _load_prediction(args.pred_root)

    grid_path = args.out_root / "rf1_control_cst_vs_sphyr_normalized_grid.png"
    active_path = args.out_root / "rf1_control_L02_active_layer_cst_vs_sphyr.png"
    _save_comparison_grid(geometry, cst_ez, cst_hy, pred_ez, pred_hy, grid_path, int(args.dpi))
    _save_active_layer_panel(geometry, cst_ez, cst_hy, pred_ez, pred_hy, active_path, int(args.dpi))

    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "rf1_control_comparison_metadata.json").write_text(
        json.dumps(
            {
                "case_name": CASE_NAME,
                "sample_id": SAMPLE_ID,
                "csv_root": str(args.csv_root),
                "sample_root": str(args.sample_root),
                "prediction_root": str(args.pred_root),
                "geometry_source": geometry_source,
                "normalization": "CST and SPhyR panels are independently normalized by robust 99.5th-percentile component scales for morphology comparison.",
                "outputs": {
                    "grid": str(grid_path),
                    "active_layer_panel": str(active_path),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(grid_path)
    print(active_path)


if __name__ == "__main__":
    main()
