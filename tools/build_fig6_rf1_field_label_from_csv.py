import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from export_fig6_cst_reference_from_csv import (  # noqa: E402
    COPPER_DISPLAY_LABELS,
    COPPER_LAYER_IDS,
    _load_csv_aligned_geometry,
    _read_stack,
)


PAPER_DIR = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c"
ARCHIVE_DIR = REPO_ROOT / "\u91cd\u8981\u8d44\u6599\u5f52\u6863\u76ee\u5f55"
DEFAULT_CSV_ROOT = ARCHIVE_DIR / "first_line_Ez_Hy_CSV_6GHz"
DEFAULT_SAMPLE_ROOT = PAPER_DIR / "fig6_rf1_control_sphyr_samples_20260527"
DEFAULT_OUT_ROOT = PAPER_DIR / "fig6_rf1_control_field_labels_20260527"
DEFAULT_SOURCE_ROOT = Path("fabricated_cst_projects")
DEFAULT_RUN_DIR = "01_original_rf1_6ghz"
DEFAULT_SAMPLE_ID = 960000
DEFAULT_CASE_NAME = "rf1_differential_straight_control"


CSV_COLUMNS = {
    "ez_re": 3,
    "ez_im": 4,
    "hy_re": 3,
    "hy_im": 4,
}


def _resize_map(array: np.ndarray, size: int) -> np.ndarray:
    image = Image.fromarray(array.astype(np.float32), mode="F")
    resized = image.resize((int(size), int(size)), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def _read_component_map(csv_path: Path, nx: int, ny: int, image_size: int, use_col: int) -> np.ndarray:
    values = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(int(use_col),), dtype=np.float32)
    if values.size != int(nx) * int(ny):
        raise ValueError(f"Unexpected CSV grid size for {csv_path}: {values.size} != {nx}x{ny}")
    native = values.reshape(int(ny), int(nx))
    oriented = np.flipud(native)
    return _resize_map(oriented, int(image_size))


def _load_complex_copper_tensor(case_dir: Path, image_size: int) -> torch.Tensor:
    stack = _read_stack(case_dir / "layer_stack.csv")
    rows_by_id: Dict[str, Dict[str, object]] = {
        f"{int(row['index']):02d}_{str(row['id']).upper()}": row for row in stack
    }
    layers: List[torch.Tensor] = []
    for layer_id in COPPER_LAYER_IDS:
        row = rows_by_id[layer_id]
        nx = int(row["grid_nx"])
        ny = int(row["grid_ny"])
        ez_path = case_dir / f"{layer_id}_Ez.csv"
        hy_path = case_dir / f"{layer_id}_Hy.csv"
        channels = [
            _read_component_map(ez_path, nx, ny, image_size, CSV_COLUMNS["ez_re"]),
            _read_component_map(ez_path, nx, ny, image_size, CSV_COLUMNS["ez_im"]),
            _read_component_map(hy_path, nx, ny, image_size, CSV_COLUMNS["hy_re"]),
            _read_component_map(hy_path, nx, ny, image_size, CSV_COLUMNS["hy_im"]),
        ]
        layers.append(torch.from_numpy(np.stack(channels, axis=0)))
    return torch.stack(layers, dim=0).float()


def _apply_pec_mask(tensor: torch.Tensor, geometry: np.ndarray) -> torch.Tensor:
    masked = tensor.clone()
    for layer_idx in range(min(masked.shape[0], geometry.shape[0])):
        metal = torch.from_numpy((geometry[layer_idx] > 0.5).astype(np.bool_))
        masked[layer_idx, :, metal] = 0.0
    return masked


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RF1 Fig.6 field labels from CST Ez/Hy CSV exports.")
    parser.add_argument("--csv_root", type=Path, default=DEFAULT_CSV_ROOT)
    parser.add_argument("--sample_root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--source_root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run_dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--sample_id", type=int, default=DEFAULT_SAMPLE_ID)
    parser.add_argument("--case_name", default=DEFAULT_CASE_NAME)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--reference_freq_hz", type=float, default=6.0e9)
    parser.add_argument("--label_excitation_port", type=int, default=1)
    args = parser.parse_args()

    case_dir = args.csv_root / args.run_dir
    stack = _read_stack(case_dir / "layer_stack.csv")
    geometry, geometry_source = _load_csv_aligned_geometry(
        args.sample_root,
        args.source_root,
        int(args.sample_id),
        stack,
        int(args.image_size),
    )
    raw_tensor = _load_complex_copper_tensor(case_dir, int(args.image_size))
    masked_tensor = _apply_pec_mask(raw_tensor, geometry)

    label_dir = args.out_root / "field_labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    label_path = label_dir / f"sample_{int(args.sample_id):06d}.pt"
    payload = {
        "field_3d": masked_tensor,
        "field_3d_unmasked": raw_tensor,
        "sim_id": int(args.sample_id),
        "source_sim_id": int(args.sample_id),
        "case_name": str(args.case_name),
        "channels": ["EzRe", "EzIm", "HyRe", "HyIm"],
        "layer_ids": list(COPPER_LAYER_IDS),
        "layer_labels": list(COPPER_DISPLAY_LABELS),
        "reference_freq_hz": float(args.reference_freq_hz),
        "label_excitation_port": int(args.label_excitation_port),
        "source_csv_dir": str(case_dir.resolve()),
        "geometry_source": geometry_source,
        "pec_masked": True,
        "notes": [
            "Field tensor uses CST complex components resized to the SPhyR 128x128 copper-layer raster.",
            "Pixels inside rasterized conductor geometry are set to zero to match the reduced-field convention used by SPhyR.",
        ],
    }
    torch.save(payload, label_path)

    registry_path = args.out_root / "field_label_registry.json"
    registry = {
        "created_by": Path(__file__).name,
        "entries": [
            {
                "sim_id": int(args.sample_id),
                "source_sim_id": int(args.sample_id),
                "dataset_family": "fig6_rf1_control",
                "dataset_family_normalized": "fig6_rf1_control",
                "label_path": str(label_path.resolve()),
                "label_format": ".pt",
                "matched_on": "sim_id",
                "matched_sample_id": int(args.sample_id),
                "reference_freq_hz": float(args.reference_freq_hz),
                "label_excitation_port": int(args.label_excitation_port),
            }
        ],
    }
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")

    split_manifest_path = args.out_root / "split_manifest_train_only.json"
    split_manifest = {
        "split_mode": "single_sample_calibration",
        "splits": {"train": [int(args.sample_id)], "val": [], "test": []},
        "notes": [
            "The RF1 board is used only for sample-specific calibration/diagnostic visualization.",
            "Use the last or best-reconstruction checkpoint for prediction export.",
        ],
    }
    split_manifest_path.write_text(json.dumps(split_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "label_path": str(label_path.resolve()),
        "registry_path": str(registry_path.resolve()),
        "split_manifest_path": str(split_manifest_path.resolve()),
        "tensor_shape": list(masked_tensor.shape),
        "raw_abs_max": float(raw_tensor.abs().max().item()),
        "masked_abs_max": float(masked_tensor.abs().max().item()),
        "geometry_source": geometry_source,
    }
    (args.out_root / "rf1_field_label_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
