import argparse
import csv
import json
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_CSV_ROOT = Path("重要资料归档目录") / "third_line_Ez_Hy_CSV_6GHz"
DEFAULT_SAMPLE_ROOT = Path("论文写作") / "fig6_cst_sphyr_samples_20260526"
DEFAULT_OUT_ROOT = Path("论文写作") / "fig6_cst_reference_from_csv_20260527"
DEFAULT_SOURCE_ROOT = Path("fabricated_cst_projects")

RUN_CASES = (
    ("01_original_rf5_6ghz", 960001, "rf5_surface_trace"),
    ("02_impedance_discontinuity_rf5_6ghz", 960002, "rf5_impedance_discontinuity"),
    ("03_crosstalk_rf5_6ghz", 960003, "rf5_crosstalk_or_return_path_variant"),
)

COPPER_LAYER_IDS = ("02_TOP_LAYER", "04_INNER_LAYER1", "06_INNER_LAYER2", "08_BOTTOM_LAYER")
COPPER_DISPLAY_LABELS = ("L01 Top", "L02 Inner1", "L03 Inner2", "L04 Bottom")
FULL_DISPLAY_LABELS = (
    "Top mask",
    "Top Cu",
    "Diel. 1",
    "Inner1 Cu",
    "Diel. 2",
    "Inner2 Cu",
    "Diel. 3",
    "Bottom Cu",
    "Bottom mask",
)

try:
    from build_fig6_cst_sphyr_samples import (
        CASE_SPECS as FIG6_CASE_SPECS,
        CONDUCTOR_LAYERS as ODB_CONDUCTOR_LAYERS,
        _draw_feature_layer as _draw_odb_feature_layer,
        _parse_layer_names_from_matrix,
        _read_tar_text,
    )
except Exception:  # pragma: no cover - keeps this renderer usable without ODB helpers.
    FIG6_CASE_SPECS = ()
    ODB_CONDUCTOR_LAYERS = ("top_layer", "inner_layer1", "inner_layer2", "bottom_layer")
    _draw_odb_feature_layer = None
    _parse_layer_names_from_matrix = None
    _read_tar_text = None


def _resize_map(array: np.ndarray, size: int) -> np.ndarray:
    image = Image.fromarray(array.astype(np.float32), mode="F")
    resized = image.resize((int(size), int(size)), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def _read_stack(stack_path: Path) -> List[Dict[str, object]]:
    with stack_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    for row in rows:
        row["index"] = int(row["index"])
        row["grid_nx"] = int(row["grid_nx"])
        row["grid_ny"] = int(row["grid_ny"])
        row["z_center_mm"] = float(row["z_center_mm"])
    return rows


def _read_field_map(csv_path: Path, nx: int, ny: int, image_size: int) -> np.ndarray:
    values = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(5,), dtype=np.float32)
    if values.size != int(nx) * int(ny):
        raise ValueError(f"Unexpected CSV grid size for {csv_path}: {values.size} != {nx}x{ny}")
    native = values.reshape(int(ny), int(nx))
    # CST export iterates y from ymin to ymax; model images use row 0 as ymax.
    oriented = np.flipud(native)
    return _resize_map(oriented, int(image_size))


def _load_case_fields(case_dir: Path, image_size: int) -> Tuple[List[Dict[str, object]], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    stack = _read_stack(case_dir / "layer_stack.csv")
    ez_maps: Dict[str, np.ndarray] = {}
    hy_maps: Dict[str, np.ndarray] = {}
    for row in stack:
        layer_id = f"{int(row['index']):02d}_{str(row['id']).upper()}"
        nx = int(row["grid_nx"])
        ny = int(row["grid_ny"])
        ez_maps[layer_id] = _read_field_map(case_dir / f"{layer_id}_Ez.csv", nx, ny, image_size)
        hy_maps[layer_id] = _read_field_map(case_dir / f"{layer_id}_Hy.csv", nx, ny, image_size)
    return stack, ez_maps, hy_maps


def _load_geometry(sample_root: Path, sample_id: int, image_size: int) -> np.ndarray:
    sample_path = sample_root / "samples" / f"sample_{int(sample_id):06d}.pt"
    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    geometry = sample["images"][:, 0].float().cpu().numpy().astype(np.float32)
    if geometry.shape[-2:] == (image_size, image_size):
        return geometry
    resized = [_resize_map(layer, image_size) for layer in geometry]
    return np.stack(resized, axis=0)


def _field_bounds_by_layer(stack: List[Dict[str, object]]) -> Dict[str, Tuple[float, float, float, float]]:
    bounds: Dict[str, Tuple[float, float, float, float]] = {}
    for row in stack:
        layer_id = f"{int(row['index']):02d}_{str(row['id']).upper()}"
        bounds[layer_id] = (
            float(row.get("xmin_mm", 0.0)),
            float(row.get("xmax_mm", 1.0)),
            float(row.get("ymin_mm", 0.0)),
            float(row.get("ymax_mm", 1.0)),
        )
    return bounds


def _resample_geometry_to_field_bounds(
    geometry: np.ndarray,
    source_bounds: Dict[str, float],
    dst_bounds: Tuple[float, float, float, float],
    image_size: int,
) -> np.ndarray:
    """Reproject a square ODB raster onto the CST CSV field-view bounds."""
    x_min = float(source_bounds["x_min"])
    x_max = float(source_bounds["x_max"])
    y_min = float(source_bounds["y_min"])
    y_max = float(source_bounds["y_max"])
    dst_x_min, dst_x_max, dst_y_min, dst_y_max = dst_bounds

    xs = np.linspace(dst_x_min, dst_x_max, int(image_size), dtype=np.float32)
    ys = np.linspace(dst_y_max, dst_y_min, int(image_size), dtype=np.float32)
    src_x = (xs - x_min) / max(x_max - x_min, 1.0e-9) * (geometry.shape[1] - 1)
    src_y = (y_max - ys) / max(y_max - y_min, 1.0e-9) * (geometry.shape[0] - 1)

    valid_x = (src_x >= 0.0) & (src_x <= geometry.shape[1] - 1)
    valid_y = (src_y >= 0.0) & (src_y <= geometry.shape[0] - 1)
    xi = np.clip(np.rint(src_x).astype(np.int64), 0, geometry.shape[1] - 1)
    yi = np.clip(np.rint(src_y).astype(np.int64), 0, geometry.shape[0] - 1)
    out = geometry[np.ix_(yi, xi)].astype(np.float32)
    out[~valid_y, :] = 0.0
    out[:, ~valid_x] = 0.0
    return out


def _load_csv_aligned_geometry_from_sample(
    sample_root: Path,
    sample_id: int,
    stack: List[Dict[str, object]],
    image_size: int,
) -> np.ndarray:
    sample_path = sample_root / "samples" / f"sample_{int(sample_id):06d}.pt"
    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    source_bounds = sample.get("conversion_metadata", {}).get("odb_bounds_mm")
    if not source_bounds:
        return _load_geometry(sample_root, sample_id, image_size)
    geometry = sample["images"][:, 0].float().cpu().numpy().astype(np.float32)
    bounds_by_layer = _field_bounds_by_layer(stack)
    aligned = []
    for idx, layer_id in enumerate(COPPER_LAYER_IDS):
        aligned.append(
            _resample_geometry_to_field_bounds(
                geometry[idx],
                source_bounds,
                bounds_by_layer[layer_id],
                int(image_size),
            )
        )
    return np.stack(aligned, axis=0)


def _load_csv_aligned_geometry_from_odb(
    source_root: Path,
    sample_id: int,
    stack: List[Dict[str, object]],
    image_size: int,
) -> Optional[np.ndarray]:
    if _draw_odb_feature_layer is None or _read_tar_text is None or _parse_layer_names_from_matrix is None:
        return None
    spec = next((item for item in FIG6_CASE_SPECS if int(item.sample_id) == int(sample_id)), None)
    if spec is None:
        return None
    odb_path = Path(source_root) / str(spec.odb_name)
    if not odb_path.exists():
        return None

    bounds_by_layer = _field_bounds_by_layer(stack)
    with tarfile.open(odb_path, "r:*") as tf:
        matrix_text = _read_tar_text(tf, "job/matrix/matrix")
        layer_names = [name for name in _parse_layer_names_from_matrix(matrix_text) if name in ODB_CONDUCTOR_LAYERS]
        if not layer_names:
            layer_names = list(ODB_CONDUCTOR_LAYERS)
        feature_texts = {
            name: _read_tar_text(tf, f"job/steps/pcb/layers/{name}/features")
            for name in layer_names
        }

    masks: List[np.ndarray] = []
    for layer_id, layer_name in zip(COPPER_LAYER_IDS, ODB_CONDUCTOR_LAYERS):
        text = feature_texts.get(layer_name)
        if text is None:
            return None
        masks.append(_draw_odb_feature_layer(text, bounds_by_layer[layer_id], int(image_size)))
    return np.stack(masks, axis=0).astype(np.float32)


def _load_csv_aligned_geometry(
    sample_root: Path,
    source_root: Path,
    sample_id: int,
    stack: List[Dict[str, object]],
    image_size: int,
) -> Tuple[np.ndarray, str]:
    geometry = _load_csv_aligned_geometry_from_odb(source_root, sample_id, stack, image_size)
    if geometry is not None:
        return geometry, "odb_feature_raster_csv_field_bounds"
    return (
        _load_csv_aligned_geometry_from_sample(sample_root, sample_id, stack, image_size),
        "sample_geometry_reprojected_to_csv_field_bounds",
    )


def _robust_vmax(arrays: List[np.ndarray], percentile: float) -> float:
    if not arrays:
        return 1.0
    values = np.concatenate([np.asarray(array, dtype=np.float32).ravel() for array in arrays])
    vmax = float(np.percentile(values, float(percentile)))
    return max(vmax, 1.0e-12)


def _overlay_geometry_contour(axis: plt.Axes, geometry: Optional[np.ndarray]) -> None:
    if geometry is None:
        return
    metal = np.asarray(geometry, dtype=np.float32) > 0.5
    if not np.any(metal) or np.all(metal):
        return
    axis.contour(metal.astype(np.float32), levels=[0.5], colors="#1b1b1b", linewidths=0.95, alpha=0.75)
    axis.contour(metal.astype(np.float32), levels=[0.5], colors="#d8a33a", linewidths=0.52, alpha=0.96)


def _save_panel(
    array: np.ndarray,
    path: Path,
    cmap: str,
    vmax: float,
    dpi: int,
    geometry_overlay: Optional[np.ndarray] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(2.0, 2.0))
    axis.imshow(array, cmap=cmap, origin="upper", vmin=0.0, vmax=float(vmax), interpolation="nearest")
    _overlay_geometry_contour(axis, geometry_overlay)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)


def _apply_geometry_mask(layers: List[np.ndarray], geometry: np.ndarray) -> List[np.ndarray]:
    masked: List[np.ndarray] = []
    for idx, array in enumerate(layers):
        if idx >= int(geometry.shape[0]):
            masked.append(np.asarray(array, dtype=np.float32))
            continue
        metal = np.asarray(geometry[idx], dtype=np.float32) > 0.5
        masked.append(np.where(metal, 0.0, np.asarray(array, dtype=np.float32)))
    return masked


def _apply_full_stack_geometry_mask(
    full_ids: List[str],
    full_layers: List[np.ndarray],
    geometry: np.ndarray,
) -> List[np.ndarray]:
    masked: List[np.ndarray] = []
    copper_to_geo = {layer_id: idx for idx, layer_id in enumerate(COPPER_LAYER_IDS)}
    for layer_id, array in zip(full_ids, full_layers):
        geo_idx = copper_to_geo.get(layer_id)
        if geo_idx is None or geo_idx >= int(geometry.shape[0]):
            masked.append(np.asarray(array, dtype=np.float32))
            continue
        metal = np.asarray(geometry[geo_idx], dtype=np.float32) > 0.5
        masked.append(np.where(metal, 0.0, np.asarray(array, dtype=np.float32)))
    return masked


def _save_copper_grid(
    geometry: np.ndarray,
    ez_layers: List[np.ndarray],
    hy_layers: List[np.ndarray],
    path: Path,
    case_name: str,
    dpi: int,
) -> Dict[str, float]:
    ez_vmax = _robust_vmax(ez_layers, 99.5)
    hy_vmax = _robust_vmax(hy_layers, 99.5)
    fig, axes = plt.subplots(3, 4, figsize=(9.0, 6.4), squeeze=False)
    for idx in range(4):
        axes[0, idx].imshow(geometry[idx], cmap="gray", origin="upper", vmin=0.0, vmax=1.0)
        axes[0, idx].set_title(COPPER_DISPLAY_LABELS[idx], fontsize=9)
        axes[1, idx].imshow(ez_layers[idx], cmap="viridis", origin="upper", vmin=0.0, vmax=ez_vmax)
        axes[2, idx].imshow(hy_layers[idx], cmap="magma", origin="upper", vmin=0.0, vmax=hy_vmax)
    axes[0, 0].set_ylabel("Geometry", fontsize=9)
    axes[1, 0].set_ylabel("CST |Ez|", fontsize=9)
    axes[2, 0].set_ylabel("CST |Hy|", fontsize=9)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    title = case_name if "CST reference" in str(case_name) else f"{case_name} CST reference"
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return {"ez_vmax_99p5": ez_vmax, "hy_vmax_99p5": hy_vmax}


def _save_full_stack_grid(
    ez_layers: List[np.ndarray],
    hy_layers: List[np.ndarray],
    path: Path,
    case_name: str,
    dpi: int,
) -> Dict[str, float]:
    ez_vmax = _robust_vmax(ez_layers, 99.5)
    hy_vmax = _robust_vmax(hy_layers, 99.5)
    fig, axes = plt.subplots(2, 9, figsize=(15.8, 3.9), squeeze=False)
    for idx in range(9):
        axes[0, idx].imshow(ez_layers[idx], cmap="viridis", origin="upper", vmin=0.0, vmax=ez_vmax)
        axes[0, idx].set_title(FULL_DISPLAY_LABELS[idx], fontsize=8)
        axes[1, idx].imshow(hy_layers[idx], cmap="magma", origin="upper", vmin=0.0, vmax=hy_vmax)
    axes[0, 0].set_ylabel("CST |Ez|", fontsize=9)
    axes[1, 0].set_ylabel("CST |Hy|", fontsize=9)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    title = case_name if "CST reference" in str(case_name) else f"{case_name} full 9-layer CST reference"
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return {"ez_vmax_99p5": ez_vmax, "hy_vmax_99p5": hy_vmax}


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Fig.6 CST reference maps from exported 6 GHz Ez/Hy CSV layers.")
    parser.add_argument("--csv_root", type=Path, default=DEFAULT_CSV_ROOT)
    parser.add_argument("--sample_root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--source_root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--run_case",
        action="append",
        default=None,
        help="Override run cases as run_dir:sample_id:case_name. Can be passed multiple times.",
    )
    args = parser.parse_args()

    if args.run_case:
        run_cases = []
        for item in args.run_case:
            parts = str(item).split(":", 2)
            if len(parts) != 3:
                raise ValueError(f"--run_case must be run_dir:sample_id:case_name, got {item!r}")
            run_cases.append((parts[0], int(parts[1]), parts[2]))
    else:
        run_cases = list(RUN_CASES)

    records: List[Dict[str, object]] = []
    for run_dir, sample_id, case_name in run_cases:
        case_dir = args.csv_root / run_dir
        stack, ez_maps, hy_maps = _load_case_fields(case_dir, int(args.image_size))
        geometry, geometry_source = _load_csv_aligned_geometry(
            args.sample_root,
            args.source_root,
            sample_id,
            stack,
            int(args.image_size),
        )

        copper_ez = [ez_maps[layer_id] for layer_id in COPPER_LAYER_IDS]
        copper_hy = [hy_maps[layer_id] for layer_id in COPPER_LAYER_IDS]
        full_ids = [f"{int(row['index']):02d}_{str(row['id']).upper()}" for row in stack]
        full_ez = [ez_maps[layer_id] for layer_id in full_ids]
        full_hy = [hy_maps[layer_id] for layer_id in full_ids]

        copper_path = args.out_root / "reference_grids" / f"sample_{sample_id:06d}_{case_name}_copper4_cst_reference_grid.png"
        full_path = args.out_root / "reference_grids" / f"sample_{sample_id:06d}_{case_name}_full9_cst_reference_grid.png"
        copper_scale = _save_copper_grid(geometry, copper_ez, copper_hy, copper_path, case_name, int(args.dpi))
        full_scale = _save_full_stack_grid(full_ez, full_hy, full_path, case_name, int(args.dpi))

        masked_copper_ez = _apply_geometry_mask(copper_ez, geometry)
        masked_copper_hy = _apply_geometry_mask(copper_hy, geometry)
        masked_full_ez = _apply_full_stack_geometry_mask(full_ids, full_ez, geometry)
        masked_full_hy = _apply_full_stack_geometry_mask(full_ids, full_hy, geometry)
        masked_copper_path = (
            args.out_root
            / "reference_grids_pecmasked"
            / f"sample_{sample_id:06d}_{case_name}_copper4_cst_reference_grid_pecmasked.png"
        )
        masked_full_path = (
            args.out_root
            / "reference_grids_pecmasked"
            / f"sample_{sample_id:06d}_{case_name}_full9_cst_reference_grid_pecmasked.png"
        )
        masked_copper_scale = _save_copper_grid(
            geometry,
            masked_copper_ez,
            masked_copper_hy,
            masked_copper_path,
            f"{case_name} CST reference, PEC-masked",
            int(args.dpi),
        )
        masked_full_scale = _save_full_stack_grid(
            masked_full_ez,
            masked_full_hy,
            masked_full_path,
            f"{case_name} full 9-layer CST reference, PEC-masked",
            int(args.dpi),
        )

        for idx, layer_id in enumerate(COPPER_LAYER_IDS):
            _save_panel(
                geometry[idx],
                args.out_root / "individual_panels" / "copper4" / f"sample_{sample_id:06d}_{case_name}_{COPPER_DISPLAY_LABELS[idx].replace(' ', '_')}_Geometry.png",
                "gray",
                1.0,
                int(args.dpi),
            )
            _save_panel(
                copper_ez[idx],
                args.out_root / "individual_panels" / "copper4" / f"sample_{sample_id:06d}_{case_name}_{COPPER_DISPLAY_LABELS[idx].replace(' ', '_')}_Ez_CST_reference.png",
                "viridis",
                copper_scale["ez_vmax_99p5"],
                int(args.dpi),
            )
            _save_panel(
                copper_hy[idx],
                args.out_root / "individual_panels" / "copper4" / f"sample_{sample_id:06d}_{case_name}_{COPPER_DISPLAY_LABELS[idx].replace(' ', '_')}_Hy_CST_reference.png",
                "magma",
                copper_scale["hy_vmax_99p5"],
                int(args.dpi),
            )
            _save_panel(
                masked_copper_ez[idx],
                args.out_root / "individual_panels_pecmasked" / "copper4" / f"sample_{sample_id:06d}_{case_name}_{COPPER_DISPLAY_LABELS[idx].replace(' ', '_')}_Ez_CST_reference_pecmasked.png",
                "viridis",
                masked_copper_scale["ez_vmax_99p5"],
                int(args.dpi),
            )
            _save_panel(
                masked_copper_hy[idx],
                args.out_root / "individual_panels_pecmasked" / "copper4" / f"sample_{sample_id:06d}_{case_name}_{COPPER_DISPLAY_LABELS[idx].replace(' ', '_')}_Hy_CST_reference_pecmasked.png",
                "magma",
                masked_copper_scale["hy_vmax_99p5"],
                int(args.dpi),
            )

        records.append(
            {
                "sample_id": sample_id,
                "case_name": case_name,
                "csv_run_dir": str(case_dir),
                "copper_reference_grid": str(copper_path),
                "full_stack_reference_grid": str(full_path),
                "pecmasked_copper_reference_grid": str(masked_copper_path),
                "pecmasked_full_stack_reference_grid": str(masked_full_path),
                "copper_layer_ids": list(COPPER_LAYER_IDS),
                "full_layer_ids": full_ids,
                "copper_scale": copper_scale,
                "full_scale": full_scale,
                "pecmasked_copper_scale": masked_copper_scale,
                "pecmasked_full_scale": masked_full_scale,
                "geometry_source": geometry_source,
                "image_size": int(args.image_size),
                "dpi": int(args.dpi),
            }
        )
        print(f"exported CST reference: sample {sample_id} {case_name}")

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "created_by": Path(__file__).name,
        "csv_root": str(args.csv_root.resolve()),
        "sample_root": str(args.sample_root.resolve()),
        "source_root": str(args.source_root.resolve()),
        "out_root": str(args.out_root.resolve()),
        "notes": [
            "CSV rows are flipped vertically to match the SPhyR raster orientation.",
            "Native 201x101 CST grids are bilinearly resampled to 128x128 to match SPhyR prediction panels.",
            "Copper4 grids use Top, Inner1, Inner2 and Bottom copper layers only.",
            "Full9 grids include solder mask, copper and dielectric slices from the exported stack.",
            "PEC-masked grids set pixels inside the rasterized conductor geometry to zero, matching the reduced-field convention used by SPhyR training labels.",
            "The conductor geometry is rasterized on the CST CSV field-view bounds, not on the wider ODB preview bounds, so the mask aligns with the exported CST field grid.",
            "Individual PEC-masked panels use the same no-outline field-map style as earlier exports; conductor footprints are visible through the PEC-masked zero-valued region.",
        ],
        "records": records,
    }
    (args.out_root / "cst_reference_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary: {args.out_root / 'cst_reference_summary.json'}")


if __name__ == "__main__":
    main()
