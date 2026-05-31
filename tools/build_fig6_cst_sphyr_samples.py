import argparse
import json
import math
import re
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from convert_tuhh_link_to_dataset3d import MaterialParams, build_scalars, parse_touchstone


DEFAULT_SOURCE_ROOT = Path("fabricated_cst_projects")
DEFAULT_OUT_DIR = Path("论文写作") / "fig6_cst_sphyr_samples_20260526"
CONDUCTOR_LAYERS = ("top_layer", "inner_layer1", "inner_layer2", "bottom_layer")
LAYER_SEQUENCE = ("S", "S", "G", "S")
SOURCE_COMPONENT = "RF5"
LOAD_COMPONENT = "RF6"
SOURCE_PORT = 1
LOAD_PORT = 2
DATASET_FAMILY = "fig6_measured_four_layer_cst"


@dataclass(frozen=True)
class CaseSpec:
    sample_id: int
    case_name: str
    odb_name: str
    run_dir: str
    description: str
    source_component: str = SOURCE_COMPONENT
    load_component: str = LOAD_COMPONENT


CASE_SPECS = (
    CaseSpec(
        sample_id=960000,
        case_name="rf1_differential_straight_control",
        odb_name="odb_pcb_2026_05_22.tgz",
        run_dir="rf1_6ghz",
        description="RF1-to-RF2 differential straight-line control board from the CST RF1 run.",
        source_component="RF1",
        load_component="RF2",
    ),
    CaseSpec(
        sample_id=960001,
        case_name="rf5_surface_trace",
        odb_name="odb_pcb_2026_05_22.tgz",
        run_dir="rf5_6ghz",
        description="RF5-to-RF6 reference board from the CST RF5 run.",
    ),
    CaseSpec(
        sample_id=960002,
        case_name="rf5_impedance_discontinuity",
        odb_name="impedance_discontinuity.tgz",
        run_dir="impedance_discontinuity_rf5_6ghz",
        description="RF5-to-RF6 board variant labelled impedance_discontinuity in the CST run.",
    ),
    CaseSpec(
        sample_id=960003,
        case_name="rf5_crosstalk_or_return_path_variant",
        odb_name="crosstalk.tgz",
        run_dir="crosstalk_rf5_6ghz",
        description="RF5-to-RF6 board variant labelled crosstalk in the CST run.",
    ),
)


def _read_tar_text(tf: tarfile.TarFile, name: str) -> str:
    member = tf.extractfile(name)
    if member is None:
        raise FileNotFoundError(name)
    return member.read().decode("utf-8", errors="ignore")


def _parse_symbols(text: str) -> Dict[int, float]:
    symbols: Dict[int, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("$"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0][1:])
        except ValueError:
            continue
        match = re.match(r"[a-zA-Z]([0-9.]+)", parts[1])
        if not match:
            continue
        # ODB++ symbols are in micrometres when the file unit is millimetres.
        # r254.0 therefore denotes an approximately 0.254 mm round aperture.
        symbols[idx] = float(match.group(1)) / 1000.0
    return symbols


def _extract_coords_from_feature_text(text: str) -> List[Tuple[float, float]]:
    coords: List[Tuple[float, float]] = []
    for raw in text.splitlines():
        parts = raw.strip().split()
        if not parts:
            continue
        try:
            if parts[0] == "P" and len(parts) >= 3:
                coords.append((float(parts[1]), float(parts[2])))
            elif parts[0] == "L" and len(parts) >= 5:
                coords.extend([(float(parts[1]), float(parts[2])), (float(parts[3]), float(parts[4]))])
            elif parts[0] == "OB" and len(parts) >= 3:
                coords.append((float(parts[1]), float(parts[2])))
            elif parts[0] == "OS" and len(parts) >= 3:
                coords.append((float(parts[1]), float(parts[2])))
            elif parts[0] == "OC" and len(parts) >= 5:
                coords.extend([(float(parts[1]), float(parts[2])), (float(parts[3]), float(parts[4]))])
        except ValueError:
            continue
    return coords


def _parse_layer_names_from_matrix(text: str) -> List[str]:
    names: List[str] = []
    current: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line == "LAYER {":
            current = {}
            continue
        if line == "}":
            if current.get("CONTEXT") == "BOARD" and current.get("TYPE") == "SIGNAL":
                name = current.get("NAME", "")
                if name:
                    names.append(name)
            current = {}
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            current[key.strip()] = value.strip()
    return names


def _parse_component_ports(text: str, wanted: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    wanted_set = {item.upper() for item in wanted}
    ports: Dict[str, Tuple[float, float]] = {}
    current_ref = ""
    current_pin5: Optional[Tuple[float, float]] = None
    def flush_current() -> None:
        nonlocal current_ref, current_pin5
        if current_ref.upper() in wanted_set and current_pin5 is not None:
            ports[current_ref.upper()] = current_pin5
        current_ref = ""
        current_pin5 = None

    for raw in text.splitlines() + ["CMP 0 0 0 0 N __END__ __END__"]:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# CMP"):
            continue
        parts = line.split()
        if parts[0] == "CMP" and len(parts) >= 7:
            flush_current()
            current_ref = parts[6]
        elif parts[0] == "TOP" and len(parts) >= 9:
            try:
                pin_name = parts[-1]
                if pin_name == "5":
                    current_pin5 = (float(parts[2]), float(parts[3]))
            except ValueError:
                continue
    missing = sorted(wanted_set.difference(ports.keys()))
    if missing:
        raise ValueError(f"Missing component pin-5 locations: {missing}")
    return ports


def _coord_to_px(x_mm: float, y_mm: float, bounds: Tuple[float, float, float, float], image_size: int) -> Tuple[float, float]:
    x_min, x_max, y_min, y_max = bounds
    u = (x_mm - x_min) / max(x_max - x_min, 1.0e-9)
    v = (y_mm - y_min) / max(y_max - y_min, 1.0e-9)
    return (u * (image_size - 1), (1.0 - v) * (image_size - 1))


def _width_px(width_mm: float, bounds: Tuple[float, float, float, float], image_size: int) -> int:
    x_min, x_max, y_min, y_max = bounds
    mm_per_px = max((x_max - x_min) / image_size, (y_max - y_min) / image_size, 1.0e-9)
    return max(1, int(round(width_mm / mm_per_px)))


def _draw_circle(
    draw: ImageDraw.ImageDraw,
    xy_mm: Tuple[float, float],
    diameter_mm: float,
    bounds: Tuple[float, float, float, float],
    image_size: int,
    value: int,
) -> None:
    cx, cy = _coord_to_px(xy_mm[0], xy_mm[1], bounds, image_size)
    r = 0.5 * _width_px(diameter_mm, bounds, image_size)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=int(value))


def _draw_feature_layer(text: str, bounds: Tuple[float, float, float, float], image_size: int) -> np.ndarray:
    symbols = _parse_symbols(text)
    img = Image.new("L", (image_size, image_size), 0)
    draw = ImageDraw.Draw(img)
    in_surface = False
    surface_symbol = 0
    contour: List[Tuple[float, float]] = []
    contour_hole = False

    def flush_contour() -> None:
        nonlocal contour, contour_hole
        if len(contour) >= 3:
            pts = [_coord_to_px(x, y, bounds, image_size) for x, y in contour]
            value = 0 if contour_hole else 255
            draw.polygon(pts, fill=value)
        contour = []
        contour_hole = False

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("@") or line.startswith("$") or line.startswith("UNITS"):
            continue
        parts = line.split()
        code = parts[0]
        try:
            if code == "P" and len(parts) >= 4:
                x, y, symbol_idx = float(parts[1]), float(parts[2]), int(parts[3])
                _draw_circle(draw, (x, y), symbols.get(symbol_idx, 0.25), bounds, image_size, 255)
            elif code == "L" and len(parts) >= 6:
                x1, y1, x2, y2 = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                symbol_idx = int(parts[5])
                width = _width_px(symbols.get(symbol_idx, 0.25), bounds, image_size)
                p1 = _coord_to_px(x1, y1, bounds, image_size)
                p2 = _coord_to_px(x2, y2, bounds, image_size)
                draw.line([p1, p2], fill=255, width=width)
            elif code == "S" and len(parts) >= 3:
                in_surface = True
                surface_symbol = int(parts[2])
            elif code == "SE":
                flush_contour()
                in_surface = False
            elif in_surface and code == "OB" and len(parts) >= 4:
                flush_contour()
                contour = [(float(parts[1]), float(parts[2]))]
                contour_hole = parts[3].upper().startswith("H")
            elif in_surface and code == "OS" and len(parts) >= 3:
                contour.append((float(parts[1]), float(parts[2])))
            elif in_surface and code == "OC" and len(parts) >= 5:
                # Use the arc endpoint for raster masks. The exact curvature is
                # less important here than preserving the occupied copper region.
                contour.append((float(parts[1]), float(parts[2])))
            elif in_surface and code == "OE":
                flush_contour()
        except (ValueError, IndexError):
            continue

    flush_contour()
    return np.asarray(img, dtype=np.float32) / 255.0


def _draw_port_masks(
    ports: Dict[str, Tuple[float, float]],
    bounds: Tuple[float, float, float, float],
    image_size: int,
    diameter_mm: float,
    source_component: str,
    load_component: str,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    port_union = Image.new("L", (image_size, image_size), 0)
    src_mask = Image.new("L", (image_size, image_size), 0)
    per_port = []
    for ref in (source_component, load_component):
        img = Image.new("L", (image_size, image_size), 0)
        draw = ImageDraw.Draw(img)
        _draw_circle(draw, ports[ref], diameter_mm, bounds, image_size, 255)
        per_port.append(np.asarray(img, dtype=np.float32) / 255.0)
        ImageDraw.Draw(port_union).bitmap((0, 0), img, fill=255)
        if ref == source_component:
            ImageDraw.Draw(src_mask).bitmap((0, 0), img, fill=255)
    xy_px = []
    for ref in (source_component, load_component):
        xy_px.append(_coord_to_px(ports[ref][0], ports[ref][1], bounds, image_size))
    return (
        np.asarray(port_union, dtype=np.float32) / 255.0,
        np.asarray(src_mask, dtype=np.float32) / 255.0,
        torch.from_numpy(np.stack(per_port, axis=0).astype(np.float32)),
        torch.tensor(xy_px, dtype=torch.float32),
    )


def _collect_bounds(feature_texts: Iterable[str], port_xy: Iterable[Tuple[float, float]], margin_frac: float) -> Tuple[float, float, float, float]:
    coords: List[Tuple[float, float]] = []
    for text in feature_texts:
        coords.extend(_extract_coords_from_feature_text(text))
    coords.extend(list(port_xy))
    if not coords:
        raise ValueError("No coordinates found in ODB features.")
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    dx = max(x_max - x_min, 1.0)
    dy = max(y_max - y_min, 1.0)
    pad = max(dx, dy) * float(margin_frac)
    return (x_min - pad, x_max + pad, y_min - pad, y_max + pad)


def _mean_eps_from_matrix(matrix_text: str) -> float:
    # The ODB names include dielectric descriptors but not a stable numerical
    # material table. Keep a conservative FR-4-like value for model scalars.
    _ = matrix_text
    return 4.2


def _case_touchstone_path(source_root: Path, spec: CaseSpec) -> Path:
    path = source_root / "cst_run" / spec.run_dir / "touchstone.s2p"
    if not path.exists():
        matches = sorted((source_root / "cst_run" / spec.run_dir).glob("*.s2p"))
        if matches:
            path = matches[0]
    if not path.exists():
        raise FileNotFoundError(f"Touchstone not found for {spec.case_name}: {path}")
    return path


def _build_case_sample(
    source_root: Path,
    spec: CaseSpec,
    image_size: int,
    margin_frac: float,
    port_diameter_mm: float,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    odb_path = source_root / spec.odb_name
    if not odb_path.exists():
        raise FileNotFoundError(odb_path)
    with tarfile.open(odb_path, "r:*") as tf:
        matrix_text = _read_tar_text(tf, "job/matrix/matrix")
        component_text = _read_tar_text(tf, "job/steps/pcb/layers/comp_+_top/components")
        layer_names = [name for name in _parse_layer_names_from_matrix(matrix_text) if name in CONDUCTOR_LAYERS]
        if not layer_names:
            layer_names = list(CONDUCTOR_LAYERS)
        feature_texts = {
            name: _read_tar_text(tf, f"job/steps/pcb/layers/{name}/features")
            for name in layer_names
        }
        ports = _parse_component_ports(component_text, (spec.source_component, spec.load_component))

    bounds = _collect_bounds(feature_texts.values(), ports.values(), margin_frac=margin_frac)
    layer_masks = [_draw_feature_layer(feature_texts[name], bounds, image_size) for name in layer_names]
    port_union, src_mask, per_port_masks, per_port_xy_px = _draw_port_masks(
        ports=ports,
        bounds=bounds,
        image_size=image_size,
        diameter_mm=port_diameter_mm,
        source_component=spec.source_component,
        load_component=spec.load_component,
    )

    num_layers = len(layer_masks)
    images = np.zeros((num_layers, 3, image_size, image_size), dtype=np.float32)
    for idx, mask in enumerate(layer_masks):
        images[idx, 0] = mask
        images[idx, 1] = port_union
        images[idx, 2] = src_mask

    freqs, targets, n_ports = parse_touchstone(_case_touchstone_path(source_root, spec))
    if int(n_ports) != 2:
        raise ValueError(f"Expected 2-port touchstone for {spec.case_name}, got {n_ports}")

    params = MaterialParams(
        er=_mean_eps_from_matrix(matrix_text),
        loss_tan=0.02,
        conductivity_s_per_m=5.8e7,
        tdiel_m=0.35e-3,
        tmet_m=35e-6,
        layer_amount=num_layers,
        parameter_source="odb_cst_fig6_default_fr4",
    )
    layer_sequence = list(LAYER_SEQUENCE[:num_layers])
    if len(layer_sequence) < num_layers:
        layer_sequence.extend(["S"] * (num_layers - len(layer_sequence)))
    scalars = build_scalars(layer_sequence=layer_sequence, params=params)

    x_min, x_max, y_min, y_max = bounds
    dl_x_m = (x_max - x_min) * 1.0e-3 / float(image_size)
    dl_y_m = (y_max - y_min) * 1.0e-3 / float(image_size)
    sample: Dict[str, object] = {
        "sim_id": int(spec.sample_id),
        "source_sim_id": int(spec.sample_id),
        "dataset_family": DATASET_FAMILY,
        "images": torch.from_numpy(images),
        "scalars": torch.from_numpy(scalars),
        "targets": torch.from_numpy(targets),
        "freqs": torch.from_numpy(freqs),
        "num_layers": int(num_layers),
        "num_ports": 2,
        "num_freqs": int(freqs.shape[0]),
        "label_excitation_port": int(SOURCE_PORT),
        "excitation_port": int(SOURCE_PORT),
        "label_reference_freq_hz": 6.0e9,
        "layer_sequence": layer_sequence,
        "port_metadata": {
            "source_component": spec.source_component,
            "load_component": spec.load_component,
            "n_ports_touchstone": 2,
            "warnings": [],
        },
        "per_port_masks": per_port_masks,
        "per_port_valid_flags": torch.ones(2, dtype=torch.float32),
        "per_port_source_flags": torch.tensor([1.0, 0.0], dtype=torch.float32),
        "per_port_pair_ids": torch.tensor([0, 0], dtype=torch.long),
        "per_port_array_ids": torch.tensor([0, 0], dtype=torch.long),
        "per_port_signal_indices": torch.tensor([0, 0], dtype=torch.long),
        "per_port_direction_codes": torch.tensor([0, 1], dtype=torch.long),
        "per_port_xy_px": per_port_xy_px,
        "per_port_metadata": {
            "order_source": "fig6_odb_component_pin5",
            "labels": [spec.source_component, spec.load_component],
            "directions": ["source", "load"],
            "touchstone_port_count": 2,
            "materialized_port_count": 2,
            "coordinate_mode": "odb_mm",
        },
        "source_files": {
            "odb": str(odb_path),
            "touchstone": str(_case_touchstone_path(source_root, spec)),
            "cst_run_dir": str(source_root / "cst_run" / spec.run_dir),
        },
        "conversion_metadata": {
            "converter": Path(__file__).name,
            "case_name": spec.case_name,
            "case_description": spec.description,
            "image_size": int(image_size),
            "margin_frac": float(margin_frac),
            "port_diameter_mm": float(port_diameter_mm),
            "layer_names": layer_names,
            "layer_sequence_assumption": layer_sequence,
            "odb_bounds_mm": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
            "dl_m": float(min(dl_x_m, dl_y_m)),
            "dl_x_m": float(dl_x_m),
            "dl_y_m": float(dl_y_m),
            "pixel_scale_mode": "odb_xy_anisotropic",
            "geometry_coordinate_mode": "odb_mm",
            "geometry_route_mode": "odb_feature_raster_all_copper",
            "source_component": spec.source_component,
            "load_component": spec.load_component,
            "port_xy_mm": {key: {"x": float(xy[0]), "y": float(xy[1])} for key, xy in ports.items()},
        },
    }
    record = {
        "sim_id": int(sample["sim_id"]),
        "source_sim_id": int(sample["source_sim_id"]),
        "dataset_family": DATASET_FAMILY,
        "file": f"samples/sample_{int(sample['sim_id']):06d}.pt",
        "num_layers": int(sample["num_layers"]),
        "num_ports": int(sample["num_ports"]),
        "num_per_port_masks": 2,
        "num_freqs": int(sample["num_freqs"]),
        "target_dim": int(targets.shape[-1]),
        "layer_sequence": layer_sequence,
        "case_name": spec.case_name,
        "source_odb": spec.odb_name,
        "source_run_dir": spec.run_dir,
    }
    return sample, record


def _save_preview(sample: Dict[str, object], path: Path) -> None:
    images = sample["images"].float().numpy()
    names = sample["conversion_metadata"]["layer_names"]  # type: ignore[index]
    num_layers = int(images.shape[0])
    fig, axes = plt.subplots(2, num_layers, figsize=(3.0 * num_layers, 5.8), squeeze=False)
    for idx in range(num_layers):
        axes[0, idx].imshow(images[idx, 0], cmap="gray", origin="upper", vmin=0, vmax=1)
        axes[0, idx].set_title(str(names[idx]), fontsize=10)
        overlay = np.zeros((images.shape[-2], images.shape[-1], 3), dtype=np.float32)
        overlay[..., 0] = images[idx, 1]
        overlay[..., 1] = images[idx, 2]
        axes[1, idx].imshow(np.clip(overlay, 0, 1), origin="upper")
        axes[1, idx].set_title("port(red) / source(green)", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{sample['conversion_metadata']['case_name']}  sim_id={sample['sim_id']}", fontsize=11)  # type: ignore[index]
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _write_sparam_summary(sample: Dict[str, object]) -> Dict[str, object]:
    freqs = sample["freqs"].numpy()
    targets = sample["targets"].numpy()
    mat = targets.reshape(targets.shape[0], 2, 2, 2)
    complex_s = mat[..., 0] + 1j * mat[..., 1]
    nearest = int(np.argmin(np.abs(freqs - 6.0e9)))

    def db(v: complex) -> float:
        return float(20.0 * math.log10(max(abs(v), 1.0e-12)))

    return {
        "nearest_6ghz_hz": float(freqs[nearest]),
        "num_freqs": int(freqs.shape[0]),
        "freq_min_hz": float(np.min(freqs)),
        "freq_max_hz": float(np.max(freqs)),
        "s11_db_at_nearest_6ghz": db(complex_s[nearest, 0, 0]),
        "s21_db_at_nearest_6ghz": db(complex_s[nearest, 1, 0]),
        "s12_db_at_nearest_6ghz": db(complex_s[nearest, 0, 1]),
        "s22_db_at_nearest_6ghz": db(complex_s[nearest, 1, 1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SPhyR-readable samples from the Fig.6 CST/ODB runs.")
    parser.add_argument("--source_root", default=str(DEFAULT_SOURCE_ROOT))
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--margin_frac", type=float, default=0.04)
    parser.add_argument("--port_diameter_mm", type=float, default=2.0)
    parser.add_argument(
        "--only_case",
        action="append",
        default=None,
        help="Build only matching case_name or sample_id. Can be passed multiple times.",
    )
    args = parser.parse_args()

    source_root = Path(args.source_root)
    out_dir = Path(args.out_dir)
    sample_dir = out_dir / "samples"
    preview_dir = out_dir / "previews"
    sample_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, object]] = []
    summaries: Dict[str, object] = {}

    wanted = set(str(item) for item in (args.only_case or []))
    selected_specs = [
        spec
        for spec in CASE_SPECS
        if not wanted or spec.case_name in wanted or str(spec.sample_id) in wanted
    ]
    if not selected_specs:
        raise ValueError(f"No cases matched --only_case={sorted(wanted)}")

    for spec in selected_specs:
        sample, record = _build_case_sample(
            source_root=source_root,
            spec=spec,
            image_size=int(args.image_size),
            margin_frac=float(args.margin_frac),
            port_diameter_mm=float(args.port_diameter_mm),
        )
        out_path = sample_dir / f"sample_{spec.sample_id:06d}.pt"
        torch.save(sample, out_path)
        records.append(record)
        summaries[spec.case_name] = {
            "sample_path": str(out_path.resolve()),
            "source_odb": str((source_root / spec.odb_name).resolve()),
            "source_cst_run": str((source_root / "cst_run" / spec.run_dir).resolve()),
            "sparam_summary": _write_sparam_summary(sample),
            "image_shape": list(sample["images"].shape),
            "target_shape": list(sample["targets"].shape),
        }
        _save_preview(sample, preview_dir / f"sample_{spec.sample_id:06d}_{spec.case_name}.png")
        print(f"Wrote {out_path}  images={tuple(sample['images'].shape)} targets={tuple(sample['targets'].shape)}")

    index_payload = {
        "records": records,
        "num_samples": len(records),
        "img_size": int(args.image_size),
        "dataset_root": str(out_dir.resolve()),
        "dataset_family": DATASET_FAMILY,
        "family_distribution": {DATASET_FAMILY: len(records)},
        "port_distribution": {2: len(records)},
        "layer_distribution": {4: len(records)},
        "freq_distribution": {int(next(iter(summaries.values()))["sparam_summary"]["num_freqs"]): len(records)}
        if summaries
        else {},
        "conversion_note": "SPhyR-readable prediction samples rasterized from ODB++ conductor features and CST Touchstone files.",
    }
    torch.save(index_payload, out_dir / "index.pt")
    manifest = {
        "created_by": Path(__file__).name,
        "source_root": str(source_root.resolve()),
        "out_dir": str(out_dir.resolve()),
        "cases": summaries,
        "notes": [
            "These samples are for SPhyR prediction/conditioning; CST volumetric field labels are not included.",
            "Geometry masks are rasterized from ODB++ conductor features. Curved ODB contours are approximated by their arc endpoints.",
            "Layer scalars use the four-layer S/S/G/S stackup confirmed for the Fig.6 board family.",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote index: {out_dir / 'index.pt'}")
    print(f"Wrote manifest: {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
