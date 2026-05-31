import argparse
import csv
import importlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


DEFAULT_ER = 3.6
DEFAULT_CONDUCTIVITY_S_PER_M = 5.8e7
DEFAULT_LOSS_TAN = 0.02
DEFAULT_PITCH_M = 1.0e-3
DEFAULT_PAD_RADIUS_M = 0.18e-3
DEFAULT_ANTIPAD_RADIUS_M = 0.32e-3
DEFAULT_TRACE_WIDTH_M = 0.12e-3
DEFAULT_TDIEL_M = 0.2e-3
DEFAULT_TMET_M = 35.0e-6
CST_DEFAULT_BOARD_WIDTH_MM = 12.0
CST_DEFAULT_EDGE_MARGIN_MM = 6.0
CST_REFERENCE_FREQ_GHZ = 10.0
CST_FMIN_GHZ = 9.99
CST_FMAX_GHZ = 10.01

EXACT_TUHH_PARAMETER_COLUMNS = {
    "SIM_ID",
    "PERMITTIVITY",
    "CONDUCTIVITY",
    "LOSTANGENT",
    "TDIEL",
    "TMET",
    "LAYER_AMOUNT",
    "VIAS_X_AMOUNT",
    "VIAS_Y_AMOUNT",
    "VIA_RADIUS",
    "LENGTH",
    "SL_WIDTH",
    "SIMULATION",
    "ANTIPAD_RADIUS",
    "PITCH",
    "SIGNAL_AMOUNT",
    "GROUND_AMOUNT",
    "POWER_AMOUNT",
}

SIM_ID_RE = re.compile(r"(?:sim(?:ulation)?|pkg|sample)[_-]?(\d+)", re.IGNORECASE)
TOKEN_RE = re.compile(r"([SGP])(\d+)$", re.IGNORECASE)
RAW_SIGNAL_RE = re.compile(
    r"arr_(\d+)_via_(\d+)_(\d+)_sgn(\d+)(?:_link(\d+))?_?([A-Za-z][A-Za-z0-9_]*)",
    re.IGNORECASE,
)
TOUCHSTONE_EXT_RE = re.compile(r"\.s(\d+)p$", re.IGNORECASE)


@dataclass
class MaterialParams:
    er: float = DEFAULT_ER
    conductivity_s_per_m: float = DEFAULT_CONDUCTIVITY_S_PER_M
    loss_tan: float = DEFAULT_LOSS_TAN
    tdiel_m: float = DEFAULT_TDIEL_M
    tmet_m: float = DEFAULT_TMET_M
    layer_amount: int = 0
    vias_x_amount: int = 0
    vias_y_amount: int = 0
    via_radius_m: float = DEFAULT_PAD_RADIUS_M
    pitch_x_m: float = DEFAULT_PITCH_M
    pitch_y_m: float = DEFAULT_PITCH_M
    pad_radius_m: float = DEFAULT_PAD_RADIUS_M
    antipad_radius_m: float = DEFAULT_ANTIPAD_RADIUS_M
    trace_width_m: float = DEFAULT_TRACE_WIDTH_M
    length_m: float = 0.0
    signal_amount: int = 0
    ground_amount: int = 0
    power_amount: int = 0
    simulation_name: str = ""
    parameter_source: str = "default"


@dataclass
class TemplateVia:
    label: str
    kind: str
    index: int
    row: int
    col: int


@dataclass
class RawSignalInfo:
    array_id: int
    row: int
    col: int
    signal_index: int
    link_id: Optional[int]
    direction: str


@dataclass
class ViaInstance:
    label: str
    kind: str
    index: int
    pair_id: Optional[int]
    array_id: int
    row: int
    col: int
    x_px: float = 0.0
    y_px: float = 0.0
    link_id: Optional[int] = None
    direction: str = ""


@dataclass(frozen=True)
class PixelScale:
    dx_m: float
    dy_m: float

    @property
    def min_m(self) -> float:
        return min(self.dx_m, self.dy_m)


@dataclass(frozen=True)
class BoardGrid:
    x_min_mm: float
    x_max_mm: float
    y_min_mm: float
    y_max_mm: float
    width: int
    height: int

    @property
    def dx_mm(self) -> float:
        return (self.x_max_mm - self.x_min_mm) / float(max(self.width, 1))

    @property
    def dy_mm(self) -> float:
        return (self.y_max_mm - self.y_min_mm) / float(max(self.height, 1))

    @property
    def dx_m(self) -> float:
        return self.dx_mm * 1.0e-3

    @property
    def dy_m(self) -> float:
        return self.dy_mm * 1.0e-3

    def x_centers(self, x0: int, x1: int) -> np.ndarray:
        return self.x_min_mm + (np.arange(x0, x1, dtype=np.float32) + 0.5) * self.dx_mm

    def y_centers(self, y0: int, y1: int) -> np.ndarray:
        return self.y_min_mm + (np.arange(y0, y1, dtype=np.float32) + 0.5) * self.dy_mm

    def x_to_px(self, x_mm: float) -> float:
        return (float(x_mm) - self.x_min_mm) / max(self.dx_mm, 1.0e-12) - 0.5

    def y_to_px(self, y_mm: float) -> float:
        return (float(y_mm) - self.y_min_mm) / max(self.dy_mm, 1.0e-12) - 0.5


def _direction_code(direction: str) -> int:
    text = str(direction).strip().lower()
    mapping = {
        "pup": 1,
        "pdown": 2,
        "nup": 3,
        "ndown": 4,
        "up": 5,
        "down": 6,
    }
    return int(mapping.get(text, 0))


def normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def parse_float(value: object) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except Exception:
        return None


def _safe_int(value: object, default: int = 0) -> int:
    parsed = parse_float(value)
    if parsed is None:
        return default
    return int(round(parsed))


def unit_scale(unit_name: str) -> float:
    mapping = {
        "m": 1.0,
        "mm": 1.0e-3,
        "um": 1.0e-6,
        "mil": 2.54e-5,
    }
    if unit_name not in mapping:
        raise ValueError(f"Unsupported length unit: {unit_name}")
    return mapping[unit_name]


def extract_sim_id(path: Path) -> int:
    candidates = [path.name] + [p.name for p in list(path.parents)[:3]]
    for item in candidates:
        match = SIM_ID_RE.search(item)
        if match:
            return int(match.group(1))
        digits = re.findall(r"\d+", item)
        if digits:
            return int(digits[-1])
    return 0


def load_parameter_rows(csv_path: Path) -> Dict[int, Dict[str, object]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    if not rows:
        return {}

    sim_id_keys = []
    for key in rows[0].keys():
        nk = normalize_key(key)
        if "sim" in nk and "id" in nk:
            sim_id_keys.append(key)
        elif nk in {"id", "index", "sampleid"}:
            sim_id_keys.append(key)

    mapping: Dict[int, Dict[str, object]] = {}
    for idx, row in enumerate(rows, start=1):
        sim_id: Optional[int] = None
        for key in sim_id_keys:
            parsed = parse_float(row.get(key))
            if parsed is not None:
                sim_id = int(parsed)
                break
        if sim_id is None:
            sim_id = idx
        mapping[sim_id] = dict(row)
    return mapping


def has_exact_tuhh_headers(row: Dict[str, object]) -> bool:
    return EXACT_TUHH_PARAMETER_COLUMNS.issubset(set(row.keys()))


def resolve_length_unit(length_unit: str, row: Optional[Dict[str, object]]) -> str:
    if length_unit != "auto":
        return length_unit
    if row and has_exact_tuhh_headers(row):
        return "mil"
    return "mm"


def find_best_column(row: Dict[str, object], patterns: Sequence[Sequence[str]]) -> Optional[float]:
    keyed = [(normalize_key(k), v) for k, v in row.items()]
    for tokens in patterns:
        for key, value in keyed:
            if all(token in key for token in tokens):
                parsed = parse_float(value)
                if parsed is not None:
                    return parsed
    return None


def find_best_column_excluding(
    row: Dict[str, object],
    patterns: Sequence[Sequence[str]],
    excluded_tokens: Sequence[str],
) -> Optional[float]:
    keyed = [(normalize_key(k), v) for k, v in row.items()]
    for tokens in patterns:
        for key, value in keyed:
            if any(token in key for token in excluded_tokens):
                continue
            if all(token in key for token in tokens):
                parsed = parse_float(value)
                if parsed is not None:
                    return parsed
    return None


def material_params_from_row(row: Optional[Dict[str, object]], length_unit: str) -> MaterialParams:
    if not row:
        return MaterialParams()

    actual_unit = resolve_length_unit(length_unit, row)
    scale = unit_scale(actual_unit)
    if has_exact_tuhh_headers(row):
        via_radius_m = max(parse_float(row.get("VIA_RADIUS")) or (DEFAULT_PAD_RADIUS_M / scale), 1.0e-6) * scale
        trace_width_m = max(parse_float(row.get("SL_WIDTH")) or (DEFAULT_TRACE_WIDTH_M / scale), 1.0e-6) * scale
        antipad_radius_m = max(parse_float(row.get("ANTIPAD_RADIUS")) or (DEFAULT_ANTIPAD_RADIUS_M / scale), 1.0e-6) * scale
        pitch_m = max(parse_float(row.get("PITCH")) or (DEFAULT_PITCH_M / scale), 1.0e-6) * scale
        return MaterialParams(
            er=parse_float(row.get("PERMITTIVITY")) or DEFAULT_ER,
            conductivity_s_per_m=parse_float(row.get("CONDUCTIVITY")) or DEFAULT_CONDUCTIVITY_S_PER_M,
            loss_tan=parse_float(row.get("LOSTANGENT")) or DEFAULT_LOSS_TAN,
            tdiel_m=max(parse_float(row.get("TDIEL")) or (DEFAULT_TDIEL_M / scale), 1.0e-6) * scale,
            tmet_m=max(parse_float(row.get("TMET")) or (DEFAULT_TMET_M / scale), 1.0e-6) * scale,
            layer_amount=_safe_int(row.get("LAYER_AMOUNT"), 0),
            vias_x_amount=_safe_int(row.get("VIAS_X_AMOUNT"), 0),
            vias_y_amount=_safe_int(row.get("VIAS_Y_AMOUNT"), 0),
            via_radius_m=via_radius_m,
            pitch_x_m=pitch_m,
            pitch_y_m=pitch_m,
            pad_radius_m=via_radius_m,
            antipad_radius_m=antipad_radius_m,
            trace_width_m=trace_width_m,
            length_m=max(parse_float(row.get("LENGTH")) or 0.0, 0.0) * scale,
            signal_amount=_safe_int(row.get("SIGNAL_AMOUNT"), 0),
            ground_amount=_safe_int(row.get("GROUND_AMOUNT"), 0),
            power_amount=_safe_int(row.get("POWER_AMOUNT"), 0),
            simulation_name=str(row.get("SIMULATION", "")).strip(),
            parameter_source=f"tuhh_exact:{actual_unit}",
        )

    er = find_best_column(row, [["epsilonr"], ["relpermit"], ["dkeff"], ["er"]])
    loss_tan = find_best_column(row, [["losstangent"], ["tandelta"], ["tand"], ["loss", "tan"]])
    pitch_x = find_best_column(row, [["pitchx"], ["xpitch"], ["pitch", "x"]])
    pitch_y = find_best_column(row, [["pitchy"], ["ypitch"], ["pitch", "y"]])
    pitch = find_best_column(row, [["pitch"], ["spacing"]])
    antipad_diam = find_best_column(row, [["antipaddiameter"], ["anti", "pad", "diameter"], ["anti", "pad", "dia"]])
    pad_diam = find_best_column_excluding(
        row,
        [["paddiameter"], ["pad", "diameter"], ["pad", "dia"]],
        excluded_tokens=["anti"],
    )
    via_diam = find_best_column(row, [["viadiameter"], ["drilldiameter"], ["hole", "diameter"], ["drill", "dia"]])
    trace_width = find_best_column(row, [["tracewidth"], ["linewidth"], ["line", "width"], ["track", "width"]])

    pitch_x_m = (pitch_x if pitch_x is not None else pitch if pitch is not None else DEFAULT_PITCH_M / scale) * scale
    pitch_y_m = (pitch_y if pitch_y is not None else pitch if pitch is not None else DEFAULT_PITCH_M / scale) * scale

    if pad_diam is not None:
        pad_radius_m = 0.5 * pad_diam * scale
    elif via_diam is not None:
        pad_radius_m = 0.8 * via_diam * scale
    else:
        pad_radius_m = DEFAULT_PAD_RADIUS_M

    if antipad_diam is not None:
        antipad_radius_m = 0.5 * antipad_diam * scale
    else:
        antipad_radius_m = max(1.6 * pad_radius_m, DEFAULT_ANTIPAD_RADIUS_M)

    if trace_width is not None:
        trace_width_m = trace_width * scale
    else:
        trace_width_m = max(0.7 * pad_radius_m, DEFAULT_TRACE_WIDTH_M)

    return MaterialParams(
        er=er if er is not None else DEFAULT_ER,
        conductivity_s_per_m=DEFAULT_CONDUCTIVITY_S_PER_M,
        loss_tan=loss_tan if loss_tan is not None else DEFAULT_LOSS_TAN,
        tdiel_m=DEFAULT_TDIEL_M,
        tmet_m=DEFAULT_TMET_M,
        layer_amount=0,
        vias_x_amount=0,
        vias_y_amount=0,
        via_radius_m=max(pad_radius_m, 1.0e-6),
        pitch_x_m=max(pitch_x_m, 1.0e-6),
        pitch_y_m=max(pitch_y_m, 1.0e-6),
        pad_radius_m=max(pad_radius_m, 1.0e-6),
        antipad_radius_m=max(antipad_radius_m, 1.0e-6),
        trace_width_m=max(trace_width_m, 1.0e-6),
        length_m=0.0,
        signal_amount=0,
        ground_amount=0,
        power_amount=0,
        simulation_name=str(row.get("SIMULATION", "")).strip(),
        parameter_source=f"heuristic:{actual_unit}",
    )


def parse_stackup(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    conductor_layers: List[str] = []
    in_draw = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.lower() == "[layer-drawing]":
            in_draw = True
            continue
        if in_draw and line.lower().startswith("layer"):
            parts = line.split(":")[0].split()
            if len(parts) >= 3:
                layer_name = parts[2]
                if layer_name.upper() != "D/2":
                    conductor_layers.append(layer_name.upper())
    if conductor_layers:
        return conductor_layers

    match = re.search(r"layer list:\s*\[(.*?)\]", text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        raise ValueError(f"Unable to parse conductor layers from {path}")
    entries = [item.strip().strip("'\"") for item in match.group(1).split(",")]
    conductor_layers = [item.upper() for item in entries if item and item.upper() != "D/2"]
    if not conductor_layers:
        raise ValueError(f"No conductor layers found in {path}")
    return conductor_layers


def parse_via_array(path: Path) -> Tuple[List[TemplateVia], List[RawSignalInfo], int, int]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    raw_signals: List[RawSignalInfo] = []
    template_rows: List[List[str]] = []
    in_array = False

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.upper() == "[ARRAY]":
            in_array = True
            continue
        if in_array:
            tokens = [tok for tok in line.split() if tok]
            if tokens:
                template_rows.append(tokens)
            continue
        match = RAW_SIGNAL_RE.fullmatch(line)
        if match:
            raw_signals.append(
                RawSignalInfo(
                    array_id=int(match.group(1)),
                    row=int(match.group(2)) - 1,
                    col=int(match.group(3)) - 1,
                    signal_index=int(match.group(4)),
                    link_id=int(match.group(5)) if match.group(5) else None,
                    direction=match.group(6).lower(),
                )
            )

    if not template_rows:
        raise ValueError(f"No [ARRAY] matrix found in {path}")

    template: List[TemplateVia] = []
    n_rows = len(template_rows)
    n_cols = max(len(row) for row in template_rows)
    for row_idx, row in enumerate(template_rows):
        for col_idx, token in enumerate(row):
            match = TOKEN_RE.fullmatch(token.strip())
            if not match:
                continue
            template.append(
                TemplateVia(
                    label=token.upper(),
                    kind=match.group(1).upper(),
                    index=int(match.group(2)),
                    row=row_idx,
                    col=col_idx,
                )
            )
    if not template:
        raise ValueError(f"No via tokens found in [ARRAY] matrix of {path}")
    return template, raw_signals, n_rows, n_cols


def instantiate_vias(
    template: Sequence[TemplateVia],
    raw_signals: Sequence[RawSignalInfo],
) -> Tuple[List[ViaInstance], List[str]]:
    array_ids = sorted({info.array_id for info in raw_signals}) or [1]
    max_cols = max(v.col for v in template) + 1
    array_gap_cols = max(2, max_cols // 2)

    info_map: Dict[Tuple[int, int], RawSignalInfo] = {}
    for info in raw_signals:
        info_map[(info.array_id, info.signal_index)] = info

    vias: List[ViaInstance] = []
    pair_labels: List[str] = []
    for array_id in array_ids:
        for item in template:
            pair_id = ((item.index + 1) // 2) if item.kind == "S" else None
            array_offset = (array_id - array_ids[0]) * (max_cols + array_gap_cols)
            row = item.row
            col = item.col + array_offset
            lookup = info_map.get((array_id, item.index))
            if lookup is not None:
                row = lookup.row
                col = lookup.col + array_offset
            vias.append(
                ViaInstance(
                    label=f"arr{array_id}_{item.label}",
                    kind=item.kind,
                    index=item.index,
                    pair_id=pair_id,
                    array_id=array_id,
                    row=row,
                    col=col,
                    link_id=lookup.link_id if lookup is not None else None,
                    direction=lookup.direction if lookup is not None else "",
                )
            )
            if pair_id is not None:
                pair_labels.append(f"arr{array_id}_pair{pair_id}")
    return vias, sorted(set(pair_labels))


def assign_pixel_coordinates(vias: List[ViaInstance], image_size: int, margin_frac: float) -> Tuple[float, float]:
    min_row = min(v.row for v in vias)
    max_row = max(v.row for v in vias)
    min_col = min(v.col for v in vias)
    max_col = max(v.col for v in vias)
    row_span = max(max_row - min_row, 1)
    col_span = max(max_col - min_col, 1)
    margin_px = max(6.0, margin_frac * image_size)
    pitch_x_px = (image_size - 2.0 * margin_px) / float(col_span)
    pitch_y_px = (image_size - 2.0 * margin_px) / float(row_span)

    for via in vias:
        via.x_px = margin_px + (via.col - min_col) * pitch_x_px
        via.y_px = margin_px + (via.row - min_row) * pitch_y_px
    return pitch_x_px, pitch_y_px


def draw_disk(mask: np.ndarray, cx: float, cy: float, radius: float, value: float) -> None:
    if radius <= 0:
        return
    height, width = mask.shape
    x0 = max(0, int(math.floor(cx - radius - 1)))
    x1 = min(width, int(math.ceil(cx + radius + 2)))
    y0 = max(0, int(math.floor(cy - radius - 1)))
    y1 = min(height, int(math.ceil(cy + radius + 2)))
    yy, xx = np.ogrid[y0:y1, x0:x1]
    region = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    mask[y0:y1, x0:x1][region] = value


def draw_ellipse(mask: np.ndarray, cx: float, cy: float, radius_x: float, radius_y: float, value: float) -> None:
    if radius_x <= 0 or radius_y <= 0:
        return
    height, width = mask.shape
    x0 = max(0, int(math.floor(cx - radius_x - 1)))
    x1 = min(width, int(math.ceil(cx + radius_x + 2)))
    y0 = max(0, int(math.floor(cy - radius_y - 1)))
    y1 = min(height, int(math.ceil(cy + radius_y + 2)))
    yy, xx = np.ogrid[y0:y1, x0:x1]
    region = ((xx - cx) / radius_x) ** 2 + ((yy - cy) / radius_y) ** 2 <= 1.0
    mask[y0:y1, x0:x1][region] = value


def draw_line(mask: np.ndarray, x0: float, y0: float, x1: float, y1: float, half_width: float, value: float) -> None:
    if half_width <= 0:
        return
    height, width = mask.shape
    min_x = max(0, int(math.floor(min(x0, x1) - half_width - 1)))
    max_x = min(width, int(math.ceil(max(x0, x1) + half_width + 2)))
    min_y = max(0, int(math.floor(min(y0, y1) - half_width - 1)))
    max_y = min(height, int(math.ceil(max(y0, y1) + half_width + 2)))
    yy, xx = np.ogrid[min_y:max_y, min_x:max_x]
    dx = x1 - x0
    dy = y1 - y0
    denom = dx * dx + dy * dy
    if denom <= 1.0e-12:
        draw_disk(mask, x0, y0, half_width, value)
        return
    t = ((xx - x0) * dx + (yy - y0) * dy) / denom
    t = np.clip(t, 0.0, 1.0)
    px = x0 + t * dx
    py = y0 + t * dy
    region = (xx - px) ** 2 + (yy - py) ** 2 <= half_width ** 2
    mask[min_y:max_y, min_x:max_x][region] = value


def draw_metric_line(
    mask: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    half_width_m: float,
    scale: PixelScale,
    value: float,
) -> None:
    if half_width_m <= 0:
        return
    radius_x = half_width_m / max(scale.dx_m, 1.0e-12)
    radius_y = half_width_m / max(scale.dy_m, 1.0e-12)
    height, width = mask.shape
    min_x = max(0, int(math.floor(min(x0, x1) - radius_x - 1)))
    max_x = min(width, int(math.ceil(max(x0, x1) + radius_x + 2)))
    min_y = max(0, int(math.floor(min(y0, y1) - radius_y - 1)))
    max_y = min(height, int(math.ceil(max(y0, y1) + radius_y + 2)))
    yy, xx = np.ogrid[min_y:max_y, min_x:max_x]
    dx = (x1 - x0) * scale.dx_m
    dy = (y1 - y0) * scale.dy_m
    denom = dx * dx + dy * dy
    if denom <= 1.0e-24:
        draw_ellipse(mask, x0, y0, radius_x, radius_y, value)
        return
    rel_x = (xx - x0) * scale.dx_m
    rel_y = (yy - y0) * scale.dy_m
    t = (rel_x * dx + rel_y * dy) / denom
    t = np.clip(t, 0.0, 1.0)
    px = t * dx
    py = t * dy
    region = (rel_x - px) ** 2 + (rel_y - py) ** 2 <= half_width_m ** 2
    mask[min_y:max_y, min_x:max_x][region] = value


def _pixel_scale(dl_m: Optional[float] = None, dl_x_m: Optional[float] = None, dl_y_m: Optional[float] = None) -> PixelScale:
    if dl_x_m is None:
        dl_x_m = dl_m
    if dl_y_m is None:
        dl_y_m = dl_m
    if dl_x_m is None or dl_y_m is None:
        raise ValueError("Provide either dl_m or both dl_x_m/dl_y_m")
    return PixelScale(dx_m=max(float(dl_x_m), 1.0e-12), dy_m=max(float(dl_y_m), 1.0e-12))


def infer_raw_root_from_sim_root(sim_root: Path) -> Path:
    parent = sim_root.parent
    if parent.name.lower() == "variation":
        return parent.parent
    return parent


def _canonical_family_key(dataset_family: str, raw_root: Path) -> str:
    text = f"{dataset_family} {raw_root.name}".lower().replace("-", "_")
    if "se_si_array" in text or "se_array" in text:
        return "tuhh_se_array_lhs"
    if "diff_si_array" in text or "diff_array" in text:
        return "tuhh_diff_array_lhs"
    if "diff_si_link" in text or "diff_link" in text:
        return "legacy_diff_link"
    return ""


def _cst_job_module_name(dataset_family: str, raw_root: Path) -> str:
    family_key = _canonical_family_key(dataset_family, raw_root)
    if family_key == "legacy_diff_link":
        return "tools.cst_anchor_automation.generate_cst_anchor_jobs"
    if family_key == "tuhh_diff_array_lhs":
        return "tools.cst_diff_array_automation.generate_cst_anchor_jobs"
    if family_key == "tuhh_se_array_lhs":
        return "tools.cst_se_array_automation.generate_cst_anchor_jobs"
    return ""


def _stringify_row(row: Dict[str, object]) -> Dict[str, str]:
    return {str(key): "" if value is None else str(value) for key, value in row.items()}


def build_cst_anchor_job(
    *,
    sim_root: Path,
    raw_sim_id: int,
    row: Optional[Dict[str, object]],
    dataset_family: str,
) -> Optional[Dict[str, object]]:
    raw_root = infer_raw_root_from_sim_root(sim_root)
    module_name = _cst_job_module_name(dataset_family, raw_root)
    if not module_name:
        return None
    if row is None:
        raise ValueError(f"Cannot build CST-aligned geometry for {sim_root}: missing parameter.csv row")
    module = importlib.import_module(module_name)
    return module.build_job(
        int(raw_sim_id),
        _stringify_row(row),
        raw_root,
        CST_REFERENCE_FREQ_GHZ,
        CST_FMIN_GHZ,
        CST_FMAX_GHZ,
        CST_DEFAULT_BOARD_WIDTH_MM,
        CST_DEFAULT_EDGE_MARGIN_MM,
    )


def board_grid_from_cst_job(cst_job: Dict[str, object], image_size: int) -> BoardGrid:
    geometry = cst_job.get("geometry", {}) if isinstance(cst_job, dict) else {}
    board = geometry.get("board", {}) if isinstance(geometry, dict) else {}
    return BoardGrid(
        x_min_mm=float(board["x_min_mm"]),
        x_max_mm=float(board["x_max_mm"]),
        y_min_mm=float(board["y_min_mm"]),
        y_max_mm=float(board["y_max_mm"]),
        width=int(image_size),
        height=int(image_size),
    )


def _search_grid_range(centers: np.ndarray, lo: float, hi: float) -> Tuple[int, int]:
    if hi < lo:
        lo, hi = hi, lo
    start = int(np.searchsorted(centers, lo, side="left"))
    stop = int(np.searchsorted(centers, hi, side="right"))
    return max(start, 0), min(stop, int(centers.shape[0]))


def draw_circle_mm(mask: np.ndarray, grid: BoardGrid, cx_mm: float, cy_mm: float, radius_mm: float, value: float) -> None:
    if radius_mm <= 0:
        return
    height, width = mask.shape
    xs_all = grid.x_centers(0, width)
    ys_all = grid.y_centers(0, height)
    x0, x1 = _search_grid_range(xs_all, float(cx_mm) - float(radius_mm), float(cx_mm) + float(radius_mm))
    y0, y1 = _search_grid_range(ys_all, float(cy_mm) - float(radius_mm), float(cy_mm) + float(radius_mm))
    if x1 <= x0:
        ix = int(np.argmin(np.abs(xs_all - float(cx_mm))))
        x0, x1 = ix, ix + 1
    if y1 <= y0:
        iy = int(np.argmin(np.abs(ys_all - float(cy_mm))))
        y0, y1 = iy, iy + 1
    xs = xs_all[x0:x1]
    ys = ys_all[y0:y1]
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    region = (xx - float(cx_mm)) ** 2 + (yy - float(cy_mm)) ** 2 <= float(radius_mm) ** 2
    if not bool(np.any(region)):
        iy = int(np.argmin(np.abs(ys_all - float(cy_mm))))
        ix = int(np.argmin(np.abs(xs_all - float(cx_mm))))
        mask[iy, ix] = value
        return
    mask[y0:y1, x0:x1][region] = value


def draw_rect_mm(
    mask: np.ndarray,
    grid: BoardGrid,
    x_min_mm: float,
    x_max_mm: float,
    y_min_mm: float,
    y_max_mm: float,
    value: float,
) -> None:
    height, width = mask.shape
    xs_all = grid.x_centers(0, width)
    ys_all = grid.y_centers(0, height)
    x0, x1 = _search_grid_range(xs_all, float(x_min_mm), float(x_max_mm))
    y0, y1 = _search_grid_range(ys_all, float(y_min_mm), float(y_max_mm))
    if x1 <= x0:
        x_mid = 0.5 * (float(x_min_mm) + float(x_max_mm))
        ix = int(np.argmin(np.abs(xs_all - x_mid)))
        x0, x1 = ix, ix + 1
    if y1 <= y0:
        y_mid = 0.5 * (float(y_min_mm) + float(y_max_mm))
        iy = int(np.argmin(np.abs(ys_all - y_mid)))
        y0, y1 = iy, iy + 1
    mask[y0:y1, x0:x1] = value


def cst_conductor_layers(cst_job: Dict[str, object]) -> List[Dict[str, object]]:
    geometry = cst_job.get("geometry", {}) if isinstance(cst_job, dict) else {}
    stack = geometry.get("stack", {}) if isinstance(geometry, dict) else {}
    conductors = stack.get("conductors", []) if isinstance(stack, dict) else []
    return [dict(item) for item in conductors if isinstance(item, dict)]


def _cst_layer_name_for_index(cst_job: Dict[str, object], layer_idx: int, fallback_type: str) -> str:
    conductors = cst_conductor_layers(cst_job)
    if 0 <= int(layer_idx) < len(conductors):
        return str(conductors[int(layer_idx)].get("name", f"L{int(layer_idx)+1:02d}_{fallback_type}"))
    return f"L{int(layer_idx)+1:02d}_{fallback_type}"


def _cst_layer_kind_for_index(cst_job: Dict[str, object], layer_idx: int, fallback_type: str) -> str:
    conductors = cst_conductor_layers(cst_job)
    if 0 <= int(layer_idx) < len(conductors):
        return str(conductors[int(layer_idx)].get("kind", fallback_type)).upper()
    return str(fallback_type).upper()


def _iter_cst_antipads_for_layer(cst_job: Dict[str, object], layer_name: str) -> Iterable[Dict[str, object]]:
    geometry = cst_job.get("geometry", {}) if isinstance(cst_job, dict) else {}
    antipads = geometry.get("antipads", {}) if isinstance(geometry, dict) else {}
    if isinstance(antipads, dict):
        values = []
        for group in antipads.values():
            if isinstance(group, list):
                values.extend(item for item in group if isinstance(item, dict))
    elif isinstance(antipads, list):
        values = [item for item in antipads if isinstance(item, dict)]
    else:
        values = []
    for item in values:
        if str(item.get("target_layer", "")) == str(layer_name):
            yield item


def build_cst_geometry_for_layer(
    cst_job: Dict[str, object],
    layer_idx: int,
    layer_type: str,
    image_size: int,
) -> np.ndarray:
    geometry = cst_job.get("geometry", {}) if isinstance(cst_job, dict) else {}
    grid = board_grid_from_cst_job(cst_job, image_size=image_size)
    layer_name = _cst_layer_name_for_index(cst_job, layer_idx, layer_type)
    layer_kind = _cst_layer_kind_for_index(cst_job, layer_idx, layer_type)
    mask = np.zeros((image_size, image_size), dtype=np.float32)

    if layer_kind in {"G", "P"}:
        mask.fill(1.0)
        for antipad in _iter_cst_antipads_for_layer(cst_job, layer_name):
            draw_circle_mm(
                mask,
                grid,
                float(antipad["x_mm"]),
                float(antipad["y_mm"]),
                float(antipad["radius_mm"]),
                0.0,
            )
        return np.clip(mask, 0.0, 1.0)

    if layer_kind == "S":
        for pad in geometry.get("signal_pads", []) if isinstance(geometry, dict) else []:
            if not isinstance(pad, dict) or str(pad.get("layer_name", "")) != layer_name:
                continue
            draw_circle_mm(mask, grid, float(pad["x_mm"]), float(pad["y_mm"]), float(pad["radius_mm"]), 1.0)
        for signal_layer in geometry.get("signal_layers", []) if isinstance(geometry, dict) else []:
            if not isinstance(signal_layer, dict) or str(signal_layer.get("layer_name", "")) != layer_name:
                continue
            for pair in signal_layer.get("pairs", []):
                if not isinstance(pair, dict):
                    continue
                for segment in pair.get("segments", []):
                    if not isinstance(segment, dict):
                        continue
                    draw_rect_mm(
                        mask,
                        grid,
                        float(segment["x_min_mm"]),
                        float(segment["x_max_mm"]),
                        float(segment["y_min_mm"]),
                        float(segment["y_max_mm"]),
                        1.0,
                    )
        return np.clip(mask, 0.0, 1.0)

    return mask


def _array_id_from_name(name: object) -> int:
    match = re.search(r"arr(\d+)", str(name), flags=re.IGNORECASE)
    return int(match.group(1)) if match else -1


def _cst_port_signal_xy(port: Dict[str, object], via_by_name: Dict[str, Dict[str, object]]) -> Tuple[float, float]:
    signal_via_name = str(port.get("signal_via", ""))
    via = via_by_name.get(signal_via_name)
    if via is not None:
        return float(via["x_mm"]), float(via["y_mm"])
    start = port.get("start_xyz_mm", None)
    if isinstance(start, (list, tuple)) and len(start) >= 2:
        return float(start[0]), float(start[1])
    return float("nan"), float("nan")


def build_cst_port_masks(cst_job: Dict[str, object], image_size: int) -> Tuple[np.ndarray, np.ndarray]:
    geometry = cst_job.get("geometry", {}) if isinstance(cst_job, dict) else {}
    dimensions = cst_job.get("dimensions_mm", {}) if isinstance(cst_job, dict) else {}
    grid = board_grid_from_cst_job(cst_job, image_size=image_size)
    port_mask = np.zeros((image_size, image_size), dtype=np.float32)
    src_mask = np.zeros((image_size, image_size), dtype=np.float32)
    ports = [dict(item) for item in geometry.get("ports", []) if isinstance(item, dict)] if isinstance(geometry, dict) else []
    vias = [dict(item) for item in geometry.get("vias", []) if isinstance(item, dict)] if isinstance(geometry, dict) else []
    via_by_name = {str(via.get("name", "")): via for via in vias}
    radius_mm = float(dimensions.get("via_radius_mm", 0.1))
    array_ids = [_array_id_from_name(port.get("array", "")) for port in ports]
    source_array_id = min([value for value in array_ids if value >= 0], default=-1)

    for port in ports:
        x_mm, y_mm = _cst_port_signal_xy(port, via_by_name)
        if not math.isfinite(x_mm) or not math.isfinite(y_mm):
            continue
        draw_circle_mm(port_mask, grid, x_mm, y_mm, radius_mm, 1.0)
        if _array_id_from_name(port.get("array", "")) == source_array_id:
            draw_circle_mm(src_mask, grid, x_mm, y_mm, 0.7 * radius_mm, 1.0)
    return np.clip(port_mask, 0.0, 1.0), np.clip(src_mask, 0.0, 1.0)


def build_cst_per_port_data(
    cst_job: Dict[str, object],
    image_size: int,
    n_ports_touchstone: int,
) -> Dict[str, object]:
    geometry = cst_job.get("geometry", {}) if isinstance(cst_job, dict) else {}
    dimensions = cst_job.get("dimensions_mm", {}) if isinstance(cst_job, dict) else {}
    grid = board_grid_from_cst_job(cst_job, image_size=image_size)
    ports = [dict(item) for item in geometry.get("ports", []) if isinstance(item, dict)] if isinstance(geometry, dict) else []
    vias = [dict(item) for item in geometry.get("vias", []) if isinstance(item, dict)] if isinstance(geometry, dict) else []
    via_by_name = {str(via.get("name", "")): via for via in vias}
    ports_by_number = {int(port.get("port_number", idx + 1)): port for idx, port in enumerate(ports)}
    port_count = max(int(n_ports_touchstone), len(ports), 0)
    radius_mm = float(dimensions.get("via_radius_mm", 0.1))
    source_array_id = min(
        [_array_id_from_name(port.get("array", "")) for port in ports if _array_id_from_name(port.get("array", "")) >= 0],
        default=-1,
    )

    per_port_masks = np.zeros((port_count, image_size, image_size), dtype=np.float32)
    valid_flags = np.zeros((port_count,), dtype=np.float32)
    source_flags = np.zeros((port_count,), dtype=np.float32)
    pair_ids = np.full((port_count,), -1, dtype=np.int64)
    array_ids = np.full((port_count,), -1, dtype=np.int64)
    signal_indices = np.full((port_count,), -1, dtype=np.int64)
    direction_codes = np.zeros((port_count,), dtype=np.int64)
    xy_px = np.full((port_count, 2), -1.0, dtype=np.float32)
    labels: List[str] = []
    directions: List[str] = []

    for idx in range(port_count):
        port = ports_by_number.get(idx + 1)
        if port is None:
            labels.append(f"missing_port_{idx+1}")
            directions.append("")
            continue
        x_mm, y_mm = _cst_port_signal_xy(port, via_by_name)
        if math.isfinite(x_mm) and math.isfinite(y_mm):
            draw_circle_mm(per_port_masks[idx], grid, x_mm, y_mm, radius_mm, 1.0)
            xy_px[idx, 0] = float(grid.x_to_px(x_mm))
            xy_px[idx, 1] = float(grid.y_to_px(y_mm))
            valid_flags[idx] = 1.0
        array_id = _array_id_from_name(port.get("array", ""))
        signal_index = _safe_int(port.get("signal_index"), -1)
        array_ids[idx] = array_id
        signal_indices[idx] = signal_index
        pair_ids[idx] = ((signal_index + 1) // 2) if signal_index >= 0 else -1
        source_flags[idx] = 1.0 if array_id == source_array_id else 0.0
        direction = str(port.get("direction", ""))
        direction_codes[idx] = _direction_code(direction)
        labels.append(str(port.get("signal_via", f"port_{idx+1}")))
        directions.append(direction)

    return {
        "per_port_masks": torch.from_numpy(per_port_masks),
        "per_port_valid_flags": torch.from_numpy(valid_flags),
        "per_port_source_flags": torch.from_numpy(source_flags),
        "per_port_pair_ids": torch.from_numpy(pair_ids),
        "per_port_array_ids": torch.from_numpy(array_ids),
        "per_port_signal_indices": torch.from_numpy(signal_indices),
        "per_port_direction_codes": torch.from_numpy(direction_codes),
        "per_port_xy_px": torch.from_numpy(xy_px),
        "per_port_metadata": {
            "order_source": "cst_anchor_ports",
            "labels": labels,
            "directions": directions,
            "touchstone_port_count": int(n_ports_touchstone),
            "materialized_port_count": int(port_count),
            "coordinate_mode": "cst_board_xy",
        },
    }


def cst_signal_route_labels(cst_job: Dict[str, object]) -> List[str]:
    geometry = cst_job.get("geometry", {}) if isinstance(cst_job, dict) else {}
    labels: List[str] = []
    for signal_layer in geometry.get("signal_layers", []) if isinstance(geometry, dict) else []:
        if not isinstance(signal_layer, dict):
            continue
        layer_name = str(signal_layer.get("layer_name", ""))
        for pair in signal_layer.get("pairs", []):
            if not isinstance(pair, dict):
                continue
            labels.append(f"{layer_name}:{pair.get('group_label', '')}:{pair.get('signal_instance_label', pair.get('token', ''))}")
    return labels


def group_signal_pairs(vias: Sequence[ViaInstance]) -> Dict[str, List[ViaInstance]]:
    groups: Dict[str, List[ViaInstance]] = defaultdict(list)
    for via in vias:
        if via.kind != "S" or via.pair_id is None:
            continue
        groups[f"arr{via.array_id}_pair{via.pair_id}"].append(via)
    return {key: sorted(value, key=lambda item: item.index) for key, value in sorted(groups.items())}


def group_signal_routes(vias: Sequence[ViaInstance]) -> Dict[str, List[ViaInstance]]:
    """Group signal endpoints that represent the same cross-array route."""
    by_signal: Dict[int, List[ViaInstance]] = defaultdict(list)
    for via in vias:
        if via.kind != "S":
            continue
        by_signal[int(via.index)].append(via)

    routes: Dict[str, List[ViaInstance]] = {}
    for signal_index, members in sorted(by_signal.items()):
        array_ids = {int(item.array_id) for item in members}
        if len(array_ids) < 2:
            continue
        link_ids = sorted({int(item.link_id) for item in members if item.link_id is not None})
        if len(link_ids) == 1:
            label = f"link{link_ids[0]}_sig{signal_index}"
        else:
            label = f"sig{signal_index}"
        routes[label] = sorted(members, key=lambda item: (float(item.x_px), float(item.y_px), int(item.array_id)))
    return routes


def build_geometry_for_layer(
    layer_type: str,
    vias: Sequence[ViaInstance],
    pair_groups: Dict[str, List[ViaInstance]],
    route_groups: Optional[Dict[str, List[ViaInstance]]],
    image_size: int,
    params: MaterialParams,
    dl_m: Optional[float] = None,
    dl_x_m: Optional[float] = None,
    dl_y_m: Optional[float] = None,
) -> np.ndarray:
    geometry = np.zeros((image_size, image_size), dtype=np.float32)
    scale = _pixel_scale(dl_m=dl_m, dl_x_m=dl_x_m, dl_y_m=dl_y_m)

    pad_radius_x_px = max(params.via_radius_m / scale.dx_m, 0.5)
    pad_radius_y_px = max(params.via_radius_m / scale.dy_m, 0.5)
    antipad_radius_x_px = max(params.antipad_radius_m / scale.dx_m, pad_radius_x_px + 0.5)
    antipad_radius_y_px = max(params.antipad_radius_m / scale.dy_m, pad_radius_y_px + 0.5)
    trace_half_width_m = max(0.5 * params.trace_width_m, 0.5 * scale.min_m)

    if layer_type in {"G", "P"}:
        geometry.fill(1.0)
        keep_kind = layer_type
        for via in vias:
            if via.kind != keep_kind:
                draw_ellipse(geometry, via.x_px, via.y_px, antipad_radius_x_px, antipad_radius_y_px, 0.0)
    elif layer_type == "S":
        for via in vias:
            if via.kind == "S":
                draw_ellipse(geometry, via.x_px, via.y_px, pad_radius_x_px, pad_radius_y_px, 1.0)
        for members in pair_groups.values():
            if len(members) >= 2:
                a = members[0]
                b = members[1]
                draw_metric_line(geometry, a.x_px, a.y_px, b.x_px, b.y_px, trace_half_width_m, scale, 1.0)
        for members in (route_groups or {}).values():
            if len(members) < 2:
                continue
            for a, b in zip(members, members[1:]):
                if int(a.array_id) == int(b.array_id):
                    continue
                draw_metric_line(geometry, a.x_px, a.y_px, b.x_px, b.y_px, trace_half_width_m, scale, 1.0)
    else:
        for via in vias:
            if via.kind == "S":
                draw_ellipse(geometry, via.x_px, via.y_px, pad_radius_x_px, pad_radius_y_px, 1.0)

    return geometry


def build_binary_masks(
    vias: Sequence[ViaInstance],
    image_size: int,
    params: MaterialParams,
    dl_m: Optional[float] = None,
    dl_x_m: Optional[float] = None,
    dl_y_m: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    port_mask = np.zeros((image_size, image_size), dtype=np.float32)
    src_mask = np.zeros((image_size, image_size), dtype=np.float32)
    signal_vias = [v for v in vias if v.kind == "S"]
    if not signal_vias:
        return port_mask, src_mask

    scale = _pixel_scale(dl_m=dl_m, dl_x_m=dl_x_m, dl_y_m=dl_y_m)
    port_radius_x_px = max(params.via_radius_m / scale.dx_m, 0.5)
    port_radius_y_px = max(params.via_radius_m / scale.dy_m, 0.5)
    src_radius_x_px = max(0.7 * port_radius_x_px, 0.5)
    src_radius_y_px = max(0.7 * port_radius_y_px, 0.5)
    source_array_id = min(v.array_id for v in signal_vias)

    for via in signal_vias:
        draw_ellipse(port_mask, via.x_px, via.y_px, port_radius_x_px, port_radius_y_px, 1.0)
        if via.array_id == source_array_id:
            draw_ellipse(src_mask, via.x_px, via.y_px, src_radius_x_px, src_radius_y_px, 1.0)

    return np.clip(port_mask, 0.0, 1.0), np.clip(src_mask, 0.0, 1.0)


def build_per_port_data(
    vias: Sequence[ViaInstance],
    raw_signals: Sequence[RawSignalInfo],
    image_size: int,
    params: MaterialParams,
    dl_m: Optional[float] = None,
    dl_x_m: Optional[float] = None,
    dl_y_m: Optional[float] = None,
    n_ports_touchstone: int = 0,
) -> Dict[str, object]:
    signal_vias = [v for v in vias if v.kind == "S"]
    source_array_id = min((v.array_id for v in signal_vias), default=0)
    scale = _pixel_scale(dl_m=dl_m, dl_x_m=dl_x_m, dl_y_m=dl_y_m)
    port_radius_x_px = max(params.via_radius_m / scale.dx_m, 0.5)
    port_radius_y_px = max(params.via_radius_m / scale.dy_m, 0.5)
    port_count = max(int(n_ports_touchstone), 0)

    via_lookup: Dict[Tuple[int, int], ViaInstance] = {}
    for via in signal_vias:
        via_lookup[(int(via.array_id), int(via.index))] = via

    order_source = "raw_signals" if raw_signals else "signal_vias_fallback"
    ordered_entries: List[Tuple[Optional[RawSignalInfo], Optional[ViaInstance]]] = []

    if raw_signals:
        for info in raw_signals[:port_count]:
            via = via_lookup.get((int(info.array_id), int(info.signal_index)))
            ordered_entries.append((info, via))
        while len(ordered_entries) < port_count:
            ordered_entries.append((None, None))
    else:
        sorted_vias = sorted(signal_vias, key=lambda item: (int(item.array_id), int(item.index)))
        for via in sorted_vias[:port_count]:
            ordered_entries.append((None, via))
        while len(ordered_entries) < port_count:
            ordered_entries.append((None, None))

    per_port_masks = np.zeros((port_count, image_size, image_size), dtype=np.float32)
    valid_flags = np.zeros((port_count,), dtype=np.float32)
    source_flags = np.zeros((port_count,), dtype=np.float32)
    pair_ids = np.full((port_count,), -1, dtype=np.int64)
    array_ids = np.full((port_count,), -1, dtype=np.int64)
    signal_indices = np.full((port_count,), -1, dtype=np.int64)
    direction_codes = np.zeros((port_count,), dtype=np.int64)
    xy_px = np.full((port_count, 2), -1.0, dtype=np.float32)
    labels: List[str] = []
    directions: List[str] = []

    for idx, (info, via) in enumerate(ordered_entries):
        if via is not None:
            draw_ellipse(per_port_masks[idx], via.x_px, via.y_px, port_radius_x_px, port_radius_y_px, 1.0)
            valid_flags[idx] = 1.0
            source_flags[idx] = 1.0 if int(via.array_id) == int(source_array_id) else 0.0
            pair_ids[idx] = int(via.pair_id) if via.pair_id is not None else -1
            array_ids[idx] = int(via.array_id)
            signal_indices[idx] = int(via.index)
            xy_px[idx, 0] = float(via.x_px)
            xy_px[idx, 1] = float(via.y_px)
            labels.append(str(via.label))
        else:
            labels.append(f"missing_port_{idx+1}")

        if info is not None:
            if array_ids[idx] < 0:
                array_ids[idx] = int(info.array_id)
            if signal_indices[idx] < 0:
                signal_indices[idx] = int(info.signal_index)
            direction_codes[idx] = _direction_code(info.direction)
            directions.append(str(info.direction))
        else:
            directions.append("")

    return {
        "per_port_masks": torch.from_numpy(per_port_masks),
        "per_port_valid_flags": torch.from_numpy(valid_flags),
        "per_port_source_flags": torch.from_numpy(source_flags),
        "per_port_pair_ids": torch.from_numpy(pair_ids),
        "per_port_array_ids": torch.from_numpy(array_ids),
        "per_port_signal_indices": torch.from_numpy(signal_indices),
        "per_port_direction_codes": torch.from_numpy(direction_codes),
        "per_port_xy_px": torch.from_numpy(xy_px),
        "per_port_metadata": {
            "order_source": order_source,
            "labels": labels,
            "directions": directions,
            "touchstone_port_count": int(n_ports_touchstone),
            "materialized_port_count": int(port_count),
        },
    }


def build_scalars(layer_sequence: Sequence[str], params: MaterialParams) -> np.ndarray:
    num_layers = len(layer_sequence)
    scalars = np.zeros((num_layers, 7), dtype=np.float32)
    for idx, layer_type in enumerate(layer_sequence):
        z_norm = float(idx) / float(max(num_layers - 1, 1))
        is_signal = 1.0 if layer_type == "S" else 0.0
        is_ground = 1.0 if layer_type == "G" else 0.0
        is_power = 1.0 if layer_type == "P" else 0.0
        scalars[idx] = np.array(
            [
                z_norm,
                float(params.tmet_m),
                float(params.er),
                float(params.loss_tan),
                is_signal,
                is_ground,
                is_power,
            ],
            dtype=np.float32,
        )
    return scalars


def parse_touchstone_option_line(line: str) -> Tuple[str, str]:
    tokens = line.strip()[1:].split()
    if len(tokens) < 4:
        raise ValueError(f"Malformed Touchstone option line: {line!r}")
    freq_unit = tokens[0].lower()
    parameter_kind = tokens[1].lower()
    value_format = tokens[2].lower()
    if parameter_kind != "s":
        raise ValueError(f"Only S-parameter Touchstone files are supported, got: {parameter_kind}")
    return freq_unit, value_format


def freq_scale_hz(freq_unit: str) -> float:
    mapping = {
        "hz": 1.0,
        "khz": 1.0e3,
        "mhz": 1.0e6,
        "ghz": 1.0e9,
    }
    if freq_unit not in mapping:
        raise ValueError(f"Unsupported Touchstone frequency unit: {freq_unit}")
    return mapping[freq_unit]


def pair_to_complex(a: float, b: float, value_format: str) -> complex:
    if value_format == "ri":
        return complex(a, b)
    if value_format == "ma":
        angle = math.radians(b)
        return complex(a * math.cos(angle), a * math.sin(angle))
    if value_format == "db":
        mag = 10.0 ** (a / 20.0)
        angle = math.radians(b)
        return complex(mag * math.cos(angle), mag * math.sin(angle))
    raise ValueError(f"Unsupported Touchstone value format: {value_format}")


def parse_touchstone(path: Path) -> Tuple[np.ndarray, np.ndarray, int]:
    match = TOUCHSTONE_EXT_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot infer port count from Touchstone extension: {path.name}")
    n_ports = int(match.group(1))
    freq_unit = "hz"
    value_format = "ri"
    numeric_tokens: List[float] = []

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("!"):
                continue
            if line.startswith("#"):
                freq_unit, value_format = parse_touchstone_option_line(line)
                continue
            line = line.split("!")[0].strip()
            if not line:
                continue
            for token in line.replace(",", " ").split():
                numeric_tokens.append(float(token))

    block = 1 + 2 * n_ports * n_ports
    if len(numeric_tokens) % block != 0:
        raise ValueError(
            f"Touchstone numeric token count mismatch for {path}: "
            f"tokens={len(numeric_tokens)}, block={block}"
        )

    n_freqs = len(numeric_tokens) // block
    freqs = np.zeros((n_freqs,), dtype=np.float32)
    targets = np.zeros((n_freqs, 2 * n_ports * n_ports), dtype=np.float32)
    scale = freq_scale_hz(freq_unit)

    offset = 0
    for i in range(n_freqs):
        freqs[i] = float(numeric_tokens[offset] * scale)
        offset += 1
        values = numeric_tokens[offset: offset + 2 * n_ports * n_ports]
        offset += 2 * n_ports * n_ports
        complex_vals = [pair_to_complex(values[j], values[j + 1], value_format) for j in range(0, len(values), 2)]
        mat = np.asarray(complex_vals, dtype=np.complex64).reshape(n_ports, n_ports)
        flat = np.empty((2 * n_ports * n_ports,), dtype=np.float32)
        flat[0::2] = mat.real.reshape(-1)
        flat[1::2] = mat.imag.reshape(-1)
        targets[i] = flat
    return freqs, targets, n_ports


def iter_sim_roots(raw_root: Path) -> List[Path]:
    candidates: List[Path] = []
    direct_variation = raw_root / "variation"
    if direct_variation.exists():
        candidates.extend(p for p in direct_variation.iterdir() if p.is_dir())
    else:
        candidates.extend(p for p in raw_root.iterdir() if p.is_dir())

    sim_roots = [p for p in candidates if p.name.lower().startswith("sim_pkg_")]
    return sorted(sim_roots, key=extract_sim_id)


def find_touchstone_file(sim_root: Path) -> Path:
    matches = sorted(sim_root.glob("*.s*p"))
    if not matches:
        raise FileNotFoundError(f"No Touchstone file found under {sim_root}")
    if len(matches) > 1:
        exact = sim_root / f"{sim_root.name}.s{TOUCHSTONE_EXT_RE.search(matches[0].name).group(1)}p" if TOUCHSTONE_EXT_RE.search(matches[0].name) else None
        if exact and exact.exists():
            return exact
    return matches[0]


def build_port_metadata(
    sim_id: int,
    n_ports_touchstone: int,
    vias: Sequence[ViaInstance],
    raw_signals: Sequence[RawSignalInfo],
    params: MaterialParams,
) -> Dict[str, object]:
    warnings: List[str] = []
    n_unique_signal_sites = sum(1 for v in vias if v.kind == "S")
    n_ports_declared = len(raw_signals)
    n_ports_inferred = n_ports_declared if n_ports_declared > 0 else n_unique_signal_sites
    declared_from_params = int(params.signal_amount) * len(sorted({info.array_id for info in raw_signals}) or [1])

    if n_ports_inferred != n_ports_touchstone:
        warnings.append(
            f"inferred logical port count ({n_ports_inferred}) != touchstone port count ({n_ports_touchstone})"
        )
    if n_ports_declared != n_ports_touchstone:
        warnings.append(
            f"via-array declared port count ({n_ports_declared}) != touchstone port count ({n_ports_touchstone})"
        )
    if n_unique_signal_sites != n_ports_declared:
        warnings.append(
            f"unique signal-site count ({n_unique_signal_sites}) != raw signal-endpoint count ({n_ports_declared})"
        )
    if declared_from_params > 0 and declared_from_params != n_ports_declared:
        warnings.append(
            f"parameter.csv signal count ({declared_from_params}) != via-array declared count ({n_ports_declared})"
        )

    return {
        "sim_id": int(sim_id),
        "n_ports_touchstone": int(n_ports_touchstone),
        "n_ports_inferred": int(n_ports_inferred),
        "n_ports_declared_in_via": int(n_ports_declared),
        "n_unique_signal_sites": int(n_unique_signal_sites),
        "n_ports_declared_in_params": int(declared_from_params),
        "is_port_count_consistent": bool(n_ports_inferred == n_ports_touchstone),
        "is_declared_count_consistent": bool(n_ports_declared == n_ports_touchstone),
        "warnings": warnings,
    }


def build_sample(
    sim_root: Path,
    parameter_rows: Dict[int, Dict[str, object]],
    image_size: int,
    margin_frac: float,
    length_unit: str,
    sim_id_offset: int = 0,
    dataset_family: str = "",
) -> Dict[str, object]:
    raw_sim_id = extract_sim_id(sim_root)
    sim_id = int(raw_sim_id) + int(sim_id_offset)
    row = parameter_rows.get(raw_sim_id)
    params = material_params_from_row(row, length_unit=length_unit)

    stackup_path = sim_root / "stackup.txt"
    via_path = sim_root / "via_array.txt"
    touchstone_path = find_touchstone_file(sim_root)

    layer_sequence = parse_stackup(stackup_path)
    template, raw_signals, _, _ = parse_via_array(via_path)
    vias, pair_labels = instantiate_vias(template, raw_signals)
    if not vias:
        raise ValueError(f"No vias instantiated for {sim_root}")

    freqs, targets, n_ports = parse_touchstone(touchstone_path)
    num_layers = len(layer_sequence)
    images = np.zeros((num_layers, 3, image_size, image_size), dtype=np.float32)
    cst_job = build_cst_anchor_job(
        sim_root=sim_root,
        raw_sim_id=raw_sim_id,
        row=row,
        dataset_family=dataset_family,
    )

    pitch_x_px = 0.0
    pitch_y_px = 0.0
    route_labels: List[str] = []
    route_count = 0
    coordinate_mode = "topology_grid"
    geometry_route_mode = "same_signal_straight_cross_array_on_signal_layers"

    if cst_job is not None:
        board_grid = board_grid_from_cst_job(cst_job, image_size=image_size)
        dl_x_m = board_grid.dx_m
        dl_y_m = board_grid.dy_m
        dl_m = min(dl_x_m, dl_y_m)
        port_mask, src_mask = build_cst_port_masks(cst_job, image_size=image_size)
        per_port_data = build_cst_per_port_data(cst_job, image_size=image_size, n_ports_touchstone=n_ports)
        route_labels = cst_signal_route_labels(cst_job)
        route_count = len(route_labels)
        coordinate_mode = "cst_board_xy"
        geometry_route_mode = "cst_anchor_layer_specific_routes"
        for layer_idx, layer_type in enumerate(layer_sequence):
            images[layer_idx, 0] = build_cst_geometry_for_layer(
                cst_job=cst_job,
                layer_idx=layer_idx,
                layer_type=layer_type,
                image_size=image_size,
            )
            images[layer_idx, 1] = port_mask
            images[layer_idx, 2] = src_mask
    else:
        pitch_x_px, pitch_y_px = assign_pixel_coordinates(vias, image_size=image_size, margin_frac=margin_frac)
        dl_x_m = max(params.pitch_x_m, 1.0e-9) / max(pitch_x_px, 1.0)
        dl_y_m = max(params.pitch_y_m, 1.0e-9) / max(pitch_y_px, 1.0)
        dl_m = min(dl_x_m, dl_y_m)

        pair_groups = group_signal_pairs(vias)
        route_groups = group_signal_routes(vias)
        port_mask, src_mask = build_binary_masks(
            vias=vias,
            image_size=image_size,
            params=params,
            dl_m=dl_m,
            dl_x_m=dl_x_m,
            dl_y_m=dl_y_m,
        )
        route_labels = list(route_groups.keys())
        route_count = len(route_groups)
        for layer_idx, layer_type in enumerate(layer_sequence):
            geometry = build_geometry_for_layer(
                layer_type=layer_type,
                vias=vias,
                pair_groups=pair_groups,
                route_groups=route_groups,
                image_size=image_size,
                params=params,
                dl_m=dl_m,
                dl_x_m=dl_x_m,
                dl_y_m=dl_y_m,
            )
            images[layer_idx, 0] = geometry
            images[layer_idx, 1] = port_mask
            images[layer_idx, 2] = src_mask

        per_port_data = build_per_port_data(
            vias=vias,
            raw_signals=raw_signals,
            image_size=image_size,
            params=params,
            dl_m=dl_m,
            dl_x_m=dl_x_m,
            dl_y_m=dl_y_m,
            n_ports_touchstone=n_ports,
        )

    scalars = build_scalars(layer_sequence=layer_sequence, params=params)
    port_metadata = build_port_metadata(
        sim_id=sim_id,
        n_ports_touchstone=n_ports,
        vias=vias,
        raw_signals=raw_signals,
        params=params,
    )

    sample: Dict[str, object] = {
        "sim_id": int(sim_id),
        "source_sim_id": int(raw_sim_id),
        "dataset_family": str(dataset_family),
        "images": torch.from_numpy(images),
        "scalars": torch.from_numpy(scalars),
        "targets": torch.from_numpy(targets),
        "freqs": torch.from_numpy(freqs),
        "num_layers": int(num_layers),
        "num_ports": int(n_ports),
        "num_freqs": int(freqs.shape[0]),
        "layer_sequence": list(layer_sequence),
        "port_metadata": port_metadata,
        "per_port_masks": per_port_data["per_port_masks"],
        "per_port_valid_flags": per_port_data["per_port_valid_flags"],
        "per_port_source_flags": per_port_data["per_port_source_flags"],
        "per_port_pair_ids": per_port_data["per_port_pair_ids"],
        "per_port_array_ids": per_port_data["per_port_array_ids"],
        "per_port_signal_indices": per_port_data["per_port_signal_indices"],
        "per_port_direction_codes": per_port_data["per_port_direction_codes"],
        "per_port_xy_px": per_port_data["per_port_xy_px"],
        "per_port_metadata": per_port_data["per_port_metadata"],
        "source_files": {
            "sim_root": str(sim_root),
            "touchstone": str(touchstone_path),
            "stackup": str(stackup_path),
            "via_array": str(via_path),
        },
        "conversion_metadata": {
            "image_size": int(image_size),
            "margin_frac": float(margin_frac),
            "length_unit": resolve_length_unit(length_unit, row),
            "parameter_source": params.parameter_source,
            "sim_id_offset": int(sim_id_offset),
            "raw_sim_id": int(raw_sim_id),
            "dataset_family": str(dataset_family),
            "pitch_px": {"x": float(pitch_x_px), "y": float(pitch_y_px)},
            "dl_m": float(dl_m),
            "dl_x_m": float(dl_x_m),
            "dl_y_m": float(dl_y_m),
            "pixel_scale_mode": "cst_board_xy_anisotropic" if cst_job is not None else "anisotropic_xy",
            "geometry_coordinate_mode": coordinate_mode,
            "pair_labels": list(pair_labels),
            "route_labels": list(route_labels),
            "route_count": int(route_count),
            "geometry_route_mode": geometry_route_mode,
        },
    }
    if cst_job is not None:
        sample["conversion_metadata"]["cst_anchor_spec_version"] = str(cst_job.get("anchor_spec_version", ""))
        sample["conversion_metadata"]["cst_builder_family"] = _canonical_family_key(dataset_family, infer_raw_root_from_sim_root(sim_root))
        sample["conversion_metadata"]["cst_board_mm"] = dict(cst_job.get("geometry", {}).get("board", {}))
        sample["conversion_metadata"]["cst_conductor_layers"] = [
            str(item.get("name", "")) for item in cst_conductor_layers(cst_job)
        ]
    return sample


def build_index(records: Sequence[Dict[str, object]], out_dir: Path, image_size: int) -> Dict[str, object]:
    port_dist = Counter(int(rec["num_ports"]) for rec in records)
    freq_dist = Counter(int(rec["num_freqs"]) for rec in records)
    layer_dist = Counter(int(rec["num_layers"]) for rec in records)
    warning_dist = Counter()
    for rec in records:
        warnings = rec.get("port_metadata_warnings", [])
        if isinstance(warnings, list):
            warning_dist.update(str(w) for w in warnings)
    family_dist = Counter(str(rec.get("dataset_family", "")) for rec in records)
    pixel_modes = sorted({str(rec.get("pixel_scale_mode", "")) for rec in records if rec.get("pixel_scale_mode", "")})

    return {
        "records": list(records),
        "num_samples": len(records),
        "img_size": int(image_size),
        "port_distribution": dict(sorted(port_dist.items())),
        "freq_distribution": dict(sorted(freq_dist.items())),
        "layer_distribution": dict(sorted(layer_dist.items())),
        "warning_distribution": dict(sorted(warning_dist.items())),
        "dataset_root": str(out_dir.resolve()),
        "route_geometry_repaired": True,
        "pixel_scale_mode": pixel_modes[0] if len(pixel_modes) == 1 else "mixed",
        "family_distribution": dict(sorted(family_dist.items())),
    }


def record_from_sample_file(sample_path: Path) -> Dict[str, object]:
    sample = torch.load(sample_path, weights_only=False, map_location="cpu")
    meta = sample.get("port_metadata", {})
    warnings = meta.get("warnings", []) if isinstance(meta, dict) else []
    per_port_masks = sample.get("per_port_masks")
    materialized_port_count = int(per_port_masks.shape[0]) if torch.is_tensor(per_port_masks) else 0
    dataset_family = str(sample.get("dataset_family", ""))
    source_sim_id = int(sample.get("source_sim_id", sample["sim_id"]))
    conversion_meta = sample.get("conversion_metadata", {})
    if not isinstance(conversion_meta, dict):
        conversion_meta = {}
    return {
        "sim_id": int(sample["sim_id"]),
        "source_sim_id": source_sim_id,
        "dataset_family": dataset_family,
        "file": f"samples/{sample_path.name}",
        "num_layers": int(sample["num_layers"]),
        "num_ports": int(sample["num_ports"]),
        "num_per_port_masks": materialized_port_count,
        "num_freqs": int(sample["num_freqs"]),
        "layer_sequence": list(sample.get("layer_sequence", [])),
        "port_metadata_warnings": list(warnings) if isinstance(warnings, list) else [],
        "dataset_family_normalized": dataset_family,
        "route_geometry_repaired": True,
        "geometry_route_mode": str(conversion_meta.get("geometry_route_mode", "")),
        "geometry_coordinate_mode": str(conversion_meta.get("geometry_coordinate_mode", "")),
        "pixel_scale_mode": str(conversion_meta.get("pixel_scale_mode", "")),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Convert TUHH SI/PI family folders into dataset_3d_individual sample_*.pt files."
    )
    ap.add_argument("--raw_root", type=str, default="Universal-Diff-SI-Link-10MAY2024")
    ap.add_argument("--out_dir", type=str, default="dataset_3d_individual")
    ap.add_argument("--dataset_family", type=str, default="")
    ap.add_argument("--sim_id_offset", type=int, default=0)
    ap.add_argument("--image_size", type=int, default=128)
    ap.add_argument("--margin_frac", type=float, default=0.12)
    ap.add_argument("--length_unit", type=str, default="auto", choices=["auto", "m", "mm", "um", "mil"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--write_index", action="store_true")
    ap.add_argument("--report_json", type=str, default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root)
    out_dir = Path(args.out_dir)
    dataset_family = str(args.dataset_family).strip() if str(args.dataset_family).strip() else raw_root.name
    sim_id_offset = int(args.sim_id_offset)
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    if not raw_root.exists():
        raise FileNotFoundError(f"raw_root not found: {raw_root}")

    parameter_csv = raw_root / "parameter.csv"
    if not parameter_csv.exists():
        raise FileNotFoundError(f"parameter.csv not found under {raw_root}")

    sim_roots = iter_sim_roots(raw_root)
    if args.limit > 0:
        sim_roots = sim_roots[: args.limit]
    if not sim_roots:
        raise FileNotFoundError(f"No sim_pkg_* directories found under {raw_root}")

    parameter_rows = load_parameter_rows(parameter_csv)

    records: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    skipped_existing = 0
    new_writes = 0

    print("=" * 72)
    print("Converting TUHH family dataset")
    print("=" * 72)
    print(f"dataset_family: {dataset_family}")
    print(f"sim_id_offset: {sim_id_offset}")
    print(f"raw_root     : {raw_root}")
    print(f"out_dir      : {out_dir}")
    print(f"num_sim_roots: {len(sim_roots)}")
    print(f"image_size   : {args.image_size}")
    print(f"length_unit  : {args.length_unit}")
    print("=" * 72)

    for idx, sim_root in enumerate(sim_roots, start=1):
        raw_sim_id = extract_sim_id(sim_root)
        sim_id = int(raw_sim_id) + sim_id_offset
        out_path = sample_dir / f"sample_{sim_id:06d}.pt"
        if out_path.exists() and not args.overwrite:
            skipped_existing += 1
            try:
                records.append(record_from_sample_file(out_path))
                print(f"[{idx:04d}/{len(sim_roots):04d}] skip existing sim_id={sim_id} -> {out_path.name}")
            except Exception as exc:
                failures.append({
                    "sim_id": int(sim_id),
                    "source_sim_id": int(raw_sim_id),
                    "sim_root": str(sim_root),
                    "error": repr(exc),
                })
                print(f"[{idx:04d}/{len(sim_roots):04d}] fail existing sim_id={sim_id} source_sim_id={raw_sim_id}: {exc}")
            continue

        try:
            sample = build_sample(
                sim_root=sim_root,
                parameter_rows=parameter_rows,
                image_size=int(args.image_size),
                margin_frac=float(args.margin_frac),
                length_unit=str(args.length_unit),
                sim_id_offset=sim_id_offset,
                dataset_family=dataset_family,
            )
            torch.save(sample, out_path)
            new_writes += 1
            record = record_from_sample_file(out_path)
            records.append(record)
            warn_suffix = f", warnings={len(record['port_metadata_warnings'])}" if record["port_metadata_warnings"] else ""
            print(
                f"[{idx:04d}/{len(sim_roots):04d}] ok sim_id={sim_id} source_sim_id={raw_sim_id} "
                f"layers={record['num_layers']} ports={record['num_ports']} freqs={record['num_freqs']}{warn_suffix}"
            )
        except Exception as exc:
            failures.append({
                "sim_id": int(sim_id),
                "source_sim_id": int(raw_sim_id),
                "sim_root": str(sim_root),
                "error": repr(exc),
            })
            print(f"[{idx:04d}/{len(sim_roots):04d}] fail sim_id={sim_id} source_sim_id={raw_sim_id}: {exc}")

    records = sorted(records, key=lambda item: int(item["sim_id"]))

    index_records = list(records)
    if args.write_index:
        index_records = []
        all_sample_files = sorted(sample_dir.glob("sample_*.pt"))
        for sample_file in all_sample_files:
            try:
                index_records.append(record_from_sample_file(sample_file))
            except Exception as exc:
                failures.append({
                    "sim_id": -1,
                    "source_sim_id": -1,
                    "sim_root": str(sample_file),
                    "error": repr(exc),
                })
                print(f"[index] fail reading {sample_file.name}: {exc}")
        index_records = sorted(index_records, key=lambda item: int(item["sim_id"]))

    index_payload = build_index(records=index_records, out_dir=out_dir, image_size=int(args.image_size))
    if args.write_index:
        index_path = out_dir / "index.pt"
        torch.save(index_payload, index_path)
        print(f"wrote index  : {index_path}")

    report = {
        "dataset_family": dataset_family,
        "sim_id_offset": int(sim_id_offset),
        "raw_root": str(raw_root),
        "out_dir": str(out_dir.resolve()),
        "num_candidates": len(sim_roots),
        "num_written": int(new_writes),
        "num_records_collected": len(records),
        "num_index_records": len(index_records),
        "num_skipped_existing": int(skipped_existing),
        "num_failures": len(failures),
        "failures": failures,
        "index_preview": {
            "num_samples": index_payload["num_samples"],
            "port_distribution": index_payload["port_distribution"],
            "freq_distribution": index_payload["freq_distribution"],
            "layer_distribution": index_payload["layer_distribution"],
        },
    }

    if args.report_json:
        report_path = Path(args.report_json)
    else:
        report_path = out_dir / "conversion_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 72)
    print(f"written      : {new_writes}")
    print(f"records      : {len(records)}")
    print(f"index_records: {len(index_records)}")
    print(f"skipped      : {skipped_existing}")
    print(f"failures     : {len(failures)}")
    print(f"report_json  : {report_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
