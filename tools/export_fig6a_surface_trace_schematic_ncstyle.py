import argparse
import csv
import json
import re
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig6a_board_schematics_20260527"
DEFAULT_CSV_ROOT = REPO_ROOT / "\u91cd\u8981\u8d44\u6599\u5f52\u6863\u76ee\u5f55" / "third_line_Ez_Hy_CSV_6GHz"
DEFAULT_SAMPLE_ROOT = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig6_cst_sphyr_samples_20260526"
DEFAULT_SOURCE_ROOT = Path("fabricated_cst_projects")

CASES = [
    {
        "key": "surface_trace",
        "sample_id": 960001,
        "run_dir": "01_original_rf5_6ghz",
        "odb_name": "odb_pcb_2026_05_22.tgz",
        "vector_layer": "inner_layer1",
        "title": "Surface trace",
        "trace_layer": 0,
        "ground_cut": False,
    },
    {
        "key": "buried_trace",
        "sample_id": 960002,
        "run_dir": "02_impedance_discontinuity_rf5_6ghz",
        "odb_name": "impedance_discontinuity.tgz",
        "vector_layer": "inner_layer1",
        "title": "Buried trace",
        "trace_layer": 1,
        "ground_cut": False,
    },
    {
        "key": "buried_ground_cut",
        "sample_id": 960003,
        "run_dir": "03_crosstalk_rf5_6ghz",
        # Fig. 6a is a controlled schematic: the third board keeps the buried
        # RF5-RF6 route from the second board and adds the Inner2 return-path cut.
        "odb_name": "impedance_discontinuity.tgz",
        "vector_layer": "inner_layer1",
        "title": "Buried trace with ground cut",
        "trace_layer": 1,
        "ground_cut": True,
        "cut_count": 3,
    },
]

COLORS = {
    "board": "#2f7f50",
    "board_edge": "#173d2b",
    "copper": "#b87a2c",
    "copper_light": "#d7a64b",
    "copper_edge": "#6c4819",
    "plane": "#8a6b32",
    "fr4": "#8bbd93",
    "scan": "#3b82c4",
    "leak": "#65c7d5",
    "source": "#f0cf3f",
    "load": "#d54538",
    "cut": "#d75b43",
    "cut_fill": "#f2b0a2",
    "text": "#111111",
}


def _read_stack_rows(csv_root: Path, run_dir: str) -> List[Dict[str, str]]:
    with (csv_root / run_dir / "layer_stack.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _field_bounds(stack_rows: List[Dict[str, str]]) -> Tuple[float, float, float, float]:
    row = next(item for item in stack_rows if item["id"].upper() == "INNER_LAYER1")
    return float(row["xmin_mm"]), float(row["xmax_mm"]), float(row["ymin_mm"]), float(row["ymax_mm"])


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
        if match:
            symbols[idx] = float(match.group(1)) / 1000.0
    return symbols


def _read_feature_text(source_root: Path, odb_name: str, vector_layer: str) -> str:
    odb_path = Path(source_root) / odb_name
    with tarfile.open(odb_path, "r:*") as tf:
        member = tf.extractfile(f"job/steps/pcb/layers/{vector_layer}/features")
        if member is None:
            raise FileNotFoundError(vector_layer)
        return member.read().decode("utf-8", errors="ignore")


def _load_ports(sample_root: Path, sample_id: int) -> Dict[str, Tuple[float, float]]:
    sample = torch.load(sample_root / "samples" / f"sample_{sample_id:06d}.pt", map_location="cpu", weights_only=False)
    port_xy = sample["conversion_metadata"]["port_xy_mm"]
    return {
        "RF5": (float(port_xy["RF5"]["x"]), float(port_xy["RF5"]["y"])),
        "RF6": (float(port_xy["RF6"]["x"]), float(port_xy["RF6"]["y"])),
    }


def _line_width(symbol_diameter_mm: float) -> float:
    return max(0.7, min(3.0, 2.9 * float(symbol_diameter_mm)))


def _rf5_rf6_window(ports: Dict[str, Tuple[float, float]]) -> Tuple[float, float, float, float]:
    ys = [ports["RF5"][1], ports["RF6"][1]]
    y_mid = sum(ys) / 2.0
    # Keep only the routed RF5-RF6 trace family, but use a complete local
    # window rather than a hard crop through edge pads/vias. The upper bound
    # stays below the unrelated upper link; the lower bound includes the full
    # local via/pad array around RF5/RF6.
    return 0.127, 100.0, y_mid - 14.0, y_mid + 7.2


def _inside_window(x: float, y: float, window: Tuple[float, float, float, float]) -> bool:
    x0, x1, y0, y1 = window
    return (x0 <= x <= x1) and (y0 <= y <= y1)


def draw_vector_top_view(
    ax,
    feature_text: str,
    bounds: Tuple[float, float, float, float],
    ports: Dict[str, Tuple[float, float]],
    annotated: bool,
    title: str,
    ground_cut: bool = False,
    cut_count: int = 1,
):
    x_min, x_max, y_min, y_max = bounds
    window = _rf5_rf6_window(ports)
    pad_x = 2.0
    pad_y = 1.2
    ax.set_xlim(x_min - pad_x, x_max + pad_x)
    ax.set_ylim(window[2] - pad_y, window[3] + pad_y)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(
        patches.FancyBboxPatch(
            (x_min, window[2]),
            x_max - x_min,
            window[3] - window[2],
            boxstyle="round,pad=0.0,rounding_size=0.35",
            facecolor=COLORS["board"],
            edgecolor=COLORS["board_edge"],
            linewidth=1.15,
        )
    )

    if ground_cut:
        cut_count = max(1, int(cut_count))
        cut_w = 2.2
        cut_h = (window[3] - window[2]) * 0.80
        cut_y = (window[2] + window[3]) * 0.5 - cut_h / 2.0
        cut_fracs = [0.44, 0.58, 0.72] if cut_count == 3 else [0.58]
        cut_centers = [x_min + frac * (x_max - x_min) for frac in cut_fracs[:cut_count]]
        for cut_x in cut_centers:
            ax.add_patch(
                patches.FancyBboxPatch(
                    (cut_x - cut_w / 2.0, cut_y),
                    cut_w,
                    cut_h,
                    boxstyle="round,pad=0.0,rounding_size=0.20",
                    facecolor=COLORS["cut_fill"],
                    edgecolor=COLORS["cut"],
                    linewidth=0.95,
                    alpha=0.70,
                    zorder=1,
                )
            )

    symbols = _parse_symbols(feature_text)
    for raw in feature_text.splitlines():
        parts = raw.strip().split()
        if not parts:
            continue
        code = parts[0]
        try:
            if code == "L" and len(parts) >= 6:
                x1, y1, x2, y2 = map(float, parts[1:5])
                if not (_inside_window(x1, y1, window) or _inside_window(x2, y2, window)):
                    continue
                symbol = int(parts[5])
                lw = _line_width(symbols.get(symbol, 0.35))
                ax.plot([x1, x2], [y1, y2], color=COLORS["copper"], lw=lw + 0.55, solid_capstyle="round", alpha=0.98)
                ax.plot([x1, x2], [y1, y2], color=COLORS["copper_light"], lw=lw, solid_capstyle="round", alpha=0.98)
            elif code == "P" and len(parts) >= 4:
                x, y, symbol = float(parts[1]), float(parts[2]), int(parts[3])
                if not _inside_window(x, y, window):
                    continue
                diameter = symbols.get(symbol, 0.7)
                if diameter > 2.4:
                    diameter = 1.35
                radius = max(0.28, diameter * 0.5)
                ax.add_patch(
                    patches.Circle(
                        (x, y),
                        radius,
                        facecolor=COLORS["copper_light"],
                        edgecolor=COLORS["copper_edge"],
                        linewidth=0.45,
                        alpha=0.96,
                    )
                )
        except (ValueError, IndexError):
            continue

    for label, color in (("RF5", COLORS["source"]), ("RF6", COLORS["load"])):
        x, y = ports[label]
        ax.add_patch(patches.Circle((x, y), 1.18, facecolor=color, edgecolor="white", linewidth=0.9, zorder=5))
        if annotated:
            ha = "right" if label == "RF5" else "left"
            dx = -1.4 if label == "RF5" else 1.4
            ax.text(x + dx, y - 0.15, label, ha=ha, va="center", fontsize=7.5, color=COLORS["text"])

    if annotated:
        ax.text(x_min, window[3] + 1.1, title, ha="left", va="bottom", fontsize=8.0, fontweight="bold")
        if ground_cut:
            ax.text(
                sum(cut_centers) / len(cut_centers),
                cut_y + cut_h + 0.55,
                "ground slots",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color=COLORS["cut"],
            )


def draw_four_layer_stack(ax, annotated: bool, title: str, trace_layer: int, ground_cut: bool = False, cut_count: int = 1):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    x0, w = 0.18, 0.64
    y0 = 0.80
    layer_h = 0.030
    diel_h = 0.120
    air_gap = 0.030
    labels = ("Top", "Inner1", "Inner2", "Bottom")
    signal_x = (0.445, 0.555)
    trace_w = 0.075
    trace_round = 0.006

    y = y0
    for idx, label in enumerate(labels):
        is_signal = idx == trace_layer
        is_cut_plane = ground_cut and idx == 2
        layer_mid = y - layer_h / 2.0
        if is_signal:
            for cx in signal_x:
                ax.add_patch(
                    patches.FancyBboxPatch(
                        (cx - trace_w / 2.0, y - layer_h),
                        trace_w,
                        layer_h,
                        boxstyle=f"round,pad=0,rounding_size={trace_round}",
                        facecolor=COLORS["copper_light"],
                        edgecolor=COLORS["copper_edge"],
                        linewidth=0.65,
                        zorder=3,
                    )
                )
            if idx > 0:
                # A faint dielectric slot around a buried pair makes the
                # cross-section read as copper embedded in FR4, not as a top view.
                ax.add_patch(
                    patches.Rectangle(
                        (signal_x[0] - trace_w * 0.68, y - layer_h - 0.004),
                        signal_x[1] - signal_x[0] + trace_w * 1.36,
                        layer_h + 0.008,
                        facecolor="none",
                        edgecolor="#5d8b61",
                        linewidth=0.35,
                        alpha=0.65,
                        zorder=2,
                    )
                )
        elif is_cut_plane:
            ax.add_patch(
                patches.Rectangle(
                    (x0, y - layer_h),
                    w,
                    layer_h,
                    facecolor=COLORS["plane"],
                    edgecolor=COLORS["copper_edge"],
                    linewidth=0.65,
                )
            )
            gap_w = 0.052
            cut_count = max(1, int(cut_count))
            gap_centers = [0.44, 0.50, 0.56] if cut_count == 3 else [0.50]
            for gap_x in gap_centers[:cut_count]:
                ax.add_patch(
                    patches.Rectangle(
                        (gap_x - gap_w / 2, y - layer_h - 0.004),
                        gap_w,
                        layer_h + 0.008,
                        facecolor=COLORS["cut_fill"],
                        edgecolor=COLORS["cut"],
                        linewidth=0.65,
                        alpha=0.78,
                    )
                )
        else:
            ax.add_patch(
                patches.Rectangle(
                    (x0, y - layer_h),
                    w,
                    layer_h,
                    facecolor=COLORS["plane"],
                    edgecolor=COLORS["copper_edge"],
                    linewidth=0.65,
                    alpha=0.93,
                )
            )
        if annotated:
            layer_note = "signal" if is_signal else ("cut plane" if is_cut_plane else "ref. plane")
            ax.text(0.145, layer_mid, label, ha="right", va="center", fontsize=6.7, color=COLORS["text"])
            ax.text(0.85, layer_mid, layer_note, ha="left", va="center", fontsize=6.2, color="#3a3a3a")
        y -= layer_h
        if idx < len(labels) - 1:
            ax.add_patch(patches.Rectangle((x0, y - diel_h), w, diel_h, facecolor=COLORS["fr4"], edgecolor="#659069", linewidth=0.55))
            y -= diel_h + air_gap

    if annotated:
        ax.text(0.14, 0.965, f"{title} stack", ha="left", va="center", fontsize=8.0, fontweight="bold")
        if ground_cut:
            ax.text(0.50, 0.315, "return-path slots", ha="center", va="center", fontsize=6.3, color=COLORS["cut"])


def save(fig, path: Path, dpi: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def export(out_dir: Path, csv_root: Path, sample_root: Path, source_root: Path, dpi: int):
    metadata = []
    for case in CASES:
        stack_rows = _read_stack_rows(csv_root, case["run_dir"])
        bounds = _field_bounds(stack_rows)
        feature_text = _read_feature_text(source_root, case["odb_name"], case["vector_layer"])
        ports = _load_ports(sample_root, case["sample_id"])

        for annotated in (True, False):
            suffix = "annotated" if annotated else "clean"
            fig = plt.figure(figsize=(6.2, 5.0))
            gs = fig.add_gridspec(2, 1, height_ratios=[1.08, 0.82], hspace=0.10)
            draw_vector_top_view(
                fig.add_subplot(gs[0, 0]),
                feature_text,
                bounds,
                ports,
                annotated,
                case["title"],
                bool(case["ground_cut"]),
                int(case.get("cut_count", 1)),
            )
            draw_four_layer_stack(
                fig.add_subplot(gs[1, 0]),
                annotated,
                case["title"],
                int(case["trace_layer"]),
                bool(case["ground_cut"]),
                int(case.get("cut_count", 1)),
            )
            save(fig, out_dir / f"fig6a_{case['key']}_schematic_ncstyle_{suffix}.png", dpi)

            fig, ax = plt.subplots(figsize=(5.6, 2.95))
            draw_vector_top_view(
                ax,
                feature_text,
                bounds,
                ports,
                annotated,
                case["title"],
                bool(case["ground_cut"]),
                int(case.get("cut_count", 1)),
            )
            save(fig, out_dir / f"fig6a_{case['key']}_topview_ncstyle_{suffix}.png", dpi)

            fig, ax = plt.subplots(figsize=(5.2, 2.2))
            draw_four_layer_stack(
                ax,
                annotated,
                case["title"],
                int(case["trace_layer"]),
                bool(case["ground_cut"]),
                int(case.get("cut_count", 1)),
            )
            save(fig, out_dir / f"fig6a_{case['key']}_crosssection_ncstyle_{suffix}.png", dpi)

        metadata.append(
            {
                "key": case["key"],
                "sample_id": case["sample_id"],
                "run_dir": case["run_dir"],
                "odb_name": case["odb_name"],
                "vector_layer": case["vector_layer"],
                "trace_layer_index": case["trace_layer"],
                "ground_cut": case["ground_cut"],
                "cut_count": case.get("cut_count", 1),
            }
        )

    (out_dir / "fig6a_three_board_schematics_ncstyle_metadata.json").write_text(
        json.dumps(
            {
                "cases": metadata,
                "style": "NC-style vector schematics with ODB route coordinates simplified for publication; clean and annotated versions are exported separately.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Draw NC-style Fig.6a surface trace schematic.")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--csv_root", type=Path, default=DEFAULT_CSV_ROOT)
    parser.add_argument("--sample_root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--source_root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    export(args.out_dir, args.csv_root, args.sample_root, args.source_root, args.dpi)
    print(args.out_dir)


if __name__ == "__main__":
    main()
