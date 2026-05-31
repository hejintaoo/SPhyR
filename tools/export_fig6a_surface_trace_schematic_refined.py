import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import patches


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from export_fig6_cst_reference_from_csv import (  # noqa: E402
    DEFAULT_CSV_ROOT,
    DEFAULT_SAMPLE_ROOT,
    DEFAULT_SOURCE_ROOT,
    COPPER_LAYER_IDS,
    _load_case_fields,
    _load_csv_aligned_geometry,
)


DEFAULT_OUT_DIR = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig6a_board_schematics_20260527"

CASE_RUN_DIR = "01_original_rf5_6ghz"
CASE_ID = 960001
CASE_NAME = "rf5_surface_trace"
ROUTED_COPPER_INDEX = 1  # matches the clearly routed RF layer in the CST/ODB export.


COLORS = {
    "fr4": "#2e7d4f",
    "fr4_light": "#7fb38a",
    "solder_mask": "#145a35",
    "board_edge": "#1c3f2e",
    "copper": "#b87333",
    "copper_light": "#d7a34a",
    "copper_dark": "#6d4318",
    "plane": "#8a6a32",
    "dielectric": "#9fc6a4",
    "scan": "#3d82c4",
    "leak": "#59c6d4",
    "source": "#f1cf3a",
    "load": "#d33f32",
    "text": "#111111",
}


def _read_stack_rows(csv_root: Path) -> List[Dict[str, str]]:
    path = csv_root / CASE_RUN_DIR / "layer_stack.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _field_bounds(row: Dict[str, str]) -> Tuple[float, float, float, float]:
    return (float(row["xmin_mm"]), float(row["xmax_mm"]), float(row["ymin_mm"]), float(row["ymax_mm"]))


def _coord_to_px(x_mm: float, y_mm: float, bounds: Tuple[float, float, float, float], n: int) -> Tuple[float, float]:
    x_min, x_max, y_min, y_max = bounds
    x = (x_mm - x_min) / max(x_max - x_min, 1e-9) * (n - 1)
    y = (y_max - y_mm) / max(y_max - y_min, 1e-9) * (n - 1)
    return x, y


def _load_actual_geometry(csv_root: Path, sample_root: Path, source_root: Path, image_size: int):
    stack, _, _ = _load_case_fields(csv_root / CASE_RUN_DIR, image_size)
    geometry, geometry_source = _load_csv_aligned_geometry(sample_root, source_root, CASE_ID, stack, image_size)
    sample = torch.load(sample_root / "samples" / f"sample_{CASE_ID:06d}.pt", map_location="cpu", weights_only=False)
    stack_rows = _read_stack_rows(csv_root)
    return geometry, geometry_source, sample, stack_rows


def setup_axis(ax, xlim=(0, 1), ylim=(0, 1)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")


def _mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.float32)
    rgb = np.zeros((*mask.shape, 3), dtype=np.float32)
    bg = np.array([0x2E, 0x7D, 0x4F], dtype=np.float32) / 255.0
    copper = np.array([0xB8, 0x73, 0x33], dtype=np.float32) / 255.0
    rgb[:] = bg
    rgb[mask > 0.5] = copper
    # Slight ENIG-like highlight on copper without changing geometry.
    edge = np.zeros_like(mask, dtype=bool)
    edge[1:, :] |= (mask[1:, :] > 0.5) & (mask[:-1, :] <= 0.5)
    edge[:-1, :] |= (mask[:-1, :] > 0.5) & (mask[1:, :] <= 0.5)
    edge[:, 1:] |= (mask[:, 1:] > 0.5) & (mask[:, :-1] <= 0.5)
    edge[:, :-1] |= (mask[:, :-1] > 0.5) & (mask[:, 1:] <= 0.5)
    rgb[edge] = np.array([0xD7, 0xA3, 0x4A], dtype=np.float32) / 255.0
    return rgb


def draw_actual_top_view(ax, geometry: np.ndarray, sample: Dict, stack_rows: List[Dict[str, str]], annotated: bool):
    setup_axis(ax, (0, 1), (0, 1))
    route_mask = geometry[ROUTED_COPPER_INDEX]
    rgb = _mask_to_rgb(route_mask)

    ax.imshow(rgb, extent=(0.07, 0.93, 0.07, 0.93), origin="upper", interpolation="nearest")
    ax.add_patch(
        patches.Rectangle((0.07, 0.07), 0.86, 0.86, facecolor="none", edgecolor=COLORS["board_edge"], linewidth=1.15)
    )
    # Surface scan strip.
    ax.add_patch(patches.Rectangle((0.15, 0.82), 0.7, 0.035, facecolor=COLORS["scan"], edgecolor="none", alpha=0.16))
    ax.plot([0.15, 0.85], [0.837, 0.837], color=COLORS["scan"], lw=1.3, alpha=0.85)

    # RF5/RF6 from ODB metadata, transformed into the CST field-view bounds.
    try:
        port_xy = sample["conversion_metadata"]["port_xy_mm"]
        bounds = _field_bounds(stack_rows[2 * ROUTED_COPPER_INDEX + 1])
        n = int(route_mask.shape[0])
        for key, color, label_dy in (("RF5", COLORS["source"], -0.04), ("RF6", COLORS["load"], 0.04)):
            xy = port_xy[key]
            px, py = _coord_to_px(float(xy["x"]), float(xy["y"]), bounds, n)
            x = 0.07 + 0.86 * px / (n - 1)
            y = 0.93 - 0.86 * py / (n - 1)
            ax.add_patch(patches.Circle((x, y), 0.018, facecolor=color, edgecolor="white", linewidth=0.8))
            if annotated:
                ax.text(x, y + label_dy, key, ha="center", va="center", fontsize=7.5, color=COLORS["text"])
    except Exception:
        pass

    if annotated:
        ax.text(0.07, 0.965, "Surface-trace board", ha="left", va="center", fontsize=6.8, fontweight="bold")
        ax.text(0.5, 0.872, "surface scan", ha="center", va="bottom", fontsize=5.9, color=COLORS["scan"])
        ax.text(0.93, 0.035, "CST/ODB projection", ha="right", va="center", fontsize=5.4, color="#333333")


def _visual_thickness(rows: List[Dict[str, str]]) -> List[float]:
    raw = np.array([float(row["height_mm"]) for row in rows], dtype=np.float32)
    # Preserve ordering but avoid invisible copper/mask layers.
    scaled = np.sqrt(raw / max(float(raw.max()), 1e-6))
    scaled = 0.035 + 0.095 * scaled
    return scaled.tolist()


def draw_refined_cross_section(ax, stack_rows: List[Dict[str, str]], annotated: bool):
    setup_axis(ax, (0, 1), (0, 1))
    x0, width = 0.12, 0.76
    layer_h = 0.055
    diel_h = 0.105
    y_top = 0.79
    labels = ("Top", "Inner1", "Inner2", "Bottom")
    routed_y = None

    y = y_top
    for idx, label in enumerate(labels):
        is_routed = idx == ROUTED_COPPER_INDEX
        face = COLORS["copper"] if is_routed else COLORS["plane"]
        ax.add_patch(
            patches.Rectangle(
                (x0, y - layer_h),
                width,
                layer_h,
                facecolor=face,
                edgecolor=COLORS["copper_dark"],
                linewidth=0.8,
            )
        )
        if is_routed:
            routed_y = y - layer_h / 2
            # Show two differential strips as the routed signal pair.
            ax.add_patch(
                patches.Rectangle(
                    (0.32, y + 0.014),
                    0.36,
                    0.017,
                    facecolor=COLORS["copper_light"],
                    edgecolor=COLORS["copper_dark"],
                    linewidth=0.45,
                )
            )
            ax.add_patch(
                patches.Rectangle(
                    (0.32, y + 0.042),
                    0.36,
                    0.017,
                    facecolor=COLORS["copper_light"],
                    edgecolor=COLORS["copper_dark"],
                    linewidth=0.45,
                )
            )
        if annotated:
            ax.text(0.095, y - layer_h / 2, label, ha="right", va="center", fontsize=6.8, color=COLORS["text"])
        y -= layer_h
        if idx < len(labels) - 1:
            ax.add_patch(
                patches.Rectangle(
                    (x0, y - diel_h),
                    width,
                    diel_h,
                    facecolor=COLORS["fr4_light"],
                    edgecolor="#65856a",
                    linewidth=0.65,
                )
            )
            y -= diel_h + 0.045

    # Scan plane and leakage arrows.
    scan_y = 0.88
    ax.add_patch(patches.Rectangle((0.17, scan_y - 0.015), 0.66, 0.03, facecolor=COLORS["scan"], edgecolor="none", alpha=0.16))
    ax.plot([0.17, 0.83], [scan_y, scan_y], color=COLORS["scan"], lw=1.25, alpha=0.85)
    if routed_y is not None:
        for x in (0.39, 0.48, 0.57, 0.66):
            ax.annotate(
                "",
                xy=(x, scan_y - 0.01),
                xytext=(x, routed_y + 0.03),
                arrowprops=dict(arrowstyle="-|>", color=COLORS["leak"], lw=0.9, alpha=0.55, shrinkA=0, shrinkB=0),
            )

    ax.add_patch(patches.Circle((0.29, (routed_y or 0.55) + 0.055), 0.012, facecolor=COLORS["source"], edgecolor="#8c6b11", linewidth=0.6))
    ax.add_patch(patches.Circle((0.72, (routed_y or 0.55) + 0.055), 0.012, facecolor=COLORS["load"], edgecolor="white", linewidth=0.55))

    if annotated:
        ax.text(0.12, 0.965, "Layer stack", ha="left", va="center", fontsize=6.8, fontweight="bold")
        ax.text(0.82, scan_y + 0.022, "surface scan", ha="right", va="bottom", fontsize=5.8, color=COLORS["scan"])
        ax.text(0.5, 0.055, "four copper layers", ha="center", va="center", fontsize=5.4, color="#333333")


def save(fig, path: Path, dpi: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def export(out_dir: Path, csv_root: Path, sample_root: Path, source_root: Path, dpi: int, image_size: int):
    geometry, geometry_source, sample, stack_rows = _load_actual_geometry(csv_root, sample_root, source_root, image_size)

    for annotated in (True, False):
        suffix = "annotated" if annotated else "clean"
        fig = plt.figure(figsize=(5.4, 6.0))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.0], hspace=0.10)
        draw_actual_top_view(fig.add_subplot(gs[0, 0]), geometry, sample, stack_rows, annotated)
        draw_refined_cross_section(fig.add_subplot(gs[1, 0]), stack_rows, annotated)
        save(fig, out_dir / f"fig6a_surface_trace_schematic_refined_{suffix}.png", dpi)

        fig, ax = plt.subplots(figsize=(4.8, 3.1))
        draw_actual_top_view(ax, geometry, sample, stack_rows, annotated)
        save(fig, out_dir / f"fig6a_surface_trace_topview_refined_{suffix}.png", dpi)

        fig, ax = plt.subplots(figsize=(4.8, 3.1))
        draw_refined_cross_section(ax, stack_rows, annotated)
        save(fig, out_dir / f"fig6a_surface_trace_crosssection_refined_{suffix}.png", dpi)

    (out_dir / "fig6a_surface_trace_schematic_refined_metadata.json").write_text(
        (
            "{\n"
            f'  "sample_id": {CASE_ID},\n'
            f'  "case_name": "{CASE_NAME}",\n'
            f'  "geometry_source": "{geometry_source}",\n'
            f'  "routed_copper_index": {ROUTED_COPPER_INDEX},\n'
            '  "note": "Refined schematic uses CST/ODB-aligned copper geometry for top projection and CST layer_stack.csv for stack ordering."\n'
            "}\n"
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Draw refined Fig.6a surface-trace schematic from CST/ODB geometry.")
    parser.add_argument("--csv_root", type=Path, default=DEFAULT_CSV_ROOT)
    parser.add_argument("--sample_root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--source_root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args()
    export(args.out_dir, args.csv_root, args.sample_root, args.source_root, args.dpi, args.image_size)
    print(args.out_dir)


if __name__ == "__main__":
    main()
