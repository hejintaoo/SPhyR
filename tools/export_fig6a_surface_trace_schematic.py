import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig6a_board_schematics_20260527"


COLORS = {
    "dielectric": "#d9edf2",
    "dielectric_edge": "#4b6870",
    "copper": "#c89b2d",
    "copper_edge": "#5a4214",
    "ground": "#6f7374",
    "ground_edge": "#333637",
    "port": "#c83d2d",
    "source": "#f6d34a",
    "scan": "#3d82c4",
    "leak": "#35a9c6",
    "text": "#111111",
    "board": "#eff4f1",
    "shadow": "#bfc7c2",
}


def setup_axis(ax, xlim=(0, 10), ylim=(0, 6)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")


def rounded_box(ax, xy, width, height, radius=0.08, **kwargs):
    box = patches.FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=patches.BoxStyle("Round", pad=0.0, rounding_size=radius),
        **kwargs,
    )
    ax.add_patch(box)
    return box


def draw_differential_trace(ax, y0=3.05, y_gap=0.42, x0=1.35, x1=8.65, lw=0.16):
    for y in (y0 - y_gap / 2, y0 + y_gap / 2):
        ax.plot([x0, x1], [y, y], color=COLORS["copper"], lw=lw * 72, solid_capstyle="round")
        ax.plot([x0, x1], [y, y], color=COLORS["copper_edge"], lw=1.2, solid_capstyle="round")
    return [(x0, y0 - y_gap / 2), (x0, y0 + y_gap / 2), (x1, y0 - y_gap / 2), (x1, y0 + y_gap / 2)]


def draw_top_view(ax, annotated=True):
    setup_axis(ax, (0, 10), (0, 6))
    rounded_box(
        ax,
        (0.55, 0.55),
        8.9,
        4.9,
        radius=0.08,
        facecolor=COLORS["board"],
        edgecolor="#4b5450",
        linewidth=1.2,
    )

    # Light copper pads at the two ends.
    pad_y = [2.05, 3.95]
    for y in pad_y:
        rounded_box(ax, (0.95, y - 0.24), 0.58, 0.48, radius=0.05, facecolor=COLORS["copper"], edgecolor=COLORS["copper_edge"], linewidth=0.8)
        rounded_box(ax, (8.47, y - 0.24), 0.58, 0.48, radius=0.05, facecolor=COLORS["copper"], edgecolor=COLORS["copper_edge"], linewidth=0.8)

    draw_differential_trace(ax, y0=3.0, y_gap=0.78, x0=1.35, x1=8.65, lw=0.075)

    # Ports.
    for x, label in [(0.95, "RF5"), (9.05, "RF6")]:
        for y in pad_y:
            ax.add_patch(patches.Circle((x, y), 0.16, facecolor=COLORS["port"], edgecolor="white", linewidth=0.75))
        if annotated:
            ax.text(x, 1.45 if label == "RF5" else 4.55, label, ha="center", va="center", fontsize=8, color=COLORS["text"])

    # Surface scan plane / probe trace.
    ax.plot([1.0, 9.0], [5.12, 5.12], color=COLORS["scan"], lw=1.2, alpha=0.75)
    ax.add_patch(
        patches.Rectangle((1.0, 4.96), 8.0, 0.32, facecolor=COLORS["scan"], edgecolor="none", alpha=0.12)
    )
    if annotated:
        ax.text(5.0, 5.34, "surface scan", ha="center", va="bottom", fontsize=7.0, color=COLORS["scan"])
        ax.text(0.62, 5.64, "Surface trace", ha="left", va="center", fontsize=9.0, color=COLORS["text"], fontweight="bold")


def draw_layer(ax, y, label, kind="dielectric", trace=False, scan=False, annotated=True):
    x0, x1 = 1.0, 9.0
    h = 0.28
    color = COLORS["dielectric"] if kind == "dielectric" else COLORS["ground"]
    edge = COLORS["dielectric_edge"] if kind == "dielectric" else COLORS["ground_edge"]
    ax.add_patch(patches.Rectangle((x0, y), x1 - x0, h, facecolor=color, edgecolor=edge, linewidth=0.8))
    if trace:
        ax.add_patch(patches.Rectangle((2.5, y + h + 0.02), 5.0, 0.13, facecolor=COLORS["copper"], edgecolor=COLORS["copper_edge"], linewidth=0.7))
        ax.add_patch(patches.Rectangle((2.5, y + h + 0.22), 5.0, 0.13, facecolor=COLORS["copper"], edgecolor=COLORS["copper_edge"], linewidth=0.7))
    if scan:
        ax.plot([1.15, 8.85], [y + h + 0.72, y + h + 0.72], color=COLORS["scan"], lw=1.2, alpha=0.8)
        ax.add_patch(patches.Rectangle((1.15, y + h + 0.61), 7.7, 0.22, facecolor=COLORS["scan"], edgecolor="none", alpha=0.12))
    if annotated:
        ax.text(0.72, y + h / 2, label, ha="right", va="center", fontsize=7.4, color=COLORS["text"])


def draw_leak_arrows(ax):
    for x in (3.1, 4.25, 5.4, 6.55):
        ax.annotate(
            "",
            xy=(x, 5.22),
            xytext=(x, 4.25),
            arrowprops=dict(arrowstyle="-|>", color=COLORS["leak"], lw=1.0, alpha=0.55, shrinkA=0, shrinkB=0),
        )


def draw_cross_section(ax, annotated=True):
    setup_axis(ax, (0, 10), (0, 6))
    if annotated:
        ax.text(0.62, 5.72, "Cross-section", ha="left", va="center", fontsize=9.0, fontweight="bold", color=COLORS["text"])

    # Top surface scan plane.
    draw_layer(ax, 4.05, "L1 signal", kind="dielectric", trace=True, scan=True, annotated=annotated)
    draw_layer(ax, 3.05, "L2 ground", kind="ground", annotated=annotated)
    draw_layer(ax, 2.05, "L3 ref.", kind="ground", annotated=annotated)
    draw_layer(ax, 1.05, "L4 signal", kind="dielectric", annotated=annotated)

    # Thin dielectric spacing blocks.
    for y in (3.52, 2.52, 1.52):
        ax.add_patch(patches.Rectangle((1.0, y), 8.0, 0.32, facecolor="#eef7f9", edgecolor="#90a8ad", linewidth=0.45))

    draw_leak_arrows(ax)

    # Ports/source/load markers in cross section.
    ax.add_patch(patches.Circle((2.1, 4.53), 0.12, facecolor=COLORS["source"], edgecolor="#9b7a10", linewidth=0.8))
    ax.add_patch(patches.Circle((7.9, 4.53), 0.12, facecolor=COLORS["port"], edgecolor="white", linewidth=0.7))
    if annotated:
        ax.text(2.1, 4.78, "source", ha="center", va="bottom", fontsize=7.6, color=COLORS["text"])
        ax.text(7.9, 4.78, "load", ha="center", va="bottom", fontsize=7.6, color=COLORS["text"])


def save_figure(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def export_combined(out_dir: Path, dpi: int, annotated: bool):
    fig = plt.figure(figsize=(7.3, 5.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.08], hspace=0.04)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_cross = fig.add_subplot(gs[1, 0])
    draw_top_view(ax_top, annotated=annotated)
    draw_cross_section(ax_cross, annotated=annotated)
    name = "fig6a_surface_trace_schematic_annotated" if annotated else "fig6a_surface_trace_schematic_clean"
    save_figure(fig, out_dir / f"{name}.png", dpi)


def export_single_panels(out_dir: Path, dpi: int, annotated: bool):
    suffix = "annotated" if annotated else "clean"
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    draw_top_view(ax, annotated=annotated)
    save_figure(fig, out_dir / f"fig6a_surface_trace_topview_{suffix}.png", dpi)

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    draw_cross_section(ax, annotated=annotated)
    save_figure(fig, out_dir / f"fig6a_surface_trace_crosssection_{suffix}.png", dpi)


def main():
    parser = argparse.ArgumentParser(description="Draw Fig.6a surface-trace PCB schematic panels.")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    export_combined(args.out_dir, args.dpi, annotated=True)
    export_combined(args.out_dir, args.dpi, annotated=False)
    export_single_panels(args.out_dir, args.dpi, annotated=True)
    export_single_panels(args.out_dir, args.dpi, annotated=False)
    print(args.out_dir)


if __name__ == "__main__":
    main()
