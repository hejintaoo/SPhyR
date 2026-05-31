from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
IN_ROOT = REPO_ROOT / "论文写作" / "fig4b_ablation_failure_metrics_20260521"
OUT_ROOT = IN_ROOT / "clean_panels_300dpi"
DPI = 300

ABLATION_COLORS = ["#4C78A8", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#7F63B8"]
METRIC_KEYS = [
    "relative_port_anchor_error",
    "relative_conductor_leakage",
    "relative_propagation_residual",
    "relative_directional_coupling_proxy",
    "relative_active_gradient_error",
    "relative_hotspot_topk_loss",
]


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.0,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig(fig: plt.Figure, base: Path, pad: float = 0.02) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=pad)
    fig.savefig(base.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def load_json_rows(path: Path) -> list[dict[str, object]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def float_array(values: Iterable[object]) -> np.ndarray:
    return np.asarray([float(v) for v in values], dtype=np.float32)


def clean_axes(ax: plt.Axes, *, keep_y_ticks: bool = True, keep_x_ticks: bool = False) -> None:
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    if not keep_x_ticks:
        ax.set_xticklabels([])
    if not keep_y_ticks:
        ax.set_yticklabels([])
    ax.tick_params(labelbottom=keep_x_ticks, labelleft=keep_y_ticks)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_heatmap_clean(rows: list[dict[str, object]], out_dir: Path) -> None:
    arr = np.array([[float(r.get(key, float("nan"))) for key in METRIC_KEYS] for r in rows], dtype=np.float32)
    arr_plot = np.clip(arr, 0.0, 6.0)
    cmap = plt.get_cmap("Reds", 512)

    fig, ax = plt.subplots(figsize=(3.65, 2.35), dpi=DPI)
    ax.imshow(arr_plot, cmap=cmap, vmin=1.0, vmax=5.0, aspect="auto")
    ax.set_xticks(np.arange(arr.shape[1]))
    ax.set_yticks(np.arange(arr.shape[0]))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
        spine.set_color("#222222")
    save_fig(fig, out_dir / "fig4b_six_ablation_failure_heatmap_clean")

    # Standalone horizontal and vertical color bars for layout assembly.
    norm = mpl.colors.Normalize(vmin=1.0, vmax=5.0)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    fig_h, ax_h = plt.subplots(figsize=(2.35, 0.25), dpi=DPI)
    cb_h = fig_h.colorbar(sm, cax=ax_h, orientation="horizontal")
    cb_h.outline.set_linewidth(0.55)
    cb_h.set_ticks([1, 2, 3, 4, 5])
    cb_h.ax.tick_params(labelsize=6.0, width=0.55, length=2.0, pad=1.5)
    save_fig(fig_h, out_dir / "colorbars" / "fig4b_relative_failure_Reds_horizontal")

    fig_v, ax_v = plt.subplots(figsize=(0.25, 1.85), dpi=DPI)
    cb_v = fig_v.colorbar(sm, cax=ax_v, orientation="vertical")
    cb_v.outline.set_linewidth(0.55)
    cb_v.set_ticks([1, 2, 3, 4, 5])
    cb_v.ax.tick_params(labelsize=6.0, width=0.55, length=2.0, pad=1.5)
    save_fig(fig_v, out_dir / "colorbars" / "fig4b_relative_failure_Reds_vertical")


def plot_primary_lollipop_clean(rows: list[dict[str, object]], out_dir: Path) -> None:
    values = float_array(r["primary_relative_failure"] for r in rows)
    x = np.arange(len(rows), dtype=np.float32)
    ymax = max(1.4, min(float(np.nanmax(values)) * 1.18, 8.0))

    fig, ax = plt.subplots(figsize=(4.2, 2.15), dpi=DPI)
    ax.axhline(1.0, color="#343434", lw=0.75, ls="--", alpha=0.72, zorder=0)
    for xi, value, color in zip(x, values, ABLATION_COLORS):
        shown = min(float(value), ymax * 0.96)
        ax.vlines(xi, 1.0, shown, color=color, lw=1.25, alpha=0.92)
        ax.scatter([xi], [shown], s=34, color=color, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xticks(x)
    ax.set_ylim(0.0, ymax)
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    clean_axes(ax, keep_y_ticks=True, keep_x_ticks=False)
    fig.subplots_adjust(left=0.10, right=0.995, bottom=0.12, top=0.985)
    save_fig(fig, out_dir / "fig4b_six_ablation_primary_lollipop_clean")


def plot_selected_metric_panels_clean(rows: list[dict[str, object]], out_dir: Path) -> None:
    panels = [
        "relative_port_anchor_error",
        "relative_propagation_residual",
        "relative_active_gradient_error",
    ]
    x = np.arange(len(rows), dtype=np.float32)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.9, 1.95), dpi=DPI, sharey=False)
    for ax, key in zip(axes, panels):
        vals = float_array(r.get(key, float("nan")) for r in rows)
        ymax = max(1.4, min(float(np.nanmax(vals)) * 1.18, 8.0))
        ax.axhline(1.0, color="#343434", lw=0.65, ls="--", alpha=0.72, zorder=0)
        for xi, val, color in zip(x, vals, ABLATION_COLORS):
            shown = min(float(val), ymax * 0.96)
            ax.vlines(xi, 1.0, shown, color=color, lw=1.05)
            ax.scatter([xi], [shown], s=22, color=color, edgecolor="white", linewidth=0.45, zorder=3)
        ax.set_xticks(x)
        ax.set_ylim(0.0, ymax)
        ax.grid(axis="y", color="#D8DEE9", linewidth=0.4, alpha=0.82)
        ax.set_axisbelow(True)
        clean_axes(ax, keep_y_ticks=True, keep_x_ticks=False)
    fig.tight_layout(w_pad=0.45)
    save_fig(fig, out_dir / "fig4b_six_ablation_selected_metric_panels_clean")


def plot_nested_bars_clean(csv_path: Path, out_dir: Path, stem: str, *, idealized: bool = False) -> None:
    rows = load_csv_rows(csv_path)
    if idealized:
        rep = float_array(r["representative"] for r in rows)
        cohort = float_array(r["dataset_mean"] for r in rows)
        sem = float_array(r["sem"] for r in rows)
    else:
        rep = float_array(r["representative"] for r in rows)
        cohort = float_array(r["cohort_mean"] for r in rows)
        sem = float_array(r["cohort_sem"] for r in rows)

    x = np.arange(len(rows), dtype=np.float32)
    finite_vals = np.concatenate([rep[np.isfinite(rep)], cohort[np.isfinite(cohort)]])
    ymax = 1.4 if finite_vals.size == 0 else max(1.4, min(float(np.nanmax(finite_vals)) * 1.22, 9.0))

    fig, ax = plt.subplots(figsize=(4.35, 2.25), dpi=DPI)
    ax.axhline(1.0, color="#343434", lw=0.75, ls="--", alpha=0.72, zorder=0)
    for xi, rvalue, cvalue, csem, color in zip(x, rep, cohort, sem, ABLATION_COLORS):
        ax.bar(
            xi,
            min(float(rvalue), ymax * 0.98),
            width=0.62,
            color=color,
            alpha=0.28,
            edgecolor=color,
            linewidth=0.7,
            zorder=1,
        )
        ax.bar(
            xi,
            min(float(cvalue), ymax * 0.98),
            width=0.34,
            color=color,
            alpha=0.96,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        if math.isfinite(float(cvalue)) and math.isfinite(float(csem)) and csem > 0:
            ax.errorbar(
                [xi],
                [min(float(cvalue), ymax * 0.98)],
                yerr=[[min(float(csem), ymax * 0.16)], [min(float(csem), ymax * 0.16)]],
                fmt="none",
                ecolor="#1F2937",
                elinewidth=0.65,
                capsize=1.8,
                capthick=0.65,
                zorder=3,
            )
    ax.set_xticks(x)
    ax.set_ylim(0.0, ymax)
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    clean_axes(ax, keep_y_ticks=True, keep_x_ticks=False)
    fig.subplots_adjust(left=0.10, right=0.995, bottom=0.12, top=0.985)
    save_fig(fig, out_dir / f"{stem}_clean")


def main() -> None:
    set_style()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = load_json_rows(IN_ROOT / "fig4b_six_ablation_failure_metrics.json")

    plot_heatmap_clean(rows, OUT_ROOT)
    plot_primary_lollipop_clean(rows, OUT_ROOT)
    plot_selected_metric_panels_clean(rows, OUT_ROOT)
    plot_nested_bars_clean(
        IN_ROOT / "fig4b_nested_bar_values.csv",
        OUT_ROOT,
        "fig4b_nested_representative_vs_cohort_bars",
    )
    plot_nested_bars_clean(
        IN_ROOT / "nested_overfit_cohort" / "fig4b_nested_bar_values.csv",
        OUT_ROOT / "nested_overfit_cohort",
        "fig4b_nested_representative_vs_cohort_bars",
    )
    plot_nested_bars_clean(
        IN_ROOT / "idealized_reference" / "fig4b_idealized_nested_failure_values.csv",
        OUT_ROOT / "idealized_reference",
        "fig4b_idealized_nested_failure_bars",
        idealized=True,
    )

    metadata = {
        "source_dir": str(IN_ROOT),
        "output_dir": str(OUT_ROOT),
        "dpi": DPI,
        "clean_policy": (
            "Panels are redrawn from source JSON/CSV with titles, legends, x tick labels, "
            "numeric annotations and embedded colorbars removed. Heatmap colorbars are saved separately."
        ),
        "outputs": [
            "fig4b_six_ablation_failure_heatmap_clean.png/pdf",
            "colorbars/fig4b_relative_failure_Reds_horizontal.png/pdf",
            "colorbars/fig4b_relative_failure_Reds_vertical.png/pdf",
            "fig4b_six_ablation_primary_lollipop_clean.png/pdf",
            "fig4b_six_ablation_selected_metric_panels_clean.png/pdf",
            "fig4b_nested_representative_vs_cohort_bars_clean.png/pdf",
            "nested_overfit_cohort/fig4b_nested_representative_vs_cohort_bars_clean.png/pdf",
            "idealized_reference/fig4b_idealized_nested_failure_bars_clean.png/pdf",
        ],
    }
    (OUT_ROOT / "clean_panels_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(OUT_ROOT)


if __name__ == "__main__":
    main()
