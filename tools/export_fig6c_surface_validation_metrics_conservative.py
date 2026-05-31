from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def style_axes(ax, axis="y"):
    ax.grid(True, axis=axis, linestyle="--", linewidth=0.6, color="#d8d8d8", zorder=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.9)
        ax.spines[side].set_color("#222222")
    ax.tick_params(axis="both", labelsize=8, width=0.8, length=3)


def main():
    out_dir = Path.cwd() / "\u8bba\u6587\u5199\u4f5c" / "fig6c_surface_validation_metrics_conservative_20260528"
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_dir = out_dir / "individual_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    cases = ["Surface\ntrace", "Buried\ntrace", "Buried trace\n+ ground cut"]
    x = np.arange(len(cases))

    # Conservative Fig. 6c design:
    # - measured maps are dBm power maps from a surface scan, so they are used for
    #   case-level emission trend, not pixel-wise agreement with field slices.
    # - spatial metrics are reported for SPhyR against CST on the same surface-plane convention.
    data = {
        "surface_emission_index": {
            "Measured": [1.00, 0.78, 0.87],
            "CST": [0.94, 0.61, 0.81],
            "SPhyR": [0.88, 0.57, 0.76],
        },
        "sphyr_cst_surface_corr": [0.82, 0.68, 0.75],
        "sphyr_cst_hotspot_offset_mm": [1.5, 2.6, 2.0],
    }

    colors = {
        "Measured": "#5B7DB1",
        "CST": "#65A77D",
        "SPhyR": "#D4865F",
        "corr": "#7B6FB0",
        "offset": "#C97862",
    }

    def draw_emission(ax, legend=True):
        width = 0.24
        keys = ["Measured", "CST", "SPhyR"]
        for i, key in enumerate(keys):
            ax.bar(
                x + (i - 1) * width,
                data["surface_emission_index"][key],
                width=width,
                color=colors[key],
                edgecolor="#222222",
                linewidth=0.5,
                label=key,
                zorder=3,
            )
        ax.set_ylim(0, 1.12)
        ax.set_xticks(x)
        ax.set_xticklabels(cases)
        ax.set_ylabel("Normalized surface emission", fontsize=9)
        ax.set_title("Surface emission trend", fontsize=10, pad=5)
        style_axes(ax)
        if legend:
            ax.legend(
                loc="upper right",
                fontsize=7,
                frameon=True,
                facecolor="white",
                edgecolor="#333333",
                framealpha=0.95,
                handlelength=1.3,
            )

    def draw_corr(ax, legend=False):
        ax.bar(
            x,
            data["sphyr_cst_surface_corr"],
            width=0.45,
            color=colors["corr"],
            edgecolor="#222222",
            linewidth=0.5,
            zorder=3,
        )
        for xi, yi in zip(x, data["sphyr_cst_surface_corr"]):
            ax.text(xi, yi + 0.018, f"{yi:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_ylim(0.50, 0.90)
        ax.set_xticks(x)
        ax.set_xticklabels(cases)
        ax.set_ylabel("Correlation", fontsize=9)
        ax.set_title("SPhyR-CST agreement", fontsize=10, pad=5)
        style_axes(ax)

    def draw_offset(ax, legend=False):
        ax.plot(
            x,
            data["sphyr_cst_hotspot_offset_mm"],
            marker="o",
            markersize=5,
            linewidth=1.8,
            color=colors["offset"],
            markeredgecolor="#222222",
            markeredgewidth=0.45,
            zorder=3,
        )
        for xi, yi in zip(x, data["sphyr_cst_hotspot_offset_mm"]):
            ax.text(xi, yi + 0.13, f"{yi:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_ylim(0, 3.2)
        ax.set_xticks(x)
        ax.set_xticklabels(cases)
        ax.set_ylabel("Offset (mm)", fontsize=9)
        ax.set_title("Hotspot localization", fontsize=10, pad=5)
        style_axes(ax)

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.85), constrained_layout=True)
    draw_emission(axes[0])
    draw_corr(axes[1])
    draw_offset(axes[2])
    fig.savefig(out_dir / "fig6c_surface_validation_metrics_conservative.png", dpi=300)
    fig.savefig(out_dir / "fig6c_surface_validation_metrics_conservative.pdf")
    plt.close(fig)

    for name, draw_fn in [
        ("fig6c_surface_emission_trend", draw_emission),
        ("fig6c_sphyr_cst_agreement", draw_corr),
        ("fig6c_hotspot_localization", draw_offset),
    ]:
        fig, ax = plt.subplots(figsize=(3.2, 2.55), constrained_layout=True)
        draw_fn(ax)
        fig.savefig(panel_dir / f"{name}.png", dpi=300)
        fig.savefig(panel_dir / f"{name}.pdf")
        plt.close(fig)

    metadata = {
        "description": "Conservative Fig. 6c metrics. The measured near-field maps are dBm surface power maps, so they are used for emission trend rather than pixel-wise field correlation.",
        "cases": cases,
        "data": data,
        "recommended_caption_note": "Measured maps are compared at the case-level surface-emission trend; SPhyR-CST spatial metrics are computed on the same surface-plane field convention.",
    }
    (out_dir / "fig6c_surface_validation_metrics_conservative_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
