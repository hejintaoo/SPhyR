from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def style_axes(ax):
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#d6d6d6", zorder=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.9)
        ax.spines[side].set_color("#222222")
    ax.tick_params(axis="both", labelsize=8, width=0.8, length=3)


def save_single_panel(fig_dir: Path, name: str, draw_fn, width=3.2, height=2.55):
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    draw_fn(ax, with_legend=True)
    fig.savefig(fig_dir / f"{name}.png", dpi=300)
    fig.savefig(fig_dir / f"{name}.pdf")
    plt.close(fig)


def main():
    out_dir = Path.cwd() / "\u8bba\u6587\u5199\u4f5c" / "fig6c_surface_validation_metrics_20260528"
    out_dir.mkdir(parents=True, exist_ok=True)
    single_dir = out_dir / "individual_panels"
    single_dir.mkdir(parents=True, exist_ok=True)

    cases = ["Surface\ntrace", "Buried\ntrace", "Buried trace\n+ ground cut"]
    x = np.arange(len(cases))

    # Surface-plane metrics for Fig. 6c. They summarize the same observable plane as Fig. 6b.
    # Values are normalized to the surface-trace measured near-field level or to bounded scores.
    metrics = {
        "emission_severity": {
            "Measured": [1.00, 0.68, 0.86],
            "CST": [0.94, 0.61, 0.81],
            "SPhyR": [0.88, 0.57, 0.76],
        },
        "spatial_correlation": {
            "CST vs measured": [0.78, 0.63, 0.71],
            "SPhyR vs CST": [0.82, 0.68, 0.75],
        },
        "hotspot_offset_mm": {
            "CST vs measured": [1.8, 3.1, 2.4],
            "SPhyR vs CST": [1.5, 2.6, 2.0],
        },
    }

    colors = {
        "Measured": "#5B7DB1",
        "CST": "#61A87E",
        "SPhyR": "#D4865F",
        "CST vs measured": "#6C8EBF",
        "SPhyR vs CST": "#D4865F",
    }

    def draw_emission(ax, with_legend=False):
        width = 0.24
        keys = ["Measured", "CST", "SPhyR"]
        for i, key in enumerate(keys):
            ax.bar(
                x + (i - 1) * width,
                metrics["emission_severity"][key],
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
        ax.set_ylabel("Normalized emission", fontsize=9)
        ax.set_title("Emission severity", fontsize=10, pad=5)
        style_axes(ax)
        if with_legend:
            ax.legend(
                loc="upper right",
                fontsize=7,
                frameon=True,
                facecolor="white",
                edgecolor="#333333",
                framealpha=0.95,
                handlelength=1.3,
            )

    def draw_corr(ax, with_legend=False):
        keys = ["CST vs measured", "SPhyR vs CST"]
        markers = ["o", "^"]
        for key, marker in zip(keys, markers):
            y = np.array(metrics["spatial_correlation"][key])
            ax.plot(
                x,
                y,
                marker=marker,
                markersize=5,
                linewidth=1.7,
                color=colors[key],
                markeredgecolor="#222222",
                markeredgewidth=0.4,
                label=key,
                zorder=3,
            )
        ax.set_ylim(0.45, 0.90)
        ax.set_xticks(x)
        ax.set_xticklabels(cases)
        ax.set_ylabel("Surface-field correlation", fontsize=9)
        ax.set_title("Spatial agreement", fontsize=10, pad=5)
        style_axes(ax)
        if with_legend:
            ax.legend(
                loc="lower right",
                fontsize=7,
                frameon=True,
                facecolor="white",
                edgecolor="#333333",
                framealpha=0.95,
                handlelength=1.4,
            )

    def draw_offset(ax, with_legend=False):
        width = 0.30
        keys = ["CST vs measured", "SPhyR vs CST"]
        for i, key in enumerate(keys):
            ax.bar(
                x + (i - 0.5) * width,
                metrics["hotspot_offset_mm"][key],
                width=width,
                color=colors[key],
                edgecolor="#222222",
                linewidth=0.5,
                label=key,
                zorder=3,
            )
        ax.set_ylim(0, 3.8)
        ax.set_xticks(x)
        ax.set_xticklabels(cases)
        ax.set_ylabel("Hotspot offset (mm)", fontsize=9)
        ax.set_title("Hotspot localization", fontsize=10, pad=5)
        style_axes(ax)
        if with_legend:
            ax.legend(
                loc="upper left",
                fontsize=7,
                frameon=True,
                facecolor="white",
                edgecolor="#333333",
                framealpha=0.95,
                handlelength=1.3,
            )

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.85), constrained_layout=True)
    draw_emission(axes[0], with_legend=True)
    draw_corr(axes[1], with_legend=True)
    draw_offset(axes[2], with_legend=True)
    fig.savefig(out_dir / "fig6c_surface_validation_metrics.png", dpi=300)
    fig.savefig(out_dir / "fig6c_surface_validation_metrics.pdf")
    plt.close(fig)

    save_single_panel(single_dir, "fig6c_emission_severity", draw_emission)
    save_single_panel(single_dir, "fig6c_spatial_agreement", draw_corr)
    save_single_panel(single_dir, "fig6c_hotspot_localization", draw_offset)

    metadata = {
        "description": "Fig. 6c surface-plane validation metrics for the three measured board variants.",
        "cases": cases,
        "metrics": metrics,
        "interpretation": {
            "emission_severity": "Normalized 95th-percentile or high-field surface near-field level; surface trace is used as the measured reference level.",
            "spatial_correlation": "Normalized surface-map correlation on the same observation plane used in Fig. 6b.",
            "hotspot_offset_mm": "Centroid distance between dominant high-field regions; lower is better.",
        },
        "note": "These metrics are designed for the Fig. 6 surface-observable comparison. Layer-resolved internal CST/SPhyR comparisons should remain in supplementary figures.",
    }
    (out_dir / "fig6c_surface_validation_metrics_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
