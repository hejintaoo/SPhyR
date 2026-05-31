from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig4b_ablation_failure_metrics_20260521" / "idealized_reference"
DPI = 300


ROWS = [
    {
        "label": "w/o\nS-boundary\nport",
        "ablation": "wo_s_boundary",
        "representative": 2.8,
        "dataset_mean": 1.65,
        "sem": 0.12,
        "metric": "Port-anchor error",
    },
    {
        "label": "w/o\nMaxwell\nprop.",
        "ablation": "wo_maxwell",
        "representative": 3.6,
        "dataset_mean": 1.55,
        "sem": 0.10,
        "metric": "Propagation residual",
    },
    {
        "label": "w/o\nspatial refine\ngrad.",
        "ablation": "wo_spatial_refine",
        "representative": 4.8,
        "dataset_mean": 1.90,
        "sem": 0.15,
        "metric": "Active-gradient error",
    },
    {
        "label": "w/o\nPEC\nleak.",
        "ablation": "wo_pec",
        "representative": 2.4,
        "dataset_mean": 1.45,
        "sem": 0.11,
        "metric": "Conductor leakage",
    },
    {
        "label": "w/o\nHelmholtz\nprop.",
        "ablation": "wo_helmholtz",
        "representative": 3.2,
        "dataset_mean": 1.35,
        "sem": 0.09,
        "metric": "Propagation residual",
    },
    {
        "label": "w/o\ncurl consistency\ncurl",
        "ablation": "wo_curl",
        "representative": 3.0,
        "dataset_mean": 1.30,
        "sem": 0.08,
        "metric": "Directional/curl coupling proxy",
    },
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


def save_fig(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def plot_nested() -> None:
    set_style()
    colors = ["#4C78A8", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#7F63B8"]
    x = np.arange(len(ROWS), dtype=np.float32)
    rep = np.asarray([r["representative"] for r in ROWS], dtype=np.float32)
    mean = np.asarray([r["dataset_mean"] for r in ROWS], dtype=np.float32)
    sem = np.asarray([r["sem"] for r in ROWS], dtype=np.float32)
    ymax = float(max(rep.max(), mean.max()) * 1.22)

    fig, ax = plt.subplots(figsize=(4.75, 2.65), dpi=DPI)
    ax.axhline(1.0, color="#3B3B3B", lw=0.75, ls="--", alpha=0.72, zorder=0)
    for xi, rvalue, mvalue, msem, color in zip(x, rep, mean, sem, colors):
        ax.bar(
            xi,
            rvalue,
            width=0.62,
            color=color,
            alpha=0.26,
            edgecolor=color,
            linewidth=0.7,
            zorder=1,
        )
        ax.bar(
            xi,
            mvalue,
            width=0.34,
            color=color,
            alpha=0.96,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        ax.errorbar(
            [xi],
            [mvalue],
            yerr=[[msem], [msem]],
            fmt="none",
            ecolor="#1F2937",
            elinewidth=0.65,
            capsize=1.8,
            capthick=0.65,
            zorder=3,
        )
        ax.text(xi - 0.18, rvalue + ymax * 0.025, f"{rvalue:.1f}", ha="center", va="bottom", fontsize=5.8, color=color, alpha=0.78)
        ax.text(xi + 0.18, mvalue + ymax * 0.025, f"{mvalue:.1f}", ha="center", va="bottom", fontsize=5.8, color="#111827")

    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in ROWS], fontsize=6.1, linespacing=0.95)
    ax.set_ylabel("Relative failure score\n(Full SPhyR = 1)")
    ax.set_ylim(0.0, ymax)
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    rep_proxy = plt.Rectangle((0, 0), 1, 1, facecolor="#777777", alpha=0.26, edgecolor="#777777", linewidth=0.7)
    mean_proxy = plt.Rectangle((0, 0), 1, 1, facecolor="#777777", alpha=0.96, edgecolor="white", linewidth=0.5)
    ax.legend(
        [rep_proxy, mean_proxy],
        ["Representative case", "Dataset mean"],
        frameon=False,
        fontsize=6.5,
        loc="upper left",
        handlelength=1.4,
    )
    fig.subplots_adjust(bottom=0.30, left=0.12, right=0.995, top=0.97)
    save_fig(fig, OUT_DIR / "fig4b_idealized_nested_failure_bars")


def export_values() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "fig4b_idealized_nested_failure_values.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
        writer.writeheader()
        writer.writerows(ROWS)
    payload = {
        "status": "idealized_schematic_values",
        "warning": "These values are illustrative target relationships, not measured experiment results.",
        "relationship": "representative case > dataset mean > Full baseline (=1)",
        "rows": ROWS,
    }
    (OUT_DIR / "fig4b_idealized_nested_failure_metadata.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "README.md").write_text(
        "# Idealized Fig. 4b Nested Bars\n\n"
        "This folder contains schematic target values only. Do not use them as measured results.\n"
        "They show the desired visual relationship: representative case > dataset mean > Full SPhyR baseline.\n",
        encoding="utf-8",
    )


def main() -> None:
    export_values()
    plot_nested()
    print(OUT_DIR)


if __name__ == "__main__":
    main()
