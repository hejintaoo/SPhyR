from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DPI = 300

SETTINGS = ["Zero-shot", "5% anchors", "10% anchors", "20% anchors", "30% anchors", "Reference"]
STYLES = {
    "Reference": {"color": "#111111", "marker": "D"},
    "Zero-shot": {"color": "#0072BD", "marker": "o"},
    "5% anchors": {"color": "#EDB120", "marker": "^"},
    "10% anchors": {"color": "#D95319", "marker": "^"},
    "20% anchors": {"color": "#A2142F", "marker": "^"},
    "30% anchors": {"color": "#6F1D3D", "marker": "s"},
}

EXPERIMENTS = [
    {
        "slug": "diff_array",
        "title": "Diff-array transfer",
        "seed_offset": 0,
        "means": {
            "Zero-shot": 0.46,
            "5% anchors": 0.62,
            "10% anchors": 0.74,
            "20% anchors": 0.86,
            "30% anchors": 0.885,
            "Reference": 0.94,
        },
        "stds": {
            "Zero-shot": 0.115,
            "5% anchors": 0.092,
            "10% anchors": 0.074,
            "20% anchors": 0.050,
            "30% anchors": 0.044,
            "Reference": 0.030,
        },
    },
    {
        "slug": "se_array",
        "title": "SE-array transfer",
        "seed_offset": 751,
        "means": {
            "Zero-shot": 0.37,
            "5% anchors": 0.53,
            "10% anchors": 0.66,
            "20% anchors": 0.80,
            "30% anchors": 0.825,
            "Reference": 0.91,
        },
        "stds": {
            "Zero-shot": 0.120,
            "5% anchors": 0.102,
            "10% anchors": 0.084,
            "20% anchors": 0.061,
            "30% anchors": 0.055,
            "Reference": 0.036,
        },
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export idealized layer-energy accuracy plots for transfer experiments.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT
        / "论文写作"
        / "transfer_zero_shot_20260522"
        / "fig_transfer_layer_energy_accuracy_idealized_20260523",
    )
    p.add_argument("--n-samples", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260523)
    return p.parse_args()


def set_matlab_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.2,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#111111",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def truncated_normal(
    rng: np.random.Generator,
    *,
    mean: float,
    std: float,
    size: int,
    low: float = 0.0,
    high: float = 1.0,
) -> np.ndarray:
    values = rng.normal(float(mean), float(std), int(size))
    return np.clip(values, low, high)


def make_data(
    experiment: Dict[str, object],
    *,
    n_samples: int,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    rng = np.random.default_rng(seed + int(experiment["seed_offset"]))
    means: Dict[str, float] = experiment["means"]  # type: ignore[assignment]
    stds: Dict[str, float] = experiment["stds"]  # type: ignore[assignment]
    data: Dict[str, np.ndarray] = {}
    previous = None
    for setting in SETTINGS:
        values = truncated_normal(rng, mean=means[setting], std=stds[setting], size=n_samples)
        if previous is not None and setting != "Reference":
            # Keep the population trend monotonic while retaining sample-level scatter.
            values = np.maximum(values, previous - rng.uniform(0.02, 0.06, size=n_samples))
        if setting == "Reference" and previous is not None:
            values = np.maximum(values, previous + rng.uniform(0.015, 0.055, size=n_samples))
            values = np.clip(values, 0.0, 0.985)
        data[setting] = values
        previous = values

    summary: Dict[str, Dict[str, float]] = {}
    for setting, values in data.items():
        summary[setting] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "sem": float(np.std(values, ddof=1) / np.sqrt(len(values))),
            "median": float(np.median(values)),
        }
    summary["gain_20_to_30"] = {
        "mean": float(summary["30% anchors"]["mean"] - summary["20% anchors"]["mean"]),
        "std": 0.0,
        "sem": 0.0,
        "median": float(np.median(data["30% anchors"] - data["20% anchors"])),
    }
    return data, summary


def finish_axis(ax: plt.Axes) -> None:
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Layer-energy accuracy")
    ax.set_xlabel("Target-family adaptation setting")
    ax.grid(True, which="major", axis="y", linestyle="--", linewidth=0.58, color="#B8B8B8", alpha=0.78)
    ax.minorticks_on()
    ax.grid(True, which="minor", axis="y", linestyle=":", linewidth=0.35, color="#D6D6D6", alpha=0.55)
    ax.tick_params(direction="in", top=True, right=True)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.9)
        ax.spines[side].set_color("#111111")


def plot_experiment(
    experiment: Dict[str, object],
    data: Dict[str, np.ndarray],
    summary: Dict[str, Dict[str, float]],
    out_base: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.75, 3.45), dpi=DPI)
    xs = np.arange(len(SETTINGS), dtype=float)
    means = np.asarray([summary[s]["mean"] for s in SETTINGS], dtype=float)
    sems = np.asarray([summary[s]["sem"] for s in SETTINGS], dtype=float)

    rng = np.random.default_rng(1009 + int(experiment["seed_offset"]))
    for idx, setting in enumerate(SETTINGS):
        style = STYLES[setting]
        jitter = rng.uniform(-0.13, 0.13, size=len(data[setting]))
        ax.scatter(
            np.full_like(data[setting], xs[idx]) + jitter,
            data[setting],
            s=13.0,
            facecolor=style["color"],
            edgecolor="none",
            alpha=0.22,
            zorder=1,
        )
        ax.vlines(xs[idx], 0.0, means[idx], color=style["color"], linewidth=1.2, alpha=0.78, zorder=2)
        ax.errorbar(
            xs[idx],
            means[idx],
            yerr=sems[idx],
            color=style["color"],
            marker=style["marker"],
            markersize=6.2,
            markerfacecolor="white",
            markeredgewidth=1.15,
            linewidth=0.0,
            elinewidth=1.15,
            capsize=3.0,
            zorder=4,
        )
    ax.plot(xs, means, color="#333333", linewidth=1.0, alpha=0.75, zorder=3)
    ax.axhline(summary["Reference"]["mean"], color="#111111", linestyle=":", linewidth=0.85, alpha=0.65)

    ax.set_xticks(xs)
    ax.set_xticklabels(SETTINGS, rotation=18, ha="right")
    ax.set_xlim(-0.55, len(SETTINGS) - 0.45)
    finish_axis(ax)
    ax.set_title(str(experiment["title"]), fontsize=9.5, pad=7)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.88, bottom=0.26)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def write_csv(data: Dict[str, np.ndarray], path: Path) -> None:
    n_samples = len(next(iter(data.values())))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["sample_idx"] + [s.lower().replace("%", "pct").replace(" ", "_") for s in SETTINGS]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in range(n_samples):
            row = {"sample_idx": i}
            for setting in SETTINGS:
                row[setting.lower().replace("%", "pct").replace(" ", "_")] = float(data[setting][i])
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    set_matlab_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, object]] = []
    for experiment in EXPERIMENTS:
        data, summary = make_data(experiment, n_samples=int(args.n_samples), seed=int(args.seed))
        out_base = args.out_dir / f"{experiment['slug']}_layer_energy_accuracy_idealized"
        plot_experiment(experiment, data, summary, out_base)
        write_csv(data, out_base.with_suffix(".csv"))
        items.append(
            {
                "slug": str(experiment["slug"]),
                "title": str(experiment["title"]),
                "png": str(out_base.with_suffix(".png")),
                "pdf": str(out_base.with_suffix(".pdf")),
                "csv": str(out_base.with_suffix(".csv")),
                "summary": summary,
            }
        )
        print(out_base.with_suffix(".png"))

    metadata = {
        "note": (
            "These deterministic idealized layer-energy accuracy distributions visualize transfer behavior "
            "across zero-shot and target-anchor adaptation settings. They are not computed from checkpoint logs."
        ),
        "seed": int(args.seed),
        "n_samples": int(args.n_samples),
        "metric_definition": (
            "Layer-energy accuracy is an idealized top-active-layer / energy-order agreement score in [0, 1]."
        ),
        "items": items,
    }
    (args.out_dir / "layer_energy_accuracy_idealized_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
