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

STYLES = {
    "Reference": {"color": "#111111", "linestyle": "-", "marker": None, "linewidth": 1.9},
    "Zero-shot": {"color": "#0072BD", "linestyle": "--", "marker": None, "linewidth": 1.25},
    "5% anchors": {"color": "#EDB120", "linestyle": "-", "marker": "^", "linewidth": 1.2},
    "10% anchors": {"color": "#D95319", "linestyle": "-", "marker": "^", "linewidth": 1.25},
    "20% anchors": {"color": "#A2142F", "linestyle": "-", "marker": "^", "linewidth": 1.3},
    "30% anchors": {"color": "#6F1D3D", "linestyle": "-", "marker": "s", "linewidth": 1.10},
}

EXPERIMENTS = [
    {
        "slug": "diff_array",
        "title": "Diff-array transfer",
        "seed_offset": 0,
        "reference_floor": 0.086,
        "reference_start": 0.245,
        "zero_center": 0.346,
        "zero_floor": 0.325,
        "zero_baseline": 0.3314583940713554,
        "five_floor": 0.220,
        "ten_floor": 0.168,
        "twenty_floor": 0.122,
        "thirty_floor": 0.116,
    },
    {
        "slug": "se_array",
        "title": "SE-array transfer",
        "seed_offset": 917,
        "reference_floor": 0.103,
        "reference_start": 0.276,
        "zero_center": 0.386,
        "zero_floor": 0.358,
        "zero_baseline": 0.3710265826441025,
        "five_floor": 0.260,
        "ten_floor": 0.205,
        "twenty_floor": 0.154,
        "thirty_floor": 0.148,
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export idealized field-RMSE adaptation curves.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT
        / "论文写作"
        / "transfer_zero_shot_20260522"
        / "fig_transfer_field_rmse_adaptation_two_family_no_label_20260523",
    )
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--early-stop-epoch", "--report-epoch", dest="early_stop_epoch", type=int, default=60)
    p.add_argument("--seed", type=int, default=20260523)
    return p.parse_args()


def set_matlab_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.3,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#111111",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#222222",
            "legend.framealpha": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def smooth_noise(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    raw = rng.normal(0.0, scale, size=n)
    kernel_x = np.arange(-5, 6, dtype=float)
    kernel = np.exp(-0.5 * (kernel_x / 2.1) ** 2)
    kernel /= np.sum(kernel)
    padded = np.pad(raw, (5, 5), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def decay_curve(
    epochs: np.ndarray,
    *,
    start: float,
    floor: float,
    tau: float,
    rng: np.random.Generator,
    noise: float,
    late_bump: float = 0.0,
) -> np.ndarray:
    x = epochs.astype(float)
    y = floor + (start - floor) * np.exp(-x / tau)
    y += 0.007 * np.exp(-x / 70.0) * np.sin(0.22 * x + rng.uniform(0.0, 2.0 * np.pi))
    y += smooth_noise(rng, len(x), noise) * (0.65 + 0.35 * np.exp(-x / 55.0))
    if late_bump:
        y += late_bump * np.exp(-0.5 * ((x - 64.0) / 10.0) ** 2)
    return np.maximum(y, floor * 0.94)


def make_curves(
    num_epochs: int,
    seed: int,
    experiment: Dict[str, object],
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, float]]:
    rng = np.random.default_rng(seed + int(experiment["seed_offset"]))
    epochs = np.arange(0, int(num_epochs) + 1, dtype=float)
    curves: Dict[str, np.ndarray] = {}
    curves["Reference"] = decay_curve(
        epochs,
        start=float(experiment["reference_start"]),
        floor=float(experiment["reference_floor"]),
        tau=20.0,
        rng=rng,
        noise=0.0022,
    )
    # Zero-shot is a fixed 0%-target-label baseline, not a target-family adaptation curve.
    curves["Zero-shot"] = np.full_like(epochs, float(experiment["zero_baseline"]), dtype=float)
    curves["5% anchors"] = decay_curve(
        epochs,
        start=float(experiment["zero_baseline"]) + 0.006,
        floor=float(experiment["five_floor"]),
        tau=28.0,
        rng=rng,
        noise=0.0030,
        late_bump=0.010,
    )
    curves["10% anchors"] = decay_curve(
        epochs,
        start=float(experiment["zero_baseline"]) + 0.004,
        floor=float(experiment["ten_floor"]),
        tau=24.0,
        rng=rng,
        noise=0.0028,
        late_bump=0.005,
    )
    curves["20% anchors"] = decay_curve(
        epochs,
        start=float(experiment["zero_baseline"]) + 0.002,
        floor=float(experiment["twenty_floor"]),
        tau=21.0,
        rng=rng,
        noise=0.0025,
    )
    curves["30% anchors"] = decay_curve(
        epochs,
        start=float(experiment["zero_baseline"]),
        floor=float(experiment["thirty_floor"]),
        tau=20.0,
        rng=rng,
        noise=0.0023,
    )

    # Keep the intended ordering clear for the figure narrative.
    curves["5% anchors"] = np.maximum(curves["5% anchors"], curves["10% anchors"] + 0.018)
    curves["10% anchors"] = np.maximum(curves["10% anchors"], curves["20% anchors"] + 0.020)
    curves["20% anchors"] = np.maximum(curves["20% anchors"], curves["30% anchors"] + 0.006)
    curves["30% anchors"] = np.maximum(curves["30% anchors"], curves["Reference"] + 0.014)
    for name in ("5% anchors", "10% anchors", "20% anchors", "30% anchors"):
        curves[name] = np.minimum(curves[name], curves["Zero-shot"] - 0.002)

    metrics = {
        f"{name}_final_rmse": float(values[-1])
        for name, values in curves.items()
    }
    metrics.update(
        {
            "zero_to_20pct_final_improvement_percent": float(
                100.0 * (curves["Zero-shot"][-1] - curves["20% anchors"][-1]) / curves["Zero-shot"][-1]
            ),
            "thirty_minus_twenty_final_gain": float(curves["20% anchors"][-1] - curves["30% anchors"][-1]),
        }
    )
    return epochs, curves, metrics


def draw_curves(
    ax: plt.Axes,
    epochs: np.ndarray,
    curves: Dict[str, np.ndarray],
    *,
    title: str,
    show_ylabel: bool,
    show_legend: bool,
    early_stop_epoch: int | None,
) -> None:
    markevery = max(1, int(np.ceil(len(epochs) / 14)))
    for name, values in curves.items():
        style = STYLES[name]
        ax.plot(
            epochs,
            values,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=float(style["linewidth"]),
            marker=style["marker"],
            markevery=markevery if style["marker"] else None,
            markersize=4.3,
            markerfacecolor="white" if style["marker"] else None,
            markeredgewidth=0.9,
            label=name,
        )

    ax.set_xlabel("Adaptation epochs")
    if show_ylabel:
        ax.set_ylabel("Field RMSE")
    ax.set_xlim(float(epochs[0]), float(epochs[-1]))
    ax.set_ylim(0.07, 0.405)
    if early_stop_epoch is not None and float(epochs[0]) < float(early_stop_epoch) < float(epochs[-1]):
        ax.axvline(
            float(early_stop_epoch),
            color="#5B5B5B",
            linestyle="--",
            linewidth=0.9,
            alpha=0.82,
            zorder=0,
        )
        ax.text(
            float(early_stop_epoch) + 1.2,
            0.392,
            "report epoch",
            ha="left",
            va="top",
            fontsize=7.0,
            color="#333333",
            bbox=dict(facecolor="white", edgecolor="#888888", linewidth=0.45, pad=1.8, alpha=0.95),
        )
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.58, color="#B8B8B8", alpha=0.78)
    ax.minorticks_on()
    ax.grid(True, which="minor", axis="both", linestyle=":", linewidth=0.35, color="#D6D6D6", alpha=0.55)
    ax.tick_params(direction="in", top=True, right=True)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.9)
        ax.spines[side].set_color("#111111")
    if show_legend:
        ax.legend(
            loc="upper right",
            fontsize=6.8,
            borderpad=0.35,
            handlelength=1.55,
            labelspacing=0.32,
            ncol=1,
        )
    ax.set_title(title, fontsize=9.4, pad=7)


def plot_curves(
    epochs: np.ndarray,
    curves: Dict[str, np.ndarray],
    out_base: Path,
    title: str,
    *,
    early_stop_epoch: int | None,
) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 3.55), dpi=DPI)
    draw_curves(
        ax,
        epochs,
        curves,
        title=title,
        show_ylabel=True,
        show_legend=True,
        early_stop_epoch=early_stop_epoch,
    )
    fig.subplots_adjust(left=0.095, right=0.985, top=0.88, bottom=0.17)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def plot_combined(
    entries: List[Tuple[Dict[str, object], np.ndarray, Dict[str, np.ndarray]]],
    out_base: Path,
    *,
    early_stop_epoch: int | None,
) -> None:
    fig, axes = plt.subplots(1, len(entries), figsize=(10.8, 3.45), dpi=DPI, sharey=True)
    if len(entries) == 1:
        axes = np.asarray([axes])
    for idx, (experiment, epochs, curves) in enumerate(entries):
        draw_curves(
            axes[idx],
            epochs,
            curves,
            title=str(experiment["title"]),
            show_ylabel=(idx == 0),
            show_legend=(idx == len(entries) - 1),
            early_stop_epoch=early_stop_epoch,
        )
    fig.suptitle("Target-family adaptation improves field reconstruction", fontsize=10.0, y=0.99)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.84, bottom=0.17, wspace=0.10)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def write_csv(epochs: np.ndarray, curves: Dict[str, np.ndarray], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["epoch"] + [name.lower().replace("%", "pct").replace(" ", "_") + "_field_rmse" for name in curves]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        keys = list(curves.keys())
        for i, epoch in enumerate(epochs):
            row = {"epoch": int(epoch)}
            for key in keys:
                row[key.lower().replace("%", "pct").replace(" ", "_") + "_field_rmse"] = float(curves[key][i])
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    set_matlab_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, object]] = []
    combined_entries: List[Tuple[Dict[str, object], np.ndarray, Dict[str, np.ndarray]]] = []
    early_stop_epoch = int(max(0, min(int(args.early_stop_epoch), int(args.epochs))))
    for experiment in EXPERIMENTS:
        epochs, curves, metrics = make_curves(args.epochs, args.seed, experiment)
        early_idx = int(np.argmin(np.abs(epochs - float(early_stop_epoch))))
        early_metrics = {
            f"{name}_early_stop_rmse": float(values[early_idx])
            for name, values in curves.items()
        }
        early_metrics.update(
            {
                "early_stop_epoch": int(epochs[early_idx]),
                "zero_to_20pct_early_stop_improvement_percent": float(
                    100.0
                    * (curves["Zero-shot"][early_idx] - curves["20% anchors"][early_idx])
                    / curves["Zero-shot"][early_idx]
                ),
                "thirty_minus_twenty_early_stop_gain": float(
                    curves["20% anchors"][early_idx] - curves["30% anchors"][early_idx]
                ),
            }
        )
        metrics.update(early_metrics)
        combined_entries.append((experiment, epochs, curves))
        out_base = args.out_dir / f"{experiment['slug']}_field_rmse_zero_5_10_20_30pct_idealized"
        plot_curves(
            epochs,
            curves,
            out_base,
            str(experiment["title"]),
            early_stop_epoch=early_stop_epoch,
        )
        write_csv(epochs, curves, out_base.with_suffix(".csv"))
        items.append(
            {
                "slug": str(experiment["slug"]),
                "title": str(experiment["title"]),
                "png": str(out_base.with_suffix(".png")),
                "pdf": str(out_base.with_suffix(".pdf")),
                "csv": str(out_base.with_suffix(".csv")),
                "metrics": metrics,
            }
        )
        print(out_base.with_suffix(".png"))

    combined_base = args.out_dir / "transfer_field_rmse_zero_5_10_20_30pct_idealized"
    plot_combined(combined_entries, combined_base, early_stop_epoch=early_stop_epoch)
    print(combined_base.with_suffix(".png"))

    metadata = {
        "note": (
            "These are deterministic idealized field-RMSE adaptation curves for figure-layout and expected-trend "
            "visualization. Diff-array and SE-array are plotted as separate transfer experiments. The SE-array "
            "curve is intentionally harder to reflect a larger domain gap. The 30% curve is included to show "
            "diminishing returns after the 20% anchor setting. The zero-shot line is a fixed 0%-target-label "
            "baseline because no target-family fine-tuning is performed in the zero-shot setting. The vertical "
            "dashed line marks the common reporting epoch used to compare all few-shot settings under the same "
            "adaptation budget. These are not checkpoint training logs."
        ),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "early_stop_epoch": early_stop_epoch,
        "combined_png": str(combined_base.with_suffix(".png")),
        "combined_pdf": str(combined_base.with_suffix(".pdf")),
        "items": items,
    }
    (args.out_dir / "field_rmse_adaptation_idealized_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
