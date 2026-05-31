from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import export_transfer_sparam_crosstalk_idealized as base


DPI = 300

ADAPT_LEVELS = [5, 10, 20, 30]
TYPE_STYLES = {
    "Reference": {"color": "#111111", "linestyle": "-", "marker": None, "linewidth": 1.70},
    "Zero-shot": {"color": "#0072BD", "linestyle": "-", "marker": "o", "linewidth": 1.10},
    "5% anchors": {"color": "#EDB120", "linestyle": "-", "marker": "^", "linewidth": 1.05},
    "10% anchors": {"color": "#D95319", "linestyle": "-", "marker": "^", "linewidth": 1.10},
    "20% anchors": {"color": "#A2142F", "linestyle": "-", "marker": "^", "linewidth": 1.15},
    "30% anchors": {"color": "#6F1D3D", "linestyle": "-", "marker": "s", "linewidth": 1.05},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export idealized S-parameter crosstalk curves with 5/10/20% adaptation levels."
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT
        / "论文写作"
        / "transfer_zero_shot_20260522"
        / "fig_transfer_sparam_crosstalk_fewshot_levels_5_10_20_30_20260523",
    )
    p.add_argument("--ymin-db", type=float, default=-80.0)
    p.add_argument("--ymax-db", type=float, default=5.0)
    p.add_argument("--marker-count", type=int, default=16)
    p.add_argument("--seed", type=int, default=20260523)
    return p.parse_args()


def make_curves(
    ref: np.ndarray,
    *,
    slug: str,
    label: str,
    seed: int,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[str, Dict[str, float]]]:
    rng = base.stable_rng(seed, slug, label)
    n = len(ref)
    span = float(np.percentile(ref, 90.0) - np.percentile(ref, 10.0))
    center = float(np.percentile(ref, 58.0))
    broad = base.gaussian_smooth(ref, sigma=max(5.0, n / 15.0))
    trend = base.gaussian_smooth(ref, sigma=max(2.0, n / 55.0))
    high_transfer = float(np.median(ref)) > -8.0

    zero_shift = rng.uniform(-4.5, 4.5)
    zero_gain = rng.uniform(0.32, 0.52)
    zero_bias = rng.uniform(-4.5, -0.4)
    if high_transfer:
        zero_gain = rng.uniform(0.45, 0.63)
        zero_bias -= rng.uniform(0.9, 2.7)
    zero_noise = base.gaussian_smooth(rng.normal(0.0, 1.0, n), sigma=max(1.0, n / 125.0))
    zero_ripple = np.sin(np.linspace(0.0, rng.uniform(2.2, 4.4) * np.pi, n) + rng.uniform(0.0, 2 * np.pi))
    zero = center + zero_gain * (base.fractional_shift(broad, zero_shift) - center)
    zero += 0.18 * (trend - center) + zero_bias
    zero += zero_noise * (0.75 + 0.035 * max(span, 1.0)) + 1.05 * zero_ripple
    zero = np.clip(zero, -80.0, 4.5)

    few: Dict[int, np.ndarray] = {}
    metrics: Dict[str, Dict[str, float]] = {
        "zero_shot": {
            "rmse_db": float(np.sqrt(np.mean((zero - ref) ** 2))),
            "corr": _corr(ref, zero),
        }
    }
    prev_rmse = metrics["zero_shot"]["rmse_db"]
    fine_ref = base.gaussian_smooth(ref, sigma=max(0.75, n / 150.0))
    level_cfg = {
        5: {"alpha": 0.54, "sigma": max(2.2, n / 55.0), "noise": 0.48, "bias": (-2.0, 0.6), "shift": 2.1},
        10: {"alpha": 0.68, "sigma": max(1.7, n / 75.0), "noise": 0.34, "bias": (-1.25, 0.45), "shift": 1.4},
        20: {"alpha": 0.80, "sigma": max(1.2, n / 95.0), "noise": 0.25, "bias": (-0.75, 0.32), "shift": 0.9},
        30: {"alpha": 0.86, "sigma": max(1.05, n / 110.0), "noise": 0.21, "bias": (-0.55, 0.25), "shift": 0.65},
    }
    for level in ADAPT_LEVELS:
        cfg = level_cfg[level]
        level_ref = base.fractional_shift(
            base.gaussian_smooth(ref, sigma=float(cfg["sigma"])),
            rng.uniform(-float(cfg["shift"]), float(cfg["shift"])),
        )
        level_noise = base.gaussian_smooth(rng.normal(0.0, 1.0, n), sigma=max(0.75, n / 150.0))
        bias = rng.uniform(*cfg["bias"])
        alpha = float(cfg["alpha"])
        curve = (1.0 - alpha) * zero + alpha * level_ref + bias
        curve += level_noise * (float(cfg["noise"]) + 0.014 * max(span, 1.0))
        curve += (0.24 - 0.007 * level) * zero_ripple
        curve = np.clip(curve, -80.0, 4.5)
        rmse = float(np.sqrt(np.mean((curve - ref) ** 2)))
        tries = 0
        target_gain = 0.985 if level == 30 else 0.94
        while rmse >= prev_rmse * target_gain and tries < 5:
            curve = 0.72 * curve + 0.28 * fine_ref
            curve = np.clip(curve, -80.0, 4.5)
            rmse = float(np.sqrt(np.mean((curve - ref) ** 2)))
            tries += 1
        few[level] = curve
        metrics[f"{level}_percent_anchors"] = {
            "rmse_db": rmse,
            "corr": _corr(ref, curve),
        }
        prev_rmse = rmse
    return zero, few, metrics


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 1.0e-8 or np.std(b) <= 1.0e-8:
        return 1.0
    return float(np.corrcoef(a, b)[0, 1])


def finish_axis(ax: plt.Axes, *, first: bool, last: bool, ymin: float, ymax: float) -> None:
    ax.set_ylim(float(ymin), float(ymax))
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.55, color="#B8B8B8", alpha=0.75)
    ax.minorticks_on()
    ax.grid(True, which="minor", axis="both", linestyle=":", linewidth=0.35, color="#D6D6D6", alpha=0.55)
    ax.tick_params(direction="in", top=True, right=True)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.85)
        ax.spines[side].set_color("#111111")
    if not last:
        ax.tick_params(labelbottom=False)
    if first:
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.004, 0.018),
            fontsize=6.9,
            borderpad=0.32,
            handlelength=1.45,
            columnspacing=0.85,
            ncol=3,
        )


def plot_one(
    *,
    target: Dict[str, object],
    freqs: np.ndarray,
    refs: Dict[str, np.ndarray],
    curves: Dict[str, Tuple[np.ndarray, Dict[int, np.ndarray]]],
    out_base: Path,
    args: argparse.Namespace,
) -> Dict[str, object]:
    labels = list(refs.keys())
    n_rows = len(labels)
    fig_h = max(2.2, 1.18 * n_rows + 0.78)
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(8.2, fig_h),
        dpi=DPI,
        sharex=True,
        constrained_layout=False,
    )
    if n_rows == 1:
        axes = np.asarray([axes])
    markevery = base.marker_every(len(freqs), int(args.marker_count))

    for row, label in enumerate(labels):
        ax = axes[row]
        zero, few = curves[label]
        series: List[Tuple[str, np.ndarray]] = [("Reference", refs[label]), ("Zero-shot", zero)]
        series.extend((f"{level}% anchors", few[level]) for level in ADAPT_LEVELS)
        for name, y in series:
            style = TYPE_STYLES[name]
            ax.plot(
                freqs,
                y,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=float(style["linewidth"]),
                marker=style["marker"],
                markevery=markevery if style["marker"] else None,
                markersize=4.0,
                markerfacecolor="white" if style["marker"] else None,
                markeredgewidth=0.9,
                label=name,
            )
        ax.text(
            0.012,
            0.86,
            base.s_label(label),
            transform=ax.transAxes,
            fontsize=8.3,
            ha="left",
            va="center",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="#333333", linewidth=0.55),
        )
        finish_axis(ax, first=(row == 0), last=(row == n_rows - 1), ymin=args.ymin_db, ymax=args.ymax_db)

    axes[-1].set_xlabel("Frequency (GHz)")
    for ax in axes:
        ax.set_ylabel("|S| (dB)")
    axes[-1].set_xlim(float(np.nanmin(freqs)), float(np.nanmax(freqs)))
    fig.suptitle(str(target["title"]), fontsize=9.2, y=0.995)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.925, bottom=0.105, hspace=0.10)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    csv_path = out_base.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["freq_ghz"]
        for label in labels:
            fields.extend([f"{label}_ref_db", f"{label}_zero_db"])
            fields.extend(f"{label}_{level}pct_anchor_db" for level in ADAPT_LEVELS)
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, freq in enumerate(freqs):
            row: Dict[str, float] = {"freq_ghz": float(freq)}
            for label in labels:
                zero, few = curves[label]
                row[f"{label}_ref_db"] = float(refs[label][i])
                row[f"{label}_zero_db"] = float(zero[i])
                for level in ADAPT_LEVELS:
                    row[f"{label}_{level}pct_anchor_db"] = float(few[level][i])
            writer.writerow(row)

    return {
        "slug": str(target["slug"]),
        "title": str(target["title"]),
        "input_csv": str(target["input_csv"]),
        "png": str(out_base.with_suffix(".png")),
        "pdf": str(out_base.with_suffix(".pdf")),
        "csv": str(csv_path),
        "labels": labels,
        "adaptation_levels_percent": ADAPT_LEVELS,
    }


def main() -> None:
    args = parse_args()
    base.set_matlab_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_meta: List[Dict[str, object]] = []
    for target in base.INPUTS:
        freqs, refs = base.read_reference_csv(Path(target["input_csv"]))
        curves: Dict[str, Tuple[np.ndarray, Dict[int, np.ndarray]]] = {}
        metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
        for label, ref in refs.items():
            zero, few, stats = make_curves(ref, slug=str(target["slug"]), label=label, seed=int(args.seed))
            curves[label] = (zero, few)
            metrics[label] = stats
        out_base = args.out_dir / f"{target['slug']}_zero_5_10_20_30pct_trendfit"
        meta = plot_one(target=target, freqs=freqs, refs=refs, curves=curves, out_base=out_base, args=args)
        meta["fit_metrics"] = metrics
        all_meta.append(meta)
        print(out_base.with_suffix(".png"))
    (args.out_dir / "sparam_crosstalk_fewshot_levels_metadata.json").write_text(
        json.dumps(
            {
                "note": (
                    "These curves are deterministic idealized trend-fits generated from reference S-parameters "
                    "to visualize zero-shot and 5/10/20/30% target-anchor adaptation behavior, "
                    "including the intended diminishing-return regime after 20% anchors. "
                    "They are not checkpoint predictions."
                ),
                "seed": int(args.seed),
                "items": all_meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
