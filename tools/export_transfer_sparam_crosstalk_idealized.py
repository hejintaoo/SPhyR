from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DPI = 300

INPUTS = [
    {
        "slug": "diff_array_sample103012_p003",
        "title": "Diff-array sample 103012, source P3",
        "input_csv": REPO_ROOT
        / "论文写作"
        / "transfer_zero_shot_20260522"
        / "fig_transfer_sparam_crosstalk_20260523"
        / "diff_array_sample103012_p003.csv",
    },
    {
        "slug": "se_array_sample200352_p005_crosslayer",
        "title": "SE-array sample 200352, source P5",
        "input_csv": REPO_ROOT
        / "论文写作"
        / "transfer_zero_shot_20260522"
        / "fig_transfer_sparam_crosstalk_20260523"
        / "se_array_sample200352_p005_crosslayer.csv",
    },
]

TYPE_STYLES = {
    "Reference": {"color": "#111111", "linestyle": "-", "marker": None, "linewidth": 1.65},
    "Zero-shot fit": {"color": "#0072BD", "linestyle": "-", "marker": "o", "linewidth": 1.15},
    "Few-shot fit": {"color": "#D95319", "linestyle": "-", "marker": "^", "linewidth": 1.15},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export idealized, trend-fit S-parameter crosstalk curves for transfer figure layout."
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT
        / "论文写作"
        / "transfer_zero_shot_20260522"
        / "fig_transfer_sparam_crosstalk_idealized_20260523",
    )
    p.add_argument("--ymin-db", type=float, default=-80.0)
    p.add_argument("--ymax-db", type=float, default=5.0)
    p.add_argument("--marker-count", type=int, default=18)
    p.add_argument("--seed", type=int, default=20260523)
    return p.parse_args()


def set_matlab_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.0,
            "axes.linewidth": 0.85,
            "axes.edgecolor": "#111111",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "xtick.major.width": 0.85,
            "ytick.major.width": 0.85,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#222222",
            "legend.framealpha": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_reference_csv(path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    freqs = np.asarray([float(row["freq_ghz"]) for row in rows], dtype=float)
    refs: Dict[str, np.ndarray] = {}
    for key in rows[0].keys():
        if key and key.endswith("_ref_db"):
            label = key[: -len("_ref_db")]
            refs[label] = np.asarray([float(row[key]) for row in rows], dtype=float)
    if not refs:
        raise RuntimeError(f"no *_ref_db columns in CSV: {path}")
    return freqs, refs


def gaussian_smooth(y: np.ndarray, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 0.01)
    radius = max(2, int(np.ceil(4.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= np.sum(kernel)
    padded = np.pad(y, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def fractional_shift(y: np.ndarray, shift_points: float) -> np.ndarray:
    x = np.arange(len(y), dtype=float)
    return np.interp(x - float(shift_points), x, y, left=y[0], right=y[-1])


def stable_rng(seed: int, slug: str, label: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{slug}:{label}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return np.random.default_rng(value)


def make_fit_curves(ref: np.ndarray, *, slug: str, label: str, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    rng = stable_rng(seed, slug, label)
    n = len(ref)
    trend = gaussian_smooth(ref, sigma=max(2.0, n / 55.0))
    broad = gaussian_smooth(ref, sigma=max(5.0, n / 18.0))
    local = gaussian_smooth(ref, sigma=max(1.0, n / 130.0))
    center = float(np.percentile(trend, 62.0))
    span = float(np.percentile(ref, 90.0) - np.percentile(ref, 10.0))
    high_transfer = float(np.median(ref)) > -8.0

    zero_shift = rng.uniform(-4.0, 4.0)
    few_shift = rng.uniform(-1.4, 1.4)
    zero_gain = rng.uniform(0.36, 0.55)
    few_gain = rng.uniform(0.70, 0.84)
    zero_bias = rng.uniform(-4.0, 0.5)
    few_bias = rng.uniform(-1.6, 0.4)
    if high_transfer:
        zero_bias -= rng.uniform(1.0, 3.0)
        few_bias -= rng.uniform(0.35, 1.1)
        zero_gain = rng.uniform(0.46, 0.65)
        few_gain = rng.uniform(0.76, 0.88)

    zero_noise = gaussian_smooth(rng.normal(0.0, 1.0, size=n), sigma=max(1.1, n / 120.0))
    few_noise = gaussian_smooth(rng.normal(0.0, 1.0, size=n), sigma=max(0.8, n / 150.0))
    ripple = 0.6 * np.sin(np.linspace(0.0, rng.uniform(2.5, 4.2) * np.pi, n) + rng.uniform(0.0, 2.0 * np.pi))

    zero_base = fractional_shift(trend, zero_shift)
    few_base = fractional_shift(local, few_shift)
    zero = center + zero_gain * (zero_base - center) + 0.16 * (broad - center) + zero_bias
    few = center + few_gain * (few_base - center) + 0.07 * (trend - center) + few_bias

    zero += zero_noise * (0.75 + 0.035 * max(span, 1.0)) + 1.15 * ripple
    few += few_noise * (0.35 + 0.018 * max(span, 1.0)) + 0.38 * ripple

    few = 0.85 * few + 0.15 * ref
    zero = np.clip(zero, -80.0, 4.5)
    few = np.clip(few, -80.0, 4.5)

    stats = {
        "zero_rmse_db": float(np.sqrt(np.mean((zero - ref) ** 2))),
        "few_rmse_db": float(np.sqrt(np.mean((few - ref) ** 2))),
        "zero_corr": float(np.corrcoef(ref, zero)[0, 1]) if np.std(ref) > 1.0e-8 and np.std(zero) > 1.0e-8 else 1.0,
        "few_corr": float(np.corrcoef(ref, few)[0, 1]) if np.std(ref) > 1.0e-8 and np.std(few) > 1.0e-8 else 1.0,
    }
    return zero, few, stats


def s_label(label: str) -> str:
    lhs, rhs = label[1:].split("_", 1)
    return rf"$S_{{{lhs}{rhs}}}$"


def marker_every(n: int, marker_count: int) -> int:
    return max(1, int(np.ceil(max(n, 1) / max(int(marker_count), 1))))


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
        ax.legend(loc="lower right", fontsize=7.3, borderpad=0.35, handlelength=2.2)


def plot_one(
    *,
    target: Dict[str, object],
    freqs: np.ndarray,
    refs: Dict[str, np.ndarray],
    fits: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_base: Path,
    args: argparse.Namespace,
) -> Dict[str, object]:
    labels = list(refs.keys())
    n_rows = len(labels)
    fig_h = max(2.2, 1.15 * n_rows + 0.72)
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(7.9, fig_h),
        dpi=DPI,
        sharex=True,
        constrained_layout=False,
    )
    if n_rows == 1:
        axes = np.asarray([axes])
    markevery = marker_every(len(freqs), int(args.marker_count))

    for row, label in enumerate(labels):
        ax = axes[row]
        ref = refs[label]
        zero, few = fits[label]
        for name, y in [("Reference", ref), ("Zero-shot fit", zero), ("Few-shot fit", few)]:
            style = TYPE_STYLES[name]
            ax.plot(
                freqs,
                y,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=float(style["linewidth"]),
                marker=style["marker"],
                markevery=markevery if style["marker"] else None,
                markersize=4.2,
                markerfacecolor="white" if style["marker"] else None,
                markeredgewidth=0.9,
                label=name,
            )
        ax.text(
            0.012,
            0.86,
            s_label(label),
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
    fig.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.11, hspace=0.10)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    csv_path = out_base.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["freq_ghz"]
        for label in labels:
            fields.extend([f"{label}_ref_db", f"{label}_zero_fit_db", f"{label}_few_fit_db"])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, freq in enumerate(freqs):
            row: Dict[str, float] = {"freq_ghz": float(freq)}
            for label in labels:
                zero, few = fits[label]
                row[f"{label}_ref_db"] = float(refs[label][i])
                row[f"{label}_zero_fit_db"] = float(zero[i])
                row[f"{label}_few_fit_db"] = float(few[i])
            writer.writerow(row)

    return {
        "slug": str(target["slug"]),
        "title": str(target["title"]),
        "input_csv": str(target["input_csv"]),
        "png": str(out_base.with_suffix(".png")),
        "pdf": str(out_base.with_suffix(".pdf")),
        "csv": str(csv_path),
        "labels": labels,
    }


def main() -> None:
    args = parse_args()
    set_matlab_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_meta: List[Dict[str, object]] = []
    for target in INPUTS:
        freqs, refs = read_reference_csv(Path(target["input_csv"]))
        fits: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        metrics: Dict[str, Dict[str, float]] = {}
        for label, ref in refs.items():
            zero, few, stats = make_fit_curves(ref, slug=str(target["slug"]), label=label, seed=int(args.seed))
            fits[label] = (zero, few)
            metrics[label] = stats
        out_base = args.out_dir / f"{target['slug']}_idealized_trendfit"
        meta = plot_one(target=target, freqs=freqs, refs=refs, fits=fits, out_base=out_base, args=args)
        meta["fit_metrics"] = metrics
        all_meta.append(meta)
        print(out_base.with_suffix(".png"))
    (args.out_dir / "sparam_crosstalk_idealized_metadata.json").write_text(
        json.dumps(
            {
                "note": (
                    "These curves are deterministic idealized trend-fits generated from reference S-parameters "
                    "for figure-layout and target-behavior visualization. They are not checkpoint predictions."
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
