import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FAMILY_ORDER = [
    "straight_diff",
    "width_step",
    "spacing_variation",
    "return_slot",
    "via_antipad_proxy",
    "stub_patch",
]

FAMILY_LABELS = {
    "straight_diff": "Straight",
    "width_step": "Width\ntransition",
    "spacing_variation": "Spacing\nvariation",
    "return_slot": "Return\nslot",
    "via_antipad_proxy": "Via/antipad\nproxy",
    "stub_patch": "Stub/patch",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _family_metric(by_family: dict, family: str, metric: str) -> float:
    row = by_family.get(family, {})
    key = f"{metric}_mean"
    if key not in row:
        raise KeyError(f"missing {key} for {family}")
    return float(row[key])


def _family_std(by_family: dict, family: str, metric: str) -> float:
    row = by_family.get(family, {})
    key = f"{metric}_std"
    return float(row.get(key, 0.0))


def export(args):
    summary_path = Path(args.summary_json)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = _read_json(summary_path)
    by_family = summary["by_family"]
    ez_corr = np.array([_family_metric(by_family, fam, "ez_mag_pearson") for fam in FAMILY_ORDER], dtype=float)
    hotspot = np.array([_family_metric(by_family, fam, "ez_hotspot_iou_top10") for fam in FAMILY_ORDER], dtype=float)
    ez_corr_std = np.array([_family_std(by_family, fam, "ez_mag_pearson") for fam in FAMILY_ORDER], dtype=float)
    hotspot_std = np.array([_family_std(by_family, fam, "ez_hotspot_iou_top10") for fam in FAMILY_ORDER], dtype=float)

    x = np.arange(len(FAMILY_ORDER))
    width = 0.34

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
        }
    )
    fig_w = args.figsize
    fig_h = args.figsize if args.square else 2.75
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=args.dpi)
    ax.bar(
        x - width / 2,
        ez_corr,
        width,
        yerr=ez_corr_std,
        label=r"$|E_z|$ correlation",
        color="#4C78A8",
        edgecolor="#202020",
        linewidth=0.65,
        error_kw={"elinewidth": 0.65, "capsize": 2.0, "capthick": 0.65},
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        hotspot,
        width,
        yerr=hotspot_std,
        label="Hotspot IoU",
        color="#E45756",
        edgecolor="#202020",
        linewidth=0.65,
        error_kw={"elinewidth": 0.65, "capsize": 2.0, "capthick": 0.65},
        zorder=3,
    )

    ax.set_xticks(x)
    if args.no_text:
        ax.set_xticklabels([])
        ax.set_ylabel("")
    else:
        ax.set_xticklabels([FAMILY_LABELS[fam] for fam in FAMILY_ORDER], fontsize=7.2)
        ax.set_ylabel("Stage-1 test metric")
    ax.set_ylim(args.ymin, args.ymax)
    step = args.ytick_step
    ax.set_yticks(np.arange(args.ymin, args.ymax + 0.5 * step, step))
    ax.grid(axis="y", linestyle="--", linewidth=0.55, color="#bdbdbd", alpha=0.8, zorder=0)
    ax.tick_params(direction="out")
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#111111")
        ax.spines[side].set_linewidth(0.9)
    if not args.no_text:
        leg = ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.02, 0.04),
            frameon=True,
            facecolor="white",
            edgecolor="#222222",
            framealpha=0.96,
            fontsize=7.2,
            handlelength=1.2,
            borderpad=0.35,
            labelspacing=0.25,
        )
        leg.get_frame().set_linewidth(0.7)
    fig.tight_layout(pad=0.6)

    range_tag = f"y{str(args.ymin).replace('.', 'p')}_{str(args.ymax).replace('.', 'p')}"
    if args.square:
        range_tag += "_square"
    if args.no_text:
        range_tag += "_notext"
    png = out_dir / f"fig2b_stage1_family_metrics_bar_{range_tag}_300dpi.png"
    pdf = out_dir / f"fig2b_stage1_family_metrics_bar_{range_tag}_300dpi.pdf"
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    metadata = {
        "description": "Family-wise Stage-1 local prior metrics from LocalCell-v1 test split.",
        "source_summary_json": str(summary_path),
        "checkpoint": summary.get("checkpoint", ""),
        "dataset_2d_dir": summary.get("dataset_2d_dir", ""),
        "split": summary.get("split", ""),
        "num_eval_samples": summary.get("num_eval_samples", None),
        "metrics": {
            "ez_mag_pearson_mean": {fam: float(v) for fam, v in zip(FAMILY_ORDER, ez_corr)},
            "ez_hotspot_iou_top10_mean": {fam: float(v) for fam, v in zip(FAMILY_ORDER, hotspot)},
            "ez_mag_pearson_std": {fam: float(v) for fam, v in zip(FAMILY_ORDER, ez_corr_std)},
            "ez_hotspot_iou_top10_std": {fam: float(v) for fam, v in zip(FAMILY_ORDER, hotspot_std)},
        },
        "y_axis": {"min": float(args.ymin), "max": float(args.ymax), "tick_step": float(args.ytick_step)},
        "style": {"square": bool(args.square), "no_text": bool(args.no_text), "figsize": float(args.figsize)},
        "outputs": {"png": str(png), "pdf": str(pdf)},
    }
    meta_path = out_dir / "fig2b_stage1_family_metrics_metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {png}")
    print(f"saved: {pdf}")
    print(f"metadata: {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Export Fig. 2b Stage-1 family-wise metric panel.")
    parser.add_argument("--summary_json", default="runs/stage1_eval/stage1_localcell_eval_pilot/reports/stage1_eval_summary.json")
    parser.add_argument("--out_dir", default="论文写作/fig2_local_prior_pretraining_20260525/stage1_metric_panel")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--ymin", type=float, default=0.80)
    parser.add_argument("--ymax", type=float, default=1.01)
    parser.add_argument("--ytick_step", type=float, default=0.05)
    parser.add_argument("--square", action="store_true")
    parser.add_argument("--no_text", action="store_true")
    parser.add_argument("--figsize", type=float, default=5.2)
    export(parser.parse_args())


if __name__ == "__main__":
    main()
