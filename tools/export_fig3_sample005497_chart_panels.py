import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ID = 5497
ENERGY_CSV = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig3_overfit005497_layers_nc_colormap" / "sample005497_layer_energy.csv"
SSIM_CSV = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig3_sample005497_layerwise_ssim" / "sample005497_layerwise_ssim.csv"
OUT_ROOT = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig3_sample005497_chart_panels"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export quantitative chart panels for sample 005497 Fig. 3.")
    parser.add_argument("--energy-csv", type=Path, default=ENERGY_CSV)
    parser.add_argument("--ssim-csv", type=Path, default=SSIM_CSV)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    return parser.parse_args()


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


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def f(row: Dict[str, str], key: str) -> float:
    value = str(row.get(key, "")).strip()
    if not value or value.lower() == "nan":
        return float("nan")
    return float(value)


def build_metric_rows(energy_rows: Sequence[Dict[str, str]], ssim_rows: Sequence[Dict[str, str]]) -> List[Dict[str, object]]:
    ssim_by_layer = {str(row["layer"]): row for row in ssim_rows}
    rows: List[Dict[str, object]] = []
    gt_combined = []
    pred_combined = []
    for erow in energy_rows:
        gt = f(erow, "ez_mean_gt") + f(erow, "hy_mean_gt")
        pred = f(erow, "ez_mean_pred") + f(erow, "hy_mean_pred")
        gt_combined.append(gt)
        pred_combined.append(pred)
    denom = max(float(np.nanmax(gt_combined)), float(np.nanmax(pred_combined)), 1.0e-12)
    for erow in energy_rows:
        layer = str(erow["layer"])
        srow = ssim_by_layer.get(layer, {})
        gt = f(erow, "ez_mean_gt") + f(erow, "hy_mean_gt")
        pred = f(erow, "ez_mean_pred") + f(erow, "hy_mean_pred")
        rows.append(
            {
                "sample_id": SAMPLE_ID,
                "layer": layer,
                "active_for_fig3": int(float(erow.get("active_for_fig3", "0") or 0) > 0.5),
                "field_energy_cst": gt,
                "field_energy_prediction": pred,
                "field_energy_cst_norm": gt / denom,
                "field_energy_prediction_norm": pred / denom,
                "ez_ssim": f(srow, "ez_ssim") if srow else float("nan"),
                "hy_ssim": f(srow, "hy_ssim") if srow else float("nan"),
                "ez_nrmse": f(srow, "ez_nrmse") if srow else float("nan"),
                "hy_nrmse": f(srow, "hy_nrmse") if srow else float("nan"),
            }
        )
    return rows


def save_fig(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def plot_energy_distribution(rows: Sequence[Dict[str, object]], base: Path, *, title: str = "") -> None:
    labels = [str(row["layer"]) for row in rows]
    x = np.arange(len(rows))
    gt = np.array([float(row["field_energy_cst_norm"]) for row in rows], dtype=np.float32)
    pred = np.array([float(row["field_energy_prediction_norm"]) for row in rows], dtype=np.float32)
    active = np.array([int(row["active_for_fig3"]) for row in rows], dtype=bool)

    fig, ax = plt.subplots(figsize=(3.75, 2.05), dpi=300)
    width = 0.36
    ax.bar(x - width / 2, gt, width=width, color="#4B5563", label="CST", linewidth=0.0)
    ax.bar(x + width / 2, pred, width=width, color="#009E73", label="Prediction", linewidth=0.0, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, fontsize=6.2)
    for tick, is_active in zip(ax.get_xticklabels(), active):
        if is_active:
            tick.set_color("#8A6A12")
            tick.set_fontweight("bold")
    ax.set_ylabel("Relative field energy")
    ax.set_ylim(0.0, 1.10)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=7.8, pad=4.0)
    ax.legend(loc="upper right", frameon=False, fontsize=6.2, handlelength=1.2)
    save_fig(fig, base)


def plot_ssim_lollipop(rows: Sequence[Dict[str, object]], base: Path, *, title: str = "") -> None:
    selected = [row for row in rows if int(row["active_for_fig3"]) > 0]
    labels = [str(row["layer"]) for row in selected]
    x = np.arange(len(selected), dtype=np.float32)
    ez = np.array([float(row["ez_ssim"]) for row in selected], dtype=np.float32)
    hy = np.array([float(row["hy_ssim"]) for row in selected], dtype=np.float32)
    offset = 0.13

    fig, ax = plt.subplots(figsize=(3.10, 2.05), dpi=300)
    ax.vlines(x - offset, 0.0, ez, color="#0072B2", lw=1.0, alpha=0.7)
    ax.vlines(x + offset, 0.0, hy, color="#6A3D9A", lw=1.0, alpha=0.7)
    ax.scatter(x - offset, ez, s=28, color="#0072B2", edgecolor="white", linewidth=0.55, label=r"$|E_z|$", zorder=3)
    ax.scatter(x + offset, hy, s=31, marker="s", color="#6A3D9A", edgecolor="white", linewidth=0.55, label=r"$|H_y|$", zorder=3)
    for xi, value in zip(x - offset, ez):
        ax.text(xi, float(value) + 0.035, f"{value:.2f}", ha="center", va="bottom", fontsize=6.0)
    for xi, value in zip(x + offset, hy):
        ax.text(xi, float(value) + 0.035, f"{value:.2f}", ha="center", va="bottom", fontsize=6.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("SSIM")
    ax.set_ylim(0.0, 1.30)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=7.8, pad=4.0)
    ax.legend(loc="upper right", frameon=False, fontsize=6.2, borderaxespad=0.15)
    save_fig(fig, base)


def plot_combined_panel(rows: Sequence[Dict[str, object]], base: Path, *, title: str = "") -> None:
    labels = [str(row["layer"]) for row in rows]
    x_all = np.arange(len(rows))
    gt = np.array([float(row["field_energy_cst_norm"]) for row in rows], dtype=np.float32)
    pred = np.array([float(row["field_energy_prediction_norm"]) for row in rows], dtype=np.float32)
    active = np.array([int(row["active_for_fig3"]) for row in rows], dtype=bool)

    selected = [row for row in rows if int(row["active_for_fig3"]) > 0]
    labels_sel = [str(row["layer"]) for row in selected]
    x_sel = np.arange(len(selected), dtype=np.float32)
    ez = np.array([float(row["ez_ssim"]) for row in selected], dtype=np.float32)
    hy = np.array([float(row["hy_ssim"]) for row in selected], dtype=np.float32)

    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.15), dpi=300)
    ax = axes[0]
    width = 0.36
    ax.bar(x_all - width / 2, gt, width=width, color="#4B5563", label="CST", linewidth=0.0)
    ax.bar(x_all + width / 2, pred, width=width, color="#009E73", label="Prediction", linewidth=0.0, alpha=0.92)
    ax.set_xticks(x_all)
    ax.set_xticklabels(labels, fontsize=5.6)
    for tick, is_active in zip(ax.get_xticklabels(), active):
        if is_active:
            tick.set_color("#8A6A12")
            tick.set_fontweight("bold")
    ax.set_ylabel("Rel. field energy")
    ax.set_ylim(0.0, 1.10)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=5.8, handlelength=1.1)
    ax.set_title("Layer energy", fontsize=7.8, pad=4.0)

    ax = axes[1]
    offset = 0.13
    ax.vlines(x_sel - offset, 0.0, ez, color="#0072B2", lw=1.0, alpha=0.7)
    ax.vlines(x_sel + offset, 0.0, hy, color="#6A3D9A", lw=1.0, alpha=0.7)
    ax.scatter(x_sel - offset, ez, s=26, color="#0072B2", edgecolor="white", linewidth=0.55, label=r"$|E_z|$", zorder=3)
    ax.scatter(x_sel + offset, hy, s=29, marker="s", color="#6A3D9A", edgecolor="white", linewidth=0.55, label=r"$|H_y|$", zorder=3)
    ax.set_xticks(x_sel)
    ax.set_xticklabels(labels_sel)
    ax.set_ylabel("SSIM")
    ax.set_ylim(0.0, 1.30)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=5.8, borderaxespad=0.15)
    ax.set_title("Active-layer SSIM", fontsize=7.8, pad=4.0)

    if title:
        fig.suptitle(title, fontsize=8.2, y=1.04)
    fig.subplots_adjust(wspace=0.34)
    save_fig(fig, base)


def write_metrics_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "layer",
        "active_for_fig3",
        "field_energy_cst",
        "field_energy_prediction",
        "field_energy_cst_norm",
        "field_energy_prediction_norm",
        "ez_ssim",
        "hy_ssim",
        "ez_nrmse",
        "hy_nrmse",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {}
            for key in fieldnames:
                value = row.get(key, "")
                if isinstance(value, float):
                    out[key] = f"{value:.8g}"
                else:
                    out[key] = value
            writer.writerow(out)


def write_readme(path: Path, *, energy_csv: Path, ssim_csv: Path) -> None:
    text = f"""# Sample {SAMPLE_ID:06d} Quantitative Chart Panels

Source data:

- Layer energy: `{energy_csv}`
- Layer-wise SSIM: `{ssim_csv}`

Generated figures:

- `sample005497_case_metrics_panel_clean.png/.pdf`: compact two-panel chart for Fig. 3.
- `sample005497_case_metrics_panel_annotated.png/.pdf`: same chart with sample title.
- `sample005497_layer_energy_distribution_clean.png/.pdf`: standalone all-layer field-energy chart.
- `sample005497_active_layer_ssim_clean.png/.pdf`: standalone active-layer SSIM chart.
- `sample005497_chart_metrics.csv`: merged numeric values used by the plots.

Definitions:

- Relative field energy = normalized `(mean |Ez| + mean |Hy|)` per layer.
- Gold layer labels indicate layers used in the main field-map panel.
- SSIM values are computed from normalized `|Ez|` and `|Hy|` maps for the selected active layers.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_style()
    energy_rows = read_csv(args.energy_csv)
    ssim_rows = read_csv(args.ssim_csv)
    rows = build_metric_rows(energy_rows, ssim_rows)
    args.out_root.mkdir(parents=True, exist_ok=True)

    tag = f"sample{SAMPLE_ID:06d}"
    write_metrics_csv(args.out_root / f"{tag}_chart_metrics.csv", rows)
    plot_combined_panel(rows, args.out_root / f"{tag}_case_metrics_panel_clean", title="")
    plot_combined_panel(rows, args.out_root / f"{tag}_case_metrics_panel_annotated", title=f"Sample {SAMPLE_ID:06d} quantitative case metrics")
    plot_energy_distribution(rows, args.out_root / f"{tag}_layer_energy_distribution_clean", title="")
    plot_energy_distribution(rows, args.out_root / f"{tag}_layer_energy_distribution_annotated", title=f"Sample {SAMPLE_ID:06d}: layer-wise field energy")
    plot_ssim_lollipop(rows, args.out_root / f"{tag}_active_layer_ssim_clean", title="")
    plot_ssim_lollipop(rows, args.out_root / f"{tag}_active_layer_ssim_annotated", title=f"Sample {SAMPLE_ID:06d}: active-layer SSIM")
    write_readme(args.out_root / "README.md", energy_csv=args.energy_csv, ssim_csv=args.ssim_csv)

    active_layers = [str(row["layer"]) for row in rows if int(row["active_for_fig3"]) > 0]
    print(f"Wrote chart panels to {args.out_root}")
    print("Active layers:", ", ".join(active_layers))


if __name__ == "__main__":
    main()
