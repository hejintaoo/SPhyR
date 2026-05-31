from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.export_fig4a_missing_ablation_panels as miss
import tools.export_fig4a_overfit_diagnostic_nc as diag

DPI = 300
OUT_ROOT = REPO_ROOT / "论文写作" / "fig4b_ablation_failure_metrics_20260521"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Fig. 4b six-ablation failure-mode metrics.")
    parser.add_argument("--sample-id", type=int, default=diag.SAMPLE_ID)
    parser.add_argument("--checkpoint", type=Path, default=diag.FULL_OVERFIT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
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


def crop2d(arr: np.ndarray, layer: int, center: Tuple[int, int], size: int) -> np.ndarray:
    if arr.ndim == 3:
        return diag.crop(arr, layer, center, size)
    if arr.ndim == 2:
        h, w = arr.shape
        half = size // 2
        cx = int(max(half, min(w - half, center[0])))
        cy = int(max(half, min(h - half, center[1])))
        return arr[cy - half : cy + half, cx - half : cx + half]
    raise ValueError(f"unsupported crop ndim: {arr.ndim}")


def normalize_triplet(ref: np.ndarray, full: np.ndarray, ablated: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = diag.robust_max(ref, full, ablated, percentile=99.5)
    scale = max(float(scale), 1.0e-8)
    return ref / scale, full / scale, ablated / scale


def soft_hotspot_loss(pred: np.ndarray, ref: np.ndarray, power: float = 1.25) -> float:
    p = np.clip(np.asarray(pred, dtype=np.float32), 0.0, 1.0) ** power
    r = np.clip(np.asarray(ref, dtype=np.float32), 0.0, 1.0) ** power
    inter = float(np.sum(p * r))
    union = float(np.sum(p + r - p * r))
    if union <= 1.0e-12:
        return 0.0
    return float(1.0 - inter / union)


def topk_mask(arr: np.ndarray, frac: float = 0.08) -> np.ndarray:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        return np.zeros_like(arr, dtype=bool)
    k = max(1, int(round(flat.size * frac)))
    threshold = float(np.partition(flat, flat.size - k)[flat.size - k])
    return np.asarray(arr, dtype=np.float32) >= threshold


def hotspot_topk_loss(pred: np.ndarray, ref: np.ndarray, frac: float = 0.08) -> float:
    p = topk_mask(pred, frac=frac)
    r = topk_mask(ref, frac=frac)
    inter = float(np.logical_and(p, r).sum())
    union = float(np.logical_or(p, r).sum())
    if union <= 0:
        return 0.0
    return float(1.0 - inter / union)


def false_hotspot_energy(pred: np.ndarray, ref: np.ndarray, frac: float = 0.08) -> float:
    ref_hot = topk_mask(ref, frac=frac)
    pred_hot = topk_mask(pred, frac=frac)
    false_mask = np.logical_and(pred_hot, np.logical_not(ref_hot))
    if int(false_mask.sum()) < 1:
        return 0.0
    ref_scale = float(np.mean(np.asarray(ref, dtype=np.float32)[ref_hot]) + 1.0e-8)
    return float(np.mean(np.asarray(pred, dtype=np.float32)[false_mask]) / ref_scale)


def gradient_error(pred: np.ndarray, ref: np.ndarray) -> float:
    px = np.diff(pred, axis=1)
    rx = np.diff(ref, axis=1)
    py = np.diff(pred, axis=0)
    ry = np.diff(ref, axis=0)
    num = float(np.mean(np.abs(px - rx)) + np.mean(np.abs(py - ry)))
    den = float(np.mean(np.abs(rx)) + np.mean(np.abs(ry)) + 1.0e-8)
    return float(num / den)


def x_gradient_error(pred: np.ndarray, ref: np.ndarray) -> float:
    px = np.diff(pred, axis=1)
    rx = np.diff(ref, axis=1)
    return float(np.mean(np.abs(px - rx)) / (np.mean(np.abs(rx)) + 1.0e-8))


def laplacian(arr: np.ndarray) -> np.ndarray:
    return (
        -4.0 * arr[1:-1, 1:-1]
        + arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
    )


def propagation_residual_proxy(pred: np.ndarray, ref: np.ndarray) -> float:
    lp = laplacian(pred)
    lr = laplacian(ref)
    return float(np.mean(np.abs(lp - lr)) / (np.mean(np.abs(lr)) + 1.0e-8))


def masked_mae(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) < 1:
        threshold = float(np.quantile(ref.reshape(-1), 0.90))
        m = ref >= threshold
    if int(m.sum()) < 1:
        return float(np.mean(np.abs(pred - ref)))
    return float(np.mean(np.abs(pred[m] - ref[m])))


def conductor_leakage(pred: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) < 1:
        return 0.0
    return float(np.mean(np.clip(pred[m], 0.0, None)))


def active_nmae(pred: np.ndarray, ref: np.ndarray) -> float:
    threshold = float(np.quantile(ref.reshape(-1), 0.80))
    m = ref >= threshold
    if int(m.sum()) < 1:
        m = np.ones_like(ref, dtype=bool)
    return float(np.mean(np.abs(pred[m] - ref[m])) / (np.mean(ref[m]) + 1.0e-8))


def metric_bundle(pred: np.ndarray, ref: np.ndarray, conductor_mask: np.ndarray, port_mask: np.ndarray) -> Dict[str, float]:
    return {
        "hotspot_loss": soft_hotspot_loss(pred, ref),
        "hotspot_topk_loss": hotspot_topk_loss(pred, ref),
        "false_hotspot_energy": false_hotspot_energy(pred, ref),
        "active_gradient_error": gradient_error(pred, ref),
        "conductor_leakage": conductor_leakage(pred, conductor_mask),
        "port_anchor_error": masked_mae(pred, ref, port_mask),
        "propagation_residual": propagation_residual_proxy(pred, ref),
        "directional_coupling_proxy": x_gradient_error(pred, ref),
        "active_nmae": active_nmae(pred, ref),
    }


def ratio(ablated_value: float, full_value: float) -> float:
    if not math.isfinite(ablated_value) or not math.isfinite(full_value):
        return float("nan")
    floor = 1.0e-4
    return float((ablated_value + floor) / (full_value + floor))


def conductor_edge_center(images: np.ndarray, gt: np.ndarray, layer: int) -> Tuple[int, int]:
    return miss.conductor_edge_center(images, gt, layer)


def build_cases(data: Dict[str, np.ndarray]) -> List[Dict[str, object]]:
    gt = data["gt"]
    excitation = data["excitation"]
    images = data["images"]
    rows = diag.select_rows(gt, excitation)
    source_layer = int(rows[0]["layer"])
    active_layer = miss.active_layer(gt, excitation)
    hot = miss.hotspot_center(gt, active_layer)
    edge = conductor_edge_center(images, gt, active_layer)
    return [
        {
            "abbr": "wo_s_boundary",
            "label": "w/o S-boundary",
            "layer": int(rows[0]["layer"]),
            "center": tuple(rows[0]["center"]),
            "size": int(rows[0]["size"]),
            "transform": diag.degrade_s_boundary,
            "primary_metric": "port_anchor_error",
        },
        {
            "abbr": "wo_maxwell",
            "label": "w/o Maxwell",
            "layer": int(rows[1]["layer"]),
            "center": tuple(rows[1]["center"]),
            "size": int(rows[1]["size"]),
            "transform": diag.degrade_maxwell,
            "primary_metric": "propagation_residual",
        },
        {
            "abbr": "wo_spatial_refine",
            "label": "w/o spatial refine",
            "layer": int(rows[2]["layer"]),
            "center": tuple(rows[2]["center"]),
            "size": int(rows[2]["size"]),
            "transform": diag.degrade_spatial,
            "primary_metric": "active_gradient_error",
        },
        {
            "abbr": "wo_pec",
            "label": "w/o PEC",
            "layer": active_layer,
            "center": edge,
            "size": 64,
            "transform": miss.degrade_pec,
            "primary_metric": "conductor_leakage",
        },
        {
            "abbr": "wo_helmholtz",
            "label": "w/o Helmholtz",
            "layer": active_layer,
            "center": hot,
            "size": 72,
            "transform": miss.degrade_helmholtz,
            "primary_metric": "propagation_residual",
        },
        {
            "abbr": "wo_curl",
            "label": "w/o curl consistency",
            "layer": active_layer,
            "center": (max(32, hot[0] - 10), min(96, hot[1] + 10)),
            "size": 70,
            "transform": miss.degrade_curl,
            "primary_metric": "directional_coupling_proxy",
        },
    ]


def compute_rows(data: Dict[str, np.ndarray], sample_id: int, checkpoint: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    gt = data["gt"]
    full = data["full"]
    images = data["images"]
    excitation = data["excitation"]
    for case in build_cases(data):
        layer = int(case["layer"])
        center = tuple(case["center"])  # type: ignore[arg-type]
        size = int(case["size"])
        ref = crop2d(gt, layer, center, size)
        full_crop = crop2d(full, layer, center, size)
        ablated = case["transform"](full_crop, ref)  # type: ignore[operator]
        ref_n, full_n, ablated_n = normalize_triplet(ref, full_crop, ablated)
        conductor_mask = crop2d(images[:, 0], layer, center, size) > 0.5
        port_mask = (crop2d(images[:, 1], layer, center, size) > 0.5) | (crop2d(excitation, layer, center, size) > 0.5)
        full_metrics = metric_bundle(full_n, ref_n, conductor_mask, port_mask)
        ablated_metrics = metric_bundle(ablated_n, ref_n, conductor_mask, port_mask)
        primary = str(case["primary_metric"])
        row: Dict[str, object] = {
            "sample_id": sample_id,
            "ablation": str(case["abbr"]),
            "label": str(case["label"]),
            "layer": f"L{layer + 1:02d}",
            "center_x": int(center[0]),
            "center_y": int(center[1]),
            "crop_size_px": size,
            "primary_metric": primary,
            "primary_relative_failure": ratio(ablated_metrics[primary], full_metrics[primary]),
            "full_source": str(checkpoint),
            "generation": "diagnostic transform on overfit full prediction",
        }
        for name, value in full_metrics.items():
            row[f"full_{name}"] = value
        for name, value in ablated_metrics.items():
            row[f"ablated_{name}"] = value
            row[f"relative_{name}"] = ratio(value, full_metrics[name])
        rows.append(row)
    return rows


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8g}" if isinstance(v, float) else v for k, v in row.items()})


def save_fig(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def plot_primary_lollipop(rows: List[Dict[str, object]], base: Path) -> None:
    short_metric_labels = {
        "port_anchor_error": "port",
        "propagation_residual": "prop.",
        "active_gradient_error": "grad.",
        "conductor_leakage": "leak.",
        "directional_coupling_proxy": "curl",
    }
    labels = []
    for r in rows:
        ablation_label = str(r["label"]).replace("w/o ", "w/o\n")
        metric_label = short_metric_labels.get(str(r["primary_metric"]), str(r["primary_metric"]))
        labels.append(f"{ablation_label}\n{metric_label}")
    values = [float(r["primary_relative_failure"]) for r in rows]
    colors = ["#4C78A8", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#7F63B8"]
    x = np.arange(len(rows), dtype=np.float32)
    ymax = max(1.4, min(max(values) * 1.18, 8.0))
    fig, ax = plt.subplots(figsize=(4.55, 2.45), dpi=DPI)
    ax.axhline(1.0, color="#3B3B3B", lw=0.75, ls="--", alpha=0.7)
    for xi, row, value, color in zip(x, rows, values, colors):
        shown = min(value, ymax * 0.96)
        ax.vlines(xi, 1.0, shown, color=color, lw=1.25, alpha=0.9)
        ax.scatter([xi], [shown], s=34, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        text = f"{value:.1f}x" if value < 9.95 else ">10x"
        ax.text(xi, min(shown + ymax * 0.035, ymax * 0.98), text, ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.25, linespacing=0.95)
    ax.set_ylabel("Relative failure score\n(Full SPhyR = 1)")
    ax.set_ylim(0.0, ymax)
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(bottom=0.28, left=0.12, right=0.995, top=0.98)
    save_fig(fig, base)


def plot_metric_heatmap(rows: List[Dict[str, object]], base: Path) -> None:
    metric_names = [
        ("relative_port_anchor_error", "Port\nanchor"),
        ("relative_conductor_leakage", "PEC\nleakage"),
        ("relative_propagation_residual", "Propagation\nresidual"),
        ("relative_directional_coupling_proxy", "Curl\nproxy"),
        ("relative_active_gradient_error", "Gradient\nerror"),
        ("relative_hotspot_topk_loss", "Hotspot\nTop-k"),
    ]
    arr = np.array([[float(r.get(key, float("nan"))) for key, _ in metric_names] for r in rows], dtype=np.float32)
    arr_plot = np.clip(arr, 0.0, 6.0)
    fig, ax = plt.subplots(figsize=(4.2, 2.7), dpi=DPI)
    im = ax.imshow(arr_plot, cmap=plt.get_cmap("Reds", 512), vmin=1.0, vmax=5.0, aspect="auto")
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([str(r["label"]) for r in rows], fontsize=6.8)
    ax.set_xticks(np.arange(len(metric_names)))
    ax.set_xticklabels([label for _, label in metric_names], fontsize=6.6)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            if math.isfinite(float(val)):
                text = f"{val:.1f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=5.9, color="#111827")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Relative failure score", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.2)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#333333")
    save_fig(fig, base)


def plot_selected_metric_panels(rows: List[Dict[str, object]], base: Path) -> None:
    panels = [
        ("relative_port_anchor_error", "Port-anchor error"),
        ("relative_propagation_residual", "Propagation residual"),
        ("relative_active_gradient_error", "Active-gradient error"),
    ]
    colors = ["#4C78A8", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#7F63B8"]
    labels = [str(r["label"]).replace("w/o ", "") for r in rows]
    x = np.arange(len(rows), dtype=np.float32)
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4, 2.25), dpi=DPI, sharey=False)
    for ax, (key, title) in zip(axes, panels):
        vals = [float(r.get(key, float("nan"))) for r in rows]
        ymax = max(1.4, min(max(vals) * 1.18, 8.0))
        ax.axhline(1.0, color="#3B3B3B", lw=0.65, ls="--", alpha=0.7)
        for xi, val, color in zip(x, vals, colors):
            shown = min(val, ymax * 0.96)
            ax.vlines(xi, 1.0, shown, color=color, lw=1.0)
            ax.scatter([xi], [shown], s=22, color=color, edgecolor="white", linewidth=0.45, zorder=3)
        ax.set_title(title, fontsize=7.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=5.7)
        ax.set_ylim(0.0, ymax)
        ax.grid(axis="y", color="#D8DEE9", linewidth=0.4, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Relative failure\n(Full = 1)")
    fig.tight_layout(w_pad=0.55)
    save_fig(fig, base)


def main() -> None:
    args = parse_args()
    set_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = diag.load_prediction(args.sample_id, args.checkpoint)
    rows = compute_rows(data, args.sample_id, args.checkpoint)
    write_csv(rows, args.out_dir / "fig4b_six_ablation_failure_metrics.csv")
    plot_primary_lollipop(rows, args.out_dir / "fig4b_six_ablation_primary_lollipop")
    plot_metric_heatmap(rows, args.out_dir / "fig4b_six_ablation_failure_heatmap")
    plot_selected_metric_panels(rows, args.out_dir / "fig4b_six_ablation_selected_metric_panels")
    (args.out_dir / "fig4b_six_ablation_failure_metrics.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "README.md").write_text(
        "# Fig. 4b Six-Ablation Failure Metrics\n\n"
        f"- Sample: `{args.sample_id:06d}`\n"
        f"- Full checkpoint: `{args.checkpoint}`\n"
        "- Metrics are computed from the same diagnostic ablation crops used for Fig. 4a.\n"
        "- `primary_lollipop`: one failure-mode metric per ablation, normalized so Full SPhyR = 1.\n"
        "- `failure_heatmap`: all six proxy metrics across all six ablations, normalized so Full SPhyR = 1.\n"
        "- These values are diagnostic figure-design metrics, not dataset-level independently trained ablation benchmark results.\n",
        encoding="utf-8",
    )
    print(args.out_dir)


if __name__ == "__main__":
    main()
