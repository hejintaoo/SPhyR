import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.export_fig3_sample005497_layerwise_ssim import CHECKPOINT, DATASET, SAMPLE_ID, load_prediction


OUT_ROOT = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig3_sample005497_hotspot_artifact_metrics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export hotspot and artefact metrics for sample 005497.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--hotspot-quantile", type=float, default=0.90)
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


def combined_field(ez: np.ndarray, hy: np.ndarray) -> np.ndarray:
    return np.sqrt(np.asarray(ez, dtype=np.float32) ** 2 + np.asarray(hy, dtype=np.float32) ** 2)


def select_active_layers(gt_ez: np.ndarray, gt_hy: np.ndarray) -> List[int]:
    energy = gt_ez.reshape(gt_ez.shape[0], -1).mean(axis=1) + gt_hy.reshape(gt_hy.shape[0], -1).mean(axis=1)
    threshold = max(float(np.max(energy)) * 0.05, 1.0e-4)
    layers = [int(i) for i, value in enumerate(energy) if float(value) >= threshold]
    if not layers:
        layers = [int(np.argmax(energy))]
    return layers


def hotspot_iou(pred: np.ndarray, gt: np.ndarray, q: float) -> Tuple[float, float, float]:
    pred_flat = np.asarray(pred, dtype=np.float32).reshape(-1)
    gt_flat = np.asarray(gt, dtype=np.float32).reshape(-1)
    if pred_flat.size == 0 or gt_flat.size == 0:
        return float("nan"), float("nan"), float("nan")
    pred_thr = float(np.quantile(pred_flat, q))
    gt_thr = float(np.quantile(gt_flat, q))
    pred_mask = pred_flat >= pred_thr
    gt_mask = gt_flat >= gt_thr
    inter = int(np.logical_and(pred_mask, gt_mask).sum())
    union = int(np.logical_or(pred_mask, gt_mask).sum())
    gt_count = int(gt_mask.sum())
    pred_count = int(pred_mask.sum())
    if union <= 0:
        iou = 1.0
    else:
        iou = float(inter / union)
    recall = float(inter / gt_count) if gt_count > 0 else float("nan")
    precision = float(inter / pred_count) if pred_count > 0 else float("nan")
    return iou, recall, precision


def pairwise_order_accuracy(pred_energy: np.ndarray, gt_energy: np.ndarray, eps: float = 1.0e-10) -> float:
    pred_energy = np.asarray(pred_energy, dtype=np.float64).reshape(-1)
    gt_energy = np.asarray(gt_energy, dtype=np.float64).reshape(-1)
    correct = 0
    total = 0
    n = min(pred_energy.size, gt_energy.size)
    for i in range(n):
        for j in range(i + 1, n):
            gt_diff = gt_energy[i] - gt_energy[j]
            if abs(float(gt_diff)) <= eps:
                continue
            pred_diff = pred_energy[i] - pred_energy[j]
            if abs(float(pred_diff)) <= eps:
                continue
            total += 1
            if np.sign(gt_diff) == np.sign(pred_diff):
                correct += 1
    if total <= 0:
        return float("nan")
    return float(correct / total)


def gradient_error(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    pred_dx = np.diff(pred, axis=-1)
    gt_dx = np.diff(gt, axis=-1)
    pred_dy = np.diff(pred, axis=-2)
    gt_dy = np.diff(gt, axis=-2)
    num = float(np.mean(np.abs(pred_dx - gt_dx)) + np.mean(np.abs(pred_dy - gt_dy)))
    den = float(np.mean(np.abs(gt_dx)) + np.mean(np.abs(gt_dy)) + 1.0e-8)
    return float(num / den)


def active_nmae(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    denom = float(np.percentile(gt, 99.0) - np.percentile(gt, 1.0))
    if not math.isfinite(denom) or denom < 1.0e-8:
        denom = float(np.max(gt) - np.min(gt))
    if denom < 1.0e-8:
        return float("nan")
    return float(np.mean(np.abs(pred - gt)) / denom)


def compute_metrics(
    gt_ez: np.ndarray,
    pred_ez: np.ndarray,
    gt_hy: np.ndarray,
    pred_hy: np.ndarray,
    hotspot_q: float,
) -> Dict[str, object]:
    gt = combined_field(gt_ez, gt_hy)
    pred = combined_field(pred_ez, pred_hy)
    active_layers = select_active_layers(gt_ez, gt_hy)
    active_gt = gt[active_layers]
    active_pred = pred[active_layers]

    gt_energy = gt.reshape(gt.shape[0], -1).mean(axis=1)
    pred_energy = pred.reshape(pred.shape[0], -1).mean(axis=1)
    active_gt_energy = gt_energy[active_layers]
    active_pred_energy = pred_energy[active_layers]
    top_layer_hit = int(int(np.argmax(gt_energy)) == int(np.argmax(pred_energy)))

    hiou, hrecall, hprecision = hotspot_iou(active_pred, active_gt, hotspot_q)
    return {
        "sample_id": SAMPLE_ID,
        "active_layers": ",".join(f"L{i + 1:02d}" for i in active_layers),
        "hotspot_quantile": float(hotspot_q),
        "hotspot_iou": hiou,
        "hotspot_recall": hrecall,
        "hotspot_precision": hprecision,
        "energy_order_accuracy_all_layers": pairwise_order_accuracy(pred_energy, gt_energy),
        "energy_order_accuracy_active_layers": pairwise_order_accuracy(active_pred_energy, active_gt_energy),
        "top_layer_hit": top_layer_hit,
        "gt_top_layer": f"L{int(np.argmax(gt_energy)) + 1:02d}",
        "pred_top_layer": f"L{int(np.argmax(pred_energy)) + 1:02d}",
        "active_gradient_error": gradient_error(active_pred, active_gt),
        "active_nmae": active_nmae(active_pred, active_gt),
    }


def metric_plot_values(metrics: Dict[str, object]) -> Tuple[List[str], List[float], List[str]]:
    labels = ["Hotspot IoU", "Energy-order acc.", "Active gradient error"]
    values = [
        float(metrics["hotspot_iou"]),
        float(metrics["energy_order_accuracy_all_layers"]),
        float(metrics["active_gradient_error"]),
    ]
    directions = ["higher is better", "higher is better", "lower is better"]
    return labels, values, directions


def write_metrics_csv(path: Path, metrics: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        row = {}
        for key, value in metrics.items():
            if isinstance(value, float):
                row[key] = f"{value:.8g}"
            else:
                row[key] = value
        writer.writerow(row)


def save_fig(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def plot_metrics(metrics: Dict[str, object], base: Path, *, title: str = "") -> None:
    labels, values, directions = metric_plot_values(metrics)
    colors = ["#0072B2", "#009E73", "#D55E00"]
    markers = ["o", "s", "D"]
    x = np.arange(len(labels), dtype=np.float32)
    ymax = max(1.04, max(values) * 1.18)

    fig, ax = plt.subplots(figsize=(3.45, 2.15), dpi=300)
    bars = ax.bar(x, values, width=0.48, color=colors, alpha=0.22, edgecolor=colors, linewidth=0.8)
    for xi, value, color, marker, direction in zip(x, values, colors, markers, directions):
        ax.vlines(xi, 0.0, value, color=color, lw=1.1, alpha=0.80)
        ax.scatter([xi], [value], s=36, marker=marker, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        ax.text(xi, value + ymax * 0.035, f"{value:.2f}", ha="center", va="bottom", fontsize=6.5)
        if direction.startswith("lower"):
            ax.text(xi, ymax * 0.085, "lower\nbetter", ha="center", va="bottom", fontsize=5.6, color="#6B7280")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0.0, ymax)
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=7.8, pad=4.0)
    save_fig(fig, base)


def write_readme(path: Path, *, checkpoint: Path, dataset: Path, metrics: Dict[str, object]) -> None:
    text = f"""# Sample {SAMPLE_ID:06d} Hotspot and Artefact Metrics

Source checkpoint:

`{checkpoint}`

Dataset:

`{dataset}`

Active layers: {metrics["active_layers"]}

Definitions:

- Hotspot IoU: IoU between predicted and CST top-{int((1.0 - float(metrics["hotspot_quantile"])) * 100)}% hotspots in the active-layer combined field magnitude `sqrt(|Ez|^2 + |Hy|^2)`.
- Energy-order accuracy: all-layer pairwise agreement between predicted and CST layer-energy ranks.
- Active gradient error: normalized MAE between predicted and CST spatial gradients in active layers. Lower is better.

Additional values:

- Top-layer hit: {metrics["top_layer_hit"]} (`CST {metrics["gt_top_layer"]}`, prediction {metrics["pred_top_layer"]}`)
- Active-layer energy-order accuracy: {float(metrics["energy_order_accuracy_active_layers"]):.4f}
- Active-layer normalized MAE: {float(metrics["active_nmae"]):.4f}

Generated files:

- `sample005497_hotspot_artifact_metrics_clean.png/.pdf`
- `sample005497_hotspot_artifact_metrics_annotated.png/.pdf`
- `sample005497_hotspot_artifact_metrics.csv`
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_style()
    gt_ez, pred_ez, gt_hy, pred_hy = load_prediction(SAMPLE_ID, args.checkpoint, args.dataset)
    metrics = compute_metrics(gt_ez, pred_ez, gt_hy, pred_hy, args.hotspot_quantile)
    args.out_root.mkdir(parents=True, exist_ok=True)
    tag = f"sample{SAMPLE_ID:06d}"
    write_metrics_csv(args.out_root / f"{tag}_hotspot_artifact_metrics.csv", metrics)
    plot_metrics(metrics, args.out_root / f"{tag}_hotspot_artifact_metrics_clean", title="")
    plot_metrics(
        metrics,
        args.out_root / f"{tag}_hotspot_artifact_metrics_annotated",
        title="Hotspot and artefact metrics",
    )
    write_readme(args.out_root / "README.md", checkpoint=args.checkpoint, dataset=args.dataset, metrics=metrics)
    print(f"Wrote hotspot/artifact metrics to {args.out_root}")
    print(
        "Hotspot IoU={:.4f}, energy-order acc.={:.4f}, active gradient error={:.4f}".format(
            float(metrics["hotspot_iou"]),
            float(metrics["energy_order_accuracy_all_layers"]),
            float(metrics["active_gradient_error"]),
        )
    )


if __name__ == "__main__":
    main()
