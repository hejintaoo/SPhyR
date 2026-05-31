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
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_2d3d_hybrid as hybrid
from tools.predict_diff_si_link_test_gallery import _build_model


SAMPLE_ID = 5497
CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "port1_routefix_overfit1_sample_005497_shape_mix_20260519_135513"
    / "checkpoints"
    / "model_best.pt"
)
DATASET = REPO_ROOT / "dataset_le32_diff_si_link_port1_routefix_overfit1_sample_005497"
FIELD_REGISTRY = (
    REPO_ROOT
    / "dataset_le32_diff_si_link_port1_routefix"
    / "field_label_registry_ref10GHz_port001_only.json"
)
FIELD_LABEL_DIR = (
    REPO_ROOT
    / "dataset_le32_diff_si_link_port1_routefix"
    / "field_labels"
    / "legacy_diff_link"
)
OUT_ROOT = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig3_sample005497_layerwise_ssim"
DEFAULT_PLOT_LAYERS_1BASED = "2,4,9,11"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export paper-ready layer-wise SSIM scatter/lollipop plots for sample 005497."
    )
    parser.add_argument("--sample-id", type=int, default=SAMPLE_ID)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument(
        "--plot-layers",
        default=DEFAULT_PLOT_LAYERS_1BASED,
        help="Comma-separated 1-based layer indices to show in the main plot.",
    )
    return parser.parse_args()


def parse_plot_layers(value: str, num_layers: int) -> List[int]:
    layers: List[int] = []
    for raw in str(value).split(","):
        token = raw.strip().upper()
        if token.startswith("L"):
            token = token[1:]
        if not token:
            continue
        layer = int(token) - 1
        if layer < 0 or layer >= num_layers:
            raise ValueError(f"Layer {raw!r} is outside available range L01-L{num_layers:02d}")
        if layer not in layers:
            layers.append(layer)
    if not layers:
        raise ValueError("No plot layers were selected.")
    return layers


def ez_mag(field: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(field[:, 0].pow(2) + field[:, 1].pow(2) + 1.0e-12)


def hy_mag(field: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(field[:, 2].pow(2) + field[:, 3].pow(2) + 1.0e-12)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 2 or y.size < 2:
        return float("nan")
    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x_std < 1.0e-8 or y_std < 1.0e-8:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def safe_nrmse(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 1 or y.size < 1:
        return float("nan")
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    denom = float(np.max(y) - np.min(y))
    if denom < 1.0e-8:
        return float("nan")
    return float(rmse / denom)


def ssim_2d(x: np.ndarray, y: np.ndarray, window: int = 7) -> float:
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
        return float("nan")
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    pad = window // 2
    kernel = torch.ones((1, 1, window, window), dtype=torch.float32) / float(window * window)
    xt_pad = F.pad(xt, (pad, pad, pad, pad), mode="reflect")
    yt_pad = F.pad(yt, (pad, pad, pad, pad), mode="reflect")
    mu_x = F.conv2d(xt_pad, kernel)
    mu_y = F.conv2d(yt_pad, kernel)
    sigma_x = F.conv2d(xt_pad * xt_pad, kernel) - mu_x * mu_x
    sigma_y = F.conv2d(yt_pad * yt_pad, kernel) - mu_y * mu_y
    sigma_xy = F.conv2d(xt_pad * yt_pad, kernel) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    ).clamp_min(1.0e-8)
    return float(ssim_map.mean().item())


def load_prediction(
    sample_id: int,
    checkpoint: Path,
    dataset_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(cfg, dict):
        cfg = {}

    field_norm = hybrid.field_label_normalization_from_config(cfg, default="group")
    dataset = hybrid.TUHH3DDataset(
        dataset_dir=str(dataset_dir),
        field_label_dir=str(FIELD_LABEL_DIR),
        dataset_index="",
        field_label_registry=str(FIELD_REGISTRY),
        field_label_normalization=field_norm,
        dataset_family_filter="legacy_diff_link",
    )
    sample_idx = None
    for idx, record in enumerate(dataset.records):
        if int(record.get("sim_id", -1)) == sample_id or int(record.get("source_sim_id", -1)) == sample_id:
            sample_idx = idx
            break
    if sample_idx is None:
        raise RuntimeError(f"sample {sample_id} not found in {dataset_dir}")

    entries = dataset._field_label_entries_for_record(dataset.records[sample_idx])  # type: ignore[attr-defined]
    if not entries:
        raise RuntimeError(f"sample {sample_id} has no field label entry")

    item = dataset.get_item(sample_idx, label_entry=entries[0], force_no_field_label=False, s_loss_weight=0.0)
    collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    batch = hybrid.move_batch_to_device(collate([item]), device)

    model = _build_model(dataset, cfg, device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    with torch.no_grad():
        out = model(batch)

    gt_field = batch["field_labels"][0].detach().cpu()
    pred_field = out["field_pred"][0].detach().cpu()
    return (
        ez_mag(gt_field).numpy(),
        ez_mag(pred_field).numpy(),
        hy_mag(gt_field).numpy(),
        hy_mag(pred_field).numpy(),
    )


def compute_metrics(
    gt_ez: np.ndarray,
    pred_ez: np.ndarray,
    gt_hy: np.ndarray,
    pred_hy: np.ndarray,
    plot_layers: Sequence[int],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    num_layers = int(gt_ez.shape[0])
    for li in range(num_layers):
        row: Dict[str, object] = {
            "layer_index": li + 1,
            "layer": f"L{li + 1:02d}",
            "plotted_in_main": int(li in plot_layers),
            "ez_gt_mean": float(gt_ez[li].mean()),
            "ez_gt_max": float(gt_ez[li].max()),
            "ez_pred_mean": float(pred_ez[li].mean()),
            "ez_pred_max": float(pred_ez[li].max()),
            "hy_gt_mean": float(gt_hy[li].mean()),
            "hy_gt_max": float(gt_hy[li].max()),
            "hy_pred_mean": float(pred_hy[li].mean()),
            "hy_pred_max": float(pred_hy[li].max()),
            "ez_ssim": ssim_2d(pred_ez[li], gt_ez[li]),
            "hy_ssim": ssim_2d(pred_hy[li], gt_hy[li]),
            "ez_nrmse": safe_nrmse(pred_ez[li], gt_ez[li]),
            "hy_nrmse": safe_nrmse(pred_hy[li], gt_hy[li]),
            "ez_pearson": safe_pearson(pred_ez[li], gt_ez[li]),
            "hy_pearson": safe_pearson(pred_hy[li], gt_hy[li]),
        }
        rows.append(row)
    return rows


def fmt(value: object) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.8g}"
    return str(value)


def write_csv(path: Path, rows: Sequence[Dict[str, object]], sample_id: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "layer_index",
        "layer",
        "plotted_in_main",
        "ez_ssim",
        "hy_ssim",
        "ez_nrmse",
        "hy_nrmse",
        "ez_pearson",
        "hy_pearson",
        "ez_gt_mean",
        "ez_gt_max",
        "ez_pred_mean",
        "ez_pred_max",
        "hy_gt_mean",
        "hy_gt_max",
        "hy_pred_mean",
        "hy_pred_max",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {"sample_id": sample_id}
            out.update({key: fmt(row.get(key, "")) for key in fieldnames if key != "sample_id"})
            writer.writerow(out)


def plot_layerwise_ssim(
    rows: Sequence[Dict[str, object]],
    plot_layers: Sequence[int],
    out_base: Path,
    *,
    title: str = "",
    annotate_values: bool = True,
    lollipop: bool = True,
) -> None:
    selected = [rows[li] for li in plot_layers]
    labels = [str(row["layer"]) for row in selected]
    ez_vals = np.array([float(row["ez_ssim"]) for row in selected], dtype=np.float32)
    hy_vals = np.array([float(row["hy_ssim"]) for row in selected], dtype=np.float32)
    x = np.arange(len(selected), dtype=np.float32)
    offset = 0.13
    ez_color = "#009E73"
    hy_color = "#6A3D9A"

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.0,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(3.15, 2.05), dpi=300)
    if lollipop:
        ax.vlines(x - offset, 0.0, ez_vals, color=ez_color, lw=1.0, alpha=0.65)
        ax.vlines(x + offset, 0.0, hy_vals, color=hy_color, lw=1.0, alpha=0.65)
    ax.scatter(
        x - offset,
        ez_vals,
        s=28,
        marker="o",
        facecolor=ez_color,
        edgecolor="white",
        linewidth=0.55,
        label=r"$|E_z|$",
        zorder=3,
    )
    ax.scatter(
        x + offset,
        hy_vals,
        s=31,
        marker="s",
        facecolor=hy_color,
        edgecolor="white",
        linewidth=0.55,
        label=r"$|H_y|$",
        zorder=3,
    )
    if annotate_values:
        for xi, value in zip(x - offset, ez_vals):
            ax.text(xi, min(float(value) + 0.035, 0.995), f"{value:.2f}", ha="center", va="bottom", fontsize=6)
        for xi, value in zip(x + offset, hy_vals):
            ax.text(xi, min(float(value) + 0.035, 0.995), f"{value:.2f}", ha="center", va="bottom", fontsize=6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("SSIM")
    ax.set_ylim(0.0, 1.04)
    ax.set_xlim(-0.55, len(selected) - 0.45)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.grid(axis="y", color="#D9D9D9", lw=0.45, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=7.5, pad=4.0)
    ax.legend(loc="lower right", frameon=False, borderpad=0.1, handletextpad=0.35, fontsize=6.5)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def write_readme(
    path: Path,
    *,
    sample_id: int,
    checkpoint: Path,
    dataset_dir: Path,
    plot_layers: Sequence[int],
) -> None:
    layer_text = ", ".join(f"L{i + 1:02d}" for i in plot_layers)
    text = f"""# Sample {sample_id:06d} layer-wise SSIM figure

Source checkpoint:

`{checkpoint}`

Dataset:

`{dataset_dir}`

Main plotted layers: {layer_text}

Metric:

- Map values are normalized magnitudes from the model/label pipeline: `|Ez|` and `|Hy|`.
- SSIM uses the same 7x7 local-window implementation and constants as `run_field_validation.py`.
- The CSV also includes NRMSE, Pearson correlation, and mean/max field magnitudes for all layers.

Figure files:

- `sample{sample_id:06d}_layerwise_ssim_lollipop_clean.png`
- `sample{sample_id:06d}_layerwise_ssim_lollipop_clean.pdf`
- `sample{sample_id:06d}_layerwise_ssim_lollipop_annotated.png`
- `sample{sample_id:06d}_layerwise_ssim_lollipop_annotated.pdf`
- `sample{sample_id:06d}_layerwise_ssim_scatter_clean.png`
- `sample{sample_id:06d}_layerwise_ssim_scatter_clean.pdf`
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    sample_id = int(args.sample_id)
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    gt_ez, pred_ez, gt_hy, pred_hy = load_prediction(sample_id, args.checkpoint, args.dataset)
    plot_layers = parse_plot_layers(args.plot_layers, int(gt_ez.shape[0]))
    rows = compute_metrics(gt_ez, pred_ez, gt_hy, pred_hy, plot_layers)

    sample_tag = f"{sample_id:06d}"
    write_csv(out_root / f"sample{sample_tag}_layerwise_ssim.csv", rows, sample_id)
    plot_layerwise_ssim(
        rows,
        plot_layers,
        out_root / f"sample{sample_tag}_layerwise_ssim_lollipop_clean",
        title="",
        annotate_values=True,
        lollipop=True,
    )
    plot_layerwise_ssim(
        rows,
        plot_layers,
        out_root / f"sample{sample_tag}_layerwise_ssim_lollipop_annotated",
        title=f"Sample {sample_tag} layer-wise SSIM",
        annotate_values=True,
        lollipop=True,
    )
    plot_layerwise_ssim(
        rows,
        plot_layers,
        out_root / f"sample{sample_tag}_layerwise_ssim_scatter_clean",
        title="",
        annotate_values=True,
        lollipop=False,
    )
    write_readme(
        out_root / "README.md",
        sample_id=sample_id,
        checkpoint=args.checkpoint,
        dataset_dir=args.dataset,
        plot_layers=plot_layers,
    )

    print(f"Wrote layer-wise SSIM figure to {out_root}")
    for li in plot_layers:
        row = rows[li]
        print(
            f"{row['layer']}: Ez SSIM={float(row['ez_ssim']):.4f}, "
            f"Hy SSIM={float(row['hy_ssim']):.4f}"
        )


if __name__ == "__main__":
    main()
