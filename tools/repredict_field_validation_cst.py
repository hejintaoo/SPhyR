import argparse
import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from torch.utils.data import DataLoader, Subset

import run_field_validation as fieldval
from train_2d3d_hybrid import (
    HybridCollateFn,
    TUHH3DDataset,
    adapt_state_dict_for_excitation_channel,
    configure_known_warnings,
    describe_dataset,
    move_batch_to_device,
    print_runtime_info,
)


DEFAULT_OLD_RUN = (
    Path("runs")
    / "field_validation"
    / "tuhh_stage2_v3_ccal_proxy0p02_a1_full_20260409_165105_fieldval"
)


def _cst_like_cmap() -> LinearSegmentedColormap:
    colors = [
        (0.00, "#001060"),
        (0.15, "#0033cc"),
        (0.32, "#00bfff"),
        (0.50, "#00cc44"),
        (0.66, "#ffff00"),
        (0.82, "#ff7a00"),
        (1.00, "#b00000"),
    ]
    return LinearSegmentedColormap.from_list("cst_like_rainbow", colors, N=256)


def _read_old_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _parse_sample_ids(raw: str, old_rows: List[Dict[str, str]]) -> List[int]:
    if raw.strip():
        return [int(token.strip()) for token in raw.split(",") if token.strip()]
    ids: List[int] = []
    for row in old_rows:
        if row.get("sim_id", "").strip():
            ids.append(int(float(row["sim_id"])))
    if not ids:
        raise ValueError("No sim_id values found. Pass --sample_ids or a valid --old_metrics_csv.")
    return ids


def _float_or_nan(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _safe_mean(values: Iterable[float]) -> Optional[float]:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.mean(vals))


def _safe_std(values: Iterable[float]) -> Optional[float]:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.std(vals))


def _normalize_mag_pair(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_max = max(float(np.nanmax(pred)), 1.0e-8)
    gt_max = max(float(np.nanmax(gt)), 1.0e-8)
    pred_norm = pred / pred_max
    gt_norm = gt / gt_max
    return pred_norm, gt_norm, np.abs(pred_norm - gt_norm)


def _save_cst_figure(
    batch: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    sample_idx: int,
    metrics: Dict[str, float],
    save_path: Path,
) -> None:
    layer_mask = batch["layer_mask"][sample_idx]
    gt_field = batch["field_labels"][sample_idx]
    pred_field = out["field_pred"][sample_idx]
    rep_layer = fieldval._select_rep_layer(layer_mask=layer_mask, gt_field=gt_field)

    geo = fieldval._to_numpy(batch["images"][sample_idx, rep_layer, 0])
    port = fieldval._to_numpy(batch["images"][sample_idx, rep_layer, 1])
    if "excitation_masks" in batch:
        excitation = fieldval._to_numpy(batch["excitation_masks"][sample_idx, rep_layer])
    else:
        excitation = fieldval._to_numpy(batch["images"][sample_idx, rep_layer, 2])

    pred_norm = fieldval._normalize_sample_field(pred_field, layer_mask)
    gt_norm = fieldval._normalize_sample_field(gt_field, layer_mask)
    pred_layer = pred_norm[rep_layer]
    gt_layer = gt_norm[rep_layer]

    ez_pred = fieldval._to_numpy(torch.sqrt(pred_layer[0] ** 2 + pred_layer[1] ** 2))
    ez_gt = fieldval._to_numpy(torch.sqrt(gt_layer[0] ** 2 + gt_layer[1] ** 2))
    hy_pred = fieldval._to_numpy(torch.sqrt(pred_layer[2] ** 2 + pred_layer[3] ** 2))
    hy_gt = fieldval._to_numpy(torch.sqrt(gt_layer[2] ** 2 + gt_layer[3] ** 2))

    gt_hw = (int(ez_gt.shape[0]), int(ez_gt.shape[1]))
    geo = fieldval._resize_2d_to_hw(geo, gt_hw, mode="nearest")
    port = fieldval._resize_2d_to_hw(port, gt_hw, mode="nearest")
    excitation = fieldval._resize_2d_to_hw(excitation, gt_hw, mode="nearest")
    ez_pred = fieldval._resize_2d_to_hw(ez_pred, gt_hw, mode="bilinear")
    hy_pred = fieldval._resize_2d_to_hw(hy_pred, gt_hw, mode="bilinear")

    ez_pred, ez_gt, ez_err = _normalize_mag_pair(ez_pred, ez_gt)
    hy_pred, hy_gt, hy_err = _normalize_mag_pair(hy_pred, hy_gt)

    cmap = _cst_like_cmap()
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    im0 = fieldval._imshow_pixel(axes[0], geo, cmap="gray")
    axes[0].set_title("Geometry")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    overlay = np.zeros((*port.shape, 3), dtype=np.float32)
    overlay[..., 0] = np.clip(port, 0.0, 1.0)
    overlay[..., 1] = np.clip(excitation, 0.0, 1.0)
    fieldval._imshow_pixel(axes[1], overlay)
    axes[1].set_title("Port(red) + Excitation(green)")

    panels = [
        (axes[2], ez_pred, "|Ez| Pred (norm)", 0.0, 1.0),
        (axes[3], ez_gt, "|Ez| CST label (norm)", 0.0, 1.0),
        (axes[4], ez_err, "|Ez| abs error", 0.0, max(float(np.nanmax(ez_err)), 1.0e-8)),
        (axes[5], hy_pred, "|Hy| Pred (norm)", 0.0, 1.0),
        (axes[6], hy_gt, "|Hy| CST label (norm)", 0.0, 1.0),
        (axes[7], hy_err, "|Hy| abs error", 0.0, max(float(np.nanmax(hy_err)), 1.0e-8)),
    ]
    for ax, arr, title, vmin, vmax in panels:
        im = fieldval._imshow_pixel(ax, arr, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    sim_id = int(batch["sim_ids"][sample_idx].item())
    num_ports = int(batch["num_ports"][sample_idx].item())
    excitation_port = int(batch["label_excitation_ports"][sample_idx].item())
    ref_freq_ghz = float(batch["label_reference_freq_hz"][sample_idx].item()) / 1.0e9
    title = (
        f"SIM_ID={sim_id}, ports={num_ports}, exc_port={excitation_port}, "
        f"rep_layer={rep_layer}, ref_freq={ref_freq_ghz:.3f}GHz, CST-like colors, "
        f"FieldRMSE={metrics['field_rmse_4ch_norm']:.4f}, "
        f"EzRMSE={metrics['ez_mag_rmse_norm']:.4f}, HyRMSE={metrics['hy_mag_rmse_norm']:.4f}"
    )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def _write_csv(rows: List[Dict[str, object]], save_path: Path) -> None:
    if not rows:
        return
    keys: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Re-predict fixed field-validation samples with CST-like colors.")
    p.add_argument("--checkpoint", type=str, default=str(Path("runs") / "hybrid_2d3d" / "tuhh_stage2_v3_ccal_proxy0p02_a1_full_20260409_165105" / "checkpoints" / "model_best.pt"))
    p.add_argument("--dataset_3d_dir", type=str, default="dataset")
    p.add_argument("--dataset_3d_index", type=str, default=str(Path("dataset") / "index.pt"))
    p.add_argument("--field_label_dir", type=str, default=str(Path("dataset") / "field_labels"))
    p.add_argument("--field_label_registry", type=str, default="")
    p.add_argument("--old_metrics_csv", type=str, default=str(DEFAULT_OLD_RUN / "metrics" / "sample_metrics.csv"))
    p.add_argument("--sample_ids", type=str, default="", help="Comma-separated sim_id list. Defaults to --old_metrics_csv order.")
    p.add_argument("--family", type=str, default="legacy_diff_link", help="Prefer this normalized dataset family when sim_id duplicates exist.")
    p.add_argument("--out_dir", type=str, default="")
    p.add_argument("--device", type=str, default="")
    args = p.parse_args()

    configure_known_warnings()
    checkpoint_path = Path(args.checkpoint)
    old_metrics_path = Path(args.old_metrics_csv)
    old_rows = _read_old_rows(old_metrics_path) if old_metrics_path.exists() else []
    sample_ids = _parse_sample_ids(args.sample_ids, old_rows)
    old_by_id = {int(float(row["sim_id"])): row for row in old_rows if row.get("sim_id", "").strip()}

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_runtime_info(device)

    dataset = TUHH3DDataset(
        dataset_dir=args.dataset_3d_dir,
        field_label_dir=args.field_label_dir,
        dataset_index=args.dataset_3d_index,
        field_label_registry=args.field_label_registry,
    )
    describe_dataset(
        dataset,
        field_label_dir=args.field_label_dir,
        field_label_registry=args.field_label_registry,
    )

    preferred_family = args.family.strip()
    records_by_sim: Dict[int, List[int]] = {}
    for idx, record in enumerate(dataset.records):
        records_by_sim.setdefault(int(record["sim_id"]), []).append(idx)

    chosen_indices: List[int] = []
    for sim_id in sample_ids:
        candidates = records_by_sim.get(int(sim_id), [])
        if not candidates:
            raise KeyError(f"sim_id={sim_id} not found in dataset records")
        chosen = candidates[0]
        if preferred_family:
            for idx in candidates:
                family = str(dataset.records[idx].get("dataset_family_normalized", dataset.records[idx].get("dataset_family", "")))
                if family == preferred_family:
                    chosen = idx
                    break
        if not dataset._has_field_label_for_record(dataset.records[chosen]):  # type: ignore[attr-defined]
            raise FileNotFoundError(f"No field label found for sim_id={sim_id} from {dataset.label_resolver.source_description()}")
        chosen_indices.append(chosen)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(ckpt_args, dict):
        ckpt_args = {}
    ckpt_args = dict(ckpt_args)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        has_s_decoder = any(str(key).startswith("s_decoder.") for key in ckpt["model"].keys())
        if has_s_decoder:
            ckpt_args["predict_s"] = True
            ckpt_args["prediction_task"] = "joint"
            ckpt_args["disable_s_prediction"] = False
    model = fieldval._build_model(dataset, ckpt_args).to(device)
    model_sd = model.state_dict()
    incoming_sd = adapt_state_dict_for_excitation_channel(model_sd, ckpt["model"])
    load_stats = model.load_state_dict(incoming_sd, strict=False)
    missing_count = len(getattr(load_stats, "missing_keys", []))
    unexpected_count = len(getattr(load_stats, "unexpected_keys", []))
    if missing_count or unexpected_count:
        print(f"[repredict_cst] loaded strict=False; missing={missing_count}, unexpected={unexpected_count}", flush=True)
    model.eval()

    default_name = f"{DEFAULT_OLD_RUN.name}_repredict_cst_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / "field_validation" / default_name
    figures_dir = out_dir / "figures"
    metrics_dir = out_dir / "metrics"
    reports_dir = out_dir / "reports"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(
        Subset(dataset, chosen_indices),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim),
    )

    rows: List[Dict[str, object]] = []
    port_counter = Counter()
    with torch.no_grad():
        for order, raw_batch in enumerate(loader, start=1):
            batch = move_batch_to_device(raw_batch, device)
            out = model(batch)
            sim_id = int(batch["sim_ids"][0].item())
            field_metrics = fieldval._compute_single_sample_field_metrics(
                pred_field=out["field_pred"][0],
                gt_field=batch["field_labels"][0],
                layer_mask=batch["layer_mask"][0],
                field_label_mask=batch["field_label_mask"][0],
            )
            s_metrics = fieldval._compute_single_sample_s_metrics(batch=batch, out=out, sample_idx=0)
            record = dataset.records[chosen_indices[order - 1]]
            row: Dict[str, object] = {
                "order": order,
                "sim_id": sim_id,
                "source_sim_id": int(record.get("source_sim_id", sim_id)),
                "dataset_family": str(record.get("dataset_family", "")),
                "dataset_family_normalized": str(record.get("dataset_family_normalized", "")),
                "num_ports": int(batch["num_ports"][0].item()),
                "num_layers": int(batch["num_layers"][0].item()),
                "label_excitation_port": int(batch["label_excitation_ports"][0].item()),
                **{k: float(v) for k, v in field_metrics.items()},
                **{f"s_{k}": float(v) for k, v in s_metrics.items()},
            }
            old_row = old_by_id.get(sim_id, {})
            for key in ("field_rmse_4ch_norm", "ez_mag_rmse_norm", "hy_mag_rmse_norm", "s_s_rmse_complex"):
                if key in old_row:
                    old_value = _float_or_nan(old_row.get(key))
                    new_value = _float_or_nan(row.get(key))
                    row[f"old_{key}"] = old_value
                    row[f"delta_{key}"] = new_value - old_value
            png_path = figures_dir / f"sample_{sim_id:06d}_cst.png"
            _save_cst_figure(batch=batch, out=out, sample_idx=0, metrics=field_metrics, save_path=png_path)
            row["cst_png"] = str(png_path)
            rows.append(row)
            port_counter[int(row["num_ports"])] += 1
            print(
                f"[{order}/{len(chosen_indices)}] sim_id={sim_id} ports={row['num_ports']} "
                f"field_rmse={row['field_rmse_4ch_norm']:.6f} png={png_path}",
                flush=True,
            )

    _write_csv(rows, metrics_dir / "sample_metrics_repredict_cst.csv")
    metric_keys = [
        "field_rmse_4ch_norm",
        "field_mae_4ch_norm",
        "ez_mag_rmse_norm",
        "ez_mag_mae_norm",
        "ez_mag_pearson",
        "ez_hotspot_iou_top10",
        "hy_mag_rmse_norm",
        "hy_mag_mae_norm",
        "hy_mag_pearson",
        "s_s_rmse_complex",
        "s_s_mae_db",
    ]
    summary_metrics = {
        key: {
            "mean": _safe_mean(float(row[key]) for row in rows if key in row),
            "std": _safe_std(float(row[key]) for row in rows if key in row),
        }
        for key in metric_keys
    }
    summary = {
        "checkpoint": str(checkpoint_path.resolve()),
        "dataset_3d_dir": str(Path(args.dataset_3d_dir).resolve()),
        "dataset_3d_index": str(Path(args.dataset_3d_index).resolve()) if args.dataset_3d_index else "",
        "field_label_source": dataset.label_resolver.source_description(),
        "old_metrics_csv": str(old_metrics_path.resolve()) if old_metrics_path.exists() else "",
        "sample_ids": sample_ids,
        "num_eval_samples": len(rows),
        "port_distribution_eval": dict(sorted(port_counter.items())),
        "summary_metrics": summary_metrics,
    }
    (reports_dir / "repredict_cst_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Fixed Field Validation Re-Prediction (CST Colors)",
        "",
        f"- checkpoint: `{checkpoint_path}`",
        f"- dataset_3d_dir: `{args.dataset_3d_dir}`",
        f"- dataset_3d_index: `{args.dataset_3d_index}`",
        f"- field_label_source: `{dataset.label_resolver.source_description()}`",
        f"- old_metrics_csv: `{old_metrics_path}`",
        f"- evaluated: `{len(rows)}`",
        f"- sample_ids: `{', '.join(str(x) for x in sample_ids)}`",
        f"- port distribution: `{dict(sorted(port_counter.items()))}`",
        "",
        "## Aggregate Metrics",
        "",
    ]
    for key, stats in summary_metrics.items():
        if stats["mean"] is None:
            continue
        lines.append(f"- `{key}`: mean=`{stats['mean']:.6f}`, std=`{stats['std']:.6f}`")
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- metrics: `{(metrics_dir / 'sample_metrics_repredict_cst.csv').as_posix()}`",
            f"- figures: `{figures_dir.as_posix()}`",
        ]
    )
    (reports_dir / "repredict_cst_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"out_dir: {out_dir}")
    print(f"summary_md: {reports_dir / 'repredict_cst_summary.md'}")


if __name__ == "__main__":
    main()
