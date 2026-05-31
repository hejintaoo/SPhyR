import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from run_field_validation import (
    _build_model,
    _compute_single_sample_field_metrics,
    _save_single_sample_figure,
)
from train_2d3d_hybrid import (
    FieldLabelViewDataset,
    HybridCollateFn,
    TUHH3DDataset,
    adapt_state_dict_for_excitation_channel,
    compute_s_error_metrics,
    configure_known_warnings,
    describe_dataset,
    field_label_normalization_from_config,
    move_batch_to_device,
    normalize_dataset_family_name,
    physics_consistency_terms,
    print_runtime_info,
    resolve_explicit_split_indices,
    summarize_subset_records,
)


def _default_out_dir(run_name: str) -> Path:
    return Path("runs") / "cross_family_eval" / run_name


def _safe_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(v)]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def _aggregate_rows(rows: List[Dict[str, object]], group_fields: List[str]) -> List[Dict[str, object]]:
    if not rows:
        return []
    reserved = set(group_fields) | {"sim_id", "source_sim_id", "has_field_label"}
    numeric_key_set = set()
    for row in rows:
        for key, value in row.items():
            if key in reserved:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric_key_set.add(key)
    numeric_keys = sorted(numeric_key_set)
    groups: Dict[tuple, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        group_key = tuple(row[field] for field in group_fields)
        groups[group_key].append(row)

    out: List[Dict[str, object]] = []
    for group_key in sorted(groups.keys()):
        members = groups[group_key]
        agg: Dict[str, object] = {}
        for field, value in zip(group_fields, group_key):
            agg[field] = value
        agg["count"] = int(len(members))
        agg["labeled_count"] = int(sum(1 for row in members if bool(row.get("has_field_label", False))))
        for key in numeric_keys:
            agg[key] = _safe_mean(float(row[key]) for row in members if isinstance(row.get(key), (int, float)))
        out.append(agg)
    return out


def _write_csv(rows: List[Dict[str, object]], save_path: Path, fieldnames: List[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _build_row(
    batch: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    sample_idx: int,
    sim_meta: Dict[int, Dict[str, object]],
    physics_freq_stride: int,
) -> Dict[str, object]:
    sim_id = int(batch["sim_ids"][sample_idx].item())
    meta = sim_meta[sim_id]
    row: Dict[str, object] = {
        "sim_id": sim_id,
        "source_sim_id": int(meta.get("source_sim_id", sim_id)),
        "dataset_family": str(meta.get("dataset_family_normalized", "legacy_diff_link")),
        "num_ports": int(batch["num_ports"][sample_idx].item()),
        "has_field_label": bool(batch["has_field_label"][sample_idx].item()),
    }
    if "label_excitation_ports" in batch:
        row["label_excitation_port"] = int(batch["label_excitation_ports"][sample_idx].item())
    if "label_reference_freq_hz" in batch:
        row["label_reference_freq_hz"] = float(batch["label_reference_freq_hz"][sample_idx].item())
    if "s_pred" in out:
        row.update(
            compute_s_error_metrics(
                s_pred=out["s_pred"][sample_idx : sample_idx + 1],
                s_true=batch["targets"][sample_idx : sample_idx + 1],
                target_mask=batch["target_mask"][sample_idx : sample_idx + 1],
                freq_mask=batch["freq_mask"][sample_idx : sample_idx + 1],
                num_ports=batch["num_ports"][sample_idx : sample_idx + 1],
            )
        )
        _, _, _, phy = physics_consistency_terms(
            s_pred=out["s_pred"][sample_idx : sample_idx + 1],
            freq_mask=batch["freq_mask"][sample_idx : sample_idx + 1],
            num_ports=batch["num_ports"][sample_idx : sample_idx + 1],
            freq_stride=physics_freq_stride,
        )
        row.update(phy)
    else:
        row.update(
            {
                "s_rmse_complex": float("nan"),
                "s_mae_db": float("nan"),
                "reciprocity_violation": float("nan"),
                "passivity_violation_rate": float("nan"),
                "freq_smooth_metric": float("nan"),
            }
        )
    if row["has_field_label"]:
        row.update(
            _compute_single_sample_field_metrics(
                pred_field=out["field_pred"][sample_idx],
                gt_field=batch["field_labels"][sample_idx],
                layer_mask=batch["layer_mask"][sample_idx],
                field_label_mask=batch["field_label_mask"][sample_idx],
            )
        )
    return row


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint on a fixed split manifest.")
    p.add_argument("--dataset_3d_dir", type=str, default="dataset_3d_individual")
    p.add_argument("--dataset_3d_index", type=str, default=str(Path("dataset_3d_individual") / "index.pt"))
    p.add_argument("--field_label_dir", type=str, default="")
    p.add_argument("--field_label_registry", type=str, default="")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split_manifest", type=str, required=True)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    p.add_argument("--family_filter", type=str, default="")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_visuals", type=int, default=8)
    p.add_argument("--use_field_label_views", action="store_true")
    p.add_argument("--run_name", type=str, default="")
    p.add_argument("--out_dir", type=str, default="")
    args = p.parse_args()

    configure_known_warnings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_runtime_info(device)

    checkpoint_path = Path(args.checkpoint)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(ckpt_args, dict):
        ckpt_args = {}
    physics_freq_stride = int(ckpt_args.get("physics_freq_stride", 8))
    field_label_normalization = field_label_normalization_from_config(ckpt_args, default="group")

    dataset = TUHH3DDataset(
        dataset_dir=args.dataset_3d_dir,
        field_label_dir=args.field_label_dir,
        dataset_index=args.dataset_3d_index,
        field_label_registry=args.field_label_registry,
        field_label_normalization=field_label_normalization,
    )
    describe_dataset(
        dataset,
        field_label_dir=args.field_label_dir,
        field_label_registry=args.field_label_registry,
    )
    train_idx, val_idx, test_idx, manifest_payload = resolve_explicit_split_indices(dataset, args.split_manifest)
    split_map = {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
        "all": sorted(set(train_idx + val_idx + test_idx)),
    }
    chosen_indices = list(split_map[args.split])

    family_filters = [
        normalize_dataset_family_name(token)
        for token in str(args.family_filter).split(",")
        if str(token).strip()
    ]
    if family_filters:
        chosen_indices = [
            idx
            for idx in chosen_indices
            if str(dataset.records[idx].get("dataset_family_normalized", "legacy_diff_link")) in family_filters
        ]
    if not chosen_indices:
        raise RuntimeError(
            f"No samples selected for split={args.split} with family_filter={family_filters or 'ALL'}"
        )

    subset_summary = summarize_subset_records(dataset, chosen_indices)
    collate_fn = HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    eval_dataset = (
        FieldLabelViewDataset(
            dataset,
            chosen_indices,
            field_view_s_loss_weight=1.0,
            include_base_items=False,
        )
        if args.use_field_label_views
        else Subset(dataset, chosen_indices)
    )
    loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    model = _build_model(dataset, ckpt_args).to(device)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(f"Unsupported checkpoint format: {checkpoint_path}")
    model_sd = model.state_dict()
    incoming_sd = adapt_state_dict_for_excitation_channel(model_sd, ckpt["model"])
    load_stats = model.load_state_dict(incoming_sd, strict=False)
    missing_count = len(getattr(load_stats, "missing_keys", []))
    unexpected_count = len(getattr(load_stats, "unexpected_keys", []))
    if missing_count or unexpected_count:
        print(
            f"[manifest_eval] loaded checkpoint with strict=False; missing={missing_count}, unexpected={unexpected_count}",
            flush=True,
        )
    model.eval()

    run_name = args.run_name.strip() or f"{checkpoint_path.stem}_{Path(args.split_manifest).stem}_{args.split}"
    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir(run_name)
    figures_dir = out_dir / "figures"
    reports_dir = out_dir / "reports"
    metrics_dir = out_dir / "metrics"
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    sim_meta = {int(record["sim_id"]): record for record in dataset.records}
    sample_rows: List[Dict[str, object]] = []
    visual_count = 0

    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch_to_device(raw_batch, device)
            out = model(batch)
            batch_size = int(batch["images"].shape[0])
            for i in range(batch_size):
                row = _build_row(
                    batch=batch,
                    out=out,
                    sample_idx=i,
                    sim_meta=sim_meta,
                    physics_freq_stride=physics_freq_stride,
                )
                sample_rows.append(row)
                if bool(row["has_field_label"]) and visual_count < int(args.max_visuals):
                    if args.use_field_label_views:
                        exc_port = int(row.get("label_excitation_port", 0))
                        save_name = f"sample_{int(row['sim_id']):06d}_view{visual_count:03d}_port{exc_port:03d}.png"
                    else:
                        save_name = f"sample_{int(row['sim_id']):06d}.png"
                    save_path = figures_dir / save_name
                    _save_single_sample_figure(batch, out, i, row, save_path=save_path, style="eval")
                    visual_count += 1

    family_rows = _aggregate_rows(sample_rows, ["dataset_family"])
    port_rows = _aggregate_rows(sample_rows, ["num_ports"])
    family_port_rows = _aggregate_rows(sample_rows, ["dataset_family", "num_ports"])

    sample_fieldnames = [
        "sim_id",
        "source_sim_id",
        "dataset_family",
        "num_ports",
        "has_field_label",
        "label_excitation_port",
        "label_reference_freq_hz",
        "s_rmse_complex",
        "s_mae_db",
        "reciprocity_violation",
        "passivity_violation_rate",
        "freq_smooth_metric",
        "field_rmse_4ch_norm",
        "field_mae_4ch_norm",
        "field_r2_4ch_norm",
        "field_nrmse_4ch_norm",
        "field_ssim_4ch_norm",
        "ez_mag_rmse_norm",
        "ez_mag_mae_norm",
        "ez_mag_pearson",
        "ez_mag_r2_norm",
        "ez_mag_nrmse_norm",
        "ez_mag_ssim_norm",
        "ez_hotspot_iou_top10",
        "hy_mag_rmse_norm",
        "hy_mag_mae_norm",
        "hy_mag_pearson",
        "hy_mag_r2_norm",
        "hy_mag_nrmse_norm",
        "hy_mag_ssim_norm",
    ]
    family_fieldnames = [
        "dataset_family",
        "count",
        "labeled_count",
        "s_rmse_complex",
        "s_mae_db",
        "reciprocity_violation",
        "passivity_violation_rate",
        "freq_smooth_metric",
        "field_rmse_4ch_norm",
        "field_mae_4ch_norm",
        "field_r2_4ch_norm",
        "field_nrmse_4ch_norm",
        "field_ssim_4ch_norm",
        "ez_mag_rmse_norm",
        "ez_mag_mae_norm",
        "ez_mag_pearson",
        "ez_mag_r2_norm",
        "ez_mag_nrmse_norm",
        "ez_mag_ssim_norm",
        "ez_hotspot_iou_top10",
        "hy_mag_rmse_norm",
        "hy_mag_mae_norm",
        "hy_mag_pearson",
        "hy_mag_r2_norm",
        "hy_mag_nrmse_norm",
        "hy_mag_ssim_norm",
    ]
    port_fieldnames = [
        "num_ports",
        "count",
        "labeled_count",
        "s_rmse_complex",
        "s_mae_db",
        "reciprocity_violation",
        "passivity_violation_rate",
        "freq_smooth_metric",
    ]
    family_port_fieldnames = [
        "dataset_family",
        "num_ports",
        "count",
        "labeled_count",
        "s_rmse_complex",
        "s_mae_db",
        "reciprocity_violation",
        "passivity_violation_rate",
        "freq_smooth_metric",
    ]
    _write_csv(sample_rows, metrics_dir / "sample_metrics.csv", fieldnames=sample_fieldnames)
    _write_csv(family_rows, metrics_dir / "family_metrics.csv", fieldnames=family_fieldnames)
    _write_csv(port_rows, metrics_dir / "metrics_by_ports.csv", fieldnames=port_fieldnames)
    _write_csv(family_port_rows, metrics_dir / "family_port_metrics.csv", fieldnames=family_port_fieldnames)

    overall = {
        "count": int(len(sample_rows)),
        "labeled_count": int(sum(1 for row in sample_rows if bool(row.get("has_field_label", False)))),
        "s_rmse_complex": _safe_mean(float(row["s_rmse_complex"]) for row in sample_rows),
        "s_mae_db": _safe_mean(float(row["s_mae_db"]) for row in sample_rows),
        "reciprocity_violation": _safe_mean(float(row["reciprocity_violation"]) for row in sample_rows),
        "passivity_violation_rate": _safe_mean(float(row["passivity_violation_rate"]) for row in sample_rows),
        "freq_smooth_metric": _safe_mean(float(row["freq_smooth_metric"]) for row in sample_rows),
        "field_rmse_4ch_norm": _safe_mean(float(row["field_rmse_4ch_norm"]) for row in sample_rows if "field_rmse_4ch_norm" in row),
        "field_mae_4ch_norm": _safe_mean(float(row["field_mae_4ch_norm"]) for row in sample_rows if "field_mae_4ch_norm" in row),
        "field_r2_4ch_norm": _safe_mean(float(row["field_r2_4ch_norm"]) for row in sample_rows if "field_r2_4ch_norm" in row),
        "ez_mag_rmse_norm": _safe_mean(float(row["ez_mag_rmse_norm"]) for row in sample_rows if "ez_mag_rmse_norm" in row),
        "ez_mag_pearson": _safe_mean(float(row["ez_mag_pearson"]) for row in sample_rows if "ez_mag_pearson" in row),
        "hy_mag_rmse_norm": _safe_mean(float(row["hy_mag_rmse_norm"]) for row in sample_rows if "hy_mag_rmse_norm" in row),
        "hy_mag_pearson": _safe_mean(float(row["hy_mag_pearson"]) for row in sample_rows if "hy_mag_pearson" in row),
    }

    summary = {
        "checkpoint": str(checkpoint_path),
        "split_manifest": str(args.split_manifest),
        "split": args.split,
        "family_filter": family_filters,
        "field_label_source": dataset.label_resolver.source_description(),
        "subset_summary": subset_summary,
        "manifest_resolved": manifest_payload.get("_resolved", {}),
        "overall_metrics": overall,
    }
    (reports_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Checkpoint Manifest Evaluation",
        "",
        f"- checkpoint: `{checkpoint_path.as_posix()}`",
        f"- split_manifest: `{args.split_manifest}`",
        f"- split: `{args.split}`",
        f"- family_filter: `{family_filters if family_filters else 'ALL'}`",
        f"- field_label_source: `{dataset.label_resolver.source_description()}`",
        f"- selected_samples: `{overall['count']}`",
        f"- labeled_samples: `{overall['labeled_count']}`",
        "",
        "## Overall",
        "",
        f"- s_rmse_complex: `{overall['s_rmse_complex']}`",
        f"- s_mae_db: `{overall['s_mae_db']}`",
        f"- reciprocity_violation: `{overall['reciprocity_violation']}`",
        f"- passivity_violation_rate: `{overall['passivity_violation_rate']}`",
        f"- freq_smooth_metric: `{overall['freq_smooth_metric']}`",
        f"- field_rmse_4ch_norm: `{overall['field_rmse_4ch_norm']}`",
        f"- field_r2_4ch_norm: `{overall['field_r2_4ch_norm']}`",
        f"- ez_mag_rmse_norm: `{overall['ez_mag_rmse_norm']}`",
        f"- ez_mag_pearson: `{overall['ez_mag_pearson']}`",
        "",
        "## Files",
        "",
        f"- sample_metrics: `{(metrics_dir / 'sample_metrics.csv').as_posix()}`",
        f"- family_metrics: `{(metrics_dir / 'family_metrics.csv').as_posix()}`",
        f"- metrics_by_ports: `{(metrics_dir / 'metrics_by_ports.csv').as_posix()}`",
        f"- family_port_metrics: `{(metrics_dir / 'family_port_metrics.csv').as_posix()}`",
    ]
    (reports_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"out_dir: {out_dir}")
    print(f"summary_md: {reports_dir / 'run_summary.md'}")


if __name__ == "__main__":
    main()
