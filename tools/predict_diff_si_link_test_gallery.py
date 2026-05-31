import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_field_validation as fieldval
import train_2d3d_hybrid as hybrid


def _build_model(
    dataset: hybrid.TUHH3DDataset,
    cfg: Dict[str, object],
    device: torch.device,
) -> hybrid.TwoDThreeDInverseModel:
    return hybrid.TwoDThreeDInverseModel(
        max_target_dim=dataset.max_target_dim,
        max_layers=max(dataset.max_layers + 8, 128),
        token_dim=int(cfg.get("token_dim", 96)),
        transformer_heads=int(cfg.get("transformer_heads", 4)),
        transformer_layers=int(cfg.get("transformer_layers", 4)),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        freq_embed_dim=int(cfg.get("freq_embed_dim", 64)),
        prior_width=int(cfg.get("prior_width", 48)),
        prior_modes=int(cfg.get("prior_modes", 16)),
        prior_cond_dim=int(cfg.get("prior_cond_dim", 7)),
        prior_output_activation=str(cfg.get("prior_output_activation", "identity")),
        dropout=float(cfg.get("dropout", 0.1)),
        layer_chunk_size=int(cfg.get("layer_chunk_size", 32)),
        prior_token_scale=float(cfg.get("prior_token_scale", 1.0)),
        prior_refine_scale=float(cfg.get("prior_refine_scale", 1.0)),
        prior_field_scale=float(cfg.get("prior_field_scale", 1.0)),
        field_gain_head=bool(cfg.get("field_gain_head", True)),
        field_gain_normalize_shape=bool(cfg.get("field_gain_normalize_shape", True)),
        field_gain_min=float(cfg.get("field_gain_min", 1.0e-4)),
        field_gain_max=float(cfg.get("field_gain_max", 10.0)),
        field_gain_init=float(cfg.get("field_gain_init", 0.1)),
        field_gain_shape_rms_floor=float(cfg.get("field_gain_shape_rms_floor", 0.05)),
        stage2_boundary_mode=str(cfg.get("stage2_boundary_mode", "hybrid")),
        stage2_boundary_default_ref_freq_hz=float(cfg.get("stage2_boundary_default_ref_freq_ghz", 10.0)) * 1.0e9,
        stage2_freq_propagation=bool(cfg.get("stage2_freq_propagation", False)),
        stage2_complex_calibration=bool(cfg.get("stage2_complex_calibration", False)),
        stage2_local_complex_calibration=bool(cfg.get("stage2_local_complex_calibration", False)),
        stage2_local_calibration_resolution=int(cfg.get("stage2_local_calibration_resolution", 16)),
        stage2_vi_boundary=bool(cfg.get("stage2_vi_boundary", False)),
        stage2_vi_residual_scale=float(cfg.get("stage2_vi_residual_scale", 0.25)),
        stage2_port_reference_impedance_ohm=float(cfg.get("stage2_port_reference_impedance_ohm", 50.0)),
        stage2_spatial_field_refine=bool(cfg.get("stage2_spatial_field_refine", False)),
        stage2_spatial_cross_attention=bool(cfg.get("stage2_spatial_cross_attention", False)),
        stage2_spatial_refine_resolution=int(cfg.get("stage2_spatial_refine_resolution", 16)),
        stage2_spatial_refine_dim=int(cfg.get("stage2_spatial_refine_dim", 64)),
        stage2_spatial_refine_heads=int(cfg.get("stage2_spatial_refine_heads", 4)),
        stage2_geometry_residual=bool(cfg.get("stage2_geometry_residual", False)),
        stage2_geometry_residual_token_dim=int(cfg.get("stage2_geometry_residual_token_dim", 16)),
        stage2_geometry_residual_scale=float(cfg.get("stage2_geometry_residual_scale", 1.0)),
        stage2_pec_projection=bool(cfg.get("stage2_pec_projection", False)),
        pec_projection_erode_px=int(cfg.get("pec_projection_erode_px", 1)),
        pec_projection_dilate_px=int(cfg.get("pec_projection_dilate_px", 0)),
        pec_projection_apply_e=bool(cfg.get("pec_projection_apply_e", True)),
        pec_projection_surface_e=bool(cfg.get("pec_projection_surface_e", True)),
        pec_projection_apply_h_core=bool(cfg.get("pec_projection_apply_h_core", True)),
        predict_s=hybrid.predicts_s_from_config(cfg),
    ).to(device)


class _ExpandedFieldViewPredictionDataset(Dataset):
    """Match the expanded split: unlabeled base samples plus every labeled field view."""

    def __init__(self, dataset: hybrid.TUHH3DDataset, subset_indices: List[int]):
        self.dataset = dataset
        self.items: List[Tuple[int, Optional[Dict[str, object]], bool]] = []
        self.num_unlabeled_base_items = 0
        self.num_labeled_base_samples = 0
        self.num_field_views = 0
        for raw_idx in subset_indices:
            base_idx = int(raw_idx)
            record = dataset.records[base_idx]
            entries = dataset._field_label_entries_for_record(record)  # type: ignore[attr-defined]
            if entries:
                self.num_labeled_base_samples += 1
                for entry in entries:
                    self.items.append((base_idx, entry, False))
                    self.num_field_views += 1
            else:
                self.items.append((base_idx, None, True))
                self.num_unlabeled_base_items += 1

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        base_idx, label_entry, force_no_field_label = self.items[idx]
        return self.dataset.get_item(
            base_idx,
            label_entry=label_entry,
            force_no_field_label=force_no_field_label,
            s_loss_weight=0.0,
        )

    def stats(self) -> Dict[str, object]:
        return {
            "mode": "expanded_field_view_manifest",
            "num_unlabeled_base_items": int(self.num_unlabeled_base_items),
            "num_labeled_base_samples": int(self.num_labeled_base_samples),
            "num_field_views": int(self.num_field_views),
            "num_total_items": int(len(self.items)),
        }


def _uses_expanded_field_view_manifest(payload: Dict[str, object], dataset_index: str) -> bool:
    split_unit = str(payload.get("split_unit", "")).lower()
    index_name = Path(dataset_index).stem.lower()
    experiment = str(payload.get("experiment_name", "")).lower()
    return (
        "field_label" in split_unit
        or "fieldlabels_expanded" in index_name
        or "fieldlabels_expanded" in experiment
    )


def _resolve_base_dataset_index(dataset_3d_dir: str) -> str:
    base_index = Path(dataset_3d_dir) / "index.pt"
    if base_index.exists():
        return str(base_index)
    return ""


def _load_index_records(index_path: Path) -> List[Dict[str, object]]:
    payload = torch.load(index_path, weights_only=False, map_location="cpu")
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"Unsupported dataset index: {index_path}")
    return [dict(record) for record in payload["records"] if isinstance(record, dict)]


def _resolve_expanded_manifest_indices(
    dataset: hybrid.TUHH3DDataset,
    manifest_payload: Dict[str, object],
    expanded_index_path: str,
) -> Tuple[List[int], List[int], List[int], Dict[str, object]]:
    index_path = Path(expanded_index_path)
    if not index_path.exists():
        raw_index = str(manifest_payload.get("dataset_index", ""))
        index_path = Path(raw_index)
    if not index_path.exists():
        raise FileNotFoundError(f"expanded dataset index not found: {expanded_index_path}")

    expanded_records = _load_index_records(index_path)
    expanded_to_base: Dict[int, int] = {}
    for record in expanded_records:
        sim_id = int(record["sim_id"])
        base_id = int(record.get("base_sim_id", record.get("source_sim_id", sim_id)))
        expanded_to_base[sim_id] = base_id

    base_to_idx: Dict[int, int] = {}
    for idx, record in enumerate(dataset.records):
        sim_id = int(record["sim_id"])
        source_sim_id = int(record.get("source_sim_id", sim_id))
        base_to_idx.setdefault(sim_id, idx)
        base_to_idx.setdefault(source_sim_id, idx)

    splits = manifest_payload.get("splits", {})
    if not isinstance(splits, dict):
        raise ValueError("split_manifest missing object field 'splits'")

    resolved: Dict[str, List[int]] = {}
    missing: Dict[str, List[int]] = {}
    for split_name in ("train", "val", "test"):
        raw_ids = splits.get(split_name, [])
        if not isinstance(raw_ids, list):
            raise ValueError(f"split_manifest splits.{split_name} must be a list")
        idx_list: List[int] = []
        missing_ids: List[int] = []
        seen: set[int] = set()
        for raw in raw_ids:
            expanded_id = int(raw)
            base_id = expanded_to_base.get(expanded_id, expanded_id)
            ds_idx = base_to_idx.get(base_id)
            if ds_idx is None:
                missing_ids.append(expanded_id)
                continue
            if ds_idx in seen:
                continue
            seen.add(ds_idx)
            idx_list.append(ds_idx)
        resolved[split_name] = idx_list
        missing[split_name] = missing_ids

    manifest_payload["_resolved"] = {
        "mode": "expanded_field_view_manifest",
        "num_train_base": len(resolved["train"]),
        "num_val_base": len(resolved["val"]),
        "num_test_base": len(resolved["test"]),
        "missing": missing,
    }
    return resolved["train"], resolved["val"], resolved["test"], manifest_payload


def _write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    keys: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _finite_float(value: object, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _rank(values: List[float], reverse: bool = False) -> Dict[int, float]:
    pairs = [(idx, val) for idx, val in enumerate(values) if math.isfinite(val)]
    pairs.sort(key=lambda x: x[1], reverse=reverse)
    denom = max(len(pairs) - 1, 1)
    return {idx: rank / denom for rank, (idx, _) in enumerate(pairs)}


def _add_candidate_scores(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    labeled = [row for row in rows if bool(row.get("has_field_label", False))]
    if not labeled:
        return []

    rmse_rank = _rank([_finite_float(row.get("field_rmse_4ch_norm")) for row in labeled], reverse=False)
    ssim_rank = _rank([_finite_float(row.get("field_ssim_4ch_norm")) for row in labeled], reverse=True)
    corr_rank = _rank([_finite_float(row.get("ez_mag_pearson")) for row in labeled], reverse=True)
    iou_rank = _rank([_finite_float(row.get("ez_hotspot_iou_top10")) for row in labeled], reverse=True)

    for idx, row in enumerate(labeled):
        ports = _finite_float(row.get("num_ports"), 0.0)
        layers = _finite_float(row.get("num_layers"), 0.0)
        # Lower is better. Keep representative 20-port, 28-36-layer samples near the top.
        typicality = abs(ports - 20.0) / 20.0 + abs(layers - 32.0) / 32.0
        metric_rank = (
            0.40 * rmse_rank.get(idx, 1.0)
            + 0.25 * ssim_rank.get(idx, 1.0)
            + 0.20 * corr_rank.get(idx, 1.0)
            + 0.15 * iou_rank.get(idx, 1.0)
        )
        row["visual_candidate_score"] = float(metric_rank + 0.35 * typicality)
        row["typicality_penalty"] = float(typicality)
    return sorted(labeled, key=lambda row: _finite_float(row.get("visual_candidate_score"), 999.0))


def _copy_figure_aliases(candidates: List[Dict[str, object]], out_dir: Path, top_k: int) -> None:
    alias_dir = out_dir / "figures_top_candidates"
    alias_dir.mkdir(parents=True, exist_ok=True)
    for rank, row in enumerate(candidates[:top_k], start=1):
        src = Path(str(row.get("figure", "")))
        if not src.exists():
            continue
        dst = alias_dir / (
            f"rank_{rank:02d}_sample_{int(row['sim_id']):06d}"
            f"_port_{int(row.get('label_excitation_port', 0)):03d}.png"
        )
        dst.write_bytes(src.read_bytes())
        row["top_candidate_figure"] = str(dst)


def main() -> None:
    parser = argparse.ArgumentParser("Predict all diff-si-link test field views and export a gallery.")
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "runs/hybrid_2d3d/v3_legacy10e_20260511/checkpoints/model_best_recon.pt"))
    parser.add_argument("--dataset_3d_dir", default=str(REPO_ROOT / "dataset_le32_diff_si_link"))
    parser.add_argument(
        "--dataset_3d_index",
        default=str(REPO_ROOT / "dataset_le32_diff_si_link/index_legacy_multiport_fieldlabels_expanded.pt"),
    )
    parser.add_argument(
        "--split_manifest",
        default=str(REPO_ROOT / "dataset_le32_diff_si_link/split_manifest_legacy_multiport_fieldlabels_expanded.json"),
    )
    parser.add_argument(
        "--field_label_registry",
        default=str(REPO_ROOT / "dataset_le32_diff_si_link/field_label_registry_ref10GHz_v3.json"),
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="")
    parser.add_argument("--max_figures", type=int, default=0, help="0 saves every labeled field-view figure.")
    parser.add_argument("--top_k", type=int, default=24)
    parser.add_argument("--out_dir", default="")
    parser.add_argument("--stage2_pec_projection", dest="stage2_pec_projection_override", action="store_true")
    parser.add_argument("--no_stage2_pec_projection", dest="stage2_pec_projection_override", action="store_false")
    parser.add_argument("--pec_projection_erode_px", type=int, default=-1)
    parser.add_argument("--pec_projection_dilate_px", type=int, default=-1)
    parser.add_argument("--pec_projection_apply_e", dest="pec_projection_apply_e_override", action="store_true")
    parser.add_argument("--no_pec_projection_apply_e", dest="pec_projection_apply_e_override", action="store_false")
    parser.add_argument("--pec_projection_surface_e", dest="pec_projection_surface_e_override", action="store_true")
    parser.add_argument("--no_pec_projection_surface_e", dest="pec_projection_surface_e_override", action="store_false")
    parser.add_argument("--pec_projection_apply_h_core", dest="pec_projection_apply_h_core_override", action="store_true")
    parser.add_argument("--no_pec_projection_apply_h_core", dest="pec_projection_apply_h_core_override", action="store_false")
    parser.set_defaults(
        stage2_pec_projection_override=None,
        pec_projection_apply_e_override=None,
        pec_projection_surface_e_override=None,
        pec_projection_apply_h_core_override=None,
    )
    args = parser.parse_args()

    hybrid.configure_known_warnings()
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hybrid.print_runtime_info(device)

    checkpoint_path = Path(args.checkpoint)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(ckpt_args, dict):
        ckpt_args = {}
    if args.stage2_pec_projection_override is not None:
        ckpt_args["stage2_pec_projection"] = bool(args.stage2_pec_projection_override)
    if int(args.pec_projection_erode_px) >= 0:
        ckpt_args["pec_projection_erode_px"] = int(args.pec_projection_erode_px)
    if int(args.pec_projection_dilate_px) >= 0:
        ckpt_args["pec_projection_dilate_px"] = int(args.pec_projection_dilate_px)
    if args.pec_projection_apply_e_override is not None:
        ckpt_args["pec_projection_apply_e"] = bool(args.pec_projection_apply_e_override)
    if args.pec_projection_surface_e_override is not None:
        ckpt_args["pec_projection_surface_e"] = bool(args.pec_projection_surface_e_override)
    if args.pec_projection_apply_h_core_override is not None:
        ckpt_args["pec_projection_apply_h_core"] = bool(args.pec_projection_apply_h_core_override)
    field_label_normalization = hybrid.field_label_normalization_from_config(ckpt_args, default="group")

    manifest_payload = hybrid.load_split_manifest(args.split_manifest)
    expanded_field_view_mode = _uses_expanded_field_view_manifest(manifest_payload, args.dataset_3d_index)
    dataset_index_for_loading = (
        _resolve_base_dataset_index(args.dataset_3d_dir)
        if expanded_field_view_mode
        else args.dataset_3d_index
    )
    dataset = hybrid.TUHH3DDataset(
        dataset_dir=args.dataset_3d_dir,
        field_label_dir="",
        dataset_index=dataset_index_for_loading,
        field_label_registry=args.field_label_registry,
        field_label_normalization=field_label_normalization,
    )
    hybrid.describe_dataset(dataset, field_label_dir="", field_label_registry=args.field_label_registry)
    if expanded_field_view_mode:
        train_idx, val_idx, test_idx, manifest_payload = _resolve_expanded_manifest_indices(
            dataset,
            manifest_payload,
            args.dataset_3d_index,
        )
    else:
        train_idx, val_idx, test_idx, manifest_payload = hybrid.resolve_explicit_split_indices(
            dataset,
            args.split_manifest,
        )
    split_map = {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
        "all": sorted(set(train_idx + val_idx + test_idx)),
    }
    chosen_indices = list(split_map[args.split])
    if not chosen_indices:
        raise RuntimeError(f"No records selected for split={args.split}")

    model = _build_model(dataset, ckpt_args, device)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(f"Unsupported checkpoint: {checkpoint_path}")
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / "runs/field_prediction_gallery" / f"diff_si_link_{args.split}_v3_legacy10e_{stamp}"
    figures_dir = out_dir / "figures_all_labeled"
    metrics_dir = out_dir / "metrics"
    reports_dir = out_dir / "reports"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    prediction_dataset: Dataset
    prediction_dataset_stats: Dict[str, object] = {
        "mode": "plain_subset",
        "num_total_items": len(chosen_indices),
    }
    if expanded_field_view_mode:
        expanded_prediction_dataset = _ExpandedFieldViewPredictionDataset(dataset, chosen_indices)
        prediction_dataset = expanded_prediction_dataset
        prediction_dataset_stats = expanded_prediction_dataset.stats()
    else:
        prediction_dataset = Subset(dataset, chosen_indices)
    if len(prediction_dataset) < 1:
        raise RuntimeError(f"No prediction records selected for split={args.split}")

    loader = DataLoader(
        prediction_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim),
    )

    sim_meta = {int(record["sim_id"]): record for record in dataset.records}
    rows: List[Dict[str, object]] = []
    figure_count = 0
    max_figures = int(args.max_figures)
    with torch.no_grad():
        for batch_no, raw_batch in enumerate(loader, start=1):
            batch = hybrid.move_batch_to_device(raw_batch, device)
            out = model(batch)
            for i in range(int(batch["images"].shape[0])):
                sim_id = int(batch["sim_ids"][i].item())
                meta = sim_meta.get(sim_id, {})
                row: Dict[str, object] = {
                    "sim_id": sim_id,
                    "source_sim_id": int(meta.get("source_sim_id", sim_id)),
                    "dataset_family": str(meta.get("dataset_family_normalized", meta.get("dataset_family", ""))),
                    "split": args.split,
                    "num_ports": int(batch["num_ports"][i].item()),
                    "num_layers": int(batch["num_layers"][i].item()),
                    "has_field_label": bool(batch["has_field_label"][i].item()),
                    "label_excitation_port": int(batch["label_excitation_ports"][i].item()),
                    "label_reference_freq_hz": float(batch["label_reference_freq_hz"][i].item()),
                    "record_file": str(meta.get("file", "")),
                    "checkpoint": str(checkpoint_path),
                }
                if "s_pred" in out:
                    row.update(
                        hybrid.compute_s_error_metrics(
                            s_pred=out["s_pred"][i : i + 1],
                            s_true=batch["targets"][i : i + 1],
                            target_mask=batch["target_mask"][i : i + 1],
                            freq_mask=batch["freq_mask"][i : i + 1],
                            num_ports=batch["num_ports"][i : i + 1],
                        )
                    )
                if row["has_field_label"]:
                    metrics = fieldval._compute_single_sample_field_metrics(
                        pred_field=out["field_pred"][i],
                        gt_field=batch["field_labels"][i],
                        layer_mask=batch["layer_mask"][i],
                        field_label_mask=batch["field_label_mask"][i],
                    )
                    row.update(metrics)
                    if max_figures <= 0 or figure_count < max_figures:
                        figure_path = figures_dir / (
                            f"sample_{sim_id:06d}_port_{int(row['label_excitation_port']):03d}.png"
                        )
                        fieldval._save_single_sample_figure(batch, out, i, metrics, save_path=figure_path, style="eval")
                        row["figure"] = str(figure_path)
                        figure_count += 1
                rows.append(row)
            if batch_no % 20 == 0:
                print(f"[gallery] processed batches={batch_no}, rows={len(rows)}, figures={figure_count}", flush=True)

    candidates = _add_candidate_scores(rows)
    _copy_figure_aliases(candidates, out_dir, top_k=int(args.top_k))
    _write_csv(rows, metrics_dir / "all_test_predictions.csv")
    _write_csv(candidates, metrics_dir / "candidate_rank.csv")
    (metrics_dir / "candidate_rank.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "checkpoint": str(checkpoint_path.resolve()),
        "dataset_3d_dir": str(Path(args.dataset_3d_dir).resolve()),
        "dataset_3d_index": str(Path(args.dataset_3d_index).resolve()),
        "dataset_index_loaded": str(Path(dataset_index_for_loading).resolve()) if dataset_index_for_loading else "",
        "split_manifest": str(Path(args.split_manifest).resolve()),
        "field_label_registry": str(Path(args.field_label_registry).resolve()),
        "split": args.split,
        "prediction_dataset": prediction_dataset_stats,
        "split_manifest_resolved": manifest_payload.get("_resolved", {}),
        "num_records": len(rows),
        "num_labeled_views": sum(1 for row in rows if bool(row.get("has_field_label", False))),
        "num_figures": figure_count,
        "top_k": int(args.top_k),
        "top_candidates": [
            {
                "rank": idx + 1,
                "sim_id": int(row["sim_id"]),
                "port": int(row.get("label_excitation_port", 0)),
                "num_ports": int(row.get("num_ports", 0)),
                "num_layers": int(row.get("num_layers", 0)),
                "score": _finite_float(row.get("visual_candidate_score")),
                "field_rmse_4ch_norm": _finite_float(row.get("field_rmse_4ch_norm")),
                "field_ssim_4ch_norm": _finite_float(row.get("field_ssim_4ch_norm")),
                "ez_mag_pearson": _finite_float(row.get("ez_mag_pearson")),
                "ez_hotspot_iou_top10": _finite_float(row.get("ez_hotspot_iou_top10")),
                "figure": str(row.get("top_candidate_figure", row.get("figure", ""))),
            }
            for idx, row in enumerate(candidates[: int(args.top_k)])
        ],
    }
    (reports_dir / "prediction_gallery_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Diff SI Link Test Prediction Gallery",
        "",
        f"- checkpoint: `{summary['checkpoint']}`",
        f"- split: `{args.split}`",
        f"- records: `{summary['num_records']}`",
        f"- labeled field views: `{summary['num_labeled_views']}`",
        f"- figures: `{summary['num_figures']}`",
        f"- prediction mode: `{prediction_dataset_stats.get('mode', '')}`",
        "",
        "## Top Candidates",
        "",
    ]
    for item in summary["top_candidates"][:10]:
        lines.append(
            f"- rank {item['rank']}: sample `{item['sim_id']:06d}`, port `{item['port']:03d}`, "
            f"{item['num_ports']} ports/{item['num_layers']} layers, "
            f"score `{item['score']:.4f}`, RMSE `{item['field_rmse_4ch_norm']:.4f}`, "
            f"SSIM `{item['field_ssim_4ch_norm']:.4f}`, EzCorr `{item['ez_mag_pearson']:.4f}`"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- all predictions: `{(metrics_dir / 'all_test_predictions.csv').as_posix()}`",
            f"- candidate rank: `{(metrics_dir / 'candidate_rank.csv').as_posix()}`",
            f"- all figures: `{figures_dir.as_posix()}`",
            f"- top figures: `{(out_dir / 'figures_top_candidates').as_posix()}`",
        ]
    )
    (reports_dir / "prediction_gallery_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"out_dir: {out_dir}")
    print(f"candidate_rank: {metrics_dir / 'candidate_rank.csv'}")
    print(f"summary: {reports_dir / 'prediction_gallery_summary.md'}")


if __name__ == "__main__":
    main()
