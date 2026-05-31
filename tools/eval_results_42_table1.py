import argparse
import csv
import datetime as _dt
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_field_validation import (
    _build_model,
    _compute_single_sample_field_metrics,
    _normalize_sample_field,
    _safe_pearson,
    _safe_ssim_stack,
    _topk_hotspot_iou,
)
from train_2d3d_hybrid import (
    FieldLabelViewDataset,
    HybridCollateFn,
    TUHH3DDataset,
    adapt_state_dict_for_excitation_channel,
    compute_s_error_metrics,
    configure_known_warnings,
    move_batch_to_device,
    physics_consistency_terms,
    resolve_explicit_split_indices,
)


MODEL_NAMES = ["geom_only", "s_only", "field_s_no_phys", "full_phys"]
FIELD_METRIC_COLUMNS = [
    "field_rmse_4ch",
    "field_mae_4ch",
    "ssim_4ch_mean",
    "pearson_absEz",
    "pearson_absHy",
    "hotspot_iou_top10",
    "conductor_spurious_intensity",
    "outside_port_brightening",
    "field_gradient_error",
]
S_METRIC_COLUMNS = ["s_complex_rmse", "s_db_mae"]
PHYS_METRIC_COLUMNS = ["reciprocity_violation", "passivity_violation_rate", "frequency_smoothness"]
MAIN_TABLE_METRICS = [
    ("Field RMSE ↓", "field_rmse_4ch", "field", "test_field", False),
    ("SSIM ↑", "ssim_4ch_mean", "field", "test_field", True),
    ("Hotspot IoU ↑", "hotspot_iou_top10", "field", "test_field", True),
    ("S RMSE ↓", "s_complex_rmse", "s", "test_s_all", False),
    ("Reciprocity violation ↓", "reciprocity_violation", "phys", "test_s_all", False),
    ("Passivity violation rate ↓", "passivity_violation_rate", "phys", "test_s_all", False),
]


class EvalLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")

    def log(self, message: str = "") -> None:
        text = str(message)
        stamp = _dt.datetime.now().isoformat(timespec="seconds")
        line = f"[{stamp}] {text}" if text else ""
        print(text, flush=True)
        self._handle.write(line + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def _repo_rel(path: object) -> str:
    try:
        p = Path(str(path)).resolve()
        return p.relative_to(REPO_ROOT).as_posix()
    except Exception:
        return Path(str(path)).as_posix()


def _json_scalar(value: str) -> Any:
    text = value.strip()
    if not text:
        return ""
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    if text.lower() in {"null", "none"}:
        return None
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    try:
        if any(ch in text for ch in [".", "e", "E"]):
            return float(text)
        return int(text)
    except Exception:
        return text


def _load_simple_yaml(path: Path) -> Dict[str, Any]:
    """Small fallback parser for simple key/value YAML configs when PyYAML is unavailable."""
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith("-"):
            # This fallback is intended for simple config files, not full snapshots.
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, value = line.strip().partition(":")
        if not sep:
            continue
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value.strip():
            parent[key] = _json_scalar(value)
        else:
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
    return root


def load_config(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    if p.suffix.lower() == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    if p.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore

            payload = yaml.safe_load(p.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except ModuleNotFoundError:
            return _load_simple_yaml(p)
    raise ValueError(f"Unsupported config format: {p.suffix}")


def deep_get(config: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    node: Any = config
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def first_config_value(config: Dict[str, Any], paths: Sequence[Sequence[str]], default: Any = None) -> Any:
    for path in paths:
        value = deep_get(config, path, None)
        if value not in (None, ""):
            return value
    return default


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str, logger: EvalLogger) -> torch.device:
    requested = str(device_arg or "cuda:0")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.log(f"[device] requested {requested}, but CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return ""


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return json.dumps(str(value))
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _to_yaml_lines(value: Any, indent: int = 0) -> List[str]:
    pad = " " * indent
    if isinstance(value, dict):
        lines: List[str] = []
        for key, child in value.items():
            if isinstance(child, (dict, list)):
                lines.append(f"{pad}{key}:")
                lines.extend(_to_yaml_lines(child, indent + 2))
            else:
                lines.append(f"{pad}{key}: {_yaml_scalar(child)}")
        return lines
    if isinstance(value, list):
        if not value:
            return [f"{pad}[]"]
        lines = []
        for child in value:
            if isinstance(child, (dict, list)):
                lines.append(f"{pad}-")
                lines.extend(_to_yaml_lines(child, indent + 2))
            else:
                lines.append(f"{pad}- {_yaml_scalar(child)}")
        return lines
    return [f"{pad}{_yaml_scalar(value)}"]


def write_yaml(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(_to_yaml_lines(payload)) + "\n", encoding="utf-8")


def _as_int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _field_entries_10ghz(dataset: TUHH3DDataset, record: Dict[str, Any], tol_ghz: float = 1.0e-6) -> List[Dict[str, Any]]:
    entries = dataset._field_label_entries_for_record(record)  # type: ignore[attr-defined]
    out = []
    for entry in entries:
        try:
            ref_ghz = float(entry.get("reference_freq_ghz") or 0.0)
        except Exception:
            ref_ghz = 0.0
        if ref_ghz <= 0.0:
            try:
                ref_ghz = float(entry.get("reference_freq_hz") or 0.0) / 1.0e9
            except Exception:
                ref_ghz = 0.0
        if abs(ref_ghz - 10.0) <= tol_ghz and Path(str(entry.get("label_path", ""))).exists():
            out.append(entry)
    return out


def _has_sparams(record: Dict[str, Any]) -> bool:
    return _as_int(record.get("num_ports")) > 0 and _as_int(record.get("num_freqs")) > 0 and Path(
        str(record.get("file_path", ""))
    ).exists()


def _record_meta(dataset: TUHH3DDataset, ds_idx: int) -> Dict[str, Any]:
    record = dataset.records[int(ds_idx)]
    sim_id = int(record["sim_id"])
    source_sim_id = int(record.get("source_sim_id", sim_id))
    return {
        "sample_id": sim_id,
        "sim_id": sim_id,
        "board_id": source_sim_id,
        "source_sim_id": source_sim_id,
        "structure_type": str(record.get("dataset_family_normalized", record.get("dataset_family", ""))),
        "dataset_family": str(record.get("dataset_family", "")),
        "n_layers": _as_int(record.get("num_layers")),
        "num_ports": _as_int(record.get("num_ports")),
        "num_freqs": _as_int(record.get("num_freqs")),
        "file_path": _repo_rel(record.get("file_path", "")),
    }


def audit_test_subsets(
    dataset: TUHH3DDataset,
    split_manifest: str,
    out_dir: Path,
    logger: EvalLogger,
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    _, _, test_idx, manifest_payload = resolve_explicit_split_indices(dataset, split_manifest)
    test_s_all: List[int] = []
    test_field: List[int] = []
    manifest_s_rows: List[Dict[str, Any]] = []
    manifest_field_rows: List[Dict[str, Any]] = []
    label_entry_total = 0

    for ds_idx in test_idx:
        record = dataset.records[int(ds_idx)]
        entries10 = _field_entries_10ghz(dataset, record)
        has_field = bool(entries10)
        has_s = _has_sparams(record)
        meta = _record_meta(dataset, int(ds_idx))
        base_row = {
            **meta,
            "has_field_10ghz": bool(has_field),
            "has_sparams": bool(has_s),
            "split": "test",
            "field_label_entry_count_10ghz": int(len(entries10)),
            "label_excitation_ports": ";".join(str(e.get("label_excitation_port", "")) for e in entries10),
        }
        if has_s:
            test_s_all.append(int(ds_idx))
            manifest_s_rows.append(base_row)
        if has_field:
            test_field.append(int(ds_idx))
            manifest_field_rows.append(base_row)
            label_entry_total += len(entries10)

    manifest_dir = out_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_fields = [
        "sample_id",
        "board_id",
        "has_field_10ghz",
        "has_sparams",
        "split",
        "structure_type",
        "n_layers",
        "num_ports",
        "num_freqs",
        "field_label_entry_count_10ghz",
        "label_excitation_ports",
        "file_path",
    ]
    for path, rows in [
        (manifest_dir / "test_s_all_ids.csv", manifest_s_rows),
        (manifest_dir / "test_field_ids.csv", manifest_field_rows),
    ]:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=manifest_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    audit = {
        "split_manifest": _repo_rel(split_manifest),
        "manifest_resolved": manifest_payload.get("_resolved", {}),
        "n_s": len(test_s_all),
        "n_field": len(test_field),
        "n_field_views": int(label_entry_total),
        "test_s_all_family_counts": dict(sorted(Counter(row["structure_type"] for row in manifest_s_rows).items())),
        "test_field_family_counts": dict(sorted(Counter(row["structure_type"] for row in manifest_field_rows).items())),
        "test_s_all_port_counts": {str(k): v for k, v in sorted(Counter(row["num_ports"] for row in manifest_s_rows).items())},
        "test_field_port_counts": {str(k): v for k, v in sorted(Counter(row["num_ports"] for row in manifest_field_rows).items())},
    }
    logger.log(f"[audit] n_s={audit['n_s']} n_field={audit['n_field']} n_field_views={audit['n_field_views']}")
    logger.log(f"[audit] wrote {manifest_dir / 'test_s_all_ids.csv'}")
    logger.log(f"[audit] wrote {manifest_dir / 'test_field_ids.csv'}")
    return test_s_all, test_field, audit


def resolve_checkpoint_path(value: str) -> Path:
    p = Path(value)
    if p.is_file():
        return p
    if p.is_dir():
        candidates = [
            p / "checkpoints" / "model_best.pt",
            p / "model_best.pt",
            p / "checkpoints" / "model_best_recon.pt",
            p / "checkpoints" / "model_last.pt",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Checkpoint path not found or no standard checkpoint in run dir: {value}")


def _checkpoint_args(ckpt_obj: Any) -> Dict[str, Any]:
    if isinstance(ckpt_obj, dict):
        args = ckpt_obj.get("args", {})
        if isinstance(args, dict):
            return args
    return {}


def load_model_for_checkpoint(
    checkpoint_path: Path,
    dataset: TUHH3DDataset,
    device: torch.device,
    logger: EvalLogger,
) -> Tuple[torch.nn.Module, Dict[str, Any], Dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = _checkpoint_args(ckpt)
    state = ckpt.get("model", {}) if isinstance(ckpt, dict) else {}
    if isinstance(state, dict) and any(str(k).startswith("s_decoder.") for k in state.keys()):
        # Several historical runs predate persisting args.predict_s, but their state_dict
        # clearly contains the S decoder. Reconstruct that head for evaluation.
        ckpt_args = dict(ckpt_args)
        ckpt_args["predict_s"] = True
    ckpt_s_dim = 0
    if isinstance(state, dict) and torch.is_tensor(state.get("s_decoder.2.bias")):
        ckpt_s_dim = int(state["s_decoder.2.bias"].numel())
    model_dataset = SimpleNamespace(
        max_target_dim=max(int(dataset.max_target_dim), ckpt_s_dim),
        max_layers=int(dataset.max_layers),
    )
    model = _build_model(model_dataset, ckpt_args).to(device)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(f"Unsupported checkpoint format: {checkpoint_path}")
    model_sd = model.state_dict()
    incoming = adapt_state_dict_for_excitation_channel(model_sd, ckpt["model"])
    loadable: Dict[str, torch.Tensor] = {}
    skipped_shape: List[str] = []
    unexpected: List[str] = []
    for key, value in incoming.items():
        if key not in model_sd:
            unexpected.append(str(key))
            continue
        if not torch.is_tensor(value):
            skipped_shape.append(str(key))
            continue
        if tuple(model_sd[key].shape) != tuple(value.shape):
            skipped_shape.append(f"{key}: ckpt={tuple(value.shape)} model={tuple(model_sd[key].shape)}")
            continue
        loadable[key] = value.to(dtype=model_sd[key].dtype)
    merged = dict(model_sd)
    merged.update(loadable)
    load_stats = model.load_state_dict(merged, strict=False)
    missing = list(getattr(load_stats, "missing_keys", [])) + [f"skipped:{x}" for x in skipped_shape]
    logger.log(
        f"[checkpoint] loaded {checkpoint_path} strict=False missing={len(missing)} unexpected={len(unexpected)} "
        f"epoch={ckpt.get('epoch', 'na') if isinstance(ckpt, dict) else 'na'}"
    )
    model.eval()
    info = {
        "checkpoint": _repo_rel(checkpoint_path),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)) if isinstance(ckpt, dict) and str(ckpt.get("epoch", "")).lstrip("-").isdigit() else ckpt.get("epoch", None) if isinstance(ckpt, dict) else None,
        "best_metric": ckpt_args.get("best_metric", ""),
        "standard_selection_rule": "direct file if a .pt path is provided; run directory resolves to checkpoints/model_best.pt",
        "load_missing_count": len(missing),
        "load_unexpected_count": len(unexpected),
        "load_skipped_shape_count": len(skipped_shape),
        "model_max_target_dim": int(model_dataset.max_target_dim),
        "load_missing_keys_head": missing[:20],
        "load_unexpected_keys_head": unexpected[:20],
        "load_skipped_shape_head": skipped_shape[:20],
    }
    return model, ckpt_args, info


def _finite_or_nan(value: Any) -> float:
    try:
        x = float(value)
    except Exception:
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()


def _channel_valid(field_label_mask: torch.Tensor) -> torch.Tensor:
    return field_label_mask.squeeze(-1).squeeze(-1) > 0.5


def _field_intensity(field_norm: torch.Tensor) -> torch.Tensor:
    # field_norm: [L, 4, H, W]
    ez = torch.sqrt(field_norm[:, 0].pow(2) + field_norm[:, 1].pow(2) + 1.0e-8)
    hy = torch.sqrt(field_norm[:, 2].pow(2) + field_norm[:, 3].pow(2) + 1.0e-8)
    intensity = 0.5 * (ez + hy)
    return intensity / intensity.amax().clamp_min(1.0e-8)


def _mean_on_mask(values: torch.Tensor, mask: torch.Tensor) -> float:
    if values.numel() == 0 or not bool(mask.any().item()):
        return float("nan")
    return float(values[mask].mean().item())


def _field_gradient_error(pred_norm: torch.Tensor, gt_norm: torch.Tensor, valid_layers: torch.Tensor) -> float:
    if pred_norm.numel() == 0 or not bool(valid_layers.any().item()):
        return float("nan")
    pred = pred_norm[valid_layers]
    gt = gt_norm[valid_layers]
    terms = []
    if pred.shape[-1] > 1:
        terms.append(torch.abs((pred[..., :, 1:] - pred[..., :, :-1]) - (gt[..., :, 1:] - gt[..., :, :-1])).mean())
    if pred.shape[-2] > 1:
        terms.append(torch.abs((pred[..., 1:, :] - pred[..., :-1, :]) - (gt[..., 1:, :] - gt[..., :-1, :])).mean())
    if pred.shape[0] > 1:
        terms.append(torch.abs((pred[1:] - pred[:-1]) - (gt[1:] - gt[:-1])).mean())
    if not terms:
        return float("nan")
    return float(torch.stack(terms).mean().item())


def compute_field_metrics_for_sample(
    batch: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    sample_idx: int,
) -> Dict[str, float]:
    pred_field = out["field_pred"][sample_idx]
    gt_field = batch["field_labels"][sample_idx]
    layer_mask = batch["layer_mask"][sample_idx]
    field_label_mask = batch["field_label_mask"][sample_idx]
    base = _compute_single_sample_field_metrics(pred_field, gt_field, layer_mask, field_label_mask)

    pred_norm = _normalize_sample_field(pred_field, layer_mask)
    gt_norm = _normalize_sample_field(gt_field, layer_mask)
    channel_valid = _channel_valid(field_label_mask)
    valid_layers = layer_mask.bool() & channel_valid.any(dim=1)
    images = batch["images"][sample_idx]
    geometry = images[:, 0] > 0.5
    port = (images[:, 1] > 0.5) | (images[:, 2] > 0.5)
    layer_spatial = valid_layers[:, None, None]
    conductor_mask = geometry & (~port) & layer_spatial
    outside_port_mask = (~port) & layer_spatial

    pred_intensity = _field_intensity(pred_norm)
    gt_intensity = _field_intensity(gt_norm)
    conductor_spurious = _mean_on_mask(pred_intensity, conductor_mask)
    outside_excess = torch.relu(pred_intensity - gt_intensity)
    outside_port_brightening = _mean_on_mask(outside_excess, outside_port_mask)
    grad_error = _field_gradient_error(pred_norm, gt_norm, valid_layers)

    # Explicit top-10% hotspot IoU on |Ez|, matching the Results 4.2 README definition.
    hotspot_iou = float("nan")
    ez_layers = valid_layers & channel_valid[:, 0] & channel_valid[:, 1]
    if bool(ez_layers.any().item()):
        pred_ez = torch.sqrt(pred_norm[ez_layers, 0].pow(2) + pred_norm[ez_layers, 1].pow(2) + 1.0e-8)
        gt_ez = torch.sqrt(gt_norm[ez_layers, 0].pow(2) + gt_norm[ez_layers, 1].pow(2) + 1.0e-8)
        pred_ez = pred_ez / pred_ez.amax().clamp_min(1.0e-8)
        gt_ez = gt_ez / gt_ez.amax().clamp_min(1.0e-8)
        hotspot_iou = _topk_hotspot_iou(_to_numpy(pred_ez), _to_numpy(gt_ez), q=0.9)

    # Four-channel SSIM is already computed by project code. Keep requested paper names here.
    metrics = {
        "field_rmse_4ch": _finite_or_nan(base.get("field_rmse_4ch_norm")),
        "field_mae_4ch": _finite_or_nan(base.get("field_mae_4ch_norm")),
        "ssim_4ch_mean": _finite_or_nan(base.get("field_ssim_4ch_norm")),
        "pearson_absEz": _finite_or_nan(base.get("ez_mag_pearson")),
        "pearson_absHy": _finite_or_nan(base.get("hy_mag_pearson")),
        "hotspot_iou_top10": _finite_or_nan(hotspot_iou),
        "conductor_spurious_intensity": _finite_or_nan(conductor_spurious),
        "outside_port_brightening": _finite_or_nan(outside_port_brightening),
        "field_gradient_error": _finite_or_nan(grad_error),
    }
    return metrics


def compute_s_metrics_for_sample(
    batch: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    sample_idx: int,
) -> Dict[str, float]:
    if "s_pred" not in out:
        return {"s_complex_rmse": float("nan"), "s_db_mae": float("nan")}
    metrics = compute_s_error_metrics(
        s_pred=out["s_pred"][sample_idx : sample_idx + 1],
        s_true=batch["targets"][sample_idx : sample_idx + 1],
        target_mask=batch["target_mask"][sample_idx : sample_idx + 1],
        freq_mask=batch["freq_mask"][sample_idx : sample_idx + 1],
        num_ports=batch["num_ports"][sample_idx : sample_idx + 1],
    )
    return {
        "s_complex_rmse": _finite_or_nan(metrics.get("s_rmse_complex")),
        "s_db_mae": _finite_or_nan(metrics.get("s_mae_db")),
    }


def compute_phys_metrics_for_sample(
    batch: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    sample_idx: int,
    physics_freq_stride: int,
) -> Dict[str, float]:
    if "s_pred" not in out:
        return {k: float("nan") for k in PHYS_METRIC_COLUMNS}
    _, _, _, metrics = physics_consistency_terms(
        s_pred=out["s_pred"][sample_idx : sample_idx + 1],
        freq_mask=batch["freq_mask"][sample_idx : sample_idx + 1],
        num_ports=batch["num_ports"][sample_idx : sample_idx + 1],
        freq_stride=physics_freq_stride,
    )
    return {
        "reciprocity_violation": _finite_or_nan(metrics.get("reciprocity_violation")),
        "passivity_violation_rate": _finite_or_nan(metrics.get("passivity_violation_rate")),
        "frequency_smoothness": _finite_or_nan(metrics.get("freq_smooth_metric")),
    }


def _sample_meta_from_batch(
    batch: Dict[str, torch.Tensor],
    sample_idx: int,
    sim_meta: Dict[int, Dict[str, Any]],
    subset: str,
) -> Dict[str, Any]:
    sim_id = int(batch["sim_ids"][sample_idx].item())
    meta = sim_meta.get(sim_id, {})
    board_id = int(meta.get("source_sim_id", sim_id))
    row = {
        "sample_id": sim_id,
        "sim_id": sim_id,
        "board_id": board_id,
        "structure_type": str(meta.get("dataset_family_normalized", meta.get("dataset_family", ""))),
        "num_ports": int(batch["num_ports"][sample_idx].item()),
        "n_layers": int(batch["num_layers"][sample_idx].item()),
        "split_subset": subset,
    }
    if "label_excitation_ports" in batch:
        row["label_excitation_port"] = int(batch["label_excitation_ports"][sample_idx].item())
    if "label_reference_freq_hz" in batch:
        row["label_reference_freq_hz"] = float(batch["label_reference_freq_hz"][sample_idx].item())
    return row


def _valid_freq_len(batch: Dict[str, torch.Tensor], sample_idx: int) -> int:
    return int((batch["freq_mask"][sample_idx] > 0.5).sum().item())


def _need_s_dim(num_ports: int) -> int:
    return 2 * int(num_ports) * int(num_ports)


def save_raw_prediction(
    raw_dir: Path,
    model_name: str,
    subset: str,
    batch: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    sample_idx: int,
    view_counter: int,
) -> None:
    sim_id = int(batch["sim_ids"][sample_idx].item())
    num_ports = int(batch["num_ports"][sample_idx].item())
    num_layers = int(batch["num_layers"][sample_idx].item())
    freq_len = _valid_freq_len(batch, sample_idx)
    need = _need_s_dim(num_ports)
    label_port = int(batch["label_excitation_ports"][sample_idx].item()) if "label_excitation_ports" in batch else 0
    save_dir = raw_dir / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    save_name = f"{subset}_sample_{sim_id}_view_{view_counter:05d}_port_{label_port:03d}.npz"
    path = save_dir / save_name

    payload: Dict[str, Any] = {
        "sample_id": np.array(sim_id, dtype=np.int64),
        "label_excitation_port": np.array(label_port, dtype=np.int64),
        "num_ports": np.array(num_ports, dtype=np.int64),
        "num_layers": np.array(num_layers, dtype=np.int64),
        "freqs": _to_numpy(batch["freqs"][sample_idx, :freq_len]),
        "reference_s": _to_numpy(batch["targets"][sample_idx, :freq_len, :need]),
        "target_mask": _to_numpy(batch["target_mask"][sample_idx, :freq_len, :need]),
        "layer_mask": _to_numpy(batch["layer_mask"][sample_idx, :num_layers]),
        "images": _to_numpy(batch["images"][sample_idx, :num_layers]),
        "conductor_mask": _to_numpy(batch["images"][sample_idx, :num_layers, 0] > 0.5),
        "port_mask": _to_numpy((batch["images"][sample_idx, :num_layers, 1] > 0.5) | (batch["images"][sample_idx, :num_layers, 2] > 0.5)),
        "per_port_masks": _to_numpy(batch["per_port_masks"][sample_idx, :num_ports]),
        "per_port_valid_mask": _to_numpy(batch["per_port_valid_mask"][sample_idx, :num_ports]),
        "metadata_json": np.array(
            json.dumps(
                {
                    "model_name": model_name,
                    "subset": subset,
                    "raw_file_schema": "field_pred/reference_field are [L,4,H,W]; S arrays are interleaved Re/Im flat vectors.",
                },
                ensure_ascii=False,
            )
        ),
    }
    if "field_pred" in out:
        payload["pred_field"] = _to_numpy(out["field_pred"][sample_idx, :num_layers])
    if "field_shape_pred" in out:
        payload["pred_field_shape"] = _to_numpy(out["field_shape_pred"][sample_idx, :num_layers])
    if bool(batch["has_field_label"][sample_idx].item()):
        payload["reference_field"] = _to_numpy(batch["field_labels"][sample_idx, :num_layers])
        payload["field_label_mask"] = _to_numpy(batch["field_label_mask"][sample_idx, :num_layers])
    if "s_pred" in out:
        payload["pred_s"] = _to_numpy(out["s_pred"][sample_idx, :freq_len, :need])
    np.savez_compressed(path, **payload)


def _row_has_nan(row: Dict[str, Any], metric_cols: Sequence[str]) -> bool:
    for col in metric_cols:
        value = row.get(col)
        try:
            if not math.isfinite(float(value)):
                return True
        except Exception:
            return True
    return False


@torch.no_grad()
def run_model_inference(
    model_name: str,
    model: torch.nn.Module,
    ckpt_args: Dict[str, Any],
    s_loader: DataLoader,
    field_loader: DataLoader,
    device: torch.device,
    sim_meta: Dict[int, Dict[str, Any]],
    raw_root: Path,
    save_raw: bool,
    logger: EvalLogger,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    field_rows: List[Dict[str, Any]] = []
    s_rows: List[Dict[str, Any]] = []
    phys_rows: List[Dict[str, Any]] = []
    counters: Counter[str] = Counter()
    physics_freq_stride = int(ckpt_args.get("physics_freq_stride", 8))
    view_counter = 0

    logger.log(f"[infer:{model_name}] test_s_all batches={len(s_loader)}")
    for raw_batch in s_loader:
        batch = move_batch_to_device(raw_batch, device)
        out = model(batch)
        bsz = int(batch["images"].shape[0])
        if "s_pred" not in out:
            counters["empty_s_pred_batches"] += 1
        for i in range(bsz):
            meta = _sample_meta_from_batch(batch, i, sim_meta, "test_s_all")
            s_metric = compute_s_metrics_for_sample(batch, out, i)
            phys_metric = compute_phys_metrics_for_sample(batch, out, i, physics_freq_stride)
            s_row = {"model_name": model_name, **meta, **s_metric}
            phys_row = {"model_name": model_name, **meta, **phys_metric}
            s_rows.append(s_row)
            phys_rows.append(phys_row)
            if _row_has_nan(s_row, S_METRIC_COLUMNS):
                counters["nan_s_metric_rows"] += 1
            if _row_has_nan(phys_row, PHYS_METRIC_COLUMNS):
                counters["nan_phys_metric_rows"] += 1
            if save_raw:
                save_raw_prediction(raw_root, model_name, "test_s_all", batch, out, i, view_counter)
                view_counter += 1

    logger.log(f"[infer:{model_name}] test_field batches={len(field_loader)}")
    for raw_batch in field_loader:
        batch = move_batch_to_device(raw_batch, device)
        out = model(batch)
        bsz = int(batch["images"].shape[0])
        for i in range(bsz):
            meta = _sample_meta_from_batch(batch, i, sim_meta, "test_field")
            if not bool(batch["has_field_label"][i].item()):
                counters["field_rows_without_label"] += 1
                continue
            if "field_pred" not in out:
                counters["empty_field_pred_rows"] += 1
                continue
            field_metric = compute_field_metrics_for_sample(batch, out, i)
            row = {"model_name": model_name, **meta, **field_metric}
            field_rows.append(row)
            if _row_has_nan(row, FIELD_METRIC_COLUMNS):
                counters["nan_field_metric_rows"] += 1
            if save_raw:
                save_raw_prediction(raw_root, model_name, "test_field", batch, out, i, view_counter)
                view_counter += 1

    return field_rows, s_rows, phys_rows, dict(counters)


def write_csv_rows(path: Path, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        for row in rows:
            for key in row.keys():
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _metric_values(rows: List[Dict[str, Any]], metric: str) -> np.ndarray:
    vals = []
    for row in rows:
        try:
            value = float(row.get(metric, float("nan")))
        except Exception:
            value = float("nan")
        if np.isfinite(value):
            vals.append(value)
    return np.asarray(vals, dtype=np.float64)


def _cluster_bootstrap_mean(
    rows: List[Dict[str, Any]],
    metric: str,
    seed: int,
    iters: int,
    prefer_board: bool = True,
) -> Tuple[float, float, float, str, int]:
    rng = np.random.default_rng(seed)
    values = _metric_values(rows, metric)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan"), "none", 0
    if prefer_board and rows and "board_id" in rows[0]:
        groups: Dict[Any, List[float]] = defaultdict(list)
        for row in rows:
            try:
                value = float(row.get(metric, float("nan")))
            except Exception:
                value = float("nan")
            if np.isfinite(value):
                groups[row.get("board_id", row.get("sample_id"))].append(value)
        group_keys = [key for key, vals in groups.items() if vals]
        if group_keys:
            boot = []
            for _ in range(int(iters)):
                sampled = rng.choice(group_keys, size=len(group_keys), replace=True)
                sample_vals = []
                for key in sampled:
                    sample_vals.extend(groups[key])
                boot.append(float(np.mean(sample_vals)) if sample_vals else float("nan"))
            boot_arr = np.asarray([x for x in boot if np.isfinite(x)], dtype=np.float64)
            if boot_arr.size:
                return (
                    float(np.percentile(boot_arr, 2.5)),
                    float(np.percentile(boot_arr, 97.5)),
                    float(np.std(boot_arr, ddof=1)) if boot_arr.size > 1 else 0.0,
                    "board",
                    len(group_keys),
                )
    boot = []
    for _ in range(int(iters)):
        sampled = rng.choice(values, size=values.size, replace=True)
        boot.append(float(np.mean(sampled)))
    boot_arr = np.asarray(boot, dtype=np.float64)
    return (
        float(np.percentile(boot_arr, 2.5)),
        float(np.percentile(boot_arr, 97.5)),
        float(np.std(boot_arr, ddof=1)) if boot_arr.size > 1 else 0.0,
        "sample",
        int(values.size),
    )


def summarize_metrics(
    field_rows: List[Dict[str, Any]],
    s_rows: List[Dict[str, Any]],
    phys_rows: List[Dict[str, Any]],
    bootstrap_iters: int,
    seed: int,
) -> List[Dict[str, Any]]:
    pools = [
        ("field", "test_field", field_rows, FIELD_METRIC_COLUMNS),
        ("s", "test_s_all", s_rows, S_METRIC_COLUMNS),
        ("phys", "test_s_all", phys_rows, PHYS_METRIC_COLUMNS),
    ]
    out: List[Dict[str, Any]] = []
    for metric_group, subset, rows, metrics in pools:
        by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_model[str(row.get("model_name", ""))].append(row)
        for model_name in MODEL_NAMES:
            model_rows = by_model.get(model_name, [])
            for metric in metrics:
                values = _metric_values(model_rows, metric)
                ci_low, ci_high, boot_std, boot_unit, n_units = _cluster_bootstrap_mean(
                    model_rows,
                    metric,
                    seed=seed + 7919 * (MODEL_NAMES.index(model_name) + 1) + 101 * len(out),
                    iters=bootstrap_iters,
                    prefer_board=True,
                )
                out.append(
                    {
                        "model_name": model_name,
                        "metric_group": metric_group,
                        "split_subset": subset,
                        "metric_name": metric,
                        "mean": float(np.mean(values)) if values.size else float("nan"),
                        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0 if values.size == 1 else float("nan"),
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "bootstrap_std": boot_std,
                        "n": int(values.size),
                        "n_resampling_units": int(n_units),
                        "bootstrap_unit": boot_unit,
                        "bootstrap_iters": int(bootstrap_iters),
                    }
                )
    return out


def _format_metric(mean: float, lo: float, hi: float, n: int, higher_is_better: bool = False) -> str:
    if not np.isfinite(mean):
        return "NA"
    return f"{mean:.4g} [{lo:.4g}, {hi:.4g}] n={n}"


def build_main_table(summary_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lookup = {
        (row["model_name"], row["metric_group"], row["metric_name"]): row
        for row in summary_rows
    }
    main: List[Dict[str, Any]] = []
    for model_name in MODEL_NAMES:
        row: Dict[str, Any] = {"Model": model_name}
        for label, metric, group, _subset, higher in MAIN_TABLE_METRICS:
            item = lookup.get((model_name, group, metric))
            if item is None:
                row[label] = "NA"
            else:
                row[label] = _format_metric(
                    float(item.get("mean", float("nan"))),
                    float(item.get("ci95_low", float("nan"))),
                    float(item.get("ci95_high", float("nan"))),
                    int(item.get("n", 0)),
                    higher_is_better=higher,
                )
        main.append(row)
    return main


def build_main_values_table(summary_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lookup = {
        (row["model_name"], row["metric_group"], row["metric_name"]): row
        for row in summary_rows
    }
    rows: List[Dict[str, Any]] = []
    for model_name in MODEL_NAMES:
        base = {"Model": model_name}
        for label, metric, group, _subset, _higher in MAIN_TABLE_METRICS:
            item = lookup.get((model_name, group, metric), {})
            safe_label = label.replace(" ↓", "").replace(" ↑", "")
            base[f"{safe_label}_mean"] = item.get("mean", float("nan"))
            base[f"{safe_label}_ci95_low"] = item.get("ci95_low", float("nan"))
            base[f"{safe_label}_ci95_high"] = item.get("ci95_high", float("nan"))
            base[f"{safe_label}_std"] = item.get("std", float("nan"))
            base[f"{safe_label}_n"] = item.get("n", 0)
        rows.append(base)
    return rows


def write_xlsx_outputs(
    metrics_dir: Path,
    source_dir: Path,
    main_table: List[Dict[str, Any]],
    main_values: List[Dict[str, Any]],
    summary_rows: List[Dict[str, Any]],
    field_rows: List[Dict[str, Any]],
    s_rows: List[Dict[str, Any]],
    phys_rows: List[Dict[str, Any]],
    n_values: Dict[str, Any],
) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    full_stats_df = pd.DataFrame(summary_rows)
    with pd.ExcelWriter(metrics_dir / "summary_table1_pretty.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(main_table).to_excel(writer, sheet_name="main_table", index=False)
        full_stats_df.to_excel(writer, sheet_name="full_stats", index=False)
    with pd.ExcelWriter(source_dir / "Table1_source_data.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(main_values).to_excel(writer, sheet_name="main_table_values", index=False)
        pd.DataFrame(field_rows).to_excel(writer, sheet_name="field_metrics_per_sample", index=False)
        pd.DataFrame(s_rows).to_excel(writer, sheet_name="s_metrics_per_sample", index=False)
        pd.DataFrame(phys_rows).to_excel(writer, sheet_name="phys_metrics_per_sample", index=False)
        full_stats_df.to_excel(writer, sheet_name="bootstrap_summary", index=False)
        pd.DataFrame([n_values]).to_excel(writer, sheet_name="n_values", index=False)


def write_readme(path: Path) -> None:
    lines = [
        "# Results 4.2 Table 1 Evaluation",
        "",
        "## How To Run",
        "",
        "```powershell",
        ".\\.venv311\\Scripts\\python.exe .\\tools\\eval_results_42_table1.py `",
        "  --config results_4_2\\logs\\config_snapshot.yaml `",
        "  --ckpt-geom-only runs\\hybrid_2d3d\\<geom_run>\\checkpoints\\model_best.pt `",
        "  --ckpt-s-only runs\\hybrid_2d3d\\<s_run>\\checkpoints\\model_best.pt `",
        "  --ckpt-field-s-no-phys runs\\hybrid_2d3d\\<field_s_run>\\checkpoints\\model_best.pt `",
        "  --ckpt-full-phys runs\\hybrid_2d3d\\<full_phys_run>\\checkpoints\\model_best.pt `",
        "  --output-dir results_4_2 `",
        "  --device cuda:0 `",
        "  --batch-size 1 `",
        "  --num-workers 0 `",
        "  --bootstrap-iters 2000 `",
        "  --seed 2026",
        "```",
        "",
        "If a checkpoint argument points to a run directory rather than a `.pt` file, the script uses `checkpoints/model_best.pt`, matching the training code's validation-best checkpoint convention.",
        "",
        "## Reused Modules",
        "",
        "- Dataset, split resolution and dataloader: `TUHH3DDataset`, `FieldLabelViewDataset`, `HybridCollateFn`, `resolve_explicit_split_indices` from `train_2d3d_hybrid.py`.",
        "- Model loading: `_build_model` from `run_field_validation.py` plus `adapt_state_dict_for_excitation_channel`.",
        "- Existing metrics: `compute_s_error_metrics`, `physics_consistency_terms`, and `_compute_single_sample_field_metrics`.",
        "",
        "## New Logic In This Script",
        "",
        "- Results 4.2 manifest export with `sample_id`, `board_id`, field/S availability and structure metadata.",
        "- Raw prediction export for each model under `raw_predictions/<model_name>/`.",
        "- Additional per-sample field diagnostics: conductor spurious intensity, outside-port brightening and field gradient error.",
        "- Board-level bootstrap aggregation and Excel source-data export.",
        "",
        "## Metric Definitions",
        "",
        "- `field_rmse_4ch`: project normalized four-channel reduced-field RMSE over layers/channels with 10 GHz labels.",
        "- `field_mae_4ch`: project normalized four-channel MAE over the same valid field region.",
        "- `ssim_4ch_mean`: mean SSIM over valid four-channel reduced-field maps.",
        "- `pearson_absEz`: Pearson correlation between normalized predicted and reference `|Ez|` maps.",
        "- `pearson_absHy`: Pearson correlation between normalized predicted and reference `|Hy|` maps.",
        "- `hotspot_iou_top10`: extract normalized `|Ez|` from prediction and reference, threshold each at its own top 10% pixels, then compute intersection-over-union.",
        "- `conductor_spurious_intensity`: mean normalized predicted field intensity inside geometry/conductor pixels excluding port and excitation masks.",
        "- `outside_port_brightening`: mean positive excess `max(predicted_intensity - reference_intensity, 0)` outside port/excitation pixels.",
        "- `field_gradient_error`: mean absolute error of x/y/layer finite differences on normalized four-channel fields.",
        "- `s_complex_rmse`: project complex S-parameter RMSE from interleaved Re/Im targets.",
        "- `s_db_mae`: MAE in dB magnitude over valid S entries.",
        "- `reciprocity_violation`: mean absolute deviation between predicted S and its transpose.",
        "- `passivity_violation_rate`: fraction of sampled frequencies with maximum singular value above `1 + 1e-3`.",
        "- `frequency_smoothness`: mean absolute second finite difference along frequency for predicted S.",
        "",
        "## Aggregation",
        "",
        "Table 1 uses `test_field` for field metrics and `test_s_all` for S/physics metrics. For each model and metric, the script reports mean, sample std, 95% bootstrap CI and exact row n. Bootstrap is cluster resampling by `board_id` when available; this project uses `source_sim_id` as `board_id`. If no board IDs are present, the script falls back to sample-level resampling and records that in the logs/source data.",
        "",
        "## Outputs",
        "",
        "- `manifests/test_field_ids.csv`, `manifests/test_s_all_ids.csv`: frozen test subsets shared by all four models.",
        "- `raw_predictions/<model_name>/*.npz`: raw predictions and references. Main fields are `pred_field`, `reference_field`, `pred_s`, `reference_s`, `images`, `conductor_mask`, `port_mask`, `per_port_masks`.",
        "- `metrics/per_sample_field_metrics.csv`: field metrics on `test_field` field views.",
        "- `metrics/per_sample_s_metrics.csv`: S metrics on `test_s_all`.",
        "- `metrics/per_sample_phys_metrics.csv`: physical-compliance metrics on `test_s_all`.",
        "- `metrics/summary_table1.csv`: paper-facing main table with mean and 95% CI.",
        "- `metrics/summary_table1_pretty.xlsx`: `main_table` and `full_stats` sheets.",
        "- `source_data/Table1_source_data.xlsx`: source data sheets for Table 1.",
        "- `logs/config_snapshot.yaml`, `logs/eval_log.txt`: reproducibility, exact n, checkpoint and anomaly logs.",
        "",
        "## Known Caveats",
        "",
        "The script does not train or modify models. It assumes the provided checkpoints are compatible with the current `train_2d3d_hybrid.py` model definition. If a legacy checkpoint has incompatible heads, load warnings are written to `eval_log.txt` and incompatible tensors remain initialized by the current model.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Results 4.2 Table 1 across selected checkpoint variants.")
    parser.add_argument("--config", type=str, default="", help="Optional JSON/YAML config with dataset paths.")
    parser.add_argument("--ckpt-geom-only", type=str, default="")
    parser.add_argument("--ckpt-s-only", type=str, default="")
    parser.add_argument("--ckpt-field-s-no-phys", type=str, default="")
    parser.add_argument("--ckpt-full-phys", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="results_4_2")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--bootstrap-iters", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dataset-3d-dir", type=str, default="")
    parser.add_argument("--dataset-3d-index", type=str, default="")
    parser.add_argument("--split-manifest", type=str, default="")
    parser.add_argument("--field-label-registry", type=str, default="")
    parser.add_argument("--field-label-dir", type=str, default="")
    parser.add_argument("--no-save-raw-predictions", action="store_true")
    parser.add_argument("--max-s-samples", type=int, default=0, help="Debug only: limit evaluated S samples after full manifest export.")
    parser.add_argument(
        "--max-field-views",
        type=int,
        default=0,
        help="Debug only: limit evaluated 10 GHz field views after full manifest export.",
    )
    return parser


def main() -> None:
    global MODEL_NAMES
    parser = build_arg_parser()
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    metrics_dir = output_dir / "metrics"
    logs_dir = output_dir / "logs"
    source_dir = output_dir / "source_data"
    raw_root = output_dir / "raw_predictions"
    for directory in (metrics_dir, logs_dir, source_dir, raw_root, output_dir / "manifests"):
        directory.mkdir(parents=True, exist_ok=True)

    logger = EvalLogger(logs_dir / "eval_log.txt")
    start_time = time.time()
    try:
        configure_known_warnings()
        set_seed(int(args.seed))
        config = load_config(args.config)
        device = resolve_device(args.device, logger)

        dataset_3d_dir = args.dataset_3d_dir or first_config_value(
            config,
            [["dataset_3d_dir"], ["primary_dataset", "dataset_3d_dir"]],
            "dataset_le32",
        )
        dataset_3d_index = args.dataset_3d_index or first_config_value(
            config,
            [["dataset_3d_index"], ["primary_dataset", "dataset_3d_index"]],
            "dataset_le32/index.pt",
        )
        split_manifest = args.split_manifest or first_config_value(
            config,
            [["split_manifest"], ["primary_dataset", "split_manifest"]],
            "dataset_le32/split_manifest.json",
        )
        field_label_registry = args.field_label_registry or first_config_value(
            config,
            [["field_label_registry"], ["primary_dataset", "field_label_registry"]],
            "dataset_le32/field_label_registry_ref10GHz_v3.json",
        )
        field_label_dir = args.field_label_dir or first_config_value(
            config,
            [["field_label_dir"], ["primary_dataset", "field_label_dir"]],
            "",
        )
        ckpt_values = {
            "geom_only": args.ckpt_geom_only or first_config_value(config, [["checkpoints", "geom_only"]], ""),
            "s_only": args.ckpt_s_only or first_config_value(config, [["checkpoints", "s_only"]], ""),
            "field_s_no_phys": args.ckpt_field_s_no_phys
            or first_config_value(config, [["checkpoints", "field_s_no_phys"]], ""),
            "full_phys": args.ckpt_full_phys or first_config_value(config, [["checkpoints", "full_phys"]], ""),
        }
        selected_model_names = [name for name in MODEL_NAMES if ckpt_values.get(name)]
        if not selected_model_names:
            raise ValueError("No checkpoint arguments/config entries were provided.")
        skipped_model_names = [name for name in MODEL_NAMES if name not in selected_model_names]
        MODEL_NAMES = selected_model_names
        ckpt_paths = {name: resolve_checkpoint_path(str(ckpt_values[name])) for name in MODEL_NAMES}

        logger.log("Results 4.2 Table 1 evaluation started")
        logger.log(f"repo_root={REPO_ROOT}")
        logger.log(f"git_commit={git_commit_hash()}")
        logger.log(f"python={sys.version.replace(os.linesep, ' ')}")
        logger.log(f"torch={torch.__version__} cuda_build={torch.version.cuda} cuda_available={torch.cuda.is_available()}")
        logger.log(f"device={device}")
        logger.log(f"args={json.dumps(vars(args), ensure_ascii=False, sort_keys=True)}")
        logger.log(f"dataset_3d_dir={dataset_3d_dir}")
        logger.log(f"dataset_3d_index={dataset_3d_index}")
        logger.log(f"split_manifest={split_manifest}")
        logger.log(f"field_label_registry={field_label_registry}")
        if skipped_model_names:
            logger.log(f"skipped_models_without_checkpoints={','.join(skipped_model_names)}")
        for model_name, ckpt_path in ckpt_paths.items():
            logger.log(f"checkpoint[{model_name}]={ckpt_path}")

        dataset = TUHH3DDataset(
            dataset_dir=str(dataset_3d_dir),
            field_label_dir=str(field_label_dir or ""),
            dataset_index=str(dataset_3d_index),
            field_label_registry=str(field_label_registry or ""),
        )
        test_s_all_idx, test_field_idx, audit = audit_test_subsets(dataset, str(split_manifest), output_dir, logger)
        eval_s_idx = list(test_s_all_idx)
        if int(args.max_s_samples) > 0:
            eval_s_idx = eval_s_idx[: int(args.max_s_samples)]
            logger.log(f"[debug] limiting evaluated test_s_all samples to {len(eval_s_idx)}; manifests remain full.")
        sim_meta = {int(record["sim_id"]): record for record in dataset.records}
        collate = HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
        loader_kwargs = {
            "batch_size": int(args.batch_size),
            "shuffle": False,
            "num_workers": int(args.num_workers),
            "pin_memory": bool(device.type == "cuda"),
            "collate_fn": collate,
        }
        s_loader = DataLoader(Subset(dataset, eval_s_idx), **loader_kwargs)
        field_view_dataset = FieldLabelViewDataset(
            dataset,
            test_field_idx,
            field_view_s_loss_weight=1.0,
            include_base_items=False,
        )
        field_eval_dataset: Any = field_view_dataset
        if int(args.max_field_views) > 0:
            max_views = min(int(args.max_field_views), len(field_view_dataset))
            field_eval_dataset = Subset(field_view_dataset, list(range(max_views)))
            logger.log(f"[debug] limiting evaluated test_field views to {max_views}; manifests remain full.")
        field_loader = DataLoader(field_eval_dataset, **loader_kwargs)
        logger.log(f"field_view_dataset_stats={json.dumps(field_view_dataset.sampling_stats(), ensure_ascii=False)}")

        all_field_rows: List[Dict[str, Any]] = []
        all_s_rows: List[Dict[str, Any]] = []
        all_phys_rows: List[Dict[str, Any]] = []
        checkpoint_infos: Dict[str, Any] = {}
        anomaly_summary: Dict[str, Any] = {}

        for model_name in MODEL_NAMES:
            model, ckpt_args, info = load_model_for_checkpoint(ckpt_paths[model_name], dataset, device, logger)
            checkpoint_infos[model_name] = info
            field_rows, s_rows, phys_rows, counters = run_model_inference(
                model_name=model_name,
                model=model,
                ckpt_args=ckpt_args,
                s_loader=s_loader,
                field_loader=field_loader,
                device=device,
                sim_meta=sim_meta,
                raw_root=raw_root,
                save_raw=not bool(args.no_save_raw_predictions),
                logger=logger,
            )
            all_field_rows.extend(field_rows)
            all_s_rows.extend(s_rows)
            all_phys_rows.extend(phys_rows)
            anomaly_summary[model_name] = counters
            logger.log(
                f"[done:{model_name}] field_rows={len(field_rows)} s_rows={len(s_rows)} "
                f"phys_rows={len(phys_rows)} anomalies={json.dumps(counters, ensure_ascii=False)}"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        field_fields = [
            "model_name",
            "sample_id",
            "board_id",
            "structure_type",
            "num_ports",
            "n_layers",
            "label_excitation_port",
            "label_reference_freq_hz",
            "split_subset",
            *FIELD_METRIC_COLUMNS,
        ]
        s_fields = [
            "model_name",
            "sample_id",
            "board_id",
            "structure_type",
            "num_ports",
            "n_layers",
            "split_subset",
            *S_METRIC_COLUMNS,
        ]
        phys_fields = [
            "model_name",
            "sample_id",
            "board_id",
            "structure_type",
            "num_ports",
            "n_layers",
            "split_subset",
            *PHYS_METRIC_COLUMNS,
        ]
        write_csv_rows(metrics_dir / "per_sample_field_metrics.csv", all_field_rows, field_fields)
        write_csv_rows(metrics_dir / "per_sample_s_metrics.csv", all_s_rows, s_fields)
        write_csv_rows(metrics_dir / "per_sample_phys_metrics.csv", all_phys_rows, phys_fields)

        summary_rows = summarize_metrics(
            all_field_rows,
            all_s_rows,
            all_phys_rows,
            bootstrap_iters=int(args.bootstrap_iters),
            seed=int(args.seed),
        )
        main_table = build_main_table(summary_rows)
        main_values = build_main_values_table(summary_rows)
        write_csv_rows(metrics_dir / "bootstrap_summary.csv", summary_rows)
        write_csv_rows(metrics_dir / "summary_table1.csv", main_table)

        n_values = {
            "n_field_base_samples": int(audit["n_field"]),
            "n_field_views": int(audit["n_field_views"]),
            "n_s_all_samples": int(audit["n_s"]),
            "field_rows_per_model": int(len(all_field_rows) / max(1, len(MODEL_NAMES))),
            "s_rows_per_model": int(len(all_s_rows) / max(1, len(MODEL_NAMES))),
            "phys_rows_per_model": int(len(all_phys_rows) / max(1, len(MODEL_NAMES))),
            "bootstrap_iters": int(args.bootstrap_iters),
            "bootstrap_unit": "board if board_id/source_sim_id is available; otherwise sample",
            "seed": int(args.seed),
        }
        write_xlsx_outputs(
            metrics_dir,
            source_dir,
            main_table,
            main_values,
            summary_rows,
            all_field_rows,
            all_s_rows,
            all_phys_rows,
            n_values,
        )

        snapshot = {
            "created_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "script": _repo_rel(__file__),
            "git_commit": git_commit_hash(),
            "python": sys.version.replace(os.linesep, " "),
            "torch": str(torch.__version__),
            "torch_cuda_build": str(torch.version.cuda),
            "cuda_available": bool(torch.cuda.is_available()),
            "device": str(device),
            "args": vars(args),
            "dataset": {
                "dataset_3d_dir": _repo_rel(dataset_3d_dir),
                "dataset_3d_index": _repo_rel(dataset_3d_index),
                "split_manifest": _repo_rel(split_manifest),
                "field_label_registry": _repo_rel(field_label_registry) if field_label_registry else "",
                "field_label_dir": _repo_rel(field_label_dir) if field_label_dir else "",
                "num_samples": int(len(dataset)),
                "max_layers": int(dataset.max_layers),
                "max_target_dim": int(dataset.max_target_dim),
                "max_freq_len": int(dataset.max_freq_len),
            },
            "test_subsets": audit,
            "checkpoints": checkpoint_infos,
            "anomalies": anomaly_summary,
            "outputs": {
                "test_field_manifest": _repo_rel(output_dir / "manifests" / "test_field_ids.csv"),
                "test_s_all_manifest": _repo_rel(output_dir / "manifests" / "test_s_all_ids.csv"),
                "per_sample_field_metrics": _repo_rel(metrics_dir / "per_sample_field_metrics.csv"),
                "per_sample_s_metrics": _repo_rel(metrics_dir / "per_sample_s_metrics.csv"),
                "per_sample_phys_metrics": _repo_rel(metrics_dir / "per_sample_phys_metrics.csv"),
                "summary_table1_csv": _repo_rel(metrics_dir / "summary_table1.csv"),
                "summary_table1_pretty_xlsx": _repo_rel(metrics_dir / "summary_table1_pretty.xlsx"),
                "table1_source_data_xlsx": _repo_rel(source_dir / "Table1_source_data.xlsx"),
                "raw_predictions": _repo_rel(raw_root),
            },
            "n_values": n_values,
        }
        write_yaml(logs_dir / "config_snapshot.yaml", snapshot)
        write_readme(output_dir / "README_table1.md")

        logger.log("[outputs]")
        for key, value in snapshot["outputs"].items():
            logger.log(f"  {key}: {value}")
        logger.log(f"[n_values] {json.dumps(n_values, ensure_ascii=False)}")
        logger.log(f"Finished in {time.time() - start_time:.1f}s")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
