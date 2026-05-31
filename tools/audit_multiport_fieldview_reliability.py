from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch


def _load_index(path: Path) -> Dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"Unsupported index format: {path}")
    return payload


def _record_id(record: Dict[str, Any]) -> int:
    return int(record.get("source_sim_id", record.get("sim_id")))


def _record_map(dataset_root: Path) -> Dict[int, Dict[str, Any]]:
    payload = _load_index(dataset_root / "index.pt")
    out: Dict[int, Dict[str, Any]] = {}
    for record in payload["records"]:
        if isinstance(record, dict):
            out[_record_id(record)] = dict(record)
    return out


def _resolve_sample_path(dataset_root: Path, record: Dict[str, Any]) -> Path:
    file_path = record.get("file_path")
    if file_path:
        path = Path(str(file_path))
        if path.exists():
            return path
    rel = Path(str(record["file"]))
    path = rel if rel.is_absolute() else dataset_root / rel
    if path.exists():
        return path
    raise FileNotFoundError(path)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _binary_iou(a: torch.Tensor, b: torch.Tensor, threshold: float = 0.5) -> float:
    aa = a > threshold
    bb = b > threshold
    union = torch.logical_or(aa, bb).sum().item()
    if union <= 0:
        return 1.0
    inter = torch.logical_and(aa, bb).sum().item()
    return float(inter / union)


def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _percentile(values: Iterable[float], q: float) -> float:
    vals = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not vals:
        return float("nan")
    pos = (len(vals) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def _signal_layers(layer_sequence: List[str]) -> List[int]:
    return [idx for idx, name in enumerate(layer_sequence) if str(name).upper().startswith("S")]


def _expected_signal_layer(sample: Dict[str, Any], excitation_port: int) -> Optional[int]:
    layer_sequence = [str(x) for x in sample.get("layer_sequence", [])]
    signal_layers = _signal_layers(layer_sequence)
    if not signal_layers:
        return None
    signal_indices = sample.get("per_port_signal_indices")
    if signal_indices is None or not hasattr(signal_indices, "numel"):
        return None
    port_idx = int(excitation_port) - 1
    if port_idx < 0 or port_idx >= int(signal_indices.numel()):
        return None
    signal_ordinal = int(signal_indices.reshape(-1)[port_idx].item())
    if signal_ordinal <= 0 or signal_ordinal > len(signal_layers):
        return None
    return int(signal_layers[signal_ordinal - 1])


def audit_geometry(
    multi_root: Path,
    routefix_root: Path,
    out_dir: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    multi_records = _record_map(multi_root)
    routefix_records = _record_map(routefix_root)
    common_ids = sorted(set(multi_records) & set(routefix_records))

    rows: List[Dict[str, Any]] = []
    mode_counter: Counter[str] = Counter()
    routefix_mode_counter: Counter[str] = Counter()
    missing: List[int] = []

    for sid in common_ids:
        try:
            multi_sample = torch.load(
                _resolve_sample_path(multi_root, multi_records[sid]),
                map_location="cpu",
                weights_only=False,
            )
            routefix_sample = torch.load(
                _resolve_sample_path(routefix_root, routefix_records[sid]),
                map_location="cpu",
                weights_only=False,
            )
        except Exception:
            missing.append(sid)
            continue

        multi_meta = multi_sample.get("conversion_metadata", {})
        routefix_meta = routefix_sample.get("conversion_metadata", {})
        multi_mode = str(multi_meta.get("geometry_route_mode", multi_records[sid].get("geometry_route_mode", "")))
        routefix_mode = str(routefix_meta.get("geometry_route_mode", routefix_records[sid].get("geometry_route_mode", "")))
        mode_counter[multi_mode] += 1
        routefix_mode_counter[routefix_mode] += 1

        row: Dict[str, Any] = {
            "source_sim_id": sid,
            "num_layers_multi": int(multi_sample.get("num_layers", 0)),
            "num_layers_routefix": int(routefix_sample.get("num_layers", 0)),
            "num_ports_multi": int(multi_sample.get("num_ports", 0)),
            "num_ports_routefix": int(routefix_sample.get("num_ports", 0)),
            "multi_geometry_route_mode": multi_mode,
            "routefix_geometry_route_mode": routefix_mode,
            "multi_pixel_scale_mode": str(multi_meta.get("pixel_scale_mode", multi_records[sid].get("pixel_scale_mode", ""))),
            "routefix_pixel_scale_mode": str(
                routefix_meta.get("pixel_scale_mode", routefix_records[sid].get("pixel_scale_mode", ""))
            ),
            "layer_sequence_match": list(multi_sample.get("layer_sequence", []))
            == list(routefix_sample.get("layer_sequence", [])),
            "image_shape_match": tuple(multi_sample["images"].shape) == tuple(routefix_sample["images"].shape),
        }

        if row["image_shape_match"]:
            diff = (multi_sample["images"].float() - routefix_sample["images"].float()).abs()
            row["image_abs_mean"] = float(diff.mean().item())
            row["image_abs_max"] = float(diff.max().item())
            row["geometry_ch_iou"] = _binary_iou(multi_sample["images"][:, 0], routefix_sample["images"][:, 0])
            row["port_mask_iou"] = _binary_iou(multi_sample["images"][:, 1], routefix_sample["images"][:, 1])
            row["source_mask_iou"] = _binary_iou(multi_sample["images"][:, 2], routefix_sample["images"][:, 2])
        else:
            row["image_abs_mean"] = float("nan")
            row["image_abs_max"] = float("nan")
            row["geometry_ch_iou"] = float("nan")
            row["port_mask_iou"] = float("nan")
            row["source_mask_iou"] = float("nan")

        for key in ("per_port_signal_indices", "per_port_xy_px", "per_port_masks"):
            a = multi_sample.get(key)
            b = routefix_sample.get(key)
            shape_match = hasattr(a, "shape") and hasattr(b, "shape") and tuple(a.shape) == tuple(b.shape)
            row[f"{key}_shape_match"] = bool(shape_match)
            if shape_match:
                delta = (a.float() - b.float()).abs()
                row[f"{key}_diff_mean"] = float(delta.mean().item())
                row[f"{key}_diff_max"] = float(delta.max().item())
                if key == "per_port_masks":
                    row[f"{key}_iou"] = _binary_iou(a, b)
            else:
                row[f"{key}_diff_mean"] = float("nan")
                row[f"{key}_diff_max"] = float("nan")
                if key == "per_port_masks":
                    row[f"{key}_iou"] = float("nan")
        rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "geometry_compare_multiport_vs_routefix.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "multi_dataset": str(multi_root),
        "routefix_dataset": str(routefix_root),
        "common_records": len(common_ids),
        "geometry_compare_rows": len(rows),
        "missing_or_failed_samples": missing[:50],
        "missing_or_failed_count": len(missing),
        "multi_geometry_mode_counts": dict(mode_counter),
        "routefix_geometry_mode_counts": dict(routefix_mode_counter),
        "image_abs_mean_mean": _mean(row["image_abs_mean"] for row in rows),
        "image_abs_mean_p50": _percentile((row["image_abs_mean"] for row in rows), 0.5),
        "image_abs_mean_p95": _percentile((row["image_abs_mean"] for row in rows), 0.95),
        "geometry_ch_iou_mean": _mean(row["geometry_ch_iou"] for row in rows),
        "port_mask_iou_mean": _mean(row["port_mask_iou"] for row in rows),
        "source_mask_iou_mean": _mean(row["source_mask_iou"] for row in rows),
        "per_port_xy_diff_mean": _mean(row["per_port_xy_px_diff_mean"] for row in rows),
        "per_port_xy_diff_p95": _percentile((row["per_port_xy_px_diff_mean"] for row in rows), 0.95),
        "per_port_masks_iou_mean": _mean(row["per_port_masks_iou"] for row in rows),
    }
    return summary, rows


def audit_labels(
    multi_root: Path,
    registry_path: Path,
    out_dir: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    records = _record_map(multi_root)
    payload = _load_json(registry_path)
    entries = payload.get("entries", [])
    if not isinstance(entries, list):
        raise ValueError(f"Registry has no entries list: {registry_path}")

    rows: List[Dict[str, Any]] = []
    counters: Counter[str] = Counter()
    ports_by_sample: Dict[int, set] = defaultdict(set)
    energy_share_values: List[float] = []
    exact_hits = 0
    within1_hits = 0
    valid_energy_rows = 0

    sample_cache: Dict[int, Dict[str, Any]] = {}

    for entry in entries:
        if not isinstance(entry, dict):
            counters["bad_entry_type"] += 1
            continue
        sid = int(entry.get("source_sim_id", entry.get("base_sim_id", entry.get("sim_id"))))
        port = int(entry.get("label_excitation_port", 0))
        label_path = Path(str(entry.get("label_path", "")))
        if not label_path.exists():
            counters["missing_label_file"] += 1
            rows.append({"source_sim_id": sid, "port": port, "status": "missing_label_file", "label_path": str(label_path)})
            continue
        if sid not in records:
            counters["sample_not_in_index"] += 1
            rows.append({"source_sim_id": sid, "port": port, "status": "sample_not_in_index", "label_path": str(label_path)})
            continue
        if sid not in sample_cache:
            sample_cache[sid] = torch.load(_resolve_sample_path(multi_root, records[sid]), map_location="cpu", weights_only=False)
        sample = sample_cache[sid]
        num_ports = int(sample.get("num_ports", 0))
        num_layers = int(sample.get("num_layers", 0))
        if port <= 0 or port > num_ports:
            counters["port_out_of_range"] += 1

        ports_by_sample[sid].add(port)
        label = torch.load(label_path, map_location="cpu", weights_only=False)
        if not isinstance(label, dict) or "field_3d" not in label:
            counters["bad_label_format"] += 1
            rows.append({"source_sim_id": sid, "port": port, "status": "bad_label_format", "label_path": str(label_path)})
            continue
        field = label["field_3d"].float()
        if not torch.isfinite(field).all():
            counters["nonfinite_field"] += 1
        if float(field.abs().max().item()) <= 0.0:
            counters["zero_field"] += 1
        meta_port = int(label.get("label_excitation_port", -1))
        meta_sid = int(label.get("source_sim_id", label.get("sim_id", -1)))
        if meta_port != port:
            counters["label_port_mismatch"] += 1
        if meta_sid != sid:
            counters["label_source_sim_id_mismatch"] += 1
        if int(field.shape[0]) != num_layers:
            counters["label_layer_shape_mismatch"] += 1
        if int(field.shape[1]) != 4:
            counters["label_channel_shape_mismatch"] += 1

        expected_layer = _expected_signal_layer(sample, port)
        energy = field.pow(2).sum(dim=(1, 2, 3))
        total_energy = float(energy.sum().item())
        top_layer = int(torch.argmax(energy).item()) if energy.numel() else -1
        expected_share = float("nan")
        layer_error = None
        if expected_layer is not None and total_energy > 0.0:
            valid_energy_rows += 1
            expected_share = float(energy[expected_layer].item() / total_energy)
            energy_share_values.append(expected_share)
            layer_error = abs(top_layer - expected_layer)
            if layer_error == 0:
                exact_hits += 1
            if layer_error <= 1:
                within1_hits += 1

        rows.append(
            {
                "source_sim_id": sid,
                "port": port,
                "status": "ok",
                "label_path": str(label_path),
                "num_ports": num_ports,
                "num_layers": num_layers,
                "field_shape": "x".join(str(x) for x in field.shape),
                "meta_port": meta_port,
                "meta_source_sim_id": meta_sid,
                "expected_signal_layer_0based": expected_layer if expected_layer is not None else "",
                "top_energy_layer_0based": top_layer,
                "top_vs_expected_abs_error": layer_error if layer_error is not None else "",
                "expected_layer_energy_share": expected_share,
                "field_abs_max": float(field.abs().max().item()),
            }
        )

    duplicate_count = 0
    seen: set = set()
    for row in rows:
        key = (row.get("source_sim_id"), row.get("port"))
        if key in seen:
            duplicate_count += 1
        seen.add(key)
    counters["duplicate_sample_port_rows"] = duplicate_count

    csv_path = out_dir / "field_label_registry_audit.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    port_counts = [len(v) for v in ports_by_sample.values()]
    summary = {
        "registry_path": str(registry_path),
        "registry_entries": len(entries),
        "labeled_base_samples": len(ports_by_sample),
        "label_issue_counts": dict(counters),
        "ports_per_labeled_sample_min": min(port_counts) if port_counts else 0,
        "ports_per_labeled_sample_max": max(port_counts) if port_counts else 0,
        "ports_per_labeled_sample_mean": _mean(port_counts),
        "energy_alignment_rows": valid_energy_rows,
        "top_layer_exact_rate": float(exact_hits / valid_energy_rows) if valid_energy_rows else float("nan"),
        "top_layer_within1_rate": float(within1_hits / valid_energy_rows) if valid_energy_rows else float("nan"),
        "expected_layer_energy_share_mean": _mean(energy_share_values),
        "expected_layer_energy_share_p10": _percentile(energy_share_values, 0.1),
        "expected_layer_energy_share_p50": _percentile(energy_share_values, 0.5),
    }
    return summary, rows


def write_report(out_dir: Path, geometry_summary: Dict[str, Any], label_summary: Dict[str, Any]) -> None:
    verdict = []
    multi_modes = geometry_summary.get("multi_geometry_mode_counts", {})
    routefix_modes = geometry_summary.get("routefix_geometry_mode_counts", {})
    if multi_modes and "cst_anchor_layer_specific_routes" not in multi_modes:
        verdict.append(
            "The multiport dataset field labels are usable, but its geometry tensors are not routefix/CST-aligned."
        )
    if routefix_modes and "cst_anchor_layer_specific_routes" in routefix_modes:
        verdict.append("The routefix reference dataset uses CST layer-specific routes.")
    if label_summary.get("label_issue_counts", {}):
        severe = {
            key: value
            for key, value in label_summary["label_issue_counts"].items()
            if key
            not in {
                "duplicate_sample_port_rows",
            }
            and int(value) > 0
        }
        if severe:
            verdict.append(f"Label registry has issues: {severe}")
        else:
            verdict.append("No severe label registry/file consistency issues were found.")

    md = [
        "# Multiport field-view reliability audit",
        "",
        "## Verdict",
        "",
        *[f"- {line}" for line in verdict],
        "",
        "## Geometry Summary",
        "",
        "```json",
        json.dumps(geometry_summary, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Label Summary",
        "",
        "```json",
        json.dumps(label_summary, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Generated Files",
        "",
        "- `geometry_compare_multiport_vs_routefix.csv`",
        "- `field_label_registry_audit.csv`",
        "- `audit_summary.json`",
    ]
    (out_dir / "audit_report.md").write_text("\n".join(md), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit multiport field-view labels and routefix geometry consistency.")
    parser.add_argument("--multiport-dataset", type=Path, default=Path("dataset_le32_diff_si_link"))
    parser.add_argument("--routefix-dataset", type=Path, default=Path("dataset_le32_diff_si_link_port1_routefix"))
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("dataset_le32_diff_si_link/field_label_registry_ref10GHz_v3.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results_data_audit/multiport_fieldview_20260520"))
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    geometry_summary, _ = audit_geometry(args.multiport_dataset, args.routefix_dataset, args.out_dir)
    label_summary, _ = audit_labels(args.multiport_dataset, args.registry, args.out_dir)
    summary = {
        "geometry": geometry_summary,
        "labels": label_summary,
    }
    (args.out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(args.out_dir, geometry_summary, label_summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[out] {args.out_dir}")


if __name__ == "__main__":
    main()
