import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from build_field_label_registry import DEFAULT_FAMILY_LABEL_DIRS, build_registry_entries
from build_multiport_fieldlabel_expanded_index import build_expanded_index
from convert_tuhh_link_to_dataset3d import build_sample, load_parameter_rows
from field_label_registry import normalize_field_label_family_name


DEFAULT_RAW_ROOTS = {
    "legacy_diff_link": "Universal-Diff-SI-Link-10MAY2024",
    "tuhh_diff_array_lhs": "Universal-Diff-SI-Array-10MAY2024",
    "tuhh_se_array_lhs": "Universal-SE-SI-Array-10MAY2024",
}

EXPANDED_OUTPUTS = {
    "legacy_diff_link": {
        "field_label_dir": "field_labels_ref10GHz_multiport",
        "index": "index_legacy_multiport_fieldlabels_expanded.pt",
        "manifest": "split_manifest_legacy_multiport_fieldlabels_expanded.json",
        "report": "multiport_fieldlabels_expanded_report.json",
    },
    "tuhh_diff_array_lhs": {
        "field_label_dir": "field_labels_ref10GHz_diff_array",
        "index": "index_tuhh_diff_array_lhs_fieldlabels_expanded.pt",
        "manifest": "split_manifest_tuhh_diff_array_lhs_fieldlabels_expanded.json",
        "report": "diff_array_fieldlabels_expanded_report.json",
    },
    "tuhh_se_array_lhs": {
        "field_label_dir": "field_labels_ref10GHz_se_array",
        "index": "index_tuhh_se_array_lhs_fieldlabels_expanded.pt",
        "manifest": "split_manifest_tuhh_se_array_lhs_fieldlabels_expanded.json",
        "report": "se_array_fieldlabels_expanded_report.json",
    },
}


def _load_index(index_path: Path) -> Dict[str, object]:
    payload = torch.load(index_path, weights_only=False, map_location="cpu")
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"Unsupported index payload: {index_path}")
    return payload


def _split_name(record: Dict[str, object]) -> str:
    rel = str(record.get("file", "")).replace("\\", "/")
    return rel.split("/", 1)[0] if "/" in rel else ""


def _sim_root(raw_root: Path, source_sim_id: int) -> Path:
    variation = raw_root / "variation"
    candidates = [
        variation / f"sim_pkg_{int(source_sim_id):04d}",
        variation / f"sim_pkg_{int(source_sim_id):03d}",
        variation / f"sim_pkg_{int(source_sim_id):06d}",
        variation / f"sim_pkg_{int(source_sim_id)}",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot locate sim_pkg for source_sim_id={source_sim_id} under {raw_root}")


def _atomic_torch_save(obj: object, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_write_text(text: str, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _record_from_sample(sample_path: Path, dataset_root: Path) -> Dict[str, object]:
    sample = torch.load(sample_path, weights_only=False, map_location="cpu")
    conversion_meta = sample.get("conversion_metadata", {})
    if not isinstance(conversion_meta, dict):
        conversion_meta = {}
    port_meta = sample.get("port_metadata", {})
    warnings = port_meta.get("warnings", []) if isinstance(port_meta, dict) else []
    per_port_masks = sample.get("per_port_masks")
    materialized_port_count = int(per_port_masks.shape[0]) if torch.is_tensor(per_port_masks) else 0
    images = sample.get("images")
    img_size = int(images.shape[-1]) if torch.is_tensor(images) and images.ndim >= 4 else 0
    targets = sample.get("targets")
    target_dim = int(targets.shape[-1]) if torch.is_tensor(targets) and targets.ndim >= 2 else 0
    rel_path = sample_path.resolve().relative_to(dataset_root.resolve()).as_posix()
    dataset_family = str(sample.get("dataset_family", ""))
    return {
        "sim_id": int(sample["sim_id"]),
        "source_sim_id": int(sample.get("source_sim_id", sample["sim_id"])),
        "dataset_family": dataset_family,
        "dataset_family_normalized": normalize_field_label_family_name(dataset_family),
        "file": rel_path,
        "num_layers": int(sample["num_layers"]),
        "num_ports": int(sample["num_ports"]),
        "num_per_port_masks": materialized_port_count,
        "num_freqs": int(sample["num_freqs"]),
        "target_dim": target_dim,
        "layer_sequence": list(sample.get("layer_sequence", [])),
        "port_metadata_warnings": list(warnings) if isinstance(warnings, list) else [],
        "route_geometry_repaired": True,
        "geometry_route_mode": str(conversion_meta.get("geometry_route_mode", "")),
        "geometry_coordinate_mode": str(conversion_meta.get("geometry_coordinate_mode", "")),
        "pixel_scale_mode": str(conversion_meta.get("pixel_scale_mode", "")),
        "cst_anchor_spec_version": str(conversion_meta.get("cst_anchor_spec_version", "")),
        "cst_builder_family": str(conversion_meta.get("cst_builder_family", "")),
        "cst_conductor_layers": list(conversion_meta.get("cst_conductor_layers", [])),
        "route_count": int(conversion_meta.get("route_count", 0)),
    }


def _summary(records: Iterable[Dict[str, object]]) -> Dict[str, object]:
    records = list(records)
    return {
        "num_samples": int(len(records)),
        "port_distribution": dict(sorted(Counter(int(r["num_ports"]) for r in records).items())),
        "freq_distribution": dict(sorted(Counter(int(r["num_freqs"]) for r in records).items())),
        "layer_distribution": dict(sorted(Counter(int(r["num_layers"]) for r in records).items())),
        "family_distribution": dict(sorted(Counter(str(r.get("dataset_family", "")) for r in records).items())),
        "geometry_route_mode_distribution": dict(
            sorted(Counter(str(r.get("geometry_route_mode", "")) for r in records).items())
        ),
        "geometry_coordinate_mode_distribution": dict(
            sorted(Counter(str(r.get("geometry_coordinate_mode", "")) for r in records).items())
        ),
        "pixel_scale_mode_distribution": dict(
            sorted(Counter(str(r.get("pixel_scale_mode", "")) for r in records).items())
        ),
    }


def _split_summary(records: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "num_samples": int(len(records)),
        "family_dist": dict(sorted(Counter(str(r.get("dataset_family", "")) for r in records).items())),
        "port_dist": dict(sorted(Counter(int(r.get("num_ports", 0)) for r in records).items())),
        "sim_ids": [int(r["sim_id"]) for r in records],
        "source_sim_ids": [int(r.get("source_sim_id", r["sim_id"])) for r in records],
    }


def _write_index_and_manifest(dataset_root: Path, records: List[Dict[str, object]], image_size: int) -> Dict[str, object]:
    records = sorted(records, key=lambda r: int(r["sim_id"]))
    summary = _summary(records)
    pixel_modes = set(summary["pixel_scale_mode_distribution"].keys())
    index_payload = {
        "records": records,
        "num_samples": int(len(records)),
        "img_size": int(image_size),
        "dataset_root": str(dataset_root.resolve()),
        "route_geometry_repaired": True,
        "pixel_scale_mode": next(iter(pixel_modes)) if len(pixel_modes) == 1 else "mixed",
        **summary,
    }
    _atomic_torch_save(index_payload, dataset_root / "index.pt")

    split_records: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        split_records[_split_name(record)].append(record)
    manifest = {
        "manifest_version": 1,
        "dataset_root": str(dataset_root.resolve()),
        "dataset_index": str((dataset_root / "index.pt").resolve()),
        "experiment_name": "dataset_le32_cst_anchor_rebuild",
        "splits": {
            split: [int(r["sim_id"]) for r in sorted(split_records.get(split, []), key=lambda x: int(x["sim_id"]))]
            for split in ("train", "val", "test")
        },
        "split_summary": {
            split: _split_summary(sorted(split_records.get(split, []), key=lambda x: int(x["sim_id"])))
            for split in ("train", "val", "test")
        },
    }
    _atomic_write_text(json.dumps(manifest, ensure_ascii=False, indent=2), dataset_root / "split_manifest.json")
    return index_payload


def _write_registry(dataset_root: Path, include_multiport: bool = True, multiport_only: bool = True) -> Dict[str, object]:
    family_label_dirs = {k: Path(v).resolve() for k, v in DEFAULT_FAMILY_LABEL_DIRS.items()}
    family_label_dirs["legacy_diff_link"] = Path("field_labels_ref10GHz_multiport").resolve()
    entries, registry_summary = build_registry_entries(
        dataset_index=dataset_root / "index.pt",
        family_label_dirs=family_label_dirs,
        include_multiport=include_multiport,
        multiport_only=multiport_only,
    )
    payload = {
        "registry_version": 3,
        "registry_name": "field_label_registry_ref10GHz_v3",
        "entries": entries,
        "summary": registry_summary,
    }
    _atomic_write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        dataset_root / "field_label_registry_ref10GHz_v3.json",
    )
    return payload


def _write_expanded_indexes(dataset_root: Path) -> Dict[str, object]:
    reports: Dict[str, object] = {}
    for family, spec in EXPANDED_OUTPUTS.items():
        reports[family] = build_expanded_index(
            source_index=dataset_root / "index.pt",
            field_label_dir=Path(str(spec["field_label_dir"])),
            out_index=dataset_root / str(spec["index"]),
            out_manifest=dataset_root / str(spec["manifest"]),
            out_report=dataset_root / str(spec["report"]),
            family=family,
            include_unlabeled=True,
        )
    return reports


def _materialize_report_from_rebuild(
    *,
    dataset_root: Path,
    index_payload: Dict[str, object],
    registry_payload: Optional[Dict[str, object]],
    expanded_reports: Dict[str, object],
    report: Dict[str, object],
) -> Dict[str, object]:
    records = list(index_payload.get("records", []))
    split_counts = Counter(_split_name(record) for record in records)
    registry_entries = registry_payload.get("entries", []) if registry_payload else []
    registry_family_entry_counts = Counter(
        str(entry.get("dataset_family_normalized", entry.get("dataset_family", ""))) for entry in registry_entries
    )
    return {
        "dataset_root": str(dataset_root.resolve()),
        "total_samples": int(index_payload.get("num_samples", 0)),
        "base_samples": int(index_payload.get("num_samples", 0)),
        "split_counts": {split: int(split_counts.get(split, 0)) for split in ("test", "train", "val")},
        "family_distribution": index_payload.get("family_distribution", {}),
        "port_distribution": index_payload.get("port_distribution", {}),
        "route_geometry_repaired": True,
        "cst_anchor_rebuilt": True,
        "geometry_route_mode": "cst_anchor_layer_specific_routes",
        "geometry_coordinate_mode": "cst_board_xy",
        "pixel_scale_mode": "cst_board_xy_anisotropic",
        "registry_num_entries": int(len(registry_entries)),
        "registry_version": 3 if registry_payload else None,
        "registry_name": "field_label_registry_ref10GHz_v3" if registry_payload else "",
        "registry_multiport_only": True,
        "registry_family_entry_counts": dict(sorted(registry_family_entry_counts.items())),
        "expanded_index_records": {
            family: int(expanded_report.get("expanded_records", 0))
            for family, expanded_report in sorted(expanded_reports.items())
        },
        "expanded_labeled_records": {
            family: int(expanded_report.get("expanded_labeled_records", 0))
            for family, expanded_report in sorted(expanded_reports.items())
        },
        "rebuild_report": str((dataset_root / "cst_anchor_rebuild_report.json").resolve()),
        "rebuild_failures": int(len(report.get("failures", []))),
        "cst_aligned_samples": int(report.get("cst_aligned_samples", 0)),
        "cst_alignment_complete": bool(report.get("cst_alignment_complete", False)),
        "rebuilt_at": report.get("rebuilt_at", ""),
        "note": "dataset_le32 was rebuilt from raw CST/initial datasets with CST board XY geometry; train/val/test sim_id membership was preserved.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild dataset_le32 samples using CST anchor geometry.")
    parser.add_argument("--dataset_root", default="dataset_le32")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--margin_frac", type=float, default=0.12)
    parser.add_argument("--length_unit", default="auto", choices=["auto", "m", "mm", "um", "mil"])
    parser.add_argument("--family", action="append", default=[], help="Limit to one or more dataset families.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip_samples", action="store_true")
    parser.add_argument("--skip_registry", action="store_true")
    parser.add_argument("--skip_expanded", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cwd = Path.cwd()
    dataset_root = Path(args.dataset_root)
    if not dataset_root.is_absolute():
        dataset_root = (cwd / dataset_root).resolve()
    index_path = dataset_root / "index.pt"
    old_index = _load_index(index_path)
    old_records = [dict(r) for r in old_index["records"]]
    family_filter = {normalize_field_label_family_name(item) for item in args.family}

    raw_roots = {family: (cwd / rel).resolve() for family, rel in DEFAULT_RAW_ROOTS.items()}
    parameter_rows = {
        family: load_parameter_rows(raw_root / "parameter.csv") for family, raw_root in raw_roots.items()
    }

    selected: List[Dict[str, object]] = []
    for record in old_records:
        family = normalize_field_label_family_name(record.get("dataset_family", ""))
        if family_filter and family not in family_filter:
            continue
        selected.append(record)
        if args.limit and len(selected) >= int(args.limit):
            break

    failures: List[Dict[str, object]] = []
    rebuilt = 0
    if not args.skip_samples:
        for idx, record in enumerate(selected, start=1):
            family = normalize_field_label_family_name(record.get("dataset_family", ""))
            if family not in raw_roots:
                failures.append({"record": record, "error": f"Unsupported family: {family}"})
                continue
            sim_id = int(record["sim_id"])
            source_sim_id = int(record.get("source_sim_id", sim_id))
            sim_id_offset = sim_id - source_sim_id
            split = _split_name(record)
            if split not in {"train", "val", "test"}:
                failures.append({"sim_id": sim_id, "error": f"Cannot infer split from file={record.get('file')}"})
                continue
            out_path = dataset_root / split / f"sample_{sim_id:06d}.pt"
            try:
                sample = build_sample(
                    sim_root=_sim_root(raw_roots[family], source_sim_id),
                    parameter_rows=parameter_rows[family],
                    image_size=int(args.image_size),
                    margin_frac=float(args.margin_frac),
                    length_unit=str(args.length_unit),
                    sim_id_offset=sim_id_offset,
                    dataset_family=family,
                )
                meta = sample.get("conversion_metadata", {})
                if not isinstance(meta, dict) or meta.get("geometry_coordinate_mode") != "cst_board_xy":
                    raise RuntimeError(f"CST geometry was not produced for sim_id={sim_id}, family={family}")
                if int(sample["sim_id"]) != sim_id:
                    raise RuntimeError(f"sim_id changed unexpectedly: expected {sim_id}, got {sample['sim_id']}")
                _atomic_torch_save(sample, out_path)
                rebuilt += 1
            except Exception as exc:
                failures.append({"sim_id": sim_id, "source_sim_id": source_sim_id, "family": family, "error": str(exc)})
            if idx == 1 or idx % 100 == 0 or idx == len(selected):
                print(f"rebuilt {idx}/{len(selected)} selected samples; failures={len(failures)}", flush=True)

    records = []
    for record in old_records:
        split = _split_name(record)
        if split not in {"train", "val", "test"}:
            continue
        sim_id = int(record["sim_id"])
        sample_path = dataset_root / split / f"sample_{sim_id:06d}.pt"
        records.append(_record_from_sample(sample_path, dataset_root))

    index_payload = _write_index_and_manifest(dataset_root, records, image_size=int(args.image_size))
    registry_payload: Optional[Dict[str, object]] = None
    expanded_reports: Dict[str, object] = {}
    if not args.skip_registry:
        registry_payload = _write_registry(dataset_root)
    if not args.skip_expanded:
        expanded_reports = _write_expanded_indexes(dataset_root)

    report = {
        "rebuilt_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "selected_records": int(len(selected)),
        "rebuilt_samples": int(rebuilt),
        "sample_rebuild_skipped": bool(args.skip_samples),
        "cst_aligned_samples": int(
            index_payload.get("geometry_coordinate_mode_distribution", {}).get("cst_board_xy", 0)
        ),
        "cst_alignment_complete": int(
            index_payload.get("geometry_coordinate_mode_distribution", {}).get("cst_board_xy", 0)
        )
        == int(index_payload.get("num_samples", 0)),
        "failures": failures,
        "index_summary": {
            k: index_payload[k]
            for k in (
                "num_samples",
                "family_distribution",
                "geometry_route_mode_distribution",
                "geometry_coordinate_mode_distribution",
                "pixel_scale_mode_distribution",
                "port_distribution",
            )
        },
        "registry_num_entries": int(len(registry_payload.get("entries", []))) if registry_payload else None,
        "registry_family_match_counts": registry_payload.get("summary", {}).get("family_match_counts", {})
        if registry_payload
        else {},
        "expanded_reports": expanded_reports,
    }
    _atomic_write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        dataset_root / "cst_anchor_rebuild_report.json",
    )
    materialize_report = _materialize_report_from_rebuild(
        dataset_root=dataset_root,
        index_payload=index_payload,
        registry_payload=registry_payload,
        expanded_reports=expanded_reports,
        report=report,
    )
    _atomic_write_text(
        json.dumps(materialize_report, ensure_ascii=False, indent=2),
        dataset_root / "materialize_report.json",
    )
    print(json.dumps(report["index_summary"], ensure_ascii=False, indent=2))
    print(f"registry_num_entries: {report['registry_num_entries']}")
    print(f"failures: {len(failures)}")
    if failures:
        raise RuntimeError("Rebuild completed with failures; see cst_anchor_rebuild_report.json")


if __name__ == "__main__":
    main()
