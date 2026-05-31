from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from field_label_registry import multi_label_candidates


def _load_records(index_path: Path) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    payload = torch.load(index_path, weights_only=False, map_location="cpu")
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"Unsupported index payload: {index_path}")
    return [dict(item) for item in payload["records"]], dict(payload)


def _split_name(record: Dict[str, object]) -> str:
    rel = str(record.get("file", "")).replace("\\", "/")
    return rel.split("/", 1)[0] if "/" in rel else ""


def _label_port_from_name(path: Path) -> int:
    match = re.search(r"_port(\d+)", path.stem)
    if not match:
        return 0
    return int(match.group(1))


def _find_label_paths(label_root: Path, sim_id: int, source_sim_id: int) -> List[Path]:
    paths: List[Path] = []
    seen = set()
    for sample_id in [sim_id, source_sim_id]:
        for candidate in multi_label_candidates(label_root, int(sample_id)):
            resolved = candidate.resolve()
            key = str(resolved).lower()
            if key in seen:
                continue
            seen.add(key)
            paths.append(resolved)
    paths.sort(key=lambda p: (_label_port_from_name(p), p.name))
    return paths


def _unique_expanded_sim_id(base_sim_id: int, port: int, used: set[int]) -> int:
    candidate = 910_000_000 + int(base_sim_id) * 1000 + int(port)
    while candidate in used:
        candidate += 1
    used.add(candidate)
    return candidate


def build_expanded_index(
    *,
    source_index: Path,
    field_label_dir: Path,
    out_index: Path,
    out_manifest: Path,
    out_report: Path,
    family: str,
    include_unlabeled: bool,
) -> Dict[str, object]:
    records, source_payload = _load_records(source_index)
    dataset_root = Path(str(source_payload.get("dataset_root") or source_index.parent)).resolve()
    field_label_dir = field_label_dir.resolve()

    used_sim_ids = {int(r["sim_id"]) for r in records if "sim_id" in r}
    expanded_records: List[Dict[str, object]] = []
    split_ids: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    base_counts = Counter()
    expanded_counts = Counter()
    labeled_base_counts = Counter()
    label_entry_counts = Counter()
    labels_by_port = Counter()
    missing_labeled_examples: List[int] = []

    for record in records:
        if str(record.get("dataset_family", "")) != family:
            continue
        split = _split_name(record)
        if split not in split_ids:
            continue
        base_counts[split] += 1
        sim_id = int(record["sim_id"])
        source_sim_id = int(record.get("source_sim_id", sim_id))
        label_paths = _find_label_paths(field_label_dir, sim_id, source_sim_id)
        if label_paths:
            labeled_base_counts[split] += 1
            for label_path in label_paths:
                port = _label_port_from_name(label_path)
                item = dict(record)
                item["sim_id"] = _unique_expanded_sim_id(sim_id, port, used_sim_ids)
                item["source_sim_id"] = source_sim_id
                item["base_sim_id"] = sim_id
                item["dataset_family_normalized"] = family
                item["field_label_path"] = str(label_path)
                item["field_label_excitation_port"] = port
                item["field_label_reference_freq_hz"] = 10.0e9
                item["field_label_reference_freq_ghz"] = 10.0
                item["expanded_from_field_label"] = True
                expanded_records.append(item)
                split_ids[split].append(int(item["sim_id"]))
                expanded_counts[split] += 1
                label_entry_counts[split] += 1
                labels_by_port[int(record.get("num_ports", 0))] += 1
        elif include_unlabeled:
            item = dict(record)
            item["base_sim_id"] = sim_id
            item["dataset_family_normalized"] = family
            item["expanded_from_field_label"] = False
            expanded_records.append(item)
            split_ids[split].append(sim_id)
            expanded_counts[split] += 1
        elif len(missing_labeled_examples) < 16:
            missing_labeled_examples.append(sim_id)

    expanded_records.sort(key=lambda r: (_split_name(r), int(r.get("base_sim_id", r["sim_id"])), int(r["sim_id"])))
    for split in split_ids:
        split_ids[split] = sorted(split_ids[split])

    if not expanded_records:
        raise ValueError("No records were produced; check --family and --field_label_dir.")

    index_payload = dict(source_payload)
    index_payload["records"] = expanded_records
    index_payload["num_samples"] = len(expanded_records)
    index_payload["dataset_root"] = str(dataset_root)
    index_payload["source_index"] = str(source_index.resolve())
    index_payload["filter_family"] = family
    index_payload["field_label_dir"] = str(field_label_dir)
    index_payload["expanded_field_labels"] = True
    index_payload["port_distribution"] = dict(Counter(int(r.get("num_ports", 0)) for r in expanded_records))
    index_payload["freq_distribution"] = dict(Counter(int(r.get("num_freqs", 0)) for r in expanded_records))
    index_payload["layer_distribution"] = dict(Counter(int(r.get("num_layers", 0)) for r in expanded_records))

    out_index.parent.mkdir(parents=True, exist_ok=True)
    torch.save(index_payload, out_index)

    manifest_payload = {
        "manifest_version": 1,
        "dataset_root": str(dataset_root),
        "dataset_index": str(out_index.resolve()),
        "experiment_name": f"{family}_multiport_fieldlabels_expanded_split",
        "split_unit": "base_sim_id_before_field_label_expansion",
        "family": family,
        "field_label_dir": str(field_label_dir),
        "splits": split_ids,
    }
    out_manifest.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "family": family,
        "source_index": str(source_index.resolve()),
        "field_label_dir": str(field_label_dir),
        "include_unlabeled": bool(include_unlabeled),
        "base_samples": int(sum(base_counts.values())),
        "base_labeled_samples": int(sum(labeled_base_counts.values())),
        "base_split_counts": dict(sorted(base_counts.items())),
        "base_labeled_split_counts": dict(sorted(labeled_base_counts.items())),
        "expanded_records": int(len(expanded_records)),
        "expanded_split_counts": dict(sorted(expanded_counts.items())),
        "expanded_labeled_split_counts": dict(sorted(label_entry_counts.items())),
        "expanded_labeled_records": int(sum(label_entry_counts.values())),
        "expanded_labeled_by_ports": dict(sorted(labels_by_port.items())),
        "index_path": str(out_index.resolve()),
        "split_manifest_path": str(out_manifest.resolve()),
        "missing_labeled_examples": missing_labeled_examples,
    }
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser("Build legacy multiport field-label expanded index")
    parser.add_argument("--source_index", default="dataset/index.pt")
    parser.add_argument("--field_label_dir", default="field_labels_ref10GHz_multiport")
    parser.add_argument("--out_index", default="dataset/index_legacy_multiport_fieldlabels_expanded.pt")
    parser.add_argument("--out_manifest", default="dataset/split_manifest_legacy_multiport_fieldlabels_expanded.json")
    parser.add_argument("--out_report", default="dataset/multiport_fieldlabels_expanded_report.json")
    parser.add_argument("--family", default="legacy_diff_link")
    parser.add_argument("--exclude_unlabeled", action="store_true")
    args = parser.parse_args()

    report = build_expanded_index(
        source_index=Path(args.source_index),
        field_label_dir=Path(args.field_label_dir),
        out_index=Path(args.out_index),
        out_manifest=Path(args.out_manifest),
        out_report=Path(args.out_report),
        family=str(args.family),
        include_unlabeled=not bool(args.exclude_unlabeled),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
