import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from field_label_registry import (
    extract_label_metadata,
    find_label_file_in_root,
    find_label_files_in_root,
    multi_label_candidates,
    normalize_field_label_family_name,
)
from train_2d3d_hybrid import _load_index_records


DEFAULT_FAMILY_LABEL_DIRS = {
    "legacy_diff_link": "field_labels_ref10GHz",
    "tuhh_diff_array_lhs": "field_labels_ref10GHz_diff_array",
    "tuhh_se_array_lhs": "field_labels_ref10GHz_se_array",
}


def _parse_family_label_dirs(items: List[str]) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for raw in items:
        if "=" not in str(raw):
            raise ValueError(f"family_label_dir must be FAMILY=PATH, got: {raw}")
        family_raw, path_raw = str(raw).split("=", 1)
        family = normalize_field_label_family_name(family_raw)
        mapping[family] = Path(path_raw).resolve()
    return mapping


def build_registry_entries(
    *,
    dataset_index: Path,
    family_label_dirs: Dict[str, Path],
    include_multiport: bool = False,
    multiport_only: bool = False,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    records = _load_index_records(dataset_index)
    family_record_counts = Counter()
    family_match_counts = Counter()
    matched_on_counts = Counter()
    unmatched_examples: Dict[str, List[int]] = defaultdict(list)
    entries: List[Dict[str, object]] = []

    for record in records:
        sim_id = int(record["sim_id"])
        source_sim_id = int(record.get("source_sim_id", sim_id))
        family = normalize_field_label_family_name(record.get("dataset_family_normalized", record.get("dataset_family", "")))
        family_record_counts[family] += 1
        label_root = family_label_dirs.get(family, None)
        if label_root is None:
            if len(unmatched_examples[family]) < 8:
                unmatched_examples[family].append(sim_id)
            continue
        if include_multiport:
            if multiport_only:
                label_matches = []
                seen = set()
                for sample_id in [sim_id, source_sim_id]:
                    for candidate in multi_label_candidates(label_root, int(sample_id)):
                        resolved = candidate.resolve()
                        key = str(resolved).lower()
                        if key in seen:
                            continue
                        seen.add(key)
                        label_matches.append((resolved, int(sample_id)))
            else:
                label_matches = find_label_files_in_root(label_root, [sim_id, source_sim_id])
        else:
            label_path, matched_sample_id = find_label_file_in_root(label_root, [sim_id, source_sim_id])
            label_matches = [] if label_path is None else [(label_path, int(matched_sample_id))]

        if not label_matches:
            if len(unmatched_examples[family]) < 8:
                unmatched_examples[family].append(sim_id)
            continue

        family_match_counts[family] += 1
        for label_path, matched_sample_id in label_matches:
            matched_on = "sim_id" if int(matched_sample_id) == sim_id else "source_sim_id"
            matched_on_counts[matched_on] += 1
            label_meta = extract_label_metadata(label_path)
            entries.append(
                {
                    "sim_id": sim_id,
                    "source_sim_id": source_sim_id,
                    "dataset_family": str(record.get("dataset_family", "")),
                    "dataset_family_normalized": family,
                    "label_path": str(label_path),
                    "label_format": str(label_meta.get("label_format", label_path.suffix.lower())),
                    "matched_on": matched_on,
                    "matched_sample_id": int(matched_sample_id),
                    "reference_freq_hz": label_meta.get("reference_freq_hz"),
                    "reference_freq_ghz": label_meta.get("reference_freq_ghz"),
                    "label_excitation_port": label_meta.get("label_excitation_port"),
                    "label_sim_id": label_meta.get("label_sim_id"),
                    "label_source_sim_id": label_meta.get("label_source_sim_id"),
                    "label_dataset_family": label_meta.get("label_dataset_family", ""),
                }
            )

    entries.sort(key=lambda item: (int(item["sim_id"]), int(item.get("label_excitation_port") or 0), str(item["label_path"])))
    summary = {
        "dataset_index": str(dataset_index.resolve()),
        "num_index_records": int(len(records)),
        "num_registry_entries": int(len(entries)),
        "family_record_counts": dict(sorted(family_record_counts.items())),
        "family_match_counts": dict(sorted(family_match_counts.items())),
        "matched_on_counts": dict(sorted(matched_on_counts.items())),
        "family_label_dirs": {k: str(v) for k, v in sorted(family_label_dirs.items())},
        "include_multiport": bool(include_multiport),
        "multiport_only": bool(multiport_only),
        "unmatched_examples": {k: v for k, v in sorted(unmatched_examples.items()) if v},
    }
    return entries, summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a unified field-label registry for multi-family training.")
    p.add_argument("--dataset_3d_index", type=str, default=str(Path("dataset_3d_individual") / "index.pt"))
    p.add_argument("--output", type=str, default="field_label_registry_ref10GHz_v1.json")
    p.add_argument("--include_multiport", action="store_true")
    p.add_argument(
        "--multiport_only",
        action="store_true",
        help="When --include_multiport is set, include only sample_*_port*.pt/npz labels and skip board-level base labels.",
    )
    p.add_argument("--registry_name", type=str, default="")
    p.add_argument("--registry_version", type=int, default=0)
    p.add_argument(
        "--family_label_dir",
        action="append",
        default=[],
        help="Override or add FAMILY=PATH entries. Defaults cover legacy_diff_link, tuhh_diff_array_lhs, and tuhh_se_array_lhs.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_index = Path(args.dataset_3d_index)
    if not dataset_index.exists():
        raise FileNotFoundError(f"dataset_3d_index not found: {dataset_index}")

    family_label_dirs = {k: Path(v).resolve() for k, v in DEFAULT_FAMILY_LABEL_DIRS.items()}
    family_label_dirs.update(_parse_family_label_dirs(list(args.family_label_dir)))
    for family, label_dir in sorted(family_label_dirs.items()):
        if not label_dir.exists():
            raise FileNotFoundError(f"label directory not found for family={family}: {label_dir}")

    entries, summary = build_registry_entries(
        dataset_index=dataset_index,
        family_label_dirs=family_label_dirs,
        include_multiport=bool(args.include_multiport),
        multiport_only=bool(args.multiport_only),
    )
    payload = {
        "registry_version": int(args.registry_version) if int(args.registry_version) > 0 else (2 if args.include_multiport else 1),
        "registry_name": str(args.registry_name).strip()
        or ("field_label_registry_ref10GHz_v2" if args.include_multiport else "field_label_registry_ref10GHz_v1"),
        "entries": entries,
        "summary": summary,
    }

    output_path = Path(args.output)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"registry_path: {output_path.resolve()}")
    print(f"num_entries: {len(entries)}")
    print(f"family_match_counts: {summary['family_match_counts']}")


if __name__ == "__main__":
    main()
