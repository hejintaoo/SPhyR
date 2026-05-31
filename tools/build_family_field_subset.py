import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import torch


def normalize_family(value: object) -> str:
    text = str(value or "").strip().lower()
    return text or "legacy_diff_link"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a family-only field registry and split manifest.")
    parser.add_argument("--dataset_3d_index", type=str, default="dataset/index.pt")
    parser.add_argument("--field_label_registry", type=str, default="field_label_registry_ref10GHz_v3.json")
    parser.add_argument("--family", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    family = normalize_family(args.family)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    index_payload = torch.load(args.dataset_3d_index, map_location="cpu", weights_only=False)
    records = index_payload.get("records", index_payload if isinstance(index_payload, list) else [])
    if not isinstance(records, list):
        raise ValueError(f"Unsupported dataset index format: {args.dataset_3d_index}")

    splits: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    sample_counts = Counter()
    for record in records:
        record_family = normalize_family(record.get("dataset_family"))
        if record_family != family:
            continue
        split = str(record.get("file", "")).replace("\\", "/").split("/", 1)[0].lower()
        if split not in splits:
            continue
        sim_id = int(record["sim_id"])
        splits[split].append(sim_id)
        sample_counts[split] += 1

    if not any(splits.values()):
        raise RuntimeError(f"No dataset records found for family={family}")

    registry_path = Path(args.field_label_registry)
    registry_payload = json.loads(registry_path.read_text(encoding="utf-8"))
    entries_in = registry_payload.get("entries", registry_payload if isinstance(registry_payload, list) else [])
    if not isinstance(entries_in, list):
        raise ValueError(f"Registry entries must be a list: {registry_path}")

    family_entries = [
        dict(entry)
        for entry in entries_in
        if normalize_family(entry.get("dataset_family_normalized", entry.get("dataset_family"))) == family
    ]
    if not family_entries:
        raise RuntimeError(f"No registry entries found for family={family}")

    labeled_sims = {int(entry["sim_id"]) for entry in family_entries}
    labeled_counts = {
        split: int(sum(1 for sim_id in ids if sim_id in labeled_sims))
        for split, ids in splits.items()
    }
    view_counts = Counter()
    sim_to_split = {sim_id: split for split, ids in splits.items() for sim_id in ids}
    for entry in family_entries:
        view_counts[sim_to_split.get(int(entry["sim_id"]), "missing")] += 1

    registry_out = out_dir / f"{registry_path.stem}_{family}.json"
    base_meta = {
        key: value
        for key, value in registry_payload.items()
        if isinstance(registry_payload, dict) and key != "entries"
    }
    out_registry_payload = dict(base_meta)
    out_registry_payload["registry_name"] = f"{base_meta.get('registry_name', registry_path.stem)}_{family}"
    out_registry_payload["family_filter"] = family
    out_registry_payload["entries"] = family_entries
    registry_out.write_text(json.dumps(out_registry_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    split_out = out_dir / f"{family}_split_manifest.json"
    split_payload = {
        "split_mode": f"family_only_{family}",
        "description": f"Family-only split manifest for {family}; train/val/test follow dataset/index.pt directories.",
        "family_filter": family,
        "splits": splits,
        "counts": {split: len(ids) for split, ids in splits.items()},
        "labeled_board_counts": labeled_counts,
        "field_view_counts": dict(sorted(view_counts.items())),
        "family_registry": str(registry_out),
    }
    split_out.write_text(json.dumps(split_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_out = out_dir / f"{family}_subset_summary.json"
    summary = {
        "family": family,
        "dataset_3d_index": str(Path(args.dataset_3d_index).resolve()),
        "source_registry": str(registry_path.resolve()),
        "family_registry": str(registry_out),
        "split_manifest": str(split_out),
        "sample_counts": {split: len(ids) for split, ids in splits.items()},
        "labeled_board_counts": labeled_counts,
        "field_view_counts": dict(sorted(view_counts.items())),
        "num_registry_entries": len(family_entries),
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
