from __future__ import annotations

import argparse
import csv
import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FAMILIES = ("tuhh_diff_array_lhs", "tuhh_se_array_lhs")
DEFAULT_SHOTS = (0, 1, 3, 5, 10, 20)


def parse_csv_list(text: str) -> List[str]:
    return [part.strip() for part in str(text or "").split(",") if part.strip()]


def parse_int_list(text: str) -> List[int]:
    out: List[int] = []
    for part in parse_csv_list(text):
        out.append(int(part))
    return out


def normalize_family(value: object) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build per-family few-shot manifests plus filtered field-label registries. "
            "Train splits can keep all target-family base samples for unsupervised S/physics, "
            "while the registry exposes only K target-family field anchors."
        )
    )
    p.add_argument("--dataset-index", type=Path, default=REPO_ROOT / "dataset_le32" / "index.pt")
    p.add_argument("--source-manifest", type=Path, default=REPO_ROOT / "dataset_le32" / "split_manifest.json")
    p.add_argument(
        "--field-label-registry",
        type=Path,
        default=REPO_ROOT / "dataset_le32" / "field_label_registry_ref10GHz_v3.json",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=REPO_ROOT / "论文写作" / "transfer_fewshot_20260521" / "manifests",
    )
    p.add_argument("--families", type=str, default=",".join(DEFAULT_FAMILIES))
    p.add_argument("--shots", type=str, default=",".join(str(x) for x in DEFAULT_SHOTS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--label-only-train",
        action="store_true",
        help="Train only on K labeled base samples. Default keeps all target-family train samples for semisupervised adaptation.",
    )
    return p.parse_args()


def load_records(path: Path) -> List[Dict[str, object]]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and isinstance(obj.get("records"), list):
        return list(obj["records"])
    if isinstance(obj, list):
        return list(obj)
    raise ValueError(f"Unsupported dataset index format: {path}")


def load_manifest(path: Path) -> Dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("splits"), dict):
        raise ValueError(f"Invalid split manifest: {path}")
    return payload


def load_registry(path: Path) -> Dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise ValueError(f"Invalid field-label registry: {path}")
    return payload


def split_lookup(manifest: Dict[str, object]) -> Dict[int, str]:
    splits = manifest["splits"]
    out: Dict[int, str] = {}
    if not isinstance(splits, dict):
        return out
    for split_name in ("train", "val", "test"):
        ids = splits.get(split_name, [])
        if not isinstance(ids, list):
            continue
        for raw in ids:
            out[int(raw)] = split_name
    return out


def family_record_ids(
    records: Sequence[Dict[str, object]],
    family: str,
    split_by_id: Dict[int, str],
) -> Dict[str, List[int]]:
    wanted = normalize_family(family)
    splits: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    for record in records:
        rec_family = normalize_family(record.get("dataset_family_normalized", record.get("dataset_family", "")))
        if rec_family != wanted:
            continue
        sim_id = int(record["sim_id"])
        split_name = split_by_id.get(sim_id, "")
        if split_name in splits:
            splits[split_name].append(sim_id)
    for key in splits:
        splits[key] = sorted(set(splits[key]))
    return splits


def entry_family(entry: Dict[str, object]) -> str:
    return normalize_family(entry.get("dataset_family_normalized", entry.get("dataset_family", "")))


def registry_entries_by_sim(
    registry: Dict[str, object],
    family: str,
    allowed_ids: Iterable[int],
) -> Dict[int, List[Dict[str, object]]]:
    wanted = normalize_family(family)
    allowed = set(int(x) for x in allowed_ids)
    out: Dict[int, List[Dict[str, object]]] = {}
    for entry in registry.get("entries", []):
        if not isinstance(entry, dict):
            continue
        if entry_family(entry) != wanted:
            continue
        sim_id = int(entry.get("sim_id", entry.get("matched_sample_id", -1)))
        if sim_id not in allowed:
            continue
        out.setdefault(sim_id, []).append(entry)
    return out


def choose_anchors(labeled_train_ids: Sequence[int], shots: int, seed: int, family: str) -> List[int]:
    rng = random.Random(int(seed) + sum(ord(ch) for ch in family) + int(shots) * 9973)
    ids = list(sorted(int(x) for x in labeled_train_ids))
    rng.shuffle(ids)
    if shots <= 0:
        return []
    return sorted(ids[: min(int(shots), len(ids))])


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_for_family(
    *,
    family: str,
    shots_list: Sequence[int],
    records: Sequence[Dict[str, object]],
    source_manifest: Dict[str, object],
    registry: Dict[str, object],
    out_root: Path,
    seed: int,
    label_only_train: bool,
) -> List[Dict[str, object]]:
    split_by_id = split_lookup(source_manifest)
    ids_by_split = family_record_ids(records, family, split_by_id)
    all_family_ids = ids_by_split["train"] + ids_by_split["val"] + ids_by_split["test"]
    entries_by_sim = registry_entries_by_sim(registry, family, all_family_ids)

    labeled_train = sorted(set(ids_by_split["train"]) & set(entries_by_sim))
    labeled_val = sorted(set(ids_by_split["val"]) & set(entries_by_sim))
    labeled_test = sorted(set(ids_by_split["test"]) & set(entries_by_sim))
    summaries: List[Dict[str, object]] = []

    family_dir = out_root / normalize_family(family)
    for shots in shots_list:
        anchors = choose_anchors(labeled_train, int(shots), int(seed), family)
        train_ids = anchors if label_only_train else ids_by_split["train"]
        train_anchor_set = set(anchors)
        eval_label_set = set(labeled_val) | set(labeled_test)
        keep_label_ids = train_anchor_set | eval_label_set

        filtered_entries: List[Dict[str, object]] = []
        for sim_id in sorted(keep_label_ids):
            filtered_entries.extend(deepcopy(entries_by_sim.get(sim_id, [])))

        shot_tag = f"k{int(shots):02d}"
        manifest_path = family_dir / f"fewshot_{shot_tag}_manifest.json"
        registry_path = family_dir / f"fewshot_{shot_tag}_field_label_registry.json"

        manifest_payload: Dict[str, object] = {
            "manifest_version": 1,
            "experiment_name": f"transfer_fewshot_{normalize_family(family)}_{shot_tag}",
            "source_manifest": str(Path(args.source_manifest).resolve()) if "args" in globals() else "",
            "split_mode": "family_fewshot_semisupervised" if not label_only_train else "family_fewshot_label_only",
            "dataset_family_filter": normalize_family(family),
            "splits": {
                "train": [int(x) for x in train_ids],
                "val": [int(x) for x in ids_by_split["val"]],
                "test": [int(x) for x in ids_by_split["test"]],
            },
            "fewshot": {
                "shots_requested": int(shots),
                "shots_used": len(anchors),
                "train_anchor_sim_ids": [int(x) for x in anchors],
                "train_labeled_pool_size": len(labeled_train),
                "val_labeled_sim_ids": [int(x) for x in labeled_val],
                "test_labeled_sim_ids": [int(x) for x in labeled_test],
                "keeps_all_unlabeled_train_samples": not label_only_train,
            },
        }
        registry_payload = deepcopy(registry)
        registry_payload["registry_name"] = f"{registry.get('registry_name', 'field_label_registry')}_{normalize_family(family)}_{shot_tag}"
        registry_payload["entries"] = filtered_entries
        registry_payload["fewshot_filter"] = manifest_payload["fewshot"]

        write_json(manifest_path, manifest_payload)
        write_json(registry_path, registry_payload)

        summary = {
            "family": normalize_family(family),
            "shots_requested": int(shots),
            "shots_used": len(anchors),
            "train_base_samples": len(train_ids),
            "val_base_samples": len(ids_by_split["val"]),
            "test_base_samples": len(ids_by_split["test"]),
            "train_labeled_pool": len(labeled_train),
            "val_labeled_base_samples": len(labeled_val),
            "test_labeled_base_samples": len(labeled_test),
            "registry_entries": len(filtered_entries),
            "manifest": str(manifest_path),
            "registry": str(registry_path),
            "anchors": ";".join(str(x) for x in anchors),
        }
        summaries.append(summary)

    return summaries


def write_summary(out_root: Path, rows: Sequence[Dict[str, object]]) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    summary_json = out_root / "fewshot_manifest_summary.json"
    summary_csv = out_root / "fewshot_manifest_summary.csv"
    write_json(summary_json, {"rows": list(rows)})
    if rows:
        with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    global args
    args = parse_args()
    records = load_records(args.dataset_index)
    source_manifest = load_manifest(args.source_manifest)
    registry = load_registry(args.field_label_registry)
    families = parse_csv_list(args.families) or list(DEFAULT_FAMILIES)
    shots_list = parse_int_list(args.shots) or list(DEFAULT_SHOTS)

    all_rows: List[Dict[str, object]] = []
    for family in families:
        all_rows.extend(
            build_for_family(
                family=family,
                shots_list=shots_list,
                records=records,
                source_manifest=source_manifest,
                registry=registry,
                out_root=args.out_root,
                seed=int(args.seed),
                label_only_train=bool(args.label_only_train),
            )
        )
    write_summary(args.out_root, all_rows)
    print(args.out_root / "fewshot_manifest_summary.csv")
    for row in all_rows:
        print(
            f"{row['family']} K={row['shots_requested']} used={row['shots_used']} "
            f"train={row['train_base_samples']} val={row['val_base_samples']} test={row['test_base_samples']}"
        )


if __name__ == "__main__":
    main()
