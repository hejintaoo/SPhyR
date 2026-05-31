import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


BoardKey = Tuple[str, int]


def normalize_family(name: object) -> str:
    raw = str(name or "").strip().lower()
    if not raw:
        return "legacy_diff_link"
    chars: List[str] = []
    last_us = False
    for ch in raw:
        if ch.isalnum():
            chars.append(ch)
            last_us = False
        elif not last_us:
            chars.append("_")
            last_us = True
    return "".join(chars).strip("_") or "legacy_diff_link"


def board_key(entry: Dict[str, object]) -> BoardKey:
    family = normalize_family(entry.get("dataset_family_normalized", entry.get("dataset_family", "")))
    sim_id = int(entry.get("sim_id"))
    source_sim_id = int(entry.get("source_sim_id") or sim_id)
    return family, source_sim_id


def parse_levels(spec: str) -> List[Tuple[str, int]]:
    if not spec.strip():
        return [("L0", 0), ("L1", 1), ("L2", 3), ("L3", 6), ("L4", 12), ("Full", -1)]
    levels: List[Tuple[str, int]] = []
    for item in spec.split(","):
        text = item.strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(f"Level item must be NAME=COUNT, got: {text}")
        name, raw_count = text.split("=", 1)
        name = name.strip()
        raw_count = raw_count.strip().lower()
        if raw_count in {"full", "all", "*"}:
            count = -1
        else:
            count = int(raw_count)
            if count < 0:
                raise ValueError(f"Level count must be non-negative or full, got: {text}")
        if not name:
            raise ValueError(f"Level name cannot be empty: {text}")
        levels.append((name, count))
    if not levels:
        raise ValueError("--levels produced no levels")
    return levels


def parse_split_names(raw: str) -> List[str]:
    names = [x.strip().lower() for x in raw.split(",") if x.strip()]
    valid = {"train", "val", "test"}
    bad = [x for x in names if x not in valid]
    if bad:
        raise ValueError(f"Unknown split names: {bad}; valid={sorted(valid)}")
    return names


def sim_id_from_sample_path(path: Path) -> int:
    match = re.search(r"sample_(\d+)", path.stem)
    if not match:
        raise ValueError(f"Cannot parse sim_id from sample path: {path}")
    return int(match.group(1))


def split_map_from_dataset_dir(dataset_dir: Path) -> Dict[int, str]:
    split_of: Dict[int, str] = {}
    for split_name in ("train", "val", "test"):
        split_dir = dataset_dir / split_name
        if not split_dir.exists():
            continue
        for path in sorted(split_dir.glob("sample_*.pt")):
            sim_id = sim_id_from_sample_path(path)
            if sim_id in split_of and split_of[sim_id] != split_name:
                raise ValueError(f"sim_id appears in multiple splits: {sim_id}")
            split_of[sim_id] = split_name
    if not split_of:
        raise FileNotFoundError(f"No dataset/train|val|test sample_*.pt split found under: {dataset_dir}")
    return split_of


def split_map_from_manifest(manifest_path: Path) -> Dict[int, str]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = payload.get("splits")
    if not isinstance(splits, dict) and isinstance(payload.get("manifest"), dict):
        splits = payload["manifest"].get("splits")
    if not isinstance(splits, dict):
        raise ValueError(f"Split manifest missing object field 'splits': {manifest_path}")
    split_of: Dict[int, str] = {}
    for split_name in ("train", "val", "test"):
        for raw in splits.get(split_name, []):
            sim_id = int(raw)
            if sim_id in split_of and split_of[sim_id] != split_name:
                raise ValueError(f"sim_id appears in multiple splits: {sim_id}")
            split_of[sim_id] = split_name
    return split_of


def sanitize_level_name(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", name).strip("_") or "level"


def key_to_obj(key: BoardKey) -> Dict[str, object]:
    return {"dataset_family_normalized": key[0], "source_sim_id": key[1]}


def sorted_keys(keys: Iterable[BoardKey]) -> List[BoardKey]:
    return sorted(keys, key=lambda item: (item[0], item[1]))


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Build per-level field-label registries for sparse visible-label experiments. "
            "Training split labels are filtered by board; validation/test labels are retained for evaluation."
        )
    )
    p.add_argument("--registry", type=str, default="field_label_registry_ref10GHz_v3.json")
    p.add_argument("--dataset_3d_dir", type=str, default="dataset")
    p.add_argument("--split_manifest", type=str, default="")
    p.add_argument("--out_dir", type=str, default="runs/visible_field_label_matrix/seed42")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--levels", type=str, default="L0=0,L1=1,L2=3,L3=6,L4=12,Full=full")
    p.add_argument("--visible_splits", type=str, default="train")
    p.add_argument("--eval_splits", type=str, default="val,test")
    p.add_argument("--allow_mixed_board_splits", action="store_true")
    args = p.parse_args()

    registry_path = Path(args.registry)
    dataset_dir = Path(args.dataset_3d_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = payload.get("entries", payload if isinstance(payload, list) else [])
    if not isinstance(entries, list):
        raise ValueError(f"Registry entries must be a list: {registry_path}")

    split_of = (
        split_map_from_manifest(Path(args.split_manifest))
        if args.split_manifest
        else split_map_from_dataset_dir(dataset_dir)
    )
    visible_splits = set(parse_split_names(args.visible_splits))
    eval_splits = set(parse_split_names(args.eval_splits))
    levels = parse_levels(args.levels)

    board_entries: Dict[BoardKey, List[Dict[str, object]]] = defaultdict(list)
    board_splits: Dict[BoardKey, set] = defaultdict(set)
    missing_split_entries = 0
    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            continue
        entry = dict(raw_entry)
        sim_id = int(entry["sim_id"])
        split_name = split_of.get(sim_id)
        if split_name is None:
            missing_split_entries += 1
            continue
        key = board_key(entry)
        board_entries[key].append(entry)
        board_splits[key].add(split_name)

    mixed = {
        key: sorted(names)
        for key, names in board_splits.items()
        if len(names) > 1
    }
    if mixed and not args.allow_mixed_board_splits:
        examples = [
            {"board": key_to_obj(key), "splits": names}
            for key, names in list(mixed.items())[:12]
        ]
        raise ValueError(
            "Some labeled boards span multiple dataset splits. "
            f"Refusing to build leakage-prone registries; examples={examples}"
        )

    split_for_board: Dict[BoardKey, str] = {}
    for key, names in board_splits.items():
        split_for_board[key] = sorted(names)[0] if len(names) == 1 else "mixed"

    eligible_visible = [
        key for key, split_name in split_for_board.items()
        if split_name in visible_splits
    ]
    eligible_visible = sorted_keys(eligible_visible)
    rng = random.Random(int(args.seed))
    shuffled_visible = list(eligible_visible)
    rng.shuffle(shuffled_visible)

    eval_boards = {
        key for key, split_name in split_for_board.items()
        if split_name in eval_splits
    }
    non_test_boards = {
        key for key, split_name in split_for_board.items()
        if split_name != "test"
    }

    board_split_counts = Counter(split_for_board.values())
    manifest: Dict[str, object] = {
        "seed": int(args.seed),
        "registry": str(registry_path.resolve()),
        "dataset_3d_dir": str(dataset_dir.resolve()),
        "split_manifest": str(Path(args.split_manifest).resolve()) if args.split_manifest else "",
        "visible_splits": sorted(visible_splits),
        "eval_splits": sorted(eval_splits),
        "num_registry_entries_in": int(len(entries)),
        "num_entries_missing_dataset_split": int(missing_split_entries),
        "num_labeled_boards": int(len(board_entries)),
        "num_non_test_labeled_boards": int(len(non_test_boards)),
        "num_eligible_visible_boards": int(len(eligible_visible)),
        "board_split_counts": dict(sorted(board_split_counts.items())),
        "levels": [],
        "selected_order": [key_to_obj(key) for key in shuffled_visible],
    }

    base_meta = {
        k: v for k, v in payload.items()
        if isinstance(payload, dict) and k != "entries"
    }

    for level_name, requested_count in levels:
        if requested_count < 0:
            selected = set(shuffled_visible)
            actual_count = len(selected)
            requested_label = "full"
        else:
            actual_count = min(int(requested_count), len(shuffled_visible))
            selected = set(shuffled_visible[:actual_count])
            requested_label = int(requested_count)

        keep_boards = set(selected) | set(eval_boards)
        out_entries: List[Dict[str, object]] = []
        for key in sorted_keys(keep_boards):
            out_entries.extend(board_entries.get(key, []))
        out_entries.sort(
            key=lambda item: (
                int(item["sim_id"]),
                int(item.get("label_excitation_port") or 0),
                str(item.get("label_path", "")),
            )
        )

        safe_name = sanitize_level_name(level_name)
        out_registry = out_dir / f"{registry_path.stem}_visible_{safe_name}_seed{args.seed}.json"
        level_payload = dict(base_meta)
        level_payload["registry_name"] = f"{base_meta.get('registry_name', registry_path.stem)}_visible_{safe_name}_seed{args.seed}"
        level_payload["entries"] = out_entries
        level_payload["visible_label_subset"] = {
            "level": level_name,
            "requested_visible_board_count": requested_label,
            "actual_visible_board_count": int(actual_count),
            "eligible_visible_board_count": int(len(eligible_visible)),
            "ratio_of_eligible_visible_boards": (
                float(actual_count / len(eligible_visible)) if eligible_visible else 0.0
            ),
            "ratio_of_non_test_labeled_boards": (
                float(actual_count / len(non_test_boards)) if non_test_boards else 0.0
            ),
            "visible_splits": sorted(visible_splits),
            "eval_splits_retained": sorted(eval_splits),
            "selected_visible_boards": [key_to_obj(key) for key in sorted_keys(selected)],
            "retained_eval_boards": [key_to_obj(key) for key in sorted_keys(eval_boards)],
        }
        out_registry.write_text(json.dumps(level_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        manifest["levels"].append(
            {
                "level": level_name,
                "requested_visible_board_count": requested_label,
                "actual_visible_board_count": int(actual_count),
                "eligible_visible_board_count": int(len(eligible_visible)),
                "ratio_of_eligible_visible_boards": (
                    float(actual_count / len(eligible_visible)) if eligible_visible else 0.0
                ),
                "ratio_of_non_test_labeled_boards": (
                    float(actual_count / len(non_test_boards)) if non_test_boards else 0.0
                ),
                "registry": str(out_registry),
                "num_registry_entries": int(len(out_entries)),
                "num_selected_visible_boards": int(len(selected)),
                "num_retained_eval_boards": int(len(eval_boards)),
            }
        )

    manifest_path = out_dir / "visible_field_label_matrix.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest: {manifest_path.resolve()}")
    print(f"eligible_visible_boards: {len(eligible_visible)}")
    print(f"board_split_counts: {dict(sorted(board_split_counts.items()))}")
    for item in manifest["levels"]:
        print(
            f"{item['level']}: visible={item['actual_visible_board_count']}/"
            f"{item['eligible_visible_board_count']} registry={item['registry']}"
        )


if __name__ == "__main__":
    main()
