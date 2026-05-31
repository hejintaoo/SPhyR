import argparse
import json
import re
from pathlib import Path
from typing import Dict, List


SAMPLE_RE = re.compile(r"sample_(\d+)\.pt$", re.IGNORECASE)


def collect_split_ids(dataset_dir: Path, split_name: str) -> List[int]:
    split_dir = dataset_dir / split_name
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")

    ids: List[int] = []
    for path in sorted(split_dir.glob("sample_*.pt")):
        match = SAMPLE_RE.match(path.name)
        if not match:
            continue
        ids.append(int(match.group(1)))
    if not ids:
        raise FileNotFoundError(f"No sample_*.pt files found under: {split_dir}")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a split manifest from dataset/train|val|test folders.")
    parser.add_argument("--dataset_3d_dir", type=str, default="dataset")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--split_mode", type=str, default="directory_full_visible_seed42")
    parser.add_argument("--description", type=str, default="")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_3d_dir)
    splits: Dict[str, List[int]] = {
        split_name: collect_split_ids(dataset_dir, split_name)
        for split_name in ("train", "val", "test")
    }

    seen: Dict[int, str] = {}
    overlaps: Dict[int, List[str]] = {}
    for split_name, ids in splits.items():
        for sim_id in ids:
            prior = seen.get(sim_id)
            if prior is not None and prior != split_name:
                overlaps.setdefault(sim_id, [prior]).append(split_name)
            seen[sim_id] = split_name
    if overlaps:
        examples = {str(k): v for k, v in list(overlaps.items())[:20]}
        raise ValueError(f"Samples appear in multiple splits; examples={examples}")

    payload = {
        "split_mode": args.split_mode,
        "description": args.description
        or "Directory split generated from dataset/train, dataset/val, and dataset/test.",
        "dataset_3d_dir": str(dataset_dir.resolve()),
        "splits": splits,
        "counts": {name: len(ids) for name, ids in splits.items()},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest: {out_path}")
    print(f"counts: {payload['counts']}")


if __name__ == "__main__":
    main()
