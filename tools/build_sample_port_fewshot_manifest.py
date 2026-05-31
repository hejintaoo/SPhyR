from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_ports(text: str) -> List[int]:
    ports: List[int] = []
    for part in str(text or "").split(","):
        part = part.strip()
        if part:
            ports.append(int(part))
    return ports


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a sample-level few-shot manifest using support ports and holding out query ports."
    )
    parser.add_argument("--sim-id", type=int, required=True)
    parser.add_argument("--family", default="tuhh_se_array_lhs")
    parser.add_argument("--support-ports", required=True, help="Comma-separated excitation ports used for fine-tuning.")
    parser.add_argument("--query-ports", default="", help="Comma-separated held-out ports recorded in metadata.")
    parser.add_argument("--registry", type=Path, default=REPO_ROOT / "dataset_le32" / "field_label_registry_ref10GHz_v3.json")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "论文写作" / "transfer_fewshot_20260521" / "sample_port_manifests",
    )
    parser.add_argument("--name", default="")
    args = parser.parse_args()

    support_ports = set(parse_ports(args.support_ports))
    query_ports = parse_ports(args.query_ports)
    name = args.name or f"sample{int(args.sim_id):06d}_support{len(support_ports):02d}"
    out_dir = Path(args.out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    registry = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    entries = []
    available_ports = []
    for raw in registry.get("entries", []):
        if not isinstance(raw, dict):
            continue
        sim_id = int(raw.get("sim_id", raw.get("matched_sample_id", -1)))
        if sim_id != int(args.sim_id):
            continue
        family = str(raw.get("dataset_family_normalized", raw.get("dataset_family", ""))).lower()
        if family != str(args.family).lower():
            continue
        port = int(raw.get("label_excitation_port", raw.get("excitation_port", 0)) or 0)
        available_ports.append(port)
        if port in support_ports:
            entries.append(deepcopy(raw))

    if not entries:
        raise RuntimeError(f"No support entries found for sim_id={args.sim_id}, ports={sorted(support_ports)}")

    manifest = {
        "manifest_version": 1,
        "experiment_name": f"sample_port_fewshot_{name}",
        "split_mode": "sample_port_fewshot_label_only",
        "dataset_family_filter": str(args.family),
        "splits": {
            "train": [int(args.sim_id)],
            "val": [],
            "test": [],
        },
        "fewshot": {
            "sample_sim_id": int(args.sim_id),
            "support_ports": sorted(int(p) for p in support_ports),
            "query_ports": [int(p) for p in query_ports],
            "available_ports": sorted(set(int(p) for p in available_ports)),
            "registry_entries": len(entries),
        },
    }

    filtered_registry = deepcopy(registry)
    filtered_registry["registry_name"] = f"{registry.get('registry_name', 'field_label_registry')}_{name}"
    filtered_registry["entries"] = entries
    filtered_registry["fewshot_filter"] = manifest["fewshot"]

    manifest_path = out_dir / "manifest.json"
    registry_path = out_dir / "field_label_registry.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    registry_path.write_text(json.dumps(filtered_registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(manifest_path)
    print(registry_path)
    print(f"support_ports={sorted(support_ports)} query_ports={query_ports} entries={len(entries)}")


if __name__ == "__main__":
    main()
