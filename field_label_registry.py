import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def normalize_field_label_family_name(name: object) -> str:
    raw = str(name or "").strip().lower()
    if not raw:
        return "legacy_diff_link"
    chars: List[str] = []
    last_us = False
    for ch in raw:
        if ch.isalnum():
            chars.append(ch)
            last_us = False
        else:
            if not last_us:
                chars.append("_")
            last_us = True
    normalized = "".join(chars).strip("_")
    return normalized or "legacy_diff_link"


def label_candidates(label_root: Path, sample_id: int) -> List[Path]:
    return [
        label_root / f"sample_{sample_id:06d}.pt",
        label_root / f"sample_{sample_id:06d}.npz",
        label_root / f"sample_{sample_id}.pt",
        label_root / f"sample_{sample_id}.npz",
        label_root / f"sim_{sample_id:06d}.pt",
        label_root / f"sim_{sample_id:06d}.npz",
    ]


def multi_label_candidates(label_root: Path, sample_id: int) -> List[Path]:
    patterns = [
        f"sample_{sample_id:06d}_port*.pt",
        f"sample_{sample_id:06d}_port*.npz",
        f"sample_{sample_id}_port*.pt",
        f"sample_{sample_id}_port*.npz",
        f"sim_{sample_id:06d}_port*.pt",
        f"sim_{sample_id:06d}_port*.npz",
    ]
    out: List[Path] = []
    for pattern in patterns:
        out.extend(sorted(label_root.glob(pattern)))
    return out


def find_label_file_in_root(label_root: Path, sample_ids: Iterable[int]) -> Tuple[Optional[Path], Optional[int]]:
    for sample_id in sample_ids:
        for candidate in label_candidates(label_root, int(sample_id)):
            if candidate.exists():
                return candidate.resolve(), int(sample_id)
    return None, None


def find_label_files_in_root(label_root: Path, sample_ids: Iterable[int]) -> List[Tuple[Path, int]]:
    found: List[Tuple[Path, int]] = []
    seen = set()
    for sample_id in sample_ids:
        candidates = multi_label_candidates(label_root, int(sample_id)) + label_candidates(label_root, int(sample_id))
        for candidate in candidates:
            if not candidate.exists():
                continue
            resolved = candidate.resolve()
            key = str(resolved).lower()
            if key in seen:
                continue
            seen.add(key)
            found.append((resolved, int(sample_id)))
    return found


def _coerce_optional_int(value: object) -> Optional[int]:
    if value is None:
        return None
    try:
        text = str(value).strip()
        if not text:
            return None
        return int(float(text))
    except Exception:
        return None


def _coerce_optional_float(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        text = str(value).strip()
        if not text:
            return None
        return float(text)
    except Exception:
        return None


def _load_registry_entries(registry_path: Path) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    if registry_path.suffix.lower() == ".json":
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            entries = payload.get("entries", [])
            meta = {k: v for k, v in payload.items() if k != "entries"}
        elif isinstance(payload, list):
            entries = payload
            meta = {}
        else:
            raise ValueError(f"Unsupported registry JSON payload: {registry_path}")
        if not isinstance(entries, list):
            raise ValueError(f"Registry entries must be a list: {registry_path}")
        return [dict(item) for item in entries if isinstance(item, dict)], meta
    if registry_path.suffix.lower() == ".csv":
        with registry_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = [dict(row) for row in csv.DictReader(f)]
        return rows, {}
    raise ValueError(f"Unsupported registry format: {registry_path}")


class FieldLabelResolver:
    def __init__(self, field_label_dir: str = "", field_label_registry: str = ""):
        self.field_label_dir = Path(field_label_dir).resolve() if field_label_dir else None
        self.field_label_registry_path = Path(field_label_registry).resolve() if field_label_registry else None
        self.registry_meta: Dict[str, object] = {}
        self._entries_by_sim_id: Dict[int, List[Dict[str, object]]] = {}
        self._entries_by_source_family: Dict[Tuple[str, int], List[Dict[str, object]]] = {}
        self.registry_entry_count = 0
        if self.field_label_registry_path is not None:
            self._load_registry(self.field_label_registry_path)

    def _candidate_label_roots(self, dataset_family: object = "") -> List[Path]:
        roots: List[Path] = []
        if self.field_label_dir is None:
            return roots
        family = normalize_field_label_family_name(dataset_family)
        family_root = self.field_label_dir / family
        if family and family_root.exists():
            roots.append(family_root)
        roots.append(self.field_label_dir)
        return roots

    def _load_registry(self, registry_path: Path) -> None:
        entries, meta = _load_registry_entries(registry_path)
        self.registry_meta = meta
        self.registry_entry_count = 0
        for raw in entries:
            entry = self._normalize_registry_entry(raw, base_dir=registry_path.parent)
            if entry is None:
                continue
            self.registry_entry_count += 1
            sim_id = int(entry["sim_id"])
            self._entries_by_sim_id.setdefault(sim_id, []).append(entry)
            source_sim_id = entry.get("source_sim_id", None)
            if isinstance(source_sim_id, int):
                family = str(entry["dataset_family_normalized"])
                self._entries_by_source_family.setdefault((family, source_sim_id), []).append(entry)
        for entries_for_key in self._entries_by_sim_id.values():
            entries_for_key.sort(key=self._entry_sort_key)
        for entries_for_key in self._entries_by_source_family.values():
            entries_for_key.sort(key=self._entry_sort_key)

    @staticmethod
    def _entry_sort_key(entry: Dict[str, object]) -> Tuple[int, str]:
        port = _coerce_optional_int(entry.get("label_excitation_port"))
        return (int(port) if port is not None else 0, str(entry.get("label_path", "")))

    def _normalize_registry_entry(
        self,
        raw: Dict[str, object],
        *,
        base_dir: Path,
    ) -> Optional[Dict[str, object]]:
        sim_id = _coerce_optional_int(raw.get("sim_id"))
        if sim_id is None:
            return None
        label_path_raw = str(raw.get("label_path", "")).strip()
        if not label_path_raw:
            return None
        label_path = Path(label_path_raw)
        if not label_path.is_absolute():
            label_path = (base_dir / label_path).resolve()
        dataset_family = raw.get("dataset_family_normalized", raw.get("dataset_family", ""))
        entry: Dict[str, object] = {
            "sim_id": sim_id,
            "source_sim_id": _coerce_optional_int(raw.get("source_sim_id")),
            "dataset_family": str(raw.get("dataset_family", "")).strip(),
            "dataset_family_normalized": normalize_field_label_family_name(dataset_family),
            "label_path": str(label_path),
            "label_format": str(raw.get("label_format", label_path.suffix.lower())).strip(),
            "matched_on": str(raw.get("matched_on", "")).strip(),
            "matched_sample_id": _coerce_optional_int(raw.get("matched_sample_id")),
            "reference_freq_hz": _coerce_optional_float(raw.get("reference_freq_hz")),
            "reference_freq_ghz": _coerce_optional_float(raw.get("reference_freq_ghz")),
            "label_excitation_port": _coerce_optional_int(raw.get("label_excitation_port")),
        }
        return entry

    def resolve(
        self,
        *,
        sim_id: int,
        source_sim_id: Optional[int] = None,
        dataset_family: object = "",
    ) -> Optional[Path]:
        entry = self.lookup_entry(sim_id=sim_id, source_sim_id=source_sim_id, dataset_family=dataset_family)
        if entry is not None:
            return Path(str(entry["label_path"]))
        if self.field_label_dir is not None:
            candidate_ids = [int(sim_id)]
            if (
                self.field_label_registry_path is None
                and source_sim_id is not None
                and int(source_sim_id) != int(sim_id)
            ):
                candidate_ids.append(int(source_sim_id))
            for label_root in self._candidate_label_roots(dataset_family):
                resolved, _ = find_label_file_in_root(label_root, candidate_ids)
                if resolved is not None:
                    return resolved
        return None

    def resolve_entries(
        self,
        *,
        sim_id: int,
        source_sim_id: Optional[int] = None,
        dataset_family: object = "",
    ) -> List[Dict[str, object]]:
        entries = self.lookup_entries(sim_id=sim_id, source_sim_id=source_sim_id, dataset_family=dataset_family)
        if entries:
            return entries
        if self.field_label_dir is None:
            return []
        candidate_ids = [int(sim_id)]
        if (
            self.field_label_registry_path is None
            and source_sim_id is not None
            and int(source_sim_id) != int(sim_id)
        ):
            candidate_ids.append(int(source_sim_id))
        out: List[Dict[str, object]] = []
        for label_root in self._candidate_label_roots(dataset_family):
            for label_path, matched_sample_id in find_label_files_in_root(label_root, candidate_ids):
                meta = extract_label_metadata(label_path)
                out.append(
                    {
                        "sim_id": int(sim_id),
                        "source_sim_id": int(source_sim_id) if source_sim_id is not None else None,
                        "dataset_family": str(dataset_family),
                        "dataset_family_normalized": normalize_field_label_family_name(dataset_family),
                        "label_path": str(label_path),
                        "label_format": str(meta.get("label_format", label_path.suffix.lower())),
                        "matched_on": "sim_id" if int(matched_sample_id) == int(sim_id) else "source_sim_id",
                        "matched_sample_id": int(matched_sample_id),
                        "reference_freq_hz": meta.get("reference_freq_hz"),
                        "reference_freq_ghz": meta.get("reference_freq_ghz"),
                        "label_excitation_port": meta.get("label_excitation_port"),
                    }
                )
            if out:
                break
        out.sort(key=self._entry_sort_key)
        return out

    def lookup_entry(
        self,
        *,
        sim_id: int,
        source_sim_id: Optional[int] = None,
        dataset_family: object = "",
    ) -> Optional[Dict[str, object]]:
        entries = self.lookup_entries(sim_id=sim_id, source_sim_id=source_sim_id, dataset_family=dataset_family)
        if entries:
            return entries[0]
        return None

    def lookup_entries(
        self,
        *,
        sim_id: int,
        source_sim_id: Optional[int] = None,
        dataset_family: object = "",
    ) -> List[Dict[str, object]]:
        entries = [
            entry for entry in self._entries_by_sim_id.get(int(sim_id), [])
            if Path(str(entry["label_path"])).exists()
        ]
        if entries:
            return entries
        family = normalize_field_label_family_name(dataset_family)
        if source_sim_id is not None:
            entries = [
                entry for entry in self._entries_by_source_family.get((family, int(source_sim_id)), [])
                if Path(str(entry["label_path"])).exists()
            ]
            if entries:
                return entries
        return []

    def has_label(
        self,
        *,
        sim_id: int,
        source_sim_id: Optional[int] = None,
        dataset_family: object = "",
    ) -> bool:
        return self.resolve(sim_id=sim_id, source_sim_id=source_sim_id, dataset_family=dataset_family) is not None

    def source_description(self) -> str:
        parts: List[str] = []
        if self.field_label_registry_path is not None:
            parts.append(f"registry={self.field_label_registry_path.as_posix()}")
        if self.field_label_dir is not None:
            parts.append(f"dir={self.field_label_dir.as_posix()}")
        return ", ".join(parts) if parts else "not provided"


def extract_label_metadata(label_path: Path) -> Dict[str, object]:
    label_path = label_path.resolve()
    meta: Dict[str, object] = {
        "label_path": str(label_path),
        "label_format": label_path.suffix.lower(),
        "label_sim_id": None,
        "label_source_sim_id": None,
        "label_dataset_family": "",
        "reference_freq_hz": None,
        "reference_freq_ghz": None,
        "label_excitation_port": None,
    }
    suffix = label_path.suffix.lower()
    if suffix == ".pt":
        import torch

        obj = torch.load(label_path, weights_only=False, map_location="cpu")
        if isinstance(obj, dict):
            meta["label_sim_id"] = _coerce_optional_int(obj.get("sim_id"))
            meta["label_source_sim_id"] = _coerce_optional_int(obj.get("source_sim_id"))
            meta["label_dataset_family"] = str(obj.get("dataset_family", "")).strip()
            meta["label_excitation_port"] = _coerce_optional_int(
                obj.get("label_excitation_port", obj.get("excitation_port"))
            )
            ref_hz = _coerce_optional_float(obj.get("reference_freq_hz"))
            ref_ghz = _coerce_optional_float(obj.get("reference_freq_ghz"))
            if ref_hz is None and ref_ghz is not None:
                ref_hz = ref_ghz * 1.0e9
            if ref_ghz is None and ref_hz is not None:
                ref_ghz = ref_hz / 1.0e9
            meta["reference_freq_hz"] = ref_hz
            meta["reference_freq_ghz"] = ref_ghz
    elif suffix == ".npz":
        import numpy as np

        with np.load(label_path) as data:
            meta["label_sim_id"] = _coerce_optional_int(data["sim_id"]) if "sim_id" in data else None
            meta["label_source_sim_id"] = (
                _coerce_optional_int(data["source_sim_id"]) if "source_sim_id" in data else None
            )
            meta["label_excitation_port"] = (
                _coerce_optional_int(data["label_excitation_port"]) if "label_excitation_port" in data else None
            )
            ref_hz = _coerce_optional_float(data["reference_freq_hz"]) if "reference_freq_hz" in data else None
            ref_ghz = _coerce_optional_float(data["reference_freq_ghz"]) if "reference_freq_ghz" in data else None
            if ref_hz is None and ref_ghz is not None:
                ref_hz = ref_ghz * 1.0e9
            if ref_ghz is None and ref_hz is not None:
                ref_ghz = ref_hz / 1.0e9
            meta["reference_freq_hz"] = ref_hz
            meta["reference_freq_ghz"] = ref_ghz
    return meta
