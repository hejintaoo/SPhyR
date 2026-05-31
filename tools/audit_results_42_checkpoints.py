import argparse
import csv
import json
import math
import pickle
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = REPO_ROOT / "runs" / "hybrid_2d3d"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results_4_2" / "logs"

VARIANTS = ("geom_only", "s_only", "field_s_no_phys", "full_phys")

FIELD_LOSS_LAMBDAS = (
    "lambda_field",
    "lambda_field_mag",
    "lambda_field_grad",
    "lambda_field_corr",
    "lambda_field_energy",
    "lambda_field_gain",
    "lambda_field_hotspot",
    "lambda_field_hotspot_topk",
)
FIELD_LOSS_METRICS = (
    "field_loss",
    "field_recon_loss",
    "field_complex_loss",
    "field_mag_loss",
    "field_grad_loss",
    "field_corr_loss",
    "field_energy_loss",
    "field_gain_loss",
    "field_hotspot_loss",
    "field_hotspot_topk_loss",
)
S_LOSS_LAMBDAS = ("lambda_s", "lambda_direct_s")
S_LOSS_METRICS = ("s_loss", "s_rmse_complex")
F2S_LAMBDAS = (
    "lambda_field_to_s",
    "lambda_port_proxy",
)
SCATTERING_BOUNDARY_LAMBDAS = (
    "lambda_boundary",
    "lambda_port_drive",
    "lambda_source_energy_match",
)
PEC_LAMBDAS = ("lambda_metal_boundary",)
HELMHOLTZ_LAMBDAS = ("lambda_field_helmholtz",)
CURL_LAMBDAS = ("lambda_te_curl",)
RECIPROCITY_LAMBDAS = ("lambda_reciprocity",)
PASSIVITY_LAMBDAS = ("lambda_passivity",)
SMOOTHNESS_LAMBDAS = ("lambda_freq_smooth",)
EXTRA_NON_SUPERVISION_LAMBDAS = (
    "lambda_boundary",
    "lambda_field_calibration",
    "lambda_field_local_calibration",
    "lambda_field_local_smooth",
    "lambda_field_spatial_refine",
    "lambda_field_spatial_smooth",
    "lambda_prior",
    "lambda_smooth",
    "lambda_port_drive",
    "lambda_source_energy_floor",
    "lambda_source_energy_match",
)

CSV_COLUMNS = [
    "run_dir",
    "checkpoint_path",
    "best_epoch",
    "uses_field_loss",
    "uses_s_loss",
    "uses_f2s_consistency",
    "uses_pec",
    "uses_helmholtz",
    "uses_curl",
    "uses_reciprocity",
    "uses_passivity",
    "uses_smoothness",
    "validation_metric_name",
    "validation_metric_value",
    "mapped_variant_candidate",
    "notes",
]


class FakeStorage:
    def __init__(self, persistent_id: Any):
        self.persistent_id = persistent_id


class FakeTensor:
    def __init__(self, *args: Any, **kwargs: Any):
        self.args = args
        self.kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        self.state = state


class TorchMetadataUnpickler(pickle.Unpickler):
    """Unpickle torch checkpoint metadata without materializing tensor storage."""

    def persistent_load(self, persistent_id: Any) -> FakeStorage:
        return FakeStorage(persistent_id)

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("torch"):
            def fake_rebuild(*args: Any, **kwargs: Any) -> FakeTensor:
                return FakeTensor(module, name, *args, **kwargs)

            return fake_rebuild
        return super().find_class(module, name)


def repo_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT)).replace("/", "\\")
    except Exception:
        return str(path)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def as_float(value: Any) -> float:
    try:
        if value is None:
            return float("nan")
        if isinstance(value, str) and value.strip() == "":
            return float("nan")
        return float(value)
    except Exception:
        return float("nan")


def is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def fmt_value(value: Any) -> str:
    value_f = as_float(value)
    if not math.isfinite(value_f):
        return ""
    return f"{value_f:.8g}"


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def any_positive(config: Dict[str, Any], keys: Sequence[str], eps: float) -> bool:
    return any(as_float(config.get(key, 0.0)) > eps for key in keys)


def positive_config_keys(config: Dict[str, Any], keys: Sequence[str], eps: float) -> List[str]:
    return [key for key in keys if as_float(config.get(key, 0.0)) > eps]


def metric_key_variants(metric_names: Sequence[str]) -> List[str]:
    prefixes = ("train", "val", "val_labeled", "train_labeled", "labeled", "test")
    out: List[str] = []
    for name in metric_names:
        out.append(name)
        for prefix in prefixes:
            out.append(f"{prefix}_{name}")
    return out


def rows_have_positive_metric(rows: Sequence[Dict[str, Any]], metric_names: Sequence[str], eps: float) -> bool:
    keys = metric_key_variants(metric_names)
    for row in rows:
        for key in keys:
            if as_float(row.get(key, float("nan"))) > eps:
                return True
    return False


def dict_has_positive_metric(payloads: Sequence[Dict[str, Any]], metric_names: Sequence[str], eps: float) -> bool:
    keys = metric_key_variants(metric_names)
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        for key in keys:
            if as_float(payload.get(key, float("nan"))) > eps:
                return True
    return False


def read_epoch_metrics_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def read_run_summary(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return {}
    out: Dict[str, Any] = {}
    metric_match = re.search(r"best_metric:\s*`?([^`\n]+)`?", text)
    value_match = re.search(r"best_metric_value:\s*`?([^`\n]+)`?", text)
    if metric_match:
        out["best_metric"] = metric_match.group(1).strip()
    if value_match:
        out["best_metric_value"] = as_float(value_match.group(1).strip())
    return out


def discover_run_dirs(root: Path) -> List[Path]:
    runs: Dict[Path, Path] = {}
    if not root.exists():
        return []
    for cfg in root.rglob("run_config.json"):
        run_dir = cfg.parent.parent if cfg.parent.name == "reports" else cfg.parent
        runs[run_dir.resolve()] = run_dir
    for ckpt in root.rglob("model_best.pt"):
        run_dir = ckpt.parent.parent if ckpt.parent.name == "checkpoints" else ckpt.parent
        runs[run_dir.resolve()] = run_dir
    return [runs[key] for key in sorted(runs.keys(), key=lambda p: str(p).lower())]


def find_config_path(run_dir: Path) -> Optional[Path]:
    candidates = [
        run_dir / "reports" / "run_config.json",
        run_dir / "run_config.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def find_epoch_metrics_path(run_dir: Path) -> Optional[Path]:
    candidates = [
        run_dir / "metrics" / "epoch_metrics.csv",
        run_dir / "epoch_metrics.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def find_run_summary_path(run_dir: Path) -> Optional[Path]:
    candidates = [
        run_dir / "reports" / "run_summary.md",
        run_dir / "run_summary.md",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def find_checkpoint_path(run_dir: Path) -> Tuple[Optional[Path], str]:
    candidates = [
        run_dir / "checkpoints" / "model_best.pt",
        run_dir / "model_best.pt",
        run_dir / "checkpoints" / "model_best_recon.pt",
        run_dir / "checkpoints" / "model_best_joint.pt",
        run_dir / "checkpoints" / "model_last.pt",
    ]
    for idx, path in enumerate(candidates):
        if path.exists():
            if idx == 0:
                return path, ""
            return path, f"model_best.pt missing; using fallback {path.name}"
    return None, "no standard checkpoint found"


def read_torch_checkpoint_metadata(path: Path) -> Tuple[Dict[str, Any], str]:
    if not path.exists():
        return {}, "checkpoint missing"
    if not zipfile.is_zipfile(path):
        return {}, "checkpoint is not a torch zip archive; skipped lightweight metadata read"
    try:
        with zipfile.ZipFile(path, "r") as zf:
            data_name = next(
                name for name in zf.namelist()
                if name.endswith("/data.pkl") or name == "data.pkl"
            )
            with zf.open(data_name, "r") as f:
                obj = TorchMetadataUnpickler(f).load()
    except Exception as exc:
        return {}, f"checkpoint metadata read failed: {exc}"

    if not isinstance(obj, dict):
        return {}, "checkpoint payload is not a dict"
    return {
        "epoch": obj.get("epoch"),
        "args": obj.get("args") if isinstance(obj.get("args"), dict) else {},
        "train_log": obj.get("train_log") if isinstance(obj.get("train_log"), dict) else {},
        "val_log": obj.get("val_log") if isinstance(obj.get("val_log"), dict) else {},
        "labeled_val_log": obj.get("labeled_val_log") if isinstance(obj.get("labeled_val_log"), dict) else {},
        "selector_log": obj.get("selector_log") if isinstance(obj.get("selector_log"), dict) else {},
    }, "checkpoint metadata read by lightweight torch-zip unpickler"


def select_metric_from_dict(metric_log: Dict[str, Any], requested: str) -> Tuple[str, float]:
    candidates = [requested]
    if requested.startswith("val_"):
        candidates.append(requested[len("val_"):])
    else:
        candidates.append(f"val_{requested}")
    for name in candidates:
        value = as_float(metric_log.get(name, float("nan")))
        if math.isfinite(value):
            return name, value
    return requested, float("nan")


def best_metric_from_csv(
    rows: Sequence[Dict[str, Any]],
    requested: str,
) -> Tuple[str, float, Optional[int]]:
    if not rows or not requested:
        return requested, float("nan"), None
    candidates = [requested]
    if requested.startswith("val_"):
        candidates.append(requested[len("val_"):])
    else:
        candidates.append(f"val_{requested}")
    available = set(rows[0].keys())
    metric_name = next((name for name in candidates if name in available), requested)
    if metric_name not in available:
        return metric_name, float("nan"), None

    best_value = float("inf")
    best_epoch: Optional[int] = None
    for row in rows:
        value = as_float(row.get(metric_name, float("nan")))
        if not math.isfinite(value):
            continue
        if value < best_value:
            best_value = value
            epoch = as_float(row.get("epoch", float("nan")))
            best_epoch = int(epoch) if math.isfinite(epoch) else None
    if best_epoch is None:
        return metric_name, float("nan"), None
    return metric_name, best_value, best_epoch


def infer_usage_flags(
    config: Dict[str, Any],
    epoch_rows: Sequence[Dict[str, Any]],
    checkpoint_meta: Dict[str, Any],
    eps: float,
) -> Tuple[Dict[str, bool], List[str]]:
    notes: List[str] = []
    payload_logs = [
        checkpoint_meta.get("train_log", {}),
        checkpoint_meta.get("val_log", {}),
        checkpoint_meta.get("labeled_val_log", {}),
        checkpoint_meta.get("selector_log", {}),
    ]

    field_lambda = any_positive(config, FIELD_LOSS_LAMBDAS, eps)
    field_observed = rows_have_positive_metric(epoch_rows, FIELD_LOSS_METRICS, eps) or dict_has_positive_metric(
        payload_logs,
        FIELD_LOSS_METRICS,
        eps,
    )
    field_config_hint = bool(str(config.get("field_label_dir", "")).strip() or str(config.get("field_label_registry", "")).strip())
    uses_field_loss = field_lambda and (field_observed or (field_config_hint and not epoch_rows and not checkpoint_meta))
    if field_lambda and not field_observed:
        notes.append("field lambda > 0 but no positive field loss observed; treated as no field supervision")
    if uses_field_loss and not field_observed:
        notes.append("field supervision inferred from config because metrics were unavailable")

    s_lambda = any_positive(config, S_LOSS_LAMBDAS, eps)
    s_observed = rows_have_positive_metric(epoch_rows, S_LOSS_METRICS, eps) or dict_has_positive_metric(
        payload_logs,
        S_LOSS_METRICS,
        eps,
    )
    uses_s_loss = s_lambda and (s_observed or not epoch_rows)
    if s_lambda and not s_observed and epoch_rows:
        notes.append("S lambda > 0 but no positive S loss observed")

    boundary_mode = str(config.get("stage2_boundary_mode", "")).strip().lower()
    uses_scattering_boundary = boundary_mode in {"portwave", "hybrid"} and any_positive(
        config,
        SCATTERING_BOUNDARY_LAMBDAS,
        eps,
    )

    flags = {
        "uses_field_loss": uses_field_loss,
        "uses_s_loss": uses_s_loss,
        "uses_f2s_consistency": any_positive(config, F2S_LAMBDAS, eps) or uses_scattering_boundary,
        "uses_pec": any_positive(config, PEC_LAMBDAS, eps),
        "uses_helmholtz": any_positive(config, HELMHOLTZ_LAMBDAS, eps),
        "uses_curl": any_positive(config, CURL_LAMBDAS, eps),
        "uses_reciprocity": any_positive(config, RECIPROCITY_LAMBDAS, eps),
        "uses_passivity": any_positive(config, PASSIVITY_LAMBDAS, eps),
        "uses_smoothness": any_positive(config, SMOOTHNESS_LAMBDAS, eps),
        "uses_other_regularization": any_positive(config, EXTRA_NON_SUPERVISION_LAMBDAS, eps),
    }

    triggered: List[str] = []
    for keys in (
        F2S_LAMBDAS,
        SCATTERING_BOUNDARY_LAMBDAS if uses_scattering_boundary else (),
        PEC_LAMBDAS,
        HELMHOLTZ_LAMBDAS,
        CURL_LAMBDAS,
        RECIPROCITY_LAMBDAS,
        PASSIVITY_LAMBDAS,
        SMOOTHNESS_LAMBDAS,
    ):
        triggered.extend(positive_config_keys(config, keys, eps))
    if triggered:
        notes.append("enabled lambdas: " + ", ".join(triggered))
    extra = positive_config_keys(config, EXTRA_NON_SUPERVISION_LAMBDAS, eps)
    if extra:
        notes.append("extra non-supervision lambdas: " + ", ".join(extra))
    return flags, notes


def map_variant(flags: Dict[str, bool]) -> str:
    maxwell = flags["uses_pec"] or flags["uses_helmholtz"] or flags["uses_curl"]
    s_priors = flags["uses_reciprocity"] or flags["uses_passivity"] or flags["uses_smoothness"]
    extra_regularization = bool(flags.get("uses_other_regularization", False))
    if (
        flags["uses_field_loss"]
        and not flags["uses_s_loss"]
        and not flags["uses_f2s_consistency"]
        and not maxwell
        and not s_priors
        and not extra_regularization
    ):
        return "geom_only"
    if (
        not flags["uses_field_loss"]
        and flags["uses_s_loss"]
        and not flags["uses_f2s_consistency"]
        and not maxwell
        and not s_priors
        and not extra_regularization
    ):
        return "s_only"
    if (
        flags["uses_field_loss"]
        and flags["uses_s_loss"]
        and not flags["uses_f2s_consistency"]
        and not maxwell
        and not s_priors
        and not extra_regularization
    ):
        return "field_s_no_phys"
    if (
        flags["uses_field_loss"]
        and flags["uses_s_loss"]
        and flags["uses_f2s_consistency"]
        and flags["uses_pec"]
        and flags["uses_helmholtz"]
        and flags["uses_curl"]
        and flags["uses_reciprocity"]
        and flags["uses_passivity"]
        and flags["uses_smoothness"]
    ):
        return "full_phys"
    return ""


def audit_run(run_dir: Path, checkpoint_mode: str, eps: float) -> Dict[str, str]:
    notes: List[str] = []
    cfg_path = find_config_path(run_dir)
    config = load_json(cfg_path) if cfg_path else {}
    if cfg_path is None:
        notes.append("run_config.json missing")

    ckpt_path, ckpt_note = find_checkpoint_path(run_dir)
    if ckpt_note:
        notes.append(ckpt_note)

    checkpoint_meta: Dict[str, Any] = {}
    if ckpt_path is not None and checkpoint_mode != "none":
        checkpoint_meta, ckpt_status = read_torch_checkpoint_metadata(ckpt_path)
        notes.append(ckpt_status)

    ckpt_args = checkpoint_meta.get("args", {}) if isinstance(checkpoint_meta.get("args"), dict) else {}
    merged_config = dict(config)
    for key, value in ckpt_args.items():
        merged_config.setdefault(key, value)

    metrics_path = find_epoch_metrics_path(run_dir)
    epoch_rows = read_epoch_metrics_csv(metrics_path) if metrics_path else []
    if metrics_path is None:
        notes.append("epoch_metrics.csv missing")

    summary_path = find_run_summary_path(run_dir)
    run_summary = read_run_summary(summary_path) if summary_path else {}

    best_metric_requested = str(
        ckpt_args.get("best_metric")
        or merged_config.get("best_metric")
        or run_summary.get("best_metric")
        or "val_s_rmse_complex"
    )
    validation_metric_name = best_metric_requested
    validation_metric_value = float("nan")
    best_epoch: Optional[int] = None

    selector_log = checkpoint_meta.get("selector_log", {}) if isinstance(checkpoint_meta.get("selector_log"), dict) else {}
    if selector_log:
        validation_metric_name, validation_metric_value = select_metric_from_dict(selector_log, best_metric_requested)
    if checkpoint_meta.get("epoch") is not None:
        epoch_float = as_float(checkpoint_meta.get("epoch"))
        best_epoch = int(epoch_float) if math.isfinite(epoch_float) else None

    if not math.isfinite(validation_metric_value) or best_epoch is None:
        csv_name, csv_value, csv_epoch = best_metric_from_csv(epoch_rows, best_metric_requested)
        if not math.isfinite(validation_metric_value):
            validation_metric_name = csv_name
            validation_metric_value = csv_value
        if best_epoch is None:
            best_epoch = csv_epoch

    if not math.isfinite(validation_metric_value):
        summary_value = as_float(run_summary.get("best_metric_value", float("nan")))
        if math.isfinite(summary_value):
            validation_metric_value = summary_value

    flags, flag_notes = infer_usage_flags(merged_config, epoch_rows, checkpoint_meta, eps)
    notes.extend(flag_notes)
    flag_match = map_variant(flags)
    mapped = flag_match if ckpt_path is not None else ""
    if flag_match and ckpt_path is None:
        notes.append(f"flags match {flag_match} but no checkpoint path is available")
    if not mapped:
        notes.append("not an exact Results 4.2 variant match")

    row: Dict[str, str] = {
        "run_dir": repo_rel(run_dir),
        "checkpoint_path": repo_rel(ckpt_path) if ckpt_path is not None else "",
        "best_epoch": str(best_epoch) if best_epoch is not None else "",
        "uses_field_loss": bool_text(flags["uses_field_loss"]),
        "uses_s_loss": bool_text(flags["uses_s_loss"]),
        "uses_f2s_consistency": bool_text(flags["uses_f2s_consistency"]),
        "uses_pec": bool_text(flags["uses_pec"]),
        "uses_helmholtz": bool_text(flags["uses_helmholtz"]),
        "uses_curl": bool_text(flags["uses_curl"]),
        "uses_reciprocity": bool_text(flags["uses_reciprocity"]),
        "uses_passivity": bool_text(flags["uses_passivity"]),
        "uses_smoothness": bool_text(flags["uses_smoothness"]),
        "uses_other_regularization": bool_text(flags["uses_other_regularization"]),
        "validation_metric_name": validation_metric_name,
        "validation_metric_value": fmt_value(validation_metric_value),
        "mapped_variant_candidate": mapped,
        "notes": "; ".join(dict.fromkeys(note for note in notes if note)),
    }
    return row


def sort_key(row: Dict[str, str]) -> Tuple[int, float, str]:
    value = as_float(row.get("validation_metric_value", ""))
    missing = 0 if math.isfinite(value) else 1
    return missing, value if math.isfinite(value) else float("inf"), row.get("run_dir", "")


def row_bool(row: Dict[str, str], key: str) -> bool:
    return str(row.get(key, "")).strip().lower() == "true"


def maxwell_enabled(row: Dict[str, str]) -> bool:
    return row_bool(row, "uses_pec") or row_bool(row, "uses_helmholtz") or row_bool(row, "uses_curl")


def s_priors_enabled(row: Dict[str, str]) -> bool:
    return row_bool(row, "uses_reciprocity") or row_bool(row, "uses_passivity") or row_bool(row, "uses_smoothness")


def fallback_candidates(rows: Sequence[Dict[str, str]], variant: str) -> List[Dict[str, str]]:
    candidates = [row for row in rows if row.get("checkpoint_path")]
    if variant == "geom_only":
        candidates = [
            row for row in candidates
            if row_bool(row, "uses_field_loss")
            and not row_bool(row, "uses_s_loss")
            and not maxwell_enabled(row)
            and not s_priors_enabled(row)
        ]
    elif variant == "s_only":
        candidates = [
            row for row in candidates
            if not row_bool(row, "uses_field_loss")
            and row_bool(row, "uses_s_loss")
            and not maxwell_enabled(row)
            and not s_priors_enabled(row)
        ]
    elif variant == "field_s_no_phys":
        candidates = [
            row for row in candidates
            if row_bool(row, "uses_field_loss")
            and row_bool(row, "uses_s_loss")
            and not maxwell_enabled(row)
            and not s_priors_enabled(row)
        ]
    elif variant == "full_phys":
        candidates = [
            row for row in candidates
            if row_bool(row, "uses_field_loss") and row_bool(row, "uses_s_loss")
        ]
    return sorted(candidates, key=lambda row: (fallback_penalty(row, variant), *sort_key(row)))


def fallback_penalty(row: Dict[str, str], variant: str) -> int:
    penalty = 0
    if variant in {"geom_only", "s_only", "field_s_no_phys"}:
        if row_bool(row, "uses_f2s_consistency"):
            penalty += 10
        if row_bool(row, "uses_other_regularization"):
            penalty += 5
        if maxwell_enabled(row):
            penalty += 20
        if s_priors_enabled(row):
            penalty += 20
    elif variant == "full_phys":
        required = (
            "uses_f2s_consistency",
            "uses_pec",
            "uses_helmholtz",
            "uses_curl",
            "uses_reciprocity",
            "uses_passivity",
            "uses_smoothness",
        )
        penalty += sum(5 for key in required if not row_bool(row, key))
    return penalty


def fallback_reason(row: Dict[str, str], variant: str) -> str:
    issues: List[str] = []
    if variant in {"geom_only", "s_only", "field_s_no_phys"}:
        if row_bool(row, "uses_f2s_consistency"):
            issues.append("uses_f2s_consistency=true")
        if row_bool(row, "uses_other_regularization"):
            issues.append("extra non-supervision lambdas present")
        if maxwell_enabled(row):
            issues.append("Maxwell regularisation present")
        if s_priors_enabled(row):
            issues.append("S-domain priors present")
    elif variant == "full_phys":
        for key in (
            "uses_f2s_consistency",
            "uses_pec",
            "uses_helmholtz",
            "uses_curl",
            "uses_reciprocity",
            "uses_passivity",
            "uses_smoothness",
        ):
            if not row_bool(row, key):
                issues.append(f"{key}=false")
    if not issues:
        return "Nearest fallback; exact candidate was absent for an unspecified reason."
    return "Nearest fallback, not an exact paper-definition match: " + ", ".join(issues) + "."


def write_csv(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_COLUMNS})


def write_recommendation(path: Path, rows: Sequence[Dict[str, str]], root: Path, csv_path: Path) -> None:
    by_variant: Dict[str, List[Dict[str, str]]] = {variant: [] for variant in VARIANTS}
    for row in rows:
        variant = row.get("mapped_variant_candidate", "")
        if variant in by_variant:
            by_variant[variant].append(row)
    for variant in by_variant:
        by_variant[variant].sort(key=sort_key)

    lines: List[str] = [
        "# Results 4.2 Checkpoint Mapping Recommendation",
        "",
        f"- experiment_root: `{repo_rel(root)}`",
        f"- audit_csv: `{repo_rel(csv_path)}`",
        "- selection_rule: exact variant flag match first; top candidate is the lowest validation-best metric value recorded for its selected checkpoint.",
        "- strictness_note: raw regularizer losses that are merely computed are ignored unless the corresponding lambda is positive.",
        "",
        "## Recommended Checkpoints",
        "",
        "| Variant | Recommended checkpoint | Best epoch | Validation metric | Reason |",
        "|---|---|---:|---|---|",
    ]

    for variant in VARIANTS:
        candidates = by_variant[variant]
        exact = True
        if not candidates:
            candidates = fallback_candidates(rows, variant)
            exact = False
        if not candidates:
            lines.append(f"| {variant} | **NOT FOUND** |  |  | No exact or fallback checkpoint found. |")
            continue
        top = candidates[0]
        metric = f"{top.get('validation_metric_name', '')}={top.get('validation_metric_value', '')}"
        reason = "Exact flag match; ranked first by validation-best metric." if exact else fallback_reason(top, variant)
        lines.append(
            "| {variant} | `{ckpt}` | {epoch} | `{metric}` | {reason} |".format(
                variant=variant,
                ckpt=top.get("checkpoint_path", ""),
                epoch=top.get("best_epoch", ""),
                metric=metric,
                reason=reason,
            )
        )

    lines.extend(["", "## Top 3 Candidates By Variant", ""])
    for variant in VARIANTS:
        lines.extend([
            f"### {variant}",
            "",
            "| Rank | Run | Checkpoint | Epoch | Validation metric | Notes |",
            "|---:|---|---|---:|---|---|",
        ])
        candidates = by_variant[variant][:3]
        if not candidates:
            lines.append("|  |  |  |  |  | No exact candidates. |")
        for idx, row in enumerate(candidates, start=1):
            metric = f"{row.get('validation_metric_name', '')}={row.get('validation_metric_value', '')}"
            notes = row.get("notes", "").replace("|", "/")
            lines.append(
                "| {idx} | `{run}` | `{ckpt}` | {epoch} | `{metric}` | {notes} |".format(
                    idx=idx,
                    run=row.get("run_dir", ""),
                    ckpt=row.get("checkpoint_path", ""),
                    epoch=row.get("best_epoch", ""),
                    metric=metric,
                    notes=notes,
                )
            )
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit run/checkpoint mappings for Results 4.2 model variants without training or evaluation."
    )
    parser.add_argument(
        "--experiment-root",
        "--runs-root",
        dest="experiment_root",
        type=str,
        default=str(DEFAULT_EXPERIMENT_ROOT),
        help="Root directory containing run directories. Defaults to runs/hybrid_2d3d.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for checkpoint_mapping_audit.csv and checkpoint_mapping_recommendation.md.",
    )
    parser.add_argument(
        "--checkpoint-mode",
        choices=("meta", "none"),
        default="meta",
        help="meta reads checkpoint payload metadata with a lightweight unpickler; none uses configs/logs only.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1.0e-12,
        help="Positive threshold for lambda and observed loss checks.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = Path(args.experiment_root)
    if not root.is_absolute():
        root = REPO_ROOT / root
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    run_dirs = discover_run_dirs(root)
    rows = [audit_run(run_dir, checkpoint_mode=args.checkpoint_mode, eps=float(args.eps)) for run_dir in run_dirs]
    rows.sort(key=lambda row: row.get("run_dir", ""))

    csv_path = out_dir / "checkpoint_mapping_audit.csv"
    md_path = out_dir / "checkpoint_mapping_recommendation.md"
    write_csv(csv_path, rows)
    write_recommendation(md_path, rows, root=root, csv_path=csv_path)

    counts = {variant: 0 for variant in VARIANTS}
    counts["unmapped"] = 0
    for row in rows:
        variant = row.get("mapped_variant_candidate") or "unmapped"
        counts[variant] = counts.get(variant, 0) + 1
    print(f"audited_runs: {len(rows)}")
    for key in [*VARIANTS, "unmapped"]:
        print(f"{key}: {counts.get(key, 0)}")
    print(f"audit_csv: {repo_rel(csv_path)}")
    print(f"recommendation_md: {repo_rel(md_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
