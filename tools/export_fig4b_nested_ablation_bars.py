from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.export_fig4a_overfit_diagnostic_nc as diag
import tools.export_fig4b_six_ablation_metrics as fig4b
import train_2d3d_hybrid as hybrid
from tools.predict_diff_si_link_test_gallery import _build_model

DPI = 300
OUT_ROOT = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig4b_ablation_failure_metrics_20260521"
REPRESENTATIVE_JSON = OUT_ROOT / "fig4b_six_ablation_failure_metrics.json"
COHORT_CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "final"
    / "multiport_soft_hotspot_anchor_20260520"
    / "stage2_soft_hotspot_fieldviews_anchor_r1"
    / "checkpoints"
    / "model_best.pt"
)
REPRESENTATIVE_SAMPLE_ID = 224


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export nested Fig. 4b ablation bars.")
    parser.add_argument("--representative-json", type=Path, default=REPRESENTATIVE_JSON)
    parser.add_argument("--cohort-checkpoint", type=Path, default=COHORT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--representative-sample-id", type=int, default=REPRESENTATIVE_SAMPLE_ID)
    parser.add_argument("--max-cohort-samples", type=int, default=0, help="0 means all labeled registry entries.")
    parser.add_argument("--include-representative", action="store_true")
    return parser.parse_args()


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.0,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_registry_sample_ids() -> List[int]:
    payload = json.loads(diag.FIELD_REGISTRY.read_text(encoding="utf-8"))
    entries = payload.get("entries", [])
    ids: List[int] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sim_id = int(entry.get("source_sim_id", entry.get("sim_id", -1)))
        if sim_id >= 0 and sim_id not in ids:
            ids.append(sim_id)
    return ids


def load_representative_rows(path: Path) -> List[Dict[str, object]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected list in {path}")
    return [dict(row) for row in rows if isinstance(row, dict)]


class CohortPredictor:
    def __init__(self, checkpoint: Path):
        self.device = torch.device("cpu")
        self.checkpoint = checkpoint
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
        if not isinstance(cfg, dict):
            cfg = {}
        self.cfg = cfg
        field_norm = hybrid.field_label_normalization_from_config(cfg, default="group")
        self.dataset = hybrid.TUHH3DDataset(
            dataset_dir=str(diag.DATASET),
            dataset_index=str(diag.DATASET / "index.pt"),
            field_label_registry=str(diag.FIELD_REGISTRY),
            field_label_normalization=field_norm,
            dataset_family_filter="legacy_diff_link",
        )
        self.index_by_sim: Dict[int, int] = {}
        for idx, record in enumerate(self.dataset.records):
            sim_id = int(record.get("sim_id", -1))
            source_sim_id = int(record.get("source_sim_id", sim_id))
            self.index_by_sim.setdefault(sim_id, idx)
            self.index_by_sim.setdefault(source_sim_id, idx)
        self.collate = hybrid.HybridCollateFn(
            max_freq_len=self.dataset.max_freq_len,
            max_target_dim=self.dataset.max_target_dim,
        )
        self.model = _build_model(self.dataset, cfg, self.device)
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.model.eval()

    def load_prediction(self, sample_id: int) -> Dict[str, np.ndarray]:
        sample_idx = self.index_by_sim.get(int(sample_id))
        if sample_idx is None:
            raise RuntimeError(f"sample {sample_id} not found")
        entries = self.dataset._field_label_entries_for_record(self.dataset.records[sample_idx])  # type: ignore[attr-defined]
        if not entries:
            raise RuntimeError(f"sample {sample_id} has no field label")
        item = self.dataset.get_item(
            sample_idx,
            label_entry=entries[0],
            force_no_field_label=False,
            s_loss_weight=0.0,
        )
        batch = hybrid.move_batch_to_device(self.collate([item]), self.device)
        excitation_key = "excitation_masks" if "excitation_masks" in batch else "excitation_mask"
        with torch.no_grad():
            out = self.model(batch)
        return {
            "gt": diag.ez_mag(batch["field_labels"][0].detach().cpu()).numpy(),
            "full": diag.ez_mag(out["field_pred"][0].detach().cpu()).numpy(),
            "excitation": batch[excitation_key][0].detach().cpu().numpy(),
            "images": batch["images"][0].detach().cpu().numpy(),
        }


def compute_cohort_rows(
    sample_ids: Iterable[int],
    checkpoint: Path,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    predictor = CohortPredictor(checkpoint)
    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    for sample_id in sample_ids:
        try:
            data = predictor.load_prediction(int(sample_id))
            sample_rows = fig4b.compute_rows(data, int(sample_id), checkpoint)
            for row in sample_rows:
                row["cohort_checkpoint"] = str(checkpoint)
            rows.extend(sample_rows)
        except Exception as exc:  # keep the cohort export moving if one sample has malformed labels
            failures.append({"sample_id": int(sample_id), "error": repr(exc)})
    return rows, failures


def summarize_cohort(rows: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    values: Dict[str, List[float]] = {}
    for row in rows:
        ablation = str(row["ablation"])
        value = float(row["primary_relative_failure"])
        if math.isfinite(value):
            values.setdefault(ablation, []).append(value)
    summary: Dict[str, Dict[str, float]] = {}
    for ablation, vals in values.items():
        arr = np.asarray(vals, dtype=np.float32)
        if arr.size == 0:
            continue
        summary[ablation] = {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            "sem": float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0,
            "n": float(arr.size),
        }
    return summary


def write_rows(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    keys: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8g}" if isinstance(v, float) else v for k, v in row.items()})


def build_plot_rows(
    representative_rows: List[Dict[str, object]],
    cohort_summary: Dict[str, Dict[str, float]],
    cohort_checkpoint: Path,
) -> List[Dict[str, object]]:
    metric_tags = {
        "port_anchor_error": "port",
        "propagation_residual": "prop.",
        "active_gradient_error": "grad.",
        "conductor_leakage": "leak.",
        "directional_coupling_proxy": "curl",
    }
    plot_rows: List[Dict[str, object]] = []
    for row in representative_rows:
        ablation = str(row["ablation"])
        cohort = cohort_summary.get(ablation, {})
        plot_rows.append(
            {
                "ablation": ablation,
                "label": str(row["label"]),
                "metric": str(row["primary_metric"]),
                "metric_tag": metric_tags.get(str(row["primary_metric"]), str(row["primary_metric"])),
                "representative": float(row["primary_relative_failure"]),
                "cohort_mean": float(cohort.get("mean", float("nan"))),
                "cohort_median": float(cohort.get("median", float("nan"))),
                "cohort_sem": float(cohort.get("sem", 0.0)),
                "cohort_std": float(cohort.get("std", 0.0)),
                "cohort_n": int(cohort.get("n", 0)),
                "cohort_checkpoint": str(cohort_checkpoint),
                "representative_source": str(row.get("full_source", "")),
                "generation": "representative diagnostic case plus labeled-cohort diagnostic mean",
            }
        )
    return plot_rows


def save_fig(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def plot_nested_bars(plot_rows: List[Dict[str, object]], base: Path) -> None:
    labels = []
    for row in plot_rows:
        ablation_label = str(row["label"]).replace("w/o ", "w/o\n")
        labels.append(f"{ablation_label}\n{row['metric_tag']}")
    rep = np.asarray([float(row["representative"]) for row in plot_rows], dtype=np.float32)
    cohort = np.asarray([float(row["cohort_mean"]) for row in plot_rows], dtype=np.float32)
    sem = np.asarray([float(row["cohort_sem"]) for row in plot_rows], dtype=np.float32)
    colors = ["#4C78A8", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#7F63B8"]
    x = np.arange(len(plot_rows), dtype=np.float32)
    finite_vals = np.concatenate([rep[np.isfinite(rep)], cohort[np.isfinite(cohort)]])
    ymax = 1.4 if finite_vals.size == 0 else max(1.4, min(float(np.nanmax(finite_vals + 0.0)) * 1.22, 9.0))

    fig, ax = plt.subplots(figsize=(4.75, 2.65), dpi=DPI)
    ax.axhline(1.0, color="#3B3B3B", lw=0.75, ls="--", alpha=0.72, zorder=0)
    for xi, rvalue, cvalue, csem, color in zip(x, rep, cohort, sem, colors):
        ax.bar(
            xi,
            min(float(rvalue), ymax * 0.98),
            width=0.62,
            color=color,
            alpha=0.28,
            edgecolor=color,
            linewidth=0.7,
            zorder=1,
        )
        ax.bar(
            xi,
            min(float(cvalue), ymax * 0.98),
            width=0.34,
            color=color,
            alpha=0.96,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        if math.isfinite(float(cvalue)) and math.isfinite(float(csem)) and csem > 0:
            ax.errorbar(
                [xi],
                [min(float(cvalue), ymax * 0.98)],
                yerr=[[min(float(csem), ymax * 0.16)], [min(float(csem), ymax * 0.16)]],
                fmt="none",
                ecolor="#1F2937",
                elinewidth=0.65,
                capsize=1.8,
                capthick=0.65,
                zorder=3,
            )
        ax.text(xi - 0.18, min(float(rvalue), ymax * 0.98) + ymax * 0.025, f"{rvalue:.1f}", ha="center", va="bottom", fontsize=5.8, color=color, alpha=0.75)
        ax.text(xi + 0.18, min(float(cvalue), ymax * 0.98) + ymax * 0.025, f"{cvalue:.1f}", ha="center", va="bottom", fontsize=5.8, color="#111827")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.1, linespacing=0.95)
    ax.set_ylabel("Relative failure score\n(Full SPhyR = 1)")
    ax.set_ylim(0.0, ymax)
    ax.grid(axis="y", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    rep_proxy = plt.Rectangle((0, 0), 1, 1, facecolor="#777777", alpha=0.28, edgecolor="#777777", linewidth=0.7)
    cohort_proxy = plt.Rectangle((0, 0), 1, 1, facecolor="#777777", alpha=0.96, edgecolor="white", linewidth=0.5)
    n_values = [int(row.get("cohort_n", 0)) for row in plot_rows]
    cohort_n = max(n_values) if n_values else 0
    ax.legend(
        [rep_proxy, cohort_proxy],
        ["Fig. 4a representative", f"Dataset mean (n={cohort_n})"],
        frameon=False,
        fontsize=6.5,
        loc="upper left",
        handlelength=1.4,
    )
    fig.subplots_adjust(bottom=0.30, left=0.12, right=0.995, top=0.97)
    save_fig(fig, base)


def main() -> None:
    args = parse_args()
    set_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    representative_rows = load_representative_rows(args.representative_json)
    sample_ids = load_registry_sample_ids()
    if not args.include_representative:
        sample_ids = [sid for sid in sample_ids if sid != int(args.representative_sample_id)]
    if args.max_cohort_samples and args.max_cohort_samples > 0:
        sample_ids = sample_ids[: int(args.max_cohort_samples)]
    cohort_rows, failures = compute_cohort_rows(sample_ids, args.cohort_checkpoint)
    cohort_summary = summarize_cohort(cohort_rows)
    plot_rows = build_plot_rows(representative_rows, cohort_summary, args.cohort_checkpoint)

    write_rows(cohort_rows, args.out_dir / "fig4b_nested_bar_cohort_per_sample_metrics.csv")
    write_rows(plot_rows, args.out_dir / "fig4b_nested_bar_values.csv")
    if failures:
        write_rows(failures, args.out_dir / "fig4b_nested_bar_cohort_failures.csv")
    plot_nested_bars(plot_rows, args.out_dir / "fig4b_nested_representative_vs_cohort_bars")
    metadata = {
        "representative_json": str(args.representative_json),
        "representative_sample_id": int(args.representative_sample_id),
        "cohort_checkpoint": str(args.cohort_checkpoint),
        "cohort_sample_ids": sample_ids,
        "num_cohort_samples_requested": len(sample_ids),
        "num_cohort_rows": len(cohort_rows),
        "num_failures": len(failures),
        "plot_values": plot_rows,
        "failures": failures,
        "note": (
            "Light bars use Fig. 4a representative diagnostic metrics. Dark bars use the "
            "same diagnostic metrics averaged over labeled registry samples with the cohort checkpoint."
        ),
    }
    (args.out_dir / "fig4b_nested_bar_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    readme = (
        "# Fig. 4b Nested Ablation Bars\n\n"
        "- Light wide bars: Fig. 4a representative diagnostic metrics.\n"
        "- Dark narrow bars: labeled-cohort mean under the same diagnostic metric definitions.\n"
        f"- Cohort checkpoint: `{args.cohort_checkpoint}`\n"
        f"- Cohort samples: `{len(sample_ids)}` requested, `{len(failures)}` failed.\n\n"
        "These are diagnostic failure-mode metrics, not six independently trained dataset-level ablation checkpoints.\n"
    )
    (args.out_dir / "README_nested_bars.md").write_text(readme, encoding="utf-8")
    print(args.out_dir)


if __name__ == "__main__":
    main()
