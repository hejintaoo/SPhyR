import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_field_validation import _build_model
from train_2d3d_hybrid import (
    HybridCollateFn,
    TUHH3DDataset,
    adapt_state_dict_for_excitation_channel,
    move_batch_to_device,
    split_indices,
)


def _read_last_epoch_metrics(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    last = rows[-1]
    out: Dict[str, float] = {}
    for key, value in last.items():
        try:
            out[key] = float(value)
        except Exception:
            pass
    return out


def _read_field_summary(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("summary_metrics", {})
    out: Dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, dict) and "mean" in value:
            try:
                out[key] = float(value["mean"])
            except Exception:
                pass
    try:
        out["num_eval_samples"] = float(data.get("num_eval_samples", 0))
    except Exception:
        pass
    return out


def _labeled_split_indices(dataset: TUHH3DDataset, split: str, train_ratio: float, val_ratio: float, seed: int) -> List[int]:
    labeled_indices: List[int] = []
    labeled_port_labels: List[int] = []
    for idx, record in enumerate(dataset.records):
        if dataset._has_field_label_for_record(record):  # type: ignore[attr-defined]
            labeled_indices.append(idx)
            labeled_port_labels.append(int(record["num_ports"]))
    if not labeled_indices:
        raise FileNotFoundError(f"No field labels found from {dataset.label_resolver.source_description()}")
    train_local, val_local, test_local = split_indices(
        len(labeled_indices),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
        stratified_labels=labeled_port_labels,
        stratified=True,
    )
    local_map = {
        "train": train_local,
        "val": val_local,
        "test": test_local,
        "all": list(range(len(labeled_indices))),
    }
    return [labeled_indices[i] for i in local_map[split]]


def _load_model(dataset: TUHH3DDataset, checkpoint: Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(args, dict):
        args = {}
    model = _build_model(dataset, args).to(device)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(f"Unsupported checkpoint format: {checkpoint}")
    incoming = adapt_state_dict_for_excitation_channel(model.state_dict(), ckpt["model"])
    model.load_state_dict(incoming, strict=False)
    model.eval()
    return model


def _field_region_stats(
    dataset: TUHH3DDataset,
    indices: List[int],
    checkpoint: Path,
    device: torch.device,
    batch_size: int = 1,
) -> Dict[str, float]:
    if not checkpoint.exists():
        return {}
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=HybridCollateFn(dataset.max_freq_len, dataset.max_target_dim),
    )
    model = _load_model(dataset, checkpoint, device)
    rows: List[Dict[str, float]] = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            field = model(batch)["field_pred"]
            field_abs = field.abs()
            port = (batch["images"][:, :, 1] > 0.5).float().unsqueeze(2)
            valid = batch["layer_mask"].float()[:, :, None, None, None]
            inside = port.expand_as(field) * valid.expand_as(field)
            outside = (1.0 - port).expand_as(field) * valid.expand_as(field)
            energy = field.pow(2)
            inside_count = inside.sum().clamp_min(1.0)
            outside_count = outside.sum().clamp_min(1.0)
            inside_e = (energy * inside).sum()
            outside_e = (energy * outside).sum()
            total_e = (inside_e + outside_e).clamp_min(1.0e-12)
            rows.append(
                {
                    "inside_abs_mean": float((field_abs * inside).sum().item() / inside_count.item()),
                    "outside_abs_mean": float((field_abs * outside).sum().item() / outside_count.item()),
                    "inside_energy_mean": float(inside_e.item() / inside_count.item()),
                    "outside_energy_mean": float(outside_e.item() / outside_count.item()),
                    "inside_energy_fraction": float((inside_e / total_e).item()),
                    "outside_energy_fraction": float((outside_e / total_e).item()),
                    "field_abs_max": float(field_abs.amax().item()),
                }
            )
    if not rows:
        return {}
    return {key: float(sum(row[key] for row in rows) / len(rows)) for key in rows[0]}


def _parse_items(values: str) -> List[str]:
    return [item.strip() for item in values.replace(";", ",").split(",") if item.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize lambda_field_to_s dose-search runs.")
    p.add_argument("--dataset_3d_dir", type=str, default=".\\dataset")
    p.add_argument("--dataset_3d_index", type=str, default=".\\dataset\\index.pt")
    p.add_argument("--field_label_registry", type=str, default=".\\field_label_registry_ref10GHz_v3.json")
    p.add_argument("--runs_root", type=str, default="runs\\hybrid_2d3d")
    p.add_argument("--field_validation_root", type=str, default="runs\\field_validation")
    p.add_argument("--run_names", type=str, required=True)
    p.add_argument("--lambdas", type=str, required=True)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    run_names = _parse_items(args.run_names)
    lambdas = _parse_items(args.lambdas)
    if len(run_names) != len(lambdas):
        raise ValueError("--run_names and --lambdas must have the same length")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TUHH3DDataset(
        dataset_dir=args.dataset_3d_dir,
        dataset_index=args.dataset_3d_index,
        field_label_registry=args.field_label_registry,
    )
    indices = _labeled_split_indices(dataset, args.split, args.train_ratio, args.val_ratio, args.seed)
    runs_root = Path(args.runs_root)
    field_root = Path(args.field_validation_root)

    rows: List[Dict[str, object]] = []
    for run_name, lam in zip(run_names, lambdas):
        run_dir = runs_root / run_name
        field_dir = field_root / f"{run_name}_fieldval_gtpixel_test"
        epoch_metrics = _read_last_epoch_metrics(run_dir / "metrics" / "epoch_metrics.csv")
        field_metrics = _read_field_summary(field_dir / "reports" / "field_validation_summary.json")
        region_stats = _field_region_stats(dataset, indices, run_dir / "checkpoints" / "model_best.pt", device=device)
        row: Dict[str, object] = {
            "run_name": run_name,
            "lambda_field_to_s": float(lam),
            "epoch": epoch_metrics.get("epoch", 0.0),
            "val_field_to_s_complex_loss": epoch_metrics.get("val_field_to_s_complex_loss", float("nan")),
            "val_field_to_s_loss": epoch_metrics.get("val_field_to_s_loss", float("nan")),
            "val_field_complex_loss": epoch_metrics.get("val_field_complex_loss", float("nan")),
            "val_labeled_field_loss": epoch_metrics.get("val_labeled_field_loss", float("nan")),
            "val_s_rmse_complex": epoch_metrics.get("val_s_rmse_complex", float("nan")),
            "test_field_ssim_4ch_norm": field_metrics.get("field_ssim_4ch_norm", float("nan")),
            "test_ez_mag_pearson": field_metrics.get("ez_mag_pearson", float("nan")),
            "test_ez_mag_ssim_norm": field_metrics.get("ez_mag_ssim_norm", float("nan")),
            "test_ez_hotspot_iou_top10": field_metrics.get("ez_hotspot_iou_top10", float("nan")),
            "test_hy_mag_pearson": field_metrics.get("hy_mag_pearson", float("nan")),
            "test_s_s_rmse_complex": field_metrics.get("s_s_rmse_complex", float("nan")),
            "inside_abs_mean": region_stats.get("inside_abs_mean", float("nan")),
            "outside_abs_mean": region_stats.get("outside_abs_mean", float("nan")),
            "inside_energy_mean": region_stats.get("inside_energy_mean", float("nan")),
            "outside_energy_mean": region_stats.get("outside_energy_mean", float("nan")),
            "outside_energy_fraction": region_stats.get("outside_energy_fraction", float("nan")),
            "num_eval_samples": field_metrics.get("num_eval_samples", float(len(indices))),
        }
        rows.append(row)

    if rows:
        base_outside = rows[0].get("outside_abs_mean")
        if isinstance(base_outside, float):
            for row in rows:
                value = row.get("outside_abs_mean")
                if isinstance(value, float):
                    row["outside_abs_delta_vs_first"] = value - base_outside

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "dose_matrix_summary.csv"
    json_path = out_dir / "dose_matrix_summary.json"
    md_path = out_dir / "dose_matrix_summary.md"

    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = ["# field-to-S 剂量梯度搜索汇总", ""]
    md_lines.append(f"- split: `{args.split}`")
    md_lines.append(f"- field labels evaluated: `{len(indices)}`")
    md_lines.append("")
    keys = [
        "lambda_field_to_s",
        "epoch",
        "val_field_to_s_complex_loss",
        "val_field_complex_loss",
        "test_field_ssim_4ch_norm",
        "test_ez_mag_pearson",
        "test_ez_hotspot_iou_top10",
        "outside_abs_mean",
        "outside_abs_delta_vs_first",
    ]
    md_lines.append("| run | " + " | ".join(keys) + " |")
    md_lines.append("| --- | " + " | ".join(["---:"] * len(keys)) + " |")
    for row in rows:
        vals = []
        for key in keys:
            value = row.get(key, "")
            if isinstance(value, float):
                vals.append(f"{value:.6g}")
            else:
                vals.append(str(value))
        md_lines.append(f"| `{row['run_name']}` | " + " | ".join(vals) + " |")
    md_lines.append("")
    md_lines.append("## 判读")
    md_lines.append("")
    md_lines.append("- `val_field_to_s_complex_loss` 越低，说明场到端口散射剖面更贴近目标。")
    md_lines.append("- `test_field_ssim_4ch_norm` 和 `test_ez_mag_pearson` 用来观察场图是否被拉坏。")
    md_lines.append("- `outside_abs_mean` 用来监控端口外区域是否被整体抬亮。")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[dose-summary] wrote {csv_path}")
    print(f"[dose-summary] wrote {md_path}")


if __name__ == "__main__":
    main()
