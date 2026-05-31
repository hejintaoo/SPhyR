import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional


def load_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def as_float(value: object) -> float:
    try:
        if value is None:
            return float("nan")
        return float(value)
    except Exception:
        return float("nan")


def fmt(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return ""
    return f"{value:.6g}"


def best_epoch_from_csv(path: Path, metric_name: str) -> Optional[int]:
    if not path.exists() or not metric_name:
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or metric_name not in rows[0]:
        return None
    best_epoch: Optional[int] = None
    best_value = float("inf")
    for row in rows:
        value = as_float(row.get(metric_name))
        if math.isnan(value):
            continue
        if value < best_value:
            best_value = value
            best_epoch = int(float(row.get("epoch", 0) or 0))
    return best_epoch


def level_lookup(matrix_manifest: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for item in matrix_manifest.get("levels", []):
        if isinstance(item, dict):
            out[str(item.get("level"))] = item
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize sparse visible-label baseline vs bridge runs.")
    p.add_argument("--matrix_manifest", type=str, required=True)
    p.add_argument("--run_plan", type=str, required=True)
    p.add_argument("--runs_root", type=str, default="runs/hybrid_2d3d")
    p.add_argument("--out_dir", type=str, default="")
    args = p.parse_args()

    matrix_manifest_path = Path(args.matrix_manifest)
    run_plan_path = Path(args.run_plan)
    matrix_manifest = load_json(matrix_manifest_path)
    run_plan = load_json(run_plan_path)
    levels = level_lookup(matrix_manifest)

    out_dir = Path(args.out_dir) if args.out_dir else run_plan_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_root = Path(args.runs_root)

    rows: List[Dict[str, object]] = []
    for item in run_plan.get("runs", []):
        if not isinstance(item, dict):
            continue
        level = str(item.get("level", ""))
        arm = str(item.get("arm", ""))
        run_name = str(item.get("run_name", ""))
        run_dir = runs_root / run_name
        run_cfg = load_json(run_dir / "reports" / "run_config.json")
        sampling = load_json(run_dir / "reports" / "labeled_sampling.json")
        test_metrics = load_json(run_dir / "metrics" / "test_metrics.json")
        test_labeled = load_json(run_dir / "metrics" / "test_labeled_field_view_metrics.json")
        best_metric = str(run_cfg.get("best_metric", item.get("best_metric", "val_joint_score")))
        best_epoch = best_epoch_from_csv(run_dir / "metrics" / "epoch_metrics.csv", best_metric)
        level_meta = levels.get(level, {})

        rows.append(
            {
                "level": level,
                "arm": arm,
                "lambda_field_to_s": item.get("lambda_field_to_s", run_cfg.get("lambda_field_to_s", "")),
                "run_name": run_name,
                "status": "complete" if test_metrics else "missing",
                "best_metric": best_metric,
                "best_epoch": best_epoch if best_epoch is not None else "",
                "requested_visible_boards": level_meta.get("requested_visible_board_count", ""),
                "actual_visible_boards": level_meta.get("actual_visible_board_count", ""),
                "eligible_visible_boards": level_meta.get("eligible_visible_board_count", ""),
                "visible_ratio": level_meta.get("ratio_of_eligible_visible_boards", ""),
                "train_field_views": sampling.get("num_field_views", ""),
                "val_field_views": sampling.get("num_val_field_views", ""),
                "test_field_views": sampling.get("num_test_field_views", ""),
                "test_s_rmse_complex": test_metrics.get("s_rmse_complex", ""),
                "test_field_loss": test_metrics.get("field_loss", ""),
                "test_labeled_field_loss": test_labeled.get("field_loss", ""),
                "test_labeled_field_complex_loss": test_labeled.get("field_complex_loss", ""),
                "test_labeled_field_mag_loss": test_labeled.get("field_mag_loss", ""),
                "test_labeled_field_corr_loss": test_labeled.get("field_corr_loss", ""),
                "test_labeled_s_rmse_complex": test_labeled.get("s_rmse_complex", ""),
                "registry": item.get("field_label_registry", ""),
            }
        )

    fieldnames = [
        "level",
        "arm",
        "lambda_field_to_s",
        "run_name",
        "status",
        "best_metric",
        "best_epoch",
        "requested_visible_boards",
        "actual_visible_boards",
        "eligible_visible_boards",
        "visible_ratio",
        "train_field_views",
        "val_field_views",
        "test_field_views",
        "test_s_rmse_complex",
        "test_field_loss",
        "test_labeled_field_loss",
        "test_labeled_field_complex_loss",
        "test_labeled_field_mag_loss",
        "test_labeled_field_corr_loss",
        "test_labeled_s_rmse_complex",
        "registry",
    ]
    csv_path = out_dir / "visible_field_label_matrix_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    md_lines = [
        "# Visible Field Label Matrix Summary",
        "",
        "| Level | Arm | Visible boards | lambda_field_to_s | Best epoch | Test labeled field loss | Test S RMSE | Run |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        visible = row.get("actual_visible_boards", "")
        eligible = row.get("eligible_visible_boards", "")
        visible_text = f"{visible}/{eligible}" if visible != "" and eligible != "" else ""
        md_lines.append(
            "| {level} | {arm} | {visible} | {lam} | {epoch} | {field} | {srmse} | `{run}` |".format(
                level=row.get("level", ""),
                arm=row.get("arm", ""),
                visible=visible_text,
                lam=row.get("lambda_field_to_s", ""),
                epoch=row.get("best_epoch", ""),
                field=fmt(as_float(row.get("test_labeled_field_loss"))),
                srmse=fmt(as_float(row.get("test_s_rmse_complex"))),
                run=row.get("run_name", ""),
            )
        )
    md_path = out_dir / "visible_field_label_matrix_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"summary_csv: {csv_path.resolve()}")
    print(f"summary_md: {md_path.resolve()}")


if __name__ == "__main__":
    main()
