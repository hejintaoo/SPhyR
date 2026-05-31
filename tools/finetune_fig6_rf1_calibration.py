import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_2d3d_hybrid as hybrid  # noqa: E402
from tools import predict_diff_si_link_test_gallery as gallery  # noqa: E402


DEFAULT_DATASET = REPO_ROOT / "fig6_rf1_control_work_20260527"
DEFAULT_FIELD_LABEL_DIR = DEFAULT_DATASET / "field_labels"
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "final"
    / "multiport_pec_projection_20260522"
    / "stage2_soft_hotspot_pec_projection_train_r4"
    / "checkpoints"
    / "model_best_recon.pt"
)
DEFAULT_OUT_DIR = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "fig6_rf1_control_calibration_20260527"
)


def _infer_checkpoint_target_dim(state_dict: Dict[str, torch.Tensor], fallback: int) -> int:
    bias = state_dict.get("s_decoder.2.bias")
    if torch.is_tensor(bias) and bias.ndim == 1:
        return int(bias.shape[0])
    weight = state_dict.get("s_decoder.2.weight")
    if torch.is_tensor(weight) and weight.ndim == 2:
        return int(weight.shape[0])
    return int(fallback)


def _pair_magnitude(field: torch.Tensor, start: int) -> torch.Tensor:
    return torch.sqrt(field[:, :, start].pow(2) + field[:, :, start + 1].pow(2) + 1.0e-12)


def _gradient_loss(pred: torch.Tensor, target: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    if active.shape[-2:] != pred.shape[-2:]:
        active = active.expand_as(pred)
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    active_dx = active[..., :, 1:] * active[..., :, :-1]
    active_dy = active[..., 1:, :] * active[..., :-1, :]
    loss_dx = ((pred_dx - target_dx).pow(2) * active_dx).sum() / active_dx.sum().clamp_min(1.0)
    loss_dy = ((pred_dy - target_dy).pow(2) * active_dy).sum() / active_dy.sum().clamp_min(1.0)
    return loss_dx + loss_dy


def _field_losses(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    spatial = float(pred.shape[-1] * pred.shape[-2])
    active = mask.expand_as(pred)
    complex_loss = ((pred - target).pow(2) * active).sum() / active.sum().mul(spatial).clamp_min(1.0)

    pair_losses: List[torch.Tensor] = []
    grad_losses: List[torch.Tensor] = []
    for start in (0, 2):
        pred_mag = _pair_magnitude(pred, start)
        target_mag = _pair_magnitude(target, start)
        pair_active = (mask[:, :, start, 0, 0] > 0).to(pred.dtype).unsqueeze(-1).unsqueeze(-1)
        pair_losses.append(((pred_mag - target_mag).pow(2) * pair_active).sum() / pair_active.sum().mul(spatial).clamp_min(1.0))
        grad_losses.append(_gradient_loss(pred_mag, target_mag, pair_active))
    mag_loss = torch.stack(pair_losses).mean()
    grad_loss = torch.stack(grad_losses).mean()
    return {"complex": complex_loss, "magnitude": mag_loss, "gradient": grad_loss}


def _save_checkpoint(path: Path, model: torch.nn.Module, cfg: Dict[str, object], metadata: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": cfg, **metadata}, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Few-shot calibrate SPhyR on the RF1 Fig.6 control board.")
    parser.add_argument("--dataset_dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--field_label_dir", type=Path, default=DEFAULT_FIELD_LABEL_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--lr", type=float, default=7.5e-5)
    parser.add_argument("--weight_decay", type=float, default=1.0e-6)
    parser.add_argument("--lambda_mag", type=float, default=1.0)
    parser.add_argument("--lambda_grad", type=float, default=0.35)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    hybrid.configure_known_warnings()
    device = torch.device(str(args.device))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("args", {})
    if not isinstance(cfg, dict):
        cfg = {}
    cfg = dict(cfg)
    cfg["field_label_normalization"] = "group"
    state_dict = checkpoint["model"]

    dataset = hybrid.TUHH3DDataset(
        dataset_dir=str(args.dataset_dir),
        field_label_dir=str(args.field_label_dir),
        field_label_normalization="group",
    )
    checkpoint_target_dim = _infer_checkpoint_target_dim(state_dict, int(dataset.max_target_dim))
    dataset.max_target_dim = checkpoint_target_dim
    item = dataset[0]
    if item.get("field_label") is None:
        raise RuntimeError("RF1 calibration sample has no field label.")

    model = gallery._build_model(dataset, cfg, device)
    model.load_state_dict(state_dict, strict=True)
    model.train()

    collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    batch = hybrid.move_batch_to_device(collate([item]), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay), foreach=False)

    metrics_path = args.out_dir / "metrics" / "rf1_calibration_history.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    history: List[Dict[str, float]] = []

    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "total", "complex", "magnitude", "gradient"])
        writer.writeheader()
        for step in range(1, int(args.steps) + 1):
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            layer_count = int(batch["num_layers"][0].item())
            pred = output["field_pred"][:, :layer_count]
            target = batch["field_labels"][:, :layer_count]
            mask = batch["field_label_mask"][:, :layer_count]
            losses = _field_losses(pred, target, mask)
            total = losses["complex"] + float(args.lambda_mag) * losses["magnitude"] + float(args.lambda_grad) * losses["gradient"]
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            row = {
                "step": float(step),
                "total": float(total.detach().cpu().item()),
                "complex": float(losses["complex"].detach().cpu().item()),
                "magnitude": float(losses["magnitude"].detach().cpu().item()),
                "gradient": float(losses["gradient"].detach().cpu().item()),
            }
            writer.writerow(row)
            handle.flush()
            history.append(row)
            if row["total"] < best_loss:
                best_loss = row["total"]
                _save_checkpoint(
                    args.out_dir / "checkpoints" / "model_best_recon.pt",
                    model,
                    cfg,
                    {
                        "epoch": step,
                        "best_metric": "rf1_calibration_total",
                        "best_score": best_loss,
                        "calibration": {
                            "mode": "single_board_fewshot_calibration",
                            "source_checkpoint": str(args.checkpoint),
                            "dataset_dir": str(args.dataset_dir),
                            "field_label_dir": str(args.field_label_dir),
                            "steps": int(args.steps),
                            "lr": float(args.lr),
                        },
                    },
                )
            if step == 1 or step % int(args.log_every) == 0 or step == int(args.steps):
                print(
                    f"step {step:04d}/{int(args.steps):04d} "
                    f"loss={row['total']:.6f} complex={row['complex']:.6f} "
                    f"mag={row['magnitude']:.6f} grad={row['gradient']:.6f}",
                    flush=True,
                )

    _save_checkpoint(
        args.out_dir / "checkpoints" / "model_last.pt",
        model,
        cfg,
        {
            "epoch": int(args.steps),
            "best_metric": "rf1_calibration_total",
            "best_score": best_loss,
            "calibration": {
                "mode": "single_board_fewshot_calibration",
                "source_checkpoint": str(args.checkpoint),
                "dataset_dir": str(args.dataset_dir),
                "field_label_dir": str(args.field_label_dir),
                "steps": int(args.steps),
                "lr": float(args.lr),
            },
        },
    )
    summary = {
        "source_checkpoint": str(args.checkpoint),
        "best_checkpoint": str(args.out_dir / "checkpoints" / "model_best_recon.pt"),
        "last_checkpoint": str(args.out_dir / "checkpoints" / "model_last.pt"),
        "metrics_csv": str(metrics_path),
        "steps": int(args.steps),
        "best_loss": best_loss,
        "initial_loss": history[0]["total"] if history else None,
        "final_loss": history[-1]["total"] if history else None,
    }
    reports_dir = args.out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "rf1_calibration_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
