import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from run_field_validation import _build_model
from train_2d3d_hybrid import (
    HybridCollateFn,
    TUHH3DDataset,
    adapt_state_dict_for_excitation_channel,
    configure_known_warnings,
    field_to_s_modal_proxy_loss,
    move_batch_to_device,
    split_indices,
    _decode_port_direction_signs,
)


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _default_out_dir(checkpoint: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("runs") / "field_to_s_loss_probe" / f"{checkpoint.parent.parent.name}_{stamp}"


def _load_model(dataset: TUHH3DDataset, checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(ckpt_args, dict):
        ckpt_args = {}
    model = _build_model(dataset, ckpt_args).to(device)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(f"Unsupported checkpoint format: {checkpoint_path}")
    incoming_sd = adapt_state_dict_for_excitation_channel(model.state_dict(), ckpt["model"])
    load_stats = model.load_state_dict(incoming_sd, strict=False)
    missing = list(getattr(load_stats, "missing_keys", []))
    unexpected = list(getattr(load_stats, "unexpected_keys", []))
    if missing or unexpected:
        print(f"[probe] checkpoint loaded strict=False; missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    model.eval()
    return model, ckpt_args


def _labeled_split_indices(
    dataset: TUHH3DDataset,
    split: str,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> List[int]:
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
    split_local_map = {
        "train": train_local,
        "val": val_local,
        "test": test_local,
        "all": list(range(len(labeled_indices))),
    }
    return [labeled_indices[i] for i in split_local_map[split]]


def _field_to_s_loss(
    model,
    field_pred: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    default_ref_freq_hz: float,
    mag_weight: float,
    incident_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
    port_summary = model._build_port_summary(
        field_pred=field_pred,
        port=batch["images"][:, :, 1],
        per_port_masks=batch["per_port_masks"],
        per_port_valid_mask=batch["per_port_valid_mask"],
        per_port_source_flags=batch["per_port_source_flags"],
    )
    per_port_field = port_summary["per_port_field"]
    loss, metrics = field_to_s_modal_proxy_loss(
        per_port_field=per_port_field,
        per_port_masks=batch["per_port_masks"],
        s_true=batch["targets"],
        target_mask=batch["target_mask"],
        freqs=batch["freqs"],
        freq_mask=batch["freq_mask"],
        num_ports=batch["num_ports"],
        layer_mask=batch["layer_mask"],
        per_port_valid_mask=batch["per_port_valid_mask"],
        per_port_direction_codes=batch["per_port_direction_codes"],
        label_excitation_ports=batch["label_excitation_ports"],
        label_reference_freq_hz=batch["label_reference_freq_hz"],
        has_explicit_excitation=batch.get("has_explicit_excitation"),
        default_ref_freq_hz=default_ref_freq_hz,
        mag_weight=mag_weight,
        incident_weight=incident_weight,
    )
    return loss, metrics, per_port_field


def _select_profile_sample(
    batch: Dict[str, torch.Tensor],
    per_port_field: torch.Tensor,
    default_ref_freq_hz: float,
) -> Optional[int]:
    bsz = int(per_port_field.shape[0])
    max_ports = int(per_port_field.shape[2]) if per_port_field.ndim >= 3 else 0
    for i in range(bsz):
        if "has_explicit_excitation" in batch and not bool(batch["has_explicit_excitation"][i].item()):
            continue
        n = int(batch["num_ports"][i].item())
        n = min(
            n,
            max_ports,
            int(batch["per_port_masks"].shape[1]),
            int(batch["per_port_valid_mask"].shape[1]),
            int(batch["per_port_direction_codes"].shape[1]),
        )
        if n <= 1:
            continue
        src_idx = int(batch["label_excitation_ports"][i].item()) - 1
        if src_idx < 0 or src_idx >= n:
            continue
        valid_ports = batch["per_port_valid_mask"][i, :n] > 0.5
        if not bool(valid_ports[src_idx].item()) or int(valid_ports.sum().item()) < 1:
            continue
        valid_layers = batch["layer_mask"][i] > 0.5
        if int(valid_layers.sum().item()) < 1:
            continue
        valid_freq_idx = torch.where(batch["freq_mask"][i])[0]
        if valid_freq_idx.numel() < 1:
            continue
        ref_hz = float(default_ref_freq_hz)
        candidate = float(batch["label_reference_freq_hz"][i].item())
        if math.isfinite(candidate) and candidate > 1.0:
            ref_hz = candidate
        ref_pos = torch.argmin(torch.abs(batch["freqs"][i, valid_freq_idx] - ref_hz))
        freq_idx = int(valid_freq_idx[ref_pos].item())
        need = 2 * n * n
        if int(batch["targets"].shape[-1]) < need or int(batch["target_mask"].shape[-1]) < need:
            continue
        mask_flat = batch["target_mask"][i, freq_idx, :need].reshape(n * n, 2) > 0.5
        mask_mat = mask_flat.all(dim=-1).reshape(n, n)
        if int((valid_ports & mask_mat[:, src_idx]).sum().item()) < 1:
            continue
        return i
    return None


def _norm_profile(values: torch.Tensor) -> torch.Tensor:
    values = values.clamp_min(0.0)
    return values / values.sum().clamp_min(1.0e-8)


def _compute_port_profiles(
    batch: Dict[str, torch.Tensor],
    per_port_field: torch.Tensor,
    sample_idx: int,
    default_ref_freq_hz: float,
) -> Dict[str, object]:
    i = int(sample_idx)
    n = int(batch["num_ports"][i].item())
    n = min(
        n,
        int(per_port_field.shape[2]),
        int(batch["per_port_masks"].shape[1]),
        int(batch["per_port_valid_mask"].shape[1]),
        int(batch["per_port_direction_codes"].shape[1]),
    )
    src_idx = int(batch["label_excitation_ports"][i].item()) - 1
    valid_ports = batch["per_port_valid_mask"][i, :n] > 0.5
    valid_layers = batch["layer_mask"][i] > 0.5
    valid_freq_idx = torch.where(batch["freq_mask"][i])[0]
    ref_hz = float(default_ref_freq_hz)
    candidate = float(batch["label_reference_freq_hz"][i].item())
    if math.isfinite(candidate) and candidate > 1.0:
        ref_hz = candidate
    ref_pos = torch.argmin(torch.abs(batch["freqs"][i, valid_freq_idx] - ref_hz))
    freq_idx = int(valid_freq_idx[ref_pos].item())

    flat = batch["targets"][i, freq_idx, : 2 * n * n].float().reshape(n * n, 2)
    s_mat = torch.complex(flat[:, 0], flat[:, 1]).reshape(n, n)
    mask_flat = batch["target_mask"][i, freq_idx, : 2 * n * n].reshape(n * n, 2) > 0.5
    mask_mat = mask_flat.all(dim=-1).reshape(n, n)
    col_valid = valid_ports & mask_mat[:, src_idx]

    field = per_port_field[i, valid_layers, :n, :].float()
    port_area = batch["per_port_masks"][i, :n].float().sum(dim=(-1, -2)).clamp_min(1.0)
    field_coeff = field * torch.sqrt(port_area).to(device=field.device, dtype=field.dtype).view(1, n, 1)
    e_like = torch.complex(field_coeff[..., 0], field_coeff[..., 1])
    h_like = torch.complex(field_coeff[..., 2], field_coeff[..., 3])
    polarity, flow = _decode_port_direction_signs(batch["per_port_direction_codes"][i, :n].to(field.device))
    polarity = polarity.to(device=field.device, dtype=field.dtype)
    flow = flow.to(device=field.device, dtype=field.dtype)
    e_wave = e_like * polarity.view(1, n)
    h_wave = h_like * flow.view(1, n)
    pred_b = (0.5 * (e_wave - h_wave)).mean(dim=0)
    pred_a_energy = torch.mean(torch.abs(0.5 * (e_wave + h_wave)).pow(2), dim=0)
    target_b = s_mat[:, src_idx]

    pred_profile = _norm_profile(torch.abs(pred_b[col_valid]).pow(2))
    target_profile = _norm_profile(torch.abs(target_b[col_valid]).pow(2))
    incident_profile = _norm_profile(pred_a_energy[valid_ports])
    valid_port_ids = torch.where(valid_ports)[0]
    col_port_ids = torch.where(col_valid)[0]
    overlap = torch.sum(torch.sqrt(pred_profile * target_profile)).item()
    mae = torch.mean(torch.abs(pred_profile - target_profile)).item()

    return {
        "sample_idx": i,
        "sim_id": int(batch["sim_ids"][i].item()),
        "num_ports": n,
        "source_port": int(src_idx + 1),
        "freq_hz": float(batch["freqs"][i, freq_idx].detach().cpu().item()),
        "valid_ports": [int(x + 1) for x in valid_port_ids.detach().cpu().tolist()],
        "column_ports": [int(x + 1) for x in col_port_ids.detach().cpu().tolist()],
        "pred_profile": pred_profile.detach().cpu().numpy().astype(float).tolist(),
        "target_profile": target_profile.detach().cpu().numpy().astype(float).tolist(),
        "incident_profile": incident_profile.detach().cpu().numpy().astype(float).tolist(),
        "profile_mae": float(mae),
        "profile_overlap": float(overlap),
    }


def _plot_profiles(before: Dict[str, object], after: Dict[str, object], save_path: Path) -> None:
    ports = [int(x) for x in after["column_ports"]]
    x = np.arange(len(ports))
    target = np.asarray(after["target_profile"], dtype=float)
    pred_before = np.asarray(before["pred_profile"], dtype=float)
    pred_after = np.asarray(after["pred_profile"], dtype=float)

    fig, ax = plt.subplots(figsize=(max(8.0, 0.35 * len(ports)), 4.8))
    ax.plot(x, target, marker="o", lw=2.0, label="target |S[:,src]|^2 profile")
    ax.plot(x, pred_before, marker="s", lw=1.6, label="pred before")
    ax.plot(x, pred_after, marker="^", lw=1.6, label="pred after")
    ax.set_xticks(x)
    ax.set_xticklabels([str(p) for p in ports], rotation=45, ha="right")
    ax.set_xlabel("Port")
    ax.set_ylabel("Normalized scattering energy")
    ax.set_title(
        f"field-to-S proxy probe: sim={after['sim_id']}, src={after['source_port']}, "
        f"freq={float(after['freq_hz']) / 1.0e9:.3f} GHz"
    )
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Single-loss probe for field_to_s_modal_proxy_loss.")
    p.add_argument("--dataset_3d_dir", type=str, default=".\\dataset")
    p.add_argument("--dataset_3d_index", type=str, default=".\\dataset\\index.pt")
    p.add_argument("--field_label_registry", type=str, default=".\\field_label_registry_ref10GHz_v3.json")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=".\\runs\\hybrid_2d3d\\multiport_v3_clean_portwave_baseline_ga4_20260502\\checkpoints\\model_best.pt",
    )
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--lambda_field_to_s", type=float, default=1.0)
    p.add_argument("--field_to_s_mag_weight", type=float, default=0.25)
    p.add_argument("--field_to_s_incident_weight", type=float, default=0.25)
    p.add_argument("--default_ref_freq_ghz", type=float, default=10.0)
    p.add_argument("--out_dir", type=str, default="")
    args = p.parse_args()

    configure_known_warnings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint)
    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir(checkpoint_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = TUHH3DDataset(
        dataset_dir=args.dataset_3d_dir,
        dataset_index=args.dataset_3d_index,
        field_label_registry=args.field_label_registry,
    )
    chosen_indices = _labeled_split_indices(
        dataset=dataset,
        split=args.split,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    if not chosen_indices:
        raise RuntimeError(f"No labeled samples landed in split={args.split}")

    loader = DataLoader(
        Subset(dataset, chosen_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim),
    )
    model, ckpt_args = _load_model(dataset, checkpoint_path, device)
    for param in model.parameters():
        param.requires_grad_(False)

    default_ref_freq_hz = float(args.default_ref_freq_ghz) * 1.0e9
    selected_batch: Optional[Dict[str, torch.Tensor]] = None
    selected_out: Optional[Dict[str, torch.Tensor]] = None
    selected_metrics: Optional[Dict[str, float]] = None
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            out = model(batch)
            loss, metrics, per_port_field = _field_to_s_loss(
                model=model,
                field_pred=out["field_pred"],
                batch=batch,
                default_ref_freq_hz=default_ref_freq_hz,
                mag_weight=float(args.field_to_s_mag_weight),
                incident_weight=float(args.field_to_s_incident_weight),
            )
            if float(metrics.get("field_to_s_samples", 0.0)) > 0 and torch.isfinite(loss):
                selected_batch = batch
                selected_out = out
                selected_metrics = metrics
                break

    if selected_batch is None or selected_out is None:
        raise RuntimeError("Could not find a batch that activates field_to_s_modal_proxy_loss.")

    field_var = torch.nn.Parameter(selected_out["field_pred"].detach().clone())
    optimizer = torch.optim.Adam([field_var], lr=float(args.lr))

    initial_loss, initial_metrics, initial_per_port = _field_to_s_loss(
        model=model,
        field_pred=field_var,
        batch=selected_batch,
        default_ref_freq_hz=default_ref_freq_hz,
        mag_weight=float(args.field_to_s_mag_weight),
        incident_weight=float(args.field_to_s_incident_weight),
    )
    profile_idx = _select_profile_sample(selected_batch, initial_per_port, default_ref_freq_hz)
    if profile_idx is None:
        raise RuntimeError("Selected batch has loss but no profile sample; this should not happen.")
    before_profile = _compute_port_profiles(selected_batch, initial_per_port, profile_idx, default_ref_freq_hz)

    rows: List[Dict[str, object]] = []
    for step in range(int(args.steps) + 1):
        optimizer.zero_grad(set_to_none=True)
        raw_loss, metrics, per_port_field = _field_to_s_loss(
            model=model,
            field_pred=field_var,
            batch=selected_batch,
            default_ref_freq_hz=default_ref_freq_hz,
            mag_weight=float(args.field_to_s_mag_weight),
            incident_weight=float(args.field_to_s_incident_weight),
        )
        loss = float(args.lambda_field_to_s) * raw_loss
        if step < int(args.steps):
            loss.backward()
            grad_norm = float(field_var.grad.detach().norm().item()) if field_var.grad is not None else 0.0
            optimizer.step()
        else:
            grad_norm = 0.0

        rows.append(
            {
                "step": step,
                "loss": float(loss.detach().item()),
                "raw_field_to_s_loss": float(raw_loss.detach().item()),
                "field_to_s_samples": float(metrics.get("field_to_s_samples", 0.0)),
                "field_to_s_complex_loss": float(metrics.get("field_to_s_complex_loss", 0.0)),
                "field_to_s_mag_mae": float(metrics.get("field_to_s_mag_mae", 0.0)),
                "field_to_s_incident_mae": float(metrics.get("field_to_s_incident_mae", 0.0)),
                "field_to_s_overlap": float(metrics.get("field_to_s_overlap", 0.0)),
                "grad_norm": grad_norm,
                "field_abs_max": float(field_var.detach().abs().amax().item()),
            }
        )

    final_loss, final_metrics, final_per_port = _field_to_s_loss(
        model=model,
        field_pred=field_var,
        batch=selected_batch,
        default_ref_freq_hz=default_ref_freq_hz,
        mag_weight=float(args.field_to_s_mag_weight),
        incident_weight=float(args.field_to_s_incident_weight),
    )
    after_profile = _compute_port_profiles(selected_batch, final_per_port, profile_idx, default_ref_freq_hz)

    csv_path = out_dir / "loss_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _plot_profiles(before_profile, after_profile, out_dir / "port_profile_before_after.png")

    summary = {
        "checkpoint": str(checkpoint_path.resolve()),
        "dataset_3d_dir": str(Path(args.dataset_3d_dir).resolve()),
        "dataset_3d_index": str(Path(args.dataset_3d_index).resolve()),
        "field_label_registry": str(Path(args.field_label_registry).resolve()),
        "split": args.split,
        "batch_size": int(args.batch_size),
        "steps": int(args.steps),
        "lr": float(args.lr),
        "lambda_field_to_s": float(args.lambda_field_to_s),
        "field_to_s_mag_weight": float(args.field_to_s_mag_weight),
        "field_to_s_incident_weight": float(args.field_to_s_incident_weight),
        "default_ref_freq_hz": default_ref_freq_hz,
        "device": str(device),
        "checkpoint_stage2_boundary_mode": str(ckpt_args.get("stage2_boundary_mode", "")),
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "initial_loss": float(initial_loss.detach().item()),
        "final_loss": float(final_loss.detach().item()),
        "before_profile": before_profile,
        "after_profile": after_profile,
        "loss_curve_csv": str(csv_path),
        "profile_plot": str(out_dir / "port_profile_before_after.png"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")

    print(f"[probe] out_dir={out_dir}")
    print(
        "[probe] field_to_s_loss "
        f"{summary['initial_loss']:.6g} -> {summary['final_loss']:.6g}; "
        f"overlap {before_profile['profile_overlap']:.6g} -> {after_profile['profile_overlap']:.6g}; "
        f"profile_mae {before_profile['profile_mae']:.6g} -> {after_profile['profile_mae']:.6g}"
    )


if __name__ == "__main__":
    main()
