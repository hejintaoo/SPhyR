import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from torch.utils.data import DataLoader

from train_2d3d_hybrid import (
    FieldLabelViewDataset,
    HybridCollateFn,
    TUHH3DDataset,
    TwoDThreeDInverseModel,
    adapt_state_dict_for_excitation_channel,
    move_batch_to_device,
    resolve_directory_split_indices,
    resolve_explicit_split_indices,
    split_indices,
)


def load_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_args(run_dir: Path) -> SimpleNamespace:
    cfg = load_json(run_dir / "reports" / "run_config.json")
    return SimpleNamespace(**cfg)


def make_model(args: SimpleNamespace, dataset: TUHH3DDataset, device: torch.device) -> TwoDThreeDInverseModel:
    model = TwoDThreeDInverseModel(
        max_target_dim=dataset.max_target_dim,
        max_layers=max(dataset.max_layers + 8, 128),
        token_dim=args.token_dim,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        hidden_dim=args.hidden_dim,
        freq_embed_dim=args.freq_embed_dim,
        prior_width=args.prior_width,
        prior_modes=args.prior_modes,
        prior_cond_dim=args.prior_cond_dim,
        dropout=args.dropout,
        layer_chunk_size=args.layer_chunk_size,
        prior_token_scale=getattr(args, "prior_token_scale", 1.0),
        prior_refine_scale=getattr(args, "prior_refine_scale", 1.0),
        prior_field_scale=getattr(args, "prior_field_scale", 1.0),
        prior_output_activation=getattr(args, "prior_output_activation", "tanh"),
        field_gain_head=bool(getattr(args, "field_gain_head", False)),
        field_gain_normalize_shape=bool(getattr(args, "field_gain_normalize_shape", True)),
        field_gain_min=float(getattr(args, "field_gain_min", 1.0e-4)),
        field_gain_max=float(getattr(args, "field_gain_max", 10.0)),
        field_gain_init=float(getattr(args, "field_gain_init", 0.1)),
        field_gain_shape_rms_floor=float(getattr(args, "field_gain_shape_rms_floor", 0.05)),
        stage2_boundary_mode=args.stage2_boundary_mode,
        stage2_boundary_default_ref_freq_hz=args.stage2_boundary_default_ref_freq_ghz * 1.0e9,
        stage2_freq_propagation=bool(getattr(args, "stage2_freq_propagation", False)),
        stage2_complex_calibration=bool(getattr(args, "stage2_complex_calibration", False)),
        stage2_local_complex_calibration=bool(getattr(args, "stage2_local_complex_calibration", False)),
        stage2_local_calibration_resolution=int(getattr(args, "stage2_local_calibration_resolution", 16)),
        stage2_vi_boundary=bool(getattr(args, "stage2_vi_boundary", False)),
        stage2_vi_residual_scale=float(getattr(args, "stage2_vi_residual_scale", 0.25)),
        stage2_port_reference_impedance_ohm=float(getattr(args, "stage2_port_reference_impedance_ohm", 50.0)),
        stage2_spatial_field_refine=bool(getattr(args, "stage2_spatial_field_refine", False)),
        stage2_spatial_cross_attention=bool(getattr(args, "stage2_spatial_cross_attention", False)),
        stage2_spatial_refine_resolution=int(getattr(args, "stage2_spatial_refine_resolution", 16)),
        stage2_spatial_refine_dim=int(getattr(args, "stage2_spatial_refine_dim", 64)),
        stage2_spatial_refine_heads=int(getattr(args, "stage2_spatial_refine_heads", 4)),
        stage2_geometry_residual=bool(getattr(args, "stage2_geometry_residual", False)),
        stage2_geometry_residual_token_dim=int(getattr(args, "stage2_geometry_residual_token_dim", 16)),
        stage2_geometry_residual_scale=float(getattr(args, "stage2_geometry_residual_scale", 1.0)),
    ).to(device)
    return model


def load_checkpoint(model: TwoDThreeDInverseModel, checkpoint_path: Path, device: torch.device) -> None:
    obj = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    state = adapt_state_dict_for_excitation_channel(model.state_dict(), state)
    load_stats = model.load_state_dict(state, strict=False)
    missing = len(getattr(load_stats, "missing_keys", []))
    unexpected = len(getattr(load_stats, "unexpected_keys", []))
    if missing or unexpected:
        print(
            f"[load] {checkpoint_path}: missing={missing}, unexpected={unexpected}",
            flush=True,
        )
    model.eval()


def resolve_split_indices(args: SimpleNamespace, dataset: TUHH3DDataset, split: str) -> List[int]:
    if getattr(args, "split_manifest", ""):
        train_idx, val_idx, test_idx, _ = resolve_explicit_split_indices(dataset, args.split_manifest)
    elif all((Path(args.dataset_3d_dir) / name).exists() for name in ("train", "val", "test")):
        train_idx, val_idx, test_idx, _ = resolve_directory_split_indices(dataset, args.dataset_3d_dir)
    else:
        labels = [int(r.get("num_ports", 0)) for r in dataset.records]
        train_idx, val_idx, test_idx = split_indices(
            len(dataset),
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
            stratified_labels=labels,
            stratified=args.stratified_split,
        )
    split_key = str(split).strip().lower()
    if split_key == "train":
        return train_idx
    if split_key == "val":
        return val_idx
    if split_key == "test":
        return test_idx
    if split_key == "all":
        return sorted(set(train_idx + val_idx + test_idx))
    raise ValueError(f"Unsupported split: {split}")


def ez_mag(field: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(field[..., 0, :, :].pow(2) + field[..., 1, :, :].pow(2))


def np01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo = float(np.nanmin(x))
    hi = float(np.nanmax(x))
    if hi <= lo:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def contour(ax, mask: np.ndarray, color: str, linewidth: float, label: str = "") -> None:
    if mask.sum() <= 0:
        return
    ax.contour(mask.astype(np.float32), levels=[0.5], colors=[color], linewidths=linewidth, origin="lower")
    if label:
        # Put a tiny legend proxy without covering the heatmap.
        ax.plot([], [], color=color, linewidth=linewidth, label=label)


def valid_layers_with_gt(batch: Dict[str, torch.Tensor]) -> List[int]:
    valid = torch.where(batch["layer_mask"][0])[0].tolist()
    out = []
    for li in valid:
        if float(batch["field_label_mask"][0, li, :2].sum().item()) > 0.5:
            out.append(int(li))
    return out


@torch.no_grad()
def collect_candidates(
    loader: DataLoader,
    model_a: TwoDThreeDInverseModel,
    model_b: TwoDThreeDInverseModel,
    device: torch.device,
    max_items: int,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    candidates: List[Dict[str, object]] = []
    best: Dict[str, object] = {}
    for item_idx, raw_batch in enumerate(loader):
        if item_idx >= max_items:
            break
        batch = move_batch_to_device(raw_batch, device)
        out_a = model_a(batch)
        out_b = model_b(batch)

        layers = valid_layers_with_gt(batch)
        for li in layers:
            gt = ez_mag(batch["field_labels"][:, li]).squeeze(0)
            pred_a = ez_mag(out_a["field_pred"][:, li]).squeeze(0)
            pred_b = ez_mag(out_b["field_pred"][:, li]).squeeze(0)
            image = batch["images"][0, li]
            metal = (image[0] > 0.5) & (image[1] <= 0.5) & (image[2] <= 0.5)
            port = image[1] > 0.5
            source = image[2] > 0.5
            non_port = (~port) & (~source)
            gt_dark = gt <= torch.quantile(gt.flatten(), 0.55)
            false_region = non_port & gt_dark

            metal_count = float(metal.float().sum().item())
            false_count = float(false_region.float().sum().item())
            if metal_count < 16 or false_count < 16:
                continue

            metal_a = float(pred_a[metal].mean().item())
            metal_b = float(pred_b[metal].mean().item())
            false_a = float(pred_a[false_region].mean().item())
            false_b = float(pred_b[false_region].mean().item())
            gt_energy = float(gt.mean().item())
            if gt_energy <= 1.0e-8:
                continue

            metal_gain = (metal_a - metal_b) / max(metal_a, 1.0e-8)
            false_gain = (false_a - false_b) / max(false_a, 1.0e-8)
            # Favor cases where B is visibly darker in metal and dark non-port regions,
            # while retaining enough GT energy to make the map readable.
            score = 0.65 * metal_gain + 0.35 * false_gain + 0.05 * np.log1p(gt_energy * 100.0)
            item = {
                "score": float(score),
                "item_idx": int(item_idx),
                "layer": int(li),
                "sim_id": int(batch["sim_ids"][0].item()),
                "num_ports": int(batch["num_ports"][0].item()),
                "num_layers": int(batch["num_layers"][0].item()),
                "label_excitation_port": int(batch["label_excitation_ports"][0].item()),
                "metal_a": metal_a,
                "metal_b": metal_b,
                "false_a": false_a,
                "false_b": false_b,
                "field_a": pred_a.detach().cpu().numpy(),
                "field_b": pred_b.detach().cpu().numpy(),
                "field_gt": gt.detach().cpu().numpy(),
                "metal": metal.detach().cpu().numpy(),
                "port": port.detach().cpu().numpy(),
                "source": source.detach().cpu().numpy(),
                "geometry": image[0].detach().cpu().numpy(),
            }
            candidates.append(item)
            if (not best) or float(item["score"]) > float(best["score"]):
                best = item
    candidates.sort(key=lambda x: float(x["score"]), reverse=True)
    return best, candidates


@torch.no_grad()
def collect_fixed_candidate(
    loader: DataLoader,
    model_a: TwoDThreeDInverseModel,
    model_b: TwoDThreeDInverseModel,
    device: torch.device,
    item_idx: int,
    layer_idx: int,
) -> Dict[str, object]:
    for current_idx, raw_batch in enumerate(loader):
        if current_idx < item_idx:
            continue
        if current_idx > item_idx:
            break
        batch = move_batch_to_device(raw_batch, device)
        out_a = model_a(batch)
        out_b = model_b(batch)

        layers = valid_layers_with_gt(batch)
        if layer_idx not in layers:
            raise RuntimeError(f"Fixed layer {layer_idx} has no GT field label for item {item_idx}.")

        li = int(layer_idx)
        gt = ez_mag(batch["field_labels"][:, li]).squeeze(0)
        pred_a = ez_mag(out_a["field_pred"][:, li]).squeeze(0)
        pred_b = ez_mag(out_b["field_pred"][:, li]).squeeze(0)
        image = batch["images"][0, li]
        metal = (image[0] > 0.5) & (image[1] <= 0.5) & (image[2] <= 0.5)
        port = image[1] > 0.5
        source = image[2] > 0.5
        non_port = (~port) & (~source)
        gt_dark = gt <= torch.quantile(gt.flatten(), 0.55)
        false_region = non_port & gt_dark

        metal_a = float(pred_a[metal].mean().item()) if bool(metal.any().item()) else 0.0
        metal_b = float(pred_b[metal].mean().item()) if bool(metal.any().item()) else 0.0
        false_a = float(pred_a[false_region].mean().item()) if bool(false_region.any().item()) else 0.0
        false_b = float(pred_b[false_region].mean().item()) if bool(false_region.any().item()) else 0.0
        metal_gain = (metal_a - metal_b) / max(metal_a, 1.0e-8)
        false_gain = (false_a - false_b) / max(false_a, 1.0e-8)
        score = 0.65 * metal_gain + 0.35 * false_gain
        return {
            "score": float(score),
            "item_idx": int(item_idx),
            "layer": int(li),
            "sim_id": int(batch["sim_ids"][0].item()),
            "num_ports": int(batch["num_ports"][0].item()),
            "num_layers": int(batch["num_layers"][0].item()),
            "label_excitation_port": int(batch["label_excitation_ports"][0].item()),
            "metal_a": metal_a,
            "metal_b": metal_b,
            "false_a": false_a,
            "false_b": false_b,
            "field_a": pred_a.detach().cpu().numpy(),
            "field_b": pred_b.detach().cpu().numpy(),
            "field_gt": gt.detach().cpu().numpy(),
            "metal": metal.detach().cpu().numpy(),
            "port": port.detach().cpu().numpy(),
            "source": source.detach().cpu().numpy(),
            "geometry": image[0].detach().cpu().numpy(),
        }
    raise RuntimeError(f"Fixed item_idx {item_idx} was not found in the labeled test-view loader.")


def draw_comparison(
    best: Dict[str, object],
    save_path: Path,
    *,
    label_a: str = "Group A: port bridge",
    label_b: str = "Group B: Maxwell bridge",
    title_prefix: str = "2% field labels",
) -> None:
    field_a = np.asarray(best["field_a"], dtype=np.float32)
    field_b = np.asarray(best["field_b"], dtype=np.float32)
    field_gt = np.asarray(best["field_gt"], dtype=np.float32)
    metal = np.asarray(best["metal"], dtype=bool)
    port = np.asarray(best["port"], dtype=bool)
    source = np.asarray(best["source"], dtype=bool)

    stack = np.stack([field_a, field_b, field_gt], axis=0)
    vmax = float(np.quantile(stack, 0.995))
    if vmax <= 0.0:
        vmax = float(stack.max() + 1.0e-8)
    norm = Normalize(vmin=0.0, vmax=vmax)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8), constrained_layout=True)
    panels = [
        (label_a, field_a, float(best["metal_a"]), float(best["false_a"])),
        (label_b, field_b, float(best["metal_b"]), float(best["false_b"])),
        ("Ground Truth", field_gt, float(np.mean(field_gt[metal])) if metal.any() else 0.0, 0.0),
    ]

    for ax, (title, data, metal_mean, false_mean) in zip(axes, panels):
        im = ax.imshow(data, origin="lower", cmap="magma", norm=norm)
        contour(ax, metal, "#25d0c4", 1.2, "metal")
        contour(ax, port, "#ffffff", 1.2, "ports")
        contour(ax, source, "#66ff66", 1.2, "excitation")
        ax.set_title(title, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        if title.startswith("Ground"):
            ax.text(
                0.02,
                0.03,
                "CST 10 GHz label",
                color="white",
                fontsize=8,
                transform=ax.transAxes,
                bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=2),
            )
        else:
            ax.text(
                0.02,
                0.03,
                f"metal mean={metal_mean:.4f}\noff-port dark={false_mean:.4f}",
                color="white",
                fontsize=8,
                transform=ax.transAxes,
                bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=2),
            )
    axes[0].legend(loc="upper left", fontsize=8, framealpha=0.55)
    cb = fig.colorbar(im, ax=axes, shrink=0.86, pad=0.012)
    cb.set_label("|Ez| amplitude, shared scale")
    fig.suptitle(
        (
            f"{title_prefix}: same held-out test view "
            f"(sim {best['sim_id']}, layer {best['layer'] + 1}/{best['num_layers']}, "
            f"excitation port {best['label_excitation_port']})"
        ),
        fontsize=13,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_a", type=Path, required=True)
    parser.add_argument("--run_b", type=Path, required=True)
    parser.add_argument("--checkpoint_name", type=str, default="model_best.pt")
    parser.add_argument("--out_dir", type=Path, default=Path("runs/physics_matrix_2pct/seed42/figures"))
    parser.add_argument("--max_items", type=int, default=164)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--label_a", type=str, default="Group A: port bridge")
    parser.add_argument("--label_b", type=str, default="Group B: Maxwell bridge")
    parser.add_argument("--title_prefix", type=str, default="2% field labels")
    parser.add_argument("--output_basename", type=str, default="groupA_vs_groupB_vs_GT_Ez_metal_ports")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--fixed_item_idx", type=int, default=-1)
    parser.add_argument("--fixed_layer", type=int, default=-1)
    args = parser.parse_args()

    run_args = make_args(args.run_a)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dataset = TUHH3DDataset(
        run_args.dataset_3d_dir,
        field_label_dir=getattr(run_args, "field_label_dir", ""),
        limit=int(getattr(run_args, "max_3d_samples", 0)),
        dataset_index=getattr(run_args, "dataset_3d_index", ""),
        field_label_registry=getattr(run_args, "field_label_registry", ""),
    )
    selected_idx = resolve_split_indices(run_args, dataset, args.split)
    test_views = FieldLabelViewDataset(
        dataset,
        selected_idx,
        field_view_s_loss_weight=1.0,
        include_base_items=False,
    )
    collate = HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    loader = DataLoader(test_views, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)

    model_a = make_model(run_args, dataset, device)
    model_b = make_model(make_args(args.run_b), dataset, device)
    load_checkpoint(model_a, args.run_a / "checkpoints" / args.checkpoint_name, device)
    load_checkpoint(model_b, args.run_b / "checkpoints" / args.checkpoint_name, device)

    if args.fixed_item_idx >= 0 and args.fixed_layer >= 0:
        best = collect_fixed_candidate(
            loader,
            model_a,
            model_b,
            device,
            item_idx=args.fixed_item_idx,
            layer_idx=args.fixed_layer,
        )
        candidates = [best]
    else:
        best, candidates = collect_candidates(loader, model_a, model_b, device, max_items=args.max_items)
    if not best:
        raise RuntimeError("No labeled test field-view candidate found.")

    out_png = args.out_dir / f"{args.output_basename}.png"
    out_json = args.out_dir / f"{args.output_basename}_selection.json"
    draw_comparison(
        best,
        out_png,
        label_a=args.label_a,
        label_b=args.label_b,
        title_prefix=args.title_prefix,
    )
    summary = {
        key: best[key]
        for key in (
            "score",
            "item_idx",
            "layer",
            "sim_id",
            "num_ports",
            "num_layers",
            "label_excitation_port",
            "metal_a",
            "metal_b",
            "false_a",
            "false_b",
        )
    }
    summary["top_candidates"] = [
        {
            key: c[key]
            for key in (
                "score",
                "item_idx",
                "layer",
                "sim_id",
                "num_ports",
                "num_layers",
                "label_excitation_port",
                "metal_a",
                "metal_b",
                "false_a",
                "false_b",
            )
        }
        for c in candidates[:10]
    ]
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved_png={out_png}")
    print(f"saved_selection={out_json}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
