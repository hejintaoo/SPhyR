import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_2d3d_hybrid as hybrid
from tools import predict_diff_si_link_test_gallery as gallery


DEFAULT_DATASET = Path("论文写作") / "fig6_cst_sphyr_samples_20260526"
DEFAULT_OUT = Path("论文写作") / "fig6_cst_sphyr_predictions_20260526"
DEFAULT_CHECKPOINT = (
    Path("runs")
    / "hybrid_2d3d"
    / "final"
    / "multiport_pec_projection_20260522"
    / "stage2_soft_hotspot_pec_projection_train_r4"
    / "checkpoints"
    / "model_best_recon.pt"
)


def _field_magnitude(field: torch.Tensor, component: str) -> np.ndarray:
    if component == "ez":
        magnitude = torch.sqrt(field[:, 0].pow(2) + field[:, 1].pow(2) + 1.0e-12)
    elif component == "hy":
        magnitude = torch.sqrt(field[:, 2].pow(2) + field[:, 3].pow(2) + 1.0e-12)
    else:
        raise ValueError(component)
    return magnitude.detach().cpu().numpy().astype(np.float32)


def _infer_checkpoint_target_dim(state_dict: Dict[str, torch.Tensor], fallback: int) -> int:
    bias = state_dict.get("s_decoder.2.bias")
    if torch.is_tensor(bias) and bias.ndim == 1:
        return int(bias.shape[0])
    weight = state_dict.get("s_decoder.2.weight")
    if torch.is_tensor(weight) and weight.ndim == 2:
        return int(weight.shape[0])
    return int(fallback)


def _sparam_db(targets: torch.Tensor, num_ports: int) -> Dict[str, np.ndarray]:
    flat = targets.detach().cpu().numpy()
    complex_s = flat[:, : num_ports * num_ports * 2].reshape(flat.shape[0], num_ports, num_ports, 2)
    complex_s = complex_s[..., 0] + 1j * complex_s[..., 1]
    out: Dict[str, np.ndarray] = {}
    for row in range(num_ports):
        for col in range(num_ports):
            label = f"S{row + 1}{col + 1}"
            out[label] = 20.0 * np.log10(np.maximum(np.abs(complex_s[:, row, col]), 1.0e-12))
    return out


def _case_name_from_record(record: Dict[str, object], fallback: str) -> str:
    sample_path = record.get("file_path")
    if not sample_path:
        return fallback
    try:
        sample = torch.load(Path(str(sample_path)), map_location="cpu", weights_only=False)
    except Exception:
        return fallback
    metadata = sample.get("conversion_metadata", {}) if isinstance(sample, dict) else {}
    if isinstance(metadata, dict):
        case_name = str(metadata.get("case_name", "")).strip()
        if case_name:
            return case_name
    return fallback


def _save_scalar_map(
    array: np.ndarray,
    path: Path,
    *,
    cmap: str = "viridis",
    vmax: float,
    dpi: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(2.0, 2.0))
    axis.imshow(array, cmap=cmap, origin="upper", vmin=0.0, vmax=float(vmax), interpolation="nearest")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _save_prediction_grid(
    geometry: np.ndarray,
    ez_maps: np.ndarray,
    hy_maps: np.ndarray,
    path: Path,
    *,
    case_name: str,
    vmax_ez: float,
    vmax_hy: float,
    dpi: int,
) -> None:
    layer_count = int(ez_maps.shape[0])
    fig, axes = plt.subplots(3, layer_count, figsize=(2.25 * layer_count, 6.4), squeeze=False)
    for layer_index in range(layer_count):
        axes[0, layer_index].imshow(geometry[layer_index], cmap="gray", origin="upper", vmin=0.0, vmax=1.0)
        axes[0, layer_index].set_title(f"L{layer_index + 1:02d}", fontsize=9)
        axes[1, layer_index].imshow(ez_maps[layer_index], cmap="viridis", origin="upper", vmin=0.0, vmax=float(vmax_ez))
        axes[2, layer_index].imshow(hy_maps[layer_index], cmap="magma", origin="upper", vmin=0.0, vmax=float(vmax_hy))
    axes[0, 0].set_ylabel("Geometry", fontsize=9)
    axes[1, 0].set_ylabel("|Ez|", fontsize=9)
    axes[2, 0].set_ylabel("|Hy|", fontsize=9)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(case_name, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _save_sparam_plot(freqs: torch.Tensor, targets: torch.Tensor, num_ports: int, path: Path, *, dpi: int) -> None:
    freq_ghz = freqs.detach().cpu().numpy() / 1.0e9
    curves = _sparam_db(targets, num_ports)
    fig, axis = plt.subplots(figsize=(6.2, 3.2))
    styles = {
        "S11": ("#1f77b4", "-"),
        "S21": ("#d62728", "-"),
        "S12": ("#ff7f0e", "--"),
        "S22": ("#2ca02c", "-"),
    }
    for label, values in curves.items():
        color, style = styles.get(label, ("#555555", "-"))
        axis.plot(freq_ghz, values, linestyle=style, linewidth=1.5, color=color, label=label)
    axis.set_xlabel("Frequency (GHz)")
    axis.set_ylabel("|S| (dB)")
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    for spine in axis.spines.values():
        spine.set_linewidth(1.0)
    axis.legend(loc="lower left", frameon=True, framealpha=1.0, facecolor="white", edgecolor="0.35", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SPhyR predictions for Fig.6 CST-derived four-layer boards.")
    parser.add_argument("--dataset_dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    hybrid.configure_known_warnings()
    device = torch.device(str(args.device))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    if not isinstance(cfg, dict):
        cfg = {}
    state_dict = checkpoint["model"]

    field_norm = hybrid.field_label_normalization_from_config(cfg, default="group")
    dataset_index = args.dataset_dir / "index.pt"
    dataset = hybrid.TUHH3DDataset(
        dataset_dir=str(args.dataset_dir),
        dataset_index=str(dataset_index) if dataset_index.exists() else "",
        field_label_dir="",
        field_label_registry="",
        field_label_normalization=field_norm,
    )
    original_target_dim = int(dataset.max_target_dim)
    checkpoint_target_dim = _infer_checkpoint_target_dim(state_dict, original_target_dim)
    dataset.max_target_dim = checkpoint_target_dim

    model = gallery._build_model(dataset, cfg, device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    raw_dir = args.out_dir / "raw_predictions"
    grid_dir = args.out_dir / "prediction_grids"
    panel_dir = args.out_dir / "individual_panels"
    sparam_dir = args.out_dir / "sparameters"
    records: List[Dict[str, object]] = []

    for sample_index in range(len(dataset)):
        item = dataset[sample_index]
        batch = hybrid.move_batch_to_device(collate([item]), device)
        with torch.no_grad():
            output = model(batch)

        sim_id = int(batch["sim_ids"][0].item())
        layer_sequence = list(item.get("layer_sequence", []))
        case_name = _case_name_from_record(dataset.records[sample_index], f"sample_{sim_id:06d}")
        field_pred = output["field_pred"][0, : int(batch["num_layers"][0].item())].detach().cpu()
        ez_maps = _field_magnitude(field_pred, "ez")
        hy_maps = _field_magnitude(field_pred, "hy")
        geometry = batch["images"][0, : ez_maps.shape[0], 0].detach().cpu().numpy()
        ez_vmax = max(float(np.percentile(ez_maps, 99.5)), 1.0e-8)
        hy_vmax = max(float(np.percentile(hy_maps, 99.5)), 1.0e-8)

        raw_payload = {
            "sim_id": sim_id,
            "case_name": case_name,
            "checkpoint": str(args.checkpoint),
            "layer_sequence": layer_sequence,
            "field_pred": field_pred,
            "targets": batch["targets"][0, :, : original_target_dim].detach().cpu(),
            "freqs": batch["freqs"][0].detach().cpu(),
            "num_ports": int(batch["num_ports"][0].item()),
            "num_layers": int(batch["num_layers"][0].item()),
            "label_excitation_port": int(batch["label_excitation_ports"][0].item()),
            "label_reference_freq_hz": float(batch["label_reference_freq_hz"][0].item()),
        }
        raw_path = raw_dir / f"sample_{sim_id:06d}_{case_name}.pt"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(raw_payload, raw_path)

        grid_path = grid_dir / f"sample_{sim_id:06d}_{case_name}_prediction_grid.png"
        _save_prediction_grid(
            geometry,
            ez_maps,
            hy_maps,
            grid_path,
            case_name=case_name,
            vmax_ez=ez_vmax,
            vmax_hy=hy_vmax,
            dpi=int(args.dpi),
        )
        for layer_index in range(ez_maps.shape[0]):
            layer_name = f"L{layer_index + 1:02d}"
            _save_scalar_map(
                ez_maps[layer_index],
                panel_dir / f"sample_{sim_id:06d}_{case_name}_{layer_name}_Ez_prediction.png",
                vmax=ez_vmax,
                dpi=int(args.dpi),
            )
            _save_scalar_map(
                hy_maps[layer_index],
                panel_dir / f"sample_{sim_id:06d}_{case_name}_{layer_name}_Hy_prediction.png",
                cmap="magma",
                vmax=hy_vmax,
                dpi=int(args.dpi),
            )
        sparam_path = sparam_dir / f"sample_{sim_id:06d}_{case_name}_cst_sparams.png"
        _save_sparam_plot(
            batch["freqs"][0].detach().cpu(),
            batch["targets"][0, :, : original_target_dim].detach().cpu(),
            int(batch["num_ports"][0].item()),
            sparam_path,
            dpi=int(args.dpi),
        )
        records.append(
            {
                "sim_id": sim_id,
                "case_name": case_name,
                "layer_sequence": layer_sequence,
                "label_excitation_port": int(batch["label_excitation_ports"][0].item()),
                "field_shape": list(field_pred.shape),
                "ez_vmax_99p5": ez_vmax,
                "hy_vmax_99p5": hy_vmax,
                "raw_prediction": str(raw_path),
                "prediction_grid": str(grid_path),
                "sparameter_plot": str(sparam_path),
            }
        )
        print(f"exported sample {sim_id}: {case_name}")

    summary = {
        "created_by": Path(__file__).name,
        "dataset_dir": str(args.dataset_dir.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "original_target_dim": original_target_dim,
        "checkpoint_target_dim": checkpoint_target_dim,
        "device": str(device),
        "records": records,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "prediction_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary: {args.out_dir / 'prediction_summary.json'}")


if __name__ == "__main__":
    main()
