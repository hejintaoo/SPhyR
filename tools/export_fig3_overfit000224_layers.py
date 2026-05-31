import argparse
import csv
import math
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_2d3d_hybrid as hybrid
from tools.predict_diff_si_link_test_gallery import _build_model


SAMPLE_ID = 224
CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "port1_routefix_overfit1_sample_000224_mse_only_20260518_205934"
    / "checkpoints"
    / "model_best.pt"
)
DATASET = REPO_ROOT / "dataset_le32_diff_si_link_port1_routefix_overfit1_sample_000224"
FIELD_REGISTRY = (
    REPO_ROOT
    / "dataset_le32_diff_si_link_port1_routefix"
    / "field_label_registry_ref10GHz_port001_only.json"
)
FIELD_LABEL_DIR = (
    REPO_ROOT
    / "dataset_le32_diff_si_link_port1_routefix"
    / "field_labels"
    / "legacy_diff_link"
)
OUT_ROOT = REPO_ROOT / "论文写作" / "fig3_overfit000224_layers_nc_colormap"
FIELD_CMAP = plt.get_cmap("viridis", 1024)
ERROR_CMAP = plt.get_cmap("Reds", 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export fixed-colorbar overfit layer maps for Fig. 3.")
    parser.add_argument("--sample-id", type=int, default=SAMPLE_ID)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--prediction-label", default="overfit")
    parser.add_argument("--prediction-slug", default="overfit")
    parser.add_argument("--field-percentile", type=float, default=99.7)
    parser.add_argument("--error-percentile", type=float, default=99.7)
    parser.add_argument("--field-vmax-scale", type=float, default=1.0)
    parser.add_argument("--error-vmax-scale", type=float, default=1.0)
    return parser.parse_args()


def ez_mag(field: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(field[:, 0].pow(2) + field[:, 1].pow(2) + 1.0e-12)


def hy_mag(field: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(field[:, 2].pow(2) + field[:, 3].pow(2) + 1.0e-12)


def robust_max(*arrays: np.ndarray, percentile: float = 99.7) -> float:
    vals = []
    for arr in arrays:
        flat = np.asarray(arr, dtype=np.float32).reshape(-1)
        flat = flat[np.isfinite(flat)]
        if flat.size:
            vals.append(flat)
    if not vals:
        return 1.0
    merged = np.concatenate(vals)
    vmax = float(np.percentile(merged, percentile))
    max_val = float(np.max(merged))
    if not math.isfinite(vmax) or vmax <= 0.0:
        vmax = max_val
    return max(vmax, max_val * 0.2, 1.0e-6)


def save_map(
    arr: np.ndarray,
    path: Path,
    *,
    vmin: float,
    vmax: float,
    title: str = "",
    colorbar: bool = False,
    cmap=FIELD_CMAP,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(2.0, 2.0), dpi=300)
    im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if colorbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=6, length=2, pad=1)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def save_shared_colorbar(
    path: Path,
    *,
    vmin: float,
    vmax: float,
    cmap,
    label: str,
    orientation: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if orientation == "horizontal":
        fig, ax = plt.subplots(figsize=(2.2, 0.34), dpi=300)
    else:
        fig, ax = plt.subplots(figsize=(0.42, 2.0), dpi=300)
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax, orientation=orientation)
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cb.set_label(label, fontsize=7, labelpad=2)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def save_component_colorbars(
    out_root: Path,
    *,
    component: str,
    display_name: str,
    field_vmax: float,
    error_vmax: float,
) -> None:
    colorbar_dir = out_root / "shared_colorbars"
    for orientation in ("vertical", "horizontal"):
        save_shared_colorbar(
            colorbar_dir / f"{component}_field_viridis_{orientation}.png",
            vmin=0.0,
            vmax=field_vmax,
            cmap=FIELD_CMAP,
            label=f"|{display_name}| (norm.)",
            orientation=orientation,
        )
        save_shared_colorbar(
            colorbar_dir / f"{component}_abs_error_Reds_{orientation}.png",
            vmin=0.0,
            vmax=error_vmax,
            cmap=ERROR_CMAP,
            label=f"|{display_name}| error",
            orientation=orientation,
        )


def save_layer_set(
    layer_ids: List[int],
    gt_map: np.ndarray,
    pred_map: np.ndarray,
    out_dir: Path,
    *,
    sample_id: int,
    component: str,
    display_name: str,
    prediction_label: str,
    prediction_slug: str,
    clean: bool,
    field_vmax: float,
    error_vmax: float,
) -> None:
    style_dir = out_dir / ("clean" if clean else "annotated")
    sample_tag = f"{sample_id:06d}"
    for li in layer_ids:
        gt = gt_map[li]
        pred = pred_map[li]
        err = np.abs(pred - gt)
        layer_name = f"L{li + 1:02d}"
        title_prefix = "" if clean else f"Sample {sample_tag} {layer_name} "
        save_map(
            gt,
            style_dir / f"sample{sample_tag}_{layer_name}_{component}_CST_reference.png",
            vmin=0.0,
            vmax=field_vmax,
            title="" if clean else title_prefix + f"CST |{display_name}|",
            colorbar=not clean,
            cmap=FIELD_CMAP,
        )
        save_map(
            pred,
            style_dir / f"sample{sample_tag}_{layer_name}_{component}_{prediction_slug}_prediction.png",
            vmin=0.0,
            vmax=field_vmax,
            title="" if clean else title_prefix + f"{prediction_label} |{display_name}|",
            colorbar=not clean,
            cmap=FIELD_CMAP,
        )
        save_map(
            err,
            style_dir / f"sample{sample_tag}_{layer_name}_{component}_abs_error.png",
            vmin=0.0,
            vmax=error_vmax,
            title="" if clean else title_prefix + "|error|",
            colorbar=not clean,
            cmap=ERROR_CMAP,
        )


def fixed_ranges_for_layers(
    layer_ids: List[int],
    gt_map: np.ndarray,
    pred_map: np.ndarray,
    *,
    field_percentile: float,
    error_percentile: float,
    field_vmax_scale: float,
    error_vmax_scale: float,
) -> Tuple[float, float]:
    gt_stack = gt_map[layer_ids]
    pred_stack = pred_map[layer_ids]
    err_stack = np.abs(pred_stack - gt_stack)
    field_vmax = robust_max(gt_stack, pred_stack, percentile=field_percentile)
    error_vmax = robust_max(err_stack, percentile=error_percentile)
    field_vmax *= max(float(field_vmax_scale), 1.0e-6)
    error_vmax *= max(float(error_vmax_scale), 1.0e-6)
    return field_vmax, error_vmax


def export_component(
    *,
    component: str,
    display_name: str,
    gt_map: np.ndarray,
    pred_map: np.ndarray,
    active_layers: List[int],
    all_layers: List[int],
    out_root: Path,
    sample_id: int,
    prediction_label: str,
    prediction_slug: str,
    field_percentile: float,
    error_percentile: float,
    field_vmax_scale: float,
    error_vmax_scale: float,
) -> Tuple[float, float]:
    active_field_vmax, active_error_vmax = fixed_ranges_for_layers(
        active_layers,
        gt_map,
        pred_map,
        field_percentile=field_percentile,
        error_percentile=error_percentile,
        field_vmax_scale=field_vmax_scale,
        error_vmax_scale=error_vmax_scale,
    )
    all_field_vmax, all_error_vmax = fixed_ranges_for_layers(
        all_layers,
        gt_map,
        pred_map,
        field_percentile=field_percentile,
        error_percentile=error_percentile,
        field_vmax_scale=field_vmax_scale,
        error_vmax_scale=error_vmax_scale,
    )
    field_vmax = max(active_field_vmax, all_field_vmax)
    error_vmax = max(active_error_vmax, all_error_vmax)

    for clean in (True, False):
        save_layer_set(
            active_layers,
            gt_map,
            pred_map,
            out_root / "active_layers",
            sample_id=sample_id,
            component=component,
            display_name=display_name,
            prediction_label=prediction_label,
            prediction_slug=prediction_slug,
            clean=clean,
            field_vmax=field_vmax,
            error_vmax=error_vmax,
        )
        save_layer_set(
            all_layers,
            gt_map,
            pred_map,
            out_root / "all_layers_supplement",
            sample_id=sample_id,
            component=component,
            display_name=display_name,
            prediction_label=prediction_label,
            prediction_slug=prediction_slug,
            clean=clean,
            field_vmax=field_vmax,
            error_vmax=error_vmax,
        )
    save_component_colorbars(
        out_root,
        component=component,
        display_name=display_name,
        field_vmax=field_vmax,
        error_vmax=error_vmax,
    )
    return field_vmax, error_vmax


def main() -> None:
    args = parse_args()
    sample_id = int(args.sample_id)
    checkpoint = args.checkpoint
    dataset_dir = args.dataset
    out_root = args.out_root
    prediction_label = str(args.prediction_label)
    prediction_slug = str(args.prediction_slug)
    sample_tag = f"{sample_id:06d}"

    device = torch.device("cpu")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(cfg, dict):
        cfg = {}

    field_norm = hybrid.field_label_normalization_from_config(cfg, default="group")
    dataset = hybrid.TUHH3DDataset(
        dataset_dir=str(dataset_dir),
        field_label_dir=str(FIELD_LABEL_DIR),
        dataset_index="",
        field_label_registry=str(FIELD_REGISTRY),
        field_label_normalization=field_norm,
        dataset_family_filter="legacy_diff_link",
    )
    sample_idx = None
    for idx, record in enumerate(dataset.records):
        if int(record.get("sim_id", -1)) == sample_id or int(record.get("source_sim_id", -1)) == sample_id:
            sample_idx = idx
            break
    if sample_idx is None:
        raise RuntimeError(f"sample {sample_id} not found")
    entries = dataset._field_label_entries_for_record(dataset.records[sample_idx])  # type: ignore[attr-defined]
    if not entries:
        raise RuntimeError(f"sample {sample_id} has no field label entry")

    item = dataset.get_item(sample_idx, label_entry=entries[0], force_no_field_label=False, s_loss_weight=0.0)
    collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    batch = hybrid.move_batch_to_device(collate([item]), device)

    model = _build_model(dataset, cfg, device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    with torch.no_grad():
        out = model(batch)

    gt_field = batch["field_labels"][0].detach().cpu()
    pred_field = out["field_pred"][0].detach().cpu()
    gt_ez = ez_mag(gt_field).numpy()
    pred_ez = ez_mag(pred_field).numpy()
    gt_hy = hy_mag(gt_field).numpy()
    pred_hy = hy_mag(pred_field).numpy()

    layer_energy = gt_ez.reshape(gt_ez.shape[0], -1).mean(axis=1) + gt_hy.reshape(gt_hy.shape[0], -1).mean(axis=1)
    max_energy = float(layer_energy.max()) if layer_energy.size else 0.0
    active_threshold = max(max_energy * 0.05, 1.0e-4)
    active_layers = [int(i) for i, val in enumerate(layer_energy) if float(val) >= active_threshold]
    all_layers = list(range(gt_ez.shape[0]))
    if not active_layers:
        active_layers = [int(np.argmax(layer_energy))]

    ez_field_vmax, ez_error_vmax = export_component(
        component="Ez",
        display_name="Ez",
        gt_map=gt_ez,
        pred_map=pred_ez,
        active_layers=active_layers,
        all_layers=all_layers,
        out_root=out_root,
        sample_id=sample_id,
        prediction_label=prediction_label,
        prediction_slug=prediction_slug,
        field_percentile=float(args.field_percentile),
        error_percentile=float(args.error_percentile),
        field_vmax_scale=float(args.field_vmax_scale),
        error_vmax_scale=float(args.error_vmax_scale),
    )
    hy_field_vmax, hy_error_vmax = export_component(
        component="Hy",
        display_name="Hy",
        gt_map=gt_hy,
        pred_map=pred_hy,
        active_layers=active_layers,
        all_layers=all_layers,
        out_root=out_root,
        sample_id=sample_id,
        prediction_label=prediction_label,
        prediction_slug=prediction_slug,
        field_percentile=float(args.field_percentile),
        error_percentile=float(args.error_percentile),
        field_vmax_scale=float(args.field_vmax_scale),
        error_vmax_scale=float(args.error_vmax_scale),
    )

    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / f"sample{sample_tag}_layer_energy.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "layer",
                "ez_mean_gt",
                "ez_max_gt",
                "ez_mean_pred",
                "ez_max_pred",
                "hy_mean_gt",
                "hy_max_gt",
                "hy_mean_pred",
                "hy_max_pred",
                "active_for_fig3",
            ],
        )
        writer.writeheader()
        for li in all_layers:
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "layer": f"L{li + 1:02d}",
                    "ez_mean_gt": f"{float(gt_ez[li].mean()):.8g}",
                    "ez_max_gt": f"{float(gt_ez[li].max()):.8g}",
                    "ez_mean_pred": f"{float(pred_ez[li].mean()):.8g}",
                    "ez_max_pred": f"{float(pred_ez[li].max()):.8g}",
                    "hy_mean_gt": f"{float(gt_hy[li].mean()):.8g}",
                    "hy_max_gt": f"{float(gt_hy[li].max()):.8g}",
                    "hy_mean_pred": f"{float(pred_hy[li].mean()):.8g}",
                    "hy_max_pred": f"{float(pred_hy[li].max()):.8g}",
                    "active_for_fig3": int(li in active_layers),
                }
            )

    readme = f"""# Fig. 3 {prediction_label} sample {sample_tag} layer exports

Source checkpoint:

`{checkpoint}`

Dataset sample:

`{dataset_dir / 'test' / f'sample_{sample_tag}.pt'}`

Important: this is a single-sample overfit/capacity-upper-bound model, not a held-out generalization result.

Map type: normalized `|Ez|` and `|Hy|`.

Colormap: NC-style perceptually smoother maps.

- CST reference / prediction: `viridis`, resampled to 1024 levels.
- Absolute error: `Reds`, resampled to 1024 levels.
- Colorbar ranges are fixed across all exported maps for this sample:
  - `|Ez|` CST reference / prediction maps: [0, {ez_field_vmax:.6g}]
  - `|Ez|` absolute error maps: [0, {ez_error_vmax:.6g}]
  - `|Hy|` CST reference / prediction maps: [0, {hy_field_vmax:.6g}]
  - `|Hy|` absolute error maps: [0, {hy_error_vmax:.6g}]
- Display tuning:
  - field percentile: {float(args.field_percentile):.3g}
  - field vmax scale: {float(args.field_vmax_scale):.3g}
  - error percentile: {float(args.error_percentile):.3g}
  - error vmax scale: {float(args.error_vmax_scale):.3g}

Shared colorbar files are stored separately in `shared_colorbars/`.

Active layers selected by GT mean `|Ez| + |Hy| >= max_layer_mean * 0.05`:

{', '.join(f'L{i + 1:02d}' for i in active_layers)}

Folders:

- `active_layers/clean`: individual 300 DPI maps without text/colorbar for paper assembly.
- `active_layers/annotated`: individual 300 DPI maps with title/colorbar for checking.
- `all_layers_supplement/clean`: all layers for supplementary assembly.
- `all_layers_supplement/annotated`: all layers with title/colorbar.
- `shared_colorbars`: standalone vertical and horizontal shared colorbars.
"""
    (out_root / "README.md").write_text(readme, encoding="utf-8")
    print(f"Wrote {prediction_label} sample {sample_tag} layer maps to {out_root}")
    print("Active layers:", ", ".join(f"L{i + 1:02d}" for i in active_layers))


if __name__ == "__main__":
    main()
