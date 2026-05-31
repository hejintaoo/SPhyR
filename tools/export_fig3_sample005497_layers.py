import csv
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
from tools.predict_diff_si_link_test_gallery import _build_model


SAMPLE_ID = 5497
CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "final"
    / "port1_shape_first_r1_20260518_105913"
    / "stage2_light_physics"
    / "checkpoints"
    / "model_best.pt"
)
DATASET = REPO_ROOT / "dataset_le32_diff_si_link_port1_routefix"
FIELD_REGISTRY = DATASET / "field_label_registry_ref10GHz_port001_only.json"
OUT_ROOT = REPO_ROOT / "论文写作" / "fig3_sample005497_layers_nc_colormap"
FIELD_CMAP = plt.get_cmap("viridis", 1024)
ERROR_CMAP = plt.get_cmap("Reds", 1024)


def ez_mag(field: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(field[:, 0].pow(2) + field[:, 1].pow(2) + 1.0e-12)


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


def save_layer_set(
    layer_ids: List[int],
    gt_ez: np.ndarray,
    pred_ez: np.ndarray,
    out_dir: Path,
    *,
    clean: bool,
) -> None:
    style_dir = out_dir / ("clean" if clean else "annotated")
    for li in layer_ids:
        gt = gt_ez[li]
        pred = pred_ez[li]
        err = np.abs(pred - gt)
        field_vmax = robust_max(gt, pred)
        err_vmax = robust_max(err)
        layer_name = f"L{li + 1:02d}"
        title_prefix = "" if clean else f"Sample 005497 {layer_name} "
        save_map(
            gt,
            style_dir / f"sample005497_{layer_name}_Ez_CST_reference.png",
            vmin=0.0,
            vmax=field_vmax,
            title="" if clean else title_prefix + "CST |Ez|",
            colorbar=not clean,
            cmap=FIELD_CMAP,
        )
        save_map(
            pred,
            style_dir / f"sample005497_{layer_name}_Ez_SPhyR_prediction.png",
            vmin=0.0,
            vmax=field_vmax,
            title="" if clean else title_prefix + "SPhyR |Ez|",
            colorbar=not clean,
            cmap=FIELD_CMAP,
        )
        save_map(
            err,
            style_dir / f"sample005497_{layer_name}_Ez_abs_error.png",
            vmin=0.0,
            vmax=err_vmax,
            title="" if clean else title_prefix + "|error|",
            colorbar=not clean,
            cmap=ERROR_CMAP,
        )


def main() -> None:
    device = torch.device("cpu")
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(cfg, dict):
        cfg = {}

    field_norm = hybrid.field_label_normalization_from_config(cfg, default="group")
    dataset = hybrid.TUHH3DDataset(
        dataset_dir=str(DATASET),
        dataset_index=str(DATASET / "index.pt"),
        field_label_registry=str(FIELD_REGISTRY),
        field_label_normalization=field_norm,
        dataset_family_filter="legacy_diff_link",
    )
    sample_idx = None
    for idx, record in enumerate(dataset.records):
        if int(record.get("sim_id", -1)) == SAMPLE_ID or int(record.get("source_sim_id", -1)) == SAMPLE_ID:
            sample_idx = idx
            break
    if sample_idx is None:
        raise RuntimeError(f"sample {SAMPLE_ID} not found")
    entries = dataset._field_label_entries_for_record(dataset.records[sample_idx])  # type: ignore[attr-defined]
    if not entries:
        raise RuntimeError(f"sample {SAMPLE_ID} has no field label entry")

    item = dataset.get_item(sample_idx, label_entry=entries[0], force_no_field_label=False, s_loss_weight=0.0)
    collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    batch = collate([item])
    batch = hybrid.move_batch_to_device(batch, device)

    model = _build_model(dataset, cfg, device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    with torch.no_grad():
        out = model(batch)

    gt_field = batch["field_labels"][0].detach().cpu()
    pred_field = out["field_pred"][0].detach().cpu()
    gt = ez_mag(gt_field).numpy()
    pred = ez_mag(pred_field).numpy()

    layer_energy = gt.reshape(gt.shape[0], -1).mean(axis=1)
    max_energy = float(layer_energy.max()) if layer_energy.size else 0.0
    active_threshold = max(max_energy * 0.05, 1.0e-4)
    active_layers = [int(i) for i, val in enumerate(layer_energy) if float(val) >= active_threshold]
    all_layers = list(range(gt.shape[0]))

    if not active_layers:
        active_layers = [int(np.argmax(layer_energy))]

    active_dir = OUT_ROOT / "active_layers"
    all_dir = OUT_ROOT / "all_layers_supplement"
    for clean in (True, False):
        save_layer_set(active_layers, gt, pred, active_dir, clean=clean)
        save_layer_set(all_layers, gt, pred, all_dir, clean=clean)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUT_ROOT / "sample005497_layer_energy.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "layer",
                "ez_mean_gt",
                "ez_max_gt",
                "ez_mean_pred",
                "ez_max_pred",
                "active_for_fig3",
            ],
        )
        writer.writeheader()
        for li in all_layers:
            writer.writerow(
                {
                    "sample_id": SAMPLE_ID,
                    "layer": f"L{li + 1:02d}",
                    "ez_mean_gt": f"{float(gt[li].mean()):.8g}",
                    "ez_max_gt": f"{float(gt[li].max()):.8g}",
                    "ez_mean_pred": f"{float(pred[li].mean()):.8g}",
                    "ez_max_pred": f"{float(pred[li].max()):.8g}",
                    "active_for_fig3": int(li in active_layers),
                }
            )

    readme = f"""# Fig. 3 sample 005497 layer exports

Source checkpoint:

`{CHECKPOINT}`

Dataset sample:

`{DATASET / 'test' / 'sample_005497.pt'}`

Map type: normalized `|Ez|`.

Colormap: NC-style perceptually smoother maps.

- CST reference / prediction: `viridis`, resampled to 1024 levels.
- Absolute error: `Reds`, resampled to 1024 levels.

Active layers selected by GT mean `|Ez| >= max_layer_mean * 0.05`:

{', '.join(f'L{i + 1:02d}' for i in active_layers)}

Folders:

- `active_layers/clean`: individual 300 DPI maps without text/colorbar for paper assembly.
- `active_layers/annotated`: individual 300 DPI maps with title/colorbar for checking.
- `all_layers_supplement/clean`: all 12 layers for supplementary assembly.
- `all_layers_supplement/annotated`: all 12 layers with title/colorbar.
"""
    (OUT_ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(f"Wrote sample 005497 layer maps to {OUT_ROOT}")
    print("Active layers:", ", ".join(f"L{i + 1:02d}" for i in active_layers))


if __name__ == "__main__":
    main()
