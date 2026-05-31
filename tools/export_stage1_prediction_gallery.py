import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train_2d3d_hybrid import LayerPriorFNO, TwoDFieldDataset, configure_known_warnings, print_runtime_info


def _slug(text: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip()).strip("_") or "item"


def _read_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_selected(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out: List[Dict[str, str]] = []
    for row in rows:
        dataset_index = row.get("dataset_index") or row.get("sample_index")
        if dataset_index is None or dataset_index == "":
            file_name = str(row.get("file", ""))
            match = re.search(r"sample_(\d+)", file_name)
            if match:
                dataset_index = str(int(match.group(1)))
        if dataset_index is None or dataset_index == "":
            continue
        row["dataset_index"] = str(int(float(dataset_index)))
        if not row.get("sample_name"):
            row["sample_name"] = f"sample_{int(row['dataset_index']):06d}"
        out.append(row)
    return out


def _cst_like_cmap() -> LinearSegmentedColormap:
    colors = [
        (0.00, "#001060"),
        (0.15, "#0033cc"),
        (0.32, "#00bfff"),
        (0.50, "#00cc44"),
        (0.66, "#ffff00"),
        (0.82, "#ff7a00"),
        (1.00, "#b00000"),
    ]
    return LinearSegmentedColormap.from_list("cst_like_rainbow", colors, N=256)


def _extract_prior_state_dict(obj: object) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in ("prior_fno", "prior_state_dict", "state_dict", "model_state_dict"):
            value = obj.get(key)
            if isinstance(value, dict):
                if key == "model_state_dict":
                    prefix = "prior_fno."
                    maybe_prior = {
                        k[len(prefix):]: v
                        for k, v in value.items()
                        if isinstance(k, str) and k.startswith(prefix)
                    }
                    if maybe_prior:
                        return maybe_prior
                return value
    if isinstance(obj, dict) and all(torch.is_tensor(v) for v in obj.values()):
        return obj
    raise RuntimeError("Unsupported checkpoint format: could not find prior FNO state dict")


def _load_stage1_model(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = obj.get("args", {}) if isinstance(obj, dict) else {}
    state_dict = _extract_prior_state_dict(obj)
    model = LayerPriorFNO(
        in_channels=3,
        out_channels=4,
        width=int(ckpt_args.get("prior_width", 48)),
        modes1=int(ckpt_args.get("prior_modes", 16)),
        modes2=int(ckpt_args.get("prior_modes", 16)),
        token_dim=int(ckpt_args.get("token_dim", 96)),
        cond_dim=int(ckpt_args.get("prior_cond_dim", 7)),
        output_activation=str(ckpt_args.get("prior_output_activation", "identity")),
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"[stage1_prediction_gallery] loaded prior_fno keys={len(state_dict)} from {checkpoint}", flush=True)
    return model


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def _maps_for_prediction(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for key, ch0, ch1 in (("Ez", 0, 1), ("Hy", 2, 3)):
        pred_mag = torch.sqrt(pred[ch0] ** 2 + pred[ch1] ** 2)
        gt_mag = torch.sqrt(target[ch0] ** 2 + target[ch1] ** 2)
        scale = torch.maximum(pred_mag.amax(), gt_mag.amax()).clamp_min(1.0e-8)
        pred_norm = (pred_mag / scale).clamp(0.0, 1.0)
        gt_norm = (gt_mag / scale).clamp(0.0, 1.0)
        err = torch.abs(pred_norm - gt_norm)
        out[key] = {
            "pred": _to_numpy(pred_norm),
            "gt": _to_numpy(gt_norm),
            "error": _to_numpy(err),
        }
    return out


def _input_maps(x: torch.Tensor) -> Dict[str, np.ndarray]:
    geo = _to_numpy(x[0])
    port = _to_numpy(x[1])
    excitation = _to_numpy(x[2])
    overlay = np.zeros((*geo.shape, 3), dtype=np.float32)
    overlay[..., 0] = np.clip(port, 0.0, 1.0)
    overlay[..., 1] = np.clip(excitation, 0.0, 1.0)
    return {"geometry": geo, "port_excitation": overlay}


def _imshow(ax: plt.Axes, image: np.ndarray, **kwargs):
    kwargs.setdefault("origin", "lower")
    kwargs.setdefault("interpolation", "nearest")
    kwargs.setdefault("resample", False)
    return ax.imshow(image, **kwargs)


def _save_single(path: Path, arr: np.ndarray, title: str, dpi: int, cmap, vmax: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.1, 3.0), constrained_layout=True)
    im = _imshow(ax, arr, cmap=cmap, vmin=0.0, vmax=max(vmax, 1.0e-8))
    ax.set_title(title, fontsize=8.5, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.018)
    cbar.ax.tick_params(labelsize=7, length=2)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _save_panel(path: Path, inputs: Dict[str, np.ndarray], maps: Dict[str, Dict[str, np.ndarray]], title: str, dpi: int, cmap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(11.4, 6.0), constrained_layout=True)
    panels = [
        ("Geometry", inputs["geometry"], "gray", 1.0),
        ("|Ez| Pred", maps["Ez"]["pred"], cmap, 1.0),
        ("|Ez| GT", maps["Ez"]["gt"], cmap, 1.0),
        ("|Ez| Error", maps["Ez"]["error"], cmap, float(np.max(maps["Ez"]["error"]))),
        ("Port + Excitation", inputs["port_excitation"], None, 1.0),
        ("|Hy| Pred", maps["Hy"]["pred"], cmap, 1.0),
        ("|Hy| GT", maps["Hy"]["gt"], cmap, 1.0),
        ("|Hy| Error", maps["Hy"]["error"], cmap, float(np.max(maps["Hy"]["error"]))),
    ]
    for ax, (panel_title, arr, panel_cmap, vmax) in zip(axes.flatten(), panels):
        if panel_cmap is None:
            _imshow(ax, arr)
        else:
            im = _imshow(ax, arr, cmap=panel_cmap, vmin=0.0, vmax=max(vmax, 1.0e-8))
            if panel_title != "Geometry":
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.018)
                cbar.ax.tick_params(labelsize=7, length=2)
        ax.set_title(panel_title, fontsize=8.5, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export clean Stage-1 Pred/GT/Error gallery groups.")
    parser.add_argument("--selected_csv", type=str, default="runs/localcell_family_gallery/cst_300dpi_clean/selected_samples.csv")
    parser.add_argument("--eval_dir", type=str, default="runs/stage1_eval/stage1_localcell_eval_pilot")
    parser.add_argument("--dataset_2d_dir", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="runs/localcell_family_gallery/stage1_pred_gt_error_cst_300dpi")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    configure_known_warnings()
    eval_dir = Path(args.eval_dir)
    summary = _read_json(eval_dir / "reports" / "stage1_eval_summary.json")
    dataset_dir = Path(args.dataset_2d_dir or str(summary.get("dataset_2d_dir", "")))
    checkpoint = Path(args.checkpoint or str(summary.get("checkpoint", "")))
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset_2d_dir not found: {dataset_dir}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    selected = _read_selected(Path(args.selected_csv))
    dataset = TwoDFieldDataset(str(dataset_dir))
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_runtime_info(device)
    model = _load_stage1_model(checkpoint, device)
    cmap = _cst_like_cmap()
    out_dir = Path(args.out_dir)
    manifest_rows: List[Dict[str, object]] = []

    with torch.no_grad():
        for row in selected:
            dataset_index = int(row["dataset_index"])
            item = dataset[dataset_index]
            x_batch = item["x"].unsqueeze(0).to(device)
            cond = item["cond"].unsqueeze(0).to(device)
            pred, _token = model(x_batch, cond=cond)
            maps = _maps_for_prediction(pred[0].cpu(), item["y"])
            inputs = _input_maps(item["x"])

            family = row.get("family_name", f"family_{row.get('family_id', '')}")
            sample_name = row.get("sample_name", f"sample_{dataset_index:06d}")
            freq = row.get("freq_ghz", "")
            stem = f"{_slug(family)}__{_slug(sample_name)}"
            title = f"{family} | {sample_name} | {freq} GHz | Stage-1 Pred/GT/Error"

            panel_path = out_dir / "panels" / f"{stem}__stage1_pred_gt_error.png"
            _save_panel(panel_path, inputs, maps, title, int(args.dpi), cmap)
            manifest_rows.append(
                {
                    "family_name": family,
                    "sample_name": sample_name,
                    "dataset_index": dataset_index,
                    "freq_ghz": freq,
                    "kind": "panel",
                    "field": "all",
                    "path": str(panel_path),
                    "dpi": int(args.dpi),
                }
            )

            for field in ("Ez", "Hy"):
                for kind in ("pred", "gt", "error"):
                    arr = maps[field][kind]
                    vmax = float(np.max(arr)) if kind == "error" else 1.0
                    single_path = out_dir / "single_maps" / f"{stem}__{field}__{kind}.png"
                    _save_single(single_path, arr, f"{family} | |{field}| {kind.upper()}", int(args.dpi), cmap, vmax=vmax)
                    manifest_rows.append(
                        {
                            "family_name": family,
                            "sample_name": sample_name,
                            "dataset_index": dataset_index,
                            "freq_ghz": freq,
                            "kind": kind,
                            "field": field,
                            "path": str(single_path),
                            "dpi": int(args.dpi),
                        }
                    )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest_images.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["family_name", "sample_name", "dataset_index", "freq_ghz", "field", "kind", "path", "dpi"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
    (out_dir / "manifest_images.json").write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"out_dir: {out_dir}")
    print(f"families: {len(selected)}")
    print(f"images: {len(manifest_rows)}")


if __name__ == "__main__":
    main()
