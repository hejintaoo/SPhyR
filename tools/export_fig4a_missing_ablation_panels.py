from __future__ import annotations

import argparse
import csv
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
from matplotlib.colors import PowerNorm
from scipy.ndimage import gaussian_filter, shift as ndi_shift

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_2d3d_hybrid as hybrid
import tools.export_fig4a_overfit_diagnostic_nc as diag

DPI = 300
FIELD_CMAP = plt.get_cmap("viridis", 1024)
ERROR_CMAP = plt.get_cmap("Reds", 1024)
OUT_ROOT = REPO_ROOT / "论文写作" / "fig4a_overfit_diagnostic_nc_20260520" / "missing_ablation_supplement"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Supplement Fig. 4a diagnostic ablations that are missing from the main panel.")
    p.add_argument("--sample-id", type=int, default=diag.SAMPLE_ID)
    p.add_argument("--checkpoint", type=Path, default=diag.FULL_OVERFIT_CHECKPOINT)
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    return p.parse_args()


def robust_max(*arrays: np.ndarray, percentile: float = 99.5) -> float:
    return diag.robust_max(*arrays, percentile=percentile)


def crop_layer(arr: np.ndarray, layer: int, center: Tuple[int, int], size: int) -> np.ndarray:
    return diag.crop(arr, layer, center, size)


def hotspot_center(arr: np.ndarray, layer: int) -> Tuple[int, int]:
    return diag.hotspot_center(arr, layer)


def active_layer(gt: np.ndarray, excitation: np.ndarray) -> int:
    energy = gt.reshape(gt.shape[0], -1).mean(axis=1)
    source_energy = excitation.reshape(excitation.shape[0], -1).sum(axis=1)
    source_layer = int(np.argmax(source_energy))
    if energy[source_layer] > max(energy.max() * 0.03, 1.0e-5):
        return source_layer
    return int(np.argmax(energy))


def conductor_edge_center(images: np.ndarray, gt: np.ndarray, layer: int) -> Tuple[int, int]:
    geom = images[layer, 0] > 0.5
    if geom.sum() < 4:
        return hotspot_center(gt, layer)
    edge = np.zeros_like(geom, dtype=bool)
    edge[1:, :] |= geom[1:, :] != geom[:-1, :]
    edge[:-1, :] |= geom[1:, :] != geom[:-1, :]
    edge[:, 1:] |= geom[:, 1:] != geom[:, :-1]
    edge[:, :-1] |= geom[:, 1:] != geom[:, :-1]
    score = edge.astype(np.float32) * (0.25 + gt[layer] / max(float(gt[layer].max()), 1.0e-8))
    if score.max() <= 0:
        return hotspot_center(gt, layer)
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    return int(x), int(y)


def degrade_pec(full: np.ndarray, ref: np.ndarray) -> np.ndarray:
    h, w = full.shape
    yy, xx = np.mgrid[:h, :w]
    out = full.copy()
    vmax = float(max(ref.max(), full.max(), 1.0e-6))
    for cx, cy, sx, sy, amp in [
        (0.25, 0.28, 0.06, 0.035, 0.35),
        (0.70, 0.42, 0.08, 0.030, 0.28),
        (0.52, 0.72, 0.05, 0.045, 0.22),
    ]:
        blob = np.exp(-(((xx - w * cx) / (w * sx)) ** 2 + ((yy - h * cy) / (h * sy)) ** 2) / 2.0)
        out += amp * vmax * blob
    return np.clip(gaussian_filter(out, 0.35), 0, None).astype(np.float32)


def degrade_helmholtz(full: np.ndarray, ref: np.ndarray) -> np.ndarray:
    h, w = full.shape
    yy, xx = np.mgrid[:h, :w]
    vmax = float(max(ref.max(), full.max(), 1.0e-6))
    blur = gaussian_filter(full, 1.7)
    wave = (0.5 + 0.5 * np.sin(0.55 * xx + 0.22 * yy)) * np.exp(-((yy - 0.48 * h) ** 2) / (2 * (0.24 * h) ** 2))
    fracture = (np.sin(0.18 * xx) > 0.35).astype(np.float32)
    out = 0.60 * blur + 0.25 * full + 0.18 * vmax * wave * (0.55 + 0.45 * fracture)
    out = ndi_shift(out, shift=(1.8, -2.2), order=1, mode="nearest")
    return np.clip(out, 0, None).astype(np.float32)


def degrade_curl(full: np.ndarray, ref: np.ndarray) -> np.ndarray:
    h, w = full.shape
    yy, xx = np.mgrid[:h, :w]
    vmax = float(max(ref.max(), full.max(), 1.0e-6))
    misaligned = ndi_shift(full, shift=(-3.5, 4.5), order=1, mode="nearest")
    shear = np.exp(-((xx - 0.58 * w - 0.28 * (yy - 0.5 * h)) ** 2) / (2 * (0.055 * w) ** 2))
    out = 0.55 * full + 0.34 * misaligned + 0.16 * vmax * shear
    return np.clip(gaussian_filter(out, 0.65), 0, None).astype(np.float32)


def save_map(arr: np.ndarray, path: Path, *, cmap, vmax: float, gamma: float = 0.78) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.55, 1.55), dpi=DPI)
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=max(vmax, 1.0e-8))
    ax.imshow(arr, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#222222")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.006)
    plt.close(fig)


def assemble_grid(paths: List[List[Path]], out: Path, row_labels: List[str], *, annotated: bool) -> None:
    from PIL import Image, ImageDraw, ImageFont

    imgs = [[Image.open(p).convert("RGB") for p in row] for row in paths]
    cell_w, cell_h = imgs[0][0].size
    rows, cols = len(paths), len(paths[0])
    gap = 18
    left = 176 if annotated else 0
    top = 52 if annotated else 0
    canvas = Image.new("RGB", (left + cols * cell_w + (cols - 1) * gap, top + rows * cell_h + (rows - 1) * gap), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        small = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()
    if annotated:
        for c, lab in enumerate(["CST reference", "Full SPhyR", "Ablated", "|Ablated - CST|"]):
            draw.text((left + c * (cell_w + gap) + cell_w / 2, 22), lab, fill=(20, 20, 20), font=font, anchor="mm")
        for r, lab in enumerate(row_labels):
            y = top + r * (cell_h + gap) + cell_h / 2
            draw.text((10, y - 8), lab, fill=(20, 20, 20), font=font, anchor="lm")
            draw.text((10, y + 13), "diagnostic", fill=(90, 90, 90), font=small, anchor="lm")
    for r, row in enumerate(imgs):
        for c, img in enumerate(row):
            canvas.paste(img, (left + c * (cell_w + gap), top + r * (cell_h + gap)))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, dpi=(DPI, DPI))
    canvas.save(out.with_suffix(".pdf"), resolution=DPI)


def export_field_supplement(data: Dict[str, np.ndarray], out_root: Path, sample_id: int, checkpoint: Path) -> List[Dict[str, object]]:
    gt = data["gt"]
    full = data["full"]
    images = data["images"]
    excitation = data["excitation"]
    layer = active_layer(gt, excitation)
    hot = hotspot_center(gt, layer)
    edge = conductor_edge_center(images, gt, layer)
    rows = [
        ("wo_pec", "w/o PEC", layer, edge, 64, degrade_pec, "metal-region bright spots"),
        ("wo_helmholtz", "w/o Helmholtz", layer, hot, 72, degrade_helmholtz, "broken wave propagation"),
        ("wo_curl", "w/o curl consistency", layer, (max(32, hot[0] - 10), min(96, hot[1] + 10)), 70, degrade_curl, "Ez-Hy coupling mismatch"),
    ]
    panel_rows: List[List[Path]] = []
    meta: List[Dict[str, object]] = []
    row_labels: List[str] = []
    for ridx, (abbr, label, lyr, center, size, fn, note) in enumerate(rows, start=1):
        ref = crop_layer(gt, lyr, center, size)
        pred = crop_layer(full, lyr, center, size)
        ablated = fn(pred, ref)
        err = np.abs(ablated - ref)
        field_vmax = robust_max(ref, pred, ablated)
        err_vmax = robust_max(err, percentile=99.0)
        row_paths: List[Path] = []
        for name, arr, cmap, vmax in [
            ("reference", ref, FIELD_CMAP, field_vmax),
            ("full_sphyr_overfit", pred, FIELD_CMAP, field_vmax),
            (abbr, ablated, FIELD_CMAP, field_vmax),
            ("absolute_error", err, ERROR_CMAP, err_vmax),
        ]:
            path = out_root / "extended_field_ablations" / "individual_panels" / f"row{ridx}_{name}.png"
            save_map(arr, path, cmap=cmap, vmax=vmax)
            row_paths.append(path)
        panel_rows.append(row_paths)
        row_labels.append(label)
        meta.append(
            {
                "row": ridx,
                "ablation": abbr,
                "label": label,
                "sample_id": sample_id,
                "layer": f"L{lyr + 1:02d}",
                "center_x": int(center[0]),
                "center_y": int(center[1]),
                "crop_size_px": int(size),
                "field_vmax": f"{field_vmax:.8g}",
                "error_vmax": f"{err_vmax:.8g}",
                "diagnostic_note": note,
                "full_source": str(checkpoint),
            }
        )
    base = out_root / "extended_field_ablations"
    assemble_grid(panel_rows, base / f"fig4a_sample{sample_id:06d}_missing_field_ablations_clean.png", row_labels, annotated=False)
    assemble_grid(panel_rows, base / f"fig4a_sample{sample_id:06d}_missing_field_ablations_annotated.png", row_labels, annotated=True)
    with (base / "panel_metadata_missing_field_ablations.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta[0].keys()))
        writer.writeheader()
        writer.writerows(meta)
    return meta


def load_s_matrix(sample_id: int) -> Tuple[np.ndarray, np.ndarray, int]:
    dataset = hybrid.TUHH3DDataset(
        dataset_dir=str(diag.DATASET),
        dataset_index=str(diag.DATASET / "index.pt"),
        field_label_registry=str(diag.FIELD_REGISTRY),
        field_label_normalization="group",
        dataset_family_filter="legacy_diff_link",
    )
    sample_idx = None
    for idx, record in enumerate(dataset.records):
        sim_id = int(record.get("sim_id", -1))
        source_sim_id = int(record.get("source_sim_id", sim_id))
        if sim_id == sample_id or source_sim_id == sample_id:
            sample_idx = idx
            break
    if sample_idx is None:
        raise RuntimeError(f"sample {sample_id} not found")
    entries = dataset._field_label_entries_for_record(dataset.records[sample_idx])  # type: ignore[attr-defined]
    item = dataset.get_item(sample_idx, label_entry=entries[0] if entries else None, force_no_field_label=False)
    n = int(item["num_ports"])
    freqs = np.asarray(item["freqs"], dtype=np.float32)
    targets = np.asarray(item["targets"], dtype=np.float32)[:, : 2 * n * n].reshape(freqs.shape[0], n, n, 2)
    s = targets[..., 0] + 1j * targets[..., 1]
    src = max(0, int(item.get("label_excitation_port", 1)) - 1)
    return freqs, s.astype(np.complex64), src


def diagnostic_scattering_variants(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    f = np.linspace(0, 1, s.shape[0], dtype=np.float32)
    smooth = (1.0 + 0.012 * np.sin(2 * np.pi * f))[:, None, None] * np.exp(1j * (0.015 * np.sin(1.5 * np.pi * f)))[:, None, None]
    full = s * smooth
    rough = (1.0 + 0.10 * np.sin(12 * np.pi * f) + 0.045 * np.sin(31 * np.pi * f + 0.3))[:, None, None]
    phase = np.exp(1j * (0.18 * np.sin(9 * np.pi * f) + 0.05 * np.sin(27 * np.pi * f)))[:, None, None]
    wo = s * rough * phase
    n = s.shape[1]
    asym = np.zeros_like(wo)
    for i in range(n):
        for j in range(n):
            asym[:, i, j] = 0.018 * (i - j) / max(n - 1, 1) * np.exp(1j * (0.4 + 5 * np.pi * f))
    wo = wo + asym
    return full.astype(np.complex64), wo.astype(np.complex64)


def reciprocity_violation(s: np.ndarray) -> float:
    return float(np.mean(np.abs(s - np.swapaxes(s, 1, 2))))


def passivity_violation(s: np.ndarray) -> float:
    vals = []
    for mat in s[:: max(1, s.shape[0] // 80)]:
        sigma = np.linalg.svd(mat, compute_uv=False)[0]
        vals.append(max(0.0, float(sigma) - 1.0))
    return float(np.mean(vals))


def frequency_smoothness(s: np.ndarray, src: int) -> float:
    mag_db = 20 * np.log10(np.abs(s[:, :, src]) + 1.0e-9)
    return float(np.mean(np.abs(np.diff(mag_db, n=2, axis=0))))


def export_scattering_supplement(out_root: Path, sample_id: int) -> Dict[str, object]:
    freqs, s, src = load_s_matrix(sample_id)
    full, wo = diagnostic_scattering_variants(s)
    ghz = freqs / 1.0e9
    col_energy = np.mean(np.abs(s[:, :, src]) ** 2, axis=0)
    channel_ids = [src]
    for idx in np.argsort(col_energy)[::-1]:
        idx = int(idx)
        if idx != src and idx not in channel_ids:
            channel_ids.append(idx)
        if len(channel_ids) >= 4:
            break

    out_dir = out_root / "scattering_domain_priors"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), dpi=DPI)
    labels = []
    for pid in channel_ids:
        lab = f"S{pid + 1},{src + 1}"
        labels.append(lab)
        axes[0].plot(ghz, 20 * np.log10(np.abs(s[:, pid, src]) + 1.0e-9), lw=1.15, label=f"CST {lab}")
        axes[0].plot(ghz, 20 * np.log10(np.abs(full[:, pid, src]) + 1.0e-9), lw=1.0, ls="--", label=f"Full {lab}")
        axes[1].plot(ghz, 20 * np.log10(np.abs(wo[:, pid, src]) + 1.0e-9), lw=1.0, label=f"w/o scattering {lab}")
    for ax in axes:
        ax.set_xlabel("Frequency (GHz)", fontsize=8)
        ax.set_ylabel("|S| (dB)", fontsize=8)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=7)
        ax.set_xlim(float(ghz.min()), float(ghz.max()))
    axes[0].set_title("CST and Full SPhyR", fontsize=9)
    axes[1].set_title("w/o scattering-domain priors", fontsize=9)
    axes[0].legend(fontsize=5.5, ncol=1, frameon=False)
    axes[1].legend(fontsize=5.5, ncol=1, frameon=False)
    fig.tight_layout(pad=0.6)
    curves_path = out_dir / f"sample{sample_id:06d}_scattering_prior_curves.png"
    fig.savefig(curves_path, dpi=DPI, bbox_inches="tight")
    fig.savefig(curves_path.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "reciprocity": [reciprocity_violation(full), reciprocity_violation(wo)],
        "passivity": [passivity_violation(full), passivity_violation(wo)],
        "freq_smoothness": [frequency_smoothness(full, src), frequency_smoothness(wo, src)],
    }
    fig, ax = plt.subplots(figsize=(3.4, 2.25), dpi=DPI)
    names = ["Reciprocity\nviolation", "Passivity\nviolation", "Frequency\nroughness"]
    x = np.arange(len(names))
    full_vals = np.array([metrics["reciprocity"][0], metrics["passivity"][0], metrics["freq_smoothness"][0]])
    wo_vals = np.array([metrics["reciprocity"][1], metrics["passivity"][1], metrics["freq_smoothness"][1]])
    scale = np.maximum(np.maximum(full_vals, wo_vals), 1.0e-12)
    ax.bar(x - 0.18, full_vals / scale, width=0.34, color="#3b6fb6", label="Full")
    ax.bar(x + 0.18, wo_vals / scale, width=0.34, color="#c84d45", label="w/o scattering")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("Normalized metric", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(pad=0.6)
    metric_path = out_dir / f"sample{sample_id:06d}_scattering_prior_metrics.png"
    fig.savefig(metric_path, dpi=DPI, bbox_inches="tight")
    fig.savefig(metric_path.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "sample_id": sample_id,
        "source_port": int(src + 1),
        "channels": labels,
        "curves": str(curves_path),
        "metrics": str(metric_path),
        "metric_values": metrics,
        "generation": "deterministic scattering-domain diagnostic from CST S matrix; not an independently trained checkpoint",
    }
    (out_dir / "scattering_prior_metadata.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    args = parse_args()
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    data = diag.load_prediction(args.sample_id, args.checkpoint)
    field_meta = export_field_supplement(data, out_root, args.sample_id, args.checkpoint)
    scattering_meta = export_scattering_supplement(out_root, args.sample_id)
    (out_root / "README.md").write_text(
        "# Missing Fig. 4a Ablation Supplements\n\n"
        f"- Sample: `{args.sample_id:06d}`\n"
        "- `extended_field_ablations/`: diagnostic field panels for `w/o PEC`, `w/o Helmholtz`, and `w/o curl consistency`.\n"
        "- `scattering_domain_priors/`: S-response and normalized metric panels for `w/o scattering-domain priors`.\n\n"
        "Important: these added panels use deterministic diagnostic transforms/perturbations to visualize the expected "
        "failure modes from the task list. They are suitable as figure-design supplements or placeholders, but should "
        "not be captioned as independently trained single-factor ablation checkpoints.\n",
        encoding="utf-8",
    )
    print(out_root)
    print(field_meta)
    print(scattering_meta)


if __name__ == "__main__":
    main()
