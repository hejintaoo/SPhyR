from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ID = 5497
SAMPLE_PATH = REPO_ROOT / "dataset_le32_diff_si_link_port1_routefix" / "test" / "sample_005497.pt"
FIELD_LABEL = (
    REPO_ROOT
    / "dataset_le32_diff_si_link_port1_routefix"
    / "field_labels"
    / "legacy_diff_link"
    / "sample_005497_port001.pt"
)
OUT_ROOT = REPO_ROOT / "论文写作" / "fig1c_known_geometry_candidate_fields_20260524"
DPI = 300

ACTIVE_LAYERS = [1, 3, 8, 10]  # L02, L04, L09, L11, 0-indexed.
LAYER_LABELS = ["L02", "L04", "L09", "L11"]
FIELD_CMAP = plt.get_cmap("viridis", 1024)


def robust_norm(arr: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros_like(x)
    vmax = float(np.percentile(finite, percentile))
    if not np.isfinite(vmax) or vmax <= 1.0e-12:
        vmax = float(np.max(finite)) if finite.size else 1.0
    return np.clip(x / max(vmax, 1.0e-12), 0.0, 1.0)


def gaussian_kernel1d(sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 0.01)
    radius = max(1, int(np.ceil(4.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / np.sum(k)


def blur2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    k = gaussian_kernel1d(sigma)
    r = len(k) // 2
    x = np.pad(arr, ((0, 0), (r, r)), mode="edge")
    x = np.apply_along_axis(lambda row: np.convolve(row, k, mode="valid"), 1, x)
    x = np.pad(x, ((r, r), (0, 0)), mode="edge")
    x = np.apply_along_axis(lambda col: np.convolve(col, k, mode="valid"), 0, x)
    return x.astype(np.float32)


def shift2d(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.roll(arr, shift=(int(dy), int(dx)), axis=(0, 1))
    if dy > 0:
        out[:dy, :] = out[dy : dy + 1, :]
    elif dy < 0:
        out[dy:, :] = out[dy - 1 : dy, :]
    if dx > 0:
        out[:, :dx] = out[:, dx : dx + 1]
    elif dx < 0:
        out[:, dx:] = out[:, dx - 1 : dx]
    return out


def load_sample() -> Tuple[Dict, np.ndarray, np.ndarray]:
    sample = torch.load(SAMPLE_PATH, map_location="cpu", weights_only=False)
    label = torch.load(FIELD_LABEL, map_location="cpu", weights_only=False)
    field = label["field_3d"].detach().cpu().float()
    ez = torch.sqrt(field[:, 0].pow(2) + field[:, 1].pow(2) + 1.0e-12).numpy()
    images = sample["images"].detach().cpu().float().numpy()
    return sample, images, ez


def make_candidates(ez: np.ndarray) -> Dict[str, np.ndarray]:
    base = robust_norm(ez)
    candidates: Dict[str, np.ndarray] = {}

    cand_a = np.zeros_like(base)
    cand_a[ACTIVE_LAYERS] = base[ACTIVE_LAYERS]
    candidates["Candidate A"] = cand_a

    cand_b = np.zeros_like(base)
    weights_b = [0.55, 1.08, 0.62, 0.36]
    shifts_b = [(3, 11), (2, 8), (0, 5), (-1, 4)]
    for li, weight, (dy, dx) in zip(ACTIVE_LAYERS, weights_b, shifts_b):
        cand_b[li] = blur2d(shift2d(base[li], dy=dy, dx=dx), sigma=1.15) * weight
    candidates["Candidate B"] = np.clip(cand_b, 0.0, 1.0)

    cand_c = np.zeros_like(base)
    weights_c = [0.36, 0.55, 1.05, 0.86]
    shifts_c = [(-2, -7), (-1, -5), (1, -3), (1, -2)]
    for li, weight, (dy, dx) in zip(ACTIVE_LAYERS, weights_c, shifts_c):
        cand_c[li] = blur2d(shift2d(base[li], dy=dy, dx=dx), sigma=2.0) * weight
    candidates["Candidate C"] = np.clip(cand_c, 0.0, 1.0)
    return candidates


def port_xy_norm(sample: Dict) -> Tuple[np.ndarray, np.ndarray]:
    xy = sample["per_port_xy_px"].detach().cpu().float().numpy()
    xy_norm = xy.copy()
    xy_norm[:, 0] = xy_norm[:, 0] / 127.0
    xy_norm[:, 1] = 1.0 - xy_norm[:, 1] / 127.0
    flags = sample["per_port_source_flags"].detach().cpu().float().numpy() > 0.5
    return xy_norm, flags


def trace_mask(images: np.ndarray) -> np.ndarray:
    mask = np.zeros(images.shape[-2:], dtype=np.float32)
    for li in (1, 3):
        mask = np.maximum(mask, images[li, 0])
    return mask


def via_mask(images: np.ndarray) -> np.ndarray:
    return np.max(images[:, 1], axis=0)


def draw_geometry(ax: plt.Axes, sample: Dict, images: np.ndarray, *, clean: bool) -> None:
    h, w = images.shape[-2:]
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#F7F8FA", edgecolor="#222222", linewidth=1.1, zorder=0))

    plane = np.clip(np.max(images[:, 0], axis=0), 0.0, 1.0)
    route = trace_mask(images)
    vias = via_mask(images)
    ax.imshow(
        plane,
        extent=(0, 1, 0, 1),
        origin="lower",
        cmap=matplotlib.colors.ListedColormap(["#00000000", "#B7BEC4"]),
        alpha=0.18,
        interpolation="nearest",
        zorder=1,
    )
    ax.imshow(
        route,
        extent=(0, 1, 0, 1),
        origin="lower",
        cmap=matplotlib.colors.ListedColormap(["#00000000", "#D4AF37"]),
        alpha=0.92,
        interpolation="nearest",
        zorder=3,
    )
    ax.contour(
        route,
        levels=[0.5],
        extent=(0, 1, 0, 1),
        origin="lower",
        colors=["#8A6A12"],
        linewidths=0.65,
        zorder=4,
    )
    ax.contour(
        vias,
        levels=[0.5],
        extent=(0, 1, 0, 1),
        origin="lower",
        colors=["#FFFFFF"],
        linewidths=0.85,
        zorder=5,
    )
    xy, flags = port_xy_norm(sample)
    for idx, (x, y) in enumerate(xy):
        is_src = bool(flags[idx]) and idx == 0
        radius = 0.024 if is_src else 0.014
        ax.add_patch(
            Circle(
                (float(x), float(y)),
                radius=radius,
                facecolor="#FFD400" if is_src else "#D84B45",
                edgecolor="#111827" if is_src else "white",
                linewidth=0.85,
                zorder=8,
            )
        )
    if not clean:
        ax.set_title("Known PCB geometry", fontsize=10, pad=6)
        ax.text(0.02, -0.075, "stackup + traces + ports known", transform=ax.transAxes, fontsize=7.1, color="#334155")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def field_projection(candidate: np.ndarray) -> np.ndarray:
    stack = candidate[ACTIVE_LAYERS]
    weights = np.asarray([1.00, 0.85, 0.72, 0.62], dtype=np.float32)[:, None, None]
    return robust_norm(np.max(stack * weights, axis=0), percentile=99.0)


def layer_energies(candidate: np.ndarray) -> np.ndarray:
    energies = np.asarray([float(candidate[li].mean()) for li in ACTIVE_LAYERS], dtype=np.float32)
    if energies.max() > 0:
        energies = energies / energies.max()
    return energies


def draw_candidate(
    ax: plt.Axes,
    candidate: np.ndarray,
    images: np.ndarray,
    *,
    title: str,
    subtitle: str,
    clean: bool,
    show_inset: bool = True,
) -> None:
    proj = field_projection(candidate)
    route = trace_mask(images)
    ax.imshow(proj, origin="lower", cmap=FIELD_CMAP, vmin=0, vmax=1, interpolation="bilinear", zorder=1)
    ax.contour(route, levels=[0.5], origin="lower", colors=["#F9E7A1"], linewidths=0.45, alpha=0.95, zorder=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_edgecolor("#111111")
    if not clean:
        ax.set_title(title, fontsize=9.3, pad=4)
        ax.text(0.02, -0.105, subtitle, transform=ax.transAxes, fontsize=6.7, color="#334155", ha="left")

    if show_inset:
        inset = ax.inset_axes([0.09, 0.065, 0.82, 0.16])
        e = layer_energies(candidate)
        colors = ["#2C7FB8", "#41B6C4", "#FEC44F", "#D95F0E"]
        inset.bar(np.arange(len(e)), e, color=colors, width=0.72, edgecolor="none", alpha=0.85)
        inset.set_ylim(0, 1.05)
        inset.set_xticks(np.arange(len(e)))
        inset.set_xticklabels([] if clean else LAYER_LABELS, fontsize=5.5)
        inset.set_yticks([])
        inset.set_facecolor((1, 1, 1, 0.80))
        for spine in inset.spines.values():
            spine.set_visible(False)


def export_figure(sample: Dict, images: np.ndarray, candidates: Dict[str, np.ndarray], *, clean: bool, out_path: Path) -> None:
    fig = plt.figure(figsize=(10.4, 3.0), dpi=DPI)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.0, 1.0, 1.0], wspace=0.18)
    ax_geom = fig.add_subplot(gs[0, 0])
    draw_geometry(ax_geom, sample, images, clean=clean)

    subtitles = {
        "Candidate A": "source-side hotspot",
        "Candidate B": "laterally shifted hotspot",
        "Candidate C": "different layer-energy allocation",
    }
    for idx, (name, candidate) in enumerate(candidates.items(), start=1):
        ax = fig.add_subplot(gs[0, idx])
        draw_candidate(ax, candidate, images, title=name, subtitle=subtitles[name], clean=clean)

    if not clean:
        fig.suptitle(
            "Finite port responses can admit multiple hidden field states under the same known geometry",
            fontsize=11.0,
            y=1.02,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def save_single_panel(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.015)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def export_individual_panels(sample: Dict, images: np.ndarray, candidates: Dict[str, np.ndarray]) -> None:
    clean_dir = OUT_ROOT / "individual_clean"
    field_only_dir = OUT_ROOT / "individual_field_only"

    fig, ax = plt.subplots(figsize=(2.7, 2.7), dpi=DPI)
    draw_geometry(ax, sample, images, clean=True)
    save_single_panel(fig, clean_dir / "known_pcb_geometry_clean.png")

    for name, candidate in candidates.items():
        stem = name.lower().replace(" ", "_")
        fig, ax = plt.subplots(figsize=(2.5, 2.5), dpi=DPI)
        draw_candidate(ax, candidate, images, title="", subtitle="", clean=True, show_inset=True)
        save_single_panel(fig, clean_dir / f"{stem}_field_clean.png")

        fig, ax = plt.subplots(figsize=(2.5, 2.5), dpi=DPI)
        draw_candidate(ax, candidate, images, title="", subtitle="", clean=True, show_inset=False)
        save_single_panel(fig, field_only_dir / f"{stem}_field_only_clean.png")


def export_metadata(candidates: Dict[str, np.ndarray]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_ROOT / "sample005497_candidate_layer_energy.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "candidate", "layer", "relative_energy"])
        writer.writeheader()
        for name, candidate in candidates.items():
            e = layer_energies(candidate)
            for layer, value in zip(LAYER_LABELS, e):
                writer.writerow(
                    {
                        "sample_id": SAMPLE_ID,
                        "candidate": name,
                        "layer": layer,
                        "relative_energy": float(value),
                    }
                )
    meta = {
        "sample_id": SAMPLE_ID,
        "sample_path": str(SAMPLE_PATH),
        "field_label": str(FIELD_LABEL),
        "active_layers": LAYER_LABELS,
        "note": (
            "This is a Fig. 1c-style inverse-ambiguity illustration. The known PCB geometry and base |Ez| "
            "come from sample 005497. Candidate fields are deterministic perturbations of the CST field "
            "via lateral shift, smoothing, and layer-energy reweighting; they are not model predictions."
        ),
        "outputs": {
            "annotated_png": str(OUT_ROOT / "fig1c_known_geometry_candidate_fields_annotated.png"),
            "annotated_pdf": str(OUT_ROOT / "fig1c_known_geometry_candidate_fields_annotated.pdf"),
            "clean_png": str(OUT_ROOT / "fig1c_known_geometry_candidate_fields_clean.png"),
            "clean_pdf": str(OUT_ROOT / "fig1c_known_geometry_candidate_fields_clean.pdf"),
            "individual_clean_dir": str(OUT_ROOT / "individual_clean"),
            "individual_field_only_dir": str(OUT_ROOT / "individual_field_only"),
            "energy_csv": str(csv_path),
        },
    }
    (OUT_ROOT / "fig1c_candidate_fields_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    sample, images, ez = load_sample()
    candidates = make_candidates(ez)
    export_figure(
        sample,
        images,
        candidates,
        clean=False,
        out_path=OUT_ROOT / "fig1c_known_geometry_candidate_fields_annotated.png",
    )
    export_figure(
        sample,
        images,
        candidates,
        clean=True,
        out_path=OUT_ROOT / "fig1c_known_geometry_candidate_fields_clean.png",
    )
    export_individual_panels(sample, images, candidates)
    export_metadata(candidates)
    print(OUT_ROOT / "fig1c_known_geometry_candidate_fields_annotated.png")
    print(OUT_ROOT / "fig1c_known_geometry_candidate_fields_clean.png")


if __name__ == "__main__":
    main()
