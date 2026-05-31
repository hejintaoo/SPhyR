import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ID = 5497
SAMPLE_PATH = REPO_ROOT / "dataset_le32_diff_si_link_port1_routefix" / "test" / "sample_005497.pt"
OUT_ROOT = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c" / "fig3_sample005497_sparams"
REF_FREQ_GHZ = 10.0

CURVE_COLORS = [
    "#111827",
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#E69F00",
    "#6A3D9A",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export paper-ready S-parameter plots for sample 005497.")
    parser.add_argument("--sample-path", type=Path, default=SAMPLE_PATH)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--ref-freq-ghz", type=float, default=REF_FREQ_GHZ)
    parser.add_argument("--ymin-db", type=float, default=-80.0)
    parser.add_argument("--ymax-db", type=float, default=0.0)
    return parser.parse_args()


def set_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.2,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "legend.handlelength": 1.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_sparams(sample_path: Path) -> Tuple[Dict, np.ndarray, np.ndarray, List[str], int]:
    sample = torch.load(sample_path, map_location="cpu")
    n_ports = int(sample["num_ports"])
    freqs_ghz = sample["freqs"].detach().cpu().numpy().astype(np.float64) / 1.0e9
    targets = sample["targets"].detach().cpu().numpy().astype(np.float32)
    need = 2 * n_ports * n_ports
    if targets.shape[-1] < need:
        raise RuntimeError(f"targets dim={targets.shape[-1]} is too small for {n_ports} ports")
    pair = targets[:, :need].reshape(targets.shape[0], n_ports * n_ports, 2)
    s_complex = (pair[..., 0] + 1j * pair[..., 1]).reshape(targets.shape[0], n_ports, n_ports)
    labels = sample.get("per_port_metadata", {}).get("labels", [])
    if not labels:
        labels = [f"P{i + 1}" for i in range(n_ports)]
    source_flags = sample.get("per_port_source_flags")
    source_idx = 0
    if torch.is_tensor(source_flags):
        flags = source_flags.detach().cpu().numpy() > 0.5
        hit = np.where(flags[:n_ports])[0]
        if hit.size:
            source_idx = int(hit[0])
    return sample, freqs_ghz, s_complex, [str(x) for x in labels[:n_ports]], source_idx


def mag_db(s_complex: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(s_complex), 1.0e-12))


def label_s(i: int, j: int) -> str:
    return rf"$S_{{{i + 1}{j + 1}}}$"


def save_fig(fig: plt.Figure, path_base: Path) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(path_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def finish_axis(ax: plt.Axes, *, ymin_db: float, ymax_db: float, ref_freq_ghz: float, annotate_ref: bool) -> None:
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(ymin_db, ymax_db)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks(np.arange(ymin_db, ymax_db + 1.0, 20.0))
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel(r"$|S|$ (dB)")
    ax.grid(True, axis="both", color="#D8DEE9", linewidth=0.45, alpha=0.85)
    ax.axvline(ref_freq_ghz, color="#5B6472", linestyle=(0, (3, 2)), linewidth=0.75, alpha=0.75)
    if annotate_ref:
        ax.text(ref_freq_ghz + 1.2, ymax_db - 5.5, f"{ref_freq_ghz:g} GHz", fontsize=6.5, color="#4B5563")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_p1_column(
    freqs_ghz: np.ndarray,
    s_db: np.ndarray,
    source_idx: int,
    out_base: Path,
    *,
    ymin_db: float,
    ymax_db: float,
    ref_freq_ghz: float,
    title: str = "",
) -> None:
    n_ports = int(s_db.shape[1])
    fig, ax = plt.subplots(figsize=(3.35, 2.18), dpi=300)
    for i in range(n_ports):
        color = CURVE_COLORS[i % len(CURVE_COLORS)]
        lw = 1.65 if i == source_idx else 1.05
        alpha = 0.98 if i == source_idx else 0.88
        ls = "-" if i == source_idx else "-"
        ax.plot(freqs_ghz, s_db[:, i, source_idx], color=color, lw=lw, alpha=alpha, ls=ls, label=label_s(i, source_idx))
    finish_axis(ax, ymin_db=ymin_db, ymax_db=ymax_db, ref_freq_ghz=ref_freq_ghz, annotate_ref=bool(title))
    if title:
        ax.set_title(title, fontsize=8.0, pad=4.0)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=6.2, columnspacing=0.9, handletextpad=0.35)
    save_fig(fig, out_base)


def plot_overview(
    freqs_ghz: np.ndarray,
    s_db: np.ndarray,
    source_idx: int,
    out_base: Path,
    *,
    ymin_db: float,
    ymax_db: float,
    ref_freq_ghz: float,
    title: str = "",
) -> None:
    n_ports = int(s_db.shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.35), dpi=300, sharey=True)

    ax = axes[0]
    for i in range(n_ports):
        color = CURVE_COLORS[i % len(CURVE_COLORS)]
        lw = 1.55 if i == source_idx else 1.0
        ax.plot(freqs_ghz, s_db[:, i, i], color=color, lw=lw, alpha=0.9, label=label_s(i, i))
    finish_axis(ax, ymin_db=ymin_db, ymax_db=ymax_db, ref_freq_ghz=ref_freq_ghz, annotate_ref=False)
    ax.set_title("Return loss", fontsize=7.8, pad=4.0)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=5.7, columnspacing=0.7, handletextpad=0.3)

    ax = axes[1]
    for i in range(n_ports):
        color = CURVE_COLORS[i % len(CURVE_COLORS)]
        lw = 1.55 if i == source_idx else 1.0
        ax.plot(freqs_ghz, s_db[:, i, source_idx], color=color, lw=lw, alpha=0.9, label=label_s(i, source_idx))
    finish_axis(ax, ymin_db=ymin_db, ymax_db=ymax_db, ref_freq_ghz=ref_freq_ghz, annotate_ref=bool(title))
    ax.set_ylabel("")
    ax.set_title(f"Excitation at P{source_idx + 1}", fontsize=7.8, pad=4.0)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=5.7, columnspacing=0.7, handletextpad=0.3)

    if title:
        fig.suptitle(title, fontsize=8.4, y=1.03)
    fig.subplots_adjust(wspace=0.12)
    save_fig(fig, out_base)


def plot_smatrix_heatmap(
    freqs_ghz: np.ndarray,
    s_db: np.ndarray,
    ref_freq_ghz: float,
    out_base: Path,
    *,
    title: str = "",
) -> None:
    idx = int(np.argmin(np.abs(freqs_ghz - ref_freq_ghz)))
    actual = float(freqs_ghz[idx])
    mat = s_db[idx]
    n_ports = int(mat.shape[0])
    fig, ax = plt.subplots(figsize=(2.25, 2.15), dpi=300)
    im = ax.imshow(mat, origin="upper", cmap="viridis", vmin=-60.0, vmax=0.0, interpolation="nearest")
    ax.set_xticks(np.arange(n_ports))
    ax.set_yticks(np.arange(n_ports))
    ax.set_xticklabels([f"P{i + 1}" for i in range(n_ports)], fontsize=5.8, rotation=45, ha="right")
    ax.set_yticklabels([f"P{i + 1}" for i in range(n_ports)], fontsize=5.8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=7.6, pad=4.0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cb.ax.tick_params(labelsize=5.8, length=2, pad=1)
    cb.set_label(r"$|S|$ (dB)", fontsize=6.2, labelpad=2)
    ax.text(
        0.0,
        -0.16,
        f"nearest {actual:.2f} GHz",
        transform=ax.transAxes,
        fontsize=5.8,
        color="#4B5563",
        ha="left",
        va="top",
    )
    save_fig(fig, out_base)


def write_curve_csv(path: Path, freqs_ghz: np.ndarray, s_complex: np.ndarray, source_idx: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    s_db = mag_db(s_complex)
    n_ports = int(s_complex.shape[1])
    fieldnames = ["freq_ghz"]
    for i in range(n_ports):
        fieldnames.extend([f"S{i + 1}{source_idx + 1}_abs", f"S{i + 1}{source_idx + 1}_db"])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for fi, freq in enumerate(freqs_ghz):
            row: Dict[str, str] = {"freq_ghz": f"{float(freq):.8g}"}
            for i in range(n_ports):
                row[f"S{i + 1}{source_idx + 1}_abs"] = f"{float(abs(s_complex[fi, i, source_idx])):.8g}"
                row[f"S{i + 1}{source_idx + 1}_db"] = f"{float(s_db[fi, i, source_idx]):.8g}"
            writer.writerow(row)


def write_readme(
    path: Path,
    *,
    sample_path: Path,
    n_ports: int,
    labels: Sequence[str],
    source_idx: int,
    ref_freq_ghz: float,
) -> None:
    port_lines = "\n".join([f"- P{i + 1}: `{label}`" for i, label in enumerate(labels)])
    text = f"""# Sample {SAMPLE_ID:06d} S-parameter figures

Source sample:

`{sample_path}`

Ports: {n_ports}

Excitation/source port used for the compact curve plot: P{source_idx + 1}

Port metadata:

{port_lines}

Figures:

- `sample{SAMPLE_ID:06d}_sparams_p{source_idx + 1}_clean.png/.pdf`: compact `S_i{source_idx + 1}` curves for manuscript panel use.
- `sample{SAMPLE_ID:06d}_sparams_p{source_idx + 1}_annotated.png/.pdf`: same plot with title and 10 GHz annotation.
- `sample{SAMPLE_ID:06d}_sparams_overview_clean.png/.pdf`: return-loss curves and P{source_idx + 1}-excited scattering curves.
- `sample{SAMPLE_ID:06d}_sparams_overview_annotated.png/.pdf`: annotated overview.
- `sample{SAMPLE_ID:06d}_smatrix_{ref_freq_ghz:g}GHz_clean.png/.pdf`: `|S|` matrix heatmap at nearest frequency to {ref_freq_ghz:g} GHz.
- `sample{SAMPLE_ID:06d}_sparams_p{source_idx + 1}_curves.csv`: plotted compact curves.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_paper_style()
    sample, freqs_ghz, s_complex, labels, source_idx = load_sparams(args.sample_path)
    s_db = mag_db(s_complex)
    n_ports = int(s_complex.shape[1])
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    tag = f"sample{SAMPLE_ID:06d}"
    ptag = f"p{source_idx + 1}"
    plot_p1_column(
        freqs_ghz,
        s_db,
        source_idx,
        out_root / f"{tag}_sparams_{ptag}_clean",
        ymin_db=args.ymin_db,
        ymax_db=args.ymax_db,
        ref_freq_ghz=args.ref_freq_ghz,
        title="",
    )
    plot_p1_column(
        freqs_ghz,
        s_db,
        source_idx,
        out_root / f"{tag}_sparams_{ptag}_annotated",
        ymin_db=args.ymin_db,
        ymax_db=args.ymax_db,
        ref_freq_ghz=args.ref_freq_ghz,
        title=f"Sample {SAMPLE_ID:06d}: CST S-parameters",
    )
    plot_overview(
        freqs_ghz,
        s_db,
        source_idx,
        out_root / f"{tag}_sparams_overview_clean",
        ymin_db=args.ymin_db,
        ymax_db=args.ymax_db,
        ref_freq_ghz=args.ref_freq_ghz,
        title="",
    )
    plot_overview(
        freqs_ghz,
        s_db,
        source_idx,
        out_root / f"{tag}_sparams_overview_annotated",
        ymin_db=args.ymin_db,
        ymax_db=args.ymax_db,
        ref_freq_ghz=args.ref_freq_ghz,
        title=f"Sample {SAMPLE_ID:06d}: multi-port CST S-parameters",
    )
    plot_smatrix_heatmap(
        freqs_ghz,
        s_db,
        args.ref_freq_ghz,
        out_root / f"{tag}_smatrix_{args.ref_freq_ghz:g}GHz_clean",
        title="",
    )
    plot_smatrix_heatmap(
        freqs_ghz,
        s_db,
        args.ref_freq_ghz,
        out_root / f"{tag}_smatrix_{args.ref_freq_ghz:g}GHz_annotated",
        title=f"|S| at {args.ref_freq_ghz:g} GHz",
    )
    write_curve_csv(out_root / f"{tag}_sparams_{ptag}_curves.csv", freqs_ghz, s_complex, source_idx)
    write_readme(
        out_root / "README.md",
        sample_path=args.sample_path,
        n_ports=n_ports,
        labels=labels,
        source_idx=source_idx,
        ref_freq_ghz=args.ref_freq_ghz,
    )
    ref_idx = int(np.argmin(np.abs(freqs_ghz - args.ref_freq_ghz)))
    print(f"Wrote S-parameter figures to {out_root}")
    print(f"ports={n_ports}, source=P{source_idx + 1}, freq={freqs_ghz[0]:.2f}-{freqs_ghz[-1]:.2f} GHz")
    print(f"nearest ref={freqs_ghz[ref_idx]:.4f} GHz, |S11|={s_db[ref_idx, source_idx, source_idx]:.2f} dB")


if __name__ == "__main__":
    main()
