from __future__ import annotations

import argparse
import csv
import json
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

import tools.predict_diff_si_link_test_gallery as gallery
import train_2d3d_hybrid as hybrid
from tools import export_transfer_zero_shot_family_panels as transfer


DPI = 300

ZERO_CHECKPOINT = (
    REPO_ROOT
    / "runs"
    / "hybrid_2d3d"
    / "final"
    / "multiport_pec_projection_20260522"
    / "stage2_soft_hotspot_pec_projection_train_r4"
    / "checkpoints"
    / "model_best.pt"
)

TARGETS = [
    {
        "slug": "diff_array_sample103012_p003",
        "family_label": "Diff-array",
        "family": "tuhh_diff_array_lhs",
        "sim_id": 103012,
        "source_port": 3,
        "fewshot_checkpoint": REPO_ROOT
        / "runs"
        / "hybrid_2d3d"
        / "final"
        / "transfer_fewshot_20260521"
        / "overfit_diff103012_P03_fieldonly_pec"
        / "checkpoints"
        / "model_last.pt",
    },
    {
        "slug": "se_array_sample200352_p005_crosslayer",
        "family_label": "SE-array",
        "family": "tuhh_se_array_lhs",
        "sim_id": 200352,
        "source_port": 5,
        "fewshot_checkpoint": REPO_ROOT
        / "runs"
        / "hybrid_2d3d"
        / "final"
        / "transfer_fewshot_20260521"
        / "overfit_se200352_P05_crosslayer_from_k10_smooth"
        / "checkpoints"
        / "model_last.pt",
    },
]

TYPE_STYLES = {
    "Reference": {"color": "#111111", "linestyle": "-", "marker": None, "linewidth": 1.65},
    "Zero-shot": {"color": "#0072BD", "linestyle": "-", "marker": "o", "linewidth": 1.15},
    "Few-shot": {"color": "#D95319", "linestyle": "-", "marker": "^", "linewidth": 1.15},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export crosstalk S-parameter curves for transfer samples.")
    p.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "dataset_le32")
    p.add_argument(
        "--field-label-registry",
        type=Path,
        default=REPO_ROOT / "dataset_le32" / "field_label_registry_ref10GHz_v3.json",
    )
    p.add_argument("--zero-checkpoint", type=Path, default=ZERO_CHECKPOINT)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "论文写作" / "transfer_zero_shot_20260522" / "fig_transfer_sparam_crosstalk_20260523",
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--ymin-db", type=float, default=-80.0)
    p.add_argument("--ymax-db", type=float, default=5.0)
    p.add_argument("--marker-count", type=int, default=18)
    return p.parse_args()


def set_matlab_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.0,
            "axes.linewidth": 0.85,
            "axes.edgecolor": "#111111",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "xtick.major.width": 0.85,
            "ytick.major.width": 0.85,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#222222",
            "legend.framealpha": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def decode_s_complex(flat: torch.Tensor, n_ports: int) -> np.ndarray:
    need = 2 * int(n_ports) * int(n_ports)
    if int(flat.shape[-1]) < need:
        raise RuntimeError(f"S target dim={int(flat.shape[-1])} is too small for {n_ports} ports")
    x = flat[..., :need].detach().cpu().float().numpy()
    pair = x.reshape(*x.shape[:-1], int(n_ports) * int(n_ports), 2)
    s = pair[..., 0] + 1j * pair[..., 1]
    return s.reshape(*x.shape[:-1], int(n_ports), int(n_ports))


def mag_db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1.0e-12))


def item_num_ports(item: Dict[str, object]) -> int:
    value = item.get("num_ports")
    if torch.is_tensor(value):
        return int(value.item())
    return int(value)


def run_checkpoint(
    *,
    checkpoint: Path,
    target: Dict[str, object],
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(ckpt_args, dict):
        ckpt_args = {}
    field_label_normalization = hybrid.field_label_normalization_from_config(ckpt_args, default="group")
    dataset = hybrid.TUHH3DDataset(
        dataset_dir=str(args.dataset_dir),
        field_label_dir="",
        dataset_index=str(args.dataset_dir / "index.pt"),
        field_label_registry=str(args.field_label_registry),
        field_label_normalization=field_label_normalization,
    )
    model = gallery._build_model(dataset, ckpt_args, device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    item = transfer.find_item(
        dataset,
        sim_id=int(target["sim_id"]),
        port=int(target["source_port"]),
    )
    n_ports = item_num_ports(item)
    collate = hybrid.HybridCollateFn(max_freq_len=dataset.max_freq_len, max_target_dim=dataset.max_target_dim)
    batch = hybrid.move_batch_to_device(collate([item]), device)
    with torch.no_grad():
        out = model(batch)
    if "s_pred" not in out:
        raise RuntimeError(f"checkpoint did not produce s_pred: {checkpoint}")

    freq_mask = batch["freq_mask"][0].detach().cpu().bool()
    freqs = batch["freqs"][0][freq_mask].detach().cpu().float().numpy() / 1.0e9
    s_true = decode_s_complex(batch["targets"][0][freq_mask], n_ports)
    s_pred = decode_s_complex(out["s_pred"][0][freq_mask], n_ports)
    return freqs, s_true, s_pred, n_ports


def choose_crosstalk_ports(s_ref: np.ndarray, source_idx: int, top_k: int) -> List[int]:
    n_ports = int(s_ref.shape[1])
    ref_db = mag_db(s_ref)
    scores: List[Tuple[float, int]] = []
    for i in range(n_ports):
        if i == int(source_idx):
            continue
        channel_db = ref_db[:, i, int(source_idx)]
        score = float(np.percentile(channel_db, 95.0))
        scores.append((score, i))
    scores.sort(reverse=True)
    selected = [i for _, i in scores[: max(1, int(top_k))]]
    return selected


def s_label(out_port: int, src_port: int) -> str:
    return rf"$S_{{{out_port + 1}{src_port + 1}}}$"


def marker_every(n: int, marker_count: int) -> int:
    return max(1, int(np.ceil(max(n, 1) / max(int(marker_count), 1))))


def finish_axis(ax: plt.Axes, *, first: bool, last: bool, ymin: float, ymax: float) -> None:
    ax.set_ylim(float(ymin), float(ymax))
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.55, color="#B8B8B8", alpha=0.75)
    ax.minorticks_on()
    ax.grid(True, which="minor", axis="both", linestyle=":", linewidth=0.35, color="#D6D6D6", alpha=0.55)
    ax.tick_params(direction="in", top=True, right=True)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.85)
        ax.spines[side].set_color("#111111")
    if not last:
        ax.tick_params(labelbottom=False)
    if first:
        ax.legend(loc="lower right", fontsize=7.3, borderpad=0.35, handlelength=2.2)


def plot_target(
    *,
    target: Dict[str, object],
    freqs: np.ndarray,
    s_ref: np.ndarray,
    s_zero: np.ndarray,
    s_few: np.ndarray,
    selected_ports: List[int],
    out_base: Path,
    args: argparse.Namespace,
) -> Dict[str, object]:
    source_idx = int(target["source_port"]) - 1
    n_rows = len(selected_ports)
    fig_h = max(2.2, 1.15 * n_rows + 0.72)
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(7.7, fig_h),
        dpi=DPI,
        sharex=True,
        constrained_layout=False,
    )
    if n_rows == 1:
        axes = np.asarray([axes])
    markevery = marker_every(len(freqs), int(args.marker_count))
    ref_db = mag_db(s_ref)
    zero_db = mag_db(s_zero)
    few_db = mag_db(s_few)
    y_min = float(args.ymin_db)
    y_max = float(args.ymax_db)

    for row, out_idx in enumerate(selected_ports):
        ax = axes[row]
        series = [
            ("Reference", ref_db[:, out_idx, source_idx]),
            ("Zero-shot", zero_db[:, out_idx, source_idx]),
            ("Few-shot", few_db[:, out_idx, source_idx]),
        ]
        for name, y in series:
            style = TYPE_STYLES[name]
            ax.plot(
                freqs,
                y,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=float(style["linewidth"]),
                marker=style["marker"],
                markevery=markevery if style["marker"] else None,
                markersize=4.2,
                markerfacecolor="white" if style["marker"] else None,
                markeredgewidth=0.9,
                label=name,
            )
        ax.text(
            0.012,
            0.86,
            s_label(out_idx, source_idx),
            transform=ax.transAxes,
            fontsize=8.3,
            ha="left",
            va="center",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="#333333", linewidth=0.55),
        )
        finish_axis(ax, first=(row == 0), last=(row == n_rows - 1), ymin=y_min, ymax=y_max)

    axes[-1].set_xlabel("Frequency (GHz)")
    for ax in axes:
        ax.set_ylabel("|S| (dB)")
    axes[-1].set_xlim(float(np.nanmin(freqs)), float(np.nanmax(freqs)))
    fig.suptitle(
        f"{target['family_label']} sample {int(target['sim_id'])}, source P{int(target['source_port'])}",
        fontsize=9.2,
        y=0.995,
    )
    fig.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.11, hspace=0.10)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    csv_path = out_base.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["freq_ghz"]
        for out_idx in selected_ports:
            lab = f"S{out_idx + 1}_{source_idx + 1}"
            fields.extend([f"{lab}_ref_db", f"{lab}_zero_db", f"{lab}_few_db"])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for k, freq in enumerate(freqs):
            row: Dict[str, object] = {"freq_ghz": float(freq)}
            for out_idx in selected_ports:
                lab = f"S{out_idx + 1}_{source_idx + 1}"
                row[f"{lab}_ref_db"] = float(ref_db[k, out_idx, source_idx])
                row[f"{lab}_zero_db"] = float(zero_db[k, out_idx, source_idx])
                row[f"{lab}_few_db"] = float(few_db[k, out_idx, source_idx])
            writer.writerow(row)

    return {
        "target": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in target.items()
        },
        "source_idx": source_idx,
        "selected_ports": [int(i + 1) for i in selected_ports],
        "selected_labels": [f"S{i + 1},{source_idx + 1}" for i in selected_ports],
        "png": str(out_base.with_suffix(".png")),
        "pdf": str(out_base.with_suffix(".pdf")),
        "csv": str(csv_path),
    }


def main() -> None:
    args = parse_args()
    set_matlab_style()
    hybrid.configure_known_warnings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_meta: List[Dict[str, object]] = []
    for target in TARGETS:
        freqs_ref, s_ref, _, n_ports = run_checkpoint(
            checkpoint=Path(args.zero_checkpoint),
            target=target,
            args=args,
            device=device,
        )
        freqs_zero, _, s_zero, _ = run_checkpoint(
            checkpoint=Path(args.zero_checkpoint),
            target=target,
            args=args,
            device=device,
        )
        freqs_few, _, s_few, _ = run_checkpoint(
            checkpoint=Path(target["fewshot_checkpoint"]),
            target=target,
            args=args,
            device=device,
        )
        if not np.allclose(freqs_ref, freqs_zero) or not np.allclose(freqs_ref, freqs_few):
            raise RuntimeError(f"frequency grids do not match for target {target['slug']}")
        source_idx = int(target["source_port"]) - 1
        selected_ports = choose_crosstalk_ports(s_ref, source_idx, int(args.top_k))
        out_base = args.out_dir / str(target["slug"])
        meta = plot_target(
            target=target,
            freqs=freqs_ref,
            s_ref=s_ref,
            s_zero=s_zero,
            s_few=s_few,
            selected_ports=selected_ports,
            out_base=out_base,
            args=args,
        )
        meta.update(
            {
                "num_ports": int(n_ports),
                "zero_checkpoint": str(args.zero_checkpoint),
                "fewshot_checkpoint": str(target["fewshot_checkpoint"]),
            }
        )
        all_meta.append(meta)
        print(out_base.with_suffix(".png"))

    (args.out_dir / "sparam_crosstalk_metadata.json").write_text(
        json.dumps(all_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
