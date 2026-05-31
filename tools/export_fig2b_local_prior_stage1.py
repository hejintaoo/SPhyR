import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


FAMILY_ORDER = [
    "straight_diff",
    "width_step",
    "spacing_variation",
    "return_slot",
    "via_antipad_proxy",
    "stub_patch",
]

FAMILY_LABELS = {
    "straight_diff": "Straight segment",
    "width_step": "Width transition",
    "spacing_variation": "Spacing variation",
    "return_slot": "Return-path slot",
    "via_antipad_proxy": "Via / antipad",
    "stub_patch": "Stub / pad patch",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _viridis_high_res():
    return plt.get_cmap("viridis", 512)


def _soft_reds():
    colors = [
        (0.00, "#fff7f3"),
        (0.20, "#fde0dd"),
        (0.42, "#fcbba1"),
        (0.65, "#fb6a4a"),
        (0.82, "#de2d26"),
        (1.00, "#7f0000"),
    ]
    return LinearSegmentedColormap.from_list("soft_reds_512", colors, N=512)


def _parse_families(text: str):
    if not text.strip():
        return list(FAMILY_ORDER)
    families = [item.strip() for item in text.split(",") if item.strip()]
    unknown = [family for family in families if family not in FAMILY_ORDER]
    if unknown:
        raise ValueError(f"unknown families: {unknown}; valid families: {FAMILY_ORDER}")
    return families


def _display_field(arr: np.ndarray, transform: str) -> np.ndarray:
    arr = np.clip(np.asarray(arr, dtype=np.float32), 0.0, None)
    if transform == "linear":
        return np.clip(arr, 0.0, 1.0)
    if transform == "sqrt":
        return np.sqrt(np.clip(arr, 0.0, 1.0))
    if transform == "log":
        alpha = 24.0
        return np.log1p(alpha * np.clip(arr, 0.0, 1.0)) / np.log1p(alpha)
    raise ValueError(f"unknown display transform: {transform}")


def _sample_path(dataset_dir: Path, sample_name: str) -> Path:
    return dataset_dir / "samples" / f"{sample_name}.npz"


def _load_stage1_rows(data_manifest: Path, dataset_dir: Path, families):
    rows = _read_json(data_manifest)
    by_family = {}
    for row in rows:
        if row.get("field") != "Ez":
            continue
        family = row["family_name"]
        if family not in FAMILY_ORDER:
            continue
        stage1_path = Path(row["path"])
        if not stage1_path.is_absolute():
            stage1_path = Path.cwd() / stage1_path
        sample_name = row["sample_name"]
        geom_path = _sample_path(dataset_dir, sample_name)
        by_family[family] = {
            "family_name": family,
            "sample_name": sample_name,
            "dataset_index": int(row["dataset_index"]),
            "freq_ghz": float(row["freq_ghz"]),
            "stage1_path": stage1_path,
            "geom_path": geom_path,
        }
    missing = [family for family in families if family not in by_family]
    if missing:
        raise RuntimeError(f"missing required families in manifest: {missing}")
    return [by_family[family] for family in families]


def _geometry_rgb(npz: np.lib.npyio.NpzFile) -> np.ndarray:
    metal = np.asarray(npz["metal_mask"] if "metal_mask" in npz.files else npz["geometry"], dtype=np.float32)
    port = np.asarray(npz["port_mask"], dtype=np.float32) if "port_mask" in npz.files else np.zeros_like(metal)
    exc = np.asarray(npz["excitation_mask"], dtype=np.float32) if "excitation_mask" in npz.files else np.zeros_like(metal)
    rgb = np.ones((*metal.shape, 3), dtype=np.float32)
    rgb[...] = np.array([0.965, 0.965, 0.945], dtype=np.float32)
    metal_color = np.array([0.78, 0.58, 0.24], dtype=np.float32)
    port_color = np.array([0.80, 0.18, 0.08], dtype=np.float32)
    exc_color = np.array([1.00, 0.88, 0.05], dtype=np.float32)
    rgb[metal > 0.5] = metal_color
    rgb[port > 0.5] = port_color
    rgb[exc > 0.5] = exc_color
    return rgb


def _metal_mask(npz: np.lib.npyio.NpzFile) -> np.ndarray:
    return np.asarray(npz["metal_mask"] if "metal_mask" in npz.files else npz["geometry"], dtype=np.float32)


def _imshow(ax, arr, **kwargs):
    kwargs.setdefault("origin", "lower")
    kwargs.setdefault("interpolation", "nearest")
    kwargs.setdefault("resample", False)
    return ax.imshow(arr, **kwargs)


def _overlay_contour(ax, mask, color="white", alpha=0.55, lw=0.45):
    try:
        ax.contour(mask, levels=[0.5], colors=color, linewidths=lw, alpha=alpha, origin="lower")
    except Exception:
        pass


def _clean_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.45)
        spine.set_color("#242424")


def _save_row(out_path: Path, item: dict, field_cmap, err_cmap, error_vmax: float, dpi: int, field_transform: str):
    geom_npz = np.load(item["geom_path"], allow_pickle=True)
    stage_npz = np.load(item["stage1_path"], allow_pickle=True)
    geom = _geometry_rgb(geom_npz)
    metal = _metal_mask(geom_npz)
    gt = _display_field(np.asarray(stage_npz["gt"], dtype=np.float32), field_transform)
    pred = _display_field(np.asarray(stage_npz["pred"], dtype=np.float32), field_transform)
    err = np.asarray(stage_npz["error"], dtype=np.float32)

    fig, axes = plt.subplots(1, 4, figsize=(6.8, 1.85), dpi=dpi)
    plt.subplots_adjust(left=0.02, right=0.995, top=0.92, bottom=0.03, wspace=0.05)
    panels = [
        ("Geometry", geom, None, None),
        ("FDFD reference", gt, field_cmap, 1.0),
        ("Pretrained prior", pred, field_cmap, 1.0),
        ("Absolute error", err, err_cmap, error_vmax),
    ]
    for ax, (title, arr, cmap, vmax) in zip(axes, panels):
        if cmap is None:
            _imshow(ax, arr)
        else:
            _imshow(ax, arr, cmap=cmap, vmin=0.0, vmax=vmax)
            _overlay_contour(ax, metal)
        ax.set_title(title, fontsize=7.4, pad=2.5)
        _clean_axes(ax)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def export(args):
    eval_dir = Path(args.eval_dir)
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "individual_rows").mkdir(parents=True, exist_ok=True)

    data_manifest = Path(args.manifest_data) if args.manifest_data else eval_dir / "cst_single_300dpi" / "manifest_data.json"
    families = _parse_families(args.families)
    rows = _load_stage1_rows(data_manifest, dataset_dir, families)

    data_items = []
    all_errors = []
    for item in rows:
        geom_npz = np.load(item["geom_path"], allow_pickle=True)
        stage_npz = np.load(item["stage1_path"], allow_pickle=True)
        entry = dict(item)
        entry["geometry_rgb"] = _geometry_rgb(geom_npz)
        entry["metal_mask"] = _metal_mask(geom_npz)
        entry["gt_raw"] = np.asarray(stage_npz["gt"], dtype=np.float32)
        entry["pred_raw"] = np.asarray(stage_npz["pred"], dtype=np.float32)
        entry["gt"] = _display_field(entry["gt_raw"], args.field_transform)
        entry["pred"] = _display_field(entry["pred_raw"], args.field_transform)
        entry["error"] = np.asarray(stage_npz["error"], dtype=np.float32)
        all_errors.append(entry["error"].reshape(-1))
        data_items.append(entry)

    err_values = np.concatenate(all_errors)
    error_vmax = float(np.percentile(err_values, args.error_percentile))
    error_vmax = max(error_vmax, 0.08)
    if args.error_vmax > 0:
        error_vmax = float(args.error_vmax)

    field_cmap = _viridis_high_res()
    err_cmap = _soft_reds()

    fig_h = 1.55 * len(data_items) + 1.25
    fig, axes = plt.subplots(len(data_items), 4, figsize=(7.7, fig_h), dpi=args.dpi)
    if len(data_items) == 1:
        axes = np.expand_dims(axes, axis=0)
    plt.subplots_adjust(left=0.165, right=0.968, top=0.900, bottom=0.120, wspace=0.055, hspace=0.105)

    column_titles = ["Geometry", "FDFD reference", "Pretrained prior", "Absolute error"]
    for col, title in enumerate(column_titles):
        axes[0, col].set_title(title, fontsize=9.5, pad=6)

    field_im = None
    err_im = None
    for row_idx, item in enumerate(data_items):
        panels = [
            (item["geometry_rgb"], None, None),
            (item["gt"], field_cmap, 1.0),
            (item["pred"], field_cmap, 1.0),
            (item["error"], err_cmap, error_vmax),
        ]
        for col_idx, (arr, cmap, vmax) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            if cmap is None:
                _imshow(ax, arr)
            else:
                im = _imshow(ax, arr, cmap=cmap, vmin=0.0, vmax=vmax)
                _overlay_contour(ax, item["metal_mask"])
                if col_idx in (1, 2):
                    field_im = im
                elif col_idx == 3:
                    err_im = im
            _clean_axes(ax)
        axes[row_idx, 0].set_ylabel(
            FAMILY_LABELS[item["family_name"]],
            fontsize=8.5,
            rotation=0,
            labelpad=48,
            va="center",
            ha="right",
        )

    cax_field = fig.add_axes([0.365, 0.040, 0.275, 0.012])
    cbar_field = fig.colorbar(field_im, cax=cax_field, orientation="horizontal")
    field_label = "normalized |Ez|"
    if args.field_transform != "linear":
        field_label = f"{args.field_transform}-displayed normalized |Ez|"
    cbar_field.set_label(field_label, fontsize=8, labelpad=1.5)
    cbar_field.ax.tick_params(labelsize=7, length=2, pad=1)

    cax_err = fig.add_axes([0.735, 0.040, 0.185, 0.012])
    cbar_err = fig.colorbar(err_im, cax=cax_err, orientation="horizontal")
    cbar_err.set_label("absolute error", fontsize=8, labelpad=1.5)
    cbar_err.ax.tick_params(labelsize=7, length=2, pad=1)

    subset_tag = "sixcells" if len(families) == len(FAMILY_ORDER) else f"{len(families)}cells_" + "_".join(families)
    transform_tag = "" if args.field_transform == "linear" else f"_{args.field_transform}"
    fig_path = out_dir / f"fig2b_local_prior_stage1_ez_{subset_tag}{transform_tag}.png"
    pdf_path = out_dir / f"fig2b_local_prior_stage1_ez_{subset_tag}{transform_tag}.pdf"
    fig.savefig(fig_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)

    for item in rows:
        row_path = out_dir / "individual_rows" / f"{item['family_name']}__{item['sample_name']}__fig2b_row{transform_tag}.png"
        _save_row(row_path, item, field_cmap, err_cmap, error_vmax, args.dpi, args.field_transform)

    summary = _read_json(eval_dir / "reports" / "stage1_eval_summary.json")
    metadata = {
        "figure": "Fig. 2b local field-prior pretraining result",
        "field_component": "|Ez|",
        "selected_families": families,
        "field_display_transform": args.field_transform,
        "field_colormap": "viridis, 512 levels, shared [0, 1]",
        "error_colormap": "Reds-like, 512 levels",
        "error_vmax": error_vmax,
        "source_eval_dir": str(eval_dir),
        "source_dataset_dir": str(dataset_dir),
        "stage1_checkpoint": summary.get("checkpoint", ""),
        "aggregate_metrics": summary.get("summary_metrics", {}),
        "family_metrics": summary.get("by_family", {}),
        "rows": [
            {
                "family_name": item["family_name"],
                "label": FAMILY_LABELS[item["family_name"]],
                "sample_name": item["sample_name"],
                "dataset_index": item["dataset_index"],
                "freq_ghz": item["freq_ghz"],
                "stage1_data": str(item["stage1_path"]),
                "geometry_data": str(item["geom_path"]),
            }
            for item in rows
        ],
        "outputs": {
            "png": str(fig_path),
            "pdf": str(pdf_path),
            "individual_rows": str(out_dir / "individual_rows"),
        },
    }
    (out_dir / "fig2b_local_prior_stage1_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[fig2b] saved: {fig_path}")
    print(f"[fig2b] saved: {pdf_path}")
    print(f"[fig2b] metadata: {out_dir / 'fig2b_local_prior_stage1_metadata.json'}")


def main():
    parser = argparse.ArgumentParser(description="Export NC-style Fig. 2b from real Stage-1 LocalCell predictions.")
    parser.add_argument("--eval_dir", default="runs/stage1_eval/stage1_localcell_eval_pilot")
    parser.add_argument("--manifest_data", default="", help="Optional Stage-1 manifest_data.json override.")
    parser.add_argument("--dataset_dir", default="LocalCell_v1_pilot")
    parser.add_argument("--out_dir", default="论文写作/fig2_local_prior_pretraining_20260525")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--error_percentile", type=float, default=99.5)
    parser.add_argument("--error_vmax", type=float, default=0.0)
    parser.add_argument(
        "--families",
        default="",
        help="Comma-separated subset/order. Valid: straight_diff,width_step,spacing_variation,return_slot,via_antipad_proxy,stub_patch",
    )
    parser.add_argument("--field_transform", choices=["linear", "sqrt", "log"], default="linear")
    args = parser.parse_args()
    export(args)


if __name__ == "__main__":
    main()
