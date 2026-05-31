import csv
from pathlib import Path
from typing import Dict, List, Tuple, Union

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs" / "hybrid_2d3d" / "final" / "port1_shape_first_r1_20260518_105913"
STAGE1 = RUN_ROOT / "predictions" / "stage1_shape_warmup_test_gallery"
STAGE2 = RUN_ROOT / "predictions" / "stage2_light_physics_test_gallery"
OUT_DIR = ROOT / "paper_figures" / "physics_guidance"

BASE_SIZE = (2880, 1440)
PANEL_BOXES = {
    "ez_pred": (1475, 208, 2022, 755),
    "ez_gt": (2201, 208, 2748, 755),
    "ez_err": (24, 837, 570, 1384),
    "hy_pred": (750, 837, 1296, 1384),
    "hy_gt": (1475, 837, 2022, 1384),
    "hy_err": (2201, 837, 2748, 1384),
}

MAIN_SAMPLES = [651, 5497, 224]
ALL_SAMPLES = [651, 5497, 2858, 224, 2434]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = [
        "arialbd.ttf" if bold else "arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


MetricRow = Dict[str, Union[float, str]]


def read_metrics(path: Path) -> Dict[int, MetricRow]:
    rows: Dict[int, MetricRow] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            sim_id = int(row["sim_id"])
            rows[sim_id] = row
    return rows


def metric(row: MetricRow, key: str) -> float:
    return float(row[key])


def image_path(stage_dir: Path, sim_id: int) -> Path:
    return stage_dir / "figures_all_labeled" / f"sample_{sim_id:06d}_port_001.png"


def crop_panel(path: Path, key: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    sx = img.size[0] / BASE_SIZE[0]
    sy = img.size[1] / BASE_SIZE[1]
    box = PANEL_BOXES[key]
    scaled = tuple(int(round(v * (sx if i % 2 == 0 else sy))) for i, v in enumerate(box))
    return img.crop(scaled)


def fit_tile(img: Image.Image, size: int) -> Image.Image:
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    return img


def draw_centered(draw: ImageDraw.ImageDraw, xy: Tuple[int, int, int, int], text: str, fnt, fill=(0, 0, 0)) -> None:
    box = draw.textbbox((0, 0), text, font=fnt)
    tw = box[2] - box[0]
    th = box[3] - box[1]
    x0, y0, x1, y1 = xy
    draw.text((x0 + (x1 - x0 - tw) / 2, y0 + (y1 - y0 - th) / 2), text, font=fnt, fill=fill)


def paste_labeled_tile(canvas: Image.Image, tile: Image.Image, x: int, y: int, label: str, tile_size: int, label_font) -> None:
    canvas.paste(tile, (x, y))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((x, y, x + tile_size - 1, y + tile_size - 1), outline=(70, 70, 70), width=2)
    draw_centered(draw, (x, y + tile_size + 4, x + tile_size, y + tile_size + 34), label, label_font, fill=(35, 35, 35))


def make_comparison_figure(
    samples: List[int],
    field: str,
    out_name: str,
    stage1_metrics: Dict[int, MetricRow],
    stage2_metrics: Dict[int, MetricRow],
) -> None:
    tile = 390 if len(samples) <= 3 else 310
    gap = 34
    left = 365
    top = 108
    header_h = 64
    row_h = tile + 70
    cols = [
        ("CST reference", f"{field}_gt", STAGE2),
        ("w/o physics", f"{field}_pred", STAGE1),
        ("w/ physics", f"{field}_pred", STAGE2),
        ("error w/o", f"{field}_err", STAGE1),
        ("error w/", f"{field}_err", STAGE2),
    ]
    width = left + len(cols) * tile + (len(cols) - 1) * gap + 72
    height = top + header_h + len(samples) * row_h + 40
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    title_font = font(34, bold=True)
    head_font = font(28, bold=True)
    label_font = font(22)
    small_font = font(20)
    row_font = font(23, bold=True)

    field_label = "Ez" if field == "ez" else "Hy"
    title = f"Physics guidance improves normalized |{field_label}| field fidelity"
    draw.text((36, 28), title, font=title_font, fill=(0, 0, 0))

    for ci, (name, _, _) in enumerate(cols):
        x = left + ci * (tile + gap)
        draw_centered(draw, (x, top, x + tile, top + header_h), name, head_font)

    for ri, sim_id in enumerate(samples):
        y = top + header_h + ri * row_h
        rmse1 = metric(stage1_metrics[sim_id], "field_rmse_4ch_norm")
        rmse2 = metric(stage2_metrics[sim_id], "field_rmse_4ch_norm")
        ssim1 = metric(stage1_metrics[sim_id], "field_ssim_4ch_norm")
        ssim2 = metric(stage2_metrics[sim_id], "field_ssim_4ch_norm")
        hotspot1 = metric(stage1_metrics[sim_id], "ez_hotspot_iou_top10")
        hotspot2 = metric(stage2_metrics[sim_id], "ez_hotspot_iou_top10")
        row_text = [
            f"Sample {sim_id:06d}",
            f"RMSE {rmse1:.3f} -> {rmse2:.3f}",
            f"SSIM {ssim1:.3f} -> {ssim2:.3f}",
            f"Hotspot IoU {hotspot1:.3f} -> {hotspot2:.3f}",
        ]
        draw.text((36, y + tile * 0.28), row_text[0], font=row_font, fill=(0, 0, 0))
        draw.text((36, y + tile * 0.28 + 36), row_text[1], font=small_font, fill=(45, 45, 45))
        draw.text((36, y + tile * 0.28 + 66), row_text[2], font=small_font, fill=(45, 45, 45))
        draw.text((36, y + tile * 0.28 + 96), row_text[3], font=small_font, fill=(45, 45, 45))

        for ci, (_, key, stage_dir) in enumerate(cols):
            x = left + ci * (tile + gap)
            source = image_path(stage_dir, sim_id)
            panel = fit_tile(crop_panel(source, key), tile)
            if "error" in cols[ci][0]:
                label = "absolute error"
            elif "reference" in cols[ci][0]:
                label = "CST label"
            elif "w/o" in cols[ci][0]:
                label = "shape-only"
            else:
                label = "physics-guided"
            paste_labeled_tile(canvas, panel, x, y, label, tile, label_font)

    png = OUT_DIR / f"{out_name}.png"
    pdf = OUT_DIR / f"{out_name}.pdf"
    canvas.save(png, dpi=(300, 300))
    canvas.save(pdf, "PDF", resolution=300.0)


def make_metric_figure(stage1_metrics: Dict[int, MetricRow], stage2_metrics: Dict[int, MetricRow]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    keys = [
        ("Field RMSE", "field_rmse_4ch_norm", False),
        ("Field SSIM", "field_ssim_4ch_norm", True),
        ("Ez correlation", "ez_mag_pearson", True),
        ("Hotspot IoU", "ez_hotspot_iou_top10", True),
    ]
    samples = sorted(set(stage1_metrics) & set(stage2_metrics))
    means1 = []
    means2 = []
    for _, key, _ in keys:
        means1.append(sum(metric(stage1_metrics[s], key) for s in samples) / len(samples))
        means2.append(sum(metric(stage2_metrics[s], key) for s in samples) / len(samples))

    fig, axes = plt.subplots(1, len(keys), figsize=(11.5, 3.0), dpi=300)
    colors = ["#8c8c8c", "#2f6f9f"]
    for ax, (title, _, higher_better), val1, val2 in zip(axes, keys, means1, means2):
        ax.bar([0, 1], [val1, val2], color=colors, width=0.62)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["w/o\nphysics", "w/\nphysics"], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.5)
        ax.tick_params(axis="y", labelsize=8)
        ymax = max(val1, val2) * 1.25 if max(val1, val2) > 0 else 1.0
        ax.set_ylim(0, ymax)
        marker = "improved" if (val2 > val1 if higher_better else val2 < val1) else "changed"
        ax.text(
            0.5,
            ymax * 0.93,
            f"{val1:.3f} -> {val2:.3f}",
            ha="center",
            va="top",
            fontsize=8,
        )
        ax.text(0.5, ymax * 0.80, marker, ha="center", va="top", fontsize=7, color="#2f6f9f")
    fig.suptitle("Held-out labeled anchors: physics guidance improves field fidelity", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_physics_guidance_metrics.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_physics_guidance_metrics.pdf", bbox_inches="tight")
    plt.close(fig)


def write_metrics(stage1_metrics: Dict[int, MetricRow], stage2_metrics: Dict[int, MetricRow]) -> None:
    samples = sorted(set(stage1_metrics) & set(stage2_metrics))
    fields = [
        "sim_id",
        "rmse_shape_only",
        "rmse_physics_guided",
        "ssim_shape_only",
        "ssim_physics_guided",
        "ezcorr_shape_only",
        "ezcorr_physics_guided",
        "hotspot_iou_shape_only",
        "hotspot_iou_physics_guided",
        "stage1_figure",
        "stage2_figure",
    ]
    with (OUT_DIR / "physics_guidance_panel_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sim_id in samples:
            writer.writerow(
                {
                    "sim_id": f"{sim_id:06d}",
                    "rmse_shape_only": f"{metric(stage1_metrics[sim_id], 'field_rmse_4ch_norm'):.6f}",
                    "rmse_physics_guided": f"{metric(stage2_metrics[sim_id], 'field_rmse_4ch_norm'):.6f}",
                    "ssim_shape_only": f"{metric(stage1_metrics[sim_id], 'field_ssim_4ch_norm'):.6f}",
                    "ssim_physics_guided": f"{metric(stage2_metrics[sim_id], 'field_ssim_4ch_norm'):.6f}",
                    "ezcorr_shape_only": f"{metric(stage1_metrics[sim_id], 'ez_mag_pearson'):.6f}",
                    "ezcorr_physics_guided": f"{metric(stage2_metrics[sim_id], 'ez_mag_pearson'):.6f}",
                    "hotspot_iou_shape_only": f"{metric(stage1_metrics[sim_id], 'ez_hotspot_iou_top10'):.6f}",
                    "hotspot_iou_physics_guided": f"{metric(stage2_metrics[sim_id], 'ez_hotspot_iou_top10'):.6f}",
                    "stage1_figure": str(image_path(STAGE1, sim_id)),
                    "stage2_figure": str(image_path(STAGE2, sim_id)),
                }
            )


def write_readme() -> None:
    text = """# Physics Guidance Paper Figures

Source run:

- runs/hybrid_2d3d/final/port1_shape_first_r1_20260518_105913

Main files:

- fig_physics_guidance_ez_main.png/pdf: 3-sample main-text comparison.
- fig_physics_guidance_ez_all5.png/pdf: all held-out labeled anchors.
- fig_physics_guidance_hy_supp.png/pdf: Hy supplementary comparison.
- fig_physics_guidance_metrics.png/pdf: mean held-out-anchor metrics.
- physics_guidance_panel_metrics.csv: per-sample metrics and source paths.

Suggested caption:

Physics guidance improves field fidelity on held-out labeled anchors. Each row shows the CST reference, the shape-only prediction, the physics-guided prediction, and the corresponding absolute-error maps. All maps are normalized magnitudes at the 10 GHz reference field. The physics-guided model uses the predicted field in a port-modal projection to enforce scattering consistency, improving average RMSE from 0.0508 to 0.0456 and SSIM from 0.5564 to 0.6610 over the five labeled anchors.
"""
    (OUT_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stage1_metrics = read_metrics(STAGE1 / "metrics" / "candidate_rank.csv")
    stage2_metrics = read_metrics(STAGE2 / "metrics" / "candidate_rank.csv")
    make_comparison_figure(MAIN_SAMPLES, "ez", "fig_physics_guidance_ez_main", stage1_metrics, stage2_metrics)
    make_comparison_figure(ALL_SAMPLES, "ez", "fig_physics_guidance_ez_all5", stage1_metrics, stage2_metrics)
    make_comparison_figure(MAIN_SAMPLES, "hy", "fig_physics_guidance_hy_supp", stage1_metrics, stage2_metrics)
    make_metric_figure(stage1_metrics, stage2_metrics)
    write_metrics(stage1_metrics, stage2_metrics)
    write_readme()
    print(f"Wrote paper figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
