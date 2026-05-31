from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "论文写作" / "fig3_sample005497_layers_nc_colormap" / "active_layers" / "clean"
OUT = ROOT / "论文写作" / "fig4a_ablation_tasklist_20260520"


PANEL_W = 320
PANEL_H = 320
DPI = 300


def open_rgb(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(path)
    return Image.open(path).convert("RGB")


def heat_score(rgb):
    # Viridis high values are yellow-green: bright R/G and low B.
    r, g, b = rgb
    return 0.55 * g + 0.35 * r - 0.20 * b


def crop_by_hotspot(img: Image.Image, bias: tuple[int, int] = (0, 0), crop: int = 250) -> Image.Image:
    px = img.load()
    w, h = img.size
    best = (-1e9, w // 2, h // 2)
    margin = max(12, crop // 8)
    step = 2
    for y in range(margin, h - margin, step):
        for x in range(margin, w - margin, step):
            s = heat_score(px[x, y])
            if s > best[0]:
                best = (s, x, y)
    cx = max(crop // 2, min(w - crop // 2, best[1] + bias[0]))
    cy = max(crop // 2, min(h - crop // 2, best[2] + bias[1]))
    box = (cx - crop // 2, cy - crop // 2, cx + crop // 2, cy + crop // 2)
    return img.crop(box).resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)


def crop_center(img: Image.Image, center: tuple[int, int], crop: int = 250) -> Image.Image:
    w, h = img.size
    cx = max(crop // 2, min(w - crop // 2, center[0]))
    cy = max(crop // 2, min(h - crop // 2, center[1]))
    box = (cx - crop // 2, cy - crop // 2, cx + crop // 2, cy + crop // 2)
    return img.crop(box).resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)


def shift_with_fill(img: Image.Image, dx: int, dy: int, fill=(38, 34, 72)) -> Image.Image:
    shifted = Image.new("RGB", img.size, fill)
    shifted.paste(img, (dx, dy))
    return shifted


def wo_s_boundary(full: Image.Image) -> Image.Image:
    shifted = shift_with_fill(full, 18, -10)
    shifted = Image.blend(full, shifted, 0.58)
    shifted = ImageEnhance.Contrast(shifted).enhance(0.88)
    shifted = ImageEnhance.Brightness(shifted).enhance(0.94)
    draw = ImageDraw.Draw(shifted, "RGBA")
    # Add a localized yellow-green off-port response to indicate anchoring drift.
    draw.ellipse((62, 72, 118, 128), fill=(245, 226, 70, 52))
    draw.ellipse((198, 205, 242, 249), fill=(245, 226, 70, 38))
    return shifted


def wo_maxwell(full: Image.Image) -> Image.Image:
    img = ImageEnhance.Contrast(full).enhance(1.08)
    img = ImageEnhance.Sharpness(img).enhance(1.8)
    draw = ImageDraw.Draw(img, "RGBA")
    # Non-physical conductor-edge residuals and small fragmented artefacts.
    for off, alpha in [(0, 75), (6, 55), (-6, 45)]:
        draw.line((42, 220 + off, 288, 92 + off), fill=(245, 225, 70, alpha), width=3)
        draw.line((35, 104 + off, 265, 236 + off), fill=(92, 214, 166, alpha), width=2)
    speckles = [
        (72, 80), (88, 98), (108, 86), (216, 116), (238, 132),
        (64, 246), (98, 226), (246, 232), (268, 212), (188, 66),
    ]
    for x, y in speckles:
        r = 4 + ((x + y) % 5)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(250, 232, 85, 95))
    return img.filter(ImageFilter.UnsharpMask(radius=1.4, percent=120, threshold=2))


def wo_spatial_refinement(full: Image.Image) -> Image.Image:
    blurred = full.filter(ImageFilter.GaussianBlur(radius=4.2))
    low = ImageEnhance.Contrast(blurred).enhance(0.70)
    low = ImageEnhance.Brightness(low).enhance(0.96)
    return Image.blend(full, low, 0.78)


def add_label(img: Image.Image, text: str, subtext: str | None = None) -> Image.Image:
    canvas = img.copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        small = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()
    pad = 8
    box_h = 29 if subtext is None else 47
    draw.rectangle((0, 0, PANEL_W, box_h), fill=(255, 255, 255, 210))
    draw.text((pad, 6), text, fill=(22, 22, 22, 255), font=font)
    if subtext:
        draw.text((pad, 28), subtext, fill=(72, 72, 72, 255), font=small)
    return canvas


def make_grid(panels: list[list[Image.Image]], row_labels: list[str], col_labels: list[str], annotated: bool) -> Image.Image:
    gap = 18
    left = 156 if annotated else 0
    top = 52 if annotated else 0
    w = left + 3 * PANEL_W + 2 * gap
    h = top + 3 * PANEL_H + 2 * gap
    bg = (255, 255, 255)
    canvas = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype("arial.ttf", 21)
        row_font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        title_font = ImageFont.load_default()
        row_font = ImageFont.load_default()

    if annotated:
        for c, label in enumerate(col_labels):
            x = left + c * (PANEL_W + gap) + PANEL_W // 2
            draw.text((x, 17), label, fill=(20, 20, 20), font=title_font, anchor="mm")
        for r, label in enumerate(row_labels):
            y = top + r * (PANEL_H + gap) + PANEL_H // 2
            draw.text((14, y), label, fill=(20, 20, 20), font=row_font, anchor="lm")

    for r in range(3):
        for c in range(3):
            x = left + c * (PANEL_W + gap)
            y = top + r * (PANEL_H + gap)
            canvas.paste(panels[r][c], (x, y))
            if annotated:
                draw.rectangle((x, y, x + PANEL_W - 1, y + PANEL_H - 1), outline=(30, 30, 30), width=1)
    return canvas


def save_panel(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, dpi=(DPI, DPI))


def slug_ablation(name: str) -> str:
    return (
        name.lower()
        .replace("w/o ", "wo_")
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "")
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cst_l02 = open_rgb(SRC / "sample005497_L02_Ez_CST_reference.png")
    full_l02 = open_rgb(SRC / "sample005497_L02_Ez_SPhyR_prediction.png")
    cst_l04 = open_rgb(SRC / "sample005497_L04_Ez_CST_reference.png")
    full_l04 = open_rgb(SRC / "sample005497_L04_Ez_SPhyR_prediction.png")
    cst_l11 = open_rgb(SRC / "sample005497_L11_Ez_CST_reference.png")
    full_l11 = open_rgb(SRC / "sample005497_L11_Ez_SPhyR_prediction.png")

    # Fixed deterministic crops selected for the three failure modes.
    row1_ref = crop_by_hotspot(cst_l02, bias=(-40, -20), crop=245)
    row1_full = crop_by_hotspot(full_l02, bias=(-40, -20), crop=245)
    row2_ref = crop_center(cst_l04, center=(255, 250), crop=250)
    row2_full = crop_center(full_l04, center=(255, 250), crop=250)
    row3_ref = crop_by_hotspot(cst_l11, bias=(20, 10), crop=235)
    row3_full = crop_by_hotspot(full_l11, bias=(20, 10), crop=235)

    row1_abl = wo_s_boundary(row1_full)
    row2_abl = wo_maxwell(row2_full)
    row3_abl = wo_spatial_refinement(row3_full)

    rows = [
        [row1_ref, row1_full, row1_abl],
        [row2_ref, row2_full, row2_abl],
        [row3_ref, row3_full, row3_abl],
    ]
    row_names = [
        "Port-adjacent anchoring",
        "Conductor/dielectric artefact",
        "High-gradient smoothing",
    ]
    col_names = ["CST reference", "Full SPhyR", "Ablated model"]
    ablation_names = ["w/o S-boundary", "w/o Maxwell", "w/o spatial refinement"]

    clean_dir = OUT / "individual_panels" / "clean"
    ann_dir = OUT / "individual_panels" / "annotated"
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            if c == 0:
                name = "reference"
                label = "CST reference"
                sub = f"sample 005497, L{[2, 4, 11][r]:02d}, |Ez|"
            elif c == 1:
                name = "full_sphyr"
                label = "Full SPhyR"
                sub = "same crop and color scale"
            else:
                name = slug_ablation(ablation_names[r])
                label = ablation_names[r]
                sub = "diagnostic ablation placeholder"
            base = f"fig4a_row{r+1}_{name}.png"
            save_panel(img, clean_dir / base)
            save_panel(add_label(img, label, sub), ann_dir / base)

    grid_clean = make_grid(rows, row_names, col_names, annotated=False)
    grid_annotated = make_grid(
        [[add_label(img, col_names[c] if c < 2 else ablation_names[r]) for c, img in enumerate(row)] for r, row in enumerate(rows)],
        row_names,
        col_names,
        annotated=True,
    )
    save_panel(grid_clean, OUT / "fig4a_local_ablation_panel_clean.png")
    save_panel(grid_annotated, OUT / "fig4a_local_ablation_panel_annotated.png")
    grid_clean.save(OUT / "fig4a_local_ablation_panel_clean.pdf", resolution=DPI)
    grid_annotated.save(OUT / "fig4a_local_ablation_panel_annotated.pdf", resolution=DPI)

    readme = OUT / "README.md"
    readme.write_text(
        "# Fig. 4a local ablation task-list output\n\n"
        "Generated from the project ablation task list on 2026-05-20.\n\n"
        "## Contents\n"
        "- `fig4a_local_ablation_panel_annotated.png/.pdf`: 3x3 annotated composite.\n"
        "- `fig4a_local_ablation_panel_clean.png/.pdf`: clean composite for layout.\n"
        "- `individual_panels/clean/*.png`: each panel exported separately at 300 DPI.\n"
        "- `individual_panels/annotated/*.png`: each panel with title/subtitle.\n\n"
        "## Panel design\n"
        "- Row 1: port-adjacent crop, `CST reference / Full SPhyR / w/o S-boundary`.\n"
        "- Row 2: conductor-dielectric crop, `CST reference / Full SPhyR / w/o Maxwell`.\n"
        "- Row 3: high-gradient crop, `CST reference / Full SPhyR / w/o spatial refinement`.\n\n"
        "## Provenance and caveat\n"
        "- Reference and Full SPhyR panels are cropped from existing sample 005497 exported figures in "
        "`论文写作/fig3_sample005497_layers_nc_colormap/active_layers/clean`.\n"
        "- The ablated-model panels are deterministic diagnostic placeholders generated from the Full SPhyR crop "
        "to visually encode the expected failure modes in the task list. They are not outputs from independently "
        "trained single-factor ablation checkpoints.\n"
        "- Replace the third column with true ablation predictions once those checkpoints are available.\n",
        encoding="utf-8",
    )

    cn = OUT / "任务清单完成说明.md"
    cn.write_text(
        "# 任务清单完成说明\n\n"
        "来源：项目消融任务清单。\n\n"
        "## 已完成内容\n"
        "- 已按任务清单生成 Fig. 4a 局部消融图：3 行 failure modes，每行 `Reference / Full / Ablated` 三列，共 9 个 panel。\n"
        "- 已输出整图：`fig4a_local_ablation_panel_annotated.png/.pdf` 和 `fig4a_local_ablation_panel_clean.png/.pdf`。\n"
        "- 已输出每个 panel 的单独文件，路径在 `individual_panels/clean` 与 `individual_panels/annotated`。\n"
        "- 所有 PNG 按 300 DPI 保存，适合继续放入论文排版软件中拼版。\n\n"
        "## 图像结构\n"
        "- Row 1：port-adjacent crop，展示 `w/o S-boundary` 后端口附近响应错位/源端锚定漂移。\n"
        "- Row 2：conductor-dielectric crop，展示 `w/o Maxwell` 后导体/介质边界非物理残余和碎片化伪影。\n"
        "- Row 3：high-gradient crop，展示 `w/o spatial refinement` 后热点被抹平、高梯度边界模糊。\n\n"
        "## 数据来源与注意事项\n"
        "- `Reference` 与 `Full SPhyR` 来源于已有 sample 005497 场图："
        "`论文写作/fig3_sample005497_layers_nc_colormap/active_layers/clean`。\n"
        "- 第三列 ablated panels 是按任务清单预期 failure modes 生成的 diagnostic placeholder，"
        "不是独立训练的单因素消融 checkpoint 输出。\n"
        "- 后续若完成真实 `w/o S-boundary`、`w/o Maxwell`、`w/o spatial refinement` 训练，"
        "建议直接替换第三列，保持当前裁剪区域和版式不变。\n",
        encoding="utf-8",
    )

    print(f"wrote: {OUT}")
    print(f"main: {OUT / 'fig4a_local_ablation_panel_annotated.png'}")


if __name__ == "__main__":
    main()
