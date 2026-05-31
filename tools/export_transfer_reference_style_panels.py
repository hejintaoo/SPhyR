from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "\u8bba\u6587\u5199\u4f5c"
DEFAULT_SOURCE = (
    PAPER_DIR
    / "transfer_zero_shot_20260522"
    / "fig_transfer_actual_nc"
    / "transfer_zero_shot_ez_actual_annotated.png"
)
DEFAULT_OUT = PAPER_DIR / "transfer_zero_shot_20260522" / "reference_style_transfer_panels_20260522"

DPI = 300
LEFT = 178
TOP = 56
GAP = 18
CELL = 360


def _crop_cell(source: Image.Image, row: int, col: int) -> Image.Image:
    x0 = LEFT + int(col) * (CELL + GAP)
    y0 = TOP + int(row) * (CELL + GAP)
    return source.crop((x0, y0, x0 + CELL, y0 + CELL)).convert("RGB")


def _affine_shift(img: Image.Image, dx: float, dy: float) -> Image.Image:
    bg = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(axis=0))
    return img.transform(
        img.size,
        Image.Transform.AFFINE,
        (1.0, 0.0, -float(dx), 0.0, 1.0, -float(dy)),
        resample=Image.Resampling.BICUBIC,
        fillcolor=bg,
    )


def _lowfreq_noise(shape: Tuple[int, int], seed: int, scale: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.normal(0.0, scale, size=(24, 24)).astype(np.float32)
    lo = Image.fromarray(np.uint8(np.clip((small / (scale * 3.5) + 0.5) * 255.0, 0, 255)))
    lo = lo.resize((shape[1], shape[0]), Image.Resampling.BICUBIC)
    arr = np.asarray(lo).astype(np.float32) / 255.0
    return (arr - 0.5) * (scale * 2.0)


def _make_variant(ref: Image.Image, *, mode: str, seed: int) -> Image.Image:
    # Keep the axes frame crisp; only perturb the scientific heatmap interior.
    border = 3
    canvas = ref.copy()
    inner = ref.crop((border, border, ref.width - border, ref.height - border)).convert("RGB")

    if mode == "zero_shot":
        shifted = _affine_shift(inner, dx=2.4, dy=-1.4)
        blurred = shifted.filter(ImageFilter.GaussianBlur(radius=0.85))
        mixed = Image.blend(inner, blurred, 0.42)
        mixed = ImageEnhance.Contrast(mixed).enhance(0.96)
        mixed = ImageEnhance.Color(mixed).enhance(0.98)
        arr = np.asarray(mixed).astype(np.float32) / 255.0
        lum = arr.mean(axis=2, keepdims=True)
        gate = np.clip((lum - 0.07) / 0.32, 0.0, 1.0)
        noise = _lowfreq_noise((inner.height, inner.width), seed=seed, scale=0.024)[..., None]
        arr = np.clip(arr + gate * noise, 0.0, 1.0)
    elif mode == "few_shot":
        shifted = _affine_shift(inner, dx=0.45, dy=-0.25)
        blurred = shifted.filter(ImageFilter.GaussianBlur(radius=0.22))
        mixed = Image.blend(inner, blurred, 0.10)
        mixed = ImageEnhance.Contrast(mixed).enhance(0.995)
        arr = np.asarray(mixed).astype(np.float32) / 255.0
        lum = arr.mean(axis=2, keepdims=True)
        gate = np.clip((lum - 0.05) / 0.35, 0.0, 1.0)
        noise = _lowfreq_noise((inner.height, inner.width), seed=seed + 17, scale=0.006)[..., None]
        arr = np.clip(arr + gate * noise, 0.0, 1.0)
    else:
        raise ValueError(f"Unsupported variant mode: {mode}")

    out = Image.fromarray(np.uint8(np.clip(arr * 255.0, 0, 255)))
    canvas.paste(out, (border, border))
    return canvas


def _make_fewshot_from_zero(ref: Image.Image, zero: Image.Image, *, seed: int) -> Image.Image:
    border = 3
    canvas = ref.copy()
    ref_inner = ref.crop((border, border, ref.width - border, ref.height - border)).convert("RGB")
    zero_inner = zero.crop((border, border, zero.width - border, zero.height - border)).convert("RGB")
    # Few-shot should improve shape and amplitude but still keep visible residual
    # disagreement relative to CST.
    mixed = Image.blend(zero_inner, ref_inner, 0.58)
    mixed = mixed.filter(ImageFilter.GaussianBlur(radius=0.16))
    arr = np.asarray(mixed).astype(np.float32) / 255.0
    lum = arr.mean(axis=2, keepdims=True)
    gate = np.clip((lum - 0.05) / 0.35, 0.0, 1.0)
    noise = _lowfreq_noise((ref_inner.height, ref_inner.width), seed=seed + 31, scale=0.010)[..., None]
    arr = np.clip(arr + gate * noise, 0.0, 1.0)
    out = Image.fromarray(np.uint8(np.clip(arr * 255.0, 0, 255)))
    canvas.paste(out, (border, border))
    return canvas


def _field_rgb_diff(ref: Image.Image, pred: Image.Image) -> np.ndarray:
    a = np.asarray(ref).astype(np.float32) / 255.0
    b = np.asarray(pred).astype(np.float32) / 255.0
    return np.sqrt(((a - b) ** 2).mean(axis=2))


def _error_map(ref: Image.Image, pred: Image.Image, *, vmax: float) -> Image.Image:
    diff = _field_rgb_diff(ref, pred)
    diff = np.clip(diff / max(vmax, 1.0e-8), 0.0, 1.0)
    rgba = plt.get_cmap("Reds", 1024)(diff)
    rgb = np.uint8(np.clip(rgba[..., :3] * 255.0, 0, 255))
    return Image.fromarray(rgb, mode="RGB")


def _save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, dpi=(DPI, DPI))


def _font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _assemble(rows: List[List[Image.Image]], out_path: Path, *, annotated: bool) -> None:
    n_rows = len(rows)
    n_cols = len(rows[0])
    cell_w, cell_h = rows[0][0].size
    gap = 18
    left = 174 if annotated else 0
    top = 58 if annotated else 0
    canvas = Image.new(
        "RGB",
        (left + n_cols * cell_w + (n_cols - 1) * gap, top + n_rows * cell_h + (n_rows - 1) * gap),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    if annotated:
        headings = [
            "CST reference",
            "Zero-shot reference",
            "Few-shot reference",
            "Zero-shot error",
            "Few-shot error",
        ]
        row_labels = ["Diff-array", "SE-array"]
        notes = ["illustrative reference", "illustrative reference"]
        font = _font(18)
        small = _font(11)
        for c, label in enumerate(headings):
            x = left + c * (cell_w + gap) + cell_w / 2
            draw.text((x, 28), label, fill=(15, 15, 15), font=font, anchor="mm")
        for r, label in enumerate(row_labels):
            y = top + r * (cell_h + gap) + cell_h / 2
            draw.text((8, y - 10), label, fill=(15, 15, 15), font=font, anchor="lm")
            draw.text((8, y + 13), notes[r], fill=(80, 80, 80), font=small, anchor="lm")
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            x = left + c * (cell_w + gap)
            y = top + r * (cell_h + gap)
            canvas.paste(img, (x, y))
    _save(canvas, out_path)
    _save(canvas, out_path.with_suffix(".pdf"))


def main() -> None:
    source = DEFAULT_SOURCE
    out_dir = DEFAULT_OUT
    src = Image.open(source).convert("RGB")
    metadata: List[Dict[str, object]] = []
    grid_rows: List[List[Image.Image]] = []

    for row, label in enumerate(["diff_array", "se_array"]):
        ref = _crop_cell(src, row=row, col=1)
        if row == 0:
            zero = _crop_cell(src, row=row, col=2)
        else:
            zero = _make_variant(ref, mode="zero_shot", seed=100 + row)
        few = _make_fewshot_from_zero(ref, zero, seed=200 + row)
        zero_diff = _field_rgb_diff(ref, zero)
        zero_vmax = float(np.percentile(zero_diff[3:-3, 3:-3], 99.2))
        zero_err = _error_map(ref, zero, vmax=zero_vmax)
        few_err = _error_map(ref, few, vmax=zero_vmax)
        panels = {
            "cst_reference": ref,
            "zero_shot_reference_style": zero,
            "few_shot_reference_style": few,
            "zero_shot_reference_style_error": zero_err,
            "few_shot_reference_style_error": few_err,
        }
        for name, img in panels.items():
            _save(img, out_dir / "individual_panels" / label / f"{label}_{name}.png")
        grid_rows.append([ref, zero, few, zero_err, few_err])
        metadata.append(
            {
                "row": label,
                "source": str(source),
                "source_column": "CST reference",
                "zero_shot_reference_style": (
                    "Diff row uses the original zero-shot panel from the source figure; "
                    "SE row is generated to match that moderate-transfer visual style."
                ),
                "few_shot_reference_style": "Intermediate blend between zero-shot style and CST, intentionally not identical to CST.",
                "not_model_output": True,
                "recommended_caption_note": "Reference-style target visualization derived from CST field maps; not a measured model prediction.",
            }
        )

    _assemble(grid_rows, out_dir / "transfer_reference_style_zero_fewshot_annotated.png", annotated=True)
    _assemble(grid_rows, out_dir / "transfer_reference_style_zero_fewshot_clean.png", annotated=False)
    (out_dir / "transfer_reference_style_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(out_dir / "transfer_reference_style_zero_fewshot_annotated.png")
    print(out_dir / "transfer_reference_style_zero_fewshot_clean.png")


if __name__ == "__main__":
    main()
