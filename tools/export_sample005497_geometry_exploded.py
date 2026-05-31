import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from matplotlib.transforms import Affine2D
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ID = 5497
SAMPLE_PATH = REPO_ROOT / "dataset_le32_diff_si_link_port1_routefix" / "test" / "sample_005497.pt"
OUT_ROOT = REPO_ROOT / "论文写作" / "fig3_sample005497_geometry_exploded"

TYPE_COLORS: Dict[str, str] = {
    "G": "#7D8588",
    "S": "#3F8F5F",
    "P": "#8ED8DC",
}
TYPE_NAMES: Dict[str, str] = {
    "G": "Ground",
    "S": "Signal",
    "P": "Power",
}
BOARD_FACE = "#F7F8FA"
BOARD_EDGE = "#9AA3AE"
PORT_COLOR = "#D84B45"
EXC_COLOR = "#FFD400"
EXC_EDGE = "#1F2937"
TRACE_GOLD = "#D4AF37"
TRACE_GOLD_DARK = "#8A6A12"


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return mask
    out = mask.copy()
    for _ in range(radius):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        acc = np.zeros_like(out, dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                acc |= padded[1 + dy : 1 + dy + out.shape[0], 1 + dx : 1 + dx + out.shape[1]]
        out = acc
    return out


def rgba_from_mask(mask: np.ndarray, color: str, alpha: float, *, dilate_radius: int) -> np.ndarray:
    mask_bool = mask > 0.5
    if int(mask_bool.sum()) < 2500:
        mask_bool = dilate(mask_bool, radius=dilate_radius)
    rgb = np.array(matplotlib.colors.to_rgb(color), dtype=np.float32)
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    rgba[..., :3] = rgb
    rgba[..., 3] = mask_bool.astype(np.float32) * alpha
    return rgba


def project(
    x: float,
    y: float,
    *,
    dx: float,
    dy: float,
    skew: float,
    xscale: float,
    yscale: float,
) -> Tuple[float, float]:
    return xscale * x + skew * y + dx, yscale * y + dy


def board_corners(*, dx: float, dy: float, skew: float, xscale: float, yscale: float) -> List[Tuple[float, float]]:
    return [
        project(0.0, 0.0, dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale),
        project(1.0, 0.0, dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale),
        project(1.0, 1.0, dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale),
        project(0.0, 1.0, dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale),
    ]


def port_points(sample: Dict) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    xy = sample.get("per_port_xy_px")
    if torch.is_tensor(xy):
        xy_np = xy.detach().cpu().numpy().astype(np.float32)
    else:
        xy_np = np.zeros((0, 2), dtype=np.float32)
    xy_norm = xy_np.copy()
    if xy_norm.size:
        xy_norm[:, 0] = xy_norm[:, 0] / 127.0
        xy_norm[:, 1] = 1.0 - xy_norm[:, 1] / 127.0
    flags = sample.get("per_port_source_flags")
    if torch.is_tensor(flags):
        source_flags = flags.detach().cpu().numpy().astype(np.float32) > 0.5
    else:
        source_flags = np.zeros((xy_norm.shape[0],), dtype=bool)
    labels = sample.get("per_port_metadata", {}).get("labels", [])
    if not labels:
        labels = [f"P{i + 1}" for i in range(xy_norm.shape[0])]
    return xy_norm, source_flags, labels


def draw_ports(
    ax,
    xy_norm: np.ndarray,
    source_flags: np.ndarray,
    *,
    dx: float,
    dy: float,
    skew: float,
    xscale: float,
    yscale: float,
    zorder: float,
    label_first: bool = False,
) -> None:
    for pi, (x, y) in enumerate(xy_norm):
        px, py = project(float(x), float(y), dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale)
        is_exc = bool(source_flags[pi]) and pi == 0
        color = EXC_COLOR if is_exc else PORT_COLOR
        radius = 0.013 if is_exc else 0.007
        if is_exc:
            ax.add_patch(
                Circle(
                    (px, py),
                    radius=0.019,
                    facecolor="#FFF2A3",
                    edgecolor="none",
                    linewidth=0.0,
                    alpha=0.9,
                    zorder=zorder - 0.1,
                )
            )
        ax.add_patch(
            Circle(
                (px, py),
                radius=radius,
                facecolor=color,
                edgecolor=EXC_EDGE if is_exc else "white",
                linewidth=0.7 if is_exc else 0.45,
                zorder=zorder,
            )
        )
        if label_first and (pi in (0, len(xy_norm) - 1)):
            ax.text(
                px + 0.012,
                py + 0.006,
                f"P{pi + 1}",
                fontsize=5.8,
                color="#3A3A3A",
                va="center",
                ha="left",
                zorder=zorder + 1,
            )


def draw_legend(ax, x: float, y: float) -> None:
    entries = [
        ("G", TYPE_COLORS["G"], "Ground plane"),
        ("S", TYPE_COLORS["S"], "Signal trace"),
        ("P", TYPE_COLORS["P"], "Power plane"),
        ("Port", PORT_COLOR, "Port"),
        ("Exc.", EXC_COLOR, "Excitation P1"),
    ]
    ax.add_patch(
        FancyBboxPatch(
            (x - 0.035, y - 0.265),
            0.62,
            0.53,
            boxstyle="round,pad=0.012,rounding_size=0.01",
            facecolor="white",
            edgecolor="#E2E8F0",
            linewidth=0.6,
            alpha=0.92,
            zorder=100,
        )
    )
    ax.text(x, y + 0.205, "Layer materials", fontsize=7.3, fontweight="bold", color="#1F2933", ha="left", zorder=101)
    for i, (key, color, label) in enumerate(entries):
        yy = y + 0.145 - 0.078 * i
        if key in ("Port", "Exc."):
            ax.add_patch(Circle((x + 0.012, yy), radius=0.006, facecolor=color, edgecolor="white", linewidth=0.4, zorder=101))
        else:
            ax.add_patch(
                Polygon(
                    [(x, yy - 0.007), (x + 0.024, yy - 0.007), (x + 0.024, yy + 0.007), (x, yy + 0.007)],
                    closed=True,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.85,
                    zorder=101,
                )
            )
            ax.text(x + 0.012, yy, key, fontsize=5.8, color="white", ha="center", va="center", zorder=102)
        ax.text(x + 0.036, yy, label, fontsize=6.2, color="#334155", ha="left", va="center", zorder=102)


def layer_alpha(layer_type: str) -> float:
    if layer_type == "S":
        return 0.95
    if layer_type == "P":
        return 0.46
    return 0.36


def route_layer_indices(images: np.ndarray, layer_sequence: List[str]) -> List[int]:
    route_layers: List[int] = []
    for li in range(images.shape[0]):
        layer_type = layer_sequence[li] if li < len(layer_sequence) else ""
        copper = images[li, 0] > 0.5
        copper_fraction = float(copper.mean())
        if layer_type == "S" and 0.0005 < copper_fraction < 0.20:
            route_layers.append(li)
    return route_layers


def vertical_offsets(n_layers: int, route_layers: Iterable[int]) -> List[float]:
    route_set = set(route_layers)
    offsets = [0.0]
    cursor = 0.0
    for li in range(1, n_layers):
        step = 0.50
        if (li - 1) in route_set or li in route_set:
            step += 0.16
        cursor -= step
        offsets.append(cursor)
    return offsets


def export_exploded(sample: Dict, *, clean: bool, out_path: Path) -> None:
    images = sample["images"].detach().cpu().numpy()
    layer_sequence: List[str] = list(sample.get("layer_sequence", []))
    n_layers = int(images.shape[0])
    if len(layer_sequence) != n_layers:
        layer_sequence = ["L"] * n_layers

    xy_norm, source_flags, _ = port_points(sample)
    route_layers = route_layer_indices(images, layer_sequence)
    layer_offsets = vertical_offsets(n_layers, route_layers)

    skew = 0.0
    xscale = 1.42
    yscale = 0.44
    x0 = 0.24
    y0 = 0.0

    fig_w = 4.4 if clean else 5.6
    fig_h = 9.8 if clean else 10.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_facecolor("white")

    # Draw from bottom to top so upper layers visually sit above the stack.
    for li in reversed(range(n_layers)):
        layer_type = layer_sequence[li]
        dx = x0
        dy = y0 + layer_offsets[li]
        z = 10 + (n_layers - li)

        corners = board_corners(dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale)
        ax.add_patch(
            Polygon(
                corners,
                closed=True,
                facecolor=BOARD_FACE,
                edgecolor=BOARD_EDGE,
                linewidth=0.55,
                alpha=0.82,
                zorder=z,
            )
        )

        color = TYPE_COLORS.get(layer_type, "#64748B")
        rgba = rgba_from_mask(images[li, 0], color, layer_alpha(layer_type), dilate_radius=1)
        trans = Affine2D.from_values(xscale, 0.0, skew, yscale, dx, dy)
        ax.imshow(rgba, origin="lower", extent=(0, 1, 0, 1), interpolation="nearest", transform=trans + ax.transData, zorder=z + 0.5)

        if li in route_layers:
            # A subtle highlight for signal route layers keeps thin traces readable in the exploded stack.
            route_shadow = rgba_from_mask(images[li, 0], "#0F172A", 0.18, dilate_radius=3)
            ax.imshow(
                route_shadow,
                origin="lower",
                extent=(0, 1, 0, 1),
                interpolation="nearest",
                transform=trans + ax.transData,
                zorder=z + 0.62,
            )
            route_rgba = rgba_from_mask(images[li, 0], "#13C9C3", 0.86, dilate_radius=2)
            ax.imshow(
                route_rgba,
                origin="lower",
                extent=(0, 1, 0, 1),
                interpolation="nearest",
                transform=trans + ax.transData,
                zorder=z + 0.7,
            )

        draw_ports(
            ax,
            xy_norm,
            source_flags,
            dx=dx,
            dy=dy,
            skew=skew,
            xscale=xscale,
            yscale=yscale,
            zorder=z + 1.0,
            label_first=(li == 0 and not clean),
        )

        if not clean:
            label_x, label_y = project(-0.11, 0.5, dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale)
            label = f"L{li + 1:02d}  {layer_type}"
            label += f"  {TYPE_NAMES.get(layer_type, 'Layer')}"
            ax.text(
                label_x,
                label_y,
                label,
                fontsize=7.2,
                color="#1F2933",
                ha="right",
                va="center",
                zorder=z + 2,
            )

    # Light guide lines at the left edge make the layer separation easier to read.
    left_top = []
    left_bottom = []
    if not clean:
        for li in range(n_layers):
            dx = x0
            dy = y0 + layer_offsets[li]
            left_top.append(project(0.0, 1.0, dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale))
            left_bottom.append(project(0.0, 0.0, dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale))
        for pts in (left_top, left_bottom):
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#CBD5E1", linewidth=0.65, zorder=5, alpha=0.75)

    if not clean:
        ax.text(
            x0 - 0.04,
            y0 + 0.58,
            "Sample 005497 PCB stack geometry",
            fontsize=10.8,
            fontweight="bold",
            color="#111827",
            ha="left",
            va="bottom",
        )
        ax.text(
            x0 - 0.04,
            y0 + 0.515,
            "Orthographic exploded view of CST-consistent routefix geometry; L02/L04 contain routed signal traces.",
            fontsize=7.1,
            color="#475569",
            ha="left",
            va="bottom",
        )
        draw_legend(ax, x0 + 1.62, y0 + 0.16)

    all_corners = []
    for li in range(n_layers):
        dx = x0
        dy = y0 + layer_offsets[li]
        all_corners.extend(board_corners(dx=dx, dy=dy, skew=skew, xscale=xscale, yscale=yscale))
    xs = [p[0] for p in all_corners]
    ys = [p[1] for p in all_corners]
    ax.set_xlim(min(xs) - (0.05 if clean else 0.56), max(xs) + (0.08 if clean else 1.02))
    ax.set_ylim(min(ys) - 0.20, max(ys) + (0.10 if clean else 0.78))
    ax.set_aspect("equal")
    ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def export_layer_summary(sample: Dict, out_path: Path) -> None:
    images = sample["images"].detach().cpu().numpy()
    layer_sequence = list(sample.get("layer_sequence", []))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "layer", "type", "copper_pixels", "copper_fraction", "ports_pixels", "excitation_pixels"],
        )
        writer.writeheader()
        for li in range(images.shape[0]):
            copper = images[li, 0] > 0.5
            port = images[li, 1] > 0.5
            exc = images[li, 2] > 0.5
            writer.writerow(
                {
                    "sample_id": SAMPLE_ID,
                    "layer": f"L{li + 1:02d}",
                    "type": layer_sequence[li] if li < len(layer_sequence) else "",
                    "copper_pixels": int(copper.sum()),
                    "copper_fraction": f"{float(copper.mean()):.8g}",
                    "ports_pixels": int(port.sum()),
                    "excitation_pixels": int(exc.sum()),
                }
            )


def iso_layer_offsets(n_layers: int, route_layers: Iterable[int]) -> List[float]:
    route_set = set(route_layers)
    offsets = [0.0]
    cursor = 0.0
    for li in range(1, n_layers):
        step = 0.43
        if (li - 1) in route_set or li in route_set:
            step += 0.10
        cursor -= step
        offsets.append(cursor)
    return offsets


def darker(color: str, factor: float = 0.72) -> Tuple[float, float, float]:
    rgb = np.array(matplotlib.colors.to_rgb(color), dtype=np.float32)
    return tuple(np.clip(rgb * factor, 0.0, 1.0).tolist())


def iso_transform(*, x0: float, y0: float, width: float, height: float, skew: float) -> Affine2D:
    return Affine2D.from_values(width, 0.0, skew, height, x0, y0)


def iso_project(
    x: float,
    y: float,
    *,
    x0: float,
    y0: float,
    width: float,
    height: float,
    skew: float,
) -> Tuple[float, float]:
    return x0 + width * x + skew * y, y0 + height * y


def iso_corners(*, x0: float, y0: float, width: float, height: float, skew: float) -> List[Tuple[float, float]]:
    return [
        iso_project(0.0, 0.0, x0=x0, y0=y0, width=width, height=height, skew=skew),
        iso_project(1.0, 0.0, x0=x0, y0=y0, width=width, height=height, skew=skew),
        iso_project(1.0, 1.0, x0=x0, y0=y0, width=width, height=height, skew=skew),
        iso_project(0.0, 1.0, x0=x0, y0=y0, width=width, height=height, skew=skew),
    ]


def draw_iso_slab(
    ax,
    *,
    x0: float,
    y0: float,
    width: float,
    height: float,
    skew: float,
    thickness: float,
    face_color: str,
    edge_color: str,
    alpha: float,
    zorder: float,
) -> None:
    c0, c1, c2, c3 = iso_corners(x0=x0, y0=y0, width=width, height=height, skew=skew)
    drop = (0.0, -thickness)
    front = [c0, c1, (c1[0] + drop[0], c1[1] + drop[1]), (c0[0] + drop[0], c0[1] + drop[1])]
    right = [c1, c2, (c2[0] + drop[0], c2[1] + drop[1]), (c1[0] + drop[0], c1[1] + drop[1])]
    ax.add_patch(
        Polygon(
            right,
            closed=True,
            facecolor=darker(face_color, 0.58),
            edgecolor="black",
            linewidth=0.65,
            alpha=max(0.25, alpha * 0.85),
            zorder=zorder - 0.25,
        )
    )
    ax.add_patch(
        Polygon(
            front,
            closed=True,
            facecolor=darker(face_color, 0.66),
            edgecolor="black",
            linewidth=0.65,
            alpha=max(0.25, alpha * 0.9),
            zorder=zorder - 0.2,
        )
    )
    ax.add_patch(
        Polygon(
            [c0, c1, c2, c3],
            closed=True,
            facecolor=face_color,
            edgecolor="black",
            linewidth=0.8,
            alpha=alpha,
            zorder=zorder,
        )
    )


def draw_iso_ports(
    ax,
    xy_norm: np.ndarray,
    source_flags: np.ndarray,
    *,
    x0: float,
    y0: float,
    width: float,
    height: float,
    skew: float,
    zorder: float,
    clean: bool,
    label_ports: bool = False,
) -> None:
    for pi, (x, y) in enumerate(xy_norm):
        px, py = iso_project(float(x), float(y), x0=x0, y0=y0, width=width, height=height, skew=skew)
        is_exc = bool(source_flags[pi]) and pi == 0
        radius = 0.030 if is_exc else 0.014
        if is_exc:
            ax.add_patch(
                Circle(
                    (px, py),
                    radius=radius * 1.42,
                    facecolor="#FFF2A3",
                    edgecolor="none",
                    alpha=0.85,
                    zorder=zorder + 1.0,
                )
            )
        ax.add_patch(
            Circle(
                (px, py),
                radius=radius,
                facecolor=EXC_COLOR if is_exc else PORT_COLOR,
                edgecolor=EXC_EDGE if is_exc else "white",
                linewidth=0.75 if is_exc else 0.42,
                zorder=zorder + 1.2,
            )
        )
        if not clean and label_ports and pi in (0, len(xy_norm) - 1):
            ax.text(
                px + 0.028,
                py + 0.02,
                f"P{pi + 1}",
                fontsize=7.0,
                color="#111827",
                ha="left",
                va="center",
                zorder=zorder + 1.5,
            )


def iso_layer_face_color(layer_type: str, has_route: bool) -> str:
    if has_route:
        return "#3F8F5F"
    if layer_type == "G":
        return "#7D8588"
    if layer_type == "P":
        return "#8ED8DC"
    if layer_type == "S":
        return "#3F8F5F"
    return "#E5E7EB"


def iso_mask_color(layer_type: str, has_route: bool) -> str:
    if has_route:
        return TRACE_GOLD
    if layer_type == "G":
        return "#7D8588"
    if layer_type == "P":
        return "#8ED8DC"
    if layer_type == "S":
        return "#3F8F5F"
    return "#94A3B8"


def iso_mask_alpha(layer_type: str, has_route: bool) -> float:
    if has_route:
        return 0.96
    if layer_type == "G":
        return 0.62
    if layer_type == "P":
        return 0.76
    if layer_type == "S":
        return 0.50
    return 0.45


def export_isometric_stack(sample: Dict, *, clean: bool, out_path: Path) -> None:
    images = sample["images"].detach().cpu().numpy()
    layer_sequence: List[str] = list(sample.get("layer_sequence", []))
    n_layers = int(images.shape[0])
    if len(layer_sequence) != n_layers:
        layer_sequence = ["L"] * n_layers

    route_layers = route_layer_indices(images, layer_sequence)
    route_set = set(route_layers)
    offsets = iso_layer_offsets(n_layers, route_layers)
    xy_norm, source_flags, _ = port_points(sample)

    board_w = 2.30
    board_h = 0.62
    skew = 0.48
    thickness = 0.075
    x0 = 0.0
    y0 = 0.0

    fig_w = 6.6 if clean else 8.6
    fig_h = 7.8 if clean else 8.2
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_facecolor("white")

    for li in reversed(range(n_layers)):
        layer_type = layer_sequence[li]
        has_route = li in route_set
        y_layer = y0 + offsets[li]
        z = 20 + (n_layers - li) * 4
        face_color = iso_layer_face_color(layer_type, has_route)
        face_alpha = 0.74 if has_route else 0.70
        if has_route:
            face_alpha = 0.78
        elif layer_type == "G":
            face_alpha = 0.60
        elif layer_type == "P":
            face_alpha = 0.72
        elif layer_type == "S":
            face_alpha = 0.78

        draw_iso_slab(
            ax,
            x0=x0,
            y0=y_layer,
            width=board_w,
            height=board_h,
            skew=skew,
            thickness=thickness,
            face_color=face_color,
            edge_color="#111827",
            alpha=face_alpha,
            zorder=z,
        )

        trans = iso_transform(x0=x0, y0=y_layer, width=board_w, height=board_h, skew=skew)
        if has_route:
            shadow = rgba_from_mask(images[li, 0], TRACE_GOLD_DARK, 0.40, dilate_radius=3)
            ax.imshow(
                shadow,
                origin="lower",
                extent=(0, 1, 0, 1),
                interpolation="nearest",
                transform=trans + ax.transData,
                zorder=z + 0.35,
            )
            route = rgba_from_mask(images[li, 0], iso_mask_color(layer_type, has_route), 0.99, dilate_radius=2)
            ax.imshow(
                route,
                origin="lower",
                extent=(0, 1, 0, 1),
                interpolation="nearest",
                transform=trans + ax.transData,
                zorder=z + 0.55,
            )
        else:
            rgba = rgba_from_mask(
                images[li, 0],
                iso_mask_color(layer_type, has_route),
                iso_mask_alpha(layer_type, has_route),
                dilate_radius=0,
            )
            ax.imshow(
                rgba,
                origin="lower",
                extent=(0, 1, 0, 1),
                interpolation="nearest",
                transform=trans + ax.transData,
                zorder=z + 0.4,
            )

        draw_iso_ports(
            ax,
            xy_norm,
            source_flags,
            x0=x0,
            y0=y_layer,
            width=board_w,
            height=board_h,
            skew=skew,
            zorder=z + 0.9,
            clean=clean,
            label_ports=(li == 0),
        )

        if not clean:
            label_y = y_layer + board_h * 0.48
            desc = TYPE_NAMES.get(layer_type, "Layer")
            suffix = " routed trace" if has_route else ""
            label = f"L{li + 1:02d}: {desc}{suffix}"
            if li == 0:
                label = f"L01 (Top): {desc}"
            if li == n_layers - 1:
                label = f"L{li + 1:02d} (Bottom): {desc}"
            ax.text(
                x0 + board_w + skew + 0.40,
                label_y,
                label,
                fontsize=9.2,
                color="#111827",
                ha="left",
                va="center",
                zorder=200,
            )
            ax.plot(
                [x0 + board_w + skew + 0.10, x0 + board_w + skew + 0.32],
                [label_y, label_y],
                color="#CBD5E1",
                linewidth=0.8,
                zorder=150,
            )

    all_corners = []
    for li in range(n_layers):
        all_corners.extend(iso_corners(x0=x0, y0=y0 + offsets[li], width=board_w, height=board_h, skew=skew))
    xs = [p[0] for p in all_corners]
    ys = [p[1] for p in all_corners]
    if not clean:
        ax.text(
            x0 - 0.02,
            max(ys) + 0.60,
            "Sample 005497 PCB stack geometry",
            fontsize=13.5,
            fontweight="bold",
            color="#111827",
            ha="left",
            va="bottom",
        )
        ax.text(
            x0 - 0.02,
            max(ys) + 0.43,
            "CST-consistent routefix geometry; bright yellow marks the excited port P1.",
            fontsize=8.6,
            color="#475569",
            ha="left",
            va="bottom",
        )

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(min(xs) - 0.22, max(xs) + (0.28 if clean else 2.80))
    ax.set_ylim(min(ys) - 0.25, max(ys) + (0.25 if clean else 0.88))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def main() -> None:
    sample = torch.load(SAMPLE_PATH, map_location="cpu")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    export_isometric_stack(sample, clean=False, out_path=OUT_ROOT / "sample005497_geometry_exploded_annotated.png")
    export_isometric_stack(sample, clean=True, out_path=OUT_ROOT / "sample005497_geometry_exploded_clean.png")
    export_layer_summary(sample, OUT_ROOT / "sample005497_geometry_layer_summary.csv")

    readme = f"""# Sample 005497 Geometry Exploded View

Source sample:

`{SAMPLE_PATH}`

Outputs:

- `sample005497_geometry_exploded_annotated.png`: 300 DPI annotated isometric exploded stack view.
- `sample005497_geometry_exploded_annotated.pdf`: PDF version.
- `sample005497_geometry_exploded_clean.png`: 300 DPI no-text clean version for manuscript layout.
- `sample005497_geometry_exploded_clean.pdf`: PDF version.
- `sample005497_geometry_layer_summary.csv`: per-layer copper/port pixel counts.

Layer colors:

- Ground (`G`): gray
- Signal (`S`): green
- Routed traces: ENIG-like gold
- Power (`P`): cyan
- Ports: red
- Excitation port P1: bright yellow with dark edge
"""
    (OUT_ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(f"Wrote geometry exploded figures to {OUT_ROOT}")


if __name__ == "__main__":
    main()
