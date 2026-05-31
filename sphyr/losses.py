"""Physics-guided losses and diagnostic terms used by SPhyR."""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

def _decode_s_complex_matrix(flat: torch.Tensor, num_ports: int) -> Optional[torch.Tensor]:
    # flat: (F, T_flat_interleaved), layout [Re(S11), Im(S11), Re(S12), Im(S12), ...]
    if num_ports <= 0:
        return None
    n_elem = num_ports * num_ports
    need = 2 * n_elem
    if flat.shape[-1] < need:
        return None
    vec = flat[:, :need]
    real = vec[:, 0::2]
    imag = vec[:, 1::2]
    return torch.complex(real, imag).reshape(flat.shape[0], num_ports, num_ports)


def _sample_valid_freq_indices(freq_mask_row: torch.Tensor, stride: int) -> torch.Tensor:
    idx = torch.where(freq_mask_row > 0.5)[0]
    if stride > 1 and idx.numel() > 0:
        idx = idx[::stride]
    return idx


def physics_consistency_terms(
    s_pred: torch.Tensor,
    freq_mask: torch.Tensor,
    num_ports: torch.Tensor,
    freq_stride: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    rec_losses: List[torch.Tensor] = []
    pass_losses: List[torch.Tensor] = []
    freq_losses: List[torch.Tensor] = []
    rec_metrics: List[float] = []
    pass_rates: List[float] = []
    freq_metrics: List[float] = []

    zero = s_pred.new_tensor(0.0)
    b = int(s_pred.shape[0])
    stride = max(int(freq_stride), 1)

    for i in range(b):
        n = int(num_ports[i].item())
        idx = _sample_valid_freq_indices(freq_mask[i], stride=stride)
        if n <= 0 or idx.numel() == 0:
            continue
        mat = _decode_s_complex_matrix(s_pred[i, idx], num_ports=n)
        if mat is None or mat.numel() == 0:
            continue

        rec_term = torch.mean(torch.abs(mat - mat.transpose(-1, -2)) ** 2)
        sigma_max = torch.linalg.svdvals(mat).amax(dim=-1)
        pass_term = torch.mean(F.relu(sigma_max - 1.0) ** 2)
        if mat.shape[0] >= 3:
            d2 = mat[2:] - 2.0 * mat[1:-1] + mat[:-2]
            freq_term = torch.mean(torch.abs(d2) ** 2)
            freq_metric_val = float(torch.mean(torch.abs(d2)).detach().item())
        else:
            freq_term = zero
            freq_metric_val = 0.0

        rec_losses.append(rec_term)
        pass_losses.append(pass_term)
        freq_losses.append(freq_term)
        rec_metrics.append(float(torch.mean(torch.abs(mat - mat.transpose(-1, -2))).detach().item()))
        pass_rates.append(float((sigma_max.detach() > 1.0 + 1.0e-3).float().mean().item()))
        freq_metrics.append(freq_metric_val)

    rec_loss = torch.stack(rec_losses).mean() if rec_losses else zero
    pass_loss = torch.stack(pass_losses).mean() if pass_losses else zero
    freq_loss = torch.stack(freq_losses).mean() if freq_losses else zero
    metrics = {
        "reciprocity_violation": float(np.mean(rec_metrics)) if rec_metrics else 0.0,
        "passivity_violation_rate": float(np.mean(pass_rates)) if pass_rates else 0.0,
        "freq_smooth_metric": float(np.mean(freq_metrics)) if freq_metrics else 0.0,
    }
    return rec_loss, pass_loss, freq_loss, metrics


def _decode_port_direction_signs(direction_codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    direction_codes = direction_codes.long()
    ones = torch.ones_like(direction_codes, dtype=torch.float32)
    neg_ones = -torch.ones_like(ones)
    polarity_sign = torch.where((direction_codes == 3) | (direction_codes == 4), neg_ones, ones)
    flow_sign = torch.where(
        (direction_codes == 2) | (direction_codes == 4) | (direction_codes == 6),
        neg_ones,
        ones,
    )
    return polarity_sign, flow_sign


def field_to_s_modal_proxy_loss(
    per_port_field: torch.Tensor,
    per_port_masks: torch.Tensor,
    per_port_layer_valid: Optional[torch.Tensor],
    per_port_layer_area: Optional[torch.Tensor],
    s_true: torch.Tensor,
    target_mask: torch.Tensor,
    freqs: torch.Tensor,
    freq_mask: torch.Tensor,
    num_ports: torch.Tensor,
    layer_mask: torch.Tensor,
    per_port_valid_mask: torch.Tensor,
    per_port_direction_codes: torch.Tensor,
    label_excitation_ports: torch.Tensor,
    label_reference_freq_hz: torch.Tensor,
    has_explicit_excitation: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None,
    default_ref_freq_hz: float = 1.0e10,
    mag_weight: float = 0.25,
    incident_weight: float = 0.25,
    scale_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Differentiable first-pass field -> port response -> S-column consistency.

    This uses the constant-mode surrogate available from current data:
    phi_p(x,y)=port_mask_p/sqrt(area_p). Without stored port eigenmode fields,
    phi_p is not the true e_p/h_p, but it makes the S-derived V/I coefficient
    boundary and the field-to-port projection use the same normalized basis.
    """
    zero = per_port_field.new_tensor(0.0)
    losses: List[torch.Tensor] = []
    complex_losses: List[float] = []
    scale_losses: List[float] = []
    mag_mae_vals: List[float] = []
    incident_mae_vals: List[float] = []
    overlap_vals: List[float] = []

    def _norm_profile(values: torch.Tensor) -> torch.Tensor:
        values = values.clamp_min(0.0)
        return values / values.sum().clamp_min(1.0e-8)

    bsz = int(per_port_field.shape[0])
    max_ports = int(per_port_field.shape[2]) if per_port_field.ndim >= 3 else 0
    for i in range(bsz):
        if active_mask is not None and torch.is_tensor(active_mask):
            if not bool(active_mask[i].item()):
                continue
        elif has_explicit_excitation is not None and torch.is_tensor(has_explicit_excitation):
            if not bool(has_explicit_excitation[i].item()):
                continue

        n = int(num_ports[i].item())
        n = min(
            n,
            max_ports,
            int(per_port_masks.shape[1]),
            int(per_port_valid_mask.shape[1]),
            int(per_port_direction_codes.shape[1]),
        )
        if n <= 1:
            continue

        src_idx = int(label_excitation_ports[i].item()) - 1
        if src_idx < 0 or src_idx >= n:
            continue

        valid_ports = per_port_valid_mask[i, :n] > 0.5
        if not bool(valid_ports[src_idx].item()) or int(valid_ports.sum().item()) < 1:
            continue

        valid_layers = layer_mask[i] > 0.5
        if int(valid_layers.sum().item()) < 1:
            continue
        if (
            per_port_layer_valid is not None
            and torch.is_tensor(per_port_layer_valid)
            and per_port_layer_valid.ndim == 3
            and int(per_port_layer_valid.shape[1]) >= int(layer_mask.shape[1])
            and int(per_port_layer_valid.shape[2]) >= n
        ):
            layer_port_weights = per_port_layer_valid[i, valid_layers, :n].float()
        else:
            layer_port_weights = per_port_field.new_ones((int(valid_layers.sum().item()), n)).float()
        port_has_layer = layer_port_weights.sum(dim=0).to(device=valid_ports.device) > 0.5
        valid_ports = valid_ports & port_has_layer
        if not bool(valid_ports[src_idx].item()) or int(valid_ports.sum().item()) < 1:
            continue

        valid_freq_idx = torch.where(freq_mask[i])[0]
        if valid_freq_idx.numel() < 1:
            continue

        ref_hz = float(default_ref_freq_hz)
        if torch.is_tensor(label_reference_freq_hz):
            candidate = float(label_reference_freq_hz[i].item())
            if math.isfinite(candidate) and candidate > 1.0:
                ref_hz = candidate
        ref_pos = torch.argmin(torch.abs(freqs[i, valid_freq_idx] - ref_hz))
        freq_idx = int(valid_freq_idx[ref_pos].item())

        need = 2 * n * n
        if int(s_true.shape[-1]) < need or int(target_mask.shape[-1]) < need:
            continue

        flat = s_true[i, freq_idx, :need].float().reshape(n * n, 2)
        s_mat = torch.complex(flat[:, 0], flat[:, 1]).reshape(n, n)
        col_valid = valid_ports.clone()
        mask_flat = target_mask[i, freq_idx, :need].reshape(n * n, 2) > 0.5
        mask_mat = mask_flat.all(dim=-1).reshape(n, n)
        col_valid = col_valid & mask_mat[:, src_idx]
        if int(col_valid.sum().item()) < 1:
            continue

        field = per_port_field[i, valid_layers, :n, :].float()
        if (
            per_port_layer_area is not None
            and torch.is_tensor(per_port_layer_area)
            and per_port_layer_area.ndim == 3
            and int(per_port_layer_area.shape[1]) >= int(layer_mask.shape[1])
            and int(per_port_layer_area.shape[2]) >= n
        ):
            modal_area = per_port_layer_area[i, valid_layers, :n].float().clamp_min(1.0)
        else:
            port_area = per_port_masks[i, :n].float().sum(dim=(-1, -2)).clamp_min(1.0)
            modal_area = port_area.unsqueeze(0).expand(field.shape[0], -1)
        modal_scale = torch.sqrt(modal_area).to(device=field.device, dtype=field.dtype)
        # per_port_field stores mean(field over mask). Multiplying by sqrt(area)
        # gives the discrete projection coefficient <field, mask/sqrt(area)>.
        field_coeff = field * modal_scale.unsqueeze(-1)
        e_like = torch.complex(field_coeff[..., 0], field_coeff[..., 1])
        h_like = torch.complex(field_coeff[..., 2], field_coeff[..., 3])
        polarity, flow = _decode_port_direction_signs(per_port_direction_codes[i, :n].to(field.device))
        polarity = polarity.to(device=field.device, dtype=field.dtype)
        flow = flow.to(device=field.device, dtype=field.dtype)

        # Undo the sign convention used by _build_vi_port_coefficients, then
        # invert V=a+b, I=a-b up to a common scale.
        e_wave = e_like * polarity.view(1, n)
        h_wave = h_like * flow.view(1, n)
        pred_b_layers = 0.5 * (e_wave - h_wave)
        pred_a_layers = 0.5 * (e_wave + h_wave)
        layer_port_weights = layer_port_weights.to(device=field.device, dtype=field.dtype)
        port_weight_sum = layer_port_weights.sum(dim=0).clamp_min(1.0)
        pred_b = (pred_b_layers * layer_port_weights).sum(dim=0) / port_weight_sum
        target_b = s_mat[:, src_idx]

        pred_sel = pred_b[col_valid]
        target_sel = target_b[col_valid]
        pred_scale = torch.sqrt(torch.mean(torch.abs(pred_sel).pow(2)).clamp_min(1.0e-8))
        target_scale = torch.sqrt(torch.mean(torch.abs(target_sel).pow(2)).clamp_min(1.0e-8))
        pred_norm = pred_sel / pred_scale
        target_norm = target_sel / target_scale
        complex_loss = torch.mean(torch.abs(pred_norm - target_norm).pow(2))
        scale_loss = torch.square(torch.log(pred_scale.clamp_min(1.0e-8)) - torch.log(target_scale.clamp_min(1.0e-8)))

        pred_profile = _norm_profile(torch.abs(pred_sel).pow(2))
        target_profile = _norm_profile(torch.abs(target_sel).pow(2))
        profile_diff = torch.abs(pred_profile - target_profile)
        mag_loss = torch.mean(profile_diff.pow(2))

        pred_a_energy = (torch.abs(pred_a_layers).pow(2) * layer_port_weights).sum(dim=0) / port_weight_sum
        pred_a_profile = _norm_profile(pred_a_energy[valid_ports])
        target_a_profile = torch.zeros_like(pred_a_profile)
        valid_port_ids = torch.where(valid_ports)[0]
        src_local = torch.where(valid_port_ids == src_idx)[0]
        if src_local.numel() > 0:
            target_a_profile[int(src_local[0].item())] = 1.0
        incident_diff = torch.abs(pred_a_profile - target_a_profile)
        incident_loss = torch.mean(incident_diff.pow(2))

        total_loss = (
            complex_loss
            + float(mag_weight) * mag_loss
            + float(incident_weight) * incident_loss
            + float(scale_weight) * scale_loss
        )
        losses.append(total_loss)
        complex_losses.append(float(complex_loss.detach().item()))
        scale_losses.append(float(scale_loss.detach().item()))
        mag_mae_vals.append(float(profile_diff.mean().detach().item()))
        incident_mae_vals.append(float(incident_diff.mean().detach().item()))
        overlap_vals.append(float(torch.sum(torch.sqrt(pred_profile * target_profile).detach()).item()))

    loss = torch.stack(losses).mean() if losses else zero
    metrics = {
        "field_to_s_samples": float(len(losses)),
        "field_to_s_complex_loss": float(np.mean(complex_losses)) if complex_losses else 0.0,
        "field_to_s_scale_loss": float(np.mean(scale_losses)) if scale_losses else 0.0,
        "field_to_s_mag_mae": float(np.mean(mag_mae_vals)) if mag_mae_vals else 0.0,
        "field_to_s_incident_mae": float(np.mean(incident_mae_vals)) if incident_mae_vals else 0.0,
        "field_to_s_overlap": float(np.mean(overlap_vals)) if overlap_vals else 0.0,
    }
    return loss, metrics


def _field_magnitude_maps(field: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    ez_mag = torch.sqrt(field[:, :, 0].pow(2) + field[:, :, 1].pow(2) + 1.0e-8)
    hy_mag = torch.sqrt(field[:, :, 2].pow(2) + field[:, :, 3].pow(2) + 1.0e-8)
    return ez_mag, hy_mag


def _masked_l1_map(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = (pred - target).abs() * mask
    return diff.sum() / mask.sum().clamp_min(1.0)


def _masked_correlation_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    flat_pred = pred.reshape(pred.shape[0], -1)
    flat_target = target.reshape(target.shape[0], -1)
    flat_mask = mask.reshape(mask.shape[0], -1)
    count = flat_mask.sum(dim=1)
    valid = count > 1.0
    if int(valid.sum().item()) < 1:
        return pred.new_tensor(0.0)
    pred_mean = (flat_pred * flat_mask).sum(dim=1) / count.clamp_min(1.0)
    target_mean = (flat_target * flat_mask).sum(dim=1) / count.clamp_min(1.0)
    pred_centered = (flat_pred - pred_mean.unsqueeze(-1)) * flat_mask
    target_centered = (flat_target - target_mean.unsqueeze(-1)) * flat_mask
    num = (pred_centered * target_centered).sum(dim=1)
    den = torch.sqrt(pred_centered.pow(2).sum(dim=1).clamp_min(1.0e-8)) * torch.sqrt(
        target_centered.pow(2).sum(dim=1).clamp_min(1.0e-8)
    )
    corr = num / den.clamp_min(1.0e-8)
    loss = 1.0 - corr.clamp(-1.0, 1.0)
    return (loss * valid.float()).sum() / valid.float().sum().clamp_min(1.0)


def boundary_consistency_loss(
    pred_field: torch.Tensor,
    boundary_map: torch.Tensor,
    layer_mask: torch.Tensor,
    *,
    amplitude_mode: str = "raw",
    hy_weight: float = 1.0,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    active = (boundary_map.abs().sum(dim=2, keepdim=True) > 1.0e-8).float()
    active = active * layer_mask[:, :, None, None, None].float()
    expanded = active.expand_as(pred_field)
    if float(expanded.sum().item()) < 1.0:
        return pred_field.new_tensor(0.0)
    mode = str(amplitude_mode).strip().lower()
    if mode not in {"raw", "normalized", "rms_match"}:
        mode = "raw"
    pred_used = pred_field
    target_used = boundary_map
    if mode != "raw":
        denom = expanded.sum(dim=(2, 3, 4), keepdim=True).clamp_min(1.0)
        pred_rms = torch.sqrt((pred_field.pow(2) * expanded).sum(dim=(2, 3, 4), keepdim=True) / denom + float(eps))
        target_rms = torch.sqrt((boundary_map.pow(2) * expanded).sum(dim=(2, 3, 4), keepdim=True) / denom + float(eps))
        if mode == "normalized":
            pred_used = pred_field / pred_rms.detach().clamp_min(float(eps))
            target_used = boundary_map / target_rms.clamp_min(float(eps))
        else:
            target_used = boundary_map * (pred_rms.detach() / target_rms.clamp_min(float(eps)))
    channel_weight = pred_field.new_ones((1, 1, pred_field.shape[2], 1, 1))
    if pred_field.shape[2] >= 4:
        channel_weight[:, :, 2:4] = float(hy_weight)
    weighted = expanded * channel_weight
    return ((pred_used - target_used) ** 2 * weighted).sum() / weighted.sum().clamp_min(1.0)


def _layer_image_mask(
    images: torch.Tensor,
    layer_mask: torch.Tensor,
    *,
    metal_threshold: float = 0.5,
    require_nonmetal: bool = True,
    exclude_ports: bool = True,
    exclude_sources: bool = True,
) -> torch.Tensor:
    base = layer_mask[:, :, None, None].float()
    if require_nonmetal:
        base = base * (images[:, :, 0] <= float(metal_threshold)).float()
    if exclude_ports and images.shape[2] > 1:
        base = base * (images[:, :, 1] <= float(metal_threshold)).float()
    if exclude_sources and images.shape[2] > 2:
        base = base * (images[:, :, 2] <= float(metal_threshold)).float()
    return base


def _interior_stencil_mask(mask: torch.Tensor) -> torch.Tensor:
    return (
        mask[:, :, 1:-1, 1:-1]
        * mask[:, :, :-2, 1:-1]
        * mask[:, :, 2:, 1:-1]
        * mask[:, :, 1:-1, :-2]
        * mask[:, :, 1:-1, 2:]
    )


def _reference_frequency_hz(
    template: torch.Tensor,
    label_reference_freq_hz: Optional[torch.Tensor],
    default_ref_freq_hz: float,
) -> torch.Tensor:
    b = int(template.shape[0])
    ref = template.new_full((b,), float(default_ref_freq_hz))
    if label_reference_freq_hz is None or not torch.is_tensor(label_reference_freq_hz):
        return ref
    candidate = label_reference_freq_hz.to(device=template.device, dtype=template.dtype).reshape(-1)
    if candidate.numel() < b:
        padded = ref.clone()
        padded[: candidate.numel()] = candidate
        candidate = padded
    else:
        candidate = candidate[:b]
    valid = torch.isfinite(candidate) & (candidate > 1.0)
    return torch.where(valid, candidate, ref)


def _grid_spacing_m(
    template: torch.Tensor,
    grid_dl_m: Optional[torch.Tensor],
    default_dl_m: float = 1.0e-4,
) -> torch.Tensor:
    b = int(template.shape[0])
    default = template.new_full((b,), float(default_dl_m))
    if grid_dl_m is None or not torch.is_tensor(grid_dl_m):
        return default
    dl_m = grid_dl_m.to(device=template.device, dtype=template.dtype).reshape(-1)
    if dl_m.numel() < b:
        padded = default.clone()
        padded[: dl_m.numel()] = dl_m
        dl_m = padded
    else:
        dl_m = dl_m[:b]
    return torch.where(torch.isfinite(dl_m) & (dl_m > 0.0), dl_m, default)


def _grid_spacing_xy_m(
    template: torch.Tensor,
    grid_dl_m: Optional[torch.Tensor],
    grid_dx_m: Optional[torch.Tensor],
    grid_dy_m: Optional[torch.Tensor],
    default_dl_m: float = 1.0e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dl_m = _grid_spacing_m(template, grid_dl_m, default_dl_m=default_dl_m)
    dx_m = dl_m if grid_dx_m is None else _grid_spacing_m(template, grid_dx_m, default_dl_m=default_dl_m)
    dy_m = dl_m if grid_dy_m is None else _grid_spacing_m(template, grid_dy_m, default_dl_m=default_dl_m)
    dx_m = torch.where(torch.isfinite(dx_m) & (dx_m > 0.0), dx_m, dl_m)
    dy_m = torch.where(torch.isfinite(dy_m) & (dy_m > 0.0), dy_m, dl_m)
    # Use the shorter in-plane pitch as the dimensionless residual scale. This
    # keeps the residual numerically comparable to the previous grid-unit form
    # while fixing anisotropic CST board coordinates.
    ref_m = torch.minimum(dx_m, dy_m).clamp_min(1.0e-9)
    return ref_m, dx_m.clamp_min(1.0e-9), dy_m.clamp_min(1.0e-9)


def metal_boundary_condition_loss(
    field: torch.Tensor,
    images: torch.Tensor,
    layer_mask: torch.Tensor,
    *,
    metal_threshold: float = 0.5,
    hy_weight: float = 0.25,
    exclude_ports: bool = True,
    exclude_sources: bool = True,
    eps: float = 1.0e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    metal = (images[:, :, 0] > float(metal_threshold)).float()
    if exclude_ports and images.shape[2] > 1:
        metal = metal * (images[:, :, 1] <= float(metal_threshold)).float()
    if exclude_sources and images.shape[2] > 2:
        metal = metal * (images[:, :, 2] <= float(metal_threshold)).float()
    valid = metal * layer_mask[:, :, None, None].float()
    denom = valid.sum().clamp_min(1.0)
    if float(valid.sum().detach().item()) < 1.0:
        zero = field.new_tensor(0.0)
        return zero, {"metal_ez_loss": 0.0, "metal_hy_loss": 0.0, "metal_active_px": 0.0}

    ez_mag = torch.sqrt(field[:, :, 0].pow(2) + field[:, :, 1].pow(2) + float(eps))
    hy_mag = torch.sqrt(field[:, :, 2].pow(2) + field[:, :, 3].pow(2) + float(eps))
    ez_loss = (ez_mag * valid).sum() / denom
    hy_loss = (hy_mag * valid).sum() / denom
    loss = ez_loss + float(hy_weight) * hy_loss
    metrics = {
        "metal_ez_loss": float(ez_loss.detach().item()),
        "metal_hy_loss": float(hy_loss.detach().item()),
        "metal_active_px": float(valid.sum().detach().item()),
    }
    return loss, metrics


def field_helmholtz_residual_loss(
    field: torch.Tensor,
    images: torch.Tensor,
    scalars: torch.Tensor,
    layer_mask: torch.Tensor,
    grid_dl_m: Optional[torch.Tensor] = None,
    grid_dx_m: Optional[torch.Tensor] = None,
    grid_dy_m: Optional[torch.Tensor] = None,
    label_reference_freq_hz: Optional[torch.Tensor] = None,
    default_ref_freq_hz: float = 1.0e10,
    metal_threshold: float = 0.5,
) -> torch.Tensor:
    # Material-aware scalar TE Helmholtz residual on Ez. The discrete Laplacian
    # is in grid units, so k is scaled by each sample's pixel pitch dl_m.
    if field.shape[-2] < 3 or field.shape[-1] < 3:
        return field.new_tensor(0.0)

    interior = _layer_image_mask(
        images,
        layer_mask,
        metal_threshold=metal_threshold,
        require_nonmetal=True,
        exclude_ports=True,
        exclude_sources=True,
    )
    mask = _interior_stencil_mask(interior)
    if float(mask.sum().detach().item()) < 1.0:
        return field.new_tensor(0.0)

    ez = field[:, :, 0:2]
    center = ez[:, :, :, 1:-1, 1:-1]
    d2y = -2.0 * center + ez[:, :, :, :-2, 1:-1] + ez[:, :, :, 2:, 1:-1]
    d2x = -2.0 * center + ez[:, :, :, 1:-1, :-2] + ez[:, :, :, 1:-1, 2:]

    freq_hz = _reference_frequency_hz(field, label_reference_freq_hz, default_ref_freq_hz)
    ref_m, dx_m, dy_m = _grid_spacing_xy_m(field, grid_dl_m, grid_dx_m, grid_dy_m)

    c0 = 299_792_458.0
    x_weight = (ref_m / dx_m).pow(2).view(-1, 1, 1, 1, 1)
    y_weight = (ref_m / dy_m).pow(2).view(-1, 1, 1, 1, 1)
    lap = d2x * x_weight + d2y * y_weight
    k0_grid_sq = ((2.0 * math.pi * freq_hz / c0) * ref_m).pow(2).view(-1, 1)
    if scalars.shape[-1] > 2:
        er = scalars[:, :, 2].to(device=field.device, dtype=field.dtype).clamp(1.0, 30.0)
    else:
        er = field.new_ones((field.shape[0], field.shape[1]))
    if scalars.shape[-1] > 3:
        loss_tan = scalars[:, :, 3].to(device=field.device, dtype=field.dtype).clamp(0.0, 1.0)
    else:
        loss_tan = field.new_zeros((field.shape[0], field.shape[1]))

    k_sq_real = (k0_grid_sq * er).unsqueeze(-1).unsqueeze(-1)
    k_sq_imag = (-k_sq_real * loss_tan.unsqueeze(-1).unsqueeze(-1))
    e_re = center[:, :, 0]
    e_im = center[:, :, 1]
    lap_re = lap[:, :, 0]
    lap_im = lap[:, :, 1]
    res_re = lap_re + k_sq_real * e_re - k_sq_imag * e_im
    res_im = lap_im + k_sq_real * e_im + k_sq_imag * e_re
    residual = torch.sqrt(res_re.pow(2) + res_im.pow(2) + 1.0e-12)
    return (residual * mask).sum() / mask.sum().clamp_min(1.0)


def te_curl_consistency_loss(
    field: torch.Tensor,
    images: torch.Tensor,
    layer_mask: torch.Tensor,
    grid_dl_m: Optional[torch.Tensor] = None,
    grid_dx_m: Optional[torch.Tensor] = None,
    label_reference_freq_hz: Optional[torch.Tensor] = None,
    default_ref_freq_hz: float = 1.0e10,
    metal_threshold: float = 0.5,
    curl_sign: str = "plus",
) -> torch.Tensor:
    # TEz proxy: dEz/dx +/- j*omega*mu0*Hy = 0. Hx is not available in the
    # current four-channel field representation, so this is a one-component
    # Maxwell curl consistency term rather than a full vector curl residual.
    if field.shape[-1] < 2:
        return field.new_tensor(0.0)

    interior = _layer_image_mask(
        images,
        layer_mask,
        metal_threshold=metal_threshold,
        require_nonmetal=True,
        exclude_ports=True,
        exclude_sources=True,
    )
    edge_mask = interior[:, :, :, 1:] * interior[:, :, :, :-1]
    if float(edge_mask.sum().detach().item()) < 1.0:
        return field.new_tensor(0.0)

    d_ez_re = field[:, :, 0, :, 1:] - field[:, :, 0, :, :-1]
    d_ez_im = field[:, :, 1, :, 1:] - field[:, :, 1, :, :-1]
    hy_re = 0.5 * (field[:, :, 2, :, 1:] + field[:, :, 2, :, :-1])
    hy_im = 0.5 * (field[:, :, 3, :, 1:] + field[:, :, 3, :, :-1])

    freq_hz = _reference_frequency_hz(field, label_reference_freq_hz, default_ref_freq_hz)
    dx_m = _grid_spacing_m(field, grid_dx_m, default_dl_m=1.0e-4)
    if grid_dx_m is None:
        dx_m = _grid_spacing_m(field, grid_dl_m, default_dl_m=1.0e-4)

    mu0 = 4.0e-7 * math.pi
    alpha = (2.0 * math.pi * freq_hz * mu0 * dx_m).view(-1, 1, 1, 1)
    if str(curl_sign).strip().lower() == "minus":
        res_re = d_ez_re + alpha * hy_im
        res_im = d_ez_im - alpha * hy_re
    else:
        res_re = d_ez_re - alpha * hy_im
        res_im = d_ez_im + alpha * hy_re
    residual = torch.sqrt(res_re.pow(2) + res_im.pow(2) + 1.0e-12)
    return (residual * edge_mask).sum() / edge_mask.sum().clamp_min(1.0)


def smoothness_loss(field: torch.Tensor, layer_mask: torch.Tensor) -> torch.Tensor:
    # field: (B, L, C, H, W)
    valid = layer_mask[:, :, None, None, None].float().expand_as(field)
    dx = (field[:, :, :, 1:, :] - field[:, :, :, :-1, :]).abs()
    dy = (field[:, :, :, :, 1:] - field[:, :, :, :, :-1]).abs()
    dz = (field[:, 1:, :, :, :] - field[:, :-1, :, :, :]).abs()
    vx = valid[:, :, :, 1:, :] * valid[:, :, :, :-1, :]
    vy = valid[:, :, :, :, 1:] * valid[:, :, :, :, :-1]
    vz = valid[:, 1:, :, :, :] * valid[:, :-1, :, :, :]
    loss_x = (dx * vx).sum() / vx.sum().clamp_min(1.0)
    loss_y = (dy * vy).sum() / vy.sum().clamp_min(1.0)
    loss_z = (dz * vz).sum() / vz.sum().clamp_min(1.0)
    return loss_x + loss_y + loss_z
