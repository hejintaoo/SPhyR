"""Core SPhyR model components.

This module extracts the architecture used in the manuscript from the full
research training pipeline. The complete training script is included under
``scripts/train_2d3d_hybrid.py`` for exact experiment reproduction.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

def make_grid(batch: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ys = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype)
    xs = torch.linspace(0.0, 1.0, steps=width, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1)  # (H, W, 2)
    return grid.unsqueeze(0).expand(batch, -1, -1, -1)


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def compl_mul2d(input_ft: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        if input_ft.dtype != weights.dtype:
            input_ft = input_ft.to(weights.dtype)
        return torch.einsum("bixy,ioxy->boxy", input_ft, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, h, w = x.shape
        # Keep FFT in fp32/cfloat for numerical stability and CUDA dtype support.
        x_ft = torch.fft.rfft2(x.float())
        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            h,
            w // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        m1 = min(self.modes1, h)
        m2 = min(self.modes2, w // 2 + 1)
        out_ft[:, :, :m1, :m2] = self.compl_mul2d(x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self.compl_mul2d(x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(h, w))


class LayerPriorFNO(nn.Module):
    """
    2D local field operator.
    Image input channels: [geometry, port, excitation].
    Conditioning vector carries local frequency/material/family context (or board-layer scalars).
    Output channels: [Ez_re, Ez_im, Hy_re, Hy_im]-style local field map.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 4,
        width: int = 48,
        modes1: int = 16,
        modes2: int = 16,
        token_dim: int = 96,
        cond_dim: int = 7,
        output_activation: str = "identity",
    ):
        super().__init__()
        self.width = width
        self.cond_dim = max(0, int(cond_dim))
        activation = str(output_activation).strip().lower()
        if activation in {"", "none", "identity", "linear"}:
            activation = "identity"
        if activation not in {"identity", "tanh"}:
            raise ValueError(f"Unsupported LayerPriorFNO output activation: {output_activation}")
        self.output_activation = activation
        self.fc0 = nn.Linear(in_channels + 2, width)
        self.cond_proj = nn.Sequential(
            nn.Linear(self.cond_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
        ) if self.cond_dim > 0 else None
        self.conv0 = SpectralConv2d(width, width, modes1, modes2)
        self.conv1 = SpectralConv2d(width, width, modes1, modes2)
        self.conv2 = SpectralConv2d(width, width, modes1, modes2)
        self.conv3 = SpectralConv2d(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, kernel_size=1)
        self.w1 = nn.Conv2d(width, width, kernel_size=1)
        self.w2 = nn.Conv2d(width, width, kernel_size=1)
        self.w3 = nn.Conv2d(width, width, kernel_size=1)
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_channels)
        self.token_head = nn.Sequential(
            nn.Linear(width, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )

    def _normalize_cond(self, cond: Optional[torch.Tensor], batch: int, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.cond_proj is None:
            return None
        if cond is None:
            return torch.zeros(batch, self.cond_dim, device=device, dtype=dtype)
        cond = cond.to(device=device, dtype=dtype)
        if cond.ndim == 1:
            cond = cond.unsqueeze(0)
        if cond.shape[-1] < self.cond_dim:
            pad = cond.new_zeros(cond.shape[0], self.cond_dim - cond.shape[-1])
            cond = torch.cat([cond, pad], dim=-1)
        elif cond.shape[-1] > self.cond_dim:
            cond = cond[:, : self.cond_dim]
        return cond

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, H, W)
        b, _, h, w = x.shape
        grid = make_grid(b, h, w, x.device, x.dtype)
        x = x.permute(0, 2, 3, 1)
        x = torch.cat([x, grid], dim=-1)
        x = self.fc0(x).permute(0, 3, 1, 2)

        cond_vec = self._normalize_cond(cond, b, x.device, x.dtype)
        if cond_vec is not None:
            cond_bias = self.cond_proj(cond_vec).unsqueeze(-1).unsqueeze(-1)
            x = x + cond_bias

        x = F.gelu(self.conv0(x) + self.w0(x))
        x = F.gelu(self.conv1(x) + self.w1(x))
        x = F.gelu(self.conv2(x) + self.w2(x))
        x = F.gelu(self.conv3(x) + self.w3(x))

        token = self.token_head(x.mean(dim=(-2, -1)))

        y = x.permute(0, 2, 3, 1)
        y = F.gelu(self.fc1(y))
        y = self.fc2(y)
        if self.output_activation == "tanh":
            y = torch.tanh(y)
        y = y.permute(0, 3, 1, 2)
        return y, token


class TwoDThreeDInverseModel(nn.Module):
    """
    2D FNO -> layer tokens -> 3D cross-layer Transformer -> field volume.
    S-parameters can condition the field branch; predicting S is optional.
    """

    def __init__(
        self,
        max_target_dim: int,
        max_layers: int,
        token_dim: int = 96,
        transformer_heads: int = 4,
        transformer_layers: int = 4,
        hidden_dim: int = 256,
        freq_embed_dim: int = 64,
        prior_width: int = 48,
        prior_modes: int = 16,
        prior_cond_dim: int = 7,
        prior_output_activation: str = "identity",
        dropout: float = 0.1,
        layer_chunk_size: int = 32,
        prior_token_scale: float = 1.0,
        prior_refine_scale: float = 1.0,
        prior_field_scale: float = 1.0,
        field_gain_head: bool = True,
        field_gain_normalize_shape: bool = False,
        field_gain_min: float = 1.0e-4,
        field_gain_max: float = 10.0,
        field_gain_init: float = 0.1,
        field_gain_shape_rms_floor: float = 0.05,
        stage2_boundary_mode: str = "implicit",
        stage2_boundary_default_ref_freq_hz: float = 1.0e10,
        stage2_freq_propagation: bool = False,
        stage2_complex_calibration: bool = False,
        stage2_local_complex_calibration: bool = False,
        stage2_local_calibration_resolution: int = 16,
        stage2_vi_boundary: bool = False,
        stage2_vi_residual_scale: float = 0.25,
        stage2_port_reference_impedance_ohm: float = 50.0,
        stage2_spatial_field_refine: bool = False,
        stage2_spatial_cross_attention: bool = False,
        stage2_spatial_refine_resolution: int = 16,
        stage2_spatial_refine_dim: int = 64,
        stage2_spatial_refine_heads: int = 4,
        stage2_geometry_residual: bool = False,
        stage2_geometry_residual_token_dim: int = 16,
        stage2_geometry_residual_scale: float = 1.0,
        stage2_pec_projection: bool = False,
        pec_projection_erode_px: int = 1,
        pec_projection_dilate_px: int = 0,
        pec_projection_apply_e: bool = True,
        pec_projection_surface_e: bool = True,
        pec_projection_apply_h_core: bool = True,
        predict_s: bool = False,
    ):
        super().__init__()
        self.max_target_dim = max_target_dim
        self.predict_s = bool(predict_s)
        self.token_dim = token_dim
        self.layer_chunk_size = max(0, int(layer_chunk_size))
        self.prior_cond_dim = max(0, int(prior_cond_dim))
        self.prior_token_scale = max(0.0, float(prior_token_scale))
        self.prior_refine_scale = max(0.0, float(prior_refine_scale))
        self.prior_field_scale = max(0.0, float(prior_field_scale))
        self.field_gain_head_enabled = bool(field_gain_head)
        self.field_gain_normalize_shape = bool(field_gain_normalize_shape)
        self.field_gain_min = min(1.0, max(1.0e-8, float(field_gain_min)))
        self.field_gain_max = max(1.0, self.field_gain_min, float(field_gain_max))
        self.field_gain_init = min(self.field_gain_max, max(self.field_gain_min, float(field_gain_init)))
        self.field_gain_shape_rms_floor = max(1.0e-8, float(field_gain_shape_rms_floor))
        self.stage2_boundary_default_ref_freq_hz = max(1.0, float(stage2_boundary_default_ref_freq_hz))
        self.stage2_freq_propagation = bool(stage2_freq_propagation)
        self.stage2_complex_calibration = bool(stage2_complex_calibration or stage2_local_complex_calibration)
        self.stage2_local_complex_calibration = bool(stage2_local_complex_calibration)
        self.stage2_local_calibration_resolution = max(4, int(stage2_local_calibration_resolution))
        self.stage2_vi_boundary = bool(stage2_vi_boundary)
        self.stage2_vi_residual_scale = max(0.0, float(stage2_vi_residual_scale))
        self.stage2_port_reference_impedance_ohm = max(1.0e-6, float(stage2_port_reference_impedance_ohm))
        self.stage2_spatial_field_refine = bool(stage2_spatial_field_refine)
        self.stage2_spatial_cross_attention = bool(stage2_spatial_cross_attention)
        self.stage2_spatial_refine_resolution = max(4, int(stage2_spatial_refine_resolution))
        self.stage2_spatial_refine_dim = max(16, int(stage2_spatial_refine_dim))
        self.stage2_spatial_refine_heads = max(1, int(stage2_spatial_refine_heads))
        if self.stage2_spatial_refine_dim % self.stage2_spatial_refine_heads != 0:
            raise ValueError("stage2_spatial_refine_dim must be divisible by stage2_spatial_refine_heads")
        self.stage2_geometry_residual = bool(stage2_geometry_residual)
        self.stage2_geometry_residual_token_dim = max(4, int(stage2_geometry_residual_token_dim))
        self.stage2_geometry_residual_scale = max(0.0, float(stage2_geometry_residual_scale))
        self.stage2_pec_projection = bool(stage2_pec_projection)
        self.pec_projection_erode_px = max(0, int(pec_projection_erode_px))
        self.pec_projection_dilate_px = max(0, int(pec_projection_dilate_px))
        self.pec_projection_apply_e = bool(pec_projection_apply_e)
        self.pec_projection_surface_e = bool(pec_projection_surface_e)
        self.pec_projection_apply_h_core = bool(pec_projection_apply_h_core)
        boundary_mode = str(stage2_boundary_mode).strip().lower()
        if boundary_mode not in {"implicit", "explicit", "portwave", "hybrid"}:
            raise ValueError(f"Unsupported stage2_boundary_mode: {stage2_boundary_mode}")
        self.stage2_boundary_mode = boundary_mode
        self.prior_fno = LayerPriorFNO(
            in_channels=3,
            out_channels=4,
            width=prior_width,
            modes1=prior_modes,
            modes2=prior_modes,
            token_dim=token_dim,
            cond_dim=self.prior_cond_dim,
            output_activation=prior_output_activation,
        )
        self.scalar_embed = nn.Sequential(
            nn.Linear(7, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )
        self.pos_embed = nn.Embedding(max_layers, token_dim)
        self.token_norm = nn.LayerNorm(token_dim)
        enc = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=transformer_heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.cross_layer_transformer = nn.TransformerEncoder(
            enc,
            num_layers=transformer_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(token_dim)

        self.refine_net = nn.Sequential(
            nn.Conv2d(4 + token_dim, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 4, kernel_size=3, padding=1),
        )

        board_in = token_dim + 4
        self.port_summary_proj = nn.Sequential(
            nn.Linear(12, 32),
            nn.GELU(),
            nn.Linear(32, 4),
        )
        self.explicit_boundary_proj = nn.Sequential(
            nn.Linear(12, 32),
            nn.GELU(),
            nn.Linear(32, 4),
        )
        self.vi_boundary_proj = nn.Sequential(
            nn.Linear(15, 48),
            nn.GELU(),
            nn.Linear(48, 4),
        )
        nn.init.zeros_(self.vi_boundary_proj[-1].weight)
        nn.init.zeros_(self.vi_boundary_proj[-1].bias)
        self.vi_boundary_gate_proj = nn.Sequential(
            nn.Linear(15, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.vi_boundary_gate_proj[-1].weight)
        nn.init.constant_(self.vi_boundary_gate_proj[-1].bias, -2.0)
        self.board_proj = nn.Sequential(
            nn.Linear(board_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.source_context_proj = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.load_context_proj = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.summary_context_proj = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.propagation_cell_fwd = nn.GRUCell(hidden_dim, hidden_dim)
        self.propagation_cell_bwd = nn.GRUCell(hidden_dim, hidden_dim)
        self.propagation_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.propagation_token_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, token_dim),
        )
        self.propagation_token_norm = nn.LayerNorm(token_dim)
        self.field_propagation_refine = nn.Sequential(
            nn.Conv2d(4 + token_dim, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 4, kernel_size=3, padding=1),
        )
        self.boundary_field_adapter = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(32, 4, kernel_size=1),
        )
        nn.init.zeros_(self.boundary_field_adapter[-1].weight)
        nn.init.zeros_(self.boundary_field_adapter[-1].bias)
        self.field_calibration_head = nn.Sequential(
            nn.Linear(hidden_dim + token_dim + 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 8),
        )
        nn.init.zeros_(self.field_calibration_head[-1].weight)
        nn.init.zeros_(self.field_calibration_head[-1].bias)
        self.field_gain_head_module = nn.Sequential(
            nn.Linear(hidden_dim + token_dim + 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.field_gain_head_module[-1].weight)
        nn.init.constant_(self.field_gain_head_module[-1].bias, math.log(self.field_gain_init))
        self.field_local_calibration_head = nn.Sequential(
            nn.Conv2d(token_dim + 8, 96, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(96, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 8, kernel_size=1),
        )
        nn.init.zeros_(self.field_local_calibration_head[-1].weight)
        nn.init.zeros_(self.field_local_calibration_head[-1].bias)
        spatial_in_ch = 4 + 4 + 3 + 2
        self.field_spatial_condition_proj = nn.Sequential(
            nn.Linear(hidden_dim + token_dim + 4, self.stage2_spatial_refine_dim),
            nn.GELU(),
            nn.Linear(self.stage2_spatial_refine_dim, self.stage2_spatial_refine_dim),
        )
        self.field_spatial_encoder = nn.Sequential(
            nn.Conv2d(spatial_in_ch, self.stage2_spatial_refine_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.stage2_spatial_refine_dim, self.stage2_spatial_refine_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.field_spatial_conv = nn.Sequential(
            nn.Conv2d(
                self.stage2_spatial_refine_dim,
                self.stage2_spatial_refine_dim,
                kernel_size=3,
                padding=1,
                groups=self.stage2_spatial_refine_dim,
            ),
            nn.GELU(),
            nn.Conv2d(self.stage2_spatial_refine_dim, self.stage2_spatial_refine_dim, kernel_size=1),
            nn.GELU(),
        )
        self.field_spatial_attn = nn.MultiheadAttention(
            embed_dim=self.stage2_spatial_refine_dim,
            num_heads=self.stage2_spatial_refine_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.field_spatial_norm1 = nn.LayerNorm(self.stage2_spatial_refine_dim)
        self.field_spatial_context_token_proj = nn.Sequential(
            nn.Linear(4 + 3 + 2, self.stage2_spatial_refine_dim),
            nn.GELU(),
            nn.Linear(self.stage2_spatial_refine_dim, self.stage2_spatial_refine_dim),
        )
        self.field_spatial_global_token_proj = nn.Sequential(
            nn.Linear(hidden_dim + token_dim + 4, self.stage2_spatial_refine_dim),
            nn.GELU(),
            nn.Linear(self.stage2_spatial_refine_dim, self.stage2_spatial_refine_dim),
        )
        self.field_spatial_cross_attn = nn.MultiheadAttention(
            embed_dim=self.stage2_spatial_refine_dim,
            num_heads=self.stage2_spatial_refine_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.field_spatial_cross_norm = nn.LayerNorm(self.stage2_spatial_refine_dim)
        self.field_spatial_cross_gate = nn.Sequential(
            nn.Linear(hidden_dim + token_dim + 4, self.stage2_spatial_refine_dim),
            nn.GELU(),
            nn.Linear(self.stage2_spatial_refine_dim, 1),
        )
        nn.init.zeros_(self.field_spatial_cross_gate[-1].weight)
        nn.init.constant_(self.field_spatial_cross_gate[-1].bias, -4.0)
        self.field_spatial_ffn = nn.Sequential(
            nn.Linear(self.stage2_spatial_refine_dim, self.stage2_spatial_refine_dim * 4),
            nn.GELU(),
            nn.Linear(self.stage2_spatial_refine_dim * 4, self.stage2_spatial_refine_dim),
        )
        self.field_spatial_norm2 = nn.LayerNorm(self.stage2_spatial_refine_dim)
        self.field_spatial_gate = nn.Sequential(
            nn.Linear(hidden_dim + token_dim + 4, self.stage2_spatial_refine_dim),
            nn.GELU(),
            nn.Linear(self.stage2_spatial_refine_dim, 1),
        )
        nn.init.zeros_(self.field_spatial_gate[-1].weight)
        nn.init.constant_(self.field_spatial_gate[-1].bias, -2.0)
        self.field_spatial_out = nn.Sequential(
            nn.Conv2d(self.stage2_spatial_refine_dim, self.stage2_spatial_refine_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.stage2_spatial_refine_dim, 4, kernel_size=1),
        )
        nn.init.zeros_(self.field_spatial_out[-1].weight)
        nn.init.zeros_(self.field_spatial_out[-1].bias)
        if self.stage2_geometry_residual:
            self.field_geometry_token_proj = nn.Sequential(
                nn.Linear(token_dim, self.stage2_geometry_residual_token_dim),
                nn.GELU(),
                nn.Linear(self.stage2_geometry_residual_token_dim, self.stage2_geometry_residual_token_dim),
            )
            geometry_residual_in_ch = 4 + 3 + 4 + 2 + self.stage2_geometry_residual_token_dim
            self.field_geometry_residual_refine = nn.Sequential(
                nn.Conv2d(geometry_residual_in_ch, 64, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(64, 4, kernel_size=1),
            )
            nn.init.zeros_(self.field_geometry_residual_refine[-1].weight)
            nn.init.zeros_(self.field_geometry_residual_refine[-1].bias)
        else:
            self.field_geometry_token_proj = None
            self.field_geometry_residual_refine = None
        self.hybrid_field_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.zeros_(self.hybrid_field_gate.weight)
        nn.init.constant_(self.hybrid_field_gate.bias, -1.0)
        if self.predict_s:
            self.hybrid_s_gate = nn.Linear(hidden_dim * 2, hidden_dim)
            nn.init.zeros_(self.hybrid_s_gate.weight)
            nn.init.constant_(self.hybrid_s_gate.bias, 1.0)
        else:
            self.hybrid_s_gate = None
        self.freq_embed = nn.Sequential(
            nn.Linear(1, freq_embed_dim),
            nn.GELU(),
            nn.Linear(freq_embed_dim, freq_embed_dim),
        )
        self.ref_freq_context_proj = nn.Sequential(
            nn.Linear(freq_embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.ref_freq_token_proj = nn.Sequential(
            nn.Linear(freq_embed_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )
        if self.predict_s:
            self.layer_readout_gate = nn.Sequential(
                nn.Linear(hidden_dim + freq_embed_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
            self.board_context_proj = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            self.s_decoder = nn.Sequential(
                nn.Linear(hidden_dim + freq_embed_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, max_target_dim),
            )
        else:
            self.layer_readout_gate = None
            self.board_context_proj = None
            self.s_decoder = None

    @staticmethod
    def _build_layer_port_gate(
        port: torch.Tensor,
        per_port_masks: Optional[torch.Tensor],
        per_port_valid_mask: Optional[torch.Tensor],
        per_port_layer_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if per_port_masks is None or per_port_masks.ndim != 4:
            return None
        b, l, _, _ = port.shape
        p = int(per_port_masks.shape[1])
        if p <= 0:
            return port.new_zeros((b, l, 0))
        gate = None
        if (
            per_port_layer_mask is not None
            and torch.is_tensor(per_port_layer_mask)
            and per_port_layer_mask.ndim == 3
            and int(per_port_layer_mask.shape[0]) == b
        ):
            usable_p = min(p, int(per_port_layer_mask.shape[1]))
            usable_l = min(l, int(per_port_layer_mask.shape[2]))
            gate = port.new_zeros((b, l, p))
            if usable_p > 0 and usable_l > 0:
                gate[:, :usable_l, :usable_p] = per_port_layer_mask[:, :usable_p, :usable_l].to(
                    device=port.device,
                    dtype=port.dtype,
                ).transpose(1, 2)
        if gate is None:
            port_masks = per_port_masks.to(device=port.device, dtype=port.dtype)
            layer_port_masks = port_masks.unsqueeze(1) * (port > 0.5).to(dtype=port.dtype).unsqueeze(2)
            gate = (layer_port_masks.sum(dim=(-1, -2)) > 0.5).to(dtype=port.dtype)
        if per_port_valid_mask is not None and torch.is_tensor(per_port_valid_mask) and per_port_valid_mask.ndim == 2:
            usable_p = min(p, int(per_port_valid_mask.shape[1]))
            valid = port.new_zeros((b, p))
            if usable_p > 0:
                valid[:, :usable_p] = per_port_valid_mask[:, :usable_p].to(device=port.device, dtype=port.dtype)
            gate = gate * valid.unsqueeze(1)
        return gate

    def _build_port_summary(
        self,
        field_pred: torch.Tensor,
        port: torch.Tensor,
        per_port_masks: Optional[torch.Tensor],
        per_port_valid_mask: Optional[torch.Tensor],
        per_port_source_flags: Optional[torch.Tensor],
        per_port_layer_mask: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        b, l, _, _, _ = field_pred.shape
        layer_port_gate = self._build_layer_port_gate(
            port=port,
            per_port_masks=per_port_masks,
            per_port_valid_mask=per_port_valid_mask,
            per_port_layer_mask=per_port_layer_mask,
        )
        if layer_port_gate is not None and per_port_masks is not None and per_port_masks.ndim == 4:
            layered_port_mask = (
                per_port_masks.to(device=field_pred.device, dtype=field_pred.dtype).unsqueeze(1)
                * layer_port_gate.to(device=field_pred.device, dtype=field_pred.dtype).unsqueeze(-1).unsqueeze(-1)
            ).sum(dim=2).clamp(0.0, 1.0)
            boundary_mask = (layered_port_mask > 0.5).float().unsqueeze(2)  # (B, L, 1, H, W)
        else:
            boundary_mask = (port > 0.5).float().unsqueeze(2)  # (B, L, 1, H, W)
        boundary_sum = boundary_mask.sum(dim=(-1, -2)).clamp_min(1.0)  # (B, L, 1)
        coarse_boundary_field = (field_pred * boundary_mask).sum(dim=(-1, -2)) / boundary_sum  # (B, L, 4)

        per_port_field = field_pred.new_zeros((b, l, 0, 4))
        per_port_layer_valid = field_pred.new_zeros((b, l, 0))
        per_port_layer_area = field_pred.new_zeros((b, l, 0))
        if per_port_masks is None or per_port_valid_mask is None:
            return {
                "coarse_boundary_field": coarse_boundary_field,
                "per_port_field": per_port_field,
                "per_port_layer_valid": per_port_layer_valid,
                "per_port_layer_area": per_port_layer_area,
                "port_summary": coarse_boundary_field,
                "port_summary_all": coarse_boundary_field,
                "port_summary_source": coarse_boundary_field,
                "port_summary_load": coarse_boundary_field,
            }

        port_masks = per_port_masks.float()
        port_valid = per_port_valid_mask.float()
        if port_masks.ndim != 4 or port_valid.ndim != 2:
            return {
                "coarse_boundary_field": coarse_boundary_field,
                "per_port_field": per_port_field,
                "per_port_layer_valid": per_port_layer_valid,
                "per_port_layer_area": per_port_layer_area,
                "port_summary": coarse_boundary_field,
                "port_summary_all": coarse_boundary_field,
                "port_summary_source": coarse_boundary_field,
                "port_summary_load": coarse_boundary_field,
            }

        source_flags = None
        if per_port_source_flags is not None and per_port_source_flags.ndim == 2:
            source_flags = per_port_source_flags.float()
        else:
            source_flags = port_valid.new_zeros(port_valid.shape)

        if layer_port_gate is None:
            layer_port_gate = self._build_layer_port_gate(
                port=port,
                per_port_masks=per_port_masks,
                per_port_valid_mask=per_port_valid_mask,
                per_port_layer_mask=per_port_layer_mask,
            )
        if layer_port_gate is None:
            layer_port_gate = port_valid.new_zeros((b, l, int(port_masks.shape[1])))
        layer_port_masks = port_masks.unsqueeze(1) * layer_port_gate.unsqueeze(-1).unsqueeze(-1)  # (B, L, P, H, W)
        layer_port_area = layer_port_masks.sum(dim=(-1, -2))  # (B, L, P)
        per_port_layer_valid = ((layer_port_area > 0.5).float() * port_valid.unsqueeze(1)).to(dtype=field_pred.dtype)
        per_port_layer_area = layer_port_area * per_port_layer_valid
        port_area = layer_port_area.clamp_min(1.0)
        per_port_field = (
            field_pred.unsqueeze(2) * layer_port_masks.unsqueeze(3)
        ).sum(dim=(-1, -2)) / port_area.unsqueeze(-1)  # (B, L, P, 4)

        def _masked_port_mean(values: torch.Tensor, weights: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
            count = weights.sum(dim=2)  # (B, L)
            pooled = (values * weights.unsqueeze(-1)).sum(dim=2) / count.clamp_min(1.0).unsqueeze(-1)
            return torch.where((count > 0.5).unsqueeze(-1), pooled, fallback)

        all_weights = per_port_layer_valid
        source_weights = per_port_layer_valid * (source_flags > 0.5).float().unsqueeze(1)
        load_weights = per_port_layer_valid * (1.0 - (source_flags > 0.5).float()).unsqueeze(1)
        all_summary = _masked_port_mean(per_port_field, all_weights, coarse_boundary_field)
        source_summary = _masked_port_mean(per_port_field, source_weights, all_summary)
        load_summary = _masked_port_mean(per_port_field, load_weights, all_summary)

        summary_components = torch.cat([all_summary, source_summary, load_summary], dim=-1)
        projected_summary = self.port_summary_proj(summary_components)
        any_valid = per_port_layer_valid.sum(dim=2) > 0.5
        port_summary = torch.where(any_valid[:, :, None], projected_summary, coarse_boundary_field)

        return {
            "coarse_boundary_field": coarse_boundary_field,
            "per_port_field": per_port_field,
            "per_port_layer_valid": per_port_layer_valid,
            "per_port_layer_area": per_port_layer_area,
            "port_summary": port_summary,
            "port_summary_all": all_summary,
            "port_summary_source": source_summary,
            "port_summary_load": load_summary,
        }

    @staticmethod
    def _summarize_spatial_mask(mask: torch.Tensor, excitation: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = mask.float()
        if excitation is None:
            excitation = mask
        else:
            excitation = excitation.float()
        _, _, h, w = mask.shape
        mass = mask.sum(dim=(-1, -2))
        norm = mass.clamp_min(1.0)
        ys = torch.linspace(0.0, 1.0, steps=h, device=mask.device, dtype=mask.dtype).view(1, 1, h, 1)
        xs = torch.linspace(0.0, 1.0, steps=w, device=mask.device, dtype=mask.dtype).view(1, 1, 1, w)
        cx = (mask * xs).sum(dim=(-1, -2)) / norm
        cy = (mask * ys).sum(dim=(-1, -2)) / norm
        area = mass / float(h * w)
        overlap = (mask * excitation).sum(dim=(-1, -2)) / norm
        stats = torch.stack([area, cx, cy, overlap], dim=-1)
        return torch.where((mass > 0.5).unsqueeze(-1), stats, torch.zeros_like(stats))

    def _build_explicit_boundary_condition(
        self,
        port: torch.Tensor,
        excitation: torch.Tensor,
        per_port_masks: Optional[torch.Tensor],
        per_port_valid_mask: Optional[torch.Tensor],
        per_port_source_flags: Optional[torch.Tensor],
        per_port_layer_mask: Optional[torch.Tensor],
        layer_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        layer_port_gate = self._build_layer_port_gate(
            port=port,
            per_port_masks=per_port_masks,
            per_port_valid_mask=per_port_valid_mask,
            per_port_layer_mask=per_port_layer_mask,
        )
        if layer_port_gate is not None and per_port_masks is not None and per_port_masks.ndim == 4:
            boundary_mask = (
                per_port_masks.to(device=port.device, dtype=port.dtype).unsqueeze(1)
                * layer_port_gate.to(device=port.device, dtype=port.dtype).unsqueeze(-1).unsqueeze(-1)
            ).sum(dim=2).clamp(0.0, 1.0)
        else:
            boundary_mask = (port > 0.5).float()
        explicit_excitation = excitation.float().clamp(0.0, 1.0) * boundary_mask
        source_mask = explicit_excitation.clone()
        load_mask = torch.clamp(boundary_mask - source_mask, min=0.0)

        if (
            per_port_masks is not None
            and per_port_valid_mask is not None
            and per_port_masks.ndim == 4
            and per_port_valid_mask.ndim == 2
        ):
            port_masks = per_port_masks.float()
            port_valid = per_port_valid_mask.float()
            if per_port_source_flags is not None and per_port_source_flags.ndim == 2:
                source_flags = (per_port_source_flags > 0.5).float()
            else:
                source_flags = port_valid.new_zeros(port_valid.shape)

            if layer_port_gate is None:
                layer_port_gate = self._build_layer_port_gate(
                    port=port,
                    per_port_masks=per_port_masks,
                    per_port_valid_mask=per_port_valid_mask,
                    per_port_layer_mask=per_port_layer_mask,
                )
            if layer_port_gate is None:
                layer_port_gate = port_valid.new_zeros((port.shape[0], port.shape[1], int(port_masks.shape[1])))
            fallback_source = (
                port_masks.unsqueeze(1)
                * layer_port_gate.unsqueeze(-1).unsqueeze(-1)
                * source_flags.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            ).sum(dim=2).clamp(0.0, 1.0)
            fallback_load = (
                port_masks.unsqueeze(1)
                * layer_port_gate.unsqueeze(-1).unsqueeze(-1)
                * (1.0 - source_flags).unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            ).sum(dim=2).clamp(0.0, 1.0)

            has_explicit_source = source_mask.sum(dim=(-1, -2), keepdim=True) > 0.5
            source_mask = torch.where(has_explicit_source, source_mask, fallback_source)
            residual_load = torch.clamp(boundary_mask - source_mask, min=0.0)
            has_declared_load = fallback_load.sum(dim=(-1, -2), keepdim=True) > 0.5
            load_mask = torch.where(has_declared_load, fallback_load, residual_load)

        load_mask = torch.clamp(load_mask * (1.0 - source_mask), min=0.0, max=1.0)
        all_summary = self._summarize_spatial_mask(boundary_mask, explicit_excitation)
        source_summary = self._summarize_spatial_mask(source_mask, explicit_excitation)
        load_summary = self._summarize_spatial_mask(load_mask, explicit_excitation)
        summary_components = torch.cat([all_summary, source_summary, load_summary], dim=-1)
        boundary_field = self.explicit_boundary_proj(summary_components)
        valid = layer_mask.unsqueeze(-1).float()
        return {
            "boundary_field": boundary_field * valid,
            "summary_all": all_summary * valid,
            "summary_source": source_summary * valid,
            "summary_load": load_summary * valid,
            "source_mask": source_mask * layer_mask.unsqueeze(-1).unsqueeze(-1).float(),
            "load_mask": load_mask * layer_mask.unsqueeze(-1).unsqueeze(-1).float(),
        }

    @staticmethod
    def _masked_channel_mean_from_map(field_map: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.float()
        mass = mask.sum(dim=(-1, -2))
        pooled = (field_map * mask.unsqueeze(2)).sum(dim=(-1, -2)) / mass.unsqueeze(-1).clamp_min(1.0)
        return torch.where((mass > 0.5).unsqueeze(-1), pooled, torch.zeros_like(pooled))

    @staticmethod
    def _decode_port_direction_codes(direction_codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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

    def _build_vi_port_coefficients(
        self,
        a_wave: torch.Tensor,
        b_wave: torch.Tensor,
        valid_ports: torch.Tensor,
        source_active: torch.Tensor,
        load_active: torch.Tensor,
        excitation_active: torch.Tensor,
        direction_codes: Optional[torch.Tensor],
        xy_px: Optional[torch.Tensor],
        image_hw: Tuple[int, int],
        return_meta: bool = False,
    ) -> torch.Tensor:
        squeeze_freq = False
        if a_wave.ndim == 1:
            a_wave = a_wave.unsqueeze(0)
            b_wave = b_wave.unsqueeze(0)
            squeeze_freq = True
        if source_active.ndim == 1:
            source_active = source_active.unsqueeze(0)
        if load_active.ndim == 1:
            load_active = load_active.unsqueeze(0)
        if excitation_active.ndim == 1:
            excitation_active = excitation_active.unsqueeze(0)
        if source_active.shape != a_wave.real.shape:
            source_active = source_active.expand_as(a_wave.real)
        if load_active.shape != a_wave.real.shape:
            load_active = load_active.expand_as(a_wave.real)
        if excitation_active.shape != a_wave.real.shape:
            excitation_active = excitation_active.expand_as(a_wave.real)

        z0_sqrt = math.sqrt(float(self.stage2_port_reference_impedance_ohm))
        v_wave = z0_sqrt * (a_wave + b_wave)
        i_wave = (a_wave - b_wave) / z0_sqrt
        norm = torch.cat([torch.abs(v_wave), torch.abs(i_wave)], dim=-1).amax(dim=-1, keepdim=True).clamp_min(1.0)
        a_norm = a_wave / norm
        b_norm = b_wave / norm
        v_norm = v_wave / norm
        i_norm = i_wave / norm

        n = int(a_wave.shape[-1])
        if direction_codes is None or direction_codes.numel() < n:
            direction_codes = torch.zeros((n,), dtype=torch.long, device=a_wave.device)
        else:
            direction_codes = direction_codes[:n].to(device=a_wave.device)
        polarity_sign, flow_sign = self._decode_port_direction_codes(direction_codes)

        if xy_px is None or xy_px.ndim != 2 or int(xy_px.shape[0]) < n:
            x_norm = torch.zeros((n,), dtype=torch.float32, device=a_wave.device)
            y_norm = torch.zeros((n,), dtype=torch.float32, device=a_wave.device)
        else:
            xy_px = xy_px[:n].to(device=a_wave.device, dtype=torch.float32)
            valid_xy = (xy_px[:, 0] >= 0.0) & (xy_px[:, 1] >= 0.0)
            w_norm = float(max(image_hw[1] - 1, 1))
            h_norm = float(max(image_hw[0] - 1, 1))
            x_norm = torch.where(valid_xy, (xy_px[:, 0] / w_norm).clamp(0.0, 1.0), torch.zeros_like(xy_px[:, 0]))
            y_norm = torch.where(valid_xy, (xy_px[:, 1] / h_norm).clamp(0.0, 1.0), torch.zeros_like(xy_px[:, 1]))

        polarity = polarity_sign.view(1, n)
        flow = flow_sign.view(1, n)
        fixed_coeff = torch.stack(
            [
                polarity * v_norm.real,
                polarity * v_norm.imag,
                flow * i_norm.real,
                flow * i_norm.imag,
            ],
            dim=-1,
        )
        meta = torch.stack(
            [
                a_norm.real,
                a_norm.imag,
                b_norm.real,
                b_norm.imag,
                v_norm.real,
                v_norm.imag,
                i_norm.real,
                i_norm.imag,
                source_active.float(),
                load_active.float(),
                excitation_active.float(),
                x_norm.view(1, n).expand_as(a_norm.real),
                y_norm.view(1, n).expand_as(a_norm.real),
                polarity.expand_as(a_norm.real),
                flow.expand_as(a_norm.real),
            ],
            dim=-1,
        )
        residual = self.vi_boundary_proj(meta.reshape(-1, meta.shape[-1])).reshape_as(fixed_coeff)
        coeff = fixed_coeff + self.stage2_vi_residual_scale * residual
        coeff = coeff * valid_ports.float().view(1, n, 1)
        if return_meta:
            if squeeze_freq:
                return coeff.squeeze(0), meta.squeeze(0)
            return coeff, meta
        if squeeze_freq:
            return coeff.squeeze(0)
        return coeff

    @staticmethod
    def _build_legacy_port_coefficients(
        a_wave: torch.Tensor,
        b_wave: torch.Tensor,
        valid_ports: torch.Tensor,
    ) -> torch.Tensor:
        squeeze_freq = False
        if a_wave.ndim == 1:
            a_wave = a_wave.unsqueeze(0)
            b_wave = b_wave.unsqueeze(0)
            squeeze_freq = True
        e_like = a_wave + b_wave
        h_like = a_wave - b_wave
        norm = torch.cat([torch.abs(e_like), torch.abs(h_like)], dim=-1).amax(dim=-1, keepdim=True).clamp_min(1.0)
        e_like = e_like / norm
        h_like = h_like / norm
        coeff = torch.stack([e_like.real, e_like.imag, h_like.real, h_like.imag], dim=-1)
        coeff = coeff * valid_ports.float().view(1, -1, 1)
        if squeeze_freq:
            return coeff.squeeze(0)
        return coeff

    def _build_mixed_port_coefficients(
        self,
        a_wave: torch.Tensor,
        b_wave: torch.Tensor,
        valid_ports: torch.Tensor,
        source_active: torch.Tensor,
        load_active: torch.Tensor,
        excitation_active: torch.Tensor,
        direction_codes: Optional[torch.Tensor],
        xy_px: Optional[torch.Tensor],
        image_hw: Tuple[int, int],
    ) -> torch.Tensor:
        legacy_coeff = self._build_legacy_port_coefficients(a_wave=a_wave, b_wave=b_wave, valid_ports=valid_ports)
        if not self.stage2_vi_boundary:
            return legacy_coeff
        vi_coeff, vi_meta = self._build_vi_port_coefficients(
            a_wave=a_wave,
            b_wave=b_wave,
            valid_ports=valid_ports,
            source_active=source_active,
            load_active=load_active,
            excitation_active=excitation_active,
            direction_codes=direction_codes,
            xy_px=xy_px,
            image_hw=image_hw,
            return_meta=True,
        )
        gate = torch.sigmoid(self.vi_boundary_gate_proj(vi_meta.reshape(-1, vi_meta.shape[-1]))).reshape(*vi_meta.shape[:-1], 1)
        mixed = (1.0 - gate) * legacy_coeff + gate * vi_coeff
        return mixed * valid_ports.float().view(*((1,) * (mixed.ndim - 2)), -1, 1)

    def _build_portwave_boundary_condition(
        self,
        port: torch.Tensor,
        excitation: torch.Tensor,
        freqs: torch.Tensor,
        freq_mask: torch.Tensor,
        targets: Optional[torch.Tensor],
        num_ports: Optional[torch.Tensor],
        per_port_masks: Optional[torch.Tensor],
        per_port_valid_mask: Optional[torch.Tensor],
        per_port_source_flags: Optional[torch.Tensor],
        per_port_layer_mask: Optional[torch.Tensor],
        per_port_direction_codes: Optional[torch.Tensor],
        per_port_xy_px: Optional[torch.Tensor],
        label_excitation_ports: Optional[torch.Tensor],
        label_reference_freq_hz: Optional[torch.Tensor],
        layer_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if (
            targets is None
            or num_ports is None
            or per_port_masks is None
            or per_port_valid_mask is None
            or per_port_masks.ndim != 4
            or per_port_valid_mask.ndim != 2
        ):
            fallback = self._build_explicit_boundary_condition(
                port=port,
                excitation=excitation,
                per_port_masks=per_port_masks,
                per_port_valid_mask=per_port_valid_mask,
                per_port_source_flags=per_port_source_flags,
                per_port_layer_mask=per_port_layer_mask,
                layer_mask=layer_mask,
            )
            fallback_mask = torch.clamp(fallback["source_mask"] + fallback["load_mask"], min=0.0, max=1.0).unsqueeze(2)
            boundary_map = fallback["boundary_field"].unsqueeze(-1).unsqueeze(-1) * fallback_mask
            fallback["boundary_map"] = boundary_map
            return fallback

        b, l, h, w = port.shape
        max_p = int(per_port_masks.shape[1])
        boundary_map = port.new_zeros((b, l, 4, h, w))
        all_mask = port.new_zeros((b, l, h, w))
        source_mask = port.new_zeros((b, l, h, w))
        load_mask = port.new_zeros((b, l, h, w))

        default_ref_hz = float(self.stage2_boundary_default_ref_freq_hz)
        for i in range(b):
            n = int(num_ports[i].item()) if torch.is_tensor(num_ports) else max_p
            n = min(max(n, 0), max_p)
            if n <= 0:
                continue

            valid_ports = per_port_valid_mask[i, :n] > 0.5
            if int(valid_ports.sum().item()) < 1:
                valid_ports = torch.ones_like(valid_ports, dtype=torch.bool)

            a_real = port.new_zeros((n,))
            exc_idx = -1
            if torch.is_tensor(label_excitation_ports) and label_excitation_ports.ndim >= 1:
                exc_idx = int(label_excitation_ports[i].item()) - 1
            if 0 <= exc_idx < n and bool(valid_ports[exc_idx].item()):
                a_real[exc_idx] = 1.0
            else:
                if per_port_source_flags is not None and per_port_source_flags.ndim == 2:
                    src_ports = valid_ports & (per_port_source_flags[i, :n] > 0.5)
                else:
                    src_ports = valid_ports.clone()
                if int(src_ports.sum().item()) < 1:
                    src_ports = valid_ports.clone()
                src_count = max(int(src_ports.sum().item()), 1)
                a_real[src_ports] = 1.0 / float(src_count)

            valid_freq_idx = torch.where(freq_mask[i])[0]
            if valid_freq_idx.numel() < 1:
                continue

            ref_hz = default_ref_hz
            if torch.is_tensor(label_reference_freq_hz) and label_reference_freq_hz.ndim >= 1:
                ref_candidate = float(label_reference_freq_hz[i].item())
                if math.isfinite(ref_candidate) and ref_candidate > 1.0:
                    ref_hz = ref_candidate
            ref_pos = torch.argmin(torch.abs(freqs[i, valid_freq_idx] - ref_hz))
            freq_idx = int(valid_freq_idx[ref_pos].item())

            need = 2 * n * n
            if int(targets.shape[-1]) < need:
                continue
            flat = targets[i, freq_idx, :need]
            s_real = flat[0::2]
            s_imag = flat[1::2]
            s_mat = torch.complex(s_real, s_imag).reshape(n, n)

            a_wave = torch.complex(a_real, torch.zeros_like(a_real))
            b_wave = torch.matmul(s_mat, a_wave)
            src_active = (torch.abs(a_wave) > 1.0e-8) & valid_ports
            load_active = valid_ports & (~src_active)
            direction_codes_i = None
            if per_port_direction_codes is not None and per_port_direction_codes.ndim == 2:
                direction_codes_i = per_port_direction_codes[i, :n]
            xy_px_i = None
            if per_port_xy_px is not None and per_port_xy_px.ndim == 3:
                xy_px_i = per_port_xy_px[i, :n]
            wave_feat = self._build_mixed_port_coefficients(
                a_wave=a_wave,
                b_wave=b_wave,
                valid_ports=valid_ports,
                source_active=src_active,
                load_active=load_active,
                excitation_active=src_active,
                direction_codes=direction_codes_i,
                xy_px=xy_px_i,
                image_hw=(h, w),
            )

            layer_port_gate = self._build_layer_port_gate(
                port=port[i : i + 1],
                per_port_masks=per_port_masks[i : i + 1],
                per_port_valid_mask=per_port_valid_mask[i : i + 1],
                per_port_layer_mask=per_port_layer_mask[i : i + 1] if torch.is_tensor(per_port_layer_mask) else None,
            )
            if layer_port_gate is None:
                layer_gate = (port[i] > 0.5).float().unsqueeze(1).expand(-1, n, -1, -1)
                layer_gate_ports = (layer_gate.flatten(2).sum(dim=-1) > 0.5).float()
            else:
                layer_gate_ports = layer_port_gate[0, :, :n].to(device=port.device, dtype=port.dtype)
            port_gate = layer_gate_ports.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            port_masks_raw = per_port_masks[i, :n].float()
            port_area = port_masks_raw.sum(dim=(-1, -2)).clamp_min(1.0)
            # Constant-mode surrogate: phi_p(x,y)=mask_p/sqrt(area_p).
            # This is the strictest closed loop available without stored
            # port eigenmode fields e_p/h_p.
            port_masks_i = (port_masks_raw / torch.sqrt(port_area).view(n, 1, 1)).unsqueeze(0).unsqueeze(2)
            coeff = wave_feat.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            boundary_map[i] = (port_gate * port_masks_i * coeff).sum(dim=1)

            all_mask[i] = (
                port_masks_raw.unsqueeze(0)
                * layer_gate_ports.unsqueeze(-1).unsqueeze(-1)
                * valid_ports.float().view(1, n, 1, 1)
            ).sum(dim=1).clamp(0.0, 1.0)
            source_mask[i] = (
                port_masks_raw.unsqueeze(0)
                * layer_gate_ports.unsqueeze(-1).unsqueeze(-1)
                * src_active.float().view(1, n, 1, 1)
            ).sum(dim=1).clamp(0.0, 1.0)
            load_mask[i] = (
                port_masks_raw.unsqueeze(0)
                * layer_gate_ports.unsqueeze(-1).unsqueeze(-1)
                * load_active.float().view(1, n, 1, 1)
            ).sum(dim=1).clamp(0.0, 1.0)

        valid = layer_mask.unsqueeze(-1).unsqueeze(-1).float()
        valid_map = layer_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).float()
        boundary_map = boundary_map * valid_map
        all_mask = all_mask * valid
        source_mask = source_mask * valid
        load_mask = load_mask * valid

        all_summary = self._masked_channel_mean_from_map(boundary_map, all_mask)
        source_summary = self._masked_channel_mean_from_map(boundary_map, source_mask)
        load_summary = self._masked_channel_mean_from_map(boundary_map, load_mask)
        source_has = source_mask.sum(dim=(-1, -2)) > 0.5
        load_has = load_mask.sum(dim=(-1, -2)) > 0.5
        source_summary = torch.where(source_has.unsqueeze(-1), source_summary, all_summary)
        load_summary = torch.where(load_has.unsqueeze(-1), load_summary, all_summary)
        return {
            "boundary_field": all_summary,
            "boundary_map": boundary_map,
            "summary_all": all_summary,
            "summary_source": source_summary,
            "summary_load": load_summary,
            "source_mask": source_mask,
            "load_mask": load_mask,
        }

    @staticmethod
    def _masked_layer_mean(values: torch.Tensor, layer_mask: torch.Tensor) -> torch.Tensor:
        weights = layer_mask.unsqueeze(-1).float()
        return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def _build_portwave_frequency_features(
        self,
        port: torch.Tensor,
        freqs: torch.Tensor,
        freq_mask: torch.Tensor,
        s_condition: Optional[torch.Tensor],
        num_ports: Optional[torch.Tensor],
        per_port_masks: Optional[torch.Tensor],
        per_port_valid_mask: Optional[torch.Tensor],
        per_port_source_flags: Optional[torch.Tensor],
        per_port_layer_mask: Optional[torch.Tensor],
        per_port_direction_codes: Optional[torch.Tensor],
        per_port_xy_px: Optional[torch.Tensor],
        label_excitation_ports: Optional[torch.Tensor],
        layer_mask: torch.Tensor,
        fallback_boundary_field: torch.Tensor,
        fallback_summary_all: torch.Tensor,
        fallback_summary_source: torch.Tensor,
        fallback_summary_load: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, l, _, _ = port.shape
        f_len = int(freqs.shape[1])
        boundary_field_freq = fallback_boundary_field.unsqueeze(1).expand(-1, f_len, -1, -1).clone()
        summary_all_freq = fallback_summary_all.unsqueeze(1).expand(-1, f_len, -1).clone()
        summary_source_freq = fallback_summary_source.unsqueeze(1).expand(-1, f_len, -1).clone()
        summary_load_freq = fallback_summary_load.unsqueeze(1).expand(-1, f_len, -1).clone()

        if (
            s_condition is None
            or num_ports is None
            or per_port_masks is None
            or per_port_valid_mask is None
            or per_port_masks.ndim != 4
            or per_port_valid_mask.ndim != 2
        ):
            return {
                "boundary_field_freq": boundary_field_freq,
                "summary_all_freq": summary_all_freq,
                "summary_source_freq": summary_source_freq,
                "summary_load_freq": summary_load_freq,
            }

        max_p = int(per_port_masks.shape[1])
        for i in range(b):
            n = int(num_ports[i].item()) if torch.is_tensor(num_ports) else max_p
            n = min(max(n, 0), max_p)
            if n <= 0:
                continue
            valid_ports = per_port_valid_mask[i, :n] > 0.5
            if int(valid_ports.sum().item()) < 1:
                valid_ports = torch.ones_like(valid_ports, dtype=torch.bool)

            a_real = port.new_zeros((n,))
            exc_idx = -1
            if torch.is_tensor(label_excitation_ports) and label_excitation_ports.ndim >= 1:
                exc_idx = int(label_excitation_ports[i].item()) - 1
            if 0 <= exc_idx < n and bool(valid_ports[exc_idx].item()):
                a_real[exc_idx] = 1.0
            else:
                if per_port_source_flags is not None and per_port_source_flags.ndim == 2:
                    src_ports = valid_ports & (per_port_source_flags[i, :n] > 0.5)
                else:
                    src_ports = valid_ports.clone()
                if int(src_ports.sum().item()) < 1:
                    src_ports = valid_ports.clone()
                src_count = max(int(src_ports.sum().item()), 1)
                a_real[src_ports] = 1.0 / float(src_count)

            a_wave = torch.complex(a_real, torch.zeros_like(a_real))
            src_active = (torch.abs(a_wave) > 1.0e-8) & valid_ports
            load_active = valid_ports & (~src_active)

            layer_port_gate = self._build_layer_port_gate(
                port=port[i : i + 1],
                per_port_masks=per_port_masks[i : i + 1],
                per_port_valid_mask=per_port_valid_mask[i : i + 1],
                per_port_layer_mask=per_port_layer_mask[i : i + 1] if torch.is_tensor(per_port_layer_mask) else None,
            )
            if layer_port_gate is None:
                layer_gate_ports = ((port[i] > 0.5).float().flatten(1).sum(dim=-1) > 0.5).float().view(l, 1).expand(-1, n)
            else:
                layer_gate_ports = layer_port_gate[0, :, :n].to(device=port.device, dtype=port.dtype)
            port_masks_i = per_port_masks[i, :n].float()
            port_area = port_masks_i.sum(dim=(-1, -2)).clamp_min(1.0)
            port_phi_scale = torch.rsqrt(port_area)
            overlap = layer_gate_ports * port_area.unsqueeze(0)
            modal_overlap = overlap * port_phi_scale.unsqueeze(0)
            all_overlap = overlap * valid_ports.float().unsqueeze(0)
            src_overlap = overlap * src_active.float().unsqueeze(0)
            load_overlap = overlap * load_active.float().unsqueeze(0)
            all_modal_overlap = modal_overlap * valid_ports.float().unsqueeze(0)
            src_modal_overlap = modal_overlap * src_active.float().unsqueeze(0)
            load_modal_overlap = modal_overlap * load_active.float().unsqueeze(0)
            layer_valid = layer_mask[i].float().unsqueeze(-1)

            valid_freq_idx = torch.where(freq_mask[i])[0]
            if valid_freq_idx.numel() < 1:
                continue
            need = 2 * n * n
            if int(s_condition.shape[-1]) < need:
                continue
            flat = s_condition[i, valid_freq_idx, :need]
            s_real = flat[:, 0::2]
            s_imag = flat[:, 1::2]
            s_mat = torch.complex(s_real, s_imag).reshape(valid_freq_idx.numel(), n, n)
            b_wave = torch.matmul(s_mat, a_wave)
            direction_codes_i = None
            if per_port_direction_codes is not None and per_port_direction_codes.ndim == 2:
                direction_codes_i = per_port_direction_codes[i, :n]
            xy_px_i = None
            if per_port_xy_px is not None and per_port_xy_px.ndim == 3:
                xy_px_i = per_port_xy_px[i, :n]
            wave_feat = self._build_mixed_port_coefficients(
                a_wave=a_wave.unsqueeze(0).expand(valid_freq_idx.numel(), -1),
                b_wave=b_wave,
                valid_ports=valid_ports,
                source_active=src_active,
                load_active=load_active,
                excitation_active=src_active,
                direction_codes=direction_codes_i,
                xy_px=xy_px_i,
                image_hw=(int(port.shape[-2]), int(port.shape[-1])),
            )

            all_den = all_overlap.sum(dim=1, keepdim=True).clamp_min(1.0)
            src_den = src_overlap.sum(dim=1, keepdim=True).clamp_min(1.0)
            load_den = load_overlap.sum(dim=1, keepdim=True).clamp_min(1.0)
            all_layer = (
                all_modal_overlap.unsqueeze(0).unsqueeze(-1) * wave_feat.unsqueeze(1)
            ).sum(dim=2) / all_den.unsqueeze(0)
            src_layer = (
                src_modal_overlap.unsqueeze(0).unsqueeze(-1) * wave_feat.unsqueeze(1)
            ).sum(dim=2) / src_den.unsqueeze(0)
            load_layer = (
                load_modal_overlap.unsqueeze(0).unsqueeze(-1) * wave_feat.unsqueeze(1)
            ).sum(dim=2) / load_den.unsqueeze(0)

            all_layer = all_layer * layer_valid.unsqueeze(0)
            src_layer = torch.where((src_overlap.sum(dim=1, keepdim=True) > 0.5).unsqueeze(0), src_layer, all_layer)
            load_layer = torch.where((load_overlap.sum(dim=1, keepdim=True) > 0.5).unsqueeze(0), load_layer, all_layer)
            src_layer = src_layer * layer_valid.unsqueeze(0)
            load_layer = load_layer * layer_valid.unsqueeze(0)

            summary_all = self._masked_layer_mean(all_layer, layer_mask[i].unsqueeze(0).expand(valid_freq_idx.numel(), -1))
            summary_source = self._masked_layer_mean(src_layer, layer_mask[i].unsqueeze(0).expand(valid_freq_idx.numel(), -1))
            summary_load = self._masked_layer_mean(load_layer, layer_mask[i].unsqueeze(0).expand(valid_freq_idx.numel(), -1))

            boundary_field_freq[i, valid_freq_idx] = all_layer
            summary_all_freq[i, valid_freq_idx] = summary_all
            summary_source_freq[i, valid_freq_idx] = summary_source
            summary_load_freq[i, valid_freq_idx] = summary_load

        return {
            "boundary_field_freq": boundary_field_freq,
            "summary_all_freq": summary_all_freq,
            "summary_source_freq": summary_source_freq,
            "summary_load_freq": summary_load_freq,
        }

    def _propagate_layers(
        self,
        layer_inputs: torch.Tensor,
        layer_mask: torch.Tensor,
        source_context: torch.Tensor,
        load_context: torch.Tensor,
        global_context: torch.Tensor,
    ) -> torch.Tensor:
        b, l, hidden = layer_inputs.shape
        zero_state = layer_inputs.new_zeros((b, hidden))

        h_fwd = source_context
        fwd_states: List[torch.Tensor] = []
        for idx in range(l):
            valid = layer_mask[:, idx].unsqueeze(-1)
            candidate = self.propagation_cell_fwd(layer_inputs[:, idx], h_fwd)
            h_fwd = torch.where(valid, candidate, h_fwd)
            fwd_states.append(torch.where(valid, h_fwd, zero_state))

        h_bwd = load_context
        bwd_states: List[Optional[torch.Tensor]] = [None] * l
        for idx in range(l - 1, -1, -1):
            valid = layer_mask[:, idx].unsqueeze(-1)
            candidate = self.propagation_cell_bwd(layer_inputs[:, idx], h_bwd)
            h_bwd = torch.where(valid, candidate, h_bwd)
            bwd_states[idx] = torch.where(valid, h_bwd, zero_state)

        fwd_stack = torch.stack(fwd_states, dim=1)
        bwd_stack = torch.stack([x for x in bwd_states if x is not None], dim=1)
        global_expand = global_context.unsqueeze(1).expand(-1, l, -1)
        fused = self.propagation_fuse(torch.cat([layer_inputs, fwd_stack, bwd_stack, global_expand], dim=-1))
        return fused * layer_mask.unsqueeze(-1).float()

    def _encode_stage2_branch(
        self,
        tokens: torch.Tensor,
        boundary_field: torch.Tensor,
        summary_all: torch.Tensor,
        summary_source: torch.Tensor,
        summary_load: torch.Tensor,
        layer_mask: torch.Tensor,
        ref_freq_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        board_tokens = torch.cat([tokens, boundary_field], dim=-1)
        board_hidden = self.board_proj(board_tokens)
        source_context = self.source_context_proj(summary_source)
        load_context = self.load_context_proj(summary_load)
        boundary_context = self.summary_context_proj(torch.cat([summary_all, summary_source, summary_load], dim=-1))
        if ref_freq_emb is not None:
            ref_context = self.ref_freq_context_proj(ref_freq_emb)
            board_hidden = board_hidden + ref_context.unsqueeze(1)
            source_context = source_context + ref_context
            load_context = load_context + ref_context
            boundary_context = boundary_context + ref_context
        propagated_hidden = self._propagate_layers(
            layer_inputs=board_hidden,
            layer_mask=layer_mask,
            source_context=source_context,
            load_context=load_context,
            global_context=boundary_context,
        )
        return propagated_hidden, boundary_context

    def _encode_stage2_branch_frequency(
        self,
        tokens: torch.Tensor,
        boundary_field_freq: torch.Tensor,
        summary_all_freq: torch.Tensor,
        summary_source_freq: torch.Tensor,
        summary_load_freq: torch.Tensor,
        layer_mask: torch.Tensor,
        f_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, f_len, l, _ = boundary_field_freq.shape
        hidden_dim = int(self.board_proj[0].out_features)
        tokens_freq = tokens.unsqueeze(1).expand(-1, f_len, -1, -1)
        board_tokens = torch.cat([tokens_freq, boundary_field_freq], dim=-1)
        board_hidden = self.board_proj(board_tokens.reshape(b * f_len * l, -1)).reshape(b, f_len, l, hidden_dim)
        ref_context = self.ref_freq_context_proj(f_emb)
        source_context = self.source_context_proj(summary_source_freq.reshape(b * f_len, -1)).reshape(b, f_len, hidden_dim)
        load_context = self.load_context_proj(summary_load_freq.reshape(b * f_len, -1)).reshape(b, f_len, hidden_dim)
        boundary_context = self.summary_context_proj(
            torch.cat([summary_all_freq, summary_source_freq, summary_load_freq], dim=-1).reshape(b * f_len, -1)
        ).reshape(b, f_len, hidden_dim)

        board_hidden = board_hidden + ref_context.unsqueeze(2)
        source_context = source_context + ref_context
        load_context = load_context + ref_context
        boundary_context = boundary_context + ref_context

        flat_mask = layer_mask.unsqueeze(1).expand(-1, f_len, -1).reshape(b * f_len, l)
        propagated_hidden = self._propagate_layers(
            layer_inputs=board_hidden.reshape(b * f_len, l, hidden_dim),
            layer_mask=flat_mask,
            source_context=source_context.reshape(b * f_len, hidden_dim),
            load_context=load_context.reshape(b * f_len, hidden_dim),
            global_context=boundary_context.reshape(b * f_len, hidden_dim),
        ).reshape(b, f_len, l, hidden_dim)
        return propagated_hidden, boundary_context

    def _readout_stage2_context_frequency(
        self,
        propagated_hidden_freq: torch.Tensor,
        boundary_context_freq: torch.Tensor,
        f_emb: torch.Tensor,
        layer_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        l = int(propagated_hidden_freq.shape[2])
        freq_feat = f_emb.unsqueeze(2).expand(-1, -1, l, -1)
        readout_logits = self.layer_readout_gate(torch.cat([propagated_hidden_freq, freq_feat], dim=-1)).squeeze(-1)
        readout_logits = readout_logits.masked_fill((~layer_mask).unsqueeze(1), -1.0e4)
        readout_weights = torch.softmax(readout_logits, dim=-1)
        readout_weights = readout_weights * layer_mask.unsqueeze(1).float()
        readout_weights = readout_weights / readout_weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        board_context = torch.sum(readout_weights.unsqueeze(-1) * propagated_hidden_freq, dim=2)
        board_context = self.board_context_proj(torch.cat([board_context, boundary_context_freq], dim=-1))
        return board_context, readout_weights

    @staticmethod
    def _apply_complex_pair_calibration(
        pair_field: torch.Tensor,
        scale_raw: torch.Tensor,
        phase_raw: torch.Tensor,
        bias_re_raw: torch.Tensor,
        bias_im_raw: torch.Tensor,
    ) -> torch.Tensor:
        real = pair_field[:, :, 0]
        imag = pair_field[:, :, 1]
        while scale_raw.ndim < real.ndim:
            scale_raw = scale_raw.unsqueeze(-1)
            phase_raw = phase_raw.unsqueeze(-1)
            bias_re_raw = bias_re_raw.unsqueeze(-1)
            bias_im_raw = bias_im_raw.unsqueeze(-1)
        scale = torch.exp(0.35 * torch.tanh(scale_raw))
        phase = math.pi * torch.tanh(phase_raw)
        cos_t = torch.cos(phase)
        sin_t = torch.sin(phase)
        bias_re = 0.25 * torch.tanh(bias_re_raw)
        bias_im = 0.25 * torch.tanh(bias_im_raw)
        out_re = scale * (cos_t * real - sin_t * imag) + bias_re
        out_im = scale * (sin_t * real + cos_t * imag) + bias_im
        return torch.stack([out_re, out_im], dim=2)

    def _apply_complex_field_calibration(
        self,
        field_pred: torch.Tensor,
        propagated_hidden: torch.Tensor,
        propagated_tokens: torch.Tensor,
        boundary_field: torch.Tensor,
        layer_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        calib_context = torch.cat([propagated_hidden, propagated_tokens, boundary_field], dim=-1)
        raw_params = self.field_calibration_head(calib_context)
        raw_params = raw_params * layer_mask.unsqueeze(-1).float()
        ez_scale, ez_phase, ez_bias_re, ez_bias_im, hy_scale, hy_phase, hy_bias_re, hy_bias_im = raw_params.unbind(dim=-1)
        ez_pair = self._apply_complex_pair_calibration(field_pred[:, :, 0:2], ez_scale, ez_phase, ez_bias_re, ez_bias_im)
        hy_pair = self._apply_complex_pair_calibration(field_pred[:, :, 2:4], hy_scale, hy_phase, hy_bias_re, hy_bias_im)
        calibrated = torch.cat([ez_pair, hy_pair], dim=2)
        return calibrated, raw_params

    def _apply_local_complex_field_calibration(
        self,
        field_pred: torch.Tensor,
        boundary_map: torch.Tensor,
        propagated_tokens: torch.Tensor,
        layer_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l, _, h, w = field_pred.shape
        res = min(self.stage2_local_calibration_resolution, h, w)
        bl = b * l
        valid_layer_mask = layer_mask.reshape(-1)
        num_valid = int(valid_layer_mask.sum().item())

        lowres_flat = field_pred.new_zeros((bl, 8, res, res))
        if num_valid > 0:
            field_valid = field_pred.reshape(bl, 4, h, w)[valid_layer_mask]
            boundary_valid = boundary_map.reshape(bl, 4, h, w)[valid_layer_mask]
            pooled_field = F.adaptive_avg_pool2d(field_valid, output_size=(res, res))
            pooled_boundary = F.adaptive_avg_pool2d(boundary_valid, output_size=(res, res))
            token_valid = propagated_tokens.reshape(bl, self.token_dim)[valid_layer_mask]
            token_lowres = token_valid.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, res, res)
            local_input = torch.cat([pooled_field, pooled_boundary, token_lowres], dim=1)
            lowres_flat[valid_layer_mask] = self.field_local_calibration_head(local_input)

        lowres_params = lowres_flat.reshape(b, l, 8, res, res)
        lowres_params = lowres_params * layer_mask[:, :, None, None, None].float()
        fullres_flat = F.interpolate(lowres_flat, size=(h, w), mode="bilinear", align_corners=False)
        fullres_params = fullres_flat.reshape(b, l, 8, h, w)
        fullres_params = fullres_params * layer_mask[:, :, None, None, None].float()

        ez_pair = self._apply_complex_pair_calibration(
            field_pred[:, :, 0:2],
            fullres_params[:, :, 0],
            0.5 * fullres_params[:, :, 1],
            0.4 * fullres_params[:, :, 2],
            0.4 * fullres_params[:, :, 3],
        )
        hy_pair = self._apply_complex_pair_calibration(
            field_pred[:, :, 2:4],
            fullres_params[:, :, 4],
            0.5 * fullres_params[:, :, 5],
            0.4 * fullres_params[:, :, 6],
            0.4 * fullres_params[:, :, 7],
        )
        calibrated = torch.cat([ez_pair, hy_pair], dim=2)
        return calibrated, lowres_params, fullres_params

    def _normalize_field_pairs_for_gain(
        self,
        field_pred: torch.Tensor,
        images: torch.Tensor,
        layer_mask: torch.Tensor,
        eps: float = 1.0e-8,
    ) -> torch.Tensor:
        b, l, _, _, _ = field_pred.shape
        active = layer_mask.to(device=field_pred.device, dtype=field_pred.dtype)[:, :, None, None]
        if torch.is_tensor(images) and images.ndim >= 5 and images.shape[2] > 0:
            nonmetal = (images[:, :, 0].to(device=field_pred.device, dtype=field_pred.dtype) <= 0.5).to(
                dtype=field_pred.dtype
            )
            active = active * nonmetal
        count = active.sum(dim=(-1, -2)).clamp_min(1.0)

        ez_power = field_pred[:, :, 0:2].pow(2).sum(dim=2)
        hy_power = field_pred[:, :, 2:4].pow(2).sum(dim=2)
        ez_rms = torch.sqrt((ez_power * active).sum(dim=(-1, -2)) / count + float(eps))
        hy_rms = torch.sqrt((hy_power * active).sum(dim=(-1, -2)) / count + float(eps))
        ez_rms = ez_rms.clamp_min(self.field_gain_shape_rms_floor)
        hy_rms = hy_rms.clamp_min(self.field_gain_shape_rms_floor)

        ez_shape = field_pred[:, :, 0:2] / ez_rms.view(b, l, 1, 1, 1)
        hy_shape = field_pred[:, :, 2:4] / hy_rms.view(b, l, 1, 1, 1)
        shape = torch.cat([ez_shape, hy_shape], dim=2)
        return shape * layer_mask[:, :, None, None, None].to(device=shape.device, dtype=shape.dtype)

    def _apply_field_gain_head(
        self,
        field_pred: torch.Tensor,
        images: torch.Tensor,
        propagated_hidden: torch.Tensor,
        propagated_tokens: torch.Tensor,
        boundary_field: torch.Tensor,
        layer_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l, _, _, _ = field_pred.shape
        gain_context = torch.cat([propagated_hidden, propagated_tokens, boundary_field], dim=-1)
        raw_log_gain = self.field_gain_head_module(gain_context)
        min_log = math.log(self.field_gain_min)
        max_log = math.log(self.field_gain_max)
        log_gain = raw_log_gain.clamp(min=min_log, max=max_log)
        valid = layer_mask.unsqueeze(-1).to(device=field_pred.device, dtype=field_pred.dtype)
        log_gain = log_gain * valid
        gain = torch.exp(log_gain) * valid + (1.0 - valid)

        shape_field = field_pred
        if self.field_gain_normalize_shape:
            shape_field = self._normalize_field_pairs_for_gain(
                field_pred=field_pred,
                images=images,
                layer_mask=layer_mask,
            )

        ez_gain = gain[:, :, 0].view(b, l, 1, 1, 1)
        hy_gain = gain[:, :, 1].view(b, l, 1, 1, 1)
        gained = torch.cat([shape_field[:, :, 0:2] * ez_gain, shape_field[:, :, 2:4] * hy_gain], dim=2)
        return gained, shape_field, gain, log_gain

    @staticmethod
    def _build_spatial_coord_grid(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, steps=height, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, steps=width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([xx, yy], dim=0).unsqueeze(0)

    def _apply_spatial_field_refine(
        self,
        field_pred: torch.Tensor,
        images: torch.Tensor,
        boundary_map: torch.Tensor,
        propagated_hidden: torch.Tensor,
        propagated_tokens: torch.Tensor,
        boundary_field: torch.Tensor,
        layer_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l, _, h, w = field_pred.shape
        res = min(self.stage2_spatial_refine_resolution, h, w)
        bl = b * l
        valid_layer_mask = layer_mask.reshape(-1)
        num_valid = int(valid_layer_mask.sum().item())

        lowres_flat = field_pred.new_zeros((bl, 4, res, res))
        fullres_flat = field_pred.new_zeros((bl, 4, h, w))
        gate_flat = field_pred.new_zeros((bl, 1))
        if num_valid > 0:
            field_valid = field_pred.reshape(bl, 4, h, w)[valid_layer_mask]
            image_valid = images.reshape(bl, images.shape[2], h, w)[valid_layer_mask]
            boundary_valid = boundary_map.reshape(bl, 4, h, w)[valid_layer_mask]
            pooled_field = F.adaptive_avg_pool2d(field_valid, output_size=(res, res))
            pooled_images = F.adaptive_avg_pool2d(image_valid, output_size=(res, res))
            pooled_boundary = F.adaptive_avg_pool2d(boundary_valid, output_size=(res, res))
            coord = self._build_spatial_coord_grid(res, res, pooled_field.device, pooled_field.dtype).expand(num_valid, -1, -1, -1)

            spatial_input = torch.cat([pooled_field, pooled_boundary, pooled_images, coord], dim=1)
            spatial_feat = self.field_spatial_encoder(spatial_input)

            cond_vec = torch.cat(
                [
                    propagated_hidden.reshape(bl, -1)[valid_layer_mask],
                    propagated_tokens.reshape(bl, -1)[valid_layer_mask],
                    boundary_field.reshape(bl, -1)[valid_layer_mask],
                ],
                dim=-1,
            )
            cond = self.field_spatial_condition_proj(cond_vec)
            gate = torch.sigmoid(self.field_spatial_gate(cond_vec))
            cross_gate: Optional[torch.Tensor] = None
            spatial_context_tokens: Optional[torch.Tensor] = None
            if self.stage2_spatial_cross_attention:
                context_input = torch.cat([pooled_boundary, pooled_images, coord], dim=1)
                spatial_context_tokens = context_input.flatten(2).transpose(1, 2)
                spatial_context_tokens = self.field_spatial_context_token_proj(spatial_context_tokens)
                global_context_token = self.field_spatial_global_token_proj(cond_vec).unsqueeze(1)
                spatial_context_tokens = torch.cat([global_context_token, spatial_context_tokens], dim=1)
                cross_gate = torch.sigmoid(self.field_spatial_cross_gate(cond_vec))

            spatial_feat = spatial_feat + cond.unsqueeze(-1).unsqueeze(-1)
            spatial_feat = spatial_feat + self.field_spatial_conv(spatial_feat)

            spatial_tokens = spatial_feat.flatten(2).transpose(1, 2)
            attn_out, _ = self.field_spatial_attn(spatial_tokens, spatial_tokens, spatial_tokens, need_weights=False)
            spatial_tokens = self.field_spatial_norm1(spatial_tokens + attn_out)
            if self.stage2_spatial_cross_attention and spatial_context_tokens is not None and cross_gate is not None:
                cross_out, _ = self.field_spatial_cross_attn(
                    spatial_tokens,
                    spatial_context_tokens,
                    spatial_context_tokens,
                    need_weights=False,
                )
                spatial_tokens = self.field_spatial_cross_norm(
                    spatial_tokens + cross_gate.unsqueeze(1) * cross_out
                )
            spatial_tokens = self.field_spatial_norm2(spatial_tokens + self.field_spatial_ffn(spatial_tokens))
            spatial_feat = spatial_tokens.transpose(1, 2).reshape(
                num_valid, self.stage2_spatial_refine_dim, res, res
            )
            spatial_feat = spatial_feat + self.field_spatial_conv(spatial_feat)
            residual_lowres = self.field_spatial_out(spatial_feat) * gate.unsqueeze(-1).unsqueeze(-1)
            residual_fullres = F.interpolate(
                residual_lowres,
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            lowres_flat[valid_layer_mask] = residual_lowres
            fullres_flat[valid_layer_mask] = residual_fullres
            gate_flat[valid_layer_mask] = gate

        lowres = lowres_flat.reshape(b, l, 4, res, res)
        fullres = fullres_flat.reshape(b, l, 4, h, w)
        lowres = lowres * layer_mask[:, :, None, None, None].float()
        fullres = fullres * layer_mask[:, :, None, None, None].float()
        gate = gate_flat.reshape(b, l, 1) * layer_mask[:, :, None].float()
        refined = field_pred + fullres
        return refined, lowres, fullres, gate

    def _apply_geometry_residual_refine(
        self,
        field_pred: torch.Tensor,
        images: torch.Tensor,
        boundary_map: torch.Tensor,
        propagated_tokens: torch.Tensor,
        layer_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, l, _, h, w = field_pred.shape
        bl = b * l
        residual_flat = field_pred.new_zeros((bl, 4, h, w))
        if self.field_geometry_residual_refine is None or self.field_geometry_token_proj is None:
            return field_pred, residual_flat.reshape(b, l, 4, h, w)

        valid_layer_mask = layer_mask.reshape(-1)
        valid_indices = torch.nonzero(valid_layer_mask, as_tuple=False).flatten()
        if int(valid_indices.numel()) > 0:
            field_flat = field_pred.reshape(bl, 4, h, w)
            image_flat = images.reshape(bl, images.shape[2], h, w)
            boundary_flat = boundary_map.reshape(bl, 4, h, w)
            token_flat = propagated_tokens.reshape(bl, self.token_dim)
            coord = self._build_spatial_coord_grid(h, w, field_pred.device, field_pred.dtype)
            chunk_size = self.layer_chunk_size if self.layer_chunk_size > 0 else int(valid_indices.numel())
            chunk_size = max(1, int(chunk_size))
            for s in range(0, int(valid_indices.numel()), chunk_size):
                idx = valid_indices[s : s + chunk_size]
                token_feat = self.field_geometry_token_proj(token_flat[idx]).unsqueeze(-1).unsqueeze(-1)
                token_feat = token_feat.expand(-1, -1, h, w)
                coord_feat = coord.expand(idx.numel(), -1, -1, -1)
                residual_in = torch.cat(
                    [field_flat[idx], image_flat[idx], boundary_flat[idx], coord_feat, token_feat],
                    dim=1,
                )
                residual = self.field_geometry_residual_refine(residual_in)
                residual_flat[idx] = residual * self.stage2_geometry_residual_scale

        residual_full = residual_flat.reshape(b, l, 4, h, w)
        residual_full = residual_full * layer_mask[:, :, None, None, None].to(
            device=residual_full.device,
            dtype=residual_full.dtype,
        )
        return field_pred + residual_full, residual_full

    @staticmethod
    def _erode_binary_mask(mask: torch.Tensor, pixels: int) -> torch.Tensor:
        if int(pixels) <= 0:
            return mask
        b, l, h, w = mask.shape
        flat = mask.reshape(b * l, 1, h, w)
        k = 2 * int(pixels) + 1
        # A metal pixel remains in the core only if its whole local window is metal.
        eroded = 1.0 - F.max_pool2d(1.0 - flat, kernel_size=k, stride=1, padding=int(pixels))
        return eroded.reshape(b, l, h, w).clamp(0.0, 1.0)

    @staticmethod
    def _dilate_binary_mask(mask: torch.Tensor, pixels: int) -> torch.Tensor:
        if int(pixels) <= 0:
            return mask
        b, l, h, w = mask.shape
        flat = mask.reshape(b * l, 1, h, w)
        k = 2 * int(pixels) + 1
        dilated = F.max_pool2d(flat, kernel_size=k, stride=1, padding=int(pixels))
        return dilated.reshape(b, l, h, w).clamp(0.0, 1.0)

    def _apply_pec_projection(
        self,
        field_pred: torch.Tensor,
        images: torch.Tensor,
        layer_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.stage2_pec_projection:
            empty = field_pred.new_zeros(field_pred.shape[:2] + field_pred.shape[-2:])
            one = field_pred.new_ones(field_pred.shape[:2] + field_pred.shape[-2:])
            return field_pred, {
                "pec_metal_mask": empty,
                "pec_metal_core_mask": empty,
                "pec_e_zero_mask": empty,
                "pec_e_keep_mask": one,
                "pec_h_keep_mask": one,
            }
        if images.ndim != 5 or images.shape[2] < 1:
            raise ValueError("PEC projection requires images with geometry channel at images[:, :, 0]")

        metal = (images[:, :, 0].to(device=field_pred.device, dtype=field_pred.dtype) > 0.5).to(dtype=field_pred.dtype)
        valid = layer_mask.to(device=field_pred.device, dtype=field_pred.dtype).unsqueeze(-1).unsqueeze(-1)
        metal = metal * valid
        metal_core = self._erode_binary_mask(metal, self.pec_projection_erode_px) * valid

        e_metal_mask = self._dilate_binary_mask(metal, self.pec_projection_dilate_px) * valid
        e_zero_mask = e_metal_mask if self.pec_projection_surface_e else metal_core
        h_zero_mask = metal_core
        e_keep = 1.0 - e_zero_mask if self.pec_projection_apply_e else torch.ones_like(metal)
        h_keep = 1.0 - h_zero_mask if self.pec_projection_apply_h_core else torch.ones_like(metal)
        e_keep = e_keep.clamp(0.0, 1.0)
        h_keep = h_keep.clamp(0.0, 1.0)

        projected = field_pred.clone()
        projected[:, :, 0:2] = projected[:, :, 0:2] * e_keep.unsqueeze(2)
        projected[:, :, 2:4] = projected[:, :, 2:4] * h_keep.unsqueeze(2)
        return projected, {
            "pec_metal_mask": metal,
            "pec_metal_core_mask": metal_core,
            "pec_e_zero_mask": e_zero_mask,
            "pec_e_keep_mask": e_keep,
            "pec_h_keep_mask": h_keep,
        }

    def _build_reference_freq_embedding(
        self,
        freqs: torch.Tensor,
        freq_mask: torch.Tensor,
        label_reference_freq_hz: Optional[torch.Tensor],
    ) -> torch.Tensor:
        ref_idx = self._select_reference_frequency_indices(freqs, freq_mask, label_reference_freq_hz)
        valid = freq_mask.bool()
        f_min = torch.where(valid, freqs, torch.full_like(freqs, 1.0e30)).amin(dim=1)
        f_max = torch.where(valid, freqs, torch.full_like(freqs, -1.0e30)).amax(dim=1)
        ref_hz = freqs.gather(1, ref_idx.unsqueeze(1)).squeeze(1)
        denom = (f_max - f_min).clamp_min(1.0)
        ref_norm = ((ref_hz - f_min) / denom).clamp(0.0, 1.0)
        has_valid = valid.any(dim=1)
        ref_norm = torch.where(has_valid, ref_norm, torch.zeros_like(ref_norm))
        return self.freq_embed(ref_norm.unsqueeze(-1))

    def _select_reference_frequency_indices(
        self,
        freqs: torch.Tensor,
        freq_mask: torch.Tensor,
        label_reference_freq_hz: Optional[torch.Tensor],
    ) -> torch.Tensor:
        valid = freq_mask.bool()
        ref_hz = freqs.new_full((freqs.shape[0],), float(self.stage2_boundary_default_ref_freq_hz))
        if torch.is_tensor(label_reference_freq_hz) and label_reference_freq_hz.ndim >= 1:
            ref_candidate = label_reference_freq_hz.float().reshape(-1)
            use_candidate = torch.isfinite(ref_candidate) & (ref_candidate > 1.0)
            ref_hz = torch.where(use_candidate, ref_candidate, ref_hz)
        diff = torch.abs(freqs - ref_hz.unsqueeze(1))
        diff = torch.where(valid, diff, torch.full_like(diff, 1.0e30))
        ref_idx = torch.argmin(diff, dim=1)
        has_valid = valid.any(dim=1)
        return torch.where(has_valid, ref_idx, torch.zeros_like(ref_idx))

    def _readout_stage2_context(
        self,
        propagated_hidden: torch.Tensor,
        boundary_context: torch.Tensor,
        f_emb: torch.Tensor,
        layer_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        l = int(propagated_hidden.shape[1])
        layer_feat = propagated_hidden.unsqueeze(1).expand(-1, f_emb.shape[1], -1, -1)
        freq_feat = f_emb.unsqueeze(2).expand(-1, -1, l, -1)
        readout_logits = self.layer_readout_gate(torch.cat([layer_feat, freq_feat], dim=-1)).squeeze(-1)
        readout_logits = readout_logits.masked_fill((~layer_mask).unsqueeze(1), -1.0e4)
        readout_weights = torch.softmax(readout_logits, dim=-1)
        readout_weights = readout_weights * layer_mask.unsqueeze(1).float()
        readout_weights = readout_weights / readout_weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        board_context = torch.sum(readout_weights.unsqueeze(-1) * layer_feat, dim=2)
        global_expand = boundary_context.unsqueeze(1).expand(-1, f_emb.shape[1], -1)
        board_context = self.board_context_proj(torch.cat([board_context, global_expand], dim=-1))
        return board_context, readout_weights

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        images = batch["images"]  # (B, L, 3, H, W)
        scalars = batch["scalars"]  # (B, L, 7)
        layer_mask = batch["layer_mask"]  # (B, L)
        targets = batch.get("targets")
        s_condition = batch.get("s_condition")
        freqs = batch["freqs"]  # (B, F)
        freq_mask = batch["freq_mask"]  # (B, F)
        num_ports = batch.get("num_ports")
        per_port_masks = batch.get("per_port_masks")
        per_port_valid_mask = batch.get("per_port_valid_mask")
        per_port_source_flags = batch.get("per_port_source_flags")
        per_port_direction_codes = batch.get("per_port_direction_codes")
        per_port_xy_px = batch.get("per_port_xy_px")
        per_port_layer_mask = batch.get("per_port_layer_mask")
        excitation_masks = batch.get("excitation_masks")
        label_excitation_ports = batch.get("label_excitation_ports")
        label_reference_freq_hz = batch.get("label_reference_freq_hz")
        if not torch.is_tensor(s_condition):
            s_condition = targets
        ref_freq_emb = self._build_reference_freq_embedding(freqs, freq_mask, label_reference_freq_hz)
        ref_freq_idx = self._select_reference_frequency_indices(freqs, freq_mask, label_reference_freq_hz)
        f_min = torch.where(freq_mask, freqs, torch.full_like(freqs, 1.0e30)).amin(dim=1, keepdim=True)
        f_max = torch.where(freq_mask, freqs, torch.full_like(freqs, -1.0e30)).amax(dim=1, keepdim=True)
        f_norm = (freqs - f_min) / (f_max - f_min + 1.0e-6)
        f_norm = torch.where(freq_mask, f_norm, torch.zeros_like(f_norm))
        f_emb = self.freq_embed(f_norm.unsqueeze(-1))

        b, l, _, h, w = images.shape
        bl = b * l
        geo = images[:, :, 0]
        port = images[:, :, 1]
        src = images[:, :, 2]
        excitation = src
        if torch.is_tensor(excitation_masks) and excitation_masks.shape[:2] == (b, l):
            excitation = excitation_masks
        prior_input = torch.stack([geo, port, excitation], dim=2).reshape(bl, 3, h, w)
        prior_cond = scalars.reshape(bl, -1)
        valid_layer_mask = layer_mask.reshape(-1)
        num_valid = int(valid_layer_mask.sum().item())
        chunk_size = self.layer_chunk_size if self.layer_chunk_size > 0 else max(num_valid, 1)

        prior_flat = images.new_zeros((bl, 4, h, w))
        prior_tokens_flat = images.new_zeros((bl, self.token_dim))
        if num_valid > 0:
            valid_prior_input = prior_input[valid_layer_mask]
            valid_prior_cond = prior_cond[valid_layer_mask]
            prior_chunks: List[torch.Tensor] = []
            token_chunks: List[torch.Tensor] = []
            for s in range(0, num_valid, chunk_size):
                e = min(s + chunk_size, num_valid)
                prior_chunk, token_chunk = self.prior_fno(valid_prior_input[s:e], cond=valid_prior_cond[s:e])
                prior_chunks.append(prior_chunk)
                token_chunks.append(token_chunk)
            prior_valid = torch.cat(prior_chunks, dim=0)
            token_valid = torch.cat(token_chunks, dim=0)
            prior_flat[valid_layer_mask] = prior_valid
            prior_tokens_flat[valid_layer_mask] = token_valid

        raw_prior_field = prior_flat.reshape(b, l, 4, h, w)
        layer_tokens = prior_tokens_flat.reshape(b, l, self.token_dim)

        scalar_tokens = self.scalar_embed(scalars)
        pos_ids = torch.arange(l, device=images.device).unsqueeze(0).expand(b, -1)
        pos_tokens = self.pos_embed(pos_ids)
        tokens = self.token_norm(layer_tokens * self.prior_token_scale + scalar_tokens + pos_tokens)
        tokens = self.cross_layer_transformer(tokens, src_key_padding_mask=(~layer_mask))
        tokens = self.out_norm(tokens)

        token_flat = tokens.reshape(bl, self.token_dim)
        delta_flat = images.new_zeros((bl, 4, h, w))
        if num_valid > 0:
            prior_valid = prior_flat[valid_layer_mask] * self.prior_refine_scale
            token_valid = token_flat[valid_layer_mask].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
            delta_chunks: List[torch.Tensor] = []
            for s in range(0, num_valid, chunk_size):
                e = min(s + chunk_size, num_valid)
                delta_chunk = self.refine_net(torch.cat([prior_valid[s:e], token_valid[s:e]], dim=1))
                delta_chunks.append(delta_chunk)
            delta_valid = torch.cat(delta_chunks, dim=0)
            delta_flat[valid_layer_mask] = delta_valid

        effective_prior_flat = prior_flat * self.prior_field_scale
        effective_prior_field = effective_prior_flat.reshape(b, l, 4, h, w)
        local_field_flat = effective_prior_flat + delta_flat
        local_field_pred = local_field_flat.reshape(b, l, 4, h, w)
        delta_field = delta_flat.reshape(b, l, 4, h, w)

        boundary_debug: Dict[str, torch.Tensor]
        boundary_map = images.new_zeros((b, l, 4, h, w))
        hybrid_field_gate_map = images.new_zeros((b, l, self.board_proj[0].out_features))
        hybrid_s_gate_map = images.new_zeros((b, freqs.shape[1], self.board_proj[0].out_features))
        portwave_hidden_freq: Optional[torch.Tensor] = None
        portwave_context_freq: Optional[torch.Tensor] = None
        if self.stage2_boundary_mode == "hybrid":
            implicit_debug = self._build_port_summary(
                field_pred=local_field_pred,
                port=port,
                per_port_masks=per_port_masks,
                per_port_valid_mask=per_port_valid_mask,
                per_port_source_flags=per_port_source_flags,
                per_port_layer_mask=per_port_layer_mask,
            )
            implicit_boundary_field = implicit_debug["port_summary"]
            implicit_summary_all = self._masked_layer_mean(implicit_debug["port_summary_all"], layer_mask)
            implicit_summary_source = self._masked_layer_mean(implicit_debug["port_summary_source"], layer_mask)
            implicit_summary_load = self._masked_layer_mean(implicit_debug["port_summary_load"], layer_mask)

            boundary_debug = self._build_portwave_boundary_condition(
                port=port,
                excitation=excitation,
                freqs=freqs,
                freq_mask=freq_mask,
                targets=s_condition,
                num_ports=num_ports,
                per_port_masks=per_port_masks,
                per_port_valid_mask=per_port_valid_mask,
                per_port_source_flags=per_port_source_flags,
                per_port_layer_mask=per_port_layer_mask,
                per_port_direction_codes=per_port_direction_codes,
                per_port_xy_px=per_port_xy_px,
                label_excitation_ports=label_excitation_ports,
                label_reference_freq_hz=label_reference_freq_hz,
                layer_mask=layer_mask,
            )
            boundary_field = boundary_debug["boundary_field"]
            boundary_map = boundary_debug["boundary_map"]
            summary_all = self._masked_layer_mean(boundary_debug["summary_all"], layer_mask)
            summary_source = self._masked_layer_mean(boundary_debug["summary_source"], layer_mask)
            summary_load = self._masked_layer_mean(boundary_debug["summary_load"], layer_mask)

            implicit_hidden, implicit_context = self._encode_stage2_branch(
                tokens=tokens,
                boundary_field=implicit_boundary_field,
                summary_all=implicit_summary_all,
                summary_source=implicit_summary_source,
                summary_load=implicit_summary_load,
                layer_mask=layer_mask,
                ref_freq_emb=ref_freq_emb,
            )
            if self.stage2_freq_propagation:
                portwave_freq = self._build_portwave_frequency_features(
                    port=port,
                    freqs=freqs,
                    freq_mask=freq_mask,
                    s_condition=s_condition,
                    num_ports=num_ports,
                    per_port_masks=per_port_masks,
                    per_port_valid_mask=per_port_valid_mask,
                    per_port_source_flags=per_port_source_flags,
                    per_port_layer_mask=per_port_layer_mask,
                    per_port_direction_codes=per_port_direction_codes,
                    per_port_xy_px=per_port_xy_px,
                    label_excitation_ports=label_excitation_ports,
                    layer_mask=layer_mask,
                    fallback_boundary_field=boundary_field,
                    fallback_summary_all=summary_all,
                    fallback_summary_source=summary_source,
                    fallback_summary_load=summary_load,
                )
                portwave_hidden_freq, portwave_context_freq = self._encode_stage2_branch_frequency(
                    tokens=tokens,
                    boundary_field_freq=portwave_freq["boundary_field_freq"],
                    summary_all_freq=portwave_freq["summary_all_freq"],
                    summary_source_freq=portwave_freq["summary_source_freq"],
                    summary_load_freq=portwave_freq["summary_load_freq"],
                    layer_mask=layer_mask,
                    f_emb=f_emb,
                )
                gather_hidden_idx = ref_freq_idx.view(b, 1, 1, 1).expand(-1, 1, l, portwave_hidden_freq.shape[-1])
                portwave_hidden = portwave_hidden_freq.gather(1, gather_hidden_idx).squeeze(1)
                gather_ctx_idx = ref_freq_idx.view(b, 1, 1).expand(-1, 1, portwave_context_freq.shape[-1])
                boundary_context = portwave_context_freq.gather(1, gather_ctx_idx).squeeze(1)
            else:
                portwave_hidden, boundary_context = self._encode_stage2_branch(
                    tokens=tokens,
                    boundary_field=boundary_field,
                    summary_all=summary_all,
                    summary_source=summary_source,
                    summary_load=summary_load,
                    layer_mask=layer_mask,
                    ref_freq_emb=ref_freq_emb,
                )
            field_gate = torch.sigmoid(self.hybrid_field_gate(torch.cat([implicit_hidden, portwave_hidden], dim=-1)))
            hybrid_field_gate_map = field_gate * layer_mask.unsqueeze(-1).float()
            propagated_hidden = (1.0 - field_gate) * implicit_hidden + field_gate * portwave_hidden
        elif self.stage2_boundary_mode == "portwave":
            boundary_debug = self._build_portwave_boundary_condition(
                port=port,
                excitation=excitation,
                freqs=freqs,
                freq_mask=freq_mask,
                targets=s_condition,
                num_ports=num_ports,
                per_port_masks=per_port_masks,
                per_port_valid_mask=per_port_valid_mask,
                per_port_source_flags=per_port_source_flags,
                per_port_layer_mask=per_port_layer_mask,
                per_port_direction_codes=per_port_direction_codes,
                per_port_xy_px=per_port_xy_px,
                label_excitation_ports=label_excitation_ports,
                label_reference_freq_hz=label_reference_freq_hz,
                layer_mask=layer_mask,
            )
            boundary_field = boundary_debug["boundary_field"]
            boundary_map = boundary_debug["boundary_map"]
            summary_all = self._masked_layer_mean(boundary_debug["summary_all"], layer_mask)
            summary_source = self._masked_layer_mean(boundary_debug["summary_source"], layer_mask)
            summary_load = self._masked_layer_mean(boundary_debug["summary_load"], layer_mask)
            if self.stage2_freq_propagation:
                portwave_freq = self._build_portwave_frequency_features(
                    port=port,
                    freqs=freqs,
                    freq_mask=freq_mask,
                    s_condition=s_condition,
                    num_ports=num_ports,
                    per_port_masks=per_port_masks,
                    per_port_valid_mask=per_port_valid_mask,
                    per_port_source_flags=per_port_source_flags,
                    per_port_layer_mask=per_port_layer_mask,
                    per_port_direction_codes=per_port_direction_codes,
                    per_port_xy_px=per_port_xy_px,
                    label_excitation_ports=label_excitation_ports,
                    layer_mask=layer_mask,
                    fallback_boundary_field=boundary_field,
                    fallback_summary_all=summary_all,
                    fallback_summary_source=summary_source,
                    fallback_summary_load=summary_load,
                )
                portwave_hidden_freq, portwave_context_freq = self._encode_stage2_branch_frequency(
                    tokens=tokens,
                    boundary_field_freq=portwave_freq["boundary_field_freq"],
                    summary_all_freq=portwave_freq["summary_all_freq"],
                    summary_source_freq=portwave_freq["summary_source_freq"],
                    summary_load_freq=portwave_freq["summary_load_freq"],
                    layer_mask=layer_mask,
                    f_emb=f_emb,
                )
                gather_hidden_idx = ref_freq_idx.view(b, 1, 1, 1).expand(-1, 1, l, portwave_hidden_freq.shape[-1])
                propagated_hidden = portwave_hidden_freq.gather(1, gather_hidden_idx).squeeze(1)
                gather_ctx_idx = ref_freq_idx.view(b, 1, 1).expand(-1, 1, portwave_context_freq.shape[-1])
                boundary_context = portwave_context_freq.gather(1, gather_ctx_idx).squeeze(1)
            else:
                propagated_hidden, boundary_context = self._encode_stage2_branch(
                    tokens=tokens,
                    boundary_field=boundary_field,
                    summary_all=summary_all,
                    summary_source=summary_source,
                    summary_load=summary_load,
                    layer_mask=layer_mask,
                    ref_freq_emb=ref_freq_emb,
                )
        elif self.stage2_boundary_mode == "explicit":
            boundary_debug = self._build_explicit_boundary_condition(
                port=port,
                excitation=excitation,
                per_port_masks=per_port_masks,
                per_port_valid_mask=per_port_valid_mask,
                per_port_source_flags=per_port_source_flags,
                per_port_layer_mask=per_port_layer_mask,
                layer_mask=layer_mask,
            )
            boundary_field = boundary_debug["boundary_field"]
            explicit_mask = torch.clamp(boundary_debug["source_mask"] + boundary_debug["load_mask"], min=0.0, max=1.0)
            boundary_map = boundary_field.unsqueeze(-1).unsqueeze(-1) * explicit_mask.unsqueeze(2)
            summary_all = self._masked_layer_mean(boundary_debug["summary_all"], layer_mask)
            summary_source = self._masked_layer_mean(boundary_debug["summary_source"], layer_mask)
            summary_load = self._masked_layer_mean(boundary_debug["summary_load"], layer_mask)
            propagated_hidden, boundary_context = self._encode_stage2_branch(
                tokens=tokens,
                boundary_field=boundary_field,
                summary_all=summary_all,
                summary_source=summary_source,
                summary_load=summary_load,
                layer_mask=layer_mask,
                ref_freq_emb=ref_freq_emb,
            )
        else:
            boundary_debug = self._build_port_summary(
                field_pred=local_field_pred,
                port=port,
                per_port_masks=per_port_masks,
                per_port_valid_mask=per_port_valid_mask,
                per_port_source_flags=per_port_source_flags,
                per_port_layer_mask=per_port_layer_mask,
            )
            boundary_field = boundary_debug["port_summary"]
            layer_gate = self._build_layer_port_gate(
                port=port,
                per_port_masks=per_port_masks,
                per_port_valid_mask=per_port_valid_mask,
                per_port_layer_mask=per_port_layer_mask,
            )
            if layer_gate is not None and per_port_masks is not None and per_port_masks.ndim == 4:
                layered_port_mask = (
                    per_port_masks.to(device=port.device, dtype=port.dtype).unsqueeze(1)
                    * layer_gate.unsqueeze(-1).unsqueeze(-1)
                ).sum(dim=2).clamp(0.0, 1.0)
            else:
                layered_port_mask = (port > 0.5).float()
            boundary_map = boundary_field.unsqueeze(-1).unsqueeze(-1) * layered_port_mask.unsqueeze(2)
            summary_all = self._masked_layer_mean(boundary_debug["port_summary_all"], layer_mask)
            summary_source = self._masked_layer_mean(boundary_debug["port_summary_source"], layer_mask)
            summary_load = self._masked_layer_mean(boundary_debug["port_summary_load"], layer_mask)
            propagated_hidden, boundary_context = self._encode_stage2_branch(
                tokens=tokens,
                boundary_field=boundary_field,
                summary_all=summary_all,
                summary_source=summary_source,
                summary_load=summary_load,
                layer_mask=layer_mask,
                ref_freq_emb=ref_freq_emb,
            )
        ref_token_bias = self.ref_freq_token_proj(ref_freq_emb).unsqueeze(1)
        propagated_tokens = self.propagation_token_norm(
            tokens + self.propagation_token_proj(propagated_hidden) + ref_token_bias
        )

        propagated_token_flat = propagated_tokens.reshape(bl, self.token_dim)
        boundary_map_flat = boundary_map.reshape(bl, 4, h, w)
        boundary_delta_flat = images.new_zeros((bl, 4, h, w))
        stage2_delta_flat = images.new_zeros((bl, 4, h, w))
        if num_valid > 0:
            boundary_delta_valid = self.boundary_field_adapter(boundary_map_flat[valid_layer_mask])
            boundary_delta_flat[valid_layer_mask] = boundary_delta_valid
            local_field_valid = local_field_flat[valid_layer_mask] + boundary_delta_valid
            prop_token_valid = propagated_token_flat[valid_layer_mask].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
            stage2_chunks: List[torch.Tensor] = []
            for s in range(0, num_valid, chunk_size):
                e = min(s + chunk_size, num_valid)
                stage2_chunk = self.field_propagation_refine(
                    torch.cat([local_field_valid[s:e], prop_token_valid[s:e]], dim=1)
                )
                stage2_chunks.append(stage2_chunk)
            stage2_valid = torch.cat(stage2_chunks, dim=0)
            stage2_delta_flat[valid_layer_mask] = stage2_valid

        field_flat = local_field_flat + boundary_delta_flat + stage2_delta_flat
        field_pred_raw = field_flat.reshape(b, l, 4, h, w)
        calibration_params = images.new_zeros((b, l, 8))
        field_pred_global = field_pred_raw
        if self.stage2_complex_calibration:
            field_pred_global, calibration_params = self._apply_complex_field_calibration(
                field_pred=field_pred_raw,
                propagated_hidden=propagated_hidden,
                propagated_tokens=propagated_tokens,
                boundary_field=boundary_field,
                layer_mask=layer_mask,
            )
        spatial_refine_res = min(self.stage2_spatial_refine_resolution, h, w)
        field_spatial_residual_lowres = images.new_zeros((b, l, 4, spatial_refine_res, spatial_refine_res))
        field_spatial_residual_full = images.new_zeros((b, l, 4, h, w))
        field_spatial_gate = images.new_zeros((b, l, 1))
        field_pred_spatial = field_pred_global
        if self.stage2_spatial_field_refine:
            (
                field_pred_spatial,
                field_spatial_residual_lowres,
                field_spatial_residual_full,
                field_spatial_gate,
            ) = self._apply_spatial_field_refine(
                field_pred=field_pred_global,
                images=images,
                boundary_map=boundary_map,
                propagated_hidden=propagated_hidden,
                propagated_tokens=propagated_tokens,
                boundary_field=boundary_field,
                layer_mask=layer_mask,
            )
        local_calibration_params = images.new_zeros(
            (b, l, 8, self.stage2_local_calibration_resolution, self.stage2_local_calibration_resolution)
        )
        local_calibration_params_full = images.new_zeros((b, l, 8, h, w))
        if self.stage2_local_complex_calibration:
            field_pred, local_calibration_params, local_calibration_params_full = self._apply_local_complex_field_calibration(
                field_pred=field_pred_spatial,
                boundary_map=boundary_map,
                propagated_tokens=propagated_tokens,
                layer_mask=layer_mask,
            )
        else:
            field_pred = field_pred_spatial
        field_pre_geometry_pred = field_pred
        field_geometry_residual_full = images.new_zeros((b, l, 4, h, w))
        if self.stage2_geometry_residual:
            field_pred, field_geometry_residual_full = self._apply_geometry_residual_refine(
                field_pred=field_pred,
                images=images,
                boundary_map=boundary_map,
                propagated_tokens=propagated_tokens,
                layer_mask=layer_mask,
            )
        field_pre_gain_pred = field_pred
        field_shape_pred = field_pred
        field_gain = images.new_ones((b, l, 2))
        field_gain_log = images.new_zeros((b, l, 2))
        if self.field_gain_head_enabled:
            field_pred, field_shape_pred, field_gain, field_gain_log = self._apply_field_gain_head(
                field_pred=field_pre_gain_pred,
                images=images,
                propagated_hidden=propagated_hidden,
                propagated_tokens=propagated_tokens,
                boundary_field=boundary_field,
                layer_mask=layer_mask,
            )
        field_pred_unprojected = field_pred
        field_pre_geometry_pred_unprojected = field_pre_geometry_pred
        field_pred, pec_projection_masks = self._apply_pec_projection(
            field_pred=field_pred,
            images=images,
            layer_mask=layer_mask,
        )
        field_pre_geometry_pred, pec_pre_geometry_projection_masks = self._apply_pec_projection(
            field_pred=field_pre_geometry_pred,
            images=images,
            layer_mask=layer_mask,
        )
        boundary_delta_field = boundary_delta_flat.reshape(b, l, 4, h, w)
        stage2_delta_field = stage2_delta_flat.reshape(b, l, 4, h, w)

        port_summary_out = self._build_port_summary(
            field_pred=field_pred,
            port=port,
            per_port_masks=per_port_masks,
            per_port_valid_mask=per_port_valid_mask,
            per_port_source_flags=per_port_source_flags,
            per_port_layer_mask=per_port_layer_mask,
        )
        port_summary_pre_geometry_out = self._build_port_summary(
            field_pred=field_pre_geometry_pred,
            port=port,
            per_port_masks=per_port_masks,
            per_port_valid_mask=per_port_valid_mask,
            per_port_source_flags=per_port_source_flags,
            per_port_layer_mask=per_port_layer_mask,
        )

        readout_weights = images.new_zeros((b, freqs.shape[1], l))
        s_pred: Optional[torch.Tensor] = None
        if self.predict_s:
            if self.stage2_boundary_mode == "hybrid":
                board_context_implicit, readout_weights_implicit = self._readout_stage2_context(
                    propagated_hidden=implicit_hidden,
                    boundary_context=implicit_context,
                    f_emb=f_emb,
                    layer_mask=layer_mask,
                )
                if self.stage2_freq_propagation and portwave_hidden_freq is not None and portwave_context_freq is not None:
                    board_context_portwave, readout_weights_portwave = self._readout_stage2_context_frequency(
                        propagated_hidden_freq=portwave_hidden_freq,
                        boundary_context_freq=portwave_context_freq,
                        f_emb=f_emb,
                        layer_mask=layer_mask,
                    )
                else:
                    board_context_portwave, readout_weights_portwave = self._readout_stage2_context(
                        propagated_hidden=portwave_hidden,
                        boundary_context=boundary_context,
                        f_emb=f_emb,
                        layer_mask=layer_mask,
                    )
                if self.hybrid_s_gate is None:
                    raise RuntimeError("hybrid_s_gate is disabled while predict_s=True")
                s_gate = torch.sigmoid(self.hybrid_s_gate(torch.cat([board_context_implicit, board_context_portwave], dim=-1)))
                hybrid_s_gate_map = s_gate
                board_context = (1.0 - s_gate) * board_context_implicit + s_gate * board_context_portwave
                gate_scalar = s_gate.mean(dim=-1, keepdim=True)
                readout_weights = (1.0 - gate_scalar) * readout_weights_implicit + gate_scalar * readout_weights_portwave
            else:
                if self.stage2_freq_propagation and portwave_hidden_freq is not None and portwave_context_freq is not None:
                    board_context, readout_weights = self._readout_stage2_context_frequency(
                        propagated_hidden_freq=portwave_hidden_freq,
                        boundary_context_freq=portwave_context_freq,
                        f_emb=f_emb,
                        layer_mask=layer_mask,
                    )
                else:
                    board_context, readout_weights = self._readout_stage2_context(
                        propagated_hidden=propagated_hidden,
                        boundary_context=boundary_context,
                        f_emb=f_emb,
                        layer_mask=layer_mask,
                    )
            if self.s_decoder is None:
                raise RuntimeError("s_decoder is disabled while predict_s=True")
            s_pred = self.s_decoder(torch.cat([board_context, f_emb], dim=-1))
            s_pred = s_pred * freq_mask.unsqueeze(-1).float()

        output = {
            "field_pred": field_pred,
            "field_pred_unprojected": field_pred_unprojected,
            "field_pred_raw": field_pred_raw,
            "field_pred_global": field_pred_global,
            "field_pre_geometry_pred": field_pre_geometry_pred,
            "field_pre_geometry_pred_unprojected": field_pre_geometry_pred_unprojected,
            "field_pre_gain_pred": field_pre_gain_pred,
            "field_shape_pred": field_shape_pred,
            "field_gain": field_gain,
            "field_gain_log": field_gain_log,
            "local_field_pred": local_field_pred,
            "prior_field": raw_prior_field,
            "bridge_prior_field": effective_prior_field,
            "delta_field": delta_field,
            "boundary_delta_field": boundary_delta_field,
            "stage2_delta_field": stage2_delta_field,
            "stage1_layer_tokens": tokens,
            "propagated_layer_tokens": propagated_tokens,
            "layer_tokens": propagated_tokens,
            "boundary_condition_field": boundary_field,
            "coarse_boundary_field": port_summary_out["coarse_boundary_field"],
            "per_port_field": port_summary_out["per_port_field"],
            "per_port_layer_valid": port_summary_out["per_port_layer_valid"],
            "per_port_layer_area": port_summary_out["per_port_layer_area"],
            "per_port_field_pre_geometry": port_summary_pre_geometry_out["per_port_field"],
            "per_port_layer_valid_pre_geometry": port_summary_pre_geometry_out["per_port_layer_valid"],
            "per_port_layer_area_pre_geometry": port_summary_pre_geometry_out["per_port_layer_area"],
            "port_summary": port_summary_out["port_summary"],
            "port_summary_all": port_summary_out["port_summary_all"],
            "port_summary_source": port_summary_out["port_summary_source"],
            "port_summary_load": port_summary_out["port_summary_load"],
            "boundary_summary_all": summary_all,
            "boundary_summary_source": summary_source,
            "boundary_summary_load": summary_load,
            "boundary_condition_map": boundary_map,
            "field_calibration_params": calibration_params,
            "field_local_calibration_params": local_calibration_params,
            "field_local_calibration_params_full": local_calibration_params_full,
            "field_spatial_residual_lowres": field_spatial_residual_lowres,
            "field_spatial_residual_full": field_spatial_residual_full,
            "field_spatial_gate": field_spatial_gate,
            "field_geometry_residual_full": field_geometry_residual_full,
            "pec_metal_mask": pec_projection_masks["pec_metal_mask"],
            "pec_metal_core_mask": pec_projection_masks["pec_metal_core_mask"],
            "pec_e_zero_mask": pec_projection_masks["pec_e_zero_mask"],
            "pec_e_keep_mask": pec_projection_masks["pec_e_keep_mask"],
            "pec_h_keep_mask": pec_projection_masks["pec_h_keep_mask"],
            "pec_pre_geometry_e_zero_mask": pec_pre_geometry_projection_masks["pec_e_zero_mask"],
            "pec_pre_geometry_e_keep_mask": pec_pre_geometry_projection_masks["pec_e_keep_mask"],
            "pec_pre_geometry_h_keep_mask": pec_pre_geometry_projection_masks["pec_h_keep_mask"],
            "hybrid_field_gate": hybrid_field_gate_map,
            "hybrid_s_gate": hybrid_s_gate_map,
            "layer_readout_weights": readout_weights,
        }
        if s_pred is not None:
            output["s_pred"] = s_pred
        return output
