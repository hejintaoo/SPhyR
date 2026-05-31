import argparse
import random
import csv
import datetime
import json
import math
import os
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from field_label_registry import FieldLabelResolver


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_3D_DATASET_DIR = str(PROJECT_ROOT / "dataset_le32_diff_si_link")
DEFAULT_3D_DATASET_FAMILY = "legacy_diff_link"
DEFAULT_RUN_NAME = "diff_si_link_single_family"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _config_get(config: object, key: str, default: object = None) -> object:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def predicts_s_from_config(config: object) -> bool:
    explicit = _config_get(config, "predict_s", None)
    if explicit is not None:
        return bool(explicit)
    if bool(_config_get(config, "disable_s_prediction", False)):
        return False
    task = str(_config_get(config, "prediction_task", "field_only") or "field_only").strip().lower()
    return task != "field_only"


def normalize_prediction_task_args(args: argparse.Namespace) -> argparse.Namespace:
    task = str(getattr(args, "prediction_task", "field_only") or "field_only").strip().lower()
    if task not in {"joint", "field_only"}:
        raise ValueError("--prediction_task must be one of: joint, field_only")
    if bool(getattr(args, "disable_s_prediction", False)):
        task = "field_only"
    args.prediction_task = task
    args.predict_s = task != "field_only"
    if not args.predict_s:
        # In field-only mode S is a conditioning signal, not a model output.
        args.lambda_s = 0.0
        args.lambda_direct_s = 0.0
        args.lambda_reciprocity = 0.0
        args.lambda_passivity = 0.0
        args.lambda_freq_smooth = 0.0
        args.lambda_port_proxy = 0.0
        args.lambda_field_to_s = 0.0
        args.field_s_blend = 0.0
        if str(getattr(args, "best_metric", "")) in {"val_s_rmse_complex", "s_rmse_complex"}:
            args.best_metric = "val_recon_score"
    return args


def print_runtime_info(device: torch.device) -> None:
    info = collect_runtime_info(device)
    print("=" * 72)
    print("Runtime Info")
    print("=" * 72)
    print(f"pid: {info['pid']}")
    print(f"python: {info['python']}")
    print(f"torch: {info['torch']}")
    print(f"torch_cuda_build: {info['torch_cuda_build']}")
    print(f"cuda_available: {info['cuda_available']}")
    print(f"cuda_device_count: {info['cuda_device_count']}")
    print(f"selected_device: {info['selected_device']}")
    if "+cpu" in str(torch.__version__) and device.type != "cuda":
        print("[WARN] CPU-only torch build detected. Use your .venv CUDA torch to run on GPU.")
    print("=" * 72)


def collect_runtime_info(device: torch.device) -> Dict[str, Any]:
    return {
        "pid": int(os.getpid()),
        "python": str(sys.executable),
        "torch": str(torch.__version__),
        "torch_cuda_build": str(torch.version.cuda),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "selected_device": str(device),
    }


def configure_known_warnings() -> None:
    warnings.filterwarnings(
        "ignore",
        message=r".*enable_nested_tensor is True, but self.use_nested_tensor is False.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*Torch was not compiled with flash attention.*",
        category=UserWarning,
    )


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


class TwoDFieldDataset(Dataset):
    """2D local field dataset used for stage-one local-operator pretraining."""

    def __init__(self, data_dir: str, limit: int = 0):
        base = Path(data_dir)
        candidate_files = sorted((base / "samples").glob("*.npz"))
        if not candidate_files:
            candidate_files = sorted(base.glob("*.npz"))
        if limit > 0:
            candidate_files = candidate_files[:limit]
        self.files = candidate_files
        if not self.files:
            raise FileNotFoundError(f"No .npz files found in {data_dir}")

    def __len__(self) -> int:
        return len(self.files)

    @staticmethod
    def _build_cond(data: np.lib.npyio.NpzFile) -> np.ndarray:
        freq_hz = float(data["freq_hz"]) if "freq_hz" in data else 1.0e10
        er = float(data["material_er"]) if "material_er" in data else 0.0
        loss_tan = float(data["material_loss_tan"]) if "material_loss_tan" in data else 0.0
        conductivity = float(data["material_conductivity_s_per_m"]) if "material_conductivity_s_per_m" in data else 0.0
        tdiel_m = float(data["material_tdiel_m"]) if "material_tdiel_m" in data else 0.0
        tmet_m = float(data["material_tmet_m"]) if "material_tmet_m" in data else 0.0
        family_id = float(data["family_id"]) if "family_id" in data else 0.0
        cond = np.array(
            [
                freq_hz / 2.0e10,
                er / 10.0,
                loss_tan / 0.05,
                conductivity / 6.0e7,
                tdiel_m / 5.0e-4,
                tmet_m / 1.0e-4,
                family_id / 5.0,
            ],
            dtype=np.float32,
        )
        return cond

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        data = np.load(self.files[idx], allow_pickle=True)
        geo = (data["geometry"] > 0).astype(np.float32)
        src = data["source_mask"].astype(np.float32) if "source_mask" in data else np.zeros_like(geo, dtype=np.float32)
        port = data["port_mask"].astype(np.float32) if "port_mask" in data else src
        excitation = data["excitation_mask"].astype(np.float32) if "excitation_mask" in data else src
        x = torch.from_numpy(np.stack([geo, port, excitation], axis=0))

        ez = data["fields"].astype(np.complex64)
        hy = data["hy"].astype(np.complex64)
        ez_scale = np.max(np.abs(ez)) + 1.0e-12
        hy_scale = np.max(np.abs(hy)) + 1.0e-12
        y = np.stack(
            [ez.real / ez_scale, ez.imag / ez_scale, hy.real / hy_scale, hy.imag / hy_scale],
            axis=0,
        ).astype(np.float32)
        cond = self._build_cond(data)
        return {
            "x": x,
            "y": torch.from_numpy(y),
            "cond": torch.from_numpy(cond),
        }


def normalize_dataset_family_name(name: object) -> str:
    raw = str(name or "").strip().lower()
    if not raw:
        return "legacy_diff_link"
    chars: List[str] = []
    last_us = False
    for ch in raw:
        if ch.isalnum():
            chars.append(ch)
            last_us = False
        else:
            if not last_us:
                chars.append("_")
            last_us = True
    normalized = "".join(chars).strip("_")
    return normalized or "legacy_diff_link"


def _load_index_records(index_path: Path) -> List[Dict[str, object]]:
    # INDEX MODE: the index file is the source of truth for sample membership
    # and metadata. Records whose sample files no longer exist are skipped here.
    idx = torch.load(index_path, weights_only=False, map_location="cpu")
    records = idx.get("records", [])
    dataset_root = idx.get("dataset_root", None)
    if dataset_root:
        root = Path(str(dataset_root))
    else:
        root = index_path.parent

    resolved: List[Dict[str, object]] = []
    for r in records:
        rel = r.get("file", "")
        if not rel:
            continue
        p = Path(str(rel))
        if not p.is_absolute():
            p = root / p
        if not (p.exists() and p.name.startswith("sample_") and p.suffix.lower() == ".pt"):
            continue
        item = dict(r)
        item["file_path"] = str(p.resolve())
        item["dataset_family_normalized"] = normalize_dataset_family_name(r.get("dataset_family", ""))
        resolved.append(item)
    return resolved


def _resolve_samples_from_index(index_path: Path) -> List[Path]:
    return [Path(str(r["file_path"])) for r in _load_index_records(index_path)]


def _resolve_3d_sample_files(dataset_3d_dir: str, dataset_3d_index: str = "") -> List[Path]:
    # INDEX MODE: an explicit --dataset_3d_index has highest priority.
    if dataset_3d_index:
        ip = Path(dataset_3d_index)
        if not ip.exists():
            raise FileNotFoundError(f"dataset_3d_index not found: {ip}")
        files = _resolve_samples_from_index(ip)
        if files:
            return sorted(files)
        raise FileNotFoundError(f"No sample_*.pt records found in index: {ip}")

    base = Path(dataset_3d_dir)
    if base.is_file():
        files = _resolve_samples_from_index(base)
        if files:
            return sorted(files)
        raise FileNotFoundError(f"No sample_*.pt records found in index: {base}")

    if not base.exists():
        raise FileNotFoundError(f"dataset_3d_dir not found: {base}")

    # DIRECTORY MODE: when no explicit index is provided, enumerate sample_*.pt
    # from the filesystem. For curated datasets this includes train/val/test.
    # Prefer canonical folder layout: dataset/samples/sample_*.pt
    sample_dir = base / "samples"
    files = sorted(sample_dir.glob("sample_*.pt"))
    if files:
        return files

    # then direct sample files in directory
    files = sorted(base.glob("sample_*.pt"))
    if files:
        return files

    # then curated split layout: dataset/{train,val,test}/sample_*.pt
    split_files: List[Path] = []
    for split_name in ("train", "val", "test"):
        split_dir = base / split_name
        if split_dir.exists():
            split_files.extend(sorted(split_dir.glob("sample_*.pt")))
    if split_files:
        return sorted(split_files)

    # finally try index files in directory
    for name in ("index_train.pt", "index_all.pt", "index.pt"):
        ip = base / name
        if ip.exists():
            files = _resolve_samples_from_index(ip)
            if files:
                return sorted(files)

    raise FileNotFoundError(
        f"No sample files found under {base}. Expected samples/*.pt or index_*.pt with records."
    )

def _extract_tensor_from_pt(obj: object) -> Optional[torch.Tensor]:
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj)
    if isinstance(obj, dict):
        candidate_keys = [
            "field_3d",
            "fields_3d",
            "fields",
            "field",
            "volume_field",
            "ez",
            "Ez",
        ]
        for k in candidate_keys:
            if k in obj:
                value = obj[k]
                if torch.is_tensor(value):
                    return value
                if isinstance(value, np.ndarray):
                    return torch.from_numpy(value)
    return None


def _extract_excitation_port_from_label_obj(obj: object) -> int:
    if isinstance(obj, dict):
        for key in ("label_excitation_port", "excitation_port", "port_index"):
            if key in obj:
                try:
                    return int(obj[key])
                except Exception:
                    return 0
    return 0


def _extract_reference_freq_hz_from_label_obj(obj: object) -> float:
    if isinstance(obj, dict):
        for key in ("reference_freq_hz", "label_reference_freq_hz"):
            if key in obj:
                try:
                    return float(obj[key])
                except Exception:
                    return 0.0
        for key in ("reference_freq_ghz", "label_reference_freq_ghz"):
            if key in obj:
                try:
                    return float(obj[key]) * 1.0e9
                except Exception:
                    return 0.0
    return 0.0


def _to_lchw_label(
    raw: torch.Tensor,
    num_layers: int,
    height: int,
    width: int,
    normalization: str = "raw",
) -> Optional[torch.Tensor]:
    t = raw.detach().cpu()
    if torch.is_complex(t):
        t = torch.stack([t.real, t.imag], dim=-1)
    t = t.float()

    if t.ndim == 3:
        # [L, H, W] -> [L, 1, H, W]
        if t.shape[0] == num_layers:
            t = t.unsqueeze(1)
        else:
            return None
    elif t.ndim == 4:
        # [L, C, H, W]
        if t.shape[0] == num_layers and t.shape[-2] > 1 and t.shape[-1] > 1:
            if t.shape[-2] == height and t.shape[-1] == width:
                pass
            elif t.shape[1] == height and t.shape[2] == width:
                # [L, H, W, C]
                t = t.permute(0, 3, 1, 2)
            else:
                return None
        # [C, L, H, W]
        elif t.shape[1] == num_layers and t.shape[-2] == height and t.shape[-1] == width:
            t = t.permute(1, 0, 2, 3)
        # [H, W, L, C]
        elif t.shape[2] == num_layers and t.shape[0] == height and t.shape[1] == width:
            t = t.permute(2, 3, 0, 1)
        # [L, H, W, C]
        elif t.shape[0] == num_layers and t.shape[1] == height and t.shape[2] == width:
            t = t.permute(0, 3, 1, 2)
        else:
            return None
    else:
        return None

    # Align layer count
    if t.shape[0] < num_layers:
        pad_l = num_layers - t.shape[0]
        t = torch.cat([t, torch.zeros(pad_l, t.shape[1], t.shape[2], t.shape[3])], dim=0)
    elif t.shape[0] > num_layers:
        t = t[:num_layers]

    # Align spatial size
    if t.shape[-2] != height or t.shape[-1] != width:
        t = F.interpolate(t, size=(height, width), mode="bilinear", align_corners=False)

    mode = normalize_field_label_normalization(normalization)
    if mode == "raw":
        return t
    if mode == "global":
        denom = t.abs().amax().clamp_min(1.0e-8)
        return t / denom

    # Legacy grouped normalization. This is useful for shape-only ablations,
    # but it removes the raw Ez/Hy physical scale relationship.
    if int(t.shape[1]) >= 4:
        t = t.clone()
        ez_scale = t[:, 0:2].abs().amax().clamp_min(1.0e-8)
        hy_scale = t[:, 2:4].abs().amax().clamp_min(1.0e-8)
        t[:, 0:2] = t[:, 0:2] / ez_scale
        t[:, 2:4] = t[:, 2:4] / hy_scale
        if int(t.shape[1]) > 4:
            rest_scale = t[:, 4:].abs().amax().clamp_min(1.0e-8)
            t[:, 4:] = t[:, 4:] / rest_scale
    else:
        denom = t.abs().amax().clamp_min(1.0e-8)
        t = t / denom
    return t


def normalize_field_label_normalization(mode: object) -> str:
    value = str(mode or "raw").strip().lower().replace("-", "_")
    aliases = {
        "": "raw",
        "none": "raw",
        "off": "raw",
        "false": "raw",
        "raw": "raw",
        "physical": "raw",
        "physics": "raw",
        "absolute": "raw",
        "v4": "global",
        "global": "global",
        "all": "global",
        "legacy_global": "global",
        "group": "group",
        "grouped": "group",
        "legacy": "group",
        "per_group": "group",
        "ezhy": "group",
        "ez_hy": "group",
    }
    if value not in aliases:
        raise ValueError("--field_label_normalization must be one of: raw, global, group")
    return aliases[value]


def field_label_normalization_from_config(config: object, default: str = "group") -> str:
    explicit = _config_get(config, "field_label_normalization", None)
    if explicit is not None:
        return normalize_field_label_normalization(explicit)
    legacy_bool = _config_get(config, "normalize_field_labels", None)
    if legacy_bool is not None:
        return "group" if bool(legacy_bool) else "raw"
    return normalize_field_label_normalization(default)


class TUHH3DDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str,
        field_label_dir: str = "",
        limit: int = 0,
        dataset_index: str = "",
        field_label_registry: str = "",
        dataset_family_filter: str = "",
        field_label_normalization: str = "raw",
    ):
        files = _resolve_3d_sample_files(dataset_dir, dataset_3d_index=dataset_index)
        if limit > 0:
            files = files[:limit]
        if not files:
            raise FileNotFoundError(f"No .pt files found in {dataset_dir}")

        family_filter_normalized = (
            normalize_dataset_family_name(dataset_family_filter)
            if str(dataset_family_filter or "").strip()
            else ""
        )
        self.dataset_family_filter = family_filter_normalized
        self.files: List[Path] = []
        self.field_label_dir = Path(field_label_dir) if field_label_dir else None
        self.field_label_registry = Path(field_label_registry) if field_label_registry else None
        self.field_label_normalization = normalize_field_label_normalization(field_label_normalization)
        self.label_resolver = FieldLabelResolver(
            field_label_dir=field_label_dir,
            field_label_registry=field_label_registry,
        )
        self.records: List[Dict[str, object]] = []
        self.max_layers = 0
        self.max_target_dim = 0
        self.max_freq_len = 0
        self.port_dist = Counter()
        self.target_dim_dist = Counter()
        self.freq_len_dist = Counter()
        self.family_dist = Counter()
        self.metadata_from_index_count = 0
        index_meta_by_path: Dict[Path, Dict[str, object]] = {}

        index_path: Optional[Path] = None
        if dataset_index:
            index_path = Path(dataset_index)
        else:
            candidate = Path(dataset_dir)
            if candidate.is_file():
                index_path = candidate
            elif candidate.is_dir():
                metadata_index = candidate / "index.pt"
                if metadata_index.exists():
                    # DIRECTORY MODE still gets sample membership from the filesystem,
                    # but index.pt can be used as a metadata cache for files that exist.
                    index_path = metadata_index
        if index_path is not None and index_path.exists():
            for item in _load_index_records(index_path):
                file_path = Path(str(item["file_path"])).resolve()
                index_meta_by_path[file_path] = item

        def _optional_int(value: object) -> Optional[int]:
            try:
                if value is None:
                    return None
                return int(value)
            except Exception:
                return None

        for p in files:
            meta = index_meta_by_path.get(p.resolve(), {})
            sim_id = _optional_int(meta.get("sim_id"))
            l = _optional_int(meta.get("num_layers"))
            n_ports = _optional_int(meta.get("num_ports"))
            f_len = _optional_int(meta.get("num_freqs"))
            t_dim = _optional_int(meta.get("target_dim"))
            loaded_sample: Optional[Dict[str, object]] = None
            used_index_metadata = False
            if sim_id is None or l is None or n_ports is None or f_len is None:
                loaded_sample = torch.load(p, weights_only=False, map_location="cpu")
                l = int(loaded_sample["num_layers"])
                n_ports = int(loaded_sample["num_ports"])
                f_len = int(loaded_sample["num_freqs"])
                t_dim = int(loaded_sample["targets"].shape[1])
                sim_id = int(loaded_sample["sim_id"])
            else:
                used_index_metadata = True
                if t_dim is None:
                    t_dim = int(2 * n_ports * n_ports)
            dataset_family = str(
                meta.get(
                    "dataset_family",
                    loaded_sample.get("dataset_family", "") if loaded_sample is not None else "",
                )
            )
            dataset_family_normalized = str(
                meta.get("dataset_family_normalized", normalize_dataset_family_name(dataset_family))
            )
            if family_filter_normalized and dataset_family_normalized != family_filter_normalized:
                continue
            source_sim_raw = meta.get(
                "source_sim_id",
                loaded_sample.get("source_sim_id", sim_id) if loaded_sample is not None else sim_id,
            )
            source_sim_id = int(source_sim_raw)
            if used_index_metadata:
                self.metadata_from_index_count += 1
            self.files.append(p)
            self.records.append(
                {
                    "sim_id": sim_id,
                    "source_sim_id": source_sim_id,
                    "dataset_family": dataset_family,
                    "dataset_family_normalized": dataset_family_normalized,
                    "num_layers": l,
                    "num_ports": n_ports,
                    "num_freqs": f_len,
                    "target_dim": t_dim,
                    "file_path": str(p.resolve()),
                }
            )
            self.max_layers = max(self.max_layers, l)
            self.max_target_dim = max(self.max_target_dim, t_dim)
            self.max_freq_len = max(self.max_freq_len, f_len)
            self.port_dist[n_ports] += 1
            self.target_dim_dist[t_dim] += 1
            self.freq_len_dist[f_len] += 1
            self.family_dist[dataset_family_normalized] += 1
        if not self.files:
            if family_filter_normalized:
                raise ValueError(
                    f"No .pt files in {dataset_dir} matched dataset_family_filter={family_filter_normalized}"
                )
            raise FileNotFoundError(f"No .pt files found in {dataset_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def _find_label_file(
        self,
        sim_id: int,
        *,
        source_sim_id: Optional[int] = None,
        dataset_family: object = "",
    ) -> Optional[Path]:
        return self.label_resolver.resolve(
            sim_id=sim_id,
            source_sim_id=source_sim_id,
            dataset_family=dataset_family,
        )

    def _find_label_file_for_record(self, record: Dict[str, object]) -> Optional[Path]:
        sim_id = int(record["sim_id"])
        source_sim_id = int(record.get("source_sim_id", sim_id))
        dataset_family = record.get("dataset_family_normalized", record.get("dataset_family", ""))
        return self._find_label_file(
            sim_id,
            source_sim_id=source_sim_id,
            dataset_family=dataset_family,
        )

    def _field_label_entries_for_record(self, record: Dict[str, object]) -> List[Dict[str, object]]:
        sim_id = int(record["sim_id"])
        source_sim_id = int(record.get("source_sim_id", sim_id))
        dataset_family = record.get("dataset_family_normalized", record.get("dataset_family", ""))
        return self.label_resolver.resolve_entries(
            sim_id=sim_id,
            source_sim_id=source_sim_id,
            dataset_family=dataset_family,
        )

    def _has_field_label_for_record(self, record: Dict[str, object]) -> bool:
        return bool(self._field_label_entries_for_record(record))

    def _load_field_label(
        self,
        record: Dict[str, object],
        num_layers: int,
        h: int,
        w: int,
        label_entry: Optional[Dict[str, object]] = None,
    ) -> Tuple[Optional[torch.Tensor], int, float]:
        if label_entry is not None:
            label_file = Path(str(label_entry.get("label_path", "")))
        else:
            label_file = self._find_label_file_for_record(record)
        if label_file is None:
            return None, 0, 0.0

        raw_tensor: Optional[torch.Tensor] = None
        excitation_port = 0
        reference_freq_hz = 0.0
        if label_file.suffix.lower() == ".pt":
            obj = torch.load(label_file, weights_only=False, map_location="cpu")
            raw_tensor = _extract_tensor_from_pt(obj)
            excitation_port = _extract_excitation_port_from_label_obj(obj)
            reference_freq_hz = _extract_reference_freq_hz_from_label_obj(obj)
        elif label_file.suffix.lower() == ".npz":
            data = np.load(label_file)
            keys = ["field_3d", "fields_3d", "fields", "field", "volume_field", "ez", "Ez"]
            for k in keys:
                if k in data:
                    raw_tensor = torch.from_numpy(data[k])
                    break
            if "label_excitation_port" in data:
                try:
                    excitation_port = int(data["label_excitation_port"])
                except Exception:
                    excitation_port = 0
            if "reference_freq_hz" in data:
                try:
                    reference_freq_hz = float(data["reference_freq_hz"])
                except Exception:
                    reference_freq_hz = 0.0
            elif "reference_freq_ghz" in data:
                try:
                    reference_freq_hz = float(data["reference_freq_ghz"]) * 1.0e9
                except Exception:
                    reference_freq_hz = 0.0

        if raw_tensor is None:
            return None, excitation_port, reference_freq_hz

        if label_entry is not None:
            try:
                entry_port = int(label_entry.get("label_excitation_port") or 0)
            except Exception:
                entry_port = 0
            if entry_port > 0:
                excitation_port = entry_port
            try:
                entry_ref_hz = float(label_entry.get("reference_freq_hz") or 0.0)
            except Exception:
                entry_ref_hz = 0.0
            if entry_ref_hz <= 0.0:
                try:
                    entry_ref_hz = float(label_entry.get("reference_freq_ghz") or 0.0) * 1.0e9
                except Exception:
                    entry_ref_hz = 0.0
            if entry_ref_hz > 0.0:
                reference_freq_hz = entry_ref_hz

        lchw = _to_lchw_label(
            raw_tensor,
            num_layers=num_layers,
            height=h,
            width=w,
            normalization=self.field_label_normalization,
        )
        if lchw is None:
            return None, excitation_port, reference_freq_hz
        return lchw, excitation_port, reference_freq_hz

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.get_item(idx)

    def get_item(
        self,
        idx: int,
        *,
        label_entry: Optional[Dict[str, object]] = None,
        force_no_field_label: bool = False,
        s_loss_weight: float = 1.0,
    ) -> Dict[str, object]:
        p = self.files[idx]
        d = torch.load(p, weights_only=False, map_location="cpu")
        record = self.records[idx]
        images = d["images"].float()  # (L, 3, H, W)
        scalars = d["scalars"].float()  # (L, 7)
        targets = d["targets"].float()  # (F, T)
        freqs = d["freqs"].float()  # (F,)
        conversion_meta = d.get("conversion_metadata", {})
        grid_dl_m = 1.0e-4
        grid_dx_m = 1.0e-4
        grid_dy_m = 1.0e-4
        if isinstance(conversion_meta, dict):
            try:
                grid_dl_m = float(conversion_meta.get("dl_m", grid_dl_m))
            except Exception:
                grid_dl_m = 1.0e-4
            try:
                grid_dx_m = float(conversion_meta.get("dl_x_m", conversion_meta.get("dx_m", grid_dl_m)))
            except Exception:
                grid_dx_m = grid_dl_m
            try:
                grid_dy_m = float(conversion_meta.get("dl_y_m", conversion_meta.get("dy_m", grid_dl_m)))
            except Exception:
                grid_dy_m = grid_dl_m
        if not math.isfinite(grid_dl_m) or grid_dl_m <= 0.0:
            grid_dl_m = 1.0e-4
        if not math.isfinite(grid_dx_m) or grid_dx_m <= 0.0:
            grid_dx_m = grid_dl_m
        if not math.isfinite(grid_dy_m) or grid_dy_m <= 0.0:
            grid_dy_m = grid_dl_m
        sim_id = int(d["sim_id"])
        num_ports = int(d["num_ports"])
        num_layers = int(d["num_layers"])
        h, w = int(images.shape[-2]), int(images.shape[-1])
        if force_no_field_label:
            field_label, label_excitation_port, label_reference_freq_hz = None, 0, 0.0
        else:
            field_label, label_excitation_port, label_reference_freq_hz = self._load_field_label(
                record,
                num_layers=num_layers,
                h=h,
                w=w,
                label_entry=label_entry,
            )
        if int(label_excitation_port) <= 0:
            label_excitation_port = _extract_excitation_port_from_label_obj(d)
        if float(label_reference_freq_hz) <= 0.0:
            label_reference_freq_hz = _extract_reference_freq_hz_from_label_obj(d)
        per_port_masks = d.get("per_port_masks")
        if torch.is_tensor(per_port_masks):
            per_port_masks = per_port_masks.float()
        else:
            per_port_masks = torch.zeros(num_ports, h, w, dtype=torch.float32)

        per_port_valid_flags = d.get("per_port_valid_flags")
        if torch.is_tensor(per_port_valid_flags):
            per_port_valid_flags = per_port_valid_flags.float()
        else:
            per_port_valid_flags = torch.zeros(int(per_port_masks.shape[0]), dtype=torch.float32)

        per_port_source_flags = d.get("per_port_source_flags")
        if torch.is_tensor(per_port_source_flags):
            per_port_source_flags = per_port_source_flags.float()
        else:
            per_port_source_flags = torch.zeros(int(per_port_masks.shape[0]), dtype=torch.float32)

        per_port_pair_ids = d.get("per_port_pair_ids")
        if torch.is_tensor(per_port_pair_ids):
            per_port_pair_ids = per_port_pair_ids.long()
        else:
            per_port_pair_ids = torch.full((int(per_port_masks.shape[0]),), -1, dtype=torch.long)

        per_port_array_ids = d.get("per_port_array_ids")
        if torch.is_tensor(per_port_array_ids):
            per_port_array_ids = per_port_array_ids.long()
        else:
            per_port_array_ids = torch.full((int(per_port_masks.shape[0]),), -1, dtype=torch.long)

        per_port_signal_indices = d.get("per_port_signal_indices")
        if torch.is_tensor(per_port_signal_indices):
            per_port_signal_indices = per_port_signal_indices.long()
        else:
            per_port_signal_indices = torch.full((int(per_port_masks.shape[0]),), -1, dtype=torch.long)

        per_port_direction_codes = d.get("per_port_direction_codes")
        if torch.is_tensor(per_port_direction_codes):
            per_port_direction_codes = per_port_direction_codes.long()
        else:
            per_port_direction_codes = torch.zeros((int(per_port_masks.shape[0]),), dtype=torch.long)

        per_port_xy_px = d.get("per_port_xy_px")
        if torch.is_tensor(per_port_xy_px):
            per_port_xy_px = per_port_xy_px.float()
        else:
            per_port_xy_px = torch.full((int(per_port_masks.shape[0]), 2), -1.0, dtype=torch.float32)

        route_labels = list(conversion_meta.get("route_labels", [])) if isinstance(conversion_meta, dict) else []
        per_port_layer_flags = _infer_per_port_layer_flags(
            per_port_signal_indices,
            num_ports=int(per_port_masks.shape[0]),
            num_layers=num_layers,
            route_labels=route_labels,
        )

        excitation_index = int(label_excitation_port) - 1 if int(label_excitation_port) > 0 else -1
        excitation_mask = images[:, 2].clone()
        has_explicit_excitation = False
        if 0 <= excitation_index < int(per_port_masks.shape[0]):
            if float(per_port_valid_flags[excitation_index].item()) > 0.5:
                single_port_mask = per_port_masks[excitation_index].float().clamp(0.0, 1.0)
                layer_gate = per_port_layer_flags[excitation_index, :num_layers].float().view(num_layers, 1, 1)
                layer_aware_mask = single_port_mask.unsqueeze(0) * layer_gate
                if float(layer_aware_mask.sum().item()) > 0.5:
                    excitation_mask = layer_aware_mask
                else:
                    excitation_mask = single_port_mask.unsqueeze(0).repeat(num_layers, 1, 1)
                has_explicit_excitation = True

        return {
            "images": images,
            "scalars": scalars,
            "targets": targets,
            "freqs": freqs,
            "sim_id": sim_id,
            "num_ports": num_ports,
            "num_layers": num_layers,
            "field_label": field_label,
            "per_port_masks": per_port_masks,
            "per_port_valid_flags": per_port_valid_flags,
            "per_port_source_flags": per_port_source_flags,
            "per_port_pair_ids": per_port_pair_ids,
            "per_port_array_ids": per_port_array_ids,
            "per_port_signal_indices": per_port_signal_indices,
            "per_port_direction_codes": per_port_direction_codes,
            "per_port_xy_px": per_port_xy_px,
            "per_port_layer_flags": per_port_layer_flags,
            "label_excitation_port": int(label_excitation_port),
            "label_reference_freq_hz": float(label_reference_freq_hz) if label_reference_freq_hz > 0.0 else 1.0e10,
            "has_explicit_excitation": bool(has_explicit_excitation),
            "excitation_mask": excitation_mask,
            "s_loss_weight": float(s_loss_weight),
            "grid_dl_m": float(grid_dl_m),
            "grid_dx_m": float(grid_dx_m),
            "grid_dy_m": float(grid_dy_m),
            "layer_sequence": list(d.get("layer_sequence", [])),
            "route_labels": route_labels,
        }


class FieldLabelViewDataset(Dataset):
    def __init__(
        self,
        dataset: TUHH3DDataset,
        subset_indices: List[int],
        *,
        field_view_s_loss_weight: float = 0.0,
        field_view_repeat_factor: int = 1,
        include_base_items: bool = True,
    ):
        self.dataset = dataset
        self.items: List[Tuple[int, Optional[Dict[str, object]], bool, float]] = []
        self.num_base_items = 0
        self.num_field_views = 0
        self.num_unique_field_views = 0
        self.num_labeled_base_samples = 0
        self.include_base_items = bool(include_base_items)
        self.field_view_repeat_factor = max(1, int(field_view_repeat_factor))
        for idx in subset_indices:
            record = dataset.records[int(idx)]
            entries = dataset._field_label_entries_for_record(record)  # type: ignore[attr-defined]
            if self.include_base_items:
                self.items.append((int(idx), None, True, 1.0))
                self.num_base_items += 1
            if entries:
                self.num_labeled_base_samples += 1
            for entry in entries:
                self.num_unique_field_views += 1
                for _ in range(self.field_view_repeat_factor):
                    self.items.append((int(idx), entry, False, float(field_view_s_loss_weight)))
                    self.num_field_views += 1

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        base_idx, label_entry, force_no_field_label, s_loss_weight = self.items[idx]
        return self.dataset.get_item(
            base_idx,
            label_entry=label_entry,
            force_no_field_label=force_no_field_label,
            s_loss_weight=s_loss_weight,
        )

    def sampling_stats(self) -> Dict[str, object]:
        return {
            "enabled": True,
            "mode": "field_label_views",
            "include_base_items": bool(self.include_base_items),
            "num_base_items": int(self.num_base_items),
            "num_labeled_base_samples": int(self.num_labeled_base_samples),
            "num_unique_field_views": int(self.num_unique_field_views),
            "num_field_views": int(self.num_field_views),
            "num_total_items": int(len(self.items)),
            "field_view_repeat_factor": int(self.field_view_repeat_factor),
            "effective_field_view_ratio": float(self.num_field_views / max(1, len(self.items))),
        }


class HybridCollateFn:
    """
    Top-level callable for DataLoader collation.
    Keeps Windows multiprocessing picklable when num_workers > 0.
    """

    def __init__(self, max_freq_len: int, max_target_dim: int):
        self.max_freq_len = int(max_freq_len)
        self.max_target_dim = int(max_target_dim)

    def __call__(self, samples: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        b = len(samples)
        max_l = max(int(s["images"].shape[0]) for s in samples)
        max_p = max(int(s["per_port_masks"].shape[0]) for s in samples)
        h = int(samples[0]["images"].shape[-2])
        w = int(samples[0]["images"].shape[-1])

        images = torch.zeros(b, max_l, 3, h, w, dtype=torch.float32)
        scalars = torch.zeros(b, max_l, 7, dtype=torch.float32)
        layer_mask = torch.zeros(b, max_l, dtype=torch.bool)

        targets = torch.zeros(b, self.max_freq_len, self.max_target_dim, dtype=torch.float32)
        target_mask = torch.zeros(b, self.max_freq_len, self.max_target_dim, dtype=torch.bool)
        freqs = torch.zeros(b, self.max_freq_len, dtype=torch.float32)
        freq_mask = torch.zeros(b, self.max_freq_len, dtype=torch.bool)

        field_labels = torch.zeros(b, max_l, 4, h, w, dtype=torch.float32)
        field_label_mask = torch.zeros(b, max_l, 4, 1, 1, dtype=torch.float32)
        has_field_label = torch.zeros(b, dtype=torch.bool)

        per_port_masks = torch.zeros(b, max_p, h, w, dtype=torch.float32)
        per_port_valid_mask = torch.zeros(b, max_p, dtype=torch.bool)
        per_port_source_flags = torch.zeros(b, max_p, dtype=torch.float32)
        per_port_pair_ids = torch.full((b, max_p), -1, dtype=torch.long)
        per_port_array_ids = torch.full((b, max_p), -1, dtype=torch.long)
        per_port_signal_indices = torch.full((b, max_p), -1, dtype=torch.long)
        per_port_direction_codes = torch.zeros(b, max_p, dtype=torch.long)
        per_port_xy_px = torch.full((b, max_p, 2), -1.0, dtype=torch.float32)
        per_port_layer_mask = torch.zeros(b, max_p, max_l, dtype=torch.float32)
        excitation_masks = torch.zeros(b, max_l, h, w, dtype=torch.float32)
        label_excitation_ports = torch.zeros(b, dtype=torch.long)
        label_reference_freq_hz = torch.full((b,), 1.0e10, dtype=torch.float32)
        has_explicit_excitation = torch.zeros(b, dtype=torch.bool)
        s_loss_weights = torch.ones(b, dtype=torch.float32)
        grid_dl_m = torch.full((b,), 1.0e-4, dtype=torch.float32)
        grid_dx_m = torch.full((b,), 1.0e-4, dtype=torch.float32)
        grid_dy_m = torch.full((b,), 1.0e-4, dtype=torch.float32)
        layer_sequences = []
        route_labels = []

        sim_ids = torch.zeros(b, dtype=torch.long)
        num_ports = torch.zeros(b, dtype=torch.long)
        num_layers = torch.zeros(b, dtype=torch.long)

        for i, s in enumerate(samples):
            img = s["images"]  # type: ignore[index]
            sca = s["scalars"]  # type: ignore[index]
            tgt = s["targets"]  # type: ignore[index]
            frq = s["freqs"]  # type: ignore[index]
            l = int(img.shape[0])
            f_len = int(tgt.shape[0])
            t_dim = int(tgt.shape[1])

            images[i, :l] = img
            scalars[i, :l] = sca
            layer_mask[i, :l] = True

            targets[i, :f_len, :t_dim] = tgt
            target_mask[i, :f_len, :t_dim] = True
            freqs[i, :f_len] = frq
            freq_mask[i, :f_len] = True

            sim_ids[i] = int(s["sim_id"])
            num_ports[i] = int(s["num_ports"])
            num_layers[i] = int(s["num_layers"])

            field_label = s["field_label"]  # type: ignore[index]
            if field_label is not None:
                c = min(int(field_label.shape[1]), 4)
                l2 = min(int(field_label.shape[0]), l)
                field_labels[i, :l2, :c] = field_label[:l2, :c]
                field_label_mask[i, :l2, :c] = 1.0
                has_field_label[i] = True

            ppm = s["per_port_masks"]  # type: ignore[index]
            pp = int(ppm.shape[0])
            per_port_masks[i, :pp] = ppm
            per_port_valid_mask[i, :pp] = s["per_port_valid_flags"][:pp] > 0.5  # type: ignore[index]
            per_port_source_flags[i, :pp] = s["per_port_source_flags"][:pp]  # type: ignore[index]
            per_port_pair_ids[i, :pp] = s["per_port_pair_ids"][:pp]  # type: ignore[index]
            per_port_array_ids[i, :pp] = s["per_port_array_ids"][:pp]  # type: ignore[index]
            per_port_signal_indices[i, :pp] = s["per_port_signal_indices"][:pp]  # type: ignore[index]
            per_port_direction_codes[i, :pp] = s["per_port_direction_codes"][:pp]  # type: ignore[index]
            per_port_xy_px[i, :pp] = s["per_port_xy_px"][:pp]  # type: ignore[index]
            ppl = s["per_port_layer_flags"]  # type: ignore[index]
            per_port_layer_mask[i, :pp, :l] = ppl[:pp, :l]
            excitation_masks[i, :l] = s["excitation_mask"][:l]  # type: ignore[index]
            label_excitation_ports[i] = int(s["label_excitation_port"])  # type: ignore[index]
            label_reference_freq_hz[i] = float(s.get("label_reference_freq_hz", 1.0e10))  # type: ignore[arg-type]
            has_explicit_excitation[i] = bool(s["has_explicit_excitation"])  # type: ignore[index]
            s_loss_weights[i] = float(s.get("s_loss_weight", 1.0))  # type: ignore[arg-type]
            grid_dl_m[i] = float(s.get("grid_dl_m", 1.0e-4))  # type: ignore[arg-type]
            grid_dx_m[i] = float(s.get("grid_dx_m", s.get("grid_dl_m", 1.0e-4)))  # type: ignore[arg-type]
            grid_dy_m[i] = float(s.get("grid_dy_m", s.get("grid_dl_m", 1.0e-4)))  # type: ignore[arg-type]
            layer_sequences.append(list(s.get("layer_sequence", [])))  # type: ignore[arg-type]
            route_labels.append(list(s.get("route_labels", [])))  # type: ignore[arg-type]

        return {
            "images": images,
            "scalars": scalars,
            "layer_mask": layer_mask,
            "targets": targets,
            "target_mask": target_mask.float(),
            "freqs": freqs,
            "freq_mask": freq_mask,
            "field_labels": field_labels,
            "field_label_mask": field_label_mask,
            "has_field_label": has_field_label,
            "per_port_masks": per_port_masks,
            "per_port_valid_mask": per_port_valid_mask,
            "per_port_source_flags": per_port_source_flags,
            "per_port_pair_ids": per_port_pair_ids,
            "per_port_array_ids": per_port_array_ids,
            "per_port_signal_indices": per_port_signal_indices,
            "per_port_direction_codes": per_port_direction_codes,
            "per_port_xy_px": per_port_xy_px,
            "per_port_layer_mask": per_port_layer_mask,
            "excitation_masks": excitation_masks,
            "label_excitation_ports": label_excitation_ports,
            "label_reference_freq_hz": label_reference_freq_hz,
            "has_explicit_excitation": has_explicit_excitation,
            "s_loss_weights": s_loss_weights,
            "grid_dl_m": grid_dl_m,
            "grid_dx_m": grid_dx_m,
            "grid_dy_m": grid_dy_m,
            "sim_ids": sim_ids,
            "num_ports": num_ports,
            "num_layers": num_layers,
            "layer_sequences": layer_sequences,
            "route_labels": route_labels,
        }


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = (pred - target) * mask
    denom = mask.sum().clamp_min(1.0)
    return (diff * diff).sum() / denom


def balanced_masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Per-sample MSE first, then batch average; avoids large-port samples dominating.
    sq = ((pred - target) ** 2) * mask
    num = sq.sum(dim=(1, 2))
    den = mask.sum(dim=(1, 2)).clamp_min(1.0)
    per_sample = num / den
    valid = (mask.sum(dim=(1, 2)) > 0).float()
    if sample_weight is not None:
        valid = valid * sample_weight.float().reshape(-1).clamp_min(0.0)
    denom = valid.sum()
    if float(denom.detach().item()) <= 0.0:
        return per_sample.sum() * 0.0
    return (per_sample * valid).sum() / denom.clamp_min(1.0)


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


def port_proxy_consistency_loss(
    per_port_field: torch.Tensor,
    s_true: torch.Tensor,
    freq_mask: torch.Tensor,
    num_ports: torch.Tensor,
    per_port_valid_mask: torch.Tensor,
    per_port_source_flags: torch.Tensor,
    freq_stride: int = 1,
    mode: str = "full",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    zero = per_port_field.new_tensor(0.0)
    losses: List[torch.Tensor] = []
    group_mae_vals: List[float] = []
    all_mae_vals: List[float] = []
    source_mae_vals: List[float] = []
    load_mae_vals: List[float] = []

    def _norm_vec(x: torch.Tensor) -> torch.Tensor:
        x = x.clamp_min(0.0)
        return x / x.sum().clamp_min(1.0e-8)

    def _profile_mse(
        pred_energy: torch.Tensor,
        target_energy: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        count = int(mask.sum().item())
        if count < 1:
            return zero, 0.0
        p = _norm_vec(pred_energy[mask])
        t = _norm_vec(target_energy[mask])
        diff = torch.abs(p - t)
        return torch.mean(diff * diff), float(diff.mean().detach().item())

    selected_mode = str(mode).strip().lower()
    if selected_mode not in {"group_only", "group_all", "full"}:
        selected_mode = "full"

    bsz = int(per_port_field.shape[0])
    stride = max(int(freq_stride), 1)
    for i in range(bsz):
        n = int(num_ports[i].item())
        if n <= 0:
            continue
        n = min(n, int(per_port_field.shape[2]), int(per_port_valid_mask.shape[1]), int(per_port_source_flags.shape[1]))
        if n <= 0:
            continue

        valid = per_port_valid_mask[i, :n] > 0.5
        if int(valid.sum().item()) < 2:
            continue

        idx = _sample_valid_freq_indices(freq_mask[i], stride=stride)
        if idx.numel() == 0:
            continue
        mat = _decode_s_complex_matrix(s_true[i, idx], num_ports=n)
        if mat is None or mat.numel() == 0:
            continue

        src_mask = valid & (per_port_source_flags[i, :n] > 0.5)
        if int(src_mask.sum().item()) < 1:
            src_mask = valid.clone()
        load_mask = valid & (~src_mask)

        src_idx = torch.where(src_mask)[0]
        if src_idx.numel() < 1:
            continue

        response = torch.mean(torch.abs(mat[:, :, src_idx]) ** 2, dim=(0, 2))  # (n,)
        pred_energy = torch.mean(per_port_field[i, :, :n, :].pow(2), dim=(0, 2))  # (n,)
        pred_energy = pred_energy.clamp_min(0.0)
        response = response.clamp_min(0.0)

        pred_group = torch.stack(
            [
                pred_energy[src_mask].sum(),
                pred_energy[load_mask].sum() if int(load_mask.sum().item()) > 0 else zero,
            ]
        )
        target_group = torch.stack(
            [
                response[src_mask].sum(),
                response[load_mask].sum() if int(load_mask.sum().item()) > 0 else zero,
            ]
        )
        pred_group_norm = _norm_vec(pred_group)
        target_group_norm = _norm_vec(target_group)
        group_diff = torch.abs(pred_group_norm - target_group_norm)
        group_loss = torch.mean(group_diff * group_diff)

        all_loss, all_mae = _profile_mse(pred_energy, response, valid)
        source_loss, source_mae = _profile_mse(pred_energy, response, src_mask)
        load_loss, load_mae = _profile_mse(pred_energy, response, load_mask)

        if selected_mode == "group_only":
            total_loss = group_loss
        elif selected_mode == "group_all":
            total_loss = group_loss + all_loss
        else:
            total_loss = group_loss + all_loss + 0.5 * source_loss + 0.5 * load_loss
        losses.append(total_loss)
        group_mae_vals.append(float(group_diff.mean().detach().item()))
        all_mae_vals.append(all_mae)
        source_mae_vals.append(source_mae)
        load_mae_vals.append(load_mae)

    loss = torch.stack(losses).mean() if losses else zero
    metrics = {
        "port_proxy_mode": selected_mode,
        "port_proxy_group_mae": float(np.mean(group_mae_vals)) if group_mae_vals else 0.0,
        "port_proxy_all_mae": float(np.mean(all_mae_vals)) if all_mae_vals else 0.0,
        "port_proxy_source_mae": float(np.mean(source_mae_vals)) if source_mae_vals else 0.0,
        "port_proxy_load_mae": float(np.mean(load_mae_vals)) if load_mae_vals else 0.0,
    }
    return loss, metrics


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


def _infer_per_port_layer_flags(
    per_port_signal_indices: torch.Tensor,
    *,
    num_ports: int,
    num_layers: int,
    route_labels: List[object],
) -> torch.Tensor:
    flags = torch.zeros((int(num_ports), int(num_layers)), dtype=torch.float32)
    signal_to_layers: Dict[int, List[int]] = defaultdict(list)
    for raw_label in route_labels:
        label = str(raw_label)
        tokens = label.upper().replace(":", "_").replace("-", "_").split("_")
        layer_idx: Optional[int] = None
        sig_idx: Optional[int] = None
        for token in tokens:
            if token.startswith("L") and token[1:].isdigit():
                layer_idx = int(token[1:]) - 1
            elif token.startswith("SIG") and token[3:].isdigit():
                sig_idx = int(token[3:])
        if sig_idx is None or layer_idx is None:
            continue
        if 0 <= layer_idx < int(num_layers):
            signal_to_layers[int(sig_idx)].append(int(layer_idx))

    if not signal_to_layers:
        flags[:, : int(num_layers)] = 1.0
        return flags

    for pidx in range(min(int(num_ports), int(per_port_signal_indices.shape[0]))):
        sig_idx = int(per_port_signal_indices[pidx].item())
        for layer_idx in signal_to_layers.get(sig_idx, []):
            flags[pidx, layer_idx] = 1.0
        if float(flags[pidx].sum().item()) <= 0.5:
            flags[pidx, : int(num_layers)] = 1.0
    return flags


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


def compute_s_error_metrics(
    s_pred: torch.Tensor,
    s_true: torch.Tensor,
    target_mask: torch.Tensor,
    freq_mask: torch.Tensor,
    num_ports: torch.Tensor,
) -> Dict[str, float]:
    total_sq = 0.0
    total_db_abs = 0.0
    total_count = 0.0
    db_eps = 1.0e-12

    b = int(s_pred.shape[0])
    for i in range(b):
        n = int(num_ports[i].item())
        if n <= 0:
            continue
        idx = _sample_valid_freq_indices(freq_mask[i], stride=1)
        if idx.numel() == 0:
            continue

        n_elem = n * n
        need = 2 * n_elem
        if s_pred.shape[-1] < need or s_true.shape[-1] < need or target_mask.shape[-1] < need:
            continue

        p = s_pred[i, idx, :need]
        t = s_true[i, idx, :need]
        m = (target_mask[i, idx, :need] > 0.5).reshape(idx.numel(), n_elem, 2).all(dim=-1)

        pc = torch.complex(
            p.reshape(idx.numel(), n_elem, 2)[..., 0],
            p.reshape(idx.numel(), n_elem, 2)[..., 1],
        )
        tc = torch.complex(
            t.reshape(idx.numel(), n_elem, 2)[..., 0],
            t.reshape(idx.numel(), n_elem, 2)[..., 1],
        )

        if m.sum().item() < 1:
            continue

        diff = pc - tc
        abs_sq = torch.abs(diff) ** 2
        total_sq += float(abs_sq[m].sum().item())

        p_db = 20.0 * torch.log10(torch.abs(pc).clamp_min(db_eps))
        t_db = 20.0 * torch.log10(torch.abs(tc).clamp_min(db_eps))
        total_db_abs += float(torch.abs(p_db - t_db)[m].sum().item())
        total_count += float(m.sum().item())

    if total_count < 1.0:
        return {"s_rmse_complex": 0.0, "s_mae_db": 0.0}
    rmse = float(np.sqrt(total_sq / total_count))
    mae_db = float(total_db_abs / total_count)
    return {"s_rmse_complex": rmse, "s_mae_db": mae_db}


def _field_magnitude_maps(field: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    ez_mag = torch.sqrt(field[:, :, 0].pow(2) + field[:, :, 1].pow(2) + 1.0e-8)
    hy_mag = torch.sqrt(field[:, :, 2].pow(2) + field[:, :, 3].pow(2) + 1.0e-8)
    return ez_mag, hy_mag


def _normalize_field_map_per_sample(field_map: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    masked = field_map * valid_mask
    denom = masked.reshape(masked.shape[0], -1).amax(dim=1).view(-1, 1, 1, 1).clamp_min(1.0e-8)
    return masked / denom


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


def _masked_gradient_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dx_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dx_target = target[:, :, 1:, :] - target[:, :, :-1, :]
    dx_mask = mask[:, :, 1:, :] * mask[:, :, :-1, :]
    dy_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_target = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_mask = mask[:, :, :, 1:] * mask[:, :, :, :-1]
    dz_pred = pred[:, 1:, :, :] - pred[:, :-1, :, :]
    dz_target = target[:, 1:, :, :] - target[:, :-1, :, :]
    dz_mask = mask[:, 1:, :, :] * mask[:, :-1, :, :]
    loss_x = _masked_l1_map(dx_pred, dx_target, dx_mask)
    loss_y = _masked_l1_map(dy_pred, dy_target, dy_mask)
    loss_z = _masked_l1_map(dz_pred, dz_target, dz_mask)
    return loss_x + loss_y + loss_z


def _masked_laplacian_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2] < 3 or pred.shape[-1] < 3:
        return pred.new_tensor(0.0)
    pred_lap = (
        -4.0 * pred[:, :, 1:-1, 1:-1]
        + pred[:, :, :-2, 1:-1]
        + pred[:, :, 2:, 1:-1]
        + pred[:, :, 1:-1, :-2]
        + pred[:, :, 1:-1, 2:]
    )
    target_lap = (
        -4.0 * target[:, :, 1:-1, 1:-1]
        + target[:, :, :-2, 1:-1]
        + target[:, :, 2:, 1:-1]
        + target[:, :, 1:-1, :-2]
        + target[:, :, 1:-1, 2:]
    )
    lap_mask = (
        mask[:, :, 1:-1, 1:-1]
        * mask[:, :, :-2, 1:-1]
        * mask[:, :, 2:, 1:-1]
        * mask[:, :, 1:-1, :-2]
        * mask[:, :, 1:-1, 2:]
    )
    return _masked_l1_map(pred_lap, target_lap, lap_mask)


def _masked_highpass_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    kernel_size: int = 9,
) -> torch.Tensor:
    if pred.shape[-2] < 3 or pred.shape[-1] < 3:
        return pred.new_tensor(0.0)
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    b, l, h, w = pred.shape
    flat_mask = mask.reshape(b * l, 1, h, w).float()
    active = flat_mask.sum(dim=(-1, -2, -3)) > 0.5
    if int(active.sum().item()) < 1:
        return pred.new_tensor(0.0)

    def _masked_mean(x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(b * l, 1, h, w)
        num = F.avg_pool2d(flat * flat_mask, kernel_size=k, stride=1, padding=k // 2) * float(k * k)
        den = F.avg_pool2d(flat_mask, kernel_size=k, stride=1, padding=k // 2) * float(k * k)
        return (num / den.clamp_min(1.0)).reshape(b, l, h, w)

    pred_high = (pred - _masked_mean(pred)) * mask
    target_high = (target - _masked_mean(target)) * mask
    return _masked_l1_map(pred_high, target_high, mask)


def _masked_spectral_highfreq_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    min_radius: float = 0.18,
    weight_power: float = 1.0,
) -> torch.Tensor:
    if pred.shape[-2] < 4 or pred.shape[-1] < 4:
        return pred.new_tensor(0.0)
    b, l, h, w = pred.shape
    flat_mask = mask.reshape(b * l, h, w).float()
    active = flat_mask.sum(dim=(-1, -2)) > 0.5
    if int(active.sum().item()) < 1:
        return pred.new_tensor(0.0)

    pred_flat = (pred.reshape(b * l, h, w) * flat_mask)[active]
    target_flat = (target.reshape(b * l, h, w) * flat_mask)[active]
    pred_spec = torch.fft.rfft2(pred_flat, norm="ortho")
    target_spec = torch.fft.rfft2(target_flat, norm="ortho")
    pred_mag = torch.log1p(torch.abs(pred_spec))
    target_mag = torch.log1p(torch.abs(target_spec))

    fy = torch.fft.fftfreq(h, d=1.0, device=pred.device).to(dtype=pred.dtype)
    fx = torch.fft.rfftfreq(w, d=1.0, device=pred.device).to(dtype=pred.dtype)
    radius = torch.sqrt(fy[:, None].pow(2) + fx[None, :].pow(2))
    radius = radius / radius.amax().clamp_min(1.0e-8)
    start = min(0.95, max(0.0, float(min_radius)))
    weight = ((radius - start) / max(1.0e-6, 1.0 - start)).clamp(0.0, 1.0)
    power = max(0.25, float(weight_power))
    weight = weight.pow(power)
    weight[0, 0] = 0.0
    return (torch.abs(pred_mag - target_mag) * weight).sum() / (
        weight.sum().clamp_min(1.0) * float(pred_mag.shape[0])
    )


def _masked_xstripe_profile_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    grad_weight: float = 0.5,
    min_strength: float = 0.0,
    strength_scale: float = 0.05,
) -> torch.Tensor:
    if pred.shape[-1] < 2 or pred.shape[-2] < 1:
        return pred.new_tensor(0.0)

    def _normalize_profile(profile: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        profile = profile * valid
        denom = profile.amax(dim=-1, keepdim=True).clamp_min(1.0e-8)
        return profile / denom

    col_count = mask.sum(dim=-2)
    col_valid = (col_count > 0.5).to(dtype=pred.dtype)
    if int(col_valid.sum().item()) < 1:
        return pred.new_tensor(0.0)
    pred_col = (pred * mask).sum(dim=-2) / col_count.clamp_min(1.0)
    target_col = (target * mask).sum(dim=-2) / col_count.clamp_min(1.0)
    pred_col = _normalize_profile(pred_col, col_valid)
    target_col = _normalize_profile(target_col, col_valid)
    profile_loss_layer = torch.abs(pred_col - target_col).mul(col_valid).sum(dim=-1) / col_valid.sum(
        dim=-1
    ).clamp_min(1.0)

    edge_mask = mask[:, :, :, 1:] * mask[:, :, :, :-1]
    edge_count = edge_mask.sum(dim=-2)
    edge_valid = (edge_count > 0.5).to(dtype=pred.dtype)
    pred_edge = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
    target_edge = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])
    pred_edge_col = (pred_edge * edge_mask).sum(dim=-2) / edge_count.clamp_min(1.0)
    target_edge_col = (target_edge * edge_mask).sum(dim=-2) / edge_count.clamp_min(1.0)
    pred_edge_col = _normalize_profile(pred_edge_col, edge_valid)
    target_edge_col = _normalize_profile(target_edge_col, edge_valid)
    edge_loss_layer = torch.abs(pred_edge_col - target_edge_col).mul(edge_valid).sum(dim=-1) / edge_valid.sum(
        dim=-1
    ).clamp_min(1.0)
    has_edge = (edge_valid.sum(dim=-1) > 0.5).to(dtype=pred.dtype)

    active_layer = (col_valid.sum(dim=-1) > 0.5).to(dtype=pred.dtype)
    layer_weight = active_layer
    if float(min_strength) > 0.0:
        target_profile_step = torch.abs(target_col[:, :, 1:] - target_col[:, :, :-1])
        target_strength = target_profile_step.mul(edge_valid).sum(dim=-1) / edge_valid.sum(dim=-1).clamp_min(1.0)
        scale = max(1.0e-6, float(strength_scale))
        gate = ((target_strength - float(min_strength)) / scale).clamp(0.0, 1.0).detach()
        layer_weight = layer_weight * gate
    total_layer = profile_loss_layer + float(grad_weight) * edge_loss_layer * has_edge
    if int((layer_weight > 0.0).sum().item()) < 1:
        return pred.new_tensor(0.0)
    return total_layer.mul(layer_weight).sum() / layer_weight.sum().clamp_min(1.0)


def ramp_weight(base: float, epoch: int, start_epoch: int, warmup_epochs: int) -> float:
    base = float(base)
    if epoch < int(start_epoch):
        return 0.0
    warmup_epochs = int(warmup_epochs)
    if warmup_epochs <= 0:
        return base
    progress = (int(epoch) - int(start_epoch) + 1) / float(warmup_epochs)
    return base * min(1.0, max(0.0, progress))


def field_reconstruction_terms(
    pred_field: torch.Tensor,
    gt_field: torch.Tensor,
    gt_mask: torch.Tensor,
    layer_mask: torch.Tensor,
    images: Optional[torch.Tensor] = None,
    *,
    metal_threshold: float = 0.5,
    hotspot_top_fraction: float = 0.10,
    hotspot_weight_boost: float = 4.0,
    hotspot_false_positive_weight: float = 0.10,
    hotspot_false_positive_margin: float = 0.05,
    hotspot_h_weight: float = 0.25,
    hotspot_soft_power: float = 2.0,
    highfreq_h_weight: float = 0.25,
    highpass_kernel: int = 9,
    spectral_min_radius: float = 0.18,
    spectral_weight_power: float = 1.0,
    xstripe_grad_weight: float = 0.5,
    xstripe_min_strength: float = 0.0,
    xstripe_strength_scale: float = 0.05,
    inactive_layer_threshold: float = 0.05,
    inactive_h_weight: float = 0.25,
    compute_xstripe: bool = True,
    eps: float = 1.0e-8,
) -> Dict[str, torch.Tensor]:
    mask = gt_mask.expand_as(pred_field)
    denom = mask.sum().clamp_min(1.0)
    complex_mse = ((pred_field - gt_field) ** 2 * mask).sum() / denom
    labeled = gt_mask.sum()

    pred_ez, pred_hy = _field_magnitude_maps(pred_field)
    gt_ez, gt_hy = _field_magnitude_maps(gt_field)
    layer_valid = layer_mask[:, :, None, None].float()
    ez_mask = torch.amax(gt_mask[:, :, 0:2], dim=2).squeeze(-1).squeeze(-1)[:, :, None, None].float() * layer_valid
    hy_mask = torch.amax(gt_mask[:, :, 2:4], dim=2).squeeze(-1).squeeze(-1)[:, :, None, None].float() * layer_valid
    ez_mask = ez_mask.expand_as(pred_ez)
    hy_mask = hy_mask.expand_as(pred_hy)
    pred_ez_norm = _normalize_field_map_per_sample(pred_ez, ez_mask)
    gt_ez_norm = _normalize_field_map_per_sample(gt_ez, ez_mask)
    pred_hy_norm = _normalize_field_map_per_sample(pred_hy, hy_mask)
    gt_hy_norm = _normalize_field_map_per_sample(gt_hy, hy_mask)

    mag_loss = 0.5 * (
        _masked_l1_map(pred_ez_norm, gt_ez_norm, ez_mask) + _masked_l1_map(pred_hy_norm, gt_hy_norm, hy_mask)
    )
    grad_loss = 0.5 * (
        _masked_gradient_l1(pred_ez_norm, gt_ez_norm, ez_mask)
        + _masked_gradient_l1(pred_hy_norm, gt_hy_norm, hy_mask)
    )
    corr_loss = 0.5 * (
        _masked_correlation_loss(pred_ez_norm, gt_ez_norm, ez_mask)
        + _masked_correlation_loss(pred_hy_norm, gt_hy_norm, hy_mask)
    )
    hfreq_weight = max(0.0, float(highfreq_h_weight))
    highfreq_norm = 1.0 + hfreq_weight
    laplacian_loss = (
        _masked_laplacian_l1(pred_ez_norm, gt_ez_norm, ez_mask)
        + hfreq_weight * _masked_laplacian_l1(pred_hy_norm, gt_hy_norm, hy_mask)
    ) / highfreq_norm
    highpass_loss = (
        _masked_highpass_l1(pred_ez_norm, gt_ez_norm, ez_mask, kernel_size=int(highpass_kernel))
        + hfreq_weight * _masked_highpass_l1(pred_hy_norm, gt_hy_norm, hy_mask, kernel_size=int(highpass_kernel))
    ) / highfreq_norm
    spectral_loss = (
        _masked_spectral_highfreq_l1(
            pred_ez_norm,
            gt_ez_norm,
            ez_mask,
            min_radius=float(spectral_min_radius),
            weight_power=float(spectral_weight_power),
        )
        + hfreq_weight
        * _masked_spectral_highfreq_l1(
            pred_hy_norm,
            gt_hy_norm,
            hy_mask,
            min_radius=float(spectral_min_radius),
            weight_power=float(spectral_weight_power),
        )
    ) / highfreq_norm
    if bool(compute_xstripe):
        xstripe_loss = (
            _masked_xstripe_profile_l1(
                pred_ez_norm,
                gt_ez_norm,
                ez_mask,
                grad_weight=float(xstripe_grad_weight),
                min_strength=float(xstripe_min_strength),
                strength_scale=float(xstripe_strength_scale),
            )
            + hfreq_weight
            * _masked_xstripe_profile_l1(
                pred_hy_norm,
                gt_hy_norm,
                hy_mask,
                grad_weight=float(xstripe_grad_weight),
                min_strength=float(xstripe_min_strength),
                strength_scale=float(xstripe_strength_scale),
            )
        ) / highfreq_norm
    else:
        xstripe_loss = pred_ez.new_tensor(0.0)

    nonmetal_mask = pred_ez.new_ones(pred_ez.shape)
    off_port_mask = pred_ez.new_ones(pred_ez.shape)
    if torch.is_tensor(images) and images.ndim >= 5 and images.shape[2] > 0:
        nonmetal_mask = (images[:, :, 0].to(device=pred_ez.device, dtype=pred_ez.dtype) <= float(metal_threshold)).float()
        if images.shape[2] > 1:
            off_port_mask = off_port_mask * (
                images[:, :, 1].to(device=pred_ez.device, dtype=pred_ez.dtype) <= float(metal_threshold)
            ).float()
        if images.shape[2] > 2:
            off_port_mask = off_port_mask * (
                images[:, :, 2].to(device=pred_ez.device, dtype=pred_ez.dtype) <= float(metal_threshold)
            ).float()
    nonmetal_mask = nonmetal_mask * layer_valid
    off_port_mask = off_port_mask * layer_valid
    energy_mask = ez_mask * nonmetal_mask

    energy_count = energy_mask.sum(dim=(-1, -2))
    energy_valid = energy_count > 0.5
    pred_energy_layer = (pred_ez * energy_mask).sum(dim=(-1, -2)) / energy_count.clamp_min(1.0)
    gt_energy_layer = (gt_ez * energy_mask).sum(dim=(-1, -2)) / energy_count.clamp_min(1.0)
    energy_ratio = torch.abs(torch.log((pred_energy_layer + float(eps)) / (gt_energy_layer + float(eps))))
    energy_loss = (energy_ratio * energy_valid.float()).sum() / energy_valid.float().sum().clamp_min(1.0)

    hy_energy_count = hy_mask.sum(dim=(-1, -2))
    gt_hy_energy_layer = (gt_hy * hy_mask).sum(dim=(-1, -2)) / hy_energy_count.clamp_min(1.0)
    inactive_h = max(0.0, float(inactive_h_weight))
    gt_layer_energy = gt_energy_layer + inactive_h * gt_hy_energy_layer
    sample_max_energy = gt_layer_energy.amax(dim=1, keepdim=True)
    inactive_threshold = max(0.0, float(inactive_layer_threshold))
    inactive_layer = (
        (gt_layer_energy <= sample_max_energy * inactive_threshold)
        & (sample_max_energy > float(eps))
        & energy_valid
    ).to(dtype=pred_ez.dtype)
    inactive_ez_mask = energy_mask * inactive_layer[:, :, None, None]
    inactive_hy_mask = hy_mask * inactive_layer[:, :, None, None]
    inactive_ez_loss = (
        pred_ez_norm.pow(2) * inactive_ez_mask
    ).sum() / inactive_ez_mask.sum().clamp_min(1.0)
    inactive_hy_loss = (
        pred_hy_norm.pow(2) * inactive_hy_mask
    ).sum() / inactive_hy_mask.sum().clamp_min(1.0)
    inactive_layer_loss = inactive_ez_loss + inactive_h * inactive_hy_loss

    ez_hot_weight = (1.0 + float(hotspot_weight_boost) * gt_ez_norm.detach()) * energy_mask
    hy_hot_weight = (1.0 + float(hotspot_weight_boost) * gt_hy_norm.detach()) * hy_mask
    ez_hotspot_loss = (
        (pred_ez_norm - gt_ez_norm).abs() * ez_hot_weight
    ).sum() / ez_hot_weight.sum().clamp_min(1.0)
    hy_hotspot_loss = (
        (pred_hy_norm - gt_hy_norm).abs() * hy_hot_weight
    ).sum() / hy_hot_weight.sum().clamp_min(1.0)
    hotspot_loss = ez_hotspot_loss + float(hotspot_h_weight) * hy_hotspot_loss

    hot_mask = pred_ez.new_zeros(pred_ez.shape)
    pred_hot_mask = pred_ez.new_zeros(pred_ez.shape)
    top_fraction = min(1.0, max(0.0, float(hotspot_top_fraction)))
    if top_fraction > 0.0:
        with torch.no_grad():
            for bi in range(int(pred_ez.shape[0])):
                for li in range(int(pred_ez.shape[1])):
                    valid = energy_mask[bi, li] > 0.5
                    n_valid = int(valid.sum().item())
                    if n_valid < 1:
                        continue
                    k = min(n_valid, max(1, int(math.ceil(n_valid * top_fraction))))
                    gt_vals = gt_ez_norm[bi, li][valid]
                    pred_vals = pred_ez_norm[bi, li][valid]
                    gt_thr = torch.topk(gt_vals, k, largest=True).values[-1]
                    pred_thr = torch.topk(pred_vals, k, largest=True).values[-1]
                    hot_mask[bi, li] = (valid & (gt_ez_norm[bi, li] >= gt_thr)).to(dtype=pred_ez.dtype)
                    pred_hot_mask[bi, li] = (valid & (pred_ez_norm[bi, li] >= pred_thr)).to(dtype=pred_ez.dtype)

    hotspot_core_loss = _masked_l1_map(pred_ez_norm, gt_ez_norm, hot_mask)
    non_hot_mask = energy_mask * (1.0 - hot_mask).clamp_min(0.0)
    false_mask = non_hot_mask * off_port_mask
    false_positive = F.relu(pred_ez_norm - gt_ez_norm - float(hotspot_false_positive_margin))
    hotspot_false_positive_loss = (false_positive * false_mask).sum() / false_mask.sum().clamp_min(1.0)
    hotspot_topk_loss = hotspot_core_loss + float(hotspot_false_positive_weight) * hotspot_false_positive_loss
    hotspot_intersection = (hot_mask * pred_hot_mask).sum()
    hotspot_union = ((hot_mask + pred_hot_mask) > 0.5).float().sum()
    hotspot_iou = hotspot_intersection / hotspot_union.clamp_min(1.0)
    hotspot_recall = hotspot_intersection / hot_mask.sum().clamp_min(1.0)
    soft_power = max(0.25, float(hotspot_soft_power))
    soft_target = gt_ez_norm.detach().clamp(0.0, 1.0).pow(soft_power) * energy_mask
    soft_pred = pred_ez_norm.clamp(0.0, 1.0).pow(soft_power) * energy_mask
    soft_intersection = (soft_pred * soft_target).sum()
    soft_union = (soft_pred + soft_target - soft_pred * soft_target).sum()
    hotspot_soft_iou = soft_intersection / soft_union.clamp_min(1.0)
    hotspot_soft_iou_loss = 1.0 - hotspot_soft_iou

    return {
        "complex_mse": complex_mse,
        "mag_loss": mag_loss,
        "grad_loss": grad_loss,
        "corr_loss": corr_loss,
        "laplacian_loss": laplacian_loss,
        "highpass_loss": highpass_loss,
        "spectral_loss": spectral_loss,
        "xstripe_loss": xstripe_loss,
        "energy_loss": energy_loss,
        "inactive_layer_loss": inactive_layer_loss,
        "hotspot_loss": hotspot_loss,
        "hotspot_topk_loss": hotspot_topk_loss,
        "hotspot_false_positive_loss": hotspot_false_positive_loss,
        "hotspot_soft_iou_loss": hotspot_soft_iou_loss,
        "off_port_false_bright_loss": hotspot_false_positive_loss,
        "hotspot_iou": hotspot_iou,
        "hotspot_soft_iou": hotspot_soft_iou,
        "hotspot_recall": hotspot_recall,
        "labeled": labeled,
    }


def field_gain_supervision_loss(
    pred_gain: Optional[torch.Tensor],
    gt_field: torch.Tensor,
    gt_mask: torch.Tensor,
    layer_mask: torch.Tensor,
    images: Optional[torch.Tensor] = None,
    *,
    metal_threshold: float = 0.5,
    min_gt_gain: float = 1.0e-3,
    hy_weight: float = 0.25,
    eps: float = 1.0e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    zero = gt_field.new_tensor(0.0)
    metrics = {
        "field_gain_ez_pred": 0.0,
        "field_gain_ez_gt": 0.0,
        "field_gain_ez_ratio": 0.0,
        "field_gain_hy_pred": 0.0,
        "field_gain_hy_gt": 0.0,
        "field_gain_hy_ratio": 0.0,
        "field_gain_active_layers": 0.0,
    }
    if (
        pred_gain is None
        or not torch.is_tensor(pred_gain)
        or not torch.is_tensor(gt_field)
        or not torch.is_tensor(gt_mask)
        or pred_gain.ndim != 3
        or pred_gain.shape[-1] < 2
        or gt_field.ndim != 5
        or gt_mask.ndim != 5
    ):
        return zero, metrics
    if pred_gain.shape[:2] != gt_field.shape[:2] or layer_mask.shape[:2] != gt_field.shape[:2]:
        return zero, metrics

    pred_gain = pred_gain[:, :, :2].to(device=gt_field.device, dtype=gt_field.dtype).clamp_min(float(eps))
    gt_ez, gt_hy = _field_magnitude_maps(gt_field)
    layer_valid = layer_mask[:, :, None, None].to(device=gt_field.device, dtype=gt_field.dtype)
    ez_mask = torch.amax(gt_mask[:, :, 0:2].to(device=gt_field.device, dtype=gt_field.dtype), dim=2)
    hy_mask = torch.amax(gt_mask[:, :, 2:4].to(device=gt_field.device, dtype=gt_field.dtype), dim=2)
    ez_mask = ez_mask.squeeze(-1).squeeze(-1)[:, :, None, None] * layer_valid
    hy_mask = hy_mask.squeeze(-1).squeeze(-1)[:, :, None, None] * layer_valid

    nonmetal_mask = gt_ez.new_ones(gt_ez.shape)
    if torch.is_tensor(images) and images.ndim >= 5 and images.shape[2] > 0:
        nonmetal_mask = (images[:, :, 0].to(device=gt_ez.device, dtype=gt_ez.dtype) <= float(metal_threshold)).to(
            dtype=gt_ez.dtype
        )
    ez_mask = ez_mask.expand_as(gt_ez) * nonmetal_mask
    hy_mask = hy_mask.expand_as(gt_hy) * nonmetal_mask

    def _target_rms(mag: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        count = mask.sum(dim=(-1, -2))
        rms = torch.sqrt((mag.pow(2) * mask).sum(dim=(-1, -2)) / count.clamp_min(1.0) + float(eps))
        active = count > 0.5
        return rms, active

    ez_target, ez_active = _target_rms(gt_ez, ez_mask)
    hy_target, hy_active = _target_rms(gt_hy, hy_mask)
    ez_active = ez_active & (ez_target > float(min_gt_gain))
    hy_active = hy_active & (hy_target > float(min_gt_gain))
    ez_active_f = ez_active.to(dtype=gt_field.dtype)
    hy_active_f = hy_active.to(dtype=gt_field.dtype)
    active_count = ez_active_f.sum() + hy_active_f.sum()
    weighted_count = ez_active_f.sum() + float(hy_weight) * hy_active_f.sum()
    if float(weighted_count.detach().item()) <= 0.0:
        return zero, metrics

    ez_log_ratio = torch.abs(torch.log((pred_gain[:, :, 0] + float(eps)) / (ez_target + float(eps))))
    hy_log_ratio = torch.abs(torch.log((pred_gain[:, :, 1] + float(eps)) / (hy_target + float(eps))))
    loss = (ez_log_ratio * ez_active_f).sum() + float(hy_weight) * (hy_log_ratio * hy_active_f).sum()
    loss = loss / weighted_count.clamp_min(1.0e-6)

    ez_denom = ez_active_f.sum().clamp_min(1.0)
    hy_denom = hy_active_f.sum().clamp_min(1.0)
    ez_pred_mean = (pred_gain[:, :, 0] * ez_active_f).sum() / ez_denom
    ez_gt_mean = (ez_target * ez_active_f).sum() / ez_denom
    hy_pred_mean = (pred_gain[:, :, 1] * hy_active_f).sum() / hy_denom
    hy_gt_mean = (hy_target * hy_active_f).sum() / hy_denom
    metrics.update(
        {
            "field_gain_ez_pred": float(ez_pred_mean.detach().item()),
            "field_gain_ez_gt": float(ez_gt_mean.detach().item()),
            "field_gain_ez_ratio": float(((ez_pred_mean + float(eps)) / (ez_gt_mean + float(eps))).detach().item()),
            "field_gain_hy_pred": float(hy_pred_mean.detach().item()),
            "field_gain_hy_gt": float(hy_gt_mean.detach().item()),
            "field_gain_hy_ratio": float(((hy_pred_mean + float(eps)) / (hy_gt_mean + float(eps))).detach().item()),
            "field_gain_active_layers": float(active_count.detach().item()),
        }
    )
    return loss, metrics


def port_modal_drive_loss(
    field_pred: torch.Tensor,
    boundary_condition_map: torch.Tensor,
    excitation_masks: torch.Tensor,
    layer_mask: torch.Tensor,
    *,
    dilation_px: int = 2,
    energy_floor: float = 0.02,
    hy_weight: float = 0.25,
    amplitude_mode: str = "raw",
    eps: float = 1.0e-8,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    zero = field_pred.new_tensor(0.0)
    metrics = {
        "port_drive_ez_loss": 0.0,
        "port_drive_hy_loss": 0.0,
        "port_drive_active_px": 0.0,
        "port_source_energy": 0.0,
        "port_drive_ez_pred_rms": 0.0,
        "port_drive_ez_target_rms": 0.0,
        "port_drive_ez_scale": 0.0,
        "port_drive_hy_pred_rms": 0.0,
        "port_drive_hy_target_rms": 0.0,
        "port_drive_hy_scale": 0.0,
    }
    if (
        not torch.is_tensor(boundary_condition_map)
        or not torch.is_tensor(excitation_masks)
        or excitation_masks.ndim != 4
        or boundary_condition_map.ndim != 5
    ):
        return zero, zero, metrics

    b, l, _, h, w = field_pred.shape
    if excitation_masks.shape[0] != b or excitation_masks.shape[1] != l:
        return zero, zero, metrics
    if excitation_masks.shape[-2:] != (h, w) or boundary_condition_map.shape[-2:] != (h, w):
        return zero, zero, metrics

    drive_mask = excitation_masks.to(device=field_pred.device, dtype=field_pred.dtype).clamp(0.0, 1.0)
    dilation_px = max(0, int(dilation_px))
    if dilation_px > 0:
        kernel = 2 * dilation_px + 1
        drive_mask = F.max_pool2d(
            drive_mask.reshape(b * l, 1, h, w),
            kernel_size=kernel,
            stride=1,
            padding=dilation_px,
        ).reshape(b, l, h, w)
    drive_mask = (drive_mask > 0.0).float() * layer_mask[:, :, None, None].to(
        device=field_pred.device,
        dtype=field_pred.dtype,
    )
    active_px = drive_mask.sum()
    if float(active_px.detach().item()) < 1.0:
        return zero, zero, metrics

    mode = str(amplitude_mode).strip().lower()
    if mode not in {"rms_match", "normalized", "raw"}:
        mode = "raw"

    def _pair_loss(
        pred_pair: torch.Tensor,
        target_pair: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pair_mask = drive_mask[:, :, None]
        expanded = pair_mask.expand_as(pred_pair)
        denom = expanded.sum(dim=(2, 3, 4), keepdim=True).clamp_min(1.0)
        pred_rms = torch.sqrt((pred_pair.pow(2) * expanded).sum(dim=(2, 3, 4), keepdim=True) / denom + float(eps))
        target_rms = torch.sqrt(
            (target_pair.pow(2) * expanded).sum(dim=(2, 3, 4), keepdim=True) / denom + float(eps)
        )
        target_valid = (target_rms > math.sqrt(float(eps)) * 10.0).to(dtype=pred_pair.dtype)

        if mode == "raw":
            pred_used = pred_pair
            target_used = target_pair
            scale = torch.ones_like(target_rms)
        elif mode == "normalized":
            pred_used = pred_pair / pred_rms.detach().clamp_min(float(eps))
            target_used = target_pair / target_rms.clamp_min(float(eps))
            scale = pred_rms.detach() / target_rms.clamp_min(float(eps))
        else:
            # boundary_condition_map is a normalized constant-mode proxy, so
            # match its local RMS to the current prediction and let the energy
            # floor / GT field terms carry absolute amplitude supervision.
            scale = pred_rms.detach() / target_rms.clamp_min(float(eps))
            pred_used = pred_pair
            target_used = target_pair * scale

        weight = expanded * target_valid
        if float(weight.sum().detach().item()) < 1.0:
            return zero, pred_rms.detach(), target_rms.detach(), scale.detach()
        loss = ((pred_used - target_used).pow(2) * weight).sum() / weight.sum().clamp_min(1.0)
        return loss, pred_rms.detach(), target_rms.detach(), scale.detach()

    ez_loss, ez_pred_rms, ez_target_rms, ez_scale = _pair_loss(
        field_pred[:, :, 0:2],
        boundary_condition_map[:, :, 0:2],
    )
    hy_loss, hy_pred_rms, hy_target_rms, hy_scale = _pair_loss(
        field_pred[:, :, 2:4],
        boundary_condition_map[:, :, 2:4],
    )
    drive_loss = ez_loss + float(hy_weight) * hy_loss

    ez_mag = torch.sqrt(field_pred[:, :, 0].pow(2) + field_pred[:, :, 1].pow(2) + float(eps))
    active_px_layer = drive_mask.sum(dim=(-1, -2))
    active_layer = active_px_layer > 0.5
    source_energy_layer = (
        (ez_mag * drive_mask).sum(dim=(-1, -2)) / active_px_layer.clamp_min(1.0)
    )
    source_energy = (
        (source_energy_layer * active_layer.float()).sum()
        / active_layer.float().sum().clamp_min(1.0)
    )
    floor_loss_layer = F.relu(field_pred.new_tensor(float(energy_floor)) - source_energy_layer)
    floor_loss = (
        (floor_loss_layer * active_layer.float()).sum()
        / active_layer.float().sum().clamp_min(1.0)
    )

    metrics.update(
        {
            "port_drive_ez_loss": float(ez_loss.detach().item()),
            "port_drive_hy_loss": float(hy_loss.detach().item()),
            "port_drive_active_px": float(active_px.detach().item()),
            "port_source_energy": float(source_energy.detach().item()),
            "port_drive_ez_pred_rms": float(ez_pred_rms.mean().item()),
            "port_drive_ez_target_rms": float(ez_target_rms.mean().item()),
            "port_drive_ez_scale": float(ez_scale.mean().item()),
            "port_drive_hy_pred_rms": float(hy_pred_rms.mean().item()),
            "port_drive_hy_target_rms": float(hy_target_rms.mean().item()),
            "port_drive_hy_scale": float(hy_scale.mean().item()),
        }
    )
    return drive_loss, floor_loss, metrics


def source_energy_match_loss(
    pred_field: torch.Tensor,
    gt_field: torch.Tensor,
    gt_mask: torch.Tensor,
    excitation_masks: torch.Tensor,
    layer_mask: torch.Tensor,
    *,
    dilation_px: int = 4,
    min_gt_energy: float = 1.0e-6,
    eps: float = 1.0e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    zero = pred_field.new_tensor(0.0)
    metrics = {
        "source_energy_match_pred": 0.0,
        "source_energy_match_gt": 0.0,
        "source_energy_match_ratio": 0.0,
        "source_energy_match_active_layers": 0.0,
        "source_energy_match_active_px": 0.0,
    }
    if (
        not torch.is_tensor(gt_field)
        or not torch.is_tensor(gt_mask)
        or not torch.is_tensor(excitation_masks)
        or gt_field.shape[:2] != pred_field.shape[:2]
        or gt_mask.shape[:2] != pred_field.shape[:2]
        or excitation_masks.shape[:2] != pred_field.shape[:2]
    ):
        return zero, metrics

    b, l, _, h, w = pred_field.shape
    if gt_field.shape[-2:] != (h, w) or excitation_masks.shape[-2:] != (h, w):
        return zero, metrics

    source_mask = excitation_masks.to(device=pred_field.device, dtype=pred_field.dtype).clamp(0.0, 1.0)
    dilation_px = max(0, int(dilation_px))
    if dilation_px > 0:
        kernel = 2 * dilation_px + 1
        source_mask = F.max_pool2d(
            source_mask.reshape(b * l, 1, h, w),
            kernel_size=kernel,
            stride=1,
            padding=dilation_px,
        ).reshape(b, l, h, w)
    source_mask = (source_mask > 0.0).float()

    ez_label_mask = torch.amax(gt_mask[:, :, 0:2].to(device=pred_field.device, dtype=pred_field.dtype), dim=2)
    if ez_label_mask.ndim == 4:
        ez_label_mask = ez_label_mask.expand(-1, -1, h, w)
    layer_valid = layer_mask[:, :, None, None].to(device=pred_field.device, dtype=pred_field.dtype)
    source_mask = source_mask * ez_label_mask * layer_valid

    active_px_layer = source_mask.sum(dim=(-1, -2))
    if float(active_px_layer.sum().detach().item()) < 1.0:
        return zero, metrics

    pred_ez, _ = _field_magnitude_maps(pred_field)
    gt_ez, _ = _field_magnitude_maps(gt_field.to(device=pred_field.device, dtype=pred_field.dtype))
    pred_energy_layer = (pred_ez * source_mask).sum(dim=(-1, -2)) / active_px_layer.clamp_min(1.0)
    gt_energy_layer = (gt_ez * source_mask).sum(dim=(-1, -2)) / active_px_layer.clamp_min(1.0)
    active_layer = (active_px_layer > 0.5) & (gt_energy_layer > float(min_gt_energy))
    active_layer_weight = active_layer.float()
    gt_weight = gt_energy_layer.detach().clamp_min(0.0) * active_layer_weight
    if float(gt_weight.sum().detach().item()) <= float(eps):
        return zero, metrics

    log_ratio = torch.abs(torch.log((pred_energy_layer + float(eps)) / (gt_energy_layer + float(eps))))
    loss = (log_ratio * gt_weight).sum() / gt_weight.sum().clamp_min(float(eps))
    pred_mean = (pred_energy_layer * gt_weight).sum() / gt_weight.sum().clamp_min(float(eps))
    gt_mean = (gt_energy_layer * gt_weight).sum() / gt_weight.sum().clamp_min(float(eps))
    ratio = (pred_mean + float(eps)) / (gt_mean + float(eps))
    metrics.update(
        {
            "source_energy_match_pred": float(pred_mean.detach().item()),
            "source_energy_match_gt": float(gt_mean.detach().item()),
            "source_energy_match_ratio": float(ratio.detach().item()),
            "source_energy_match_active_layers": float(active_layer_weight.sum().detach().item()),
            "source_energy_match_active_px": float((active_px_layer * active_layer_weight).sum().detach().item()),
        }
    )
    return loss, metrics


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


def port_power_flow_loss(
    field_pred: torch.Tensor,
    boundary_condition_map: torch.Tensor,
    layer_mask: torch.Tensor,
    *,
    amplitude_mode: str = "normalized",
    sign_weight: float = 0.25,
    eps: float = 1.0e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    zero = field_pred.new_tensor(0.0)
    metrics = {
        "port_power_profile_loss": 0.0,
        "port_power_sign_loss": 0.0,
        "port_power_active_px": 0.0,
        "port_power_target_rms": 0.0,
        "port_power_pred_rms": 0.0,
    }
    if (
        not torch.is_tensor(boundary_condition_map)
        or boundary_condition_map.ndim != 5
        or field_pred.shape != boundary_condition_map.shape
        or field_pred.shape[2] < 4
    ):
        return zero, metrics

    active = (boundary_condition_map.abs().sum(dim=2) > 1.0e-8).to(dtype=field_pred.dtype)
    active = active * layer_mask[:, :, None, None].to(device=field_pred.device, dtype=field_pred.dtype)
    active_px = active.sum()
    if float(active_px.detach().item()) < 1.0:
        return zero, metrics

    pred_power = field_pred[:, :, 0] * field_pred[:, :, 2] + field_pred[:, :, 1] * field_pred[:, :, 3]
    target_power = (
        boundary_condition_map[:, :, 0] * boundary_condition_map[:, :, 2]
        + boundary_condition_map[:, :, 1] * boundary_condition_map[:, :, 3]
    )

    denom = active.sum(dim=(-1, -2), keepdim=True).clamp_min(1.0)
    pred_rms = torch.sqrt((pred_power.pow(2) * active).sum(dim=(-1, -2), keepdim=True) / denom + float(eps))
    target_rms = torch.sqrt((target_power.pow(2) * active).sum(dim=(-1, -2), keepdim=True) / denom + float(eps))
    target_valid = (target_rms > math.sqrt(float(eps)) * 10.0).to(dtype=field_pred.dtype)
    valid_weight = active * target_valid
    if float(valid_weight.sum().detach().item()) < 1.0:
        return zero, metrics

    mode = str(amplitude_mode).strip().lower()
    if mode not in {"raw", "normalized", "rms_match"}:
        mode = "normalized"
    if mode == "raw":
        pred_used = pred_power
        target_used = target_power
    elif mode == "rms_match":
        pred_used = pred_power
        target_used = target_power * (pred_rms.detach() / target_rms.clamp_min(float(eps)))
    else:
        pred_used = pred_power / pred_rms.detach().clamp_min(float(eps))
        target_used = target_power / target_rms.clamp_min(float(eps))

    profile_loss = ((pred_used - target_used).pow(2) * valid_weight).sum() / valid_weight.sum().clamp_min(1.0)
    target_sign = torch.sign(target_used.detach())
    sign_mask = valid_weight * (target_used.detach().abs() > 0.05).to(dtype=field_pred.dtype)
    if float(sign_mask.sum().detach().item()) >= 1.0:
        sign_loss = (F.relu(-pred_used * target_sign) * sign_mask).sum() / sign_mask.sum().clamp_min(1.0)
    else:
        sign_loss = zero
    loss = profile_loss + float(sign_weight) * sign_loss
    metrics.update(
        {
            "port_power_profile_loss": float(profile_loss.detach().item()),
            "port_power_sign_loss": float(sign_loss.detach().item()),
            "port_power_active_px": float(active_px.detach().item()),
            "port_power_target_rms": float(target_rms.mean().detach().item()),
            "port_power_pred_rms": float(pred_rms.mean().detach().item()),
        }
    )
    return loss, metrics


def layer_flux_continuity_loss(
    field: torch.Tensor,
    images: torch.Tensor,
    scalars: torch.Tensor,
    layer_mask: torch.Tensor,
    *,
    metal_threshold: float = 0.5,
    scale_floor: float = 0.05,
) -> torch.Tensor:
    # Approximate dielectric-interface continuity for normal electric flux:
    # eps_c * Ez should vary smoothly between adjacent non-metal regions. This
    # is intentionally masked away from copper/ports/sources, so copper planes
    # are allowed to block layer-to-layer propagation.
    if field.shape[1] < 2 or field.shape[2] < 2:
        return field.new_tensor(0.0)
    interior = _layer_image_mask(
        images,
        layer_mask,
        metal_threshold=metal_threshold,
        require_nonmetal=True,
        exclude_ports=True,
        exclude_sources=True,
    )
    pair_mask = interior[:, :-1] * interior[:, 1:]
    valid_layers = (layer_mask[:, :-1] & layer_mask[:, 1:]).to(device=field.device, dtype=field.dtype)
    pair_mask = pair_mask * valid_layers[:, :, None, None]
    if float(pair_mask.sum().detach().item()) < 1.0:
        return field.new_tensor(0.0)

    er = scalars[:, :, 2].to(device=field.device, dtype=field.dtype).clamp(1.0, 30.0)
    loss_tan = scalars[:, :, 3].to(device=field.device, dtype=field.dtype).clamp(0.0, 1.0)
    eps_re = er
    eps_im = -er * loss_tan
    e_re = field[:, :, 0]
    e_im = field[:, :, 1]
    d_re = eps_re[:, :, None, None] * e_re - eps_im[:, :, None, None] * e_im
    d_im = eps_re[:, :, None, None] * e_im + eps_im[:, :, None, None] * e_re
    diff_re = d_re[:, :-1] - d_re[:, 1:]
    diff_im = d_im[:, :-1] - d_im[:, 1:]
    mag0 = d_re[:, :-1].pow(2) + d_im[:, :-1].pow(2)
    mag1 = d_re[:, 1:].pow(2) + d_im[:, 1:].pow(2)
    scale = torch.sqrt(mag0 + mag1 + 1.0e-12).detach().clamp_min(float(scale_floor))
    if scalars.shape[-1] > 1:
        thickness = scalars[:, :, 1].to(device=field.device, dtype=field.dtype).clamp_min(1.0e-9)
        pair_thickness = 0.5 * (thickness[:, :-1] + thickness[:, 1:])
        mean_thickness = (
            (pair_thickness * valid_layers).sum(dim=1, keepdim=True)
            / valid_layers.sum(dim=1, keepdim=True).clamp_min(1.0)
        ).clamp_min(1.0e-9)
        thickness_weight = (mean_thickness / pair_thickness).clamp(0.25, 4.0)
        pair_mask = pair_mask * thickness_weight[:, :, None, None]
    residual = torch.sqrt(diff_re.pow(2) + diff_im.pow(2) + 1.0e-12) / scale
    return (residual * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)


def field_calibration_regularization(
    calibration_params: torch.Tensor,
    layer_mask: torch.Tensor,
) -> torch.Tensor:
    if calibration_params.numel() == 0:
        return calibration_params.new_tensor(0.0)
    weights = layer_mask.float()
    while weights.ndim < calibration_params.ndim:
        weights = weights.unsqueeze(-1)
    weights = weights.expand_as(calibration_params)
    return (calibration_params.pow(2) * weights).sum() / weights.sum().clamp_min(1.0)


def laplacian_smoothness_loss(field: torch.Tensor, layer_mask: torch.Tensor) -> torch.Tensor:
    # field: (B, L, C, H, W)
    if field.shape[-2] < 3 or field.shape[-1] < 3:
        return field.new_tensor(0.0)
    valid = layer_mask[:, :, None, None, None].float().expand_as(field)
    center = field[:, :, :, 1:-1, 1:-1]
    lap = (
        -4.0 * center
        + field[:, :, :, :-2, 1:-1]
        + field[:, :, :, 2:, 1:-1]
        + field[:, :, :, 1:-1, :-2]
        + field[:, :, :, 1:-1, 2:]
    )
    mask = (
        valid[:, :, :, 1:-1, 1:-1]
        * valid[:, :, :, :-2, 1:-1]
        * valid[:, :, :, 2:, 1:-1]
        * valid[:, :, :, 1:-1, :-2]
        * valid[:, :, :, 1:-1, 2:]
    )
    if float(mask.sum().item()) < 1.0:
        return field.new_tensor(0.0)
    return (lap.abs() * mask).sum() / mask.sum().clamp_min(1.0)


def local_calibration_smoothness_loss(
    calibration_params: torch.Tensor,
    layer_mask: torch.Tensor,
) -> torch.Tensor:
    if calibration_params.numel() == 0:
        return calibration_params.new_tensor(0.0)
    tv_term = smoothness_loss(calibration_params, layer_mask)
    lap_term = laplacian_smoothness_loss(calibration_params, layer_mask)
    return tv_term + 0.5 * lap_term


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


def _dilate_layer_mask(mask: torch.Tensor, dilation_px: int) -> torch.Tensor:
    if int(dilation_px) <= 0:
        return mask.clamp(0.0, 1.0)
    if mask.ndim != 4:
        return mask
    b, l, h, w = mask.shape
    k = int(dilation_px) * 2 + 1
    pooled = F.max_pool2d(mask.reshape(b * l, 1, h, w).float(), kernel_size=k, stride=1, padding=int(dilation_px))
    return pooled.reshape(b, l, h, w).clamp(0.0, 1.0)


def geometry_shape_regularization_loss(
    field: torch.Tensor,
    images: torch.Tensor,
    excitation_masks: torch.Tensor,
    layer_mask: torch.Tensor,
    *,
    metal_threshold: float = 0.5,
    roi_dilation_px: int = 3,
    source_dilation_px: int = 4,
    source_focus_margin: float = 0.10,
    hy_weight: float = 0.25,
    eps: float = 1.0e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    zero = field.new_tensor(0.0)
    metrics = {
        "roi_outside_active_px": 0.0,
        "source_focus_active_layers": 0.0,
        "metal_e_suppression_active_px": 0.0,
        "roi_smooth_active_px": 0.0,
    }
    if (
        not torch.is_tensor(images)
        or not torch.is_tensor(excitation_masks)
        or images.ndim != 5
        or excitation_masks.ndim != 4
        or field.ndim != 5
        or images.shape[:2] != field.shape[:2]
        or excitation_masks.shape[:2] != field.shape[:2]
        or images.shape[-2:] != field.shape[-2:]
        or excitation_masks.shape[-2:] != field.shape[-2:]
    ):
        return zero, zero, zero, zero, metrics

    valid = layer_mask[:, :, None, None].to(device=field.device, dtype=field.dtype)
    metal = (images[:, :, 0].to(device=field.device, dtype=field.dtype) > float(metal_threshold)).float()
    port = (
        (images[:, :, 1].to(device=field.device, dtype=field.dtype) > float(metal_threshold)).float()
        if images.shape[2] > 1
        else torch.zeros_like(metal)
    )
    source_img = (
        (images[:, :, 2].to(device=field.device, dtype=field.dtype) > float(metal_threshold)).float()
        if images.shape[2] > 2
        else torch.zeros_like(metal)
    )
    source_exc = excitation_masks.to(device=field.device, dtype=field.dtype).clamp(0.0, 1.0)
    source = torch.maximum(source_img, source_exc)

    roi_seed = torch.maximum(torch.maximum(metal, port), source) * valid
    roi = _dilate_layer_mask(roi_seed, int(roi_dilation_px)) * valid
    source_roi = _dilate_layer_mask(source * valid, int(source_dilation_px)) * valid

    ez_mag, hy_mag = _field_magnitude_maps(field)
    mag = (ez_mag + float(hy_weight) * hy_mag) * valid
    denom = mag.reshape(mag.shape[0], mag.shape[1], -1).amax(dim=-1).view(mag.shape[0], mag.shape[1], 1, 1)
    mag_norm = mag / denom.clamp_min(float(eps))
    ez_norm = ez_mag * valid / denom.clamp_min(float(eps))

    outside = (1.0 - roi).clamp_min(0.0) * valid
    outside_count = outside.sum()
    roi_outside_loss = (mag_norm * outside).sum() / outside_count.clamp_min(1.0)

    source_count = source_roi.sum(dim=(-1, -2))
    bg_mask = (1.0 - source_roi).clamp_min(0.0) * valid
    bg_count = bg_mask.sum(dim=(-1, -2))
    active_source = (source_count > 0.5) & (bg_count > 0.5)
    source_mean = (mag_norm * source_roi).sum(dim=(-1, -2)) / source_count.clamp_min(1.0)
    bg_mean = (mag_norm * bg_mask).sum(dim=(-1, -2)) / bg_count.clamp_min(1.0)
    focus_layer_loss = F.relu(bg_mean + float(source_focus_margin) - source_mean)
    if int(active_source.sum().item()) > 0:
        source_focus_loss = (focus_layer_loss * active_source.float()).sum() / active_source.float().sum().clamp_min(1.0)
    else:
        source_focus_loss = zero

    metal_core = metal * (1.0 - port).clamp_min(0.0) * (1.0 - source).clamp_min(0.0) * valid
    metal_e_count = metal_core.sum()
    metal_e_suppression_loss = (ez_norm * metal_core).sum() / metal_e_count.clamp_min(1.0)

    outside_dx = outside[:, :, 1:, :] * outside[:, :, :-1, :]
    outside_dy = outside[:, :, :, 1:] * outside[:, :, :, :-1]
    dx = (mag_norm[:, :, 1:, :] - mag_norm[:, :, :-1, :]).abs()
    dy = (mag_norm[:, :, :, 1:] - mag_norm[:, :, :, :-1]).abs()
    roi_smooth_loss = 0.5 * (
        (dx * outside_dx).sum() / outside_dx.sum().clamp_min(1.0)
        + (dy * outside_dy).sum() / outside_dy.sum().clamp_min(1.0)
    )

    metrics.update(
        {
            "roi_outside_active_px": float(outside_count.detach().item()),
            "source_focus_active_layers": float(active_source.float().sum().detach().item()),
            "metal_e_suppression_active_px": float(metal_e_count.detach().item()),
            "roi_smooth_active_px": float((outside_dx.sum() + outside_dy.sum()).detach().item()),
        }
    )
    return roi_outside_loss, source_focus_loss, metal_e_suppression_loss, roi_smooth_loss, metrics


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def compute_s_supervision_weights(args: argparse.Namespace, epoch: int) -> Tuple[float, float, float]:
    """Split the S budget between the direct decoder and field-closed modal path."""
    lambda_s = float(getattr(args, "lambda_s", 0.0))
    lambda_direct_s = float(getattr(args, "lambda_direct_s", 0.0))
    lambda_field_to_s = float(getattr(args, "lambda_field_to_s", 0.0))
    readout_source = str(getattr(args, "s_readout_source", "direct") or "direct").strip().lower()
    if readout_source == "field":
        target_blend = 1.0
    else:
        target_blend = min(1.0, max(0.0, float(getattr(args, "field_s_blend", 0.0))))

    warmup = max(0, int(getattr(args, "field_s_head_warmup_epochs", 0)))
    if warmup > 0:
        progress = min(1.0, max(0.0, float(epoch)) / float(warmup))
    else:
        progress = 1.0
    field_blend = target_blend * progress
    direct_weight = lambda_direct_s + lambda_s * (1.0 - field_blend)
    field_weight = lambda_field_to_s + lambda_s * field_blend
    return float(direct_weight), float(field_weight), float(field_blend)


def prepare_s_closure_excitation_batch(
    batch: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    epoch: int,
    step: int,
    is_train: bool,
) -> Dict[str, float]:
    """
    Give unlabeled/base samples a concrete excitation port for field->S closure.

    Field supervision views already carry their true excitation port. Base samples
    normally only have the full port map, which lets the direct S decoder learn
    without forcing a single source-conditioned internal field. This helper picks
    a valid port and rewrites the excitation mask so the modal projection loss can
    compare the predicted field against the corresponding S column.
    """
    mode = str(getattr(args, "s_closure_pseudo_excitation", "none") or "none").strip().lower()
    valid_modes = {"none", "first", "source", "cyclic", "random"}
    if mode not in valid_modes:
        raise ValueError(f"Unsupported --s_closure_pseudo_excitation: {mode}")

    label_ports = batch.get("label_excitation_ports")
    excitation_masks = batch.get("excitation_masks")
    per_port_masks = batch.get("per_port_masks")
    per_port_valid_mask = batch.get("per_port_valid_mask")
    per_port_layer_mask = batch.get("per_port_layer_mask")
    num_ports = batch.get("num_ports")
    layer_mask = batch.get("layer_mask")
    images = batch.get("images")
    explicit = batch.get("has_explicit_excitation")
    if (
        not torch.is_tensor(label_ports)
        or not torch.is_tensor(excitation_masks)
        or not torch.is_tensor(per_port_masks)
        or not torch.is_tensor(per_port_valid_mask)
        or not torch.is_tensor(num_ports)
        or not torch.is_tensor(layer_mask)
    ):
        return {"s_closure_active_samples": 0.0, "s_closure_pseudo_samples": 0.0}

    label_ports = label_ports.clone()
    excitation_masks = excitation_masks.clone()
    if torch.is_tensor(explicit):
        active = explicit.bool().clone() & (label_ports > 0)
    else:
        active = label_ports > 0

    label_ref = batch.get("label_reference_freq_hz")
    if torch.is_tensor(label_ref):
        label_ref = label_ref.clone()
    default_ref_hz = float(getattr(args, "stage2_boundary_default_ref_freq_ghz", 10.0)) * 1.0e9
    pseudo_count = 0
    bsz = int(label_ports.shape[0])
    max_ports = int(per_port_masks.shape[1]) if per_port_masks.ndim >= 2 else 0
    for i in range(bsz):
        if bool(active[i].item()) or mode == "none":
            continue
        n = int(num_ports[i].item())
        n = min(max(n, 0), max_ports, int(per_port_valid_mask.shape[1]))
        if n <= 0:
            continue

        valid = per_port_valid_mask[i, :n].bool()
        if int(valid.sum().item()) < 1:
            valid = per_port_masks[i, :n].float().sum(dim=(-1, -2)) > 0.5
        valid_ids = torch.where(valid)[0]
        if valid_ids.numel() < 1:
            continue

        if mode == "source" and torch.is_tensor(batch.get("per_port_source_flags")):
            src_flags = batch["per_port_source_flags"][i, :n] > 0.5
            src_ids = torch.where(valid & src_flags)[0]
            port_idx = src_ids[0] if src_ids.numel() > 0 else valid_ids[0]
        elif mode == "random" and is_train:
            pick = int(torch.randint(valid_ids.numel(), (1,), device=valid_ids.device).item())
            port_idx = valid_ids[pick]
        elif mode == "cyclic":
            sim_ids = batch.get("sim_ids")
            sim_offset = int(sim_ids[i].item()) if torch.is_tensor(sim_ids) else i
            pick = (sim_offset + int(epoch) + int(step)) % int(valid_ids.numel())
            port_idx = valid_ids[pick]
        else:
            port_idx = valid_ids[0]

        pidx = int(port_idx.item())
        label_ports[i] = pidx + 1
        active[i] = True
        pseudo_count += 1

        l_count = int(layer_mask[i].sum().item())
        l_count = min(l_count, int(excitation_masks.shape[1]))
        if l_count > 0:
            mask = per_port_masks[i, pidx].to(device=excitation_masks.device, dtype=excitation_masks.dtype).clamp(0.0, 1.0)
            excitation_masks[i].zero_()
            layer_aware_mask = None
            if (
                torch.is_tensor(per_port_layer_mask)
                and per_port_layer_mask.ndim == 3
                and i < int(per_port_layer_mask.shape[0])
                and pidx < int(per_port_layer_mask.shape[1])
                and l_count <= int(per_port_layer_mask.shape[2])
            ):
                layer_gate = per_port_layer_mask[i, pidx, :l_count].to(
                    device=excitation_masks.device,
                    dtype=excitation_masks.dtype,
                ).view(l_count, 1, 1)
                candidate = mask.unsqueeze(0) * layer_gate
                if float(candidate.sum().detach().item()) > 0.5:
                    layer_aware_mask = candidate
            if layer_aware_mask is None and torch.is_tensor(images) and images.ndim == 5 and int(images.shape[2]) > 1:
                if i < int(images.shape[0]) and l_count <= int(images.shape[1]):
                    port_layers = images[i, :l_count, 1].to(
                        device=excitation_masks.device,
                        dtype=excitation_masks.dtype,
                    ).clamp(0.0, 1.0)
                    candidate = mask.unsqueeze(0) * port_layers
                    if float(candidate.sum().detach().item()) > 0.5:
                        layer_aware_mask = candidate
            if layer_aware_mask is None:
                layer_aware_mask = mask.unsqueeze(0).expand(l_count, -1, -1)
            excitation_masks[i, :l_count] = layer_aware_mask
        if torch.is_tensor(label_ref) and (not math.isfinite(float(label_ref[i].item())) or float(label_ref[i].item()) <= 1.0):
            label_ref[i] = default_ref_hz

    batch["label_excitation_ports"] = label_ports
    batch["excitation_masks"] = excitation_masks
    batch["s_closure_active"] = active
    if torch.is_tensor(label_ref):
        batch["label_reference_freq_hz"] = label_ref
    return {
        "s_closure_active_samples": float(active.float().sum().detach().item()),
        "s_closure_pseudo_samples": float(pseudo_count),
    }


def _as_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def _append_aligned_history_value(history: Dict[str, List[float]], key: str, value: float) -> None:
    target_len = max(0, len(history.get("epoch", [])) - 1)
    arr = history.setdefault(key, [])
    while len(arr) < target_len:
        arr.append(float("nan"))
    arr.append(float(value))


def _append_history(history: Dict[str, List[float]], epoch: int, train_log: Dict[str, float], val_log: Dict[str, float]) -> None:
    tracked = [
        "total",
        "s_loss",
        "field_loss",
        "field_recon_loss",
        "field_complex_loss",
        "field_mag_loss",
        "field_grad_loss",
        "field_corr_loss",
        "field_laplacian_loss",
        "field_highpass_loss",
        "field_spectral_loss",
        "field_xstripe_loss",
        "field_energy_loss",
        "field_inactive_layer_loss",
        "field_gain_loss",
        "field_gain_ez_pred",
        "field_gain_ez_gt",
        "field_gain_ez_ratio",
        "field_gain_hy_pred",
        "field_gain_hy_gt",
        "field_gain_hy_ratio",
        "field_gain_active_layers",
        "field_hotspot_loss",
        "field_hotspot_topk_loss",
        "field_hotspot_false_positive_loss",
        "field_hotspot_soft_iou_loss",
        "field_off_port_false_bright_loss",
        "field_hotspot_iou",
        "field_hotspot_soft_iou",
        "field_hotspot_recall",
        "boundary_loss",
        "port_power_loss",
        "port_power_profile_loss",
        "port_power_sign_loss",
        "port_power_active_px",
        "port_power_target_rms",
        "port_power_pred_rms",
        "metal_boundary_loss",
        "metal_ez_loss",
        "metal_hy_loss",
        "metal_active_px",
        "field_calibration_loss",
        "field_local_calibration_loss",
        "field_local_smooth_loss",
        "field_spatial_refine_loss",
        "field_spatial_smooth_loss",
        "field_geometry_residual_loss",
        "field_helmholtz_loss",
        "layer_flux_continuity_loss",
        "te_curl_loss",
        "port_drive_loss",
        "source_energy_floor_loss",
        "source_energy_match_loss",
        "port_drive_ez_loss",
        "port_drive_hy_loss",
        "port_drive_active_px",
        "port_source_energy",
        "source_energy_match_pred",
        "source_energy_match_gt",
        "source_energy_match_ratio",
        "source_energy_match_active_layers",
        "source_energy_match_active_px",
        "port_drive_ez_pred_rms",
        "port_drive_ez_target_rms",
        "port_drive_ez_scale",
        "port_drive_hy_pred_rms",
        "port_drive_hy_target_rms",
        "port_drive_hy_scale",
        "lambda_metal_boundary_effective",
        "lambda_field_helmholtz_effective",
        "lambda_te_curl_effective",
        "lambda_port_drive_effective",
        "lambda_port_power_effective",
        "lambda_layer_flux_continuity_effective",
        "lambda_source_energy_floor_effective",
        "lambda_source_energy_match_effective",
        "lambda_direct_s_effective",
        "lambda_field_to_s_effective",
        "field_s_blend_effective",
        "s_closure_active_samples",
        "s_closure_pseudo_samples",
        "field_to_s_loss",
        "field_to_s_complex_loss",
        "field_to_s_scale_loss",
        "field_to_s_mag_mae",
        "field_to_s_incident_mae",
        "field_to_s_overlap",
        "field_to_s_samples",
        "prior_loss",
        "smooth_loss",
        "roi_outside_loss",
        "source_focus_loss",
        "metal_e_suppression_loss",
        "roi_smooth_loss",
        "roi_outside_active_px",
        "source_focus_active_layers",
        "metal_e_suppression_active_px",
        "roi_smooth_active_px",
        "port_proxy_loss",
        "reciprocity_loss",
        "passivity_loss",
        "freq_physics_loss",
        "s_rmse_complex",
        "s_mae_db",
        "reciprocity_violation",
        "passivity_violation_rate",
        "freq_smooth_metric",
        "port_proxy_group_mae",
        "port_proxy_all_mae",
        "port_proxy_source_mae",
        "port_proxy_load_mae",
        "data_wait_s",
        "compute_s",
        "iter_s",
    ]
    history.setdefault("epoch", []).append(float(epoch))
    for key in tracked:
        _append_aligned_history_value(history, f"train_{key}", float(train_log.get(key, float("nan"))))
        _append_aligned_history_value(history, f"val_{key}", float(val_log.get(key, float("nan"))))


def _save_history_json(history: Dict[str, List[float]], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_epoch_metrics_csv(history: Dict[str, List[float]], save_path: Path) -> None:
    if not history.get("epoch"):
        return
    keys = ["epoch"] + [k for k in history.keys() if k != "epoch"]
    rows: List[Dict[str, float]] = []
    n = len(history["epoch"])
    for i in range(n):
        row: Dict[str, float] = {}
        for k in keys:
            arr = history.get(k, [])
            row[k] = float(arr[i]) if i < len(arr) else float("nan")
        rows.append(row)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _plot_training_curves(history: Dict[str, List[float]], save_path: Path) -> None:
    if not history.get("epoch", []):
        return
    x = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(x, history.get("train_total", []), label="train_total")
    axes[0].plot(x, history.get("val_total", []), label="val_total")
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, history.get("train_s_loss", []), label="train_s")
    axes[1].plot(x, history.get("val_s_loss", []), label="val_s")
    axes[1].plot(x, history.get("train_field_loss", []), label="train_field", alpha=0.8)
    axes[1].plot(x, history.get("val_field_loss", []), label="val_field", alpha=0.8)
    axes[1].plot(x, history.get("train_field_recon_loss", []), label="train_recon", alpha=0.8)
    axes[1].plot(x, history.get("val_field_recon_loss", []), label="val_recon", alpha=0.8)
    axes[1].plot(x, history.get("train_boundary_loss", []), label="train_boundary", alpha=0.65)
    axes[1].plot(x, history.get("val_boundary_loss", []), label="val_boundary", alpha=0.65)
    axes[1].set_title("Data Terms")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x, history.get("train_prior_loss", []), label="train_prior")
    axes[2].plot(x, history.get("train_smooth_loss", []), label="train_smooth")
    axes[2].plot(x, history.get("train_port_proxy_loss", []), label="train_port_proxy")
    axes[2].plot(x, history.get("train_port_drive_loss", []), label="train_port_drive", alpha=0.7)
    axes[2].plot(x, history.get("train_port_power_loss", []), label="train_port_power", alpha=0.7)
    axes[2].plot(x, history.get("train_field_mag_loss", []), label="train_field_mag", alpha=0.7)
    axes[2].plot(x, history.get("train_field_grad_loss", []), label="train_field_grad", alpha=0.7)
    axes[2].plot(x, history.get("train_field_laplacian_loss", []), label="train_field_lap", alpha=0.7)
    axes[2].plot(x, history.get("train_field_highpass_loss", []), label="train_field_hpass", alpha=0.7)
    axes[2].plot(x, history.get("train_field_energy_loss", []), label="train_field_energy", alpha=0.7)
    axes[2].plot(x, history.get("train_field_gain_loss", []), label="train_field_gain", alpha=0.7)
    axes[2].plot(x, history.get("train_field_hotspot_topk_loss", []), label="train_field_hotspot", alpha=0.7)
    axes[2].plot(x, history.get("train_layer_flux_continuity_loss", []), label="train_layer_flux", alpha=0.7)
    axes[2].plot(x, history.get("train_field_calibration_loss", []), label="train_field_calib", alpha=0.7)
    axes[2].plot(x, history.get("train_field_local_calibration_loss", []), label="train_field_lcal", alpha=0.7)
    axes[2].plot(x, history.get("train_field_local_smooth_loss", []), label="train_field_lsmooth", alpha=0.7)
    axes[2].plot(x, history.get("train_field_spatial_refine_loss", []), label="train_field_sref", alpha=0.7)
    axes[2].plot(x, history.get("train_field_spatial_smooth_loss", []), label="train_field_ssm", alpha=0.7)
    axes[2].plot(x, history.get("train_roi_outside_loss", []), label="train_roi_outside", alpha=0.7)
    axes[2].plot(x, history.get("train_source_focus_loss", []), label="train_source_focus", alpha=0.7)
    axes[2].plot(x, history.get("val_prior_loss", []), label="val_prior", alpha=0.8)
    axes[2].plot(x, history.get("val_smooth_loss", []), label="val_smooth", alpha=0.8)
    axes[2].plot(x, history.get("val_port_proxy_loss", []), label="val_port_proxy", alpha=0.8)
    axes[2].plot(x, history.get("val_field_mag_loss", []), label="val_field_mag", alpha=0.7)
    axes[2].plot(x, history.get("val_field_grad_loss", []), label="val_field_grad", alpha=0.7)
    axes[2].plot(x, history.get("val_field_laplacian_loss", []), label="val_field_lap", alpha=0.7)
    axes[2].plot(x, history.get("val_field_highpass_loss", []), label="val_field_hpass", alpha=0.7)
    axes[2].plot(x, history.get("val_field_gain_loss", []), label="val_field_gain", alpha=0.7)
    axes[2].plot(x, history.get("val_field_calibration_loss", []), label="val_field_calib", alpha=0.7)
    axes[2].plot(x, history.get("val_field_local_calibration_loss", []), label="val_field_lcal", alpha=0.7)
    axes[2].plot(x, history.get("val_field_local_smooth_loss", []), label="val_field_lsmooth", alpha=0.7)
    axes[2].plot(x, history.get("val_field_spatial_refine_loss", []), label="val_field_sref", alpha=0.7)
    axes[2].plot(x, history.get("val_field_spatial_smooth_loss", []), label="val_field_ssm", alpha=0.7)
    axes[2].plot(x, history.get("val_roi_outside_loss", []), label="val_roi_outside", alpha=0.7)
    axes[2].plot(x, history.get("val_source_focus_loss", []), label="val_source_focus", alpha=0.7)
    axes[2].set_title("Regularization Terms")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def _plot_physics_curves(history: Dict[str, List[float]], save_path: Path) -> None:
    if not history.get("epoch", []):
        return
    x = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(x, history.get("train_s_rmse_complex", []), label="train_s_rmse_complex")
    axes[0].plot(x, history.get("val_s_rmse_complex", []), label="val_s_rmse_complex")
    axes[0].plot(x, history.get("train_s_mae_db", []), label="train_s_mae_db", alpha=0.85)
    axes[0].plot(x, history.get("val_s_mae_db", []), label="val_s_mae_db", alpha=0.85)
    axes[0].set_title("S Error Metrics")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, history.get("train_reciprocity_violation", []), label="train_recip")
    axes[1].plot(x, history.get("val_reciprocity_violation", []), label="val_recip")
    axes[1].plot(x, history.get("train_passivity_violation_rate", []), label="train_pass_rate", alpha=0.85)
    axes[1].plot(x, history.get("val_passivity_violation_rate", []), label="val_pass_rate", alpha=0.85)
    axes[1].set_title("Physics Violations")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x, history.get("train_freq_smooth_metric", []), label="train_freq_smooth")
    axes[2].plot(x, history.get("val_freq_smooth_metric", []), label="val_freq_smooth")
    axes[2].plot(x, history.get("train_reciprocity_loss", []), label="train_recip_loss", alpha=0.85)
    axes[2].plot(x, history.get("train_passivity_loss", []), label="train_pass_loss", alpha=0.85)
    axes[2].set_title("Physics Regularizers")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def _save_prediction_visualization(
    model: TwoDThreeDInverseModel,
    loader: DataLoader,
    device: torch.device,
    save_path: Path,
    title: str = "",
    max_freq_points: int = 200,
) -> None:
    # pull one deterministic batch from loader iterator
    try:
        raw_batch = next(iter(loader))
    except StopIteration:
        return

    batch = move_batch_to_device(raw_batch, device)
    model.eval()
    out = model(batch)

    b = 0
    valid_layers = torch.where(batch["layer_mask"][b])[0]
    if valid_layers.numel() == 0:
        return
    li = int(valid_layers[valid_layers.numel() // 2].item())

    geo = _as_numpy(batch["images"][b, li, 0])
    port = _as_numpy(batch["images"][b, li, 1])
    src = _as_numpy(batch["images"][b, li, 2])

    prior_layer = out["prior_field"][b, li]
    pred_layer = out["field_pred"][b, li]
    ez_prior_mag = _as_numpy(torch.sqrt(prior_layer[0] ** 2 + prior_layer[1] ** 2))
    ez_pred_mag = _as_numpy(torch.sqrt(pred_layer[0] ** 2 + pred_layer[1] ** 2))
    hy_pred_mag = _as_numpy(torch.sqrt(pred_layer[2] ** 2 + pred_layer[3] ** 2))

    has_gt = bool(batch["field_label_mask"][b, li, :2].sum().item() > 0)
    if has_gt:
        gt_layer = batch["field_labels"][b, li]
        ez_gt_mag = _as_numpy(torch.sqrt(gt_layer[0] ** 2 + gt_layer[1] ** 2))
        ez_abs_err = np.abs(ez_pred_mag - ez_gt_mag)
    else:
        ez_gt_mag = None
        ez_abs_err = None

    freq_mask = batch["freq_mask"][b].bool()
    f = _as_numpy(batch["freqs"][b][freq_mask])
    s_true = batch["targets"][b][freq_mask]
    s_pred = out["s_pred"][b][freq_mask] if "s_pred" in out else None
    t_mask = batch["target_mask"][b][freq_mask]
    t_valid = int(t_mask.any(dim=0).sum().item())
    t_valid = max(t_valid, 0)

    if t_valid >= 2 and s_true.shape[0] > 0:
        s_true_mag = _as_numpy(torch.sqrt(s_true[:, 0] ** 2 + s_true[:, 1] ** 2))
        s_pred_mag = (
            _as_numpy(torch.sqrt(s_pred[:, 0] ** 2 + s_pred[:, 1] ** 2))
            if s_pred is not None
            else None
        )
        s_x = f / 1e9 if np.max(f) > 1e6 else f
        s_xlabel = "Frequency (GHz)" if np.max(f) > 1e6 else "Frequency"
        if max_freq_points > 0 and len(s_x) > max_freq_points:
            idx = np.linspace(0, len(s_x) - 1, max_freq_points, dtype=int)
            s_x = s_x[idx]
            s_true_mag = s_true_mag[idx]
            if s_pred_mag is not None:
                s_pred_mag = s_pred_mag[idx]
    else:
        # fallback: flatten valid entries
        flat_mask = t_mask > 0.5
        if flat_mask.sum().item() > 0:
            s_true_vec = _as_numpy(s_true[flat_mask])
            s_pred_vec = _as_numpy(s_pred[flat_mask]) if s_pred is not None else None
        else:
            s_true_vec = np.zeros((1,), dtype=np.float32)
            s_pred_vec = None
        if max_freq_points > 0 and len(s_true_vec) > max_freq_points:
            idx = np.linspace(0, len(s_true_vec) - 1, max_freq_points, dtype=int)
            s_true_vec = s_true_vec[idx]
            if s_pred_vec is not None:
                s_pred_vec = s_pred_vec[idx]
        s_x = np.arange(len(s_true_vec))
        s_true_mag = np.abs(s_true_vec)
        s_pred_mag = np.abs(s_pred_vec) if s_pred_vec is not None else None
        s_xlabel = "Flattened S-index"

    sim_id = int(batch["sim_ids"][b].item())
    num_ports = int(batch["num_ports"][b].item())
    num_layers = int(batch["num_layers"][b].item())

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    im0 = axes[0].imshow(geo, origin="lower", cmap="gray")
    axes[0].set_title("Geometry")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    overlay = np.zeros((*port.shape, 3), dtype=np.float32)
    overlay[..., 0] = port
    overlay[..., 1] = src
    axes[1].imshow(overlay, origin="lower")
    axes[1].set_title("Port(red) + Source(green)")

    im2 = axes[2].imshow(ez_prior_mag, origin="lower", cmap="magma")
    axes[2].set_title("|Ez| Prior")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    im3 = axes[3].imshow(ez_pred_mag, origin="lower", cmap="magma")
    axes[3].set_title("|Ez| Pred")
    plt.colorbar(im3, ax=axes[3], fraction=0.046)

    im4 = axes[4].imshow(hy_pred_mag, origin="lower", cmap="viridis")
    axes[4].set_title("|Hy| Pred")
    plt.colorbar(im4, ax=axes[4], fraction=0.046)

    if ez_gt_mag is not None:
        im5 = axes[5].imshow(ez_gt_mag, origin="lower", cmap="magma")
        axes[5].set_title("|Ez| GT")
        plt.colorbar(im5, ax=axes[5], fraction=0.046)

        im6 = axes[6].imshow(ez_abs_err, origin="lower", cmap="inferno")
        axes[6].set_title("|Ez_pred - Ez_gt|")
        plt.colorbar(im6, ax=axes[6], fraction=0.046)
    else:
        axes[5].text(0.5, 0.5, "No 3D field label", ha="center", va="center")
        axes[5].set_title("GT")
        axes[6].text(0.5, 0.5, "No error map", ha="center", va="center")
        axes[6].set_title("Error")

    axes[7].plot(s_x, s_true_mag, label="S true", lw=1.5)
    if s_pred_mag is not None:
        axes[7].plot(s_x, s_pred_mag, label="S pred", lw=1.2, alpha=0.9)
    axes[7].set_title("Boundary S magnitude" if s_pred_mag is None else "Boundary S magnitude (first complex entry)")
    axes[7].set_xlabel(s_xlabel)
    axes[7].grid(True, alpha=0.3)
    axes[7].legend()

    for ax in axes[:7]:
        ax.set_xticks([])
        ax.set_yticks([])

    sup = (
        f"{title}\nSIM_ID={sim_id}, ports={num_ports}, layers={num_layers}, "
        f"mid_layer={li}, has_field_label={has_gt}"
    )
    fig.suptitle(sup, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def describe_dataset(
    dataset: TUHH3DDataset,
    field_label_dir: str = "",
    field_label_registry: str = "",
) -> Dict[str, object]:
    label_count = 0
    if field_label_dir or field_label_registry:
        for r in dataset.records:
            if dataset._has_field_label_for_record(r):  # type: ignore[attr-defined]
                label_count += 1

    stats = {
        "num_samples": len(dataset),
        "max_layers": dataset.max_layers,
        "max_target_dim": dataset.max_target_dim,
        "max_freq_len": dataset.max_freq_len,
        "family_dist": dict(sorted(dataset.family_dist.items())),
        "dataset_family_filter": str(getattr(dataset, "dataset_family_filter", "")),
        "port_dist": dict(sorted(dataset.port_dist.items())),
        "target_dim_dist": dict(sorted(dataset.target_dim_dist.items())),
        "freq_len_dist": dict(sorted(dataset.freq_len_dist.items())),
        "label_count": label_count,
        "field_label_source": dataset.label_resolver.source_description(),
        "field_label_normalization": str(getattr(dataset, "field_label_normalization", "raw")),
        "metadata_from_index_count": int(getattr(dataset, "metadata_from_index_count", 0)),
    }
    print("=" * 72)
    print("3D dataset audit")
    print("=" * 72)
    print(f"samples: {stats['num_samples']}")
    print(f"layers:  max={stats['max_layers']}")
    print(f"freqs:   max_len={stats['max_freq_len']}, distribution={stats['freq_len_dist']}")
    print(f"target:  max_dim={stats['max_target_dim']}, distribution={stats['target_dim_dist']}")
    print(f"family:  distribution={stats['family_dist']}")
    if stats.get("dataset_family_filter"):
        print(f"family_filter: {stats['dataset_family_filter']}")
    print(f"ports:   distribution={stats['port_dist']}")
    if stats["metadata_from_index_count"]:
        print(f"metadata_from_index: {stats['metadata_from_index_count']}/{len(dataset)}")
    if field_label_dir or field_label_registry:
        ratio = label_count / max(len(dataset), 1)
        print(
            f"3D field labels found: {label_count}/{len(dataset)} ({ratio:.1%}) "
            f"from {dataset.label_resolver.source_description()}"
        )
        print(f"field_label_normalization: {stats['field_label_normalization']}")
    else:
        print("3D field labels: not provided (training will be S-constraint + regularization only)")
    print("=" * 72)
    return stats


def split_indices(
    n: int,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    stratified_labels: Optional[List[int]] = None,
    stratified: bool = True,
) -> Tuple[List[int], List[int], List[int]]:
    rng = random.Random(seed)
    if (not stratified) or (stratified_labels is None) or (len(stratified_labels) != n):
        idx = list(range(n))
        rng.shuffle(idx)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_idx = idx[:n_train]
        val_idx = idx[n_train:n_train + n_val]
        test_idx = idx[n_train + n_val:]
        return train_idx, val_idx, test_idx

    groups: Dict[int, List[int]] = defaultdict(list)
    for i, label in enumerate(stratified_labels):
        groups[int(label)].append(i)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for label in sorted(groups.keys()):
        g = groups[label]
        rng.shuffle(g)
        n_g = len(g)
        n_train_g = int(n_g * train_ratio)
        n_val_g = int(n_g * val_ratio)
        train_idx.extend(g[:n_train_g])
        val_idx.extend(g[n_train_g:n_train_g + n_val_g])
        test_idx.extend(g[n_train_g + n_val_g:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    if len(train_idx) == 0 and n > 0:
        # Fallback for tiny datasets where stratified integer rounding may empty train split.
        idx = list(range(n))
        rng.shuffle(idx)
        n_train = max(1, int(n * train_ratio))
        n_val = int(n * val_ratio)
        n_val = min(n_val, max(0, n - n_train))
        train_idx = idx[:n_train]
        val_idx = idx[n_train:n_train + n_val]
        test_idx = idx[n_train + n_val:]
    return train_idx, val_idx, test_idx


def load_split_manifest(manifest_path: str) -> Dict[str, object]:
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"split_manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"split_manifest must be a JSON object: {path}")
    splits = payload.get("splits", None)
    if not isinstance(splits, dict):
        raise ValueError(f"split_manifest missing object field 'splits': {path}")
    for key in ("train", "val", "test"):
        if key not in splits:
            raise ValueError(f"split_manifest missing splits.{key}: {path}")
        if not isinstance(splits[key], list):
            raise ValueError(f"split_manifest splits.{key} must be a list: {path}")
    return payload


def resolve_explicit_split_indices(
    dataset: TUHH3DDataset,
    manifest_path: str,
) -> Tuple[List[int], List[int], List[int], Dict[str, object]]:
    payload = load_split_manifest(manifest_path)
    splits = payload["splits"]
    sim_to_idx: Dict[int, int] = {}
    for idx, record in enumerate(dataset.records):
        sim_id = int(record["sim_id"])
        if sim_id in sim_to_idx:
            raise ValueError(f"Duplicate sim_id={sim_id} found in dataset records")
        sim_to_idx[sim_id] = idx

    resolved: Dict[str, List[int]] = {}
    missing: Dict[str, List[int]] = {}
    for split_name in ("train", "val", "test"):
        split_sim_ids: List[int] = []
        for raw in splits.get(split_name, []):
            split_sim_ids.append(int(raw))
        idx_list: List[int] = []
        missing_ids: List[int] = []
        seen: set[int] = set()
        for sim_id in split_sim_ids:
            ds_idx = sim_to_idx.get(sim_id, None)
            if ds_idx is None:
                missing_ids.append(sim_id)
                continue
            if ds_idx in seen:
                continue
            seen.add(ds_idx)
            idx_list.append(ds_idx)
        resolved[split_name] = idx_list
        missing[split_name] = missing_ids

    overlap_train_val = set(resolved["train"]) & set(resolved["val"])
    overlap_train_test = set(resolved["train"]) & set(resolved["test"])
    overlap_val_test = set(resolved["val"]) & set(resolved["test"])
    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise ValueError("split_manifest contains overlapping train/val/test assignments")

    payload["_resolved"] = {
        "num_train": len(resolved["train"]),
        "num_val": len(resolved["val"]),
        "num_test": len(resolved["test"]),
        "missing": missing,
    }
    return resolved["train"], resolved["val"], resolved["test"], payload


def resolve_directory_split_indices(
    dataset: TUHH3DDataset,
    dataset_root: str,
) -> Tuple[List[int], List[int], List[int], Dict[str, object]]:
    # DIRECTORY SPLIT MODE: train/val/test membership comes from the first
    # folder name under dataset_root, e.g. dataset_root/train/sample_000001.pt.
    root = Path(dataset_root).resolve()
    split_to_indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    unmatched_sim_ids: List[int] = []
    for idx, record in enumerate(dataset.records):
        file_path = Path(str(record.get("file_path", ""))).resolve()
        try:
            rel = file_path.relative_to(root)
        except Exception:
            unmatched_sim_ids.append(int(record["sim_id"]))
            continue
        parts = rel.parts
        if not parts:
            unmatched_sim_ids.append(int(record["sim_id"]))
            continue
        split_name = str(parts[0]).lower()
        if split_name not in split_to_indices:
            unmatched_sim_ids.append(int(record["sim_id"]))
            continue
        split_to_indices[split_name].append(idx)

    if not split_to_indices["train"] and not split_to_indices["val"] and not split_to_indices["test"]:
        raise ValueError(f"No train/val/test directory split detected under dataset root: {root}")

    payload = {
        "split_mode": "directory",
        "dataset_root": str(root),
        "splits": {
            key: [int(dataset.records[idx]["sim_id"]) for idx in split_to_indices[key]]
            for key in ("train", "val", "test")
        },
        "_resolved": {
            "num_train": len(split_to_indices["train"]),
            "num_val": len(split_to_indices["val"]),
            "num_test": len(split_to_indices["test"]),
            "unmatched_sim_ids": unmatched_sim_ids,
        },
    }
    return (
        split_to_indices["train"],
        split_to_indices["val"],
        split_to_indices["test"],
        payload,
    )


def summarize_subset_records(dataset: TUHH3DDataset, subset_indices: List[int]) -> Dict[str, object]:
    family_dist = Counter()
    port_dist = Counter()
    labeled_count = 0
    sim_ids: List[int] = []
    source_sim_ids: List[int] = []
    for ds_idx in subset_indices:
        record = dataset.records[ds_idx]
        sim_id = int(record["sim_id"])
        source_sim_id = int(record.get("source_sim_id", sim_id))
        family = str(record.get("dataset_family_normalized", "legacy_diff_link"))
        ports = int(record.get("num_ports", 0))
        sim_ids.append(sim_id)
        source_sim_ids.append(source_sim_id)
        family_dist[family] += 1
        port_dist[ports] += 1
        if dataset._has_field_label_for_record(record):  # type: ignore[attr-defined]
            labeled_count += 1
    return {
        "num_samples": int(len(subset_indices)),
        "num_field_labels": int(labeled_count),
        "family_dist": dict(sorted(family_dist.items())),
        "port_dist": dict(sorted(port_dist.items())),
        "sim_ids": sim_ids,
        "source_sim_ids": source_sim_ids,
    }


def build_labeled_oversample_sampler(
    dataset: TUHH3DDataset,
    subset_indices: List[int],
    oversample_factor: float,
    epoch_multiplier: float,
    family_balance_mode: str = "none",
) -> Tuple[Optional[WeightedRandomSampler], Dict[str, object]]:
    factor = max(float(oversample_factor), 1.0)
    mult = max(float(epoch_multiplier), 1.0)
    balance_mode = str(family_balance_mode).strip().lower() or "none"
    stats: Dict[str, object] = {
        "enabled": False,
        "oversample_factor": factor,
        "epoch_multiplier": mult,
        "family_balance_mode": balance_mode,
        "num_subset_samples": int(len(subset_indices)),
        "num_labeled_subset_samples": 0,
        "effective_labeled_ratio": 0.0,
        "num_sampler_draws": int(len(subset_indices)),
        "family_counts": {},
        "family_weight_multipliers": {},
    }
    if len(subset_indices) == 0:
        return None, stats

    label_flags: List[bool] = []
    family_names: List[str] = []
    for ds_idx in subset_indices:
        record = dataset.records[ds_idx]
        label_flags.append(dataset._has_field_label_for_record(record))  # type: ignore[attr-defined]
        family_names.append(str(record.get("dataset_family_normalized", "legacy_diff_link")))

    n_labeled = int(sum(1 for flag in label_flags if flag))
    stats["num_labeled_subset_samples"] = n_labeled
    weights = torch.ones(len(subset_indices), dtype=torch.double)
    if factor > 1.0:
        for i, flag in enumerate(label_flags):
            if flag:
                weights[i] = factor

    family_counts = Counter(family_names)
    stats["family_counts"] = dict(sorted(family_counts.items()))
    if balance_mode == "inverse_freq" and family_counts:
        max_count = max(int(v) for v in family_counts.values())
        family_weight_multipliers = {
            family: float(max_count / max(int(count), 1))
            for family, count in sorted(family_counts.items())
        }
        stats["family_weight_multipliers"] = family_weight_multipliers
        for i, family in enumerate(family_names):
            weights[i] *= float(family_weight_multipliers.get(family, 1.0))
    elif balance_mode not in {"none", "inverse_freq"}:
        raise ValueError(f"Unsupported family_balance_mode: {family_balance_mode}")

    if factor <= 1.0 and mult <= 1.0 and torch.allclose(weights, torch.ones_like(weights)):
        stats["effective_labeled_ratio"] = float(n_labeled / max(len(subset_indices), 1))
        return None, stats

    num_samples = max(1, int(round(len(subset_indices) * mult)))
    labeled_weight_sum = (
        float(weights[[i for i, flag in enumerate(label_flags) if flag]].sum().item())
        if n_labeled > 0
        else 0.0
    )
    total_weight_sum = float(weights.sum().item())
    stats.update(
        {
            "enabled": True,
            "effective_labeled_ratio": float(labeled_weight_sum / max(total_weight_sum, 1.0)),
            "num_sampler_draws": int(num_samples),
        }
    )
    sampler = WeightedRandomSampler(weights, num_samples=num_samples, replacement=True)
    return sampler, stats


def parse_milestone_epochs(expr: str, total_epochs: int) -> List[int]:
    out: List[int] = []
    for tok in str(expr).split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            ep = int(tok)
        except ValueError:
            continue
        if 1 <= ep <= total_epochs:
            out.append(ep)
    if total_epochs > 0:
        out.append(total_epochs)
    return sorted(set(out))


def resolve_stage1_bridge_settings(args: argparse.Namespace) -> Dict[str, float]:
    mode = str(getattr(args, "stage1_bridge_mode", "full")).strip().lower()
    weaker_scale = float(getattr(args, "stage1_weaker_scale", 0.25))
    if not (0.0 <= weaker_scale <= 1.0):
        raise ValueError("--stage1_weaker_scale must be in [0, 1]")

    prior_token_scale = 1.0
    prior_refine_scale = 1.0
    prior_field_scale = 1.0
    prior_loss_scale = 1.0

    if mode == "weaker_prior":
        prior_refine_scale = weaker_scale
        prior_field_scale = weaker_scale
        prior_loss_scale = weaker_scale
    elif mode == "token_only":
        prior_refine_scale = 0.0
        prior_field_scale = 0.0
        prior_loss_scale = 0.0
    elif mode != "full":
        raise ValueError(f"Unsupported --stage1_bridge_mode: {mode}")

    args.prior_token_scale = float(prior_token_scale)
    args.prior_refine_scale = float(prior_refine_scale)
    args.prior_field_scale = float(prior_field_scale)
    args.prior_loss_scale = float(prior_loss_scale)
    return {
        "prior_token_scale": args.prior_token_scale,
        "prior_refine_scale": args.prior_refine_scale,
        "prior_field_scale": args.prior_field_scale,
        "prior_loss_scale": args.prior_loss_scale,
    }


def resolve_run_output_dir(args: argparse.Namespace) -> Path:
    legacy_default = "checkpoints_2d3d"
    if args.save_dir and args.save_dir != legacy_default:
        p = Path(args.save_dir)
        print(f"[compat] --save_dir is set, writing artifacts to: {p}")
        return p
    run_name = str(args.run_name).strip()
    if not run_name:
        run_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(args.runs_root) / run_name


def adapt_state_dict_for_excitation_channel(
    model_sd: Dict[str, torch.Tensor],
    incoming_sd: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    adapted = dict(incoming_sd)
    key = "prior_fno.fc0.weight"
    if key in adapted and key in model_sd:
        old = adapted[key]
        new = model_sd[key]
        if torch.is_tensor(old) and torch.is_tensor(new):
            if old.ndim == 2 and new.ndim == 2 and new.shape[1] == old.shape[1] + 1:
                patched = new.clone()
                patched[:, 0] = old[:, 0]
                patched[:, 1] = old[:, 1]
                patched[:, 2] = 0.0
                patched[:, 3] = old[:, 2]
                patched[:, 4] = old[:, 3]
                adapted[key] = patched.to(dtype=new.dtype)
    return adapted


def load_init_checkpoint(model: nn.Module, checkpoint_path: str) -> Dict[str, int]:
    if not checkpoint_path:
        return {"loaded": 0, "skipped": 0}
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        print(f"[init] checkpoint not found, skip: {ckpt}")
        return {"loaded": 0, "skipped": 0}

    obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        sd = obj["model"]
    elif isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        sd = obj["state_dict"]
    elif isinstance(obj, dict):
        sd = obj
    else:
        print(f"[init] unsupported checkpoint format: {ckpt}")
        return {"loaded": 0, "skipped": 0}

    model_sd = model.state_dict()
    sd = adapt_state_dict_for_excitation_channel(model_sd, sd)
    loadable: Dict[str, torch.Tensor] = {}
    skipped = 0
    for k, v in sd.items():
        if (k not in model_sd) or (not torch.is_tensor(v)) or (model_sd[k].shape != v.shape):
            skipped += 1
            continue
        if v.dtype != model_sd[k].dtype:
            v = v.to(model_sd[k].dtype)
        loadable[k] = v

    merged = dict(model_sd)
    merged.update(loadable)
    model.load_state_dict(merged, strict=False)
    print(f"[init] loaded {len(loadable)} tensors from {ckpt}, skipped {skipped}")
    return {"loaded": int(len(loadable)), "skipped": int(skipped)}


def try_resume_training_state(
    model: nn.Module,
    checkpoint_path: Path,
) -> Optional[Dict[str, object]]:
    if not checkpoint_path.exists():
        return None

    obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "model" not in obj:
        print(f"[resume] unsupported checkpoint format, skip: {checkpoint_path}")
        return None

    try:
        model.load_state_dict(obj["model"], strict=True)
    except Exception as exc:
        print(f"[resume] checkpoint incompatible with current model, skip: {exc}", flush=True)
        return None
    start_epoch = int(obj.get("epoch", 0)) + 1
    history = obj.get("history", {})
    if not isinstance(history, dict):
        history = {"epoch": []}
    return {
        "start_epoch": start_epoch,
        "history": history,
        "optimizer_state": obj.get("optimizer", None),
        "train_log": obj.get("train_log", {}),
        "val_log": obj.get("val_log", {}),
        "args": obj.get("args", {}),
    }


def select_metric_value(log: Dict[str, float], best_metric: str) -> Tuple[float, str]:
    candidates = [best_metric]
    if best_metric.startswith("val_"):
        candidates.append(best_metric[len("val_"):])
    for k in candidates:
        if k in log:
            v = float(log[k])
            if np.isfinite(v):
                return v, k
    if "total" in log and np.isfinite(float(log["total"])):
        return float(log["total"]), "total"
    return float("inf"), "inf"


def build_selector_log(
    val_log: Dict[str, float],
    labeled_val_log: Optional[Dict[str, float]],
    joint_field_weight: float,
) -> Dict[str, float]:
    selector_log: Dict[str, float] = {}
    if isinstance(val_log, dict):
        for k, v in val_log.items():
            try:
                fv = float(v)
            except Exception:
                continue
            if np.isfinite(fv):
                selector_log[k] = fv
                selector_log[f"val_{k}"] = fv
    if isinstance(labeled_val_log, dict):
        for k, v in labeled_val_log.items():
            try:
                fv = float(v)
            except Exception:
                continue
            if np.isfinite(fv):
                selector_log[f"labeled_{k}"] = fv
                selector_log[f"val_labeled_{k}"] = fv

    recon_score = float("inf")
    for recon_key in (
        "val_labeled_field_recon_loss",
        "field_recon_loss",
        "val_field_recon_loss",
        "val_labeled_field_loss",
        "field_loss",
        "val_field_loss",
    ):
        if recon_key in selector_log:
            recon_score = float(selector_log[recon_key])
            break
    s_score = float(selector_log.get("s_rmse_complex", selector_log.get("val_s_rmse_complex", float("inf"))))
    if not np.isfinite(recon_score):
        recon_score = float("inf")
    if not np.isfinite(s_score):
        s_score = float("inf")
    selector_log["val_recon_score"] = recon_score
    if np.isfinite(s_score):
        selector_log["val_joint_score"] = s_score + float(joint_field_weight) * recon_score
    else:
        selector_log["val_joint_score"] = recon_score
    field_to_s_score = float(selector_log.get("val_field_to_s_loss", selector_log.get("field_to_s_loss", float("inf"))))
    if np.isfinite(field_to_s_score):
        if np.isfinite(recon_score):
            selector_log["val_field_closure_score"] = field_to_s_score + float(joint_field_weight) * recon_score
        else:
            selector_log["val_field_closure_score"] = field_to_s_score
    else:
        selector_log["val_field_closure_score"] = recon_score
    return selector_log


def read_best_score_from_checkpoint(checkpoint_path: Path, metric_name: str) -> Tuple[float, str]:
    if not checkpoint_path.exists():
        return float("inf"), metric_name
    try:
        obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception:
        return float("inf"), metric_name
    if not isinstance(obj, dict):
        return float("inf"), metric_name
    selector_log = obj.get("selector_log")
    if not isinstance(selector_log, dict):
        selector_log = obj.get("val_log") or obj.get("train_log") or {}
    if not isinstance(selector_log, dict):
        return float("inf"), metric_name
    return select_metric_value(selector_log, metric_name)


def _extract_sample_s_matrices(
    batch: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    sample_idx: int = 0,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    if "s_pred" not in out:
        return None
    n_ports = int(batch["num_ports"][sample_idx].item())
    if n_ports <= 0:
        return None
    freq_idx = _sample_valid_freq_indices(batch["freq_mask"][sample_idx], stride=1)
    if freq_idx.numel() == 0:
        return None

    n_elem = n_ports * n_ports
    need = 2 * n_elem
    if (
        out["s_pred"].shape[-1] < need
        or batch["targets"].shape[-1] < need
        or batch["target_mask"].shape[-1] < need
    ):
        return None

    p = out["s_pred"][sample_idx, freq_idx, :need]
    t = batch["targets"][sample_idx, freq_idx, :need]
    m = (batch["target_mask"][sample_idx, freq_idx, :need] > 0.5).reshape(freq_idx.numel(), n_elem, 2).all(dim=-1)
    row_valid = m.all(dim=-1)
    if row_valid.sum().item() < 1:
        return None

    pc = torch.complex(
        p.reshape(freq_idx.numel(), n_elem, 2)[..., 0],
        p.reshape(freq_idx.numel(), n_elem, 2)[..., 1],
    ).reshape(freq_idx.numel(), n_ports, n_ports)[row_valid]
    tc = torch.complex(
        t.reshape(freq_idx.numel(), n_elem, 2)[..., 0],
        t.reshape(freq_idx.numel(), n_elem, 2)[..., 1],
    ).reshape(freq_idx.numel(), n_ports, n_ports)[row_valid]
    f = batch["freqs"][sample_idx, freq_idx][row_valid]
    return f, tc, pc, n_ports


def _save_sii_sij_curves_db(
    freqs_hz: torch.Tensor,
    s_true: torch.Tensor,
    s_pred: torch.Tensor,
    save_path: Path,
    max_lines: int = 8,
) -> None:
    if s_true.numel() == 0 or s_pred.numel() == 0:
        return
    n_ports = int(s_true.shape[-1])
    eps = 1.0e-12
    x = _as_numpy(freqs_hz / 1.0e9)
    t_db = _as_numpy(20.0 * torch.log10(torch.abs(s_true).clamp_min(eps)))
    p_db = _as_numpy(20.0 * torch.log10(torch.abs(s_pred).clamp_min(eps)))

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    diag_ids = list(range(min(n_ports, max_lines)))
    for i in diag_ids:
        axes[0].plot(x, t_db[:, i, i], lw=1.4, label=f"S{i+1}{i+1} true")
        axes[0].plot(x, p_db[:, i, i], lw=1.1, alpha=0.85, linestyle="--", label=f"S{i+1}{i+1} pred")
    axes[0].set_xlabel("Frequency (GHz)")
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].set_title("Return Loss (Sii)")
    axes[0].grid(True, alpha=0.3)
    if diag_ids:
        axes[0].legend(fontsize=7, ncol=2)

    off_count = 0
    for i in range(n_ports):
        for j in range(n_ports):
            if i == j:
                continue
            axes[1].plot(x, t_db[:, i, j], lw=1.2, alpha=0.85, label=f"S{i+1}{j+1} true")
            axes[1].plot(x, p_db[:, i, j], lw=1.0, alpha=0.75, linestyle="--", label=f"S{i+1}{j+1} pred")
            off_count += 1
            if off_count >= max_lines:
                break
        if off_count >= max_lines:
            break
    axes[1].set_xlabel("Frequency (GHz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].set_title("Insertion/Coupling (Sij)")
    axes[1].grid(True, alpha=0.3)
    if off_count > 0:
        axes[1].legend(fontsize=7, ncol=2)
    else:
        axes[1].text(0.5, 0.5, "No off-diagonal terms", ha="center", va="center")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_smatrix_heatmap_low_mid_high(
    freqs_hz: torch.Tensor,
    s_true: torch.Tensor,
    s_pred: torch.Tensor,
    save_path: Path,
) -> None:
    if s_true.shape[0] < 1:
        return
    n_f = int(s_true.shape[0])
    picks = sorted(set([0, n_f // 2, max(0, n_f - 1)]))
    eps = 1.0e-12
    t_db = 20.0 * torch.log10(torch.abs(s_true).clamp_min(eps))
    p_db = 20.0 * torch.log10(torch.abs(s_pred).clamp_min(eps))
    e_db = torch.abs(p_db - t_db)

    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 4 * len(picks)))
    if len(picks) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, idx in enumerate(picks):
        fghz = float(freqs_hz[idx].item() / 1.0e9)
        t = _as_numpy(t_db[idx])
        p = _as_numpy(p_db[idx])
        e = _as_numpy(e_db[idx])
        vmin = min(float(np.min(t)), float(np.min(p)))
        vmax = max(float(np.max(t)), float(np.max(p)))

        im0 = axes[r, 0].imshow(t, origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
        axes[r, 0].set_title(f"True |S| dB @ {fghz:.2f} GHz")
        plt.colorbar(im0, ax=axes[r, 0], fraction=0.046)

        im1 = axes[r, 1].imshow(p, origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
        axes[r, 1].set_title(f"Pred |S| dB @ {fghz:.2f} GHz")
        plt.colorbar(im1, ax=axes[r, 1], fraction=0.046)

        im2 = axes[r, 2].imshow(e, origin="lower", cmap="inferno")
        axes[r, 2].set_title(f"|Pred-True| dB @ {fghz:.2f} GHz")
        plt.colorbar(im2, ax=axes[r, 2], fraction=0.046)

        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_visualization_bundle(
    model: TwoDThreeDInverseModel,
    loader: DataLoader,
    device: torch.device,
    sample_overview_path: Path,
    sii_curve_path: Path,
    smatrix_heatmap_path: Path,
    snapshot_npz_path: Path,
    title: str,
    max_freq_points: int = 200,
) -> None:
    _save_prediction_visualization(
        model=model,
        loader=loader,
        device=device,
        save_path=sample_overview_path,
        title=title,
        max_freq_points=max_freq_points,
    )

    try:
        raw_batch = next(iter(loader))
    except StopIteration:
        return
    batch = move_batch_to_device(raw_batch, device)
    model.eval()
    out = model(batch)
    sample = _extract_sample_s_matrices(batch, out, sample_idx=0)
    if sample is None:
        return
    freqs_hz, s_true, s_pred, n_ports = sample
    _save_sii_sij_curves_db(freqs_hz, s_true, s_pred, save_path=sii_curve_path)
    _save_smatrix_heatmap_low_mid_high(freqs_hz, s_true, s_pred, save_path=smatrix_heatmap_path)

    snapshot_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        snapshot_npz_path,
        freqs_hz=_as_numpy(freqs_hz),
        s_true_complex=_as_numpy(s_true),
        s_pred_complex=_as_numpy(s_pred),
        num_ports=np.array([n_ports], dtype=np.int64),
    )


@torch.no_grad()
def evaluate_metrics_by_ports(
    model: TwoDThreeDInverseModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    stage: str,
) -> List[Dict[str, float]]:
    model.eval()
    meter: Dict[int, Dict[str, float]] = {}
    max_batches = int(getattr(args, "max_port_metric_batches", 0) or 0)

    for step, raw_batch in enumerate(loader, start=1):
        batch = move_batch_to_device(raw_batch, device)
        out = model(batch)
        if "s_pred" not in out:
            break
        bsz = int(batch["targets"].shape[0])
        for i in range(bsz):
            n = int(batch["num_ports"][i].item())
            if n <= 0:
                continue
            one_metrics = compute_s_error_metrics(
                s_pred=out["s_pred"][i:i + 1],
                s_true=batch["targets"][i:i + 1],
                target_mask=batch["target_mask"][i:i + 1],
                freq_mask=batch["freq_mask"][i:i + 1],
                num_ports=batch["num_ports"][i:i + 1],
            )
            _, _, _, phy = physics_consistency_terms(
                s_pred=out["s_pred"][i:i + 1],
                freq_mask=batch["freq_mask"][i:i + 1],
                num_ports=batch["num_ports"][i:i + 1],
                freq_stride=args.physics_freq_stride,
            )
            if n not in meter:
                meter[n] = {
                    "count": 0.0,
                    "s_rmse_complex": 0.0,
                    "s_mae_db": 0.0,
                    "reciprocity_violation": 0.0,
                    "passivity_violation_rate": 0.0,
                    "freq_smooth_metric": 0.0,
                }
            meter[n]["count"] += 1.0
            meter[n]["s_rmse_complex"] += float(one_metrics["s_rmse_complex"])
            meter[n]["s_mae_db"] += float(one_metrics["s_mae_db"])
            meter[n]["reciprocity_violation"] += float(phy["reciprocity_violation"])
            meter[n]["passivity_violation_rate"] += float(phy["passivity_violation_rate"])
            meter[n]["freq_smooth_metric"] += float(phy["freq_smooth_metric"])
        if max_batches > 0 and step >= max_batches:
            break

    rows: List[Dict[str, float]] = []
    for n in sorted(meter.keys()):
        c = max(meter[n]["count"], 1.0)
        rows.append(
            {
                "stage": stage,
                "num_ports": float(n),
                "count": float(meter[n]["count"]),
                "s_rmse_complex": meter[n]["s_rmse_complex"] / c,
                "s_mae_db": meter[n]["s_mae_db"] / c,
                "reciprocity_violation": meter[n]["reciprocity_violation"] / c,
                "passivity_violation_rate": meter[n]["passivity_violation_rate"] / c,
                "freq_smooth_metric": meter[n]["freq_smooth_metric"] / c,
            }
        )
    return rows


def save_metrics_by_ports_csv(rows: List[Dict[str, float]], save_path: Path) -> None:
    if not rows:
        return
    cols = [
        "stage",
        "num_ports",
        "count",
        "s_rmse_complex",
        "s_mae_db",
        "reciprocity_violation",
        "passivity_violation_rate",
        "freq_smooth_metric",
    ]
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def plot_port_group_benchmark(rows: List[Dict[str, float]], save_path: Path, stage: str = "test") -> None:
    target = [r for r in rows if str(r.get("stage", "")) == stage]
    if not target:
        return
    ports = [int(r["num_ports"]) for r in target]
    rmse = [float(r["s_rmse_complex"]) for r in target]
    mae_db = [float(r["s_mae_db"]) for r in target]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(ports, rmse, color="#2d6cdf")
    axes[0].set_xlabel("Num Ports")
    axes[0].set_ylabel("Complex RMSE")
    axes[0].set_title(f"{stage} RMSE by Port Group")
    axes[0].grid(True, alpha=0.25, axis="y")

    axes[1].bar(ports, mae_db, color="#e86f51")
    axes[1].set_xlabel("Num Ports")
    axes[1].set_ylabel("MAE (dB)")
    axes[1].set_title(f"{stage} MAE(dB) by Port Group")
    axes[1].grid(True, alpha=0.25, axis="y")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def write_run_summary(
    save_path: Path,
    run_dir: Path,
    args: argparse.Namespace,
    dataset_stats: Dict[str, object],
    best_metric_name: str,
    best_metric_value: float,
    test_log: Dict[str, float],
) -> None:
    lines = [
        "# Run Summary",
        "",
        f"- run_dir: `{run_dir}`",
        f"- best_metric: `{best_metric_name}`",
        f"- best_metric_value: `{best_metric_value:.6g}`",
        f"- epochs: `{args.epochs}`",
        f"- batch_size: `{args.batch_size}`",
        f"- dataset_samples: `{dataset_stats.get('num_samples', 0)}`",
        "",
        "## Test Metrics",
    ]
    for k in sorted(test_log.keys()):
        lines.append(f"- {k}: `{test_log[k]:.6g}`")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text("\n".join(lines), encoding="utf-8")


def save_prior_checkpoint(
    model: TwoDThreeDInverseModel,
    save_path: Path,
    args: argparse.Namespace,
    runtime_info: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "prior_fno": model.prior_fno.state_dict(),
        "args": vars(args),
        "runtime_info": runtime_info,
    }
    if extra:
        payload.update(extra)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, save_path)
    print(f"saved prior checkpoint: {save_path}", flush=True)

def set_prior_trainable(model: TwoDThreeDInverseModel, enabled: bool) -> None:
    for p in model.prior_fno.parameters():
        p.requires_grad = bool(enabled)

def pretrain_2d_prior(
    model: TwoDThreeDInverseModel,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    if args.prior_checkpoint:
        ckpt = Path(args.prior_checkpoint)
        if ckpt.exists():
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "prior_fno" in sd:
                model.prior_fno.load_state_dict(sd["prior_fno"], strict=False)
            elif isinstance(sd, dict) and "model" in sd and "prior_fno" in sd["model"]:
                model.prior_fno.load_state_dict(sd["model"]["prior_fno"], strict=False)
            else:
                model.prior_fno.load_state_dict(sd, strict=False)
            print(f"Loaded prior checkpoint: {ckpt}")
        else:
            print(f"Prior checkpoint not found, skip load: {ckpt}")

    if args.prior_epochs <= 0:
        if bool(getattr(args, "require_prior_pretrain", False)):
            raise ValueError("--require_prior_pretrain was set, but --prior_epochs <= 0")
        return {"epochs": 0, "final_loss": None}

    prior_dir = Path(args.dataset_2d_dir)
    if not prior_dir.exists():
        raise FileNotFoundError(f"2D prior dataset not found: {prior_dir}")

    ds = TwoDFieldDataset(args.dataset_2d_dir, limit=args.prior_max_samples)
    dl = DataLoader(
        ds,
        batch_size=args.prior_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    optim = torch.optim.AdamW(model.prior_fno.parameters(), lr=args.prior_lr, weight_decay=args.weight_decay, foreach=False)
    print(f"Start 2D prior pretrain on {len(ds)} samples for {args.prior_epochs} epochs")
    model.train()
    final_ep_loss = None
    for ep in range(1, args.prior_epochs + 1):
        ep_loss = 0.0
        iterator = dl
        if not args.disable_tqdm:
            iterator = tqdm(dl, desc=f"prior {ep:03d}/{args.prior_epochs:03d}", leave=False, dynamic_ncols=True)
        for prior_step, batch in enumerate(iterator, start=1):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            cond = batch.get("cond")
            if torch.is_tensor(cond):
                cond = cond.to(device)
            pred, _ = model.prior_fno(x, cond=cond)
            loss = F.mse_loss(pred, y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.prior_fno.parameters(), max_norm=1.0)
            optim.step()
            ep_loss += loss.item()
            if not args.disable_tqdm:
                iterator.set_postfix({"mse": f"{loss.item():.4e}"})
            elif args.log_every_steps > 0:
                if prior_step % args.log_every_steps == 0 or prior_step == len(dl):
                    print(
                        f"[prior][epoch {ep:03d}/{args.prior_epochs:03d}] "
                        f"step={prior_step}/{len(dl)} mse={loss.item():.6e}",
                        flush=True,
                    )
        ep_loss /= max(len(dl), 1)
        final_ep_loss = ep_loss
        print(f"[prior] epoch {ep:03d}/{args.prior_epochs:03d} loss={ep_loss:.6f}", flush=True)

    if args.freeze_prior_after_pretrain:
        for p in model.prior_fno.parameters():
            p.requires_grad = False
        print("Prior FNO is frozen after pretraining.")
    return {"epochs": int(args.prior_epochs), "final_loss": final_ep_loss, "num_samples": int(len(ds))}


def run_epoch(
    model: TwoDThreeDInverseModel,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
    args: argparse.Namespace,
    stage: str = "train",
    epoch: int = 0,
    total_epochs: int = 0,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    meter = defaultdict(float)
    steps = 0
    grad_accum_steps = 1
    if is_train:
        grad_accum_steps = max(1, int(getattr(args, "grad_accum_steps", 1)))
    if is_train:
        max_batches = int(getattr(args, "max_train_batches", 0) or 0)
    elif str(stage).startswith("val_labeled") or "labeled" in str(stage):
        max_batches = int(getattr(args, "max_labeled_eval_batches", 0) or 0)
    elif str(stage).startswith("test"):
        max_batches = int(getattr(args, "max_test_batches", 0) or 0)
    else:
        max_batches = int(getattr(args, "max_val_batches", 0) or 0)
    target_steps = len(loader)
    if max_batches > 0:
        target_steps = min(target_steps, max_batches)
    if bool(getattr(args, "dry_run", False)):
        target_steps = min(target_steps, 1)

    prefix = f"{stage}"
    if total_epochs > 0:
        prefix = f"{stage} {epoch:03d}/{total_epochs:03d}"
    pbar: Optional[tqdm] = None
    if not args.disable_tqdm:
        # Create bar after first step to avoid an extra 0% line before actual compute starts.
        pbar = None
    elif args.log_every_steps > 0:
        print(
            f"[{prefix}] start: steps={target_steps}/{len(loader)}, "
            f"batch_size={getattr(loader, 'batch_size', 'na')}, "
            f"grad_accum={grad_accum_steps}",
            flush=True,
        )

    t_iter_end = time.perf_counter()
    for batch in loader:
        t_after_batch_fetch = time.perf_counter()
        data_wait = t_after_batch_fetch - t_iter_end
        steps += 1
        batch = move_batch_to_device(batch, device)
        s_closure_stats = prepare_s_closure_excitation_batch(
            batch=batch,
            args=args,
            epoch=epoch,
            step=steps,
            is_train=is_train,
        )
        t_compute_start = time.perf_counter()
        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(batch)
                s_loss_weights = batch.get("s_loss_weights", None)
                s_objective_weight = (
                    s_loss_weights.float().mean().clamp(min=0.0, max=1.0)
                    if torch.is_tensor(s_loss_weights)
                    else out["field_pred"].new_tensor(1.0)
                )
                predict_s = "s_pred" in out
                zero_scalar = out["field_pred"].new_tensor(0.0)
                direct_s_weight, field_to_s_weight, field_s_blend_effective = compute_s_supervision_weights(args, epoch)
                if predict_s:
                    s_loss = balanced_masked_mse(
                        out["s_pred"],
                        batch["targets"],
                        batch["target_mask"],
                        sample_weight=s_loss_weights if torch.is_tensor(s_loss_weights) else None,
                    )
                else:
                    s_loss = zero_scalar
                field_terms = field_reconstruction_terms(
                    out["field_pred"],
                    batch["field_labels"],
                    batch["field_label_mask"],
                    batch["layer_mask"],
                    batch["images"],
                    metal_threshold=float(getattr(args, "maxwell_metal_threshold", 0.5)),
                    hotspot_top_fraction=float(getattr(args, "hotspot_top_fraction", 0.10)),
                    hotspot_weight_boost=float(getattr(args, "hotspot_weight_boost", 4.0)),
                    hotspot_false_positive_weight=float(getattr(args, "hotspot_false_positive_weight", 0.10)),
                    hotspot_false_positive_margin=float(getattr(args, "hotspot_false_positive_margin", 0.05)),
                    hotspot_h_weight=float(getattr(args, "hotspot_h_weight", 0.25)),
                    hotspot_soft_power=float(getattr(args, "hotspot_soft_power", 2.0)),
                    highfreq_h_weight=float(getattr(args, "field_highfreq_h_weight", 0.25)),
                    highpass_kernel=int(getattr(args, "field_highpass_kernel", 9)),
                    spectral_min_radius=float(getattr(args, "field_spectral_min_radius", 0.18)),
                    spectral_weight_power=float(getattr(args, "field_spectral_weight_power", 1.0)),
                    xstripe_grad_weight=float(getattr(args, "field_xstripe_grad_weight", 0.5)),
                    xstripe_min_strength=float(getattr(args, "field_xstripe_min_strength", 0.0)),
                    xstripe_strength_scale=float(getattr(args, "field_xstripe_strength_scale", 0.05)),
                    inactive_layer_threshold=float(getattr(args, "field_inactive_layer_threshold", 0.05)),
                    inactive_h_weight=float(getattr(args, "field_inactive_h_weight", 0.25)),
                    compute_xstripe=float(getattr(args, "lambda_field_xstripe", 0.0)) > 0.0,
                )
                labeled = field_terms["labeled"]
                field_complex_loss = field_terms["complex_mse"]
                field_mag_loss = field_terms["mag_loss"]
                field_grad_loss = field_terms["grad_loss"]
                field_corr_loss = field_terms["corr_loss"]
                field_laplacian_loss = field_terms["laplacian_loss"]
                field_highpass_loss = field_terms["highpass_loss"]
                field_spectral_loss = field_terms["spectral_loss"]
                field_xstripe_loss = field_terms["xstripe_loss"]
                field_energy_loss = field_terms["energy_loss"]
                field_inactive_layer_loss = field_terms["inactive_layer_loss"]
                if bool(getattr(args, "field_gain_head", True)):
                    field_gain_loss, field_gain_metrics = field_gain_supervision_loss(
                        out.get("field_gain"),
                        batch["field_labels"],
                        batch["field_label_mask"],
                        batch["layer_mask"],
                        batch["images"],
                        metal_threshold=float(getattr(args, "maxwell_metal_threshold", 0.5)),
                        min_gt_gain=float(getattr(args, "field_gain_min_gt", 1.0e-3)),
                        hy_weight=float(getattr(args, "field_gain_hy_weight", 0.25)),
                    )
                else:
                    field_gain_loss = torch.zeros_like(s_loss)
                    field_gain_metrics = {
                        "field_gain_ez_pred": 0.0,
                        "field_gain_ez_gt": 0.0,
                        "field_gain_ez_ratio": 0.0,
                        "field_gain_hy_pred": 0.0,
                        "field_gain_hy_gt": 0.0,
                        "field_gain_hy_ratio": 0.0,
                        "field_gain_active_layers": 0.0,
                    }
                field_hotspot_loss = field_terms["hotspot_loss"]
                field_hotspot_topk_loss = field_terms["hotspot_topk_loss"]
                field_hotspot_false_positive_loss = field_terms["hotspot_false_positive_loss"]
                field_hotspot_soft_iou_loss = field_terms["hotspot_soft_iou_loss"]
                field_off_port_false_bright_loss = field_terms["off_port_false_bright_loss"]
                field_hotspot_iou = field_terms["hotspot_iou"]
                field_hotspot_soft_iou = field_terms["hotspot_soft_iou"]
                field_hotspot_recall = field_terms["hotspot_recall"]
                if labeled.item() < 1.0:
                    field_complex_loss = torch.zeros_like(s_loss)
                    field_mag_loss = torch.zeros_like(s_loss)
                    field_grad_loss = torch.zeros_like(s_loss)
                    field_corr_loss = torch.zeros_like(s_loss)
                    field_laplacian_loss = torch.zeros_like(s_loss)
                    field_highpass_loss = torch.zeros_like(s_loss)
                    field_spectral_loss = torch.zeros_like(s_loss)
                    field_xstripe_loss = torch.zeros_like(s_loss)
                    field_energy_loss = torch.zeros_like(s_loss)
                    field_inactive_layer_loss = torch.zeros_like(s_loss)
                    field_gain_loss = torch.zeros_like(s_loss)
                    field_hotspot_loss = torch.zeros_like(s_loss)
                    field_hotspot_topk_loss = torch.zeros_like(s_loss)
                    field_hotspot_false_positive_loss = torch.zeros_like(s_loss)
                    field_hotspot_soft_iou_loss = torch.zeros_like(s_loss)
                    field_off_port_false_bright_loss = torch.zeros_like(s_loss)
                    field_hotspot_iou = torch.zeros_like(s_loss)
                    field_hotspot_soft_iou = torch.zeros_like(s_loss)
                    field_hotspot_recall = torch.zeros_like(s_loss)
                field_recon_loss = (
                    float(getattr(args, "lambda_field", 0.0)) * field_complex_loss
                    + float(getattr(args, "lambda_field_mag", 0.0)) * field_mag_loss
                    + float(getattr(args, "lambda_field_grad", 0.0)) * field_grad_loss
                    + float(getattr(args, "lambda_field_corr", 0.0)) * field_corr_loss
                    + float(getattr(args, "lambda_field_laplacian", 0.0)) * field_laplacian_loss
                    + float(getattr(args, "lambda_field_highpass", 0.0)) * field_highpass_loss
                    + float(getattr(args, "lambda_field_spectral", 0.0)) * field_spectral_loss
                    + float(getattr(args, "lambda_field_xstripe", 0.0)) * field_xstripe_loss
                    + float(getattr(args, "lambda_field_energy", 0.0)) * field_energy_loss
                    + float(getattr(args, "lambda_field_inactive_layer", 0.0)) * field_inactive_layer_loss
                    + float(getattr(args, "lambda_field_hotspot", 0.0)) * field_hotspot_loss
                    + float(getattr(args, "lambda_field_hotspot_topk", 0.0)) * field_hotspot_topk_loss
                    + float(getattr(args, "lambda_field_soft_hotspot_iou", 0.0)) * field_hotspot_soft_iou_loss
                    + float(getattr(args, "lambda_field_false_bright", 0.0)) * field_off_port_false_bright_loss
                )
                f_loss = field_recon_loss + float(getattr(args, "lambda_field_gain", 0.0)) * field_gain_loss

                p_loss = out["delta_field"].pow(2).mean() * float(getattr(args, "prior_loss_scale", 1.0))
                sm_loss = smoothness_loss(out["field_pred"], batch["layer_mask"])
                geometry_shape_weight = (
                    float(getattr(args, "lambda_roi_outside", 0.0))
                    + float(getattr(args, "lambda_source_focus", 0.0))
                    + float(getattr(args, "lambda_metal_e_suppression", 0.0))
                    + float(getattr(args, "lambda_roi_smooth", 0.0))
                )
                geometry_shape_field = out["field_pred"] if geometry_shape_weight != 0.0 else out["field_pred"].detach()
                (
                    roi_outside_loss,
                    source_focus_loss,
                    metal_e_suppression_loss,
                    roi_smooth_loss,
                    geometry_shape_metrics,
                ) = geometry_shape_regularization_loss(
                    geometry_shape_field,
                    batch["images"],
                    batch["excitation_masks"],
                    batch["layer_mask"],
                    metal_threshold=float(getattr(args, "maxwell_metal_threshold", 0.5)),
                    roi_dilation_px=int(getattr(args, "roi_dilation_px", 3)),
                    source_dilation_px=int(getattr(args, "source_dilation_px", 4)),
                    source_focus_margin=float(getattr(args, "source_focus_margin", 0.10)),
                    hy_weight=float(getattr(args, "metal_hy_weight", 0.25)),
                )
                boundary_loss = boundary_consistency_loss(
                    out["field_pred"],
                    out["boundary_condition_map"],
                    batch["layer_mask"],
                    amplitude_mode=str(getattr(args, "boundary_amplitude_mode", "raw")),
                    hy_weight=float(getattr(args, "boundary_hy_weight", 1.0)),
                )
                port_power_lambda = ramp_weight(
                    float(getattr(args, "lambda_port_power", 0.0)),
                    epoch,
                    1,
                    int(getattr(args, "port_drive_warmup_epochs", 0)),
                )
                port_power_field = out["field_pred"] if port_power_lambda != 0.0 else out["field_pred"].detach()
                port_power_loss, port_power_metrics = port_power_flow_loss(
                    port_power_field,
                    out["boundary_condition_map"],
                    batch["layer_mask"],
                    amplitude_mode=str(getattr(args, "port_power_amplitude_mode", "normalized")),
                    sign_weight=float(getattr(args, "port_power_sign_weight", 0.25)),
                )
                maxwell_start_epoch = int(getattr(args, "maxwell_start_epoch", 1))
                maxwell_warmup_epochs = int(getattr(args, "maxwell_warmup_epochs", 0))
                metal_lambda = ramp_weight(
                    float(getattr(args, "lambda_metal_boundary", 0.0)),
                    epoch,
                    maxwell_start_epoch,
                    maxwell_warmup_epochs,
                )
                metal_field = out["field_pred"] if metal_lambda != 0.0 else out["field_pred"].detach()
                metal_boundary_loss, metal_boundary_metrics = metal_boundary_condition_loss(
                    metal_field,
                    batch["images"],
                    batch["layer_mask"],
                    metal_threshold=float(getattr(args, "maxwell_metal_threshold", 0.5)),
                    hy_weight=float(getattr(args, "metal_hy_weight", 0.25)),
                )
                field_calibration_loss = field_calibration_regularization(
                    out["field_calibration_params"],
                    batch["layer_mask"],
                )
                field_local_calibration_loss = field_calibration_regularization(
                    out["field_local_calibration_params"],
                    batch["layer_mask"],
                )
                field_local_smooth_loss = local_calibration_smoothness_loss(
                    out["field_local_calibration_params"],
                    batch["layer_mask"],
                )
                field_spatial_refine_loss = field_calibration_regularization(
                    out["field_spatial_residual_lowres"],
                    batch["layer_mask"],
                )
                field_spatial_smooth_loss = local_calibration_smoothness_loss(
                    out["field_spatial_residual_lowres"],
                    batch["layer_mask"],
                )
                field_geometry_residual = out.get("field_geometry_residual_full")
                if torch.is_tensor(field_geometry_residual):
                    field_geometry_residual_loss = field_calibration_regularization(
                        field_geometry_residual,
                        batch["layer_mask"],
                    )
                else:
                    field_geometry_residual_loss = zero_scalar
                helmholtz_lambda = ramp_weight(
                    float(getattr(args, "lambda_field_helmholtz", 0.0)),
                    epoch,
                    maxwell_start_epoch,
                    maxwell_warmup_epochs,
                )
                helmholtz_field = out["field_pred"] if helmholtz_lambda != 0.0 else out["field_pred"].detach()
                field_helmholtz_loss = field_helmholtz_residual_loss(
                    helmholtz_field,
                    batch["images"],
                    batch["scalars"],
                    batch["layer_mask"],
                    grid_dl_m=batch.get("grid_dl_m"),
                    grid_dx_m=batch.get("grid_dx_m"),
                    grid_dy_m=batch.get("grid_dy_m"),
                    label_reference_freq_hz=batch.get("label_reference_freq_hz"),
                    default_ref_freq_hz=float(getattr(args, "stage2_boundary_default_ref_freq_ghz", 10.0)) * 1.0e9,
                    metal_threshold=float(getattr(args, "maxwell_metal_threshold", 0.5)),
                )
                layer_flux_lambda = ramp_weight(
                    float(getattr(args, "lambda_layer_flux_continuity", 0.0)),
                    epoch,
                    maxwell_start_epoch,
                    maxwell_warmup_epochs,
                )
                layer_flux_field = out["field_pred"] if layer_flux_lambda != 0.0 else out["field_pred"].detach()
                layer_flux_continuity = layer_flux_continuity_loss(
                    layer_flux_field,
                    batch["images"],
                    batch["scalars"],
                    batch["layer_mask"],
                    metal_threshold=float(getattr(args, "maxwell_metal_threshold", 0.5)),
                    scale_floor=float(getattr(args, "layer_flux_scale_floor", 0.05)),
                )
                te_curl_lambda = ramp_weight(
                    float(getattr(args, "lambda_te_curl", 0.0)),
                    epoch,
                    maxwell_start_epoch,
                    maxwell_warmup_epochs,
                )
                te_curl_field = out["field_pred"] if te_curl_lambda != 0.0 else out["field_pred"].detach()
                te_curl_loss = te_curl_consistency_loss(
                    te_curl_field,
                    batch["images"],
                    batch["layer_mask"],
                    grid_dl_m=batch.get("grid_dl_m"),
                    grid_dx_m=batch.get("grid_dx_m"),
                    label_reference_freq_hz=batch.get("label_reference_freq_hz"),
                    default_ref_freq_hz=float(getattr(args, "stage2_boundary_default_ref_freq_ghz", 10.0)) * 1.0e9,
                    metal_threshold=float(getattr(args, "maxwell_metal_threshold", 0.5)),
                    curl_sign=str(getattr(args, "te_curl_sign", "plus")),
                )
                port_drive_lambda = ramp_weight(
                    float(getattr(args, "lambda_port_drive", 0.0)),
                    epoch,
                    1,
                    int(getattr(args, "port_drive_warmup_epochs", 0)),
                )
                source_energy_floor_lambda = ramp_weight(
                    float(getattr(args, "lambda_source_energy_floor", 0.0)),
                    epoch,
                    1,
                    int(getattr(args, "port_drive_warmup_epochs", 0)),
                )
                source_energy_match_lambda = ramp_weight(
                    float(getattr(args, "lambda_source_energy_match", 0.0)),
                    epoch,
                    1,
                    int(getattr(args, "source_energy_match_warmup_epochs", 0)),
                )
                port_drive_field = (
                    out["field_pred"]
                    if (port_drive_lambda != 0.0 or source_energy_floor_lambda != 0.0)
                    else out["field_pred"].detach()
                )
                port_drive_loss, source_energy_floor_loss, port_drive_metrics = port_modal_drive_loss(
                    port_drive_field,
                    out["boundary_condition_map"],
                    batch["excitation_masks"],
                    batch["layer_mask"],
                    dilation_px=int(getattr(args, "port_drive_dilation_px", 2)),
                    energy_floor=float(getattr(args, "source_energy_floor", 0.02)),
                    hy_weight=float(getattr(args, "port_drive_hy_weight", 0.25)),
                    amplitude_mode=str(getattr(args, "port_drive_amplitude_mode", "raw")),
                )
                source_energy_match_field = (
                    out["field_pred"]
                    if source_energy_match_lambda != 0.0
                    else out["field_pred"].detach()
                )
                source_energy_match, source_energy_match_metrics = source_energy_match_loss(
                    source_energy_match_field,
                    batch["field_labels"],
                    batch["field_label_mask"],
                    batch["excitation_masks"],
                    batch["layer_mask"],
                    dilation_px=int(getattr(args, "source_energy_match_dilation_px", 4)),
                    min_gt_energy=float(getattr(args, "source_energy_match_min_gt", 1.0e-6)),
                )
                modal_projection_source = str(getattr(args, "field_to_s_field_source", "final") or "final").strip().lower()
                modal_per_port_field = out["per_port_field"]
                if modal_projection_source == "pre_geometry":
                    maybe_pre_geometry = out.get("per_port_field_pre_geometry")
                    if torch.is_tensor(maybe_pre_geometry):
                        modal_per_port_field = maybe_pre_geometry
                if float(getattr(args, "lambda_port_proxy", 0.0)) != 0.0:
                    port_proxy_loss, port_proxy_metrics = port_proxy_consistency_loss(
                        per_port_field=modal_per_port_field,
                        s_true=batch["targets"],
                        freq_mask=batch["freq_mask"],
                        num_ports=batch["num_ports"],
                        per_port_valid_mask=batch["per_port_valid_mask"],
                        per_port_source_flags=batch["per_port_source_flags"],
                        freq_stride=args.physics_freq_stride,
                        mode=args.port_proxy_mode,
                    )
                else:
                    port_proxy_loss = zero_scalar
                    port_proxy_metrics = {
                        "port_proxy_mode": str(getattr(args, "port_proxy_mode", "full")),
                        "port_proxy_group_mae": 0.0,
                        "port_proxy_all_mae": 0.0,
                        "port_proxy_source_mae": 0.0,
                        "port_proxy_load_mae": 0.0,
                    }
                if float(field_to_s_weight) != 0.0:
                    field_to_s_loss, field_to_s_metrics = field_to_s_modal_proxy_loss(
                        per_port_field=modal_per_port_field,
                        per_port_masks=batch["per_port_masks"],
                        per_port_layer_valid=(
                            out.get("per_port_layer_valid_pre_geometry")
                            if modal_projection_source == "pre_geometry"
                            else out.get("per_port_layer_valid")
                        ),
                        per_port_layer_area=(
                            out.get("per_port_layer_area_pre_geometry")
                            if modal_projection_source == "pre_geometry"
                            else out.get("per_port_layer_area")
                        ),
                        s_true=batch["targets"],
                        target_mask=batch["target_mask"],
                        freqs=batch["freqs"],
                        freq_mask=batch["freq_mask"],
                        num_ports=batch["num_ports"],
                        layer_mask=batch["layer_mask"],
                        per_port_valid_mask=batch["per_port_valid_mask"],
                        per_port_direction_codes=batch["per_port_direction_codes"],
                        label_excitation_ports=batch["label_excitation_ports"],
                        label_reference_freq_hz=batch["label_reference_freq_hz"],
                        has_explicit_excitation=batch.get("has_explicit_excitation"),
                        active_mask=batch.get("s_closure_active"),
                        default_ref_freq_hz=float(getattr(args, "stage2_boundary_default_ref_freq_ghz", 10.0)) * 1.0e9,
                        mag_weight=float(getattr(args, "field_to_s_mag_weight", 0.25)),
                        incident_weight=float(getattr(args, "field_to_s_incident_weight", 0.25)),
                        scale_weight=float(getattr(args, "field_to_s_scale_weight", 0.0)),
                    )
                else:
                    field_to_s_loss = zero_scalar
                    field_to_s_metrics = {
                        "field_to_s_samples": 0.0,
                        "field_to_s_complex_loss": 0.0,
                        "field_to_s_scale_loss": 0.0,
                        "field_to_s_mag_mae": 0.0,
                        "field_to_s_incident_mae": 0.0,
                        "field_to_s_overlap": 0.0,
                    }
                if predict_s:
                    rec_loss, pass_loss, freq_phys_loss, phys_metrics = physics_consistency_terms(
                        s_pred=out["s_pred"],
                        freq_mask=batch["freq_mask"],
                        num_ports=batch["num_ports"],
                        freq_stride=args.physics_freq_stride,
                    )
                else:
                    rec_loss = zero_scalar
                    pass_loss = zero_scalar
                    freq_phys_loss = zero_scalar
                    phys_metrics = {
                        "reciprocity_violation": float("nan"),
                        "passivity_violation_rate": float("nan"),
                        "freq_smooth_metric": float("nan"),
                    }

                total = (
                    direct_s_weight * s_loss * s_objective_weight
                    + f_loss
                    + args.lambda_boundary * boundary_loss
                    + port_power_lambda * port_power_loss
                    + metal_lambda * metal_boundary_loss
                    + args.lambda_field_calibration * field_calibration_loss
                    + args.lambda_field_local_calibration * field_local_calibration_loss
                    + args.lambda_field_local_smooth * field_local_smooth_loss
                    + args.lambda_field_spatial_refine * field_spatial_refine_loss
                    + args.lambda_field_spatial_smooth * field_spatial_smooth_loss
                    + float(getattr(args, "lambda_field_geometry_residual", 0.0)) * field_geometry_residual_loss
                    + helmholtz_lambda * field_helmholtz_loss
                    + layer_flux_lambda * layer_flux_continuity
                    + te_curl_lambda * te_curl_loss
                    + port_drive_lambda * port_drive_loss
                    + source_energy_floor_lambda * source_energy_floor_loss
                    + source_energy_match_lambda * source_energy_match
                    + field_to_s_weight * field_to_s_loss * s_objective_weight
                    + args.lambda_prior * p_loss
                    + args.lambda_smooth * sm_loss
                    + float(getattr(args, "lambda_roi_outside", 0.0)) * roi_outside_loss
                    + float(getattr(args, "lambda_source_focus", 0.0)) * source_focus_loss
                    + float(getattr(args, "lambda_metal_e_suppression", 0.0)) * metal_e_suppression_loss
                    + float(getattr(args, "lambda_roi_smooth", 0.0)) * roi_smooth_loss
                    + args.lambda_port_proxy * port_proxy_loss * s_objective_weight
                    + args.lambda_reciprocity * rec_loss * s_objective_weight * float(direct_s_weight > 0.0)
                    + args.lambda_passivity * pass_loss * s_objective_weight * float(direct_s_weight > 0.0)
                    + args.lambda_freq_smooth * freq_phys_loss * s_objective_weight * float(direct_s_weight > 0.0)
                )

            if is_train:
                if (steps - 1) % grad_accum_steps == 0:
                    optimizer.zero_grad(set_to_none=True)
                backward_total = total / float(grad_accum_steps)
                should_step = (steps % grad_accum_steps == 0) or (steps >= target_steps) or bool(args.dry_run)
                if scaler is not None and use_amp:
                    scaler.scale(backward_total).backward()
                    if should_step:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                else:
                    backward_total.backward()
                    if should_step:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        compute_time = time.perf_counter() - t_compute_start
        t_iter_end = time.perf_counter()

        with torch.no_grad():
            if "s_pred" in out:
                s_metrics = compute_s_error_metrics(
                    s_pred=out["s_pred"],
                    s_true=batch["targets"],
                    target_mask=batch["target_mask"],
                    freq_mask=batch["freq_mask"],
                    num_ports=batch["num_ports"],
                )
            else:
                s_metrics = {"s_rmse_complex": float("nan"), "s_mae_db": float("nan")}

        meter["total"] += total.item()
        meter["s_loss"] += s_loss.item()
        meter["field_loss"] += f_loss.item()
        meter["field_recon_loss"] += field_recon_loss.item()
        meter["field_complex_loss"] += field_complex_loss.item()
        meter["field_mag_loss"] += field_mag_loss.item()
        meter["field_grad_loss"] += field_grad_loss.item()
        meter["field_corr_loss"] += field_corr_loss.item()
        meter["field_laplacian_loss"] += field_laplacian_loss.item()
        meter["field_highpass_loss"] += field_highpass_loss.item()
        meter["field_spectral_loss"] += field_spectral_loss.item()
        meter["field_xstripe_loss"] += field_xstripe_loss.item()
        meter["field_energy_loss"] += field_energy_loss.item()
        meter["field_inactive_layer_loss"] += field_inactive_layer_loss.item()
        meter["field_gain_loss"] += field_gain_loss.item()
        meter["field_gain_ez_pred"] += float(field_gain_metrics["field_gain_ez_pred"])
        meter["field_gain_ez_gt"] += float(field_gain_metrics["field_gain_ez_gt"])
        meter["field_gain_ez_ratio"] += float(field_gain_metrics["field_gain_ez_ratio"])
        meter["field_gain_hy_pred"] += float(field_gain_metrics["field_gain_hy_pred"])
        meter["field_gain_hy_gt"] += float(field_gain_metrics["field_gain_hy_gt"])
        meter["field_gain_hy_ratio"] += float(field_gain_metrics["field_gain_hy_ratio"])
        meter["field_gain_active_layers"] += float(field_gain_metrics["field_gain_active_layers"])
        meter["field_hotspot_loss"] += field_hotspot_loss.item()
        meter["field_hotspot_topk_loss"] += field_hotspot_topk_loss.item()
        meter["field_hotspot_false_positive_loss"] += field_hotspot_false_positive_loss.item()
        meter["field_hotspot_soft_iou_loss"] += field_hotspot_soft_iou_loss.item()
        meter["field_off_port_false_bright_loss"] += field_off_port_false_bright_loss.item()
        meter["field_hotspot_iou"] += field_hotspot_iou.item()
        meter["field_hotspot_soft_iou"] += field_hotspot_soft_iou.item()
        meter["field_hotspot_recall"] += field_hotspot_recall.item()
        meter["boundary_loss"] += boundary_loss.item()
        meter["port_power_loss"] += port_power_loss.item()
        meter["port_power_profile_loss"] += float(port_power_metrics["port_power_profile_loss"])
        meter["port_power_sign_loss"] += float(port_power_metrics["port_power_sign_loss"])
        meter["port_power_active_px"] += float(port_power_metrics["port_power_active_px"])
        meter["port_power_target_rms"] += float(port_power_metrics["port_power_target_rms"])
        meter["port_power_pred_rms"] += float(port_power_metrics["port_power_pred_rms"])
        meter["metal_boundary_loss"] += metal_boundary_loss.item()
        meter["metal_ez_loss"] += float(metal_boundary_metrics["metal_ez_loss"])
        meter["metal_hy_loss"] += float(metal_boundary_metrics["metal_hy_loss"])
        meter["metal_active_px"] += float(metal_boundary_metrics["metal_active_px"])
        meter["field_calibration_loss"] += field_calibration_loss.item()
        meter["field_local_calibration_loss"] += field_local_calibration_loss.item()
        meter["field_local_smooth_loss"] += field_local_smooth_loss.item()
        meter["field_spatial_refine_loss"] += field_spatial_refine_loss.item()
        meter["field_spatial_smooth_loss"] += field_spatial_smooth_loss.item()
        meter["field_geometry_residual_loss"] += field_geometry_residual_loss.item()
        meter["field_helmholtz_loss"] += field_helmholtz_loss.item()
        meter["layer_flux_continuity_loss"] += layer_flux_continuity.item()
        meter["te_curl_loss"] += te_curl_loss.item()
        meter["port_drive_loss"] += port_drive_loss.item()
        meter["source_energy_floor_loss"] += source_energy_floor_loss.item()
        meter["source_energy_match_loss"] += source_energy_match.item()
        meter["port_drive_ez_loss"] += float(port_drive_metrics["port_drive_ez_loss"])
        meter["port_drive_hy_loss"] += float(port_drive_metrics["port_drive_hy_loss"])
        meter["port_drive_active_px"] += float(port_drive_metrics["port_drive_active_px"])
        meter["port_source_energy"] += float(port_drive_metrics["port_source_energy"])
        meter["source_energy_match_pred"] += float(source_energy_match_metrics["source_energy_match_pred"])
        meter["source_energy_match_gt"] += float(source_energy_match_metrics["source_energy_match_gt"])
        meter["source_energy_match_ratio"] += float(source_energy_match_metrics["source_energy_match_ratio"])
        meter["source_energy_match_active_layers"] += float(source_energy_match_metrics["source_energy_match_active_layers"])
        meter["source_energy_match_active_px"] += float(source_energy_match_metrics["source_energy_match_active_px"])
        meter["port_drive_ez_pred_rms"] += float(port_drive_metrics["port_drive_ez_pred_rms"])
        meter["port_drive_ez_target_rms"] += float(port_drive_metrics["port_drive_ez_target_rms"])
        meter["port_drive_ez_scale"] += float(port_drive_metrics["port_drive_ez_scale"])
        meter["port_drive_hy_pred_rms"] += float(port_drive_metrics["port_drive_hy_pred_rms"])
        meter["port_drive_hy_target_rms"] += float(port_drive_metrics["port_drive_hy_target_rms"])
        meter["port_drive_hy_scale"] += float(port_drive_metrics["port_drive_hy_scale"])
        meter["lambda_metal_boundary_effective"] += float(metal_lambda)
        meter["lambda_field_helmholtz_effective"] += float(helmholtz_lambda)
        meter["lambda_te_curl_effective"] += float(te_curl_lambda)
        meter["lambda_port_drive_effective"] += float(port_drive_lambda)
        meter["lambda_port_power_effective"] += float(port_power_lambda)
        meter["lambda_layer_flux_continuity_effective"] += float(layer_flux_lambda)
        meter["lambda_source_energy_floor_effective"] += float(source_energy_floor_lambda)
        meter["lambda_source_energy_match_effective"] += float(source_energy_match_lambda)
        meter["lambda_direct_s_effective"] += float(direct_s_weight)
        meter["lambda_field_to_s_effective"] += float(field_to_s_weight)
        meter["field_s_blend_effective"] += float(field_s_blend_effective)
        meter["s_closure_active_samples"] += float(s_closure_stats.get("s_closure_active_samples", 0.0))
        meter["s_closure_pseudo_samples"] += float(s_closure_stats.get("s_closure_pseudo_samples", 0.0))
        meter["field_to_s_loss"] += field_to_s_loss.item()
        meter["prior_loss"] += p_loss.item()
        meter["smooth_loss"] += sm_loss.item()
        meter["roi_outside_loss"] += roi_outside_loss.item()
        meter["source_focus_loss"] += source_focus_loss.item()
        meter["metal_e_suppression_loss"] += metal_e_suppression_loss.item()
        meter["roi_smooth_loss"] += roi_smooth_loss.item()
        meter["roi_outside_active_px"] += float(geometry_shape_metrics["roi_outside_active_px"])
        meter["source_focus_active_layers"] += float(geometry_shape_metrics["source_focus_active_layers"])
        meter["metal_e_suppression_active_px"] += float(geometry_shape_metrics["metal_e_suppression_active_px"])
        meter["roi_smooth_active_px"] += float(geometry_shape_metrics["roi_smooth_active_px"])
        meter["port_proxy_loss"] += port_proxy_loss.item()
        meter["reciprocity_loss"] += rec_loss.item()
        meter["passivity_loss"] += pass_loss.item()
        meter["freq_physics_loss"] += freq_phys_loss.item()
        meter["s_rmse_complex"] += float(s_metrics["s_rmse_complex"])
        meter["s_mae_db"] += float(s_metrics["s_mae_db"])
        meter["reciprocity_violation"] += float(phys_metrics["reciprocity_violation"])
        meter["passivity_violation_rate"] += float(phys_metrics["passivity_violation_rate"])
        meter["freq_smooth_metric"] += float(phys_metrics["freq_smooth_metric"])
        meter["port_proxy_group_mae"] += float(port_proxy_metrics["port_proxy_group_mae"])
        meter["port_proxy_all_mae"] += float(port_proxy_metrics["port_proxy_all_mae"])
        meter["port_proxy_source_mae"] += float(port_proxy_metrics["port_proxy_source_mae"])
        meter["port_proxy_load_mae"] += float(port_proxy_metrics["port_proxy_load_mae"])
        meter["field_to_s_complex_loss"] += float(field_to_s_metrics["field_to_s_complex_loss"])
        meter["field_to_s_scale_loss"] += float(field_to_s_metrics["field_to_s_scale_loss"])
        meter["field_to_s_mag_mae"] += float(field_to_s_metrics["field_to_s_mag_mae"])
        meter["field_to_s_incident_mae"] += float(field_to_s_metrics["field_to_s_incident_mae"])
        meter["field_to_s_overlap"] += float(field_to_s_metrics["field_to_s_overlap"])
        meter["field_to_s_samples"] += float(field_to_s_metrics["field_to_s_samples"])
        meter["labeled_batches"] += float(labeled.item() > 0)
        meter["data_wait_s"] += float(data_wait)
        meter["compute_s"] += float(compute_time)
        meter["iter_s"] += float(data_wait + compute_time)

        if not args.disable_tqdm:
            if pbar is None:
                pbar = tqdm(
                    total=target_steps,
                    desc=prefix,
                    leave=False,
                    dynamic_ncols=True,
                    initial=1,
                    bar_format="{desc}: {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}",
                )
            else:
                pbar.update(1)
            pbar.set_postfix(
                {
                    "tot": f"{total.item():.3e}",
                    "s": f"{s_loss.item():.3e}",
                    "rmse": f"{s_metrics['s_rmse_complex']:.3e}",
                    "f": f"{f_loss.item():.3e}",
                    "recon": f"{field_recon_loss.item():.3e}",
                    "feng": f"{field_energy_loss.item():.3e}",
                    "lap": f"{field_laplacian_loss.item():.3e}",
                    "hf": f"{field_highpass_loss.item():.3e}",
                    "gain": f"{field_gain_loss.item():.3e}",
                    "hot": f"{field_hotspot_topk_loss.item():.3e}",
                    "f2s": f"{field_to_s_loss.item():.3e}",
                    "roi": f"{roi_outside_loss.item():.3e}",
                    "src": f"{source_focus_loss.item():.3e}",
                    "bc": f"{boundary_loss.item():.3e}",
                    "ppow": f"{port_power_loss.item():.3e}",
                    "drive": f"{port_drive_loss.item():.3e}",
                    "pec": f"{metal_boundary_loss.item():.3e}",
                    "helm": f"{field_helmholtz_loss.item():.3e}",
                    "lflux": f"{layer_flux_continuity.item():.3e}",
                    "curl": f"{te_curl_loss.item():.3e}",
                    "cal": f"{field_calibration_loss.item():.3e}",
                    "lcal": f"{field_local_calibration_loss.item():.3e}",
                    "lsm": f"{field_local_smooth_loss.item():.3e}",
                    "sref": f"{field_spatial_refine_loss.item():.3e}",
                    "gres": f"{field_geometry_residual_loss.item():.3e}",
                    "ssm": f"{field_spatial_smooth_loss.item():.3e}",
                    "dt": f"{(data_wait * 1000.0):.1f}ms",
                    "ct": f"{(compute_time * 1000.0):.1f}ms",
                }
            )
        elif args.log_every_steps > 0:
            if steps % args.log_every_steps == 0 or steps == len(loader):
                avg_total = meter["total"] / max(steps, 1)
                avg_s = meter["s_loss"] / max(steps, 1)
                avg_f2s = meter["field_to_s_loss"] / max(steps, 1)
                avg_roi = meter["roi_outside_loss"] / max(steps, 1)
                avg_rmse = meter["s_rmse_complex"] / max(steps, 1)
                avg_wait_ms = 1000.0 * meter["data_wait_s"] / max(steps, 1)
                avg_compute_ms = 1000.0 * meter["compute_s"] / max(steps, 1)
                print(
                    f"[{prefix}] step={steps}/{target_steps} "
                    f"avg_total={avg_total:.6e} avg_s={avg_s:.6e} avg_f2s={avg_f2s:.6e} "
                    f"avg_roi={avg_roi:.6e} avg_rmse={avg_rmse:.6e} "
                    f"last_wait={data_wait*1000.0:.1f}ms last_compute={compute_time*1000.0:.1f}ms "
                    f"avg_wait={avg_wait_ms:.1f}ms avg_compute={avg_compute_ms:.1f}ms",
                    flush=True,
                )

        if args.dry_run or steps >= target_steps:
            break

    for k in list(meter.keys()):
        meter[k] /= max(steps, 1)
    if pbar is not None:
        pbar.close()
    return dict(meter)


def build_anchor_replay_args(args: argparse.Namespace) -> argparse.Namespace:
    """Return a narrow field-only loss config for supervised anchor replay."""
    replay_args = argparse.Namespace(**vars(args))
    replay_args.max_train_batches = int(getattr(args, "anchor_replay_steps_per_epoch", 0) or 0)
    replay_args.grad_accum_steps = 1
    replay_args.s_closure_pseudo_excitation = "none"
    replay_args.s_readout_source = "direct"
    replay_args.lambda_s = 0.0
    replay_args.lambda_direct_s = 0.0
    replay_args.lambda_field_to_s = 0.0
    replay_args.field_s_blend = 0.0
    replay_args.lambda_reciprocity = 0.0
    replay_args.lambda_passivity = 0.0
    replay_args.lambda_freq_smooth = 0.0
    replay_args.lambda_boundary = 0.0
    replay_args.lambda_metal_boundary = 0.0
    replay_args.lambda_field_calibration = 0.0
    replay_args.lambda_field_local_calibration = 0.0
    replay_args.lambda_field_local_smooth = 0.0
    replay_args.lambda_field_spatial_refine = 0.0
    replay_args.lambda_field_spatial_smooth = 0.0
    replay_args.lambda_field_geometry_residual = 0.0
    replay_args.lambda_prior = 0.0
    replay_args.lambda_smooth = 0.0
    replay_args.lambda_roi_outside = 0.0
    replay_args.lambda_source_focus = 0.0
    replay_args.lambda_metal_e_suppression = 0.0
    replay_args.lambda_roi_smooth = 0.0
    replay_args.lambda_port_drive = 0.0
    replay_args.lambda_port_power = 0.0
    replay_args.lambda_source_energy_floor = 0.0
    replay_args.lambda_source_energy_match = 0.0
    replay_args.lambda_port_proxy = 0.0
    replay_args.lambda_field_helmholtz = 0.0
    replay_args.lambda_layer_flux_continuity = 0.0
    replay_args.lambda_te_curl = 0.0
    replay_args.lambda_field_gain = 0.0
    replay_args.lambda_field_xstripe = 0.0

    replay_args.lambda_field = float(getattr(args, "anchor_replay_lambda_field", 100.0))
    replay_args.lambda_field_mag = float(getattr(args, "anchor_replay_lambda_field_mag", 0.0))
    replay_args.lambda_field_grad = float(getattr(args, "anchor_replay_lambda_field_grad", 0.0))
    replay_args.lambda_field_corr = float(getattr(args, "anchor_replay_lambda_field_corr", 0.0))
    replay_args.lambda_field_laplacian = float(getattr(args, "anchor_replay_lambda_field_laplacian", 0.0))
    replay_args.lambda_field_highpass = float(getattr(args, "anchor_replay_lambda_field_highpass", 0.0))
    replay_args.lambda_field_spectral = float(getattr(args, "anchor_replay_lambda_field_spectral", 0.0))
    replay_args.lambda_field_energy = float(getattr(args, "anchor_replay_lambda_field_energy", 0.0))
    replay_args.lambda_field_inactive_layer = float(getattr(args, "anchor_replay_lambda_field_inactive_layer", 0.0))
    replay_args.lambda_field_hotspot = float(getattr(args, "anchor_replay_lambda_field_hotspot", 0.0))
    replay_args.lambda_field_hotspot_topk = float(getattr(args, "anchor_replay_lambda_field_hotspot_topk", 0.0))
    replay_args.lambda_field_soft_hotspot_iou = float(
        getattr(args, "anchor_replay_lambda_field_soft_hotspot_iou", 0.0)
    )
    replay_args.lambda_field_false_bright = float(getattr(args, "anchor_replay_lambda_field_false_bright", 0.0))
    return replay_args


def append_prefixed_history_log(history: Dict[str, List[float]], prefix: str, log: Dict[str, float]) -> None:
    for key, value in sorted(log.items()):
        try:
            _append_aligned_history_value(history, f"{prefix}_{key}", float(value))
        except (TypeError, ValueError):
            continue


def train_joint(args: argparse.Namespace) -> None:
    configure_known_warnings()
    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device: {device}")
    print_runtime_info(device)
    runtime_info = collect_runtime_info(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            try:
                torch.backends.cuda.enable_flash_sdp(False)
            except Exception:
                pass

    run_dir = resolve_run_output_dir(args)
    checkpoints_dir = run_dir / "checkpoints"
    metrics_dir = run_dir / "metrics"
    figures_overview_dir = run_dir / "figures" / "overview"
    figures_milestones_dir = run_dir / "figures" / "milestones"
    figures_final_dir = run_dir / "figures" / "final"
    reports_dir = run_dir / "reports"
    for d in [
        checkpoints_dir,
        metrics_dir,
        figures_overview_dir,
        figures_milestones_dir,
        figures_final_dir,
        reports_dir,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    history_path = metrics_dir / "epoch_history.json"
    epoch_metrics_csv_path = metrics_dir / "epoch_metrics.csv"
    test_metrics_path = metrics_dir / "test_metrics.json"
    test_labeled_field_view_metrics_path = metrics_dir / "test_labeled_field_view_metrics.json"
    metrics_by_ports_path = metrics_dir / "metrics_by_ports.csv"
    physics_summary_path = metrics_dir / "physics_summary.json"
    split_summary_path = reports_dir / "split_summary.json"
    loss_curves_path = figures_overview_dir / "loss_curves.png"
    physics_curves_path = figures_overview_dir / "physics_curves.png"
    final_port_benchmark_path = figures_final_dir / "test_port_group_benchmark.png"
    best_path = checkpoints_dir / "model_best.pt"
    best_recon_path = checkpoints_dir / "model_best_recon.pt"
    best_joint_path = checkpoints_dir / "model_best_joint.pt"
    last_path = checkpoints_dir / "model_last.pt"

    (reports_dir / "run_config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "runtime_info.json").write_text(
        json.dumps(runtime_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    dataset = TUHH3DDataset(
        args.dataset_3d_dir,
        field_label_dir=args.field_label_dir,
        limit=args.max_3d_samples,
        dataset_index=args.dataset_3d_index,
        field_label_registry=args.field_label_registry,
        dataset_family_filter=args.dataset_family_filter,
        field_label_normalization=args.field_label_normalization,
    )
    dataset_stats = describe_dataset(
        dataset,
        field_label_dir=args.field_label_dir,
        field_label_registry=args.field_label_registry,
    )

    split_manifest_payload: Optional[Dict[str, object]] = None
    # SPLIT SELECTION ORDER:
    # 1) --split_manifest: explicit manifest decides train/val/test.
    # 2) directory split: dataset_root/train|val|test decides train/val/test.
    # 3) random split: generated from train_ratio/val_ratio when neither exists.
    if getattr(args, "split_manifest", ""):
        train_idx, val_idx, test_idx, split_manifest_payload = resolve_explicit_split_indices(
            dataset=dataset,
            manifest_path=args.split_manifest,
        )
        print(
            f"split_manifest: {args.split_manifest} -> "
            f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}",
            flush=True,
        )
    elif all((Path(args.dataset_3d_dir) / name).exists() for name in ("train", "val", "test")):
        train_idx, val_idx, test_idx, split_manifest_payload = resolve_directory_split_indices(
            dataset=dataset,
            dataset_root=args.dataset_3d_dir,
        )
        print(
            f"directory_split: {args.dataset_3d_dir} -> "
            f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}",
            flush=True,
        )
    else:
        strat_labels = [int(r.get("num_ports", 0)) for r in dataset.records]
        train_idx, val_idx, test_idx = split_indices(
            len(dataset),
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
            stratified_labels=strat_labels,
            stratified=args.stratified_split,
        )
    if bool(getattr(args, "expand_field_label_views", False)):
        train_set = FieldLabelViewDataset(
            dataset,
            train_idx,
            field_view_s_loss_weight=float(getattr(args, "field_view_s_loss_weight", 0.0)),
            field_view_repeat_factor=int(getattr(args, "field_view_repeat_factor", 1)),
        )
    else:
        train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    test_set = Subset(dataset, test_idx)
    print(f"split: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    split_mode = "random"
    if split_manifest_payload is not None:
        split_mode = str(split_manifest_payload.get("split_mode", "manifest"))
    split_summary = {
        "mode": split_mode,
        "split_manifest": str(getattr(args, "split_manifest", "")),
        "train": summarize_subset_records(dataset, train_idx),
        "val": summarize_subset_records(dataset, val_idx),
        "test": summarize_subset_records(dataset, test_idx),
    }
    if split_manifest_payload is not None:
        split_summary["manifest"] = split_manifest_payload
    split_summary_path.write_text(json.dumps(split_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    val_labeled_idx = [
        idx for idx in val_idx
        if dataset._has_field_label_for_record(dataset.records[idx])  # type: ignore[attr-defined]
    ]
    val_labeled_set = Subset(dataset, val_labeled_idx)
    print(f"labeled_val: {len(val_labeled_set)}/{len(val_set)}")
    val_labeled_field_view_set = FieldLabelViewDataset(
        dataset,
        val_idx,
        field_view_s_loss_weight=1.0,
        field_view_repeat_factor=1,
        include_base_items=False,
    )
    test_labeled_field_view_set = FieldLabelViewDataset(
        dataset,
        test_idx,
        field_view_s_loss_weight=1.0,
        field_view_repeat_factor=1,
        include_base_items=False,
    )
    anchor_replay_steps = int(getattr(args, "anchor_replay_steps_per_epoch", 0) or 0)
    anchor_replay_set: Optional[FieldLabelViewDataset] = None
    if anchor_replay_steps > 0:
        anchor_replay_set = FieldLabelViewDataset(
            dataset,
            train_idx,
            field_view_s_loss_weight=0.0,
            field_view_repeat_factor=int(getattr(args, "anchor_replay_repeat_factor", 1)),
            include_base_items=False,
        )
        if len(anchor_replay_set) < 1:
            print("[anchor_replay] disabled: no train field-label views found.", flush=True)
            anchor_replay_set = None
            anchor_replay_steps = 0
    print(
        "labeled_val_views: "
        f"views={val_labeled_field_view_set.num_field_views}, "
        f"base_samples={val_labeled_field_view_set.num_labeled_base_samples}/{len(val_set)}",
        flush=True,
    )
    print(
        "labeled_test_views: "
        f"views={test_labeled_field_view_set.num_field_views}, "
        f"base_samples={test_labeled_field_view_set.num_labeled_base_samples}/{len(test_set)}",
        flush=True,
    )
    if anchor_replay_set is not None:
        print(
            "anchor_replay: "
            f"views={len(anchor_replay_set)} "
            f"base_samples={anchor_replay_set.num_labeled_base_samples}/{len(train_idx)} "
            f"steps_per_epoch={anchor_replay_steps} "
            f"batch_size={int(getattr(args, 'anchor_replay_batch_size', 1))} "
            f"lambda_field={float(getattr(args, 'anchor_replay_lambda_field', 100.0)):.3f} "
            f"lambda_inactive={float(getattr(args, 'anchor_replay_lambda_field_inactive_layer', 0.0)):.3f} "
            f"lambda_soft_iou={float(getattr(args, 'anchor_replay_lambda_field_soft_hotspot_iou', 0.0)):.3f} "
            f"lambda_false_bright={float(getattr(args, 'anchor_replay_lambda_field_false_bright', 0.0)):.3f}",
            flush=True,
        )

    if isinstance(train_set, FieldLabelViewDataset):
        train_sampler = None
        labeled_sampling_stats = train_set.sampling_stats()
        labeled_sampling_stats.update(
            {
                "field_view_s_loss_weight": float(getattr(args, "field_view_s_loss_weight", 0.0)),
                "field_view_repeat_factor": int(getattr(args, "field_view_repeat_factor", 1)),
                "labeled_oversample_factor_ignored": float(args.labeled_oversample_factor),
                "family_balance_mode_ignored": str(args.family_balance_mode),
            }
        )
    else:
        train_sampler, labeled_sampling_stats = build_labeled_oversample_sampler(
            dataset=dataset,
            subset_indices=train_idx,
            oversample_factor=args.labeled_oversample_factor,
            epoch_multiplier=args.labeled_epoch_multiplier,
            family_balance_mode=args.family_balance_mode,
        )
    labeled_sampling_stats.update(
        {
            "num_val_labeled_base_samples": int(val_labeled_field_view_set.num_labeled_base_samples),
            "num_val_field_views": int(val_labeled_field_view_set.num_field_views),
            "num_test_labeled_base_samples": int(test_labeled_field_view_set.num_labeled_base_samples),
            "num_test_field_views": int(test_labeled_field_view_set.num_field_views),
            "anchor_replay_enabled": bool(anchor_replay_set is not None),
            "anchor_replay_steps_per_epoch": int(anchor_replay_steps),
            "anchor_replay_batch_size": int(getattr(args, "anchor_replay_batch_size", 1)),
            "anchor_replay_repeat_factor": int(getattr(args, "anchor_replay_repeat_factor", 1)),
            "num_anchor_replay_views": int(len(anchor_replay_set) if anchor_replay_set is not None else 0),
            "num_anchor_replay_unique_field_views": int(
                anchor_replay_set.num_unique_field_views if anchor_replay_set is not None else 0
            ),
            "num_anchor_replay_labeled_base_samples": int(
                anchor_replay_set.num_labeled_base_samples if anchor_replay_set is not None else 0
            ),
        }
    )
    (reports_dir / "labeled_sampling.json").write_text(
        json.dumps(labeled_sampling_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if labeled_sampling_stats.get("num_labeled_subset_samples", 0):
        print(
            "labeled_sampling: "
            f"enabled={labeled_sampling_stats.get('enabled')} "
            f"labeled_train={labeled_sampling_stats.get('num_labeled_subset_samples')}/{labeled_sampling_stats.get('num_subset_samples')} "
            f"effective_ratio={float(labeled_sampling_stats.get('effective_labeled_ratio', 0.0)):.3f} "
            f"draws={labeled_sampling_stats.get('num_sampler_draws')}",
            flush=True,
        )
    elif isinstance(train_set, FieldLabelViewDataset):
        print(
            "field_label_views: "
            f"base={labeled_sampling_stats.get('num_base_items')} "
            f"field_views={labeled_sampling_stats.get('num_unique_field_views')} "
            f"repeated_field_views={labeled_sampling_stats.get('num_field_views')} "
            f"total={labeled_sampling_stats.get('num_total_items')} "
            f"repeat={labeled_sampling_stats.get('field_view_repeat_factor')} "
            f"s_weight={labeled_sampling_stats.get('field_view_s_loss_weight')}",
            flush=True,
        )

    collate_fn = HybridCollateFn(
        max_freq_len=dataset.max_freq_len,
        max_target_dim=dataset.max_target_dim,
    )
    train_loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": (device.type == "cuda"),
        "collate_fn": collate_fn,
    }
    if args.num_workers > 0:
        train_loader_kwargs["persistent_workers"] = True
        train_loader_kwargs["prefetch_factor"] = args.prefetch_factor

    eval_loader_kwargs = {
        "num_workers": args.eval_num_workers,
        "pin_memory": (device.type == "cuda"),
        "collate_fn": collate_fn,
    }
    if args.eval_num_workers > 0:
        eval_loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        **train_loader_kwargs,
    )
    anchor_replay_loader: Optional[DataLoader] = None
    anchor_replay_args: Optional[argparse.Namespace] = None
    if anchor_replay_set is not None and anchor_replay_steps > 0:
        anchor_replay_loader = DataLoader(
            anchor_replay_set,
            batch_size=int(getattr(args, "anchor_replay_batch_size", 1)),
            shuffle=True,
            **train_loader_kwargs,
        )
        anchor_replay_args = build_anchor_replay_args(args)
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        **eval_loader_kwargs,
    )
    val_labeled_loader = DataLoader(
        val_labeled_set,
        batch_size=args.batch_size,
        shuffle=False,
        **eval_loader_kwargs,
    )
    val_labeled_field_view_loader = DataLoader(
        val_labeled_field_view_set,
        batch_size=args.batch_size,
        shuffle=False,
        **eval_loader_kwargs,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        **eval_loader_kwargs,
    )
    test_labeled_field_view_loader = DataLoader(
        test_labeled_field_view_set,
        batch_size=args.batch_size,
        shuffle=False,
        **eval_loader_kwargs,
    )

    model = TwoDThreeDInverseModel(
        max_target_dim=dataset.max_target_dim,
        max_layers=max(dataset.max_layers + 8, 128),
        token_dim=args.token_dim,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        hidden_dim=args.hidden_dim,
        freq_embed_dim=args.freq_embed_dim,
        prior_width=args.prior_width,
        prior_modes=args.prior_modes,
        prior_cond_dim=args.prior_cond_dim,
        prior_output_activation=str(getattr(args, "prior_output_activation", "identity")),
        dropout=args.dropout,
        layer_chunk_size=args.layer_chunk_size,
        prior_token_scale=args.prior_token_scale,
        prior_refine_scale=args.prior_refine_scale,
        prior_field_scale=args.prior_field_scale,
        field_gain_head=bool(getattr(args, "field_gain_head", True)),
        field_gain_normalize_shape=bool(getattr(args, "field_gain_normalize_shape", False)),
        field_gain_min=float(getattr(args, "field_gain_min", 1.0e-4)),
        field_gain_max=float(getattr(args, "field_gain_max", 10.0)),
        field_gain_init=float(getattr(args, "field_gain_init", 0.1)),
        field_gain_shape_rms_floor=float(getattr(args, "field_gain_shape_rms_floor", 0.05)),
        stage2_boundary_mode=args.stage2_boundary_mode,
        stage2_boundary_default_ref_freq_hz=args.stage2_boundary_default_ref_freq_ghz * 1.0e9,
        stage2_freq_propagation=bool(getattr(args, "stage2_freq_propagation", False)),
        stage2_complex_calibration=bool(getattr(args, "stage2_complex_calibration", False)),
        stage2_local_complex_calibration=bool(getattr(args, "stage2_local_complex_calibration", False)),
        stage2_local_calibration_resolution=int(getattr(args, "stage2_local_calibration_resolution", 16)),
        stage2_vi_boundary=bool(getattr(args, "stage2_vi_boundary", False)),
        stage2_vi_residual_scale=float(getattr(args, "stage2_vi_residual_scale", 0.25)),
        stage2_port_reference_impedance_ohm=float(getattr(args, "stage2_port_reference_impedance_ohm", 50.0)),
        stage2_spatial_field_refine=bool(getattr(args, "stage2_spatial_field_refine", False)),
        stage2_spatial_cross_attention=bool(getattr(args, "stage2_spatial_cross_attention", False)),
        stage2_spatial_refine_resolution=int(getattr(args, "stage2_spatial_refine_resolution", 16)),
        stage2_spatial_refine_dim=int(getattr(args, "stage2_spatial_refine_dim", 64)),
        stage2_spatial_refine_heads=int(getattr(args, "stage2_spatial_refine_heads", 4)),
        stage2_geometry_residual=bool(getattr(args, "stage2_geometry_residual", False)),
        stage2_geometry_residual_token_dim=int(getattr(args, "stage2_geometry_residual_token_dim", 16)),
        stage2_geometry_residual_scale=float(getattr(args, "stage2_geometry_residual_scale", 1.0)),
        stage2_pec_projection=bool(getattr(args, "stage2_pec_projection", False)),
        pec_projection_erode_px=int(getattr(args, "pec_projection_erode_px", 1)),
        pec_projection_dilate_px=int(getattr(args, "pec_projection_dilate_px", 0)),
        pec_projection_apply_e=bool(getattr(args, "pec_projection_apply_e", True)),
        pec_projection_surface_e=bool(getattr(args, "pec_projection_surface_e", True)),
        pec_projection_apply_h_core=bool(getattr(args, "pec_projection_apply_h_core", True)),
        predict_s=bool(getattr(args, "predict_s", False)),
    ).to(device)

    resume_state = None
    if args.resume_if_exists and (not args.dry_run):
        resume_state = try_resume_training_state(model, last_path)
        if resume_state is not None:
            print(
                f"[resume] loaded {last_path} and will continue from epoch "
                f"{resume_state['start_epoch']:03d}",
                flush=True,
            )

    init_stats = {"loaded": 0, "skipped": 0}
    prior_pretrain_stats: Dict[str, Any] = {"epochs": 0, "final_loss": None}
    if resume_state is None:
        init_stats = load_init_checkpoint(model, args.init_checkpoint)
        prior_pretrain_stats = pretrain_2d_prior(model, args, device)
        if args.prior_epochs > 0:
            prior_ckpt_path = checkpoints_dir / args.prior_checkpoint_name
            save_prior_checkpoint(
                model,
                prior_ckpt_path,
                args,
                runtime_info,
                extra={"prior_pretrain_stats": prior_pretrain_stats},
            )
        if args.prior_only:
            summary_lines = [
                "# Stage-1 Prior Pretrain Summary",
                "",
                f"- dataset_2d_dir: `{args.dataset_2d_dir}`",
                f"- prior_epochs: `{args.prior_epochs}`",
                f"- prior_batch_size: `{args.prior_batch_size}`",
                f"- prior_max_samples: `{args.prior_max_samples}`",
                f"- checkpoint: `{(checkpoints_dir / args.prior_checkpoint_name).as_posix()}`",
                f"- final_loss: `{prior_pretrain_stats.get('final_loss')}`",
            ]
            (reports_dir / "prior_pretrain_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
            print("[prior_only] stage-one pretraining finished; skipping joint 3D training.", flush=True)
            return

    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, foreach=False)
    if resume_state is not None and isinstance(resume_state.get("optimizer_state"), dict):
        optimizer.load_state_dict(resume_state["optimizer_state"])

    has_complex_params = any(p.is_complex() for p in model.parameters())
    requested_amp = (device.type == "cuda") and (not args.disable_amp)
    use_amp = requested_amp and (not has_complex_params)
    if requested_amp and has_complex_params:
        print(
            "[WARN] AMP disabled: model contains complex-valued parameters "
            "(FNO spectral weights), and GradScaler does not support complex grads."
        )
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)
    print(
        f"perf: amp={use_amp}, batch_size={args.batch_size}, "
        f"train_workers={args.num_workers}, eval_workers={args.eval_num_workers}, "
        f"prefetch={args.prefetch_factor}, layer_chunk={args.layer_chunk_size}, "
        f"physics_stride={args.physics_freq_stride}, "
        f"complex_params={has_complex_params}"
    )
    print(f"run_dir: {run_dir}")
    if init_stats["loaded"] > 0 or init_stats["skipped"] > 0:
        print(f"init_checkpoint: loaded={init_stats['loaded']}, skipped={init_stats['skipped']}")

    history: Dict[str, List[float]] = {"epoch": []}
    if resume_state is not None:
        history = resume_state.get("history", {"epoch": []})
        if not isinstance(history, dict):
            history = {"epoch": []}

    best_score = float("inf")
    best_metric_name = args.best_metric
    best_score, best_metric_name = read_best_score_from_checkpoint(best_path, args.best_metric)
    best_recon_score, _ = read_best_score_from_checkpoint(best_recon_path, "val_recon_score")
    best_joint_score, _ = read_best_score_from_checkpoint(best_joint_path, "val_joint_score")

    milestones = parse_milestone_epochs(args.milestone_epochs, total_epochs=args.epochs)
    do_visual = args.vis_every != 0

    if args.dry_run:
        tr = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            args,
            stage="train",
            epoch=1,
            total_epochs=1,
            scaler=scaler,
            use_amp=use_amp,
        )
        tr_anchor: Dict[str, float] = {}
        if anchor_replay_loader is not None and anchor_replay_args is not None:
            tr_anchor = run_epoch(
                model,
                anchor_replay_loader,
                device,
                optimizer,
                anchor_replay_args,
                stage="train_anchor_replay",
                epoch=1,
                total_epochs=1,
                scaler=scaler,
                use_amp=use_amp,
            )
        va = run_epoch(
            model,
            val_loader,
            device,
            None,
            args,
            stage="val",
            epoch=1,
            total_epochs=1,
            scaler=None,
            use_amp=use_amp,
        )
        va_labeled = {}
        if len(val_labeled_set) > 0:
            va_labeled = run_epoch(
                model,
                val_labeled_loader,
                device,
                None,
                args,
                stage="val_labeled",
                epoch=1,
                total_epochs=1,
                scaler=None,
                use_amp=use_amp,
            )
        print(f"[dry-run][train] {tr}")
        if tr_anchor:
            print(f"[dry-run][train_anchor_replay] {tr_anchor}")
        print(f"[dry-run][val]   {va}")
        if va_labeled:
            print(f"[dry-run][val_labeled] {va_labeled}")
        _append_history(history, 1, tr, va)
        if tr_anchor:
            append_prefixed_history_log(history, "train_anchor_replay", tr_anchor)
        _save_history_json(history, history_path)
        _save_epoch_metrics_csv(history, epoch_metrics_csv_path)
        _plot_training_curves(history, loss_curves_path)
        _plot_physics_curves(history, physics_curves_path)
        if do_visual:
            src_loader = val_loader if len(val_set) > 0 else train_loader
            save_visualization_bundle(
                model=model,
                loader=src_loader,
                device=device,
                sample_overview_path=figures_milestones_dir / "epoch_001_sample_overview.png",
                sii_curve_path=figures_milestones_dir / "epoch_001_sii_curves_db.png",
                smatrix_heatmap_path=figures_milestones_dir / "epoch_001_smatrix_heatmap_low_mid_high.png",
                snapshot_npz_path=figures_milestones_dir / "epoch_001_snapshot.npz",
                title="dry-run sample",
                max_freq_points=args.max_vis_freq_points,
            )
            print(f"dry-run visualization saved in: {figures_milestones_dir}")
        return

    start_epoch = 1
    if resume_state is not None:
        start_epoch = int(resume_state.get("start_epoch", 1))
    if start_epoch > args.epochs:
        print(
            f"[resume] last checkpoint already reached epoch {start_epoch - 1}, "
            f"which is >= requested epochs={args.epochs}.",
            flush=True,
        )
        return

    prior_frozen_state: Optional[bool] = None
    for ep in range(start_epoch, args.epochs + 1):
        should_freeze_prior = bool(args.freeze_prior_epochs > 0 and ep <= args.freeze_prior_epochs)
        if prior_frozen_state is None or should_freeze_prior != prior_frozen_state:
            set_prior_trainable(model, enabled=(not should_freeze_prior))
            prior_frozen_state = should_freeze_prior
            state_name = "frozen" if should_freeze_prior else "unfrozen"
            print(f"[stage1-bridge] prior_fno is now {state_name} at epoch {ep:03d}", flush=True)
        train_log = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            args,
            stage="train",
            epoch=ep,
            total_epochs=args.epochs,
            scaler=scaler,
            use_amp=use_amp,
        )
        anchor_replay_log: Dict[str, float] = {}
        if anchor_replay_loader is not None and anchor_replay_args is not None:
            anchor_replay_log = run_epoch(
                model,
                anchor_replay_loader,
                device,
                optimizer,
                anchor_replay_args,
                stage="train_anchor_replay",
                epoch=ep,
                total_epochs=args.epochs,
                scaler=scaler,
                use_amp=use_amp,
            )
        val_log = run_epoch(
            model,
            val_loader,
            device,
            None,
            args,
            stage="val",
            epoch=ep,
            total_epochs=args.epochs,
            scaler=None,
            use_amp=use_amp,
        )
        labeled_val_log: Dict[str, float] = {}
        labeled_eval_loader = val_labeled_loader
        labeled_eval_len = len(val_labeled_set)
        labeled_eval_stage = "val_labeled"
        if bool(getattr(args, "eval_field_label_views", False)) and len(val_labeled_field_view_set) > 0:
            labeled_eval_loader = val_labeled_field_view_loader
            labeled_eval_len = len(val_labeled_field_view_set)
            labeled_eval_stage = "val_labeled_field_views"
        if labeled_eval_len > 0:
            labeled_val_log = run_epoch(
                model,
                labeled_eval_loader,
                device,
                None,
                args,
                stage=labeled_eval_stage,
                epoch=ep,
                total_epochs=args.epochs,
                scaler=None,
                use_amp=use_amp,
            )
        selector_log = build_selector_log(
            val_log=val_log,
            labeled_val_log=labeled_val_log,
            joint_field_weight=args.best_joint_field_weight,
        )
        print(
            f"[epoch {ep:03d}/{args.epochs:03d}] "
            f"train_total={train_log['total']:.6f} "
            f"train_s={train_log['s_loss']:.6f} "
            f"train_s_rmse={train_log.get('s_rmse_complex', 0.0):.6f} "
            f"train_field={train_log['field_loss']:.6f} "
            f"train_recon={train_log.get('field_recon_loss', train_log['field_loss']):.6f} "
            f"train_f_energy={train_log.get('field_energy_loss', 0.0):.6f} "
            f"train_lap={train_log.get('field_laplacian_loss', 0.0):.6f} "
            f"train_hf={train_log.get('field_highpass_loss', 0.0):.6f} "
            f"train_xstripe={train_log.get('field_xstripe_loss', 0.0):.6f} "
            f"train_f_gain={train_log.get('field_gain_loss', 0.0):.6f} "
            f"train_hot={train_log.get('field_hotspot_topk_loss', 0.0):.6f} "
            f"train_hot_iou={train_log.get('field_hotspot_iou', 0.0):.3f} "
            f"train_soft_iou={train_log.get('field_hotspot_soft_iou', 0.0):.3f} "
            f"train_bc={train_log.get('boundary_loss', 0.0):.6f} "
            f"train_ppow={train_log.get('port_power_loss', 0.0):.6f} "
            f"train_drive={train_log.get('port_drive_loss', 0.0):.6f} "
            f"train_srcmatch={train_log.get('source_energy_match_loss', 0.0):.6f} "
            f"train_pec={train_log.get('metal_boundary_loss', 0.0):.6f} "
            f"train_helm={train_log.get('field_helmholtz_loss', 0.0):.6f} "
            f"train_lflux={train_log.get('layer_flux_continuity_loss', 0.0):.6f} "
            f"train_curl={train_log.get('te_curl_loss', 0.0):.6f} "
            f"train_cal={train_log.get('field_calibration_loss', 0.0):.6f} "
            f"train_lcal={train_log.get('field_local_calibration_loss', 0.0):.6f} "
            f"train_lsm={train_log.get('field_local_smooth_loss', 0.0):.6f} "
            f"train_sref={train_log.get('field_spatial_refine_loss', 0.0):.6f} "
            f"train_ssm={train_log.get('field_spatial_smooth_loss', 0.0):.6f} "
            f"train_gres={train_log.get('field_geometry_residual_loss', 0.0):.6f} "
            f"train_roi={train_log.get('roi_outside_loss', 0.0):.6f} "
            f"train_srcfocus={train_log.get('source_focus_loss', 0.0):.6f} "
            f"val_total={val_log.get('total', float('nan')):.6f} "
            f"val_s={val_log.get('s_loss', float('nan')):.6f} "
            f"val_s_rmse={val_log.get('s_rmse_complex', float('nan')):.6f} "
            f"val_field={val_log.get('field_loss', float('nan')):.6f} "
            f"val_recon={val_log.get('field_recon_loss', val_log.get('field_loss', float('nan'))):.6f} "
            f"val_labeled_field={labeled_val_log.get('field_loss', float('nan')):.6f} "
            f"val_joint={selector_log.get('val_joint_score', float('nan')):.6f} "
            f"data_wait={train_log.get('data_wait_s', 0.0)*1000:.1f}ms "
            f"compute={train_log.get('compute_s', 0.0)*1000:.1f}ms"
        )
        if anchor_replay_log:
            print(
                f"[epoch {ep:03d}/{args.epochs:03d} anchor_replay] "
                f"field={anchor_replay_log.get('field_loss', float('nan')):.6f} "
                f"complex={anchor_replay_log.get('field_complex_loss', float('nan')):.6f} "
                f"false_bright={anchor_replay_log.get('field_off_port_false_bright_loss', float('nan')):.6f} "
                f"hot_iou={anchor_replay_log.get('field_hotspot_iou', float('nan')):.3f} "
                f"soft_iou={anchor_replay_log.get('field_hotspot_soft_iou', float('nan')):.3f} "
                f"batches={anchor_replay_log.get('labeled_batches', float('nan')):.1f}",
                flush=True,
            )
        _append_history(history, ep, train_log, val_log)
        if anchor_replay_log:
            append_prefixed_history_log(history, "train_anchor_replay", anchor_replay_log)
        _append_aligned_history_value(history, "val_labeled_field_loss", float(labeled_val_log.get("field_loss", float("nan"))))
        _append_aligned_history_value(
            history,
            "val_labeled_s_rmse_complex",
            float(labeled_val_log.get("s_rmse_complex", float("nan"))),
        )
        _append_aligned_history_value(
            history,
            "val_labeled_field_hotspot_iou",
            float(labeled_val_log.get("field_hotspot_iou", float("nan"))),
        )
        _append_aligned_history_value(
            history,
            "val_labeled_field_hotspot_soft_iou",
            float(labeled_val_log.get("field_hotspot_soft_iou", float("nan"))),
        )
        _append_aligned_history_value(
            history,
            "val_labeled_field_hotspot_recall",
            float(labeled_val_log.get("field_hotspot_recall", float("nan"))),
        )
        _append_aligned_history_value(
            history,
            "val_labeled_field_off_port_false_bright_loss",
            float(labeled_val_log.get("field_off_port_false_bright_loss", float("nan"))),
        )
        for labeled_metric_key in (
            "field_recon_loss",
            "field_complex_loss",
            "field_mag_loss",
            "field_grad_loss",
            "field_corr_loss",
            "field_laplacian_loss",
            "field_highpass_loss",
            "field_spectral_loss",
            "field_xstripe_loss",
            "field_energy_loss",
            "field_gain_loss",
            "field_gain_ez_pred",
            "field_gain_ez_gt",
            "field_gain_ez_ratio",
            "field_gain_hy_pred",
            "field_gain_hy_gt",
            "field_gain_hy_ratio",
            "field_gain_active_layers",
            "field_hotspot_loss",
            "field_hotspot_topk_loss",
            "field_hotspot_false_positive_loss",
            "field_hotspot_soft_iou_loss",
            "field_geometry_residual_loss",
            "port_drive_loss",
            "source_energy_floor_loss",
            "source_energy_match_loss",
            "port_source_energy",
            "source_energy_match_pred",
            "source_energy_match_gt",
            "source_energy_match_ratio",
            "source_energy_match_active_layers",
        ):
            _append_aligned_history_value(
                history,
                f"val_labeled_{labeled_metric_key}",
                float(labeled_val_log.get(labeled_metric_key, float("nan"))),
            )
        _append_aligned_history_value(history, "val_recon_score", float(selector_log.get("val_recon_score", float("nan"))))
        _append_aligned_history_value(history, "val_joint_score", float(selector_log.get("val_joint_score", float("nan"))))
        _append_aligned_history_value(
            history,
            "val_field_closure_score",
            float(selector_log.get("val_field_closure_score", float("nan"))),
        )
        _save_history_json(history, history_path)
        _save_epoch_metrics_csv(history, epoch_metrics_csv_path)
        if args.plot_every > 0 and (ep % args.plot_every == 0 or ep == args.epochs):
            _plot_training_curves(history, loss_curves_path)
            _plot_physics_curves(history, physics_curves_path)
        if do_visual and ep in milestones:
            src_loader = val_loader if len(val_set) > 0 else train_loader
            tag = f"epoch_{ep:03d}"
            save_visualization_bundle(
                model=model,
                loader=src_loader,
                device=device,
                sample_overview_path=figures_milestones_dir / f"{tag}_sample_overview.png",
                sii_curve_path=figures_milestones_dir / f"{tag}_sii_curves_db.png",
                smatrix_heatmap_path=figures_milestones_dir / f"{tag}_smatrix_heatmap_low_mid_high.png",
                snapshot_npz_path=figures_milestones_dir / f"{tag}_snapshot.npz",
                title=f"epoch {ep}",
                max_freq_points=args.max_vis_freq_points,
            )
            torch.save({"epoch": ep, "model": model.state_dict(), "args": vars(args)}, checkpoints_dir / f"model_epoch_{ep:03d}.pt")

        payload = {
            "epoch": ep,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
            "dataset_stats": dataset_stats,
            "train_log": train_log,
            "anchor_replay_log": anchor_replay_log,
            "val_log": val_log,
            "labeled_val_log": labeled_val_log,
            "selector_log": selector_log,
            "history": history,
        }
        torch.save(payload, last_path)

        score, used_name = select_metric_value(selector_log, args.best_metric)
        if score < best_score:
            best_score = score
            best_metric_name = used_name
            torch.save(payload, best_path)
            print(f"  saved best checkpoint ({used_name}={score:.6g}): {best_path}")
        recon_score, _ = select_metric_value(selector_log, "val_recon_score")
        if recon_score < best_recon_score:
            best_recon_score = recon_score
            torch.save(payload, best_recon_path)
            print(f"  saved best_recon checkpoint (val_recon_score={recon_score:.6g}): {best_recon_path}")
        joint_score, _ = select_metric_value(selector_log, "val_joint_score")
        if joint_score < best_joint_score:
            best_joint_score = joint_score
            torch.save(payload, best_joint_path)
            print(f"  saved best_joint checkpoint (val_joint_score={joint_score:.6g}): {best_joint_path}")

    print("Training done. Running test evaluation on best checkpoint.")
    eval_ckpt_path = best_path if best_path.exists() else last_path
    best_obj = torch.load(eval_ckpt_path, map_location=device, weights_only=False)
    try:
        model.load_state_dict(best_obj["model"], strict=True)
    except Exception as exc:
        if eval_ckpt_path == last_path:
            raise
        print(f"[eval] best checkpoint incompatible with current model, using last checkpoint: {exc}", flush=True)
        eval_ckpt_path = last_path
        best_obj = torch.load(eval_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_obj["model"], strict=True)
    test_log: Dict[str, float] = {}
    if bool(getattr(args, "skip_final_test", False)):
        print("[fast] skip_final_test=True, final test loaders are skipped.", flush=True)
        test_log = {"skipped": 1.0}
    else:
        test_log = run_epoch(
            model,
            test_loader,
            device,
            None,
            args,
            stage="test",
            epoch=args.epochs,
            total_epochs=args.epochs,
            scaler=None,
            use_amp=use_amp,
        )
    test_metrics_path.write_text(json.dumps(test_log, ensure_ascii=False, indent=2), encoding="utf-8")
    if (not bool(getattr(args, "skip_final_test", False))) and len(test_labeled_field_view_set) > 0:
        test_labeled_field_view_log = run_epoch(
            model,
            test_labeled_field_view_loader,
            device,
            None,
            args,
            stage="test_labeled_field_views",
            epoch=args.epochs,
            total_epochs=args.epochs,
            scaler=None,
            use_amp=use_amp,
        )
        test_labeled_field_view_metrics_path.write_text(
            json.dumps(test_labeled_field_view_log, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if do_visual and len(test_set) > 0:
        save_visualization_bundle(
            model=model,
            loader=test_loader,
            device=device,
            sample_overview_path=figures_final_dir / "test_sample_overview.png",
            sii_curve_path=figures_final_dir / "test_sii_curves_db.png",
            smatrix_heatmap_path=figures_final_dir / "test_smatrix_heatmap_low_mid_high.png",
            snapshot_npz_path=figures_final_dir / "test_snapshot.npz",
            title="test sample",
            max_freq_points=args.max_vis_freq_points,
        )

    rows: List[Dict[str, float]] = []
    if bool(getattr(args, "skip_port_metrics", False)):
        print("[fast] skip_port_metrics=True, metrics_by_ports.csv is not generated.", flush=True)
    else:
        if len(val_set) > 0:
            rows.extend(evaluate_metrics_by_ports(model, val_loader, device, args, stage="val"))
        rows.extend(evaluate_metrics_by_ports(model, test_loader, device, args, stage="test"))
        save_metrics_by_ports_csv(rows, metrics_by_ports_path)
        plot_port_group_benchmark(rows, final_port_benchmark_path, stage="test")

    physics_summary = {
        "best_metric_name": best_metric_name,
        "best_metric_value": best_score,
        "best_recon_metric_name": "val_recon_score",
        "best_recon_metric_value": float(best_recon_score),
        "best_joint_metric_name": "val_joint_score",
        "best_joint_metric_value": float(best_joint_score),
        "test_reciprocity_violation": float(test_log.get("reciprocity_violation", 0.0)),
        "test_passivity_violation_rate": float(test_log.get("passivity_violation_rate", 0.0)),
        "test_freq_smooth_metric": float(test_log.get("freq_smooth_metric", 0.0)),
        "test_port_proxy_group_mae": float(test_log.get("port_proxy_group_mae", 0.0)),
        "test_port_proxy_all_mae": float(test_log.get("port_proxy_all_mae", 0.0)),
        "test_port_proxy_source_mae": float(test_log.get("port_proxy_source_mae", 0.0)),
        "test_port_proxy_load_mae": float(test_log.get("port_proxy_load_mae", 0.0)),
        "test_port_drive_loss": float(test_log.get("port_drive_loss", 0.0)),
        "test_port_power_loss": float(test_log.get("port_power_loss", 0.0)),
        "test_port_power_profile_loss": float(test_log.get("port_power_profile_loss", 0.0)),
        "test_port_power_sign_loss": float(test_log.get("port_power_sign_loss", 0.0)),
        "test_source_energy_floor_loss": float(test_log.get("source_energy_floor_loss", 0.0)),
        "test_source_energy_match_loss": float(test_log.get("source_energy_match_loss", 0.0)),
        "test_port_source_energy": float(test_log.get("port_source_energy", 0.0)),
        "test_source_energy_match_pred": float(test_log.get("source_energy_match_pred", 0.0)),
        "test_source_energy_match_gt": float(test_log.get("source_energy_match_gt", 0.0)),
        "test_source_energy_match_ratio": float(test_log.get("source_energy_match_ratio", 0.0)),
        "test_field_energy_loss": float(test_log.get("field_energy_loss", 0.0)),
        "test_field_laplacian_loss": float(test_log.get("field_laplacian_loss", 0.0)),
        "test_field_highpass_loss": float(test_log.get("field_highpass_loss", 0.0)),
        "test_field_spectral_loss": float(test_log.get("field_spectral_loss", 0.0)),
        "test_field_xstripe_loss": float(test_log.get("field_xstripe_loss", 0.0)),
        "test_field_geometry_residual_loss": float(test_log.get("field_geometry_residual_loss", 0.0)),
        "test_field_hotspot_topk_loss": float(test_log.get("field_hotspot_topk_loss", 0.0)),
        "test_field_hotspot_soft_iou_loss": float(test_log.get("field_hotspot_soft_iou_loss", 0.0)),
        "test_field_hotspot_iou": float(test_log.get("field_hotspot_iou", 0.0)),
        "test_field_hotspot_soft_iou": float(test_log.get("field_hotspot_soft_iou", 0.0)),
        "test_field_hotspot_recall": float(test_log.get("field_hotspot_recall", 0.0)),
        "test_field_off_port_false_bright_loss": float(test_log.get("field_off_port_false_bright_loss", 0.0)),
        "test_metal_boundary_loss": float(test_log.get("metal_boundary_loss", 0.0)),
        "test_metal_ez_loss": float(test_log.get("metal_ez_loss", 0.0)),
        "test_metal_hy_loss": float(test_log.get("metal_hy_loss", 0.0)),
        "test_roi_outside_loss": float(test_log.get("roi_outside_loss", 0.0)),
        "test_source_focus_loss": float(test_log.get("source_focus_loss", 0.0)),
        "test_metal_e_suppression_loss": float(test_log.get("metal_e_suppression_loss", 0.0)),
        "test_roi_smooth_loss": float(test_log.get("roi_smooth_loss", 0.0)),
        "test_roi_outside_active_px": float(test_log.get("roi_outside_active_px", 0.0)),
        "test_source_focus_active_layers": float(test_log.get("source_focus_active_layers", 0.0)),
        "test_metal_e_suppression_active_px": float(test_log.get("metal_e_suppression_active_px", 0.0)),
        "test_roi_smooth_active_px": float(test_log.get("roi_smooth_active_px", 0.0)),
        "test_field_helmholtz_loss": float(test_log.get("field_helmholtz_loss", 0.0)),
        "test_layer_flux_continuity_loss": float(test_log.get("layer_flux_continuity_loss", 0.0)),
        "test_te_curl_loss": float(test_log.get("te_curl_loss", 0.0)),
        "test_field_to_s_loss": float(test_log.get("field_to_s_loss", 0.0)),
        "test_field_to_s_complex_loss": float(test_log.get("field_to_s_complex_loss", 0.0)),
        "test_field_to_s_mag_mae": float(test_log.get("field_to_s_mag_mae", 0.0)),
        "test_field_to_s_incident_mae": float(test_log.get("field_to_s_incident_mae", 0.0)),
        "test_field_to_s_overlap": float(test_log.get("field_to_s_overlap", 0.0)),
        "test_field_to_s_samples": float(test_log.get("field_to_s_samples", 0.0)),
    }
    physics_summary_path.write_text(json.dumps(physics_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_run_summary(
        save_path=reports_dir / "run_summary.md",
        run_dir=run_dir,
        args=args,
        dataset_stats=dataset_stats,
        best_metric_name=best_metric_name,
        best_metric_value=best_score,
        test_log=test_log,
    )

    print(f"[test] {test_log}")
    print(f"best checkpoint: {best_path}")
    print(f"best recon checkpoint: {best_recon_path}")
    print(f"best joint checkpoint: {best_joint_path}")
    print(f"last checkpoint: {last_path}")
    print(f"history json: {history_path}")
    print(f"epoch metrics csv: {epoch_metrics_csv_path}")
    print(f"loss curves: {loss_curves_path}")
    print(f"physics curves: {physics_curves_path}")
    print(f"metrics by ports: {metrics_by_ports_path}")
    print(f"run summary: {reports_dir / 'run_summary.md'}")
    print(f"run dir: {run_dir}")

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("2D+3D hybrid inverse field training")
    p.add_argument("--dataset_3d_dir", type=str, default=DEFAULT_3D_DATASET_DIR)
    p.add_argument("--dataset_3d_index", type=str, default="")
    p.add_argument(
        "--dataset_family_filter",
        type=str,
        default=DEFAULT_3D_DATASET_FAMILY,
        help="normalized dataset_family to train/evaluate; empty disables filtering",
    )
    p.add_argument("--dataset_2d_dir", type=str, default="LocalCell_v1")
    p.add_argument("--field_label_dir", type=str, default="")
    p.add_argument("--field_label_registry", type=str, default="")
    p.add_argument(
        "--field_label_normalization",
        type=str,
        default="raw",
        choices=["raw", "global", "group"],
        help="raw keeps CST field label amplitudes; global matches V4-style one-scale labels; group keeps the previous Ez/Hy separate normalization.",
    )
    p.add_argument(
        "--raw_field_labels",
        dest="field_label_normalization",
        action="store_const",
        const="raw",
        help="Alias for --field_label_normalization raw.",
    )
    p.add_argument(
        "--normalize_field_labels",
        dest="field_label_normalization",
        action="store_const",
        const="group",
        help="Compatibility alias for the previous Ez/Hy grouped field-label normalization.",
    )
    p.add_argument("--split_manifest", type=str, default="")
    p.add_argument("--runs_root", type=str, default="runs/hybrid_2d3d")
    p.add_argument("--run_name", type=str, default=DEFAULT_RUN_NAME)
    p.add_argument("--save_dir", type=str, default="checkpoints_2d3d")
    p.add_argument(
        "--prediction_task",
        type=str,
        default="field_only",
        choices=["joint", "field_only"],
        help="field_only predicts fields only and uses known S only as conditioning; joint also predicts S.",
    )
    p.add_argument(
        "--disable_s_prediction",
        action="store_true",
        help="Alias for --prediction_task field_only; disables the S decoder and predicted-S losses.",
    )

    p.add_argument("--max_3d_samples", type=int, default=0, help="0 means all samples")
    p.add_argument("--prior_max_samples", type=int, default=0, help="0 means all 2D samples")

    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="optimizer step interval in micro-batches; effective batch size is batch_size * grad_accum_steps",
    )
    p.add_argument("--prior_batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--eval_num_workers", type=int, default=0)
    p.add_argument("--prefetch_factor", type=int, default=2)

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--prior_epochs", type=int, default=0)
    p.add_argument(
        "--require_prior_pretrain",
        action="store_true",
        help="Fail fast if prior_epochs <= 0; useful for runs where the 2D local prior is part of the intended method.",
    )
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--prior_lr", type=float, default=1.0e-3)
    p.add_argument("--weight_decay", type=float, default=1.0e-4)

    p.add_argument("--lambda_s", type=float, default=1.0)
    p.add_argument("--lambda_direct_s", type=float, default=0.0)
    p.add_argument("--lambda_field", type=float, default=2.0)
    p.add_argument("--lambda_field_mag", type=float, default=1.0)
    p.add_argument("--lambda_field_grad", type=float, default=0.25)
    p.add_argument("--lambda_field_corr", type=float, default=0.5)
    p.add_argument("--lambda_field_laplacian", type=float, default=0.0)
    p.add_argument("--lambda_field_highpass", type=float, default=0.0)
    p.add_argument("--lambda_field_spectral", type=float, default=0.0)
    p.add_argument("--lambda_field_xstripe", type=float, default=0.0)
    p.add_argument("--field_highfreq_h_weight", type=float, default=0.25)
    p.add_argument("--field_highpass_kernel", type=int, default=9)
    p.add_argument("--field_spectral_min_radius", type=float, default=0.18)
    p.add_argument("--field_spectral_weight_power", type=float, default=1.0)
    p.add_argument("--field_xstripe_grad_weight", type=float, default=0.5)
    p.add_argument("--field_xstripe_min_strength", type=float, default=0.0)
    p.add_argument("--field_xstripe_strength_scale", type=float, default=0.05)
    p.add_argument("--lambda_field_energy", type=float, default=0.25)
    p.add_argument(
        "--lambda_field_inactive_layer",
        type=float,
        default=0.0,
        help="supervised penalty for predicted field energy on layers whose CST label energy is near zero",
    )
    p.add_argument("--field_inactive_layer_threshold", type=float, default=0.05)
    p.add_argument("--field_inactive_h_weight", type=float, default=0.25)
    p.add_argument("--lambda_field_gain", type=float, default=0.1)
    p.add_argument("--lambda_field_hotspot", type=float, default=1.0)
    p.add_argument("--lambda_field_hotspot_topk", type=float, default=1.0)
    p.add_argument(
        "--lambda_field_soft_hotspot_iou",
        type=float,
        default=0.0,
        help="soft hotspot IoU loss on normalized Ez; less brittle than hard top-k hotspot overlap",
    )
    p.add_argument(
        "--lambda_field_false_bright",
        type=float,
        default=0.0,
        help="extra supervised penalty for over-bright normalized Ez away from GT hotspots and off the active port",
    )
    p.add_argument("--hotspot_top_fraction", type=float, default=0.10)
    p.add_argument("--hotspot_weight_boost", type=float, default=4.0)
    p.add_argument("--hotspot_false_positive_weight", type=float, default=0.10)
    p.add_argument("--hotspot_false_positive_margin", type=float, default=0.05)
    p.add_argument("--hotspot_h_weight", type=float, default=0.25)
    p.add_argument("--hotspot_soft_power", type=float, default=2.0)
    p.add_argument("--lambda_boundary", type=float, default=0.25)
    p.add_argument("--boundary_amplitude_mode", type=str, default="raw", choices=["raw", "normalized", "rms_match"])
    p.add_argument("--boundary_hy_weight", type=float, default=1.0)
    p.add_argument("--lambda_metal_boundary", type=float, default=0.01)
    p.add_argument("--lambda_field_calibration", type=float, default=0.01)
    p.add_argument("--lambda_field_local_calibration", type=float, default=0.01)
    p.add_argument("--lambda_field_local_smooth", type=float, default=0.02)
    p.add_argument("--lambda_field_spatial_refine", type=float, default=0.01)
    p.add_argument("--lambda_field_spatial_smooth", type=float, default=0.02)
    p.add_argument("--lambda_field_geometry_residual", type=float, default=0.0)
    p.add_argument("--lambda_prior", type=float, default=0.05)
    p.add_argument("--lambda_smooth", type=float, default=0.01)
    p.add_argument("--lambda_roi_outside", type=float, default=0.05)
    p.add_argument("--lambda_source_focus", type=float, default=0.05)
    p.add_argument("--lambda_metal_e_suppression", type=float, default=0.01)
    p.add_argument("--lambda_roi_smooth", type=float, default=0.02)
    p.add_argument("--roi_dilation_px", type=int, default=3)
    p.add_argument("--source_dilation_px", type=int, default=4)
    p.add_argument("--source_focus_margin", type=float, default=0.10)
    p.add_argument("--lambda_port_drive", type=float, default=0.05)
    p.add_argument("--lambda_port_power", type=float, default=0.0)
    p.add_argument("--port_power_amplitude_mode", type=str, default="normalized", choices=["raw", "normalized", "rms_match"])
    p.add_argument("--port_power_sign_weight", type=float, default=0.25)
    p.add_argument("--lambda_source_energy_floor", type=float, default=0.02)
    p.add_argument("--source_energy_floor", type=float, default=0.02)
    p.add_argument("--lambda_source_energy_match", type=float, default=0.0)
    p.add_argument("--source_energy_match_dilation_px", type=int, default=4)
    p.add_argument("--source_energy_match_min_gt", type=float, default=1.0e-6)
    p.add_argument("--source_energy_match_warmup_epochs", type=int, default=1)
    p.add_argument("--port_drive_dilation_px", type=int, default=2)
    p.add_argument("--port_drive_hy_weight", type=float, default=0.25)
    p.add_argument(
        "--port_drive_amplitude_mode",
        type=str,
        default="raw",
        choices=["rms_match", "normalized", "raw"],
        help="calibrate boundary_condition_map amplitude before port drive loss; raw keeps the legacy absolute scale",
    )
    p.add_argument("--lambda_port_proxy", type=float, default=0.0)
    p.add_argument(
        "--port_proxy_mode",
        type=str,
        default="full",
        choices=["group_only", "group_all", "full"],
    )
    p.add_argument("--lambda_reciprocity", type=float, default=0.05)
    p.add_argument("--lambda_passivity", type=float, default=0.05)
    p.add_argument("--lambda_freq_smooth", type=float, default=0.01)
    p.add_argument("--lambda_field_helmholtz", type=float, default=0.003)
    p.add_argument("--lambda_layer_flux_continuity", type=float, default=0.0)
    p.add_argument("--layer_flux_scale_floor", type=float, default=0.05)
    p.add_argument("--lambda_te_curl", type=float, default=0.001)
    p.add_argument("--maxwell_start_epoch", type=int, default=3)
    p.add_argument("--maxwell_warmup_epochs", type=int, default=4)
    p.add_argument("--maxwell_metal_threshold", type=float, default=0.5)
    p.add_argument("--metal_hy_weight", type=float, default=0.25)
    p.add_argument("--te_curl_sign", type=str, default="plus", choices=["plus", "minus"])
    p.add_argument(
        "--lambda_field_to_s",
        type=float,
        default=0.0,
        help="field-domain modal proxy consistency: predicted field -> port response -> target S column",
    )
    p.add_argument("--field_to_s_mag_weight", type=float, default=0.25)
    p.add_argument("--field_to_s_incident_weight", type=float, default=0.25)
    p.add_argument("--field_to_s_scale_weight", type=float, default=0.0)
    p.add_argument(
        "--field_to_s_field_source",
        type=str,
        default="final",
        choices=["final", "pre_geometry"],
        help="field tensor used by modal projection losses; pre_geometry keeps optional geometry residual out of S closure",
    )
    p.add_argument(
        "--s_closure_pseudo_excitation",
        type=str,
        default="none",
        choices=["none", "first", "source", "cyclic", "random"],
        help="choose a valid excitation port for unlabeled/base samples so field->S closure can train the field",
    )
    p.add_argument("--port_drive_warmup_epochs", type=int, default=2)
    p.add_argument("--physics_freq_stride", type=int, default=8)

    p.add_argument("--token_dim", type=int, default=96)
    p.add_argument("--transformer_heads", type=int, default=4)
    p.add_argument("--transformer_layers", type=int, default=4)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--freq_embed_dim", type=int, default=64)
    p.add_argument("--prior_width", type=int, default=48)
    p.add_argument("--prior_modes", type=int, default=16)
    p.add_argument("--prior_cond_dim", type=int, default=7)
    p.add_argument(
        "--prior_output_activation",
        type=str,
        default="identity",
        choices=["identity", "tanh"],
        help="activation on the FNO field output; identity removes the legacy tanh clamp",
    )
    p.add_argument("--field_gain_head", dest="field_gain_head", action="store_true")
    p.add_argument("--no_field_gain_head", dest="field_gain_head", action="store_false")
    p.add_argument("--field_gain_normalize_shape", dest="field_gain_normalize_shape", action="store_true")
    p.add_argument("--no_field_gain_normalize_shape", dest="field_gain_normalize_shape", action="store_false")
    p.add_argument("--field_gain_min", type=float, default=1.0e-4)
    p.add_argument("--field_gain_max", type=float, default=10.0)
    p.add_argument("--field_gain_init", type=float, default=0.1)
    p.add_argument("--field_gain_shape_rms_floor", type=float, default=0.05)
    p.add_argument("--field_gain_min_gt", type=float, default=1.0e-3)
    p.add_argument("--field_gain_hy_weight", type=float, default=0.25)
    p.add_argument(
        "--stage1_bridge_mode",
        type=str,
        default="full",
        choices=["full", "weaker_prior", "token_only"],
    )
    p.add_argument("--stage1_weaker_scale", type=float, default=0.25)
    p.add_argument(
        "--stage2_boundary_mode",
        type=str,
        default="implicit",
        choices=["implicit", "explicit", "portwave", "hybrid"],
    )
    p.add_argument("--stage2_boundary_default_ref_freq_ghz", type=float, default=10.0)
    p.add_argument("--stage2_freq_propagation", action="store_true")
    p.add_argument("--stage2_complex_calibration", action="store_true")
    p.add_argument("--stage2_local_complex_calibration", action="store_true")
    p.add_argument("--stage2_local_calibration_resolution", type=int, default=16)
    p.add_argument("--stage2_vi_boundary", action="store_true")
    p.add_argument("--stage2_vi_residual_scale", type=float, default=0.25)
    p.add_argument("--stage2_port_reference_impedance_ohm", type=float, default=50.0)
    p.add_argument("--stage2_spatial_field_refine", action="store_true")
    p.add_argument("--stage2_spatial_cross_attention", action="store_true")
    p.add_argument("--stage2_spatial_refine_resolution", type=int, default=16)
    p.add_argument("--stage2_spatial_refine_dim", type=int, default=64)
    p.add_argument("--stage2_spatial_refine_heads", type=int, default=4)
    p.add_argument("--stage2_geometry_residual", action="store_true")
    p.add_argument("--stage2_geometry_residual_token_dim", type=int, default=16)
    p.add_argument("--stage2_geometry_residual_scale", type=float, default=1.0)
    p.add_argument(
        "--stage2_pec_projection",
        action="store_true",
        help="hard-project predicted fields to PEC masks: Ez on metal/surface, Hy on eroded metal core",
    )
    p.add_argument("--pec_projection_erode_px", type=int, default=1)
    p.add_argument("--pec_projection_dilate_px", type=int, default=0)
    p.add_argument("--pec_projection_apply_e", dest="pec_projection_apply_e", action="store_true")
    p.add_argument("--no_pec_projection_apply_e", dest="pec_projection_apply_e", action="store_false")
    p.add_argument("--pec_projection_surface_e", dest="pec_projection_surface_e", action="store_true")
    p.add_argument("--no_pec_projection_surface_e", dest="pec_projection_surface_e", action="store_false")
    p.add_argument("--pec_projection_apply_h_core", dest="pec_projection_apply_h_core", action="store_true")
    p.add_argument("--no_pec_projection_apply_h_core", dest="pec_projection_apply_h_core", action="store_false")
    p.add_argument(
        "--s_readout_source",
        type=str,
        default="direct",
        choices=["direct", "field"],
    )
    p.add_argument("--field_s_blend", type=float, default=0.0)
    p.add_argument("--field_s_head_warmup_epochs", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument(
        "--layer_chunk_size",
        type=int,
        default=32,
        help="micro-batch valid layers in forward pass; 0 disables chunking",
    )

    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="")

    p.add_argument("--prior_checkpoint", type=str, default="")
    p.add_argument("--prior_checkpoint_name", type=str, default="prior_fno_last.pt")
    p.add_argument("--init_checkpoint", type=str, default="")
    p.add_argument("--resume_if_exists", dest="resume_if_exists", action="store_true")
    p.add_argument("--no_resume_if_exists", dest="resume_if_exists", action="store_false")
    p.add_argument("--best_metric", type=str, default="val_recon_score")
    p.add_argument("--best_joint_field_weight", type=float, default=0.1)
    p.add_argument("--freeze_prior_after_pretrain", action="store_true")
    p.add_argument("--freeze_prior_epochs", type=int, default=0)
    p.add_argument("--prior_only", action="store_true")
    p.add_argument("--stratified_split", dest="stratified_split", action="store_true")
    p.add_argument("--no_stratified_split", dest="stratified_split", action="store_false")
    p.set_defaults(stratified_split=True)
    p.add_argument("--milestone_epochs", type=str, default="1,2,5,10,20,30,40")
    p.add_argument("--disable_amp", action="store_true")
    p.add_argument("--disable_tqdm", dest="disable_tqdm", action="store_true")
    p.add_argument("--enable_tqdm", dest="disable_tqdm", action="store_false")
    p.add_argument("--vis_every", type=int, default=0, help="0 disables epoch visualization")
    p.add_argument("--plot_every", type=int, default=0, help="0 disables curve plotting")
    p.add_argument("--max_vis_freq_points", type=int, default=200)
    p.add_argument("--history_json", type=str, default="history.json")
    p.add_argument("--curves_png", type=str, default="training_curves.png")
    p.add_argument(
        "--log_every_steps",
        type=int,
        default=25,
        help="heartbeat print interval when tqdm is disabled; 0 disables step logging",
    )
    p.add_argument("--max_train_batches", type=int, default=0)
    p.add_argument("--max_val_batches", type=int, default=0)
    p.add_argument("--max_labeled_eval_batches", type=int, default=0)
    p.add_argument("--max_test_batches", type=int, default=0)
    p.add_argument("--max_port_metric_batches", type=int, default=0)
    p.add_argument("--skip_final_test", action="store_true")
    p.add_argument("--skip_port_metrics", action="store_true")
    p.add_argument("--labeled_oversample_factor", type=float, default=1.0)
    p.add_argument("--labeled_epoch_multiplier", type=float, default=1.0)
    p.add_argument(
        "--expand_field_label_views",
        action="store_true",
        help="expand train split with one field-supervised view per registry label entry",
    )
    p.add_argument(
        "--field_view_s_loss_weight",
        type=float,
        default=0.0,
        help="S/physics objective weight for expanded field-label views; base samples keep weight 1",
    )
    p.add_argument(
        "--field_view_repeat_factor",
        type=int,
        default=1,
        help="repeat each expanded field-label view this many times in the train dataset",
    )
    p.add_argument(
        "--eval_field_label_views",
        action="store_true",
        help="use expanded validation field-label views for per-epoch labeled field metrics",
    )
    p.add_argument(
        "--anchor_replay_steps_per_epoch",
        type=int,
        default=0,
        help="extra supervised field-label view batches to run after each main training epoch; 0 disables replay",
    )
    p.add_argument("--anchor_replay_batch_size", type=int, default=1)
    p.add_argument("--anchor_replay_repeat_factor", type=int, default=1)
    p.add_argument("--anchor_replay_lambda_field", type=float, default=100.0)
    p.add_argument("--anchor_replay_lambda_field_mag", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_grad", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_corr", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_laplacian", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_highpass", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_spectral", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_energy", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_inactive_layer", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_hotspot", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_hotspot_topk", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_soft_hotspot_iou", type=float, default=0.0)
    p.add_argument("--anchor_replay_lambda_field_false_bright", type=float, default=0.0)
    p.add_argument(
        "--family_balance_mode",
        type=str,
        default="none",
        choices=["none", "inverse_freq"],
    )
    p.add_argument("--dry_run", action="store_true")
    p.set_defaults(
        disable_tqdm=True,
        resume_if_exists=True,
        field_gain_head=True,
        field_gain_normalize_shape=False,
        pec_projection_apply_e=True,
        pec_projection_surface_e=True,
        pec_projection_apply_h_core=True,
    )
    return p


def auto_wire_curated_dataset_paths(args: argparse.Namespace) -> argparse.Namespace:
    dataset_dir = Path(str(getattr(args, "dataset_3d_dir", "")))
    has_directory_split = all((dataset_dir / name).exists() for name in ("train", "val", "test"))
    # Keep train/val/test directory datasets in DIRECTORY MODE by default.
    # Passing --dataset_3d_index explicitly still forces INDEX MODE.
    if not getattr(args, "dataset_3d_index", "") and not has_directory_split:
        candidate = dataset_dir / "index.pt"
        if candidate.exists():
            args.dataset_3d_index = str(candidate)
    if not getattr(args, "field_label_dir", "") and not getattr(args, "field_label_registry", ""):
        for name in (
            "field_label_registry_ref10GHz_v3.json",
            "field_label_registry_ref10GHz_v2.json",
            "field_label_registry_ref10GHz_v1.json",
        ):
            candidate = dataset_dir / name
            if candidate.exists():
                args.field_label_registry = str(candidate)
                break
    if not getattr(args, "field_label_dir", "") and not getattr(args, "field_label_registry", ""):
        candidate = dataset_dir / "field_labels"
        if candidate.exists():
            args.field_label_dir = str(candidate)
    return args


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args = auto_wire_curated_dataset_paths(args)
    args.field_label_normalization = normalize_field_label_normalization(args.field_label_normalization)
    args = normalize_prediction_task_args(args)
    if str(getattr(args, "dataset_family_filter", "") or "").strip():
        args.dataset_family_filter = normalize_dataset_family_name(args.dataset_family_filter)
    else:
        args.dataset_family_filter = ""
    if len(sys.argv) == 1:
        print(
            "[preset] direct run uses stable defaults: "
            f"run_name={DEFAULT_RUN_NAME}, dataset_3d_dir={DEFAULT_3D_DATASET_DIR}, "
            f"dataset_family_filter={DEFAULT_3D_DATASET_FAMILY}, "
            "prediction_task=field_only, epochs=10, prior_epochs=0, batch_size=1, "
            "num_workers=0, eval_num_workers=0, disable_tqdm=True, "
            "log_every_steps=25, vis_every=0, plot_every=0, resume_if_exists=True",
            flush=True,
        )

    if args.max_3d_samples < 0:
        args.max_3d_samples = 0
    if args.prior_max_samples < 0:
        args.prior_max_samples = 0
    if args.vis_every < 0:
        args.vis_every = 0
    if args.plot_every < 0:
        args.plot_every = 0
    if args.max_vis_freq_points < 0:
        args.max_vis_freq_points = 0
    for batch_limit_name in (
        "max_train_batches",
        "max_val_batches",
        "max_labeled_eval_batches",
        "max_test_batches",
        "max_port_metric_batches",
    ):
        if int(getattr(args, batch_limit_name, 0) or 0) < 0:
            setattr(args, batch_limit_name, 0)
    if args.num_workers < 0:
        args.num_workers = 0
    if args.eval_num_workers < 0:
        args.eval_num_workers = 0
    if args.prefetch_factor < 1:
        args.prefetch_factor = 1
    if args.layer_chunk_size < 0:
        args.layer_chunk_size = 0
    if args.stage2_geometry_residual_token_dim < 4:
        args.stage2_geometry_residual_token_dim = 4
    if args.stage2_geometry_residual_scale < 0.0:
        args.stage2_geometry_residual_scale = 0.0
    if args.lambda_field_geometry_residual < 0.0:
        args.lambda_field_geometry_residual = 0.0
    if int(getattr(args, "pec_projection_erode_px", 1)) < 0:
        args.pec_projection_erode_px = 0
    if int(getattr(args, "pec_projection_dilate_px", 0)) < 0:
        args.pec_projection_dilate_px = 0
    if args.lambda_field_gain < 0.0:
        args.lambda_field_gain = 0.0
    if args.field_gain_min <= 0.0:
        args.field_gain_min = 1.0e-4
    if args.field_gain_min > 1.0:
        args.field_gain_min = 1.0
    if args.field_gain_max < 1.0:
        args.field_gain_max = 1.0
    if args.field_gain_max < args.field_gain_min:
        args.field_gain_max = args.field_gain_min
    if args.field_gain_init <= 0.0:
        args.field_gain_init = 0.1
    if args.field_gain_init < args.field_gain_min:
        args.field_gain_init = args.field_gain_min
    if args.field_gain_init > args.field_gain_max:
        args.field_gain_init = args.field_gain_max
    if args.field_gain_shape_rms_floor <= 0.0:
        args.field_gain_shape_rms_floor = 0.05
    if args.field_gain_min_gt < 0.0:
        args.field_gain_min_gt = 0.0
    if args.field_gain_hy_weight < 0.0:
        args.field_gain_hy_weight = 0.0
    if args.field_to_s_scale_weight < 0.0:
        args.field_to_s_scale_weight = 0.0
    if args.physics_freq_stride < 1:
        args.physics_freq_stride = 1
    if args.hotspot_top_fraction < 0.0:
        args.hotspot_top_fraction = 0.0
    if args.hotspot_top_fraction > 1.0:
        args.hotspot_top_fraction = 1.0
    if args.hotspot_false_positive_weight < 0.0:
        args.hotspot_false_positive_weight = 0.0
    if args.hotspot_false_positive_margin < 0.0:
        args.hotspot_false_positive_margin = 0.0
    if args.hotspot_soft_power <= 0.0:
        args.hotspot_soft_power = 2.0
    if args.boundary_hy_weight < 0.0:
        args.boundary_hy_weight = 0.0
    if args.port_power_sign_weight < 0.0:
        args.port_power_sign_weight = 0.0
    if args.layer_flux_scale_floor <= 0.0:
        args.layer_flux_scale_floor = 0.05
    for field_shape_lambda_name in (
        "lambda_field_laplacian",
        "lambda_field_highpass",
        "lambda_field_spectral",
        "lambda_field_xstripe",
        "lambda_field_false_bright",
        "lambda_field_inactive_layer",
        "lambda_field_soft_hotspot_iou",
    ):
        if float(getattr(args, field_shape_lambda_name, 0.0)) < 0.0:
            setattr(args, field_shape_lambda_name, 0.0)
    if args.field_inactive_layer_threshold < 0.0:
        args.field_inactive_layer_threshold = 0.0
    if args.field_inactive_layer_threshold > 1.0:
        args.field_inactive_layer_threshold = 1.0
    if args.field_inactive_h_weight < 0.0:
        args.field_inactive_h_weight = 0.0
    if args.field_highfreq_h_weight < 0.0:
        args.field_highfreq_h_weight = 0.0
    if args.field_highpass_kernel < 3:
        args.field_highpass_kernel = 3
    if args.field_highpass_kernel % 2 == 0:
        args.field_highpass_kernel += 1
    if args.field_spectral_min_radius < 0.0:
        args.field_spectral_min_radius = 0.0
    if args.field_spectral_min_radius > 0.95:
        args.field_spectral_min_radius = 0.95
    if args.field_spectral_weight_power <= 0.0:
        args.field_spectral_weight_power = 1.0
    if args.field_xstripe_grad_weight < 0.0:
        args.field_xstripe_grad_weight = 0.0
    if args.field_xstripe_min_strength < 0.0:
        args.field_xstripe_min_strength = 0.0
    if args.field_xstripe_strength_scale <= 0.0:
        args.field_xstripe_strength_scale = 0.05
    if args.maxwell_start_epoch < 1:
        args.maxwell_start_epoch = 1
    if args.maxwell_warmup_epochs < 0:
        args.maxwell_warmup_epochs = 0
    if args.port_drive_warmup_epochs < 0:
        args.port_drive_warmup_epochs = 0
    if args.source_energy_match_warmup_epochs < 0:
        args.source_energy_match_warmup_epochs = 0
    if args.port_drive_dilation_px < 0:
        args.port_drive_dilation_px = 0
    if args.source_energy_match_dilation_px < 0:
        args.source_energy_match_dilation_px = 0
    if args.roi_dilation_px < 0:
        args.roi_dilation_px = 0
    if args.source_dilation_px < 0:
        args.source_dilation_px = 0
    if args.source_focus_margin < 0.0:
        args.source_focus_margin = 0.0
    for shape_lambda_name in (
        "lambda_roi_outside",
        "lambda_source_focus",
        "lambda_metal_e_suppression",
        "lambda_roi_smooth",
        "lambda_port_power",
        "lambda_layer_flux_continuity",
    ):
        if float(getattr(args, shape_lambda_name, 0.0)) < 0.0:
            setattr(args, shape_lambda_name, 0.0)
    if args.port_drive_hy_weight < 0.0:
        args.port_drive_hy_weight = 0.0
    if args.source_energy_floor < 0.0:
        args.source_energy_floor = 0.0
    if args.source_energy_match_min_gt < 0.0:
        args.source_energy_match_min_gt = 0.0
    if int(getattr(args, "field_view_repeat_factor", 1) or 1) < 1:
        args.field_view_repeat_factor = 1
    if args.anchor_replay_steps_per_epoch < 0:
        args.anchor_replay_steps_per_epoch = 0
    if args.anchor_replay_batch_size < 1:
        args.anchor_replay_batch_size = 1
    if args.anchor_replay_repeat_factor < 1:
        args.anchor_replay_repeat_factor = 1
    for replay_lambda_name in (
        "anchor_replay_lambda_field",
        "anchor_replay_lambda_field_mag",
        "anchor_replay_lambda_field_grad",
        "anchor_replay_lambda_field_corr",
        "anchor_replay_lambda_field_laplacian",
        "anchor_replay_lambda_field_highpass",
        "anchor_replay_lambda_field_spectral",
        "anchor_replay_lambda_field_energy",
        "anchor_replay_lambda_field_inactive_layer",
        "anchor_replay_lambda_field_hotspot",
        "anchor_replay_lambda_field_hotspot_topk",
        "anchor_replay_lambda_field_soft_hotspot_iou",
        "anchor_replay_lambda_field_false_bright",
    ):
        if float(getattr(args, replay_lambda_name, 0.0)) < 0.0:
            setattr(args, replay_lambda_name, 0.0)
    if args.maxwell_metal_threshold < 0.0:
        args.maxwell_metal_threshold = 0.0
    if args.maxwell_metal_threshold > 1.0:
        args.maxwell_metal_threshold = 1.0
    if args.metal_hy_weight < 0.0:
        args.metal_hy_weight = 0.0
    if not (0.0 < args.train_ratio < 1.0):
        raise ValueError("--train_ratio must be in (0,1)")
    if not (0.0 <= args.val_ratio < 1.0):
        raise ValueError("--val_ratio must be in [0,1)")
    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("--train_ratio + --val_ratio must be < 1")
    if args.token_dim % args.transformer_heads != 0:
        raise ValueError("--token_dim must be divisible by --transformer_heads")

    bridge_settings = resolve_stage1_bridge_settings(args)
    print(
        "[stage1-bridge] "
        f"prediction_task={args.prediction_task} "
        f"predict_s={bool(getattr(args, 'predict_s', False))} "
        f"mode={args.stage1_bridge_mode} "
        f"boundary_mode={args.stage2_boundary_mode} "
        f"boundary_ref_ghz={args.stage2_boundary_default_ref_freq_ghz:.3f} "
        f"freq_prop={bool(getattr(args, 'stage2_freq_propagation', False))} "
        f"vi_boundary={bool(getattr(args, 'stage2_vi_boundary', False))} "
        f"vi_residual_scale={float(getattr(args, 'stage2_vi_residual_scale', 0.25)):.3f} "
        f"z0_ohm={float(getattr(args, 'stage2_port_reference_impedance_ohm', 50.0)):.3f} "
        f"complex_calib={bool(getattr(args, 'stage2_complex_calibration', False))} "
        f"local_complex_calib={bool(getattr(args, 'stage2_local_complex_calibration', False))} "
        f"local_calib_res={int(getattr(args, 'stage2_local_calibration_resolution', 16))} "
        f"spatial_refine={bool(getattr(args, 'stage2_spatial_field_refine', False))} "
        f"spatial_cross_attn={bool(getattr(args, 'stage2_spatial_cross_attention', False))} "
        f"spatial_res={int(getattr(args, 'stage2_spatial_refine_resolution', 16))} "
        f"spatial_dim={int(getattr(args, 'stage2_spatial_refine_dim', 64))} "
        f"spatial_heads={int(getattr(args, 'stage2_spatial_refine_heads', 4))} "
        f"geometry_residual={bool(getattr(args, 'stage2_geometry_residual', False))} "
        f"geometry_residual_token_dim={int(getattr(args, 'stage2_geometry_residual_token_dim', 16))} "
        f"geometry_residual_scale={float(getattr(args, 'stage2_geometry_residual_scale', 1.0)):.3f} "
        f"pec_projection={bool(getattr(args, 'stage2_pec_projection', False))} "
        f"pec_erode_px={int(getattr(args, 'pec_projection_erode_px', 1))} "
        f"pec_dilate_px={int(getattr(args, 'pec_projection_dilate_px', 0))} "
        f"pec_apply_e={bool(getattr(args, 'pec_projection_apply_e', True))} "
        f"pec_surface_e={bool(getattr(args, 'pec_projection_surface_e', True))} "
        f"pec_apply_h_core={bool(getattr(args, 'pec_projection_apply_h_core', True))} "
        f"prior_out={args.prior_output_activation} "
        f"field_label_norm={args.field_label_normalization} "
        f"field_gain_head={bool(getattr(args, 'field_gain_head', True))} "
        f"field_gain_norm={bool(getattr(args, 'field_gain_normalize_shape', False))} "
        f"field_gain_min={float(getattr(args, 'field_gain_min', 1.0e-4)):.4g} "
        f"field_gain_max={float(getattr(args, 'field_gain_max', 10.0)):.3f} "
        f"field_gain_init={float(getattr(args, 'field_gain_init', 0.1)):.3f} "
        f"field_gain_rms_floor={float(getattr(args, 'field_gain_shape_rms_floor', 0.05)):.3f} "
        f"field_gain_min_gt={float(getattr(args, 'field_gain_min_gt', 1.0e-3)):.4g} "
        f"field_gain_hy_weight={float(getattr(args, 'field_gain_hy_weight', 0.25)):.3f} "
        f"token_scale={bridge_settings['prior_token_scale']:.3f} "
        f"refine_scale={bridge_settings['prior_refine_scale']:.3f} "
        f"field_scale={bridge_settings['prior_field_scale']:.3f} "
        f"prior_loss_scale={bridge_settings['prior_loss_scale']:.3f} "
        f"lambda_port_proxy={args.lambda_port_proxy:.3f} "
        f"lambda_field_mag={args.lambda_field_mag:.3f} "
        f"lambda_field_grad={args.lambda_field_grad:.3f} "
        f"lambda_field_corr={args.lambda_field_corr:.3f} "
        f"lambda_field_laplacian={args.lambda_field_laplacian:.3f} "
        f"lambda_field_highpass={args.lambda_field_highpass:.3f} "
        f"lambda_field_spectral={args.lambda_field_spectral:.3f} "
        f"lambda_field_xstripe={args.lambda_field_xstripe:.3f} "
        f"field_highfreq_h_weight={args.field_highfreq_h_weight:.3f} "
        f"field_highpass_kernel={args.field_highpass_kernel} "
        f"field_spectral_min_radius={args.field_spectral_min_radius:.3f} "
        f"field_spectral_weight_power={args.field_spectral_weight_power:.3f} "
        f"field_xstripe_grad_weight={args.field_xstripe_grad_weight:.3f} "
        f"field_xstripe_min_strength={args.field_xstripe_min_strength:.3f} "
        f"field_xstripe_strength_scale={args.field_xstripe_strength_scale:.3f} "
        f"lambda_field_energy={args.lambda_field_energy:.3f} "
        f"lambda_field_inactive_layer={args.lambda_field_inactive_layer:.3f} "
        f"field_inactive_threshold={args.field_inactive_layer_threshold:.3f} "
        f"lambda_field_gain={args.lambda_field_gain:.3f} "
        f"lambda_field_hotspot={args.lambda_field_hotspot:.3f} "
        f"lambda_field_hotspot_topk={args.lambda_field_hotspot_topk:.3f} "
        f"lambda_field_soft_hotspot_iou={args.lambda_field_soft_hotspot_iou:.3f} "
        f"lambda_field_false_bright={args.lambda_field_false_bright:.3f} "
        f"hotspot_top_fraction={args.hotspot_top_fraction:.3f} "
        f"hotspot_soft_power={args.hotspot_soft_power:.3f} "
        f"hotspot_fp_weight={args.hotspot_false_positive_weight:.3f} "
        f"lambda_boundary={args.lambda_boundary:.3f} "
        f"boundary_amp_mode={args.boundary_amplitude_mode} "
        f"boundary_hy_weight={args.boundary_hy_weight:.3f} "
        f"lambda_metal_boundary={args.lambda_metal_boundary:.3f} "
        f"lambda_field_calibration={args.lambda_field_calibration:.3f} "
        f"lambda_field_local_calibration={args.lambda_field_local_calibration:.3f} "
        f"lambda_field_local_smooth={args.lambda_field_local_smooth:.3f} "
        f"lambda_field_spatial_refine={args.lambda_field_spatial_refine:.3f} "
        f"lambda_field_spatial_smooth={args.lambda_field_spatial_smooth:.3f} "
        f"lambda_field_geometry_residual={args.lambda_field_geometry_residual:.3f} "
        f"lambda_roi_outside={args.lambda_roi_outside:.3f} "
        f"lambda_source_focus={args.lambda_source_focus:.3f} "
        f"lambda_metal_e_suppression={args.lambda_metal_e_suppression:.3f} "
        f"lambda_roi_smooth={args.lambda_roi_smooth:.3f} "
        f"roi_dilation_px={args.roi_dilation_px} "
        f"source_dilation_px={args.source_dilation_px} "
        f"source_focus_margin={args.source_focus_margin:.3f} "
        f"lambda_field_helmholtz={args.lambda_field_helmholtz:.3f} "
        f"lambda_layer_flux_continuity={args.lambda_layer_flux_continuity:.3f} "
        f"layer_flux_scale_floor={args.layer_flux_scale_floor:.3f} "
        f"lambda_te_curl={args.lambda_te_curl:.3f} "
        f"maxwell_start={args.maxwell_start_epoch} "
        f"maxwell_warmup={args.maxwell_warmup_epochs} "
        f"lambda_port_drive={args.lambda_port_drive:.3f} "
        f"lambda_port_power={args.lambda_port_power:.3f} "
        f"port_power_amp_mode={args.port_power_amplitude_mode} "
        f"port_power_sign_weight={args.port_power_sign_weight:.3f} "
        f"lambda_source_energy_floor={args.lambda_source_energy_floor:.3f} "
        f"source_energy_floor={args.source_energy_floor:.3f} "
        f"lambda_source_energy_match={args.lambda_source_energy_match:.3f} "
        f"source_energy_match_warmup={args.source_energy_match_warmup_epochs} "
        f"port_drive_warmup={args.port_drive_warmup_epochs} "
        f"port_drive_amp_mode={args.port_drive_amplitude_mode} "
        f"te_curl_sign={args.te_curl_sign} "
        f"metal_hy_weight={args.metal_hy_weight:.3f} "
        f"port_drive_hy_weight={args.port_drive_hy_weight:.3f} "
        f"s_readout_source={args.s_readout_source} "
        f"lambda_direct_s={args.lambda_direct_s:.3f} "
        f"field_s_blend={args.field_s_blend:.3f} "
        f"s_closure_pseudo={args.s_closure_pseudo_excitation} "
        f"lambda_field_to_s={args.lambda_field_to_s:.3f} "
        f"field_to_s_field_source={args.field_to_s_field_source} "
        f"field_to_s_mag_weight={args.field_to_s_mag_weight:.3f} "
        f"field_to_s_incident_weight={args.field_to_s_incident_weight:.3f} "
        f"field_to_s_scale_weight={args.field_to_s_scale_weight:.3f} "
        f"best_joint_field_weight={args.best_joint_field_weight:.3f}",
        flush=True,
    )

    train_joint(args)
