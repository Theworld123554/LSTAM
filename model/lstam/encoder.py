from __future__ import annotations
import functools
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv

from model.mlsp.axial_stream import AxialMamba3D
from model.mlsp.fusion import SparseFuseGate
from model.mlsp.temporal import TemporalMambaPyramid
from model.lstam.blocks import post_act_block
from model.stsaa.fft_prior import TemporalFFTContext
from model.stsaa.gating import SdwimFuseGate
from model.stsaa.mamba_blocks import LongWindowMamba
from model.stsaa.local_refinement_head import LocalRefinement2DHead
from model.stsaa.spatial_scan import SpatialSS2D
from model.utils.config import cfg_get
from model.utils.shapes import infer_encoder_stage_shape
from model.utils.sparse_ops import (
    apply_plane_module,
    apply_sequence_adapter,
    dense_to_time_seq,
    downsample_dense_to,
    pool_planes_for_bias,
    run_mamba_compact,
    run_mamba_masked,
    sparse_to_dense,
    time_seq_to_sparse,
)

class EncoderOutputs:
    def __init__(
        self,
        x_conv1: spconv.SparseConvTensor,
        x_conv2: spconv.SparseConvTensor,
        x_conv3: spconv.SparseConvTensor,
        x_conv4: spconv.SparseConvTensor,
        enc_skip3: Optional[spconv.SparseConvTensor],
    ):
        self.x_conv1 = x_conv1
        self.x_conv2 = x_conv2
        self.x_conv3 = x_conv3
        self.x_conv4 = x_conv4
        self.enc_skip3 = enc_skip3


def _parse_stage_set(raw, valid: set[int], default: set[int]) -> set[int]:
    if raw is None:
        return set(default)
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key == "all":
            return set(valid)
        if key == "":
            return set(default)
        raw = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
    elif isinstance(raw, int):
        raw = [raw]
    out: set[int] = set()
    for v in raw:
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv in valid:
            out.add(iv)
    return out


class LSTAMEncoder(nn.Module):
    def __init__(self, cfg, need_decoder_skip: bool):
        super().__init__()

        input_channels = cfg.input_channel
        width = cfg.width

        norm_fn = functools.partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        use_gd_conv = bool(cfg_get(cfg, "USE_GD_CONV", None, True))

        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, width, 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(width),
            nn.ReLU(),
        )
        block = functools.partial(post_act_block, use_gd_conv=use_gd_conv)

        self.conv1 = spconv.SparseSequential(
            block(width, width, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='gd'),
        )

        self.conv2 = spconv.SparseSequential(
            block(width, 2 * width, 3, norm_fn=norm_fn, stride=[2, 2, 4], padding=1, indice_key='spconv2',
                  conv_type='spconv'),
            block(2 * width, 2 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm2', conv_type='gd',
                  ad_channels=16),
        )
        stage2_shape = infer_encoder_stage_shape(cfg, 2)
        self.mlsp_enc_enable = bool(cfg_get(cfg, "MLSP_ENCODER_ENABLE", "MLSP_ENCODER", True))
        mlsp_valid_stages = {2, 3, 4}
        mlsp_default_stages = set(mlsp_valid_stages)
        mlsp_stages = _parse_stage_set(
            cfg_get(cfg, "MLSP_ENCODER_STAGES", None, None),
            mlsp_valid_stages,
            mlsp_default_stages,
        )
        if not self.mlsp_enc_enable:
            mlsp_stages = set()
        tm_enable = bool(cfg_get(cfg, "MLSP_ENCODER_TEMPORAL_ENABLE", None, True))
        ax_enable = bool(cfg_get(cfg, "MLSP_ENCODER_AXIAL_ENABLE", None, True))
        self.mlsp_enc_stages = set(mlsp_stages)
        self.mlsp_enc_temporal_stages = set(self.mlsp_enc_stages) if tm_enable else set()
        self.mlsp_enc_axial_stages = set(self.mlsp_enc_stages) if ax_enable else set()
        if 2 in self.mlsp_enc_temporal_stages:
            self.tm2 = TemporalMambaPyramid(2 * width, stage2_shape, indice_key='tm2')
        if 2 in self.mlsp_enc_axial_stages:
            self.axm2 = AxialMamba3D(2 * width, stage2_shape, indice_key='ax2')
        if 2 in self.mlsp_enc_temporal_stages and 2 in self.mlsp_enc_axial_stages:
            self.fuse_gate2 = SparseFuseGate(2 * width)

        self.stsaa_enable = bool(cfg_get(cfg, "STSAA_ENABLE", "ENABLE", False))
        self.stsaa_long_enable = bool(cfg_get(cfg, "STSAA_LONG_ENABLE", None, True))
        self.stsaa_short_enable = bool(cfg_get(cfg, "STSAA_SHORT_ENABLE", None, True))
        self.stsaa_enable = self.stsaa_enable and (self.stsaa_long_enable or self.stsaa_short_enable)
        stages = cfg_get(cfg, "STSAA_STAGES", "STAGES", [])
        if stages == 'all':
            stages = [2, 3, 4]
        self.stsaa_stages = set(int(s) for s in stages)
        gate_mode = cfg_get(cfg, "STSAA_GATE_MODE", "GATE_MODE", "scalar")
        gate_groups = int(cfg_get(cfg, "STSAA_GATE_GROUPS", "GATE_GROUPS", 4))
        gate_prior = float(cfg_get(cfg, "GATE_PRIOR", None, 0.6))
        fft_keep_bins = int(cfg_get(cfg, "STSAA_FFT_KEEP_BINS", "FFT_KEEP_BINS", 8))
        fft_hidden = int(cfg_get(cfg, "STSAA_FFT_HIDDEN_DIM", "FFT_HIDDEN_DIM", 64))
        fft_windows = cfg_get(cfg, "STSAA_FFT_WINDOW_LENGTHS", "FFT_WINDOW_LENGTHS", [0, 16, 32, 64])
        fft_enable = bool(cfg_get(cfg, "STSAA_FFT_ENABLE", None, True))
        mamba_checkpoint = bool(cfg_get(cfg, "STSAA_MAMBA_CHECKPOINT", "MAMBA_CHECKPOINT", False))
        mamba_share_bidir = bool(cfg_get(cfg, "STSAA_MAMBA_SHARE_BIDIR", "MAMBA_SHARE_BIDIR", False))
        mamba_init_mode = str(
            cfg_get(cfg, "STSAA_MAMBA_INIT_MODE", "MAMBA_INIT_MODE", "zero")
        ).strip().lower()
        self.stsaa_mamba_execution = str(
            cfg_get(cfg, "STSAA_MAMBA_EXECUTION", None, "compact")
        ).strip().lower()
        if self.stsaa_mamba_execution not in {"compact", "direct_masked"}:
            raise ValueError(
                "STSAA_MAMBA_EXECUTION must be 'compact' or 'direct_masked', got "
                f"{self.stsaa_mamba_execution!r}"
            )
        adapter_dropout = float(cfg_get(cfg, "STSAA_ADAPTER_DROPOUT", "MS3M_ADAPTER_DROPOUT", 0.1))
        self.stsaa_adapter_dropout = adapter_dropout
        self._stsaa_algo = None
        if hasattr(spconv, "ConvAlgo"):
            algo_name = cfg_get(cfg, "STSAA_INDICE_ALGO", "MS3M_INDICE_ALGO", None)
            if isinstance(algo_name, str):
                algo_key = algo_name.strip()
                if algo_key:
                    self._stsaa_algo = getattr(spconv.ConvAlgo, algo_key, None)
            elif algo_name is not None:
                self._stsaa_algo = algo_name
            if self._stsaa_algo is None:
                self._stsaa_algo = getattr(spconv.ConvAlgo, "Native", None)
        pool_kwargs = {"algo": self._stsaa_algo} if self._stsaa_algo is not None else {}
        if self.stsaa_enable and 2 in self.stsaa_stages:
            # Downsample into long-window and short-window sequences.
            self.stsaa2_common = nn.ModuleList([
                spconv.SparseMaxPool3d((2, 2, 4), stride=(2, 2, 4), indice_key='stsaa2_0', **pool_kwargs),
                spconv.SparseMaxPool3d((2, 2, 4), stride=(2, 2, 4), indice_key='stsaa2_1', **pool_kwargs),
            ])
            self.stsaa2_long = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='stsaa2_2', **pool_kwargs)
            self.stsaa2_short = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='stsaa2_s', **pool_kwargs)
            self.stsaa_inv2 = nn.ModuleList([
                spconv.SparseInverseConv3d(
                    2 * width,
                    2 * width,
                    (1, 1, 2),
                    indice_key='stsaa2_2',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
                spconv.SparseInverseConv3d(
                    2 * width,
                    2 * width,
                    (2, 2, 4),
                    indice_key='stsaa2_1',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
                spconv.SparseInverseConv3d(
                    2 * width,
                    2 * width,
                    (2, 2, 4),
                    indice_key='stsaa2_0',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
            ])
            self.spatial_long2 = SpatialSS2D(
                2 * width,
                use_checkpoint=mamba_checkpoint,
                init_mode=mamba_init_mode,
            )
            self.local_refinement2 = LocalRefinement2DHead(2 * width)
            self.long_conv2 = nn.Sequential(
                nn.Linear(2 * width, 2 * width, bias=False),
                nn.LayerNorm(2 * width),
                nn.SiLU(),
            )
            self.short_conv2 = nn.Sequential(
                nn.Linear(2 * width, 2 * width, bias=False),
                nn.LayerNorm(2 * width),
                nn.SiLU(),
            )
            self.bridge_long2 = nn.Sequential(
                nn.LayerNorm(2 * width),
                nn.Linear(2 * width, 2 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.bridge_short2 = nn.Sequential(
                nn.LayerNorm(2 * width),
                nn.Linear(2 * width, 2 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.delta_bias_proj2 = nn.Sequential(
                nn.LayerNorm(2 * width),
                nn.Linear(2 * width, 2 * width, bias=True),
                nn.SiLU(),
                nn.Linear(2 * width, 2 * width, bias=True),
            )
            nn.init.zeros_(self.delta_bias_proj2[-1].weight)
            nn.init.zeros_(self.delta_bias_proj2[-1].bias)
            self.mamba2 = LongWindowMamba(
                2 * width,
                use_checkpoint=mamba_checkpoint,
                share_bidirectional_params=mamba_share_bidir,
                init_mode=mamba_init_mode,
            )
            self.normL2 = nn.LayerNorm(2 * width)
            self.normS2 = nn.LayerNorm(2 * width)
            self.gate_proj2 = nn.Linear(2 * width, 2 * width, bias=True)
            nn.init.zeros_(self.gate_proj2.weight)
            nn.init.zeros_(self.gate_proj2.bias)
            self.register_buffer("_alpha2", torch.tensor(1.0))
            self.stsaa_gate2 = SdwimFuseGate(
                channels=2 * width,
                in_channels=2 * width,
                gate_mode=gate_mode,
                gate_groups=gate_groups,
                gate_prior=gate_prior,
            )
            self.short2 = post_act_block(2 * width, 2 * width, 3, indice_key='stsaa_short2', conv_type='gd', norm_fn=norm_fn)
            if fft_enable:
                self.freq_ctx2 = TemporalFFTContext(
                    2 * width,
                    keep_bins=fft_keep_bins,
                    hidden_dim=fft_hidden,
                    window_lengths=fft_windows,
                )
        if self.stsaa_enable and 3 in self.stsaa_stages:
            # Downsample into long-window and short-window sequences.
            self.stsaa3_common = nn.ModuleList([
                spconv.SparseMaxPool3d((2, 2, 4), stride=(2, 2, 4), indice_key='stsaa3_0', **pool_kwargs),
                spconv.SparseMaxPool3d((2, 2, 4), stride=(2, 2, 4), indice_key='stsaa3_1', **pool_kwargs),
            ])
            self.stsaa3_long = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='stsaa3_2', **pool_kwargs)
            self.stsaa3_short = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='stsaa3_s', **pool_kwargs)
            self.stsaa_inv3 = nn.ModuleList([
                spconv.SparseInverseConv3d(
                    4 * width,
                    4 * width,
                    (1, 1, 2),
                    indice_key='stsaa3_2',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
                spconv.SparseInverseConv3d(
                    4 * width,
                    4 * width,
                    (2, 2, 4),
                    indice_key='stsaa3_1',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
                spconv.SparseInverseConv3d(
                    4 * width,
                    4 * width,
                    (2, 2, 4),
                    indice_key='stsaa3_0',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
            ])
            self.spatial_long3 = SpatialSS2D(
                4 * width,
                use_checkpoint=mamba_checkpoint,
                init_mode=mamba_init_mode,
            )
            self.local_refinement3 = LocalRefinement2DHead(4 * width)
            self.long_conv3 = nn.Sequential(
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.LayerNorm(4 * width),
                nn.SiLU(),
            )
            self.short_conv3 = nn.Sequential(
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.LayerNorm(4 * width),
                nn.SiLU(),
            )
            self.bridge_long3 = nn.Sequential(
                nn.LayerNorm(4 * width),
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.bridge_short3 = nn.Sequential(
                nn.LayerNorm(4 * width),
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.delta_bias_proj3 = nn.Sequential(
                nn.LayerNorm(4 * width),
                nn.Linear(4 * width, 4 * width, bias=True),
                nn.SiLU(),
                nn.Linear(4 * width, 4 * width, bias=True),
            )
            nn.init.zeros_(self.delta_bias_proj3[-1].weight)
            nn.init.zeros_(self.delta_bias_proj3[-1].bias)
            self.mamba3 = LongWindowMamba(
                4 * width,
                use_checkpoint=mamba_checkpoint,
                share_bidirectional_params=mamba_share_bidir,
                init_mode=mamba_init_mode,
            )
            self.normL3 = nn.LayerNorm(4 * width)
            self.normS3 = nn.LayerNorm(4 * width)
            self.gate_proj3 = nn.Linear(4 * width, 4 * width, bias=True)
            nn.init.zeros_(self.gate_proj3.weight)
            nn.init.zeros_(self.gate_proj3.bias)
            self.register_buffer("_alpha3", torch.tensor(1.0))
            self.stsaa_gate3 = SdwimFuseGate(
                channels=4 * width,
                in_channels=4 * width,
                gate_mode=gate_mode,
                gate_groups=gate_groups,
                gate_prior=gate_prior,
            )
            self.short3 = post_act_block(4 * width, 4 * width, 3, indice_key='stsaa_short3', conv_type='gd', norm_fn=norm_fn)
            if fft_enable:
                self.freq_ctx3 = TemporalFFTContext(
                    4 * width,
                    keep_bins=fft_keep_bins,
                    hidden_dim=fft_hidden,
                    window_lengths=fft_windows,
                )

        if self.stsaa_enable and 4 in self.stsaa_stages:
            self.stsaa4_common = nn.ModuleList([
                spconv.SparseMaxPool3d((2, 2, 4), stride=(2, 2, 4), indice_key='stsaa4_0', **pool_kwargs),
            ])
            self.stsaa4_long = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='stsaa4_1', **pool_kwargs)
            self.stsaa4_short = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='stsaa4_s', **pool_kwargs)
            self.stsaa_inv4 = nn.ModuleList([
                spconv.SparseInverseConv3d(
                    4 * width,
                    4 * width,
                    (1, 1, 2),
                    indice_key='stsaa4_1',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
                spconv.SparseInverseConv3d(
                    4 * width,
                    4 * width,
                    (2, 2, 4),
                    indice_key='stsaa4_0',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
            ])
            self.spatial_long4 = SpatialSS2D(
                4 * width,
                use_checkpoint=mamba_checkpoint,
                init_mode=mamba_init_mode,
            )
            self.local_refinement4 = LocalRefinement2DHead(4 * width)
            self.long_conv4 = nn.Sequential(
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.LayerNorm(4 * width),
                nn.SiLU(),
            )
            self.short_conv4 = nn.Sequential(
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.LayerNorm(4 * width),
                nn.SiLU(),
            )
            self.bridge_long4 = nn.Sequential(
                nn.LayerNorm(4 * width),
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.bridge_short4 = nn.Sequential(
                nn.LayerNorm(4 * width),
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.delta_bias_proj4 = nn.Sequential(
                nn.LayerNorm(4 * width),
                nn.Linear(4 * width, 4 * width, bias=True),
                nn.SiLU(),
                nn.Linear(4 * width, 4 * width, bias=True),
            )
            nn.init.zeros_(self.delta_bias_proj4[-1].weight)
            nn.init.zeros_(self.delta_bias_proj4[-1].bias)
            self.mamba4 = LongWindowMamba(
                4 * width,
                use_checkpoint=mamba_checkpoint,
                share_bidirectional_params=mamba_share_bidir,
                init_mode=mamba_init_mode,
            )
            self.normL4 = nn.LayerNorm(4 * width)
            self.normS4 = nn.LayerNorm(4 * width)
            self.gate_proj4 = nn.Linear(4 * width, 4 * width, bias=True)
            nn.init.zeros_(self.gate_proj4.weight)
            nn.init.zeros_(self.gate_proj4.bias)
            self.register_buffer("_alpha4", torch.tensor(1.0))
            self.stsaa_gate4 = SdwimFuseGate(
                channels=4 * width,
                in_channels=4 * width,
                gate_mode=gate_mode,
                gate_groups=gate_groups,
                gate_prior=gate_prior,
            )
            self.short4 = post_act_block(4 * width, 4 * width, 3, indice_key='stsaa_short4', conv_type='gd', norm_fn=norm_fn)
            if fft_enable:
                self.freq_ctx4 = TemporalFFTContext(
                    4 * width,
                    keep_bins=fft_keep_bins,
                    hidden_dim=fft_hidden,
                    window_lengths=fft_windows,
                )

        self.conv3 = spconv.SparseSequential(

            block(2 * width, 4 * width, 3, norm_fn=norm_fn, stride=[2, 2, 4], padding=1, indice_key='spconv3',
                  conv_type='spconv'),
            block(4 * width, 4 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm3', conv_type='gd',
                  ad_channels=8),
        )
        stage3_shape = infer_encoder_stage_shape(cfg, 3)
        if 3 in self.mlsp_enc_temporal_stages:
            self.tm3 = TemporalMambaPyramid(4 * width, stage3_shape, indice_key='tm3')
        if 3 in self.mlsp_enc_axial_stages:
            self.axm3 = AxialMamba3D(4 * width, stage3_shape, indice_key='ax3')
        if 3 in self.mlsp_enc_temporal_stages and 3 in self.mlsp_enc_axial_stages:
            self.fuse_gate3 = SparseFuseGate(4 * width)

        self.conv4 = spconv.SparseSequential(

            block(4 * width, 4 * width, 3, norm_fn=norm_fn, stride=[2, 2, 4], padding=1, indice_key='spconv4',
                  conv_type='spconv'),
            block(4 * width, 4 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm4', conv_type='gd',
                  ad_channels=0),
        )
        stage4_shape = infer_encoder_stage_shape(cfg, 4)
        if 4 in self.mlsp_enc_temporal_stages:
            self.tm4 = TemporalMambaPyramid(4 * width, stage4_shape, indice_key='tm4')
        if 4 in self.mlsp_enc_axial_stages:
            self.axm4 = AxialMamba3D(4 * width, stage4_shape, indice_key='ax4')
        if 4 in self.mlsp_enc_temporal_stages and 4 in self.mlsp_enc_axial_stages:
            self.fuse_gate4 = SparseFuseGate(4 * width)

        self.need_decoder_skip = need_decoder_skip
        self._stsaa_stage_packs = {}
        if self.stsaa_enable:
            if 2 in self.stsaa_stages and hasattr(self, "stsaa2_common"):
                self._stsaa_stage_packs[2] = {
                    "short_conv": self.short2,
                    "spatial_long": self.spatial_long2,
                    "local_refinement_head": self.local_refinement2,
                    "bridge_long": self.bridge_long2,
                    "bridge_short": self.bridge_short2,
                    "long_conv": self.long_conv2,
                    "short_conv_proj": self.short_conv2,
                    "norm_l": self.normL2,
                    "norm_s": self.normS2,
                    "gate_proj": self.gate_proj2,
                    "mamba_block": self.mamba2,
                    "stsaa_gate": self.stsaa_gate2,
                    "freq_ctx": getattr(self, "freq_ctx2", None),
                    "alpha": self._alpha2,
                    "stsaa_common": self.stsaa2_common,
                    "stsaa_long": self.stsaa2_long,
                    "stsaa_short": self.stsaa2_short,
                    "stsaa_inv": self.stsaa_inv2,
                    "delta_proj": getattr(self, "delta_bias_proj2", None),
                }
            if 3 in self.stsaa_stages and hasattr(self, "stsaa3_common"):
                self._stsaa_stage_packs[3] = {
                    "short_conv": self.short3,
                    "spatial_long": self.spatial_long3,
                    "local_refinement_head": self.local_refinement3,
                    "bridge_long": self.bridge_long3,
                    "bridge_short": self.bridge_short3,
                    "long_conv": self.long_conv3,
                    "short_conv_proj": self.short_conv3,
                    "norm_l": self.normL3,
                    "norm_s": self.normS3,
                    "gate_proj": self.gate_proj3,
                    "mamba_block": self.mamba3,
                    "stsaa_gate": self.stsaa_gate3,
                    "freq_ctx": getattr(self, "freq_ctx3", None),
                    "alpha": self._alpha3,
                    "stsaa_common": self.stsaa3_common,
                    "stsaa_long": self.stsaa3_long,
                    "stsaa_short": self.stsaa3_short,
                    "stsaa_inv": self.stsaa_inv3,
                    "delta_proj": getattr(self, "delta_bias_proj3", None),
                }
            if 4 in self.stsaa_stages and hasattr(self, "stsaa4_common"):
                self._stsaa_stage_packs[4] = {
                    "short_conv": self.short4,
                    "spatial_long": self.spatial_long4,
                    "local_refinement_head": self.local_refinement4,
                    "bridge_long": self.bridge_long4,
                    "bridge_short": self.bridge_short4,
                    "long_conv": self.long_conv4,
                    "short_conv_proj": self.short_conv4,
                    "norm_l": self.normL4,
                    "norm_s": self.normS4,
                    "gate_proj": self.gate_proj4,
                    "mamba_block": self.mamba4,
                    "stsaa_gate": self.stsaa_gate4,
                    "freq_ctx": getattr(self, "freq_ctx4", None),
                    "alpha": self._alpha4,
                    "stsaa_common": self.stsaa4_common,
                    "stsaa_long": self.stsaa4_long,
                    "stsaa_short": self.stsaa4_short,
                    "stsaa_inv": self.stsaa_inv4,
                    "delta_proj": getattr(self, "delta_bias_proj4", None),
                }

    def _stsaa_prepare_long(self, y_long, spatial_long, delta_proj):
        target_shape = tuple(int(v) for v in y_long.spatial_shape)
        L_dense, mask_L_dense = sparse_to_dense(y_long)
        L_dense, mask_L_dense = apply_plane_module(L_dense, mask_L_dense, spatial_long)
        L_seq_raw, mask_L, shape = dense_to_time_seq(L_dense, mask_L_dense)

        delta_bias_seq = None
        if delta_proj is not None:
            delta_planes = pool_planes_for_bias(L_dense, mask_L_dense, delta_proj)
            if delta_planes is not None:
                B, Z, Y, C = delta_planes.shape
                X = shape[3]
                delta_bias_seq = delta_planes.reshape(B * Z * Y, 1, C).expand(-1, X, -1)
                if mask_L is not None:
                    delta_bias_seq = delta_bias_seq * mask_L.unsqueeze(-1).to(delta_bias_seq.dtype)
                delta_bias_seq = delta_bias_seq.contiguous()
            del delta_planes
        del L_dense, mask_L_dense
        return L_seq_raw, mask_L, shape, delta_bias_seq, target_shape

    def _stsaa_prepare_short(self, y_short, local_refinement_head, target_shape):
        short_shape = tuple(int(v) for v in y_short.spatial_shape)
        S_dense, mask_S_dense = sparse_to_dense(y_short)
        S_dense, mask_S_dense = apply_plane_module(S_dense, mask_S_dense, local_refinement_head)
        S_dense_aligned, mask_align_dense = downsample_dense_to(S_dense, mask_S_dense, target_shape)
        S_seq_raw, mask_align, _ = dense_to_time_seq(S_dense_aligned, mask_align_dense)
        del S_dense, mask_S_dense, S_dense_aligned, mask_align_dense
        return S_seq_raw, mask_align, short_shape

    def _stsaa_gate_mamba(
        self,
        L_seq_raw,
        mask_L,
        S_seq_raw,
        mask_align,
        bridge_long,
        bridge_short,
        long_conv,
        short_conv_proj,
        norm_l,
        norm_s,
        gate_proj,
        freq_ctx,
        alpha,
        mamba_block,
        delta_bias_seq,
    ):
        L_seq = apply_sequence_adapter(L_seq_raw, mask_L, bridge_long)
        S_seq = apply_sequence_adapter(S_seq_raw, mask_align, bridge_short)
        del L_seq_raw, S_seq_raw

        L = long_conv(L_seq)
        lr_short = S_seq
        S = short_conv_proj(lr_short)
        Ln = norm_l(L)
        Sn = norm_s(S)
        freq_bias = freq_scale = freq_embed = None
        if freq_ctx is not None:
            freq_bias, freq_scale, freq_embed = freq_ctx(lr_short, mask_align)
            freq_bias = freq_bias.unsqueeze(1)
            freq_scale = freq_scale.unsqueeze(1)
        Ln_scaled = Ln
        Sn_scaled = Sn
        if freq_scale is not None:
            scale = freq_scale.to(Ln.dtype)
            Ln_scaled = Ln * scale
            Sn_scaled = Sn * scale.to(Sn.dtype)
        if freq_embed is not None:
            freq_embed = freq_embed.unsqueeze(1)
            Ln_scaled = Ln_scaled + freq_embed.to(Ln_scaled.dtype)
            Sn_scaled = Sn_scaled + freq_embed.to(Sn_scaled.dtype)
        gate_in = gate_proj(Sn_scaled)
        if freq_bias is not None:
            gate_in = gate_in + freq_bias.to(gate_in.dtype)
        logits = torch.tanh(gate_in)
        G = torch.sigmoid(alpha * logits)
        X_seq = F.silu(G * Sn_scaled + Ln_scaled)
        run_mamba = (
            run_mamba_masked
            if self.stsaa_mamba_execution == "direct_masked"
            else run_mamba_compact
        )
        Y_long_seq = run_mamba(X_seq, mask_L, mamba_block, delta_bias=delta_bias_seq)
        return Y_long_seq, logits, mask_L, mask_align

    def _stsaa_upsample_long(self, y_long, Y_long_seq, shape, stsaa_inv):
        feat_long = time_seq_to_sparse(Y_long_seq, y_long.indices.long(), shape)
        y_long = y_long.replace_feature(feat_long)
        y = y_long
        for inv in stsaa_inv:
            y = inv(y)
        return y.features

    def _stsaa_stage(self, stage: int, x_conv, should_dbg: Callable[[int], bool]):
        pack = self._stsaa_stage_packs[int(stage)]
        short_conv = pack["short_conv"]
        spatial_long = pack["spatial_long"]
        local_refinement_head = pack["local_refinement_head"]
        bridge_long = pack["bridge_long"]
        bridge_short = pack["bridge_short"]
        long_conv = pack["long_conv"]
        short_conv_proj = pack["short_conv_proj"]
        norm_l = pack["norm_l"]
        norm_s = pack["norm_s"]
        gate_proj = pack["gate_proj"]
        mamba_block = pack["mamba_block"]
        stsaa_gate = pack["stsaa_gate"]
        freq_ctx = pack.get("freq_ctx", None)
        alpha = pack["alpha"]
        stsaa_common = pack["stsaa_common"]
        stsaa_long = pack["stsaa_long"]
        stsaa_short = pack["stsaa_short"]
        stsaa_inv = pack["stsaa_inv"]
        delta_proj = pack.get("delta_proj", None)

        use_long = bool(self.stsaa_long_enable)
        use_short = bool(self.stsaa_short_enable)
        if not (use_long or use_short):
            return x_conv

        F_ms = short_conv(x_conv).features
        y = x_conv
        for pool in stsaa_common:
            y = pool(y)
        y_long = stsaa_long(y)
        y_short = stsaa_short(y)

        if use_long and use_short:
            L_seq_raw, mask_L, shape, delta_bias_seq, target_shape = self._stsaa_prepare_long(
                y_long, spatial_long, delta_proj
            )
            S_seq_raw, mask_align, short_shape = self._stsaa_prepare_short(
                y_short,
                local_refinement_head,
                target_shape,
            )
            Z_L = shape[1]

            Y_long_seq, logits, mask_L, mask_align = self._stsaa_gate_mamba(
                L_seq_raw,
                mask_L,
                S_seq_raw,
                mask_align,
                bridge_long,
                bridge_short,
                long_conv,
                short_conv_proj,
                norm_l,
                norm_s,
                gate_proj,
                freq_ctx,
                alpha,
                mamba_block,
                delta_bias_seq,
            )
            del delta_bias_seq
            feat_long_up = self._stsaa_upsample_long(y_long, Y_long_seq, shape, stsaa_inv)
            fused_stsaa = stsaa_gate(F_ms, feat_long_up)
            if should_dbg(stage):
                stride_z = short_shape[0] / max(1, Z_L)
                stride_y = short_shape[1] / max(1, target_shape[1])
                stride_x = short_shape[2] / max(1, target_shape[2])
                print(
                    f'stage{stage}: ratio_z={stride_z:.2f}, ratio_y={stride_y:.2f}, ratio_x={stride_x:.2f}'
                )
                if mask_L is not None and mask_align is not None:
                    print(
                        f'stage{stage}: mask_L_mean={mask_L.float().mean().item():.4f}, '
                        f'mask_align_mean={mask_align.float().mean().item():.4f}'
                    )
                if stsaa_gate.last_gate_mean is not None:
                    logits_std = float(logits.std().detach().cpu())
                    delta_mean = stsaa_gate.last_delta_mean
                    print(f'stage{stage}: gate_mean={stsaa_gate.last_gate_mean:.4f}, logits_std={logits_std:.4f}, '
                          f'delta_mean={delta_mean:.4f}')
                if freq_ctx is not None and freq_ctx.last_low_mean is not None:
                    print(f'stage{stage}: freq_low={freq_ctx.last_low_mean:.4e}, '
                          f'freq_high={freq_ctx.last_high_mean:.4e}, '
                          f'freq_contrast={freq_ctx.last_contrast_mean:.4e}, '
                          f'scale_mean={freq_ctx.last_scale_mean:.4f}, '
                          f'valid_ratio={freq_ctx.last_valid_ratio:.3f}')
            return x_conv.replace_feature(fused_stsaa)

        if use_long:
            L_seq_raw, mask_L, shape, delta_bias_seq, _ = self._stsaa_prepare_long(
                y_long, spatial_long, delta_proj
            )
            L_seq = apply_sequence_adapter(L_seq_raw, mask_L, bridge_long)
            del L_seq_raw
            L = long_conv(L_seq)
            Ln = norm_l(L)
            X_seq = F.silu(Ln)
            run_mamba = (
                run_mamba_masked
                if self.stsaa_mamba_execution == "direct_masked"
                else run_mamba_compact
            )
            Y_long_seq = run_mamba(X_seq, mask_L, mamba_block, delta_bias=delta_bias_seq)
            del delta_bias_seq
            feat_long_up = self._stsaa_upsample_long(y_long, Y_long_seq, shape, stsaa_inv)
            fused_stsaa = stsaa_gate(F_ms, feat_long_up)
            if should_dbg(stage):
                print(f'stage{stage}: mode=long_only')
            return x_conv.replace_feature(fused_stsaa)

        target_shape = tuple(int(v) for v in y_long.spatial_shape)
        S_seq_raw, mask_align, _ = self._stsaa_prepare_short(
            y_short,
            local_refinement_head,
            target_shape,
        )
        S_seq = apply_sequence_adapter(S_seq_raw, mask_align, bridge_short)
        del S_seq_raw
        S = short_conv_proj(S_seq)
        if mask_align is not None:
            S = S * mask_align.unsqueeze(-1).to(S.dtype)
        shape_short_as_long = (y_long.batch_size, *target_shape)
        feat_short_as_long = time_seq_to_sparse(S, y_long.indices.long(), shape_short_as_long)
        y_short_as_long = y_long.replace_feature(feat_short_as_long)
        y_up = y_short_as_long
        for inv in stsaa_inv:
            y_up = inv(y_up)
        fused_stsaa = stsaa_gate(F_ms, y_up.features)
        if should_dbg(stage):
            print(f'stage{stage}: mode=short_only')
        return x_conv.replace_feature(fused_stsaa)

    def _apply_mlsp_stage(self, stage: int, x_conv):
        if (not self.mlsp_enc_enable) or (stage not in self.mlsp_enc_stages):
            return x_conv
        use_tm = stage in self.mlsp_enc_temporal_stages
        use_ax = stage in self.mlsp_enc_axial_stages
        if use_tm and use_ax:
            y_tm = getattr(self, f"tm{stage}")(x_conv)
            y_ax = getattr(self, f"axm{stage}")(x_conv)
            fuse_gate = getattr(self, f"fuse_gate{stage}")
            fused = fuse_gate(y_ax.features, y_tm.features)
            return y_tm.replace_feature(fused)
        if use_tm:
            return getattr(self, f"tm{stage}")(x_conv)
        if use_ax:
            return getattr(self, f"axm{stage}")(x_conv)
        return x_conv

    def forward(self, input, should_dbg: Optional[Callable[[int], bool]] = None):
        should_dbg = should_dbg or (lambda stage: False)
        x = self.conv_input(input)
        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        if self.stsaa_enable and 2 in self.stsaa_stages:
            x_conv2 = self._stsaa_stage(2, x_conv2, should_dbg)

        x_conv2 = self._apply_mlsp_stage(2, x_conv2)

        x_conv3 = self.conv3(x_conv2)
        enc_skip3 = None
        if self.stsaa_enable and 3 in self.stsaa_stages:
            x_conv3 = self._stsaa_stage(3, x_conv3, should_dbg)
            if self.need_decoder_skip:
                enc_skip3 = x_conv3

        x_conv3 = self._apply_mlsp_stage(3, x_conv3)
        if enc_skip3 is None and self.need_decoder_skip:
            enc_skip3 = x_conv3

        x_conv4 = self.conv4(x_conv3)
        if self.stsaa_enable and 4 in self.stsaa_stages:
            x_conv4 = self._stsaa_stage(4, x_conv4, should_dbg)

        x_conv4 = self._apply_mlsp_stage(4, x_conv4)

        return EncoderOutputs(x_conv1, x_conv2, x_conv3, x_conv4, enc_skip3)

    def set_epoch(self, alpha: float):
        if hasattr(self, "_alpha2"):
            self._alpha2.fill_(alpha)
        if hasattr(self, "_alpha3"):
            self._alpha3.fill_(alpha)
        if hasattr(self, "_alpha4"):
            self._alpha4.fill_(alpha)
        if hasattr(self, "stsaa_gate2") and hasattr(self.stsaa_gate2, "set_alpha"):
            self.stsaa_gate2.set_alpha(alpha)
        if hasattr(self, "stsaa_gate3"):
            self.stsaa_gate3.set_alpha(alpha)
        if hasattr(self, "stsaa_gate4"):
            self.stsaa_gate4.set_alpha(alpha)

    def set_curriculum_progress(self, progress: float):
        if hasattr(self, "freq_ctx2") and hasattr(self.freq_ctx2, "set_curriculum_progress"):
            self.freq_ctx2.set_curriculum_progress(progress)
        if hasattr(self, "freq_ctx3") and hasattr(self.freq_ctx3, "set_curriculum_progress"):
            self.freq_ctx3.set_curriculum_progress(progress)
        if hasattr(self, "freq_ctx4") and hasattr(self.freq_ctx4, "set_curriculum_progress"):
            self.freq_ctx4.set_curriculum_progress(progress)

