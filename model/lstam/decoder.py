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
from model.lstam.blocks import SparseBasicBlock, post_act_block
from model.stsaa.fft_prior import TemporalFFTContext
from model.stsaa.gating import SdwimFuseGate
from model.stsaa.mamba_blocks import LongWindowMamba
from model.stsaa.local_refinement_head import LocalRefinement2DHead
from model.stsaa.spatial_scan import SpatialSS2D
from model.utils.config import cfg_get
from model.utils.shapes import infer_decoder_stage_shape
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


def _default_decoder_stsaa_stages(cfg) -> list[int]:
    root = str(getattr(cfg, "root", "")).replace("\\", "/").lower()
    return [3, 4] if "nerdd" in root else [4]


class LSTAMDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        width = cfg.width
        norm_fn = functools.partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        use_gd_conv = bool(cfg_get(cfg, "USE_GD_CONV", None, True))
        block = functools.partial(post_act_block, use_gd_conv=use_gd_conv)
        gate_mode = cfg_get(cfg, "STSAA_GATE_MODE", "GATE_MODE", "scalar")
        gate_groups = int(cfg_get(cfg, "STSAA_GATE_GROUPS", "GATE_GROUPS", 4))
        gate_prior = float(cfg_get(cfg, "GATE_PRIOR", None, 0.6))
        fft_keep_bins = int(cfg_get(cfg, "STSAA_FFT_KEEP_BINS", "FFT_KEEP_BINS", 8))
        fft_hidden = int(cfg_get(cfg, "STSAA_FFT_HIDDEN_DIM", "FFT_HIDDEN_DIM", 64))
        fft_windows = cfg_get(cfg, "STSAA_FFT_WINDOW_LENGTHS", "FFT_WINDOW_LENGTHS", [0, 16, 32, 64])
        dec_fft_enable = bool(cfg_get(cfg, "DECODER_FFT_ENABLE", None, False))
        dec_fft_keep_bins = int(cfg_get(cfg, "DECODER_FFT_KEEP_BINS", None, 6))
        dec_fft_hidden = int(cfg_get(cfg, "DECODER_FFT_HIDDEN_DIM", None, 64))
        dec_fft_windows = cfg_get(cfg, "DECODER_FFT_WINDOW_LENGTHS", None, [0, 16, 32, 64])
        mamba_checkpoint = bool(cfg_get(cfg, "STSAA_MAMBA_CHECKPOINT", "MAMBA_CHECKPOINT", False))
        mamba_share_bidir = bool(cfg_get(cfg, "STSAA_MAMBA_SHARE_BIDIR", "MAMBA_SHARE_BIDIR", False))
        mamba_init_mode = str(
            cfg_get(cfg, "STSAA_MAMBA_INIT_MODE", "MAMBA_INIT_MODE", "zero")
        ).strip().lower()
        self.dec_stsaa_mamba_execution = str(
            cfg_get(
                cfg,
                "DECODER_STSAA_MAMBA_EXECUTION",
                None,
                cfg_get(cfg, "STSAA_MAMBA_EXECUTION", None, "compact"),
            )
        ).strip().lower()
        if self.dec_stsaa_mamba_execution not in {"compact", "direct_masked"}:
            raise ValueError(
                "DECODER_STSAA_MAMBA_EXECUTION must be 'compact' or "
                f"'direct_masked', got {self.dec_stsaa_mamba_execution!r}"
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

        self.conv_up_t4 = SparseBasicBlock(4 * width, 4 * width, indice_key='subm4', norm_fn=norm_fn)
        self.conv_up_m4 = block(8 * width, 4 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm4', conv_type='gd')
        self.inv_conv4 = block(4 * width, 4 * width, 3, norm_fn=norm_fn, indice_key='spconv4', conv_type='inverseconv')

        self.conv_up_t3 = SparseBasicBlock(4 * width, 4 * width, indice_key='subm3', norm_fn=norm_fn)
        self.conv_up_m3 = block(8 * width, 4 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm3', conv_type='gd')
        self.inv_conv3 = block(4 * width, 2 * width, 3, norm_fn=norm_fn, indice_key='spconv3', conv_type='inverseconv')

        self.conv_up_t2 = SparseBasicBlock(2 * width, 2 * width, indice_key='subm2', norm_fn=norm_fn)
        self.conv_up_m2 = block(4 * width, 2 * width, 3, norm_fn=norm_fn, indice_key='subm2', conv_type='gd')
        self.inv_conv2 = block(2 * width, width, 3, norm_fn=norm_fn, indice_key='spconv2', conv_type='inverseconv')

        self.conv_up_t1 = SparseBasicBlock(width, width, indice_key='subm1', norm_fn=norm_fn)
        self.conv_up_m1 = block(2 * width, width, 3, norm_fn=norm_fn, indice_key='subm1', conv_type='gd')

        self.conv5 = spconv.SparseSequential(
            block(width, width, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='gd')
        )

        stage4_shape = infer_decoder_stage_shape(cfg, 4)
        stage3_shape = infer_decoder_stage_shape(cfg, 3)
        stage2_shape = infer_decoder_stage_shape(cfg, 2)
        self.mlsp_dec_enable = bool(cfg_get(cfg, "MLSP_DECODER_ENABLE", "MLSP_DECODER", True))
        mlsp_valid_stages = {2, 3, 4}
        mlsp_default_stages = set(mlsp_valid_stages)
        mlsp_stages = _parse_stage_set(
            cfg_get(cfg, "MLSP_DECODER_STAGES", None, None),
            mlsp_valid_stages,
            mlsp_default_stages,
        )
        if not self.mlsp_dec_enable:
            mlsp_stages = set()
        tm_enable = bool(cfg_get(cfg, "MLSP_DECODER_TEMPORAL_ENABLE", None, True))
        ax_enable = bool(cfg_get(cfg, "MLSP_DECODER_AXIAL_ENABLE", None, True))
        self.mlsp_dec_stages = set(mlsp_stages)
        self.mlsp_dec_temporal_stages = set(self.mlsp_dec_stages) if tm_enable else set()
        self.mlsp_dec_axial_stages = set(self.mlsp_dec_stages) if ax_enable else set()

        if 4 in self.mlsp_dec_temporal_stages:
            self.dec_tm4 = TemporalMambaPyramid(4 * width, stage4_shape, indice_key='dtm4')
        if 4 in self.mlsp_dec_axial_stages:
            self.dec_ax4 = AxialMamba3D(4 * width, stage4_shape, indice_key='dax4')
        if 4 in self.mlsp_dec_temporal_stages and 4 in self.mlsp_dec_axial_stages:
            self.dec_gate4 = SparseFuseGate(4 * width, bias_init=-2.0)

        if 3 in self.mlsp_dec_temporal_stages:
            self.dec_tm3 = TemporalMambaPyramid(2 * width, stage3_shape, indice_key='dtm3')
        if 3 in self.mlsp_dec_axial_stages:
            self.dec_ax3 = AxialMamba3D(2 * width, stage3_shape, indice_key='dax3')
        if 3 in self.mlsp_dec_temporal_stages and 3 in self.mlsp_dec_axial_stages:
            self.dec_gate3 = SparseFuseGate(2 * width, bias_init=-2.0)

        if 2 in self.mlsp_dec_temporal_stages:
            self.dec_tm2 = TemporalMambaPyramid(width, stage2_shape, indice_key='dtm2')
        if 2 in self.mlsp_dec_axial_stages:
            self.dec_ax2 = AxialMamba3D(width, stage2_shape, indice_key='dax2')
        if 2 in self.mlsp_dec_temporal_stages and 2 in self.mlsp_dec_axial_stages:
            self.dec_gate2 = SparseFuseGate(width, bias_init=-2.0)

        self.dec_stsaa_enable = bool(cfg_get(cfg, "DECODER_STSAA_ENABLE", "DECODER_MS3M_ENABLE", False))
        self.dec_stsaa_long_enable = bool(cfg_get(cfg, "DECODER_STSAA_LONG_ENABLE", None, True))
        self.dec_stsaa_short_enable = bool(cfg_get(cfg, "DECODER_STSAA_SHORT_ENABLE", None, True))
        self.dec_stsaa_enable = self.dec_stsaa_enable and (self.dec_stsaa_long_enable or self.dec_stsaa_short_enable)
        self.dec_stsaa_lateral = bool(cfg_get(cfg, "DECODER_STSAA_LATERAL_SKIP", "DECODER_MS3M_LATERAL_SKIP", False))
        dec_stsaa_stages = cfg_get(
            cfg,
            "DECODER_STSAA_STAGES",
            "DECODER_MS3M_STAGES",
            _default_decoder_stsaa_stages(cfg),
        )
        if dec_stsaa_stages == "all":
            dec_stsaa_stages = [3, 4]
        if isinstance(dec_stsaa_stages, int):
            dec_stsaa_stages = [dec_stsaa_stages]
        valid_dec_stsaa_stages = {3, 4}
        self.dec_stsaa_stages = set(int(s) for s in dec_stsaa_stages if int(s) in valid_dec_stsaa_stages)

        if self.dec_stsaa_enable and 4 in self.dec_stsaa_stages:
            if self.dec_stsaa_lateral:
                self.dstsaa_skip4 = block(
                    4 * width, 4 * width, 3, norm_fn=norm_fn, indice_key='spconv4', conv_type='inverseconv'
                )
            self.dstsaa4_common = nn.ModuleList([
                spconv.SparseMaxPool3d((2, 2, 4), stride=(2, 2, 4), indice_key='dstsaa4_0', **pool_kwargs),
            ])
            self.dstsaa4_long = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='dstsaa4_1', **pool_kwargs)
            self.dstsaa4_short = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='dstsaa4_s', **pool_kwargs)
            self.dstsaa_inv4 = nn.ModuleList([
                spconv.SparseInverseConv3d(
                    4 * width,
                    4 * width,
                    (1, 1, 2),
                    indice_key='dstsaa4_1',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
                spconv.SparseInverseConv3d(
                    4 * width,
                    4 * width,
                    (2, 2, 4),
                    indice_key='dstsaa4_0',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
            ])
            self.dspatial_long4 = SpatialSS2D(
                4 * width,
                use_checkpoint=mamba_checkpoint,
                init_mode=mamba_init_mode,
            )
            self.dlocal_refinement4 = LocalRefinement2DHead(4 * width)
            self.dlong_conv4 = nn.Sequential(
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.LayerNorm(4 * width),
                nn.SiLU(),
            )
            self.dshort_conv4 = nn.Sequential(
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.LayerNorm(4 * width),
                nn.SiLU(),
            )
            self.dbridge_long4 = nn.Sequential(
                nn.LayerNorm(4 * width),
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.dbridge_short4 = nn.Sequential(
                nn.LayerNorm(4 * width),
                nn.Linear(4 * width, 4 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.ddelta_bias_proj4 = nn.Sequential(
                nn.LayerNorm(4 * width),
                nn.Linear(4 * width, 4 * width, bias=True),
                nn.SiLU(),
                nn.Linear(4 * width, 4 * width, bias=True),
            )
            nn.init.zeros_(self.ddelta_bias_proj4[-1].weight)
            nn.init.zeros_(self.ddelta_bias_proj4[-1].bias)
            self.dmamba4 = LongWindowMamba(
                4 * width,
                use_checkpoint=mamba_checkpoint,
                share_bidirectional_params=mamba_share_bidir,
                init_mode=mamba_init_mode,
            )
            self.dnormL4 = nn.LayerNorm(4 * width)
            self.dnormS4 = nn.LayerNorm(4 * width)
            self.dgate_proj4 = nn.Linear(4 * width, 4 * width, bias=True)
            nn.init.zeros_(self.dgate_proj4.weight)
            nn.init.zeros_(self.dgate_proj4.bias)
            self.register_buffer("_dalpha4", torch.tensor(1.0))
            self.dstsaa_gate4 = SdwimFuseGate(
                channels=4 * width,
                in_channels=4 * width,
                gate_mode=gate_mode,
                gate_groups=gate_groups,
                gate_prior=gate_prior,
            )
            self.dshort4 = post_act_block(4 * width, 4 * width, 3, indice_key='dstsaa_short4', conv_type='gd',
                                          norm_fn=norm_fn)
            if dec_fft_enable:
                self.dfreq_ctx4 = TemporalFFTContext(
                    4 * width,
                    keep_bins=dec_fft_keep_bins,
                    hidden_dim=dec_fft_hidden,
                    window_lengths=dec_fft_windows,
                )

        if self.dec_stsaa_enable and 3 in self.dec_stsaa_stages:
            if self.dec_stsaa_lateral:
                self.dstsaa_skip3 = block(
                    2 * width, 2 * width, 3, norm_fn=norm_fn, indice_key='spconv3', conv_type='inverseconv'
                )
            self.dstsaa3_common = nn.ModuleList([
                spconv.SparseMaxPool3d((2, 2, 4), stride=(2, 2, 4), indice_key='dstsaa3_0', **pool_kwargs),
                spconv.SparseMaxPool3d((2, 2, 4), stride=(2, 2, 4), indice_key='dstsaa3_1', **pool_kwargs),
            ])
            self.dstsaa3_long = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='dstsaa3_2', **pool_kwargs)
            self.dstsaa3_short = spconv.SparseMaxPool3d((1, 1, 2), stride=(1, 1, 2), indice_key='dstsaa3_s', **pool_kwargs)
            self.dstsaa_inv3 = nn.ModuleList([
                spconv.SparseInverseConv3d(
                    2 * width,
                    2 * width,
                    (1, 1, 2),
                    indice_key='dstsaa3_2',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
                spconv.SparseInverseConv3d(
                    2 * width,
                    2 * width,
                    (2, 2, 4),
                    indice_key='dstsaa3_1',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
                spconv.SparseInverseConv3d(
                    2 * width,
                    2 * width,
                    (2, 2, 4),
                    indice_key='dstsaa3_0',
                    bias=False,
                    algo=self._stsaa_algo,
                ),
            ])
            self.dspatial_long3 = SpatialSS2D(
                2 * width,
                use_checkpoint=mamba_checkpoint,
                init_mode=mamba_init_mode,
            )
            self.dlocal_refinement3 = LocalRefinement2DHead(2 * width)
            self.dlong_conv3 = nn.Sequential(
                nn.Linear(2 * width, 2 * width, bias=False),
                nn.LayerNorm(2 * width),
                nn.SiLU(),
            )
            self.dshort_conv3 = nn.Sequential(
                nn.Linear(2 * width, 2 * width, bias=False),
                nn.LayerNorm(2 * width),
                nn.SiLU(),
            )
            self.dbridge_long3 = nn.Sequential(
                nn.LayerNorm(2 * width),
                nn.Linear(2 * width, 2 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.dbridge_short3 = nn.Sequential(
                nn.LayerNorm(2 * width),
                nn.Linear(2 * width, 2 * width, bias=False),
                nn.SiLU(),
                nn.Dropout(self.stsaa_adapter_dropout),
            )
            self.ddelta_bias_proj3 = nn.Sequential(
                nn.LayerNorm(2 * width),
                nn.Linear(2 * width, 2 * width, bias=True),
                nn.SiLU(),
                nn.Linear(2 * width, 2 * width, bias=True),
            )
            nn.init.zeros_(self.ddelta_bias_proj3[-1].weight)
            nn.init.zeros_(self.ddelta_bias_proj3[-1].bias)
            self.dmamba3 = LongWindowMamba(
                2 * width,
                use_checkpoint=mamba_checkpoint,
                share_bidirectional_params=mamba_share_bidir,
                init_mode=mamba_init_mode,
            )
            self.dnormL3 = nn.LayerNorm(2 * width)
            self.dnormS3 = nn.LayerNorm(2 * width)
            self.dgate_proj3 = nn.Linear(2 * width, 2 * width, bias=True)
            nn.init.zeros_(self.dgate_proj3.weight)
            nn.init.zeros_(self.dgate_proj3.bias)
            self.register_buffer("_dalpha3", torch.tensor(1.0))
            self.dstsaa_gate3 = SdwimFuseGate(
                channels=2 * width,
                in_channels=2 * width,
                gate_mode=gate_mode,
                gate_groups=gate_groups,
                gate_prior=gate_prior,
            )
            self.dshort3 = post_act_block(2 * width, 2 * width, 3, indice_key='dstsaa_short3', conv_type='gd',
                                          norm_fn=norm_fn)
            if dec_fft_enable:
                self.dfreq_ctx3 = TemporalFFTContext(
                    2 * width,
                    keep_bins=dec_fft_keep_bins,
                    hidden_dim=dec_fft_hidden,
                    window_lengths=dec_fft_windows,
                )

        self.semantic_linear = nn.Sequential(
            nn.Linear(width, 1),
            nn.Sigmoid()
        )
        self._dstsaa_stage_packs = {}
        if self.dec_stsaa_enable:
            if 4 in self.dec_stsaa_stages and hasattr(self, "dstsaa4_common"):
                self._dstsaa_stage_packs[4] = {
                    "short_conv": self.dshort4,
                    "spatial_long": self.dspatial_long4,
                    "local_refinement_head": self.dlocal_refinement4,
                    "bridge_long": self.dbridge_long4,
                    "bridge_short": self.dbridge_short4,
                    "long_conv": self.dlong_conv4,
                    "short_conv_proj": self.dshort_conv4,
                    "norm_l": self.dnormL4,
                    "norm_s": self.dnormS4,
                    "gate_proj": self.dgate_proj4,
                    "mamba_block": self.dmamba4,
                    "stsaa_gate": self.dstsaa_gate4,
                    "freq_ctx": getattr(self, "dfreq_ctx4", None),
                    "alpha": self._dalpha4,
                    "stsaa_common": self.dstsaa4_common,
                    "stsaa_long": self.dstsaa4_long,
                    "stsaa_short": self.dstsaa4_short,
                    "stsaa_inv": self.dstsaa_inv4,
                    "delta_proj": getattr(self, "ddelta_bias_proj4", None),
                }
            if 3 in self.dec_stsaa_stages and hasattr(self, "dstsaa3_common"):
                self._dstsaa_stage_packs[3] = {
                    "short_conv": self.dshort3,
                    "spatial_long": self.dspatial_long3,
                    "local_refinement_head": self.dlocal_refinement3,
                    "bridge_long": self.dbridge_long3,
                    "bridge_short": self.dbridge_short3,
                    "long_conv": self.dlong_conv3,
                    "short_conv_proj": self.dshort_conv3,
                    "norm_l": self.dnormL3,
                    "norm_s": self.dnormS3,
                    "gate_proj": self.dgate_proj3,
                    "mamba_block": self.dmamba3,
                    "stsaa_gate": self.dstsaa_gate3,
                    "freq_ctx": getattr(self, "dfreq_ctx3", None),
                    "alpha": self._dalpha3,
                    "stsaa_common": self.dstsaa3_common,
                    "stsaa_long": self.dstsaa3_long,
                    "stsaa_short": self.dstsaa3_short,
                    "stsaa_inv": self.dstsaa_inv3,
                    "delta_proj": getattr(self, "ddelta_bias_proj3", None),
                }

    @staticmethod
    def channel_reduction(x, out_channels):
        features = x.features
        n, in_channels = features.shape
        assert (in_channels % out_channels == 0) and (in_channels >= out_channels)

        x = x.replace_feature(features.view(n, out_channels, -1).sum(dim=2))
        return x

    def UR_block_forward(self, x_lateral, x_bottom, conv_t, conv_m, conv_inv):
        x_trans = conv_t(x_lateral)
        x = x_trans
        x = x.replace_feature(torch.cat((x_bottom.features, x_trans.features), dim=1))
        x_m = conv_m(x)
        x = self.channel_reduction(x, x_m.features.shape[1])
        x = x.replace_feature(x_m.features + x.features)
        x = conv_inv(x)
        return x

    def _dstsaa_prepare_long(self, y_long, spatial_long, delta_proj):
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

    def _dstsaa_prepare_short(self, y_short, local_refinement_head, target_shape):
        short_shape = tuple(int(v) for v in y_short.spatial_shape)
        S_dense, mask_S_dense = sparse_to_dense(y_short)
        S_dense, mask_S_dense = apply_plane_module(S_dense, mask_S_dense, local_refinement_head)
        S_dense_aligned, mask_align_dense = downsample_dense_to(S_dense, mask_S_dense, target_shape)
        S_seq_raw, mask_align, _ = dense_to_time_seq(S_dense_aligned, mask_align_dense)
        del S_dense, mask_S_dense, S_dense_aligned, mask_align_dense
        return S_seq_raw, mask_align, short_shape

    def _dstsaa_gate_mamba(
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
            if self.dec_stsaa_mamba_execution == "direct_masked"
            else run_mamba_compact
        )
        Y_long_seq = run_mamba(X_seq, mask_L, mamba_block, delta_bias=delta_bias_seq)
        return Y_long_seq, logits, mask_L, mask_align

    def _dstsaa_upsample_long(self, y_long, Y_long_seq, shape, stsaa_inv):
        feat_long = time_seq_to_sparse(Y_long_seq, y_long.indices.long(), shape)
        y_long = y_long.replace_feature(feat_long)
        y = y_long
        for inv in stsaa_inv:
            y = inv(y)
        return y.features

    def _dstsaa_stage(self, stage: int, x_up, enc_skip, should_dbg: Callable[[int], bool]):
        pack = self._dstsaa_stage_packs[int(stage)]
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

        use_long = bool(self.dec_stsaa_long_enable)
        use_short = bool(self.dec_stsaa_short_enable)
        if not (use_long or use_short):
            return x_up

        F_ms = short_conv(x_up).features
        y = x_up
        for pool in stsaa_common:
            y = pool(y)
        y_long = stsaa_long(y)
        y_short = stsaa_short(y)
        if use_long and use_short:
            L_seq_raw, mask_L, shape, delta_bias_seq, target_shape = self._dstsaa_prepare_long(
                y_long, spatial_long, delta_proj
            )
            S_seq_raw, mask_align, short_shape = self._dstsaa_prepare_short(
                y_short,
                local_refinement_head,
                target_shape,
            )
            Z_L = shape[1]

            Y_long_seq, logits, mask_L, mask_align = self._dstsaa_gate_mamba(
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
            feat_long_up = self._dstsaa_upsample_long(y_long, Y_long_seq, shape, stsaa_inv)
            if enc_skip is not None:
                feat_long_up = feat_long_up + enc_skip.features
            fused_stsaa = stsaa_gate(F_ms, feat_long_up)
            if should_dbg(stage):
                stride_z = short_shape[0] / max(1, Z_L)
                stride_y = short_shape[1] / max(1, target_shape[1])
                stride_x = short_shape[2] / max(1, target_shape[2])
                print(
                    f'dec_stage{stage}: ratio_z={stride_z:.2f}, ratio_y={stride_y:.2f}, ratio_x={stride_x:.2f}'
                )
                if mask_L is not None and mask_align is not None:
                    print(
                        f'dec_stage{stage}: mask_L_mean={mask_L.float().mean().item():.4f}, '
                        f'mask_align_mean={mask_align.float().mean().item():.4f}'
                    )
                if stsaa_gate.last_gate_mean is not None:
                    logits_std = float(logits.std().detach().cpu())
                    delta_mean = stsaa_gate.last_delta_mean
                    print(
                        f'dec_stage{stage}: gate_mean={stsaa_gate.last_gate_mean:.4f}, '
                        f'logits_std={logits_std:.4f}, delta_mean={delta_mean:.4f}'
                    )
                if freq_ctx is not None and freq_ctx.last_low_mean is not None:
                    print(
                        f'dec_stage{stage}: freq_low={freq_ctx.last_low_mean:.4e}, '
                        f'freq_high={freq_ctx.last_high_mean:.4e}, '
                        f'freq_contrast={freq_ctx.last_contrast_mean:.4e}, '
                        f'scale_mean={freq_ctx.last_scale_mean:.4f}, '
                        f'valid_ratio={freq_ctx.last_valid_ratio:.3f}'
                    )
            return x_up.replace_feature(fused_stsaa)

        if use_long:
            L_seq_raw, mask_L, shape, delta_bias_seq, _ = self._dstsaa_prepare_long(
                y_long, spatial_long, delta_proj
            )
            L_seq = apply_sequence_adapter(L_seq_raw, mask_L, bridge_long)
            del L_seq_raw
            L = long_conv(L_seq)
            Ln = norm_l(L)
            X_seq = F.silu(Ln)
            run_mamba = (
                run_mamba_masked
                if self.dec_stsaa_mamba_execution == "direct_masked"
                else run_mamba_compact
            )
            Y_long_seq = run_mamba(X_seq, mask_L, mamba_block, delta_bias=delta_bias_seq)
            del delta_bias_seq
            feat_long_up = self._dstsaa_upsample_long(y_long, Y_long_seq, shape, stsaa_inv)
            if enc_skip is not None:
                feat_long_up = feat_long_up + enc_skip.features
            fused_stsaa = stsaa_gate(F_ms, feat_long_up)
            if should_dbg(stage):
                print(f'dec_stage{stage}: mode=long_only')
            return x_up.replace_feature(fused_stsaa)

        target_shape = tuple(int(v) for v in y_long.spatial_shape)
        S_seq_raw, mask_align, _ = self._dstsaa_prepare_short(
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
        feat_short_up = y_up.features
        if enc_skip is not None:
            feat_short_up = feat_short_up + enc_skip.features
        fused_stsaa = stsaa_gate(F_ms, feat_short_up)
        if should_dbg(stage):
            print(f'dec_stage{stage}: mode=short_only')
        return x_up.replace_feature(fused_stsaa)

    def _apply_mlsp_stage(self, stage: int, x_up):
        if (not self.mlsp_dec_enable) or (stage not in self.mlsp_dec_stages):
            return x_up
        use_tm = stage in self.mlsp_dec_temporal_stages
        use_ax = stage in self.mlsp_dec_axial_stages
        if use_tm and use_ax:
            y_tm = getattr(self, f"dec_tm{stage}")(x_up)
            y_ax = getattr(self, f"dec_ax{stage}")(x_up)
            fuse_gate = getattr(self, f"dec_gate{stage}")
            fused = fuse_gate(y_ax.features, y_tm.features)
            return y_tm.replace_feature(fused)
        if use_tm:
            return getattr(self, f"dec_tm{stage}")(x_up)
        if use_ax:
            return getattr(self, f"dec_ax{stage}")(x_up)
        return x_up

    def forward(self, enc_out, should_dbg: Optional[Callable[[int], bool]] = None):
        should_dbg = should_dbg or (lambda stage: False)
        x_conv1, x_conv2, x_conv3, x_conv4, enc_skip3 = (
            enc_out.x_conv1, enc_out.x_conv2, enc_out.x_conv3, enc_out.x_conv4, enc_out.enc_skip3
        )

        x_up4 = self.UR_block_forward(x_conv4, x_conv4, self.conv_up_t4, self.conv_up_m4, self.inv_conv4)
        skip_lat_d4 = None
        if self.dec_stsaa_enable and self.dec_stsaa_lateral and hasattr(self, "dstsaa_skip4"):
            skip_lat_d4 = self.dstsaa_skip4(x_conv4)
        if self.dec_stsaa_enable and 4 in self.dec_stsaa_stages:
            x_up4 = self._dstsaa_stage(4, x_up4, skip_lat_d4, should_dbg)
        x_up4 = self._apply_mlsp_stage(4, x_up4)

        x_up3 = self.UR_block_forward(x_conv3, x_up4, self.conv_up_t3, self.conv_up_m3, self.inv_conv3)
        skip_lat_d3 = None
        if self.dec_stsaa_enable and self.dec_stsaa_lateral and hasattr(self, "dstsaa_skip3"):
            skip_lat_d3 = self.dstsaa_skip3(enc_skip3) if enc_skip3 is not None else None
        if self.dec_stsaa_enable and 3 in self.dec_stsaa_stages:
            x_up3 = self._dstsaa_stage(3, x_up3, skip_lat_d3, should_dbg)
        x_up3 = self._apply_mlsp_stage(3, x_up3)

        x_up2 = self.UR_block_forward(x_conv2, x_up3, self.conv_up_t2, self.conv_up_m2, self.inv_conv2)
        x_up2 = self._apply_mlsp_stage(2, x_up2)

        x_up1 = self.UR_block_forward(x_conv1, x_up2, self.conv_up_t1, self.conv_up_m1, self.conv5)

        output = self.semantic_linear(x_up1.features)
        voxel = x_up1.replace_feature(output)
        return output, voxel

    def set_epoch(self, alpha: float):
        if hasattr(self, "_dalpha3"):
            self._dalpha3.fill_(alpha)
        if hasattr(self, "_dalpha4"):
            self._dalpha4.fill_(alpha)
        if hasattr(self, "dstsaa_gate3") and hasattr(self.dstsaa_gate3, "set_alpha"):
            self.dstsaa_gate3.set_alpha(alpha)
        if hasattr(self, "dstsaa_gate4") and hasattr(self.dstsaa_gate4, "set_alpha"):
            self.dstsaa_gate4.set_alpha(alpha)

    def set_curriculum_progress(self, progress: float):
        if hasattr(self, "dfreq_ctx3") and hasattr(self.dfreq_ctx3, "set_curriculum_progress"):
            self.dfreq_ctx3.set_curriculum_progress(progress)
        if hasattr(self, "dfreq_ctx4") and hasattr(self.dfreq_ctx4, "set_curriculum_progress"):
            self.dfreq_ctx4.set_curriculum_progress(progress)

