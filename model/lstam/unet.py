from __future__ import annotations

import os

import torch.nn as nn

from lib.hais_ops import HAIS_OP
from model.basemodel import Downsample_block
from model.lstam.decoder import LSTAMDecoder
from model.lstam.encoder import LSTAMEncoder
from model.utils.config import cfg_get
from model.utils.sparse_ops import cosine_gate_temp


class LSTAM(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self._cur_epoch = None
        self._dbg_epoch_every = int(getattr(cfg, "DEBUG_EPOCH_EVERY", 5))
        self._dbg_last_epoch_printed = {2: -1, 3: -1, 4: -1}
        self._dbg_rank0_only = bool(getattr(cfg, "DEBUG_RANK0_ONLY", True))
        self._dbg_enable = bool(cfg_get(cfg, "DEBUG_STSAA_PRINT", "DEBUG_MS3M_PRINT", False))

        need_decoder_skip = bool(
            cfg_get(cfg, "DECODER_STSAA_ENABLE", "DECODER_MS3M_ENABLE", False)
            and cfg_get(cfg, "DECODER_STSAA_LATERAL_SKIP", "DECODER_MS3M_LATERAL_SKIP", False)
        )
        self.encoder = LSTAMEncoder(cfg, need_decoder_skip=need_decoder_skip)
        self.decoder = LSTAMDecoder(cfg)

    def _should_dbg_print(self, stage: int) -> bool:
        if not self._dbg_enable:
            return False
        if self._dbg_rank0_only:
            rk = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
            if rk != 0:
                return False
        if self._cur_epoch is None:
            return False
        if self._dbg_epoch_every <= 0:
            return False
        if (self._cur_epoch % self._dbg_epoch_every) != 0:
            return False
        if self._dbg_last_epoch_printed.get(stage, -1) == self._cur_epoch:
            return False
        self._dbg_last_epoch_printed[stage] = self._cur_epoch
        return True

    def set_epoch(self, epoch: int, max_epoch: int | None = None):
        if max_epoch is None or max_epoch <= 0:
            max_epoch = 50
        self._cur_epoch = int(epoch)
        alpha = cosine_gate_temp(epoch, max_epoch)
        self.encoder.set_epoch(alpha)
        self.decoder.set_epoch(alpha)
        progress = min(1.0, max(0.0, epoch / float(max_epoch)))
        self.set_curriculum_progress(progress)
        if self._dbg_enable and (epoch % 10) == 0:
            msg = f"[GateTemp] epoch={epoch} alpha={alpha:.3f}"
            if hasattr(self.encoder, "freq_ctx2"):
                msg += f", scale2={self.encoder.freq_ctx2.scale_strength:.4f}"
            if hasattr(self.encoder, "freq_ctx3"):
                msg += f", scale3={self.encoder.freq_ctx3.scale_strength:.4f}"
            if hasattr(self.encoder, "freq_ctx4"):
                msg += f", scale4={self.encoder.freq_ctx4.scale_strength:.4f}"
            if hasattr(self.decoder, "dfreq_ctx3"):
                msg += f", dscale3={self.decoder.dfreq_ctx3.scale_strength:.4f}"
            if hasattr(self.decoder, "dfreq_ctx4"):
                msg += f", dscale4={self.decoder.dfreq_ctx4.scale_strength:.4f}"
            print(msg)


    def set_curriculum_progress(self, progress: float):
        self.encoder.set_curriculum_progress(progress)
        self.decoder.set_curriculum_progress(progress)

    def forward(self, input):
        enc_out = self.encoder(input, should_dbg=self._should_dbg_print)
        output, voxel = self.decoder(enc_out, should_dbg=self._should_dbg_print)
        return output, voxel


def build_senet(cfg=None):
    if cfg is None:
        raise ValueError("build_senet(cfg=...) requires an explicit cfg; do not rely on global configs.configs.cfg")
    if cfg.use_tta:
        raise ValueError("TTA not supported")
    op = HAIS_OP()
    return LSTAM(cfg), None, [Downsample_block(1, cfg.downsample_scale)], [op]

