from __future__ import annotations

import math
from typing import Any


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def round_up_to_multiple(value: int, multiple: int) -> int:
    if multiple <= 0:
        raise ValueError("multiple must be positive")
    if value <= 0:
        raise ValueError("value must be positive")
    return _ceil_div(value, multiple) * multiple


def next_pow2(value: int) -> int:
    if value <= 0:
        raise ValueError("value must be positive")
    return 1 << (value - 1).bit_length()


def infer_base_voxel_shape(cfg: Any) -> tuple[int, int, int]:
    """
    Infer the base voxel grid spatial shape (Z, Y, X) from cfg.

    Current assumptions (kept minimal and explicit):
    - cfg.res is [Z, Y] (as used throughout EV-UAV codebase).
    - Spatial dims are padded up to multiple-of-32 for stable downsampling.
    - Temporal length is padded to next power-of-two.
    """
    res = getattr(cfg, "res", None)
    if res is None or len(res) != 2:
        raise ValueError("cfg.res must be a 2-element list/tuple like [Z, Y]")
    z0 = round_up_to_multiple(int(res[0]), 32)
    y0 = round_up_to_multiple(int(res[1]), 32)

    whole_t = int(getattr(cfg, "whole_t", 0))
    if whole_t <= 0:
        raise ValueError("cfg.whole_t must be positive")
    x0 = next_pow2(whole_t)
    return z0, y0, x0


def infer_encoder_stage_shape(cfg: Any, stage: int) -> tuple[int, int, int]:
    """
    Return the expected (Z, Y, X) shape at encoder stage {2,3,4}.

    Encoder uses stride [2,2,4] at conv2/conv3/conv4.
    - stage2: / (2,2,4)
    - stage3: / (4,4,16)
    - stage4: / (8,8,64)
    """
    z0, y0, x0 = infer_base_voxel_shape(cfg)
    stage = int(stage)
    if stage not in {2, 3, 4}:
        raise ValueError("stage must be 2, 3, or 4")
    z = z0 // (2 ** (stage - 1))
    y = y0 // (2 ** (stage - 1))
    x = x0 // (4 ** (stage - 1))
    return int(z), int(y), int(x)


def infer_decoder_stage_shape(cfg: Any, stage: int) -> tuple[int, int, int]:
    """
    Return the expected (Z, Y, X) shape for decoder temporal/axial blocks.

    Decoder blocks run after inverse-convs, so the mapping is:
    - decoder stage4 operates at encoder stage3 resolution
    - decoder stage3 operates at encoder stage2 resolution
    - decoder stage2 operates at base resolution
    """
    stage = int(stage)
    if stage == 4:
        return infer_encoder_stage_shape(cfg, 3)
    if stage == 3:
        return infer_encoder_stage_shape(cfg, 2)
    if stage == 2:
        return infer_base_voxel_shape(cfg)
    raise ValueError("decoder stage must be 2, 3, or 4")

