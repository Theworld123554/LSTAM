import math

import torch
import torch.nn.functional as F
import spconv.pytorch as spconv

from model.stsaa.mamba_blocks import LongWindowMamba


"""
Utilities for sparse/dense conversions and STSAA glue code.

Conventions used throughout this module:
- Sparse indices are assumed to be [N, 4] with (b, z, y, x).
- Dense tensors use layout [B, Z, Y, X, C] unless explicitly stated.
"""

# Default fuse-gate temperature schedule used when cfg does not override it.
GATE_TEMP_START = 1.0
GATE_TEMP_END = 2.0
GATE_TEMP_RATIO = 0.6

def cosine_gate_temp(epoch: int, max_epoch: int | None) -> float:
    """Cosine warm-up for fuse gate temperature."""

    if max_epoch is None or max_epoch <= 0:
        max_epoch = 50
    warm_epochs = max(1, int(max_epoch * GATE_TEMP_RATIO))
    progress = min(1.0, max(0.0, epoch / float(warm_epochs)))
    return GATE_TEMP_START + 0.5 * (GATE_TEMP_END - GATE_TEMP_START) * (1.0 - math.cos(math.pi * progress))


def sparse_to_dense(x: spconv.SparseConvTensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert a spconv sparse tensor into a dense tensor and a boolean occupancy mask.

    Returns:
      - dense: [B, Z, Y, X, C]
      - mask : [B, Z, Y, X] (bool)
    """
    output_shape = x.spatial_shape
    batch_size = x.batch_size
    feature = x.features
    indices = x.indices
    channels = feature.shape[1]
    out_tensor = torch.zeros(batch_size, *output_shape, channels, device=feature.device, dtype=feature.dtype)
    mask = torch.zeros(batch_size, *output_shape, device=feature.device, dtype=torch.bool)
    out_tensor[indices[:, 0], indices[:, 1], indices[:, 2], indices[:, 3]] = feature
    mask[indices[:, 0], indices[:, 1], indices[:, 2], indices[:, 3]] = 1
    return out_tensor, mask


def apply_plane_module(dense: torch.Tensor, mask: torch.Tensor, module: torch.nn.Module):
    """
    Apply a 2D plane module over the (Z,Y) plane for each X slice.

    dense: [B, Z, Y, X, C]
    mask : [B, Z, Y, X] (bool)
    """
    B, Z, Y, X, C = dense.shape
    planes = dense.permute(0, 3, 1, 2, 4).reshape(-1, Z, Y, C)
    plane_mask = mask.permute(0, 3, 1, 2).reshape(-1, Z, Y)
    planes_out = module(planes, plane_mask)
    planes_out = planes_out.reshape(B, X, Z, Y, C).permute(0, 2, 3, 1, 4)
    return planes_out, mask


def downsample_dense_to(dense: torch.Tensor, mask: torch.Tensor, target_shape: tuple[int, int, int]):
    """
    Downsample dense features/mask to a target (Z,Y,X) using masked average pooling.

    dense: [B, Z, Y, X, C]
    mask : [B, Z, Y, X] (bool)
    """
    Z_t, Y_t, X_t = target_shape
    B, Z, Y, X, C = dense.shape
    if Z_t <= 0 or Y_t <= 0 or X_t <= 0:
        raise ValueError("target_shape must be positive")
    if Z < Z_t or Y < Y_t or X < X_t:
        raise ValueError(f"target {(Z_t, Y_t, X_t)} cannot exceed source {(Z, Y, X)}")
    stride = (max(1, Z // Z_t), max(1, Y // Y_t), max(1, X // X_t))
    if stride == (1, 1, 1):
        return dense, mask

    z_lim = stride[0] * Z_t
    y_lim = stride[1] * Y_t
    x_lim = stride[2] * X_t
    dense = dense[:, :z_lim, :y_lim, :x_lim, :]
    mask = mask[:, :z_lim, :y_lim, :x_lim]

    feat = dense.permute(0, 4, 1, 2, 3)
    mask_f = mask.unsqueeze(1).to(feat.dtype)
    volume = float(stride[0] * stride[1] * stride[2])

    feat_weighted = feat * mask_f
    sum_pool = F.avg_pool3d(feat_weighted, kernel_size=stride, stride=stride) * volume
    count = F.avg_pool3d(mask_f, kernel_size=stride, stride=stride) * volume
    mask_ds = (count > 0).squeeze(1)
    feat_ds = sum_pool / count.clamp_min(1.0)

    feat_ds = feat_ds.permute(0, 2, 3, 4, 1)
    return feat_ds, mask_ds


def dense_to_time_seq(dense: torch.Tensor, mask: torch.Tensor):
    """
    Convert dense [B,Z,Y,X,C] into time sequences along X:
      - seq: [B*Z*Y, X, C]
      - mask_seq: [B*Z*Y, X] (bool)
      - shape: (B, Z, Y, X) for inverse reshaping
    """
    B, Z, Y, X, C = dense.shape
    seq = dense.reshape(B * Z * Y, X, C)
    mask_seq = mask.reshape(B * Z * Y, X)
    return seq, mask_seq, (B, Z, Y, X)


def pool_planes_for_bias(dense: torch.Tensor, mask: torch.Tensor, projector: torch.nn.Module):
    """
    Pool along X to produce a per-(B,Z,Y) bias embedding, masked by occupancy.

    dense: [B, Z, Y, X, C]
    mask : [B, Z, Y, X] (bool)
    """
    if projector is None:
        return None
    mask_float = mask.to(dense.dtype)
    counts = mask_float.sum(dim=3, keepdim=True).clamp_min(1.0)
    summed = (dense * mask_float.unsqueeze(-1)).sum(dim=3, keepdim=True)
    pooled = summed / counts.unsqueeze(-1)
    pooled = pooled.squeeze(3)
    bias = projector(pooled)
    plane_mask = mask.any(dim=3).unsqueeze(-1).to(dtype=bias.dtype)
    bias = bias * plane_mask
    return bias


def _as_bool_mask_2d(mask: torch.Tensor) -> torch.Tensor:
    """
    Normalize a mask to [N, L] bool.

    Accepts:
      - [N, L] or
      - [N, L, 1]
    """
    if mask.dim() == 3 and mask.shape[-1] == 1:
        mask_2d = mask.squeeze(-1)
    elif mask.dim() == 2:
        mask_2d = mask
    else:
        raise ValueError(f"Unsupported mask shape {tuple(mask.shape)}")
    return mask_2d if mask_2d.dtype == torch.bool else mask_2d.to(dtype=torch.bool)


def expand_mask(mask: torch.Tensor | None) -> torch.Tensor | None:
    """
    Normalize a sequence mask for elementwise gating.

    Returns:
      - None
      - [N, L, 1] bool
    """
    if mask is None:
        return None
    if mask.dtype != torch.bool:
        mask = mask.to(dtype=torch.bool)
    if mask.dim() == 2:
        return mask.unsqueeze(-1)
    if mask.dim() == 3 and mask.shape[-1] == 1:
        return mask
    raise ValueError(f"Unsupported mask shape {tuple(mask.shape)} for adapter")


def apply_sequence_adapter(seq: torch.Tensor, mask: torch.Tensor | None, adapter: torch.nn.Module | None, res_scale: float = 0.5):
    if adapter is None:
        return seq
    update = adapter(seq)
    mask_exp = expand_mask(mask)
    if mask_exp is not None:
        update = update * mask_exp.to(update.dtype)
    out = seq + res_scale * update
    if mask_exp is not None:
        out = out * mask_exp.to(out.dtype)
    return out


def _tail_state_carry(
    module: LongWindowMamba,
    tail_seq: torch.Tensor,
    tail_bias: torch.Tensor | None,
) -> torch.Tensor:
    tail_dt = module.dt_proj(tail_seq)
    if tail_bias is not None:
        tail_dt = tail_dt + tail_bias
    return F.softplus(tail_dt).sum(dim=0)


def run_mamba_masked(
    seq: torch.Tensor,
    mask: torch.Tensor | None,
    module: LongWindowMamba,
    delta_bias: torch.Tensor | None = None,
):
    """Run one vectorized, mask-aware Mamba call without length bucketing.

    ``LongWindowMamba`` already applies the validity mask in its selective-scan
    path. A single padded batch therefore avoids the repeated compaction,
    grouping, and scatter operations used by ``run_mamba_compact``.
    """
    mask_bool = _as_bool_mask_2d(mask) if mask is not None else None
    return module(seq, mask_bool, delta_bias=delta_bias)


def run_mamba_compact(
    seq: torch.Tensor,
    mask: torch.Tensor | None,
    module: LongWindowMamba,
    delta_bias: torch.Tensor | None = None,
):
    """
    Run LongWindowMamba with optional sequence compaction.

    When `mask` has invalid tail steps, we trim each sequence to its last valid
    index, bucket by trimmed length, and run the module on compact batches to
    reduce unnecessary compute. The results are scattered back to [N, L, C].

    seq:  [N, L, C]
    mask: [N, L] or [N, L, 1] (bool-like)
    """
    if mask is None:
        return module(seq, None, delta_bias=delta_bias)

    mask_bool = _as_bool_mask_2d(mask)
    if mask_bool.all().item():
        return module(seq, mask_bool, delta_bias=delta_bias)

    N, L, _ = seq.shape
    if delta_bias is not None and delta_bias.shape != seq.shape:
        raise ValueError(
            f"delta_bias shape {tuple(delta_bias.shape)} must match seq shape {tuple(seq.shape)} for compaction"
        )

    trimmed: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]] = {}
    buckets: dict[int, list[int]] = {}
    for n in range(N):
        valid = mask_bool[n]
        if not valid.any().item():
            continue
        last_idx = torch.nonzero(valid, as_tuple=False)[-1, 0].item()
        length = last_idx + 1
        seq_trim = seq[n, :length]
        mask_trim = valid[:length]
        bias_trim = delta_bias[n, :length] if delta_bias is not None else None
        if length < L:
            tail_seq = seq[n, length:]
            tail_bias = delta_bias[n, length:] if delta_bias is not None else None
            tail_carry = _tail_state_carry(module, tail_seq, tail_bias)
        else:
            tail_carry = seq.new_zeros(seq.shape[2])
        trimmed[n] = (seq_trim, mask_trim, bias_trim, tail_carry)
        buckets.setdefault(length, []).append(n)

    if not buckets:
        return seq.new_zeros(seq.shape)

    values_list = []
    batch_indices = []
    time_indices = []

    for length, idx_list in buckets.items():
        if length <= 0:
            continue
        seq_batch = torch.stack([trimmed[i][0] for i in idx_list], dim=0)
        mask_batch = torch.stack([trimmed[i][1] for i in idx_list], dim=0)
        if delta_bias is not None:
            bias_elems = [trimmed[i][2] for i in idx_list]
            if bias_elems and bias_elems[0] is not None:
                bias_batch = torch.stack(bias_elems, dim=0)
            else:
                bias_batch = None
        else:
            bias_batch = None
        carry_batch = torch.stack([trimmed[i][3] for i in idx_list], dim=0)
        out_batch = module(
            seq_batch,
            mask_batch,
            delta_bias=bias_batch,
            initial_state_carry=carry_batch,
        )
        for offset, n in enumerate(idx_list):
            seg_out = out_batch[offset]
            if seg_out is None:
                continue
            values_list.append(seg_out)
            batch_indices.append(torch.full((length,), n, device=seq.device, dtype=torch.long))
            time_indices.append(torch.arange(length, device=seq.device, dtype=torch.long))

    if not values_list:
        return seq.new_zeros(seq.shape)

    values = torch.cat(values_list, dim=0)
    batch_idx = torch.cat(batch_indices, dim=0)
    time_idx = torch.cat(time_indices, dim=0)

    out = torch.zeros_like(seq)
    out = out.index_put((batch_idx, time_idx), values, accumulate=True)
    out = out * mask_bool.unsqueeze(-1).to(out.dtype)
    return out


def time_seq_to_sparse(seq: torch.Tensor, indices: torch.Tensor, shape: tuple[int, int, int, int]):
    """
    Convert seq [B*Z*Y, X, C] back into sparse features by indexing with (b,z,y,x).

    shape: (B, Z, Y, X) from `dense_to_time_seq`.
    """
    B, Z, Y, X = shape
    dense = seq.reshape(B, Z, Y, X, -1)
    return dense[indices[:, 0], indices[:, 1], indices[:, 2], indices[:, 3]]

