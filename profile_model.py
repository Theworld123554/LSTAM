#!/usr/bin/env python3
"""Profile a model's parameter count, FLOPs (best-effort), and runtime.

This helper mirrors the control flow of :mod:`test.py`/`:mod:`test_nerdd.py` but replaces the
full evaluation loop with a single forward pass that is measured through
:func:`utils.model_stats.profile_model`. It additionally loads the evaluation
checkpoint referenced in the config (``TEST.model_path``) and times multiple
forward passes to report an average runtime.

It supports two input sources:

1. ``--use-dataset`` pulls the first batch from :class:`dataset.ev_uav.EvUAV`
   (requires the dataset to be present and CUDA-enabled sparse voxelization).
2. The default branch synthesises a sparse tensor so that rough statistics
   remain accessible even without the dataset download.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from typing import Iterable, Sequence, Tuple

import torch

from utils.model_stats import count_parameters_from_state, profile_model

try:  # Prefer the dataset definition to avoid duplicate constants.
    from dataset.basedataset import SPARSE_VOXEL_SHAPE as DEFAULT_SPATIAL_SHAPE
except Exception:  # pragma: no cover - fallback when dataset deps are unavailable
    DEFAULT_SPATIAL_SHAPE = (11 * 32, 9 * 32, 256 * 32)

DEFAULT_CONFIG = "configs/evuav.yaml"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile EV-SPSEGNet.")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to the YAML config used to build the network.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device string understood by torch.device (default: cuda if available, otherwise cpu).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for the synthetic input when the dataset is unavailable.",
    )
    parser.add_argument(
        "--voxels-per-batch",
        type=int,
        default=120_000,
        help="Approximate number of active voxels per batch for the synthetic input.",
    )
    parser.add_argument(
        "--spatial-shape",
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        default=DEFAULT_SPATIAL_SHAPE,
        help="Sparse grid dimensions used when creating the dummy sparse tensor.",
    )
    parser.add_argument(
        "--use-dataset",
        action="store_true",
        help="Load the first batch from the EvUAV dataset instead of creating a synthetic sample.",
    )
    parser.add_argument(
        "--use-fvcore",
        dest="use_fvcore",
        action="store_true",
        help="Attempt FLOP estimation with fvcore when available (default).",
    )
    parser.add_argument(
        "--no-fvcore",
        dest="use_fvcore",
        action="store_false",
        help="Disable fvcore integration and rely solely on the built-in estimator.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Directly profile the parameter count of a checkpoint (.pth) file and exit.",
    )
    parser.add_argument(
        "--no-weights",
        action="store_true",
        help="Skip loading `model_path` from the config (useful when the checkpoint is missing/mismatched).",
    )
    parser.set_defaults(use_fvcore=True)
    return parser.parse_args()


def _load_cfg(config_path: str):
    """Load the global cfg object using the repo's configuration parser."""

    module_name = "configs.configs"
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0]]
        if config_path:
            sys.argv += ["--config", config_path]
        if module_name in sys.modules:
            del sys.modules[module_name]
        module = importlib.import_module(module_name)
    finally:
        sys.argv = original_argv
    return module.cfg


def _build_model(cfg, device: torch.device):
    """Build model from ``cfg.model_name`` (fallback: LSTAM)."""

    name = str(getattr(cfg, "model_name", "LSTAM")).lower()

    if name in {"evspsegnet", "ev-spsegnet", "ev_spsegnet"}:
        from model.evspsegnet import evspsegnet as _Model
    else:
        # Default to the repo's main model used by evuav.yaml/nerdd.yaml.
        from model.lstam.unet import LSTAM as _Model

    model = _Model(cfg)
    model.to(device)
    model.eval()
    return model


def _resolve_model_weights(cfg) -> str | None:
    """Return the model checkpoint path from the loaded configuration."""

    model_path = getattr(cfg, "model_path", None)
    if not model_path:
        return None
    if os.path.isabs(model_path):
        return model_path
    # Interpret relative paths with respect to the repository root
    repo_root = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(repo_root, model_path))


def _load_model_weights(model: torch.nn.Module, cfg, device: torch.device) -> None:
    """Load the checkpoint specified in the config into ``model`` when available."""

    checkpoint_path = _resolve_model_weights(cfg)
    if not checkpoint_path:
        print("[warn] No `model_path` entry found in config; skipping weight loading.")
        return

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint referenced by config could not be found: {checkpoint_path}"
        )

    state = torch.load(checkpoint_path, map_location=device)
    try:
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {checkpoint_path}")
    except RuntimeError as exc:
        # Mismatched checkpoints are common when switching configs/models.
        incompatible = model.load_state_dict(state, strict=False)
        missing = getattr(incompatible, "missing_keys", [])
        unexpected = getattr(incompatible, "unexpected_keys", [])
        print(f"[warn] Checkpoint did not match model strictly: {checkpoint_path}")
        print(f"[warn]   missing keys   : {len(missing)}")
        print(f"[warn]   unexpected keys: {len(unexpected)}")
        print(f"[warn]   original error : {exc}")


def _move_to_device(obj, device: torch.device):
    if isinstance(obj, (tuple, list)):
        return tuple(_move_to_device(o, device) for o in obj)
    move = getattr(obj, "to", None)
    if callable(move):
        try:
            return move(device=device)
        except TypeError:
            return move(device)
    return obj


def _measure_runtime(
    model: torch.nn.Module,
    sample,
    device: torch.device,
    warmup_iters: int = 5,
    measure_iters: int = 20,
) -> Tuple[float, float]:
    """Return the average and standard deviation runtime in milliseconds."""

    inputs = _move_to_device(sample, device)
    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)

    # Warm-up forward passes to stabilise GPU clocks / caches.
    with torch.no_grad():
        for _ in range(max(warmup_iters, 0)):
            model(*inputs)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    timings = []
    with torch.no_grad():
        for _ in range(max(measure_iters, 1)):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            model(*inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            end = time.perf_counter()
            timings.append((end - start) * 1000.0)

    avg = sum(timings) / len(timings)
    if len(timings) == 1:
        return avg, 0.0

    mean = avg
    variance = sum((t - mean) ** 2 for t in timings) / (len(timings) - 1)
    std = variance ** 0.5
    return mean, std


def _load_dataset_sample(cfg, batch_size: int, device: torch.device):
    from dataset.ev_uav import EvUAV

    dataset = EvUAV(cfg, mode="test")
    if len(dataset) == 0:
        raise RuntimeError("EvUAV dataset is empty; cannot construct a profiling batch.")

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=dataset.custom_collate,
    )

    batch = next(iter(loader))
    voxel = batch["voxel_ev"]
    move = getattr(voxel, "to", None)
    if callable(move):
        try:
            voxel = move(device=device)
        except TypeError:
            voxel = move(device)
    return voxel


def _profile_checkpoint_only(checkpoint_path: str) -> None:
    """Report the parameter count directly from a serialized checkpoint."""

    checkpoint_path = os.path.expanduser(checkpoint_path)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu")
    total_params, trainable_params = count_parameters_from_state(state)

    if total_params == 0:
        raise ValueError(
            "No tensors were found in the checkpoint. Ensure that the file stores a state dict."
        )

    print(f"Checkpoint       : {checkpoint_path}")
    print(f"Total parameters : {total_params:,}")
    print(f"Trainable (assumed): {trainable_params:,}")
    print(
        "\n[info] Parameter counts derived from checkpoint tensors. PyTorch checkpoints"
        " do not retain `requires_grad`, so all stored tensors are treated as trainable."
    )


def _synthetic_sparse_input(
    cfg,
    batch_size: int,
    voxels_per_batch: int,
    spatial_shape: Sequence[int],
    device: torch.device,
):
    import spconv.pytorch as spconv

    spatial_shape = tuple(int(dim) for dim in spatial_shape)
    channels = int(getattr(cfg, "input_channel", 4))

    coords = []
    feat_chunks = []
    for batch_idx in range(batch_size):
        zyx = torch.stack(
            [
                torch.randint(0, spatial_shape[0], (voxels_per_batch,), device=device, dtype=torch.int32),
                torch.randint(0, spatial_shape[1], (voxels_per_batch,), device=device, dtype=torch.int32),
                torch.randint(0, spatial_shape[2], (voxels_per_batch,), device=device, dtype=torch.int32),
            ],
            dim=1,
        )
        batch_col = torch.full((voxels_per_batch, 1), batch_idx, device=device, dtype=torch.int32)
        coords.append(torch.cat([batch_col, zyx], dim=1))
        feat_chunks.append(torch.randn(voxels_per_batch, channels, device=device))

    all_coords = torch.cat(coords, dim=0)
    all_feats = torch.cat(feat_chunks, dim=0)
    return spconv.SparseConvTensor(all_feats, all_coords, spatial_shape, batch_size)


def main() -> None:
    args = _parse_args()

    if args.checkpoint:
        _profile_checkpoint_only(args.checkpoint)
        return

    desired_device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(desired_device)

    cfg = _load_cfg(args.config)
    model = _build_model(cfg, device)
    if args.no_weights:
        print("[info] Skipping weight loading (--no-weights).")
    else:
        _load_model_weights(model, cfg, device)

    if args.use_dataset:
        try:
            sample = _load_dataset_sample(cfg, args.batch_size, device)
            sample_desc = "EvUAV dataset batch"
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[warn] Failed to load dataset sample ({exc}); falling back to synthetic input.")
            sample = _synthetic_sparse_input(
                cfg, args.batch_size, args.voxels_per_batch, args.spatial_shape, device
            )
            sample_desc = "synthetic sparse tensor"
    else:
        sample = _synthetic_sparse_input(
            cfg, args.batch_size, args.voxels_per_batch, args.spatial_shape, device
        )
        sample_desc = "synthetic sparse tensor"

    profile = profile_model(model, (sample,), use_fvcore=args.use_fvcore)
    avg_ms, std_ms = _measure_runtime(model, sample, device)

    print(f"Input source    : {sample_desc}")
    print(f"Config          : {args.config}")
    print(f"Device          : {device}")
    print("\nRaw statistics:")
    print(f"  Total parameters    : {profile.total_parameters:,}")
    print(f"  Trainable parameters: {profile.trainable_parameters:,}")
    print(f"  FLOPs               : {profile.flops:,}")
    print(f"  Runtime             : {avg_ms:.3f} ms +/- {std_ms:.3f} ms")

    print("\nFormatted:")
    print(profile.format_human_readable())

    if profile.flops == 0 and args.use_fvcore:
        print(
            "\n[hint] FLOP count is zero. Install fvcore or ensure the built-in hooks cover"
            " your operators."
        )


if __name__ == "__main__":
    main()

