"""Utility helpers for reporting model parameter counts and FLOPs.

This module provides a lightweight profiler that can be used from training
and evaluation scripts to quickly inspect the complexity of a PyTorch model.
It is intentionally dependency-free so that it can operate in restricted
execution environments.
"""

from __future__ import annotations

import contextlib
import importlib
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple, Union

import torch
from torch import nn

__all__ = [
    "ModelProfile",
    "profile_model",
    "count_parameters",
    "count_parameters_from_state",
    "format_value",
]


@dataclass
class ModelProfile:
    """Container for the collected profiling statistics."""

    total_parameters: int
    trainable_parameters: int
    flops: int

    def to_dict(self) -> Dict[str, int]:
        """Return the profile as a plain dictionary."""

        return {
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "flops": self.flops,
        }

    def format_human_readable(self) -> str:
        """Return a string with formatted statistics."""

        return (
            f"Parameters: {format_value(self.total_parameters)}"
            f" (trainable: {format_value(self.trainable_parameters)})\n"
            f"FLOPs: {format_value(self.flops)}"
        )


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return the total and trainable parameter counts for ``model``."""

    total = 0
    trainable = 0
    for param in model.parameters():
        numel = param.numel()
        total += numel
        if param.requires_grad:
            trainable += numel
    return total, trainable


def count_parameters_from_state(state) -> Tuple[int, int]:
    """Return the parameter counts represented by a checkpoint ``state``.

    Parameters
    ----------
    state:
        Object returned by :func:`torch.load`. This can either be a raw state
        dictionary mapping parameter names to tensors or a nested container that
        ultimately holds tensors. Nested structures are traversed recursively so
        that checkpoints following the ``{"state_dict": ...}`` convention are
        handled transparently.

    Notes
    -----
    PyTorch checkpoints do not preserve the ``requires_grad`` flag. For this
    reason, the function assumes that every encountered tensor corresponds to a
    trainable parameter. The returned ``trainable`` count therefore matches the
    total number of stored elements.
    """

    def _iter_tensors(obj):
        if isinstance(obj, torch.Tensor):
            yield obj
            return
        if isinstance(obj, nn.Parameter):
            yield obj.data
            return
        if isinstance(obj, dict):
            for value in obj.values():
                yield from _iter_tensors(value)
            return
        if isinstance(obj, (list, tuple)):
            for value in obj:
                yield from _iter_tensors(value)

    total = 0
    for tensor in _iter_tensors(state):
        total += tensor.numel()

    return total, total


def _resolve_inputs(inputs: Union[torch.Tensor, Iterable[torch.Tensor]]) -> Tuple[torch.Tensor, ...]:
    if isinstance(inputs, torch.Tensor):
        return (inputs,)
    return tuple(inputs)


def _move_to_device(obj: object, device: torch.device) -> object:
    """Move ``obj`` to ``device`` when possible.

    ``SparseConvTensor`` instances from ``spconv`` expose a ``.to`` method but
    accept the target device either as a positional argument or as ``device=``
    keyword. This helper attempts both forms while gracefully falling back to
    the original object when no transfer is required or supported.
    """

    target = device if isinstance(device, torch.device) else torch.device(device)

    if isinstance(obj, torch.Tensor):
        return obj.to(target)

    move = getattr(obj, "to", None)
    if callable(move):
        # First try the keyword variant commonly implemented by PyTorch
        try:
            return move(device=target)
        except (TypeError, RuntimeError):
            pass
        # Fall back to positional invocation for custom tensor wrappers
        try:
            return move(target)
        except (TypeError, RuntimeError):
            pass
    return obj


def _estimate_flops_with_fvcore(model: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> int:
    fvcore_spec = importlib.util.find_spec("fvcore.nn")
    if fvcore_spec is None:
        raise RuntimeError(
            "FLOP estimation requires either fvcore or the supported operators in this"
            " module. Install fvcore via `pip install fvcore` for a more complete"
            " operator coverage."
        )
    fvcore_nn = importlib.import_module("fvcore.nn")
    flop_count_analysis = getattr(fvcore_nn, "FlopCountAnalysis")
    with torch.no_grad():
        analysis = flop_count_analysis(model, inputs)
        return int(analysis.total())


def _estimate_flops_with_hooks(model: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> int:
    flops = 0
    handles = []

    def _first_tensor(obj: Union[torch.Tensor, Tuple[torch.Tensor, ...]]) -> torch.Tensor:
        if isinstance(obj, (tuple, list)):
            return obj[0]
        return obj

    def conv_hook(module: nn.Module, args: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal flops
        output_tensor = _first_tensor(output)
        batch_size = output_tensor.shape[0]
        kernel_ops = module.kernel_size[0]
        for k in module.kernel_size[1:]:
            kernel_ops *= k
        out_elements = output_tensor[0].numel()
        groups = module.groups
        cin = module.in_channels // groups
        flops += 2 * batch_size * out_elements * cin * kernel_ops

    def linear_hook(module: nn.Module, args: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal flops
        input_tensor = _first_tensor(args)
        batch = input_tensor.shape[0]
        flops += 2 * batch * module.in_features * module.out_features

    def batchnorm_hook(module: nn.Module, args: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal flops
        output_tensor = _first_tensor(output)
        batch = output_tensor.shape[0]
        flops += batch * output_tensor[0].numel() * 2

    def activation_hook(module: nn.Module, args: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal flops
        output_tensor = _first_tensor(output)
        batch = output_tensor.shape[0]
        flops += batch * output_tensor[0].numel()

    supported = {
        nn.Conv1d: conv_hook,
        nn.Conv2d: conv_hook,
        nn.Conv3d: conv_hook,
        nn.Linear: linear_hook,
        nn.BatchNorm1d: batchnorm_hook,
        nn.BatchNorm2d: batchnorm_hook,
        nn.BatchNorm3d: batchnorm_hook,
        nn.ReLU: activation_hook,
        nn.LeakyReLU: activation_hook,
        nn.SiLU: activation_hook,
        nn.GELU: activation_hook,
    }

    # Optional: approximate FLOPs for spconv sparse convolutions when spconv is installed.
    # Note: This is a rough upper-bound style estimate (assumes full kernel volume
    # participation for each active output site). It is *not* an exact flop count.
    spconv_types = ()
    try:  # pragma: no cover - spconv may be unavailable in some environments
        import spconv.pytorch as spconv  # type: ignore

        spconv_types = (
            getattr(spconv, "SubMConv3d", ()),
            getattr(spconv, "SparseConv3d", ()),
            getattr(spconv, "SparseInverseConv3d", ()),
        )
    except Exception:
        spconv_types = ()

    def _sparse_conv_out_features(output_obj) -> torch.Tensor | None:
        feats = getattr(output_obj, "features", None)
        if isinstance(feats, torch.Tensor):
            return feats
        return None

    def spconv_hook(module: nn.Module, args: Tuple[torch.Tensor, ...], output) -> None:
        nonlocal flops
        out_feats = _sparse_conv_out_features(output)
        if out_feats is None or out_feats.numel() == 0:
            return

        # out_feats: [N_out, C_out]
        n_out = int(out_feats.shape[0])
        c_out = int(out_feats.shape[1]) if out_feats.dim() >= 2 else 1

        k = getattr(module, "kernel_size", 1)
        if isinstance(k, int):
            kx = ky = kz = int(k)
        else:
            kk = list(k)
            # spconv uses (kz, ky, kx) in many places; for FLOPs we only need volume.
            while len(kk) < 3:
                kk.append(1)
            kz, ky, kx = (int(kk[0]), int(kk[1]), int(kk[2]))
        kernel_ops = kx * ky * kz

        groups = int(getattr(module, "groups", 1)) or 1
        cin = int(getattr(module, "in_channels", 0)) // groups

        # Multiply-adds per output channel per active output site.
        # FLOPs ~ 2 * N_out * C_out * Cin * K
        flops += 2 * n_out * c_out * cin * kernel_ops

    for module in model.modules():
        for module_type, hook in supported.items():
            if isinstance(module, module_type):
                handles.append(module.register_forward_hook(hook))
                break
        else:
            if spconv_types and isinstance(module, spconv_types):
                handles.append(module.register_forward_hook(spconv_hook))

    with torch.no_grad():
        model(*inputs)

    for handle in handles:
        handle.remove()

    return flops


def profile_model(
    model: nn.Module,
    inputs: Union[torch.Tensor, Iterable[torch.Tensor]],
    use_fvcore: bool = True,
) -> ModelProfile:
    """Profile ``model`` and return the collected statistics.

    Parameters
    ----------
    model:
        The model instance that should be profiled.
    inputs:
        Example input tensor(s) that match the expected arguments of ``model``.
    use_fvcore:
        If ``True`` (default), attempt to use fvcore's ``FlopCountAnalysis`` for
        FLOP estimation when available. When ``False`` or fvcore is not installed,
        a lightweight built-in estimator is used instead. The built-in estimator
        currently supports common layers such as convolutions and linear
        projections.
    """

    model_device = next(model.parameters()).device
    resolved_inputs = tuple(
        _move_to_device(t, model_device) for t in _resolve_inputs(inputs)
    )

    was_training = model.training
    model.eval()

    total_params, trainable_params = count_parameters(model)

    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        if use_fvcore:
            with contextlib.suppress(RuntimeError):
                flops = _estimate_flops_with_fvcore(model, resolved_inputs)
                model.train(was_training)
                return ModelProfile(total_params, trainable_params, flops)

        flops = _estimate_flops_with_hooks(model, resolved_inputs)

    model.train(was_training)
    return ModelProfile(total_params, trainable_params, flops)


def format_value(value: int) -> str:
    """Format large integers into a human readable representation."""

    units = ["", "K", "M", "B", "T"]
    unit_index = 0
    float_value = float(value)
    while float_value >= 1000.0 and unit_index < len(units) - 1:
        float_value /= 1000.0
        unit_index += 1
    if unit_index == 0:
        return str(int(float_value))
    return f"{float_value:.2f}{units[unit_index]}"
