"""
Utils for measuring model size & speed (EV-UAV).

放在 utils/model_profile.py 下使用，可以方便地统计：
  - 参数量（可训练 / 总参数）
  - FLOPs（需要安装 fvcore，否则跳过）
  - 推理时间（平均每次 forward 的 runtime）

主要面向 evspsegnet，但也可以用于其它 PyTorch 模型。
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple, Union

import torch
from torch import nn

try:
    # 可选依赖：用于 FLOPs 统计
    from fvcore.nn import FlopCountAnalysis  # type: ignore
except Exception:  # noqa: BLE001
    FlopCountAnalysis = None


def _to_device(x: Any, device: Union[str, torch.device]) -> Any:
    """
    递归地把输入移动到指定 device 上。
    支持 Tensor / SparseConvTensor / dict / list / tuple 等常见结构。
    """
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(device, torch.device):
        dev = device
    else:
        dev = torch.device(device)

    if isinstance(x, (list, tuple)):
        return type(x)(_to_device(v, dev) for v in x)
    if isinstance(x, dict):
        return {k: _to_device(v, dev) for k, v in x.items()}

    # 对于有 .to(...) 方法的自定义类型（如 SparseConvTensor）
    if hasattr(x, "to"):
        try:
            return x.to(dev)
        except Exception:
            return x
    return x


def _forward(model: nn.Module, example_inputs: Any) -> Any:
    """
    用和你平时一样的方式调用模型：
      - example_inputs 是 tuple 时：model(*example_inputs)
      - 否则：model(example_inputs)
    """
    if isinstance(example_inputs, tuple):
        return model(*example_inputs)
    return model(example_inputs)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """
    统计参数量。

    Args:
        model: 要统计的模型
        trainable_only: True 只统计 requires_grad 的参数

    Returns:
        参数总数（int）
    """
    if trainable_only:
        params = (p for p in model.parameters() if p.requires_grad)
    else:
        params = model.parameters()
    return sum(p.numel() for p in params)


def human_readable(num: float, suffix: str = "") -> str:
    """
    把数字格式化成易读形式：
        123456789 -> 123.46M
    """
    for unit in ["", "K", "M", "G", "T"]:
        if abs(num) < 1000.0:
            return f"{num:3.2f}{unit}{suffix}"
        num /= 1000.0
    return f"{num:.2f}P{suffix}"


def compute_flops(model: nn.Module, example_inputs: Any) -> int:
    """
    使用 fvcore 估算 FLOPs。

    注意：
      - 只对 fvcore 支持的算子进行统计，spconv / 自定义 CUDA op
        可能会被当作 0 FLOPs。因此结果是“下界”，主要用于对比不同模型。
      - 需要先 `pip install fvcore`。

    Args:
        model: 要统计的模型
        example_inputs: 一次前向用到的输入（和你平时传给 model 的保持一致）

    Returns:
        FLOPs 总数（int）

    Raises:
        RuntimeError: 当 fvcore 未安装时
    """
    if FlopCountAnalysis is None:
        raise RuntimeError(
            "fvcore 未安装，无法统计 FLOPs。"
            " 请先运行：pip install fvcore"
        )

    model.eval()
    with torch.no_grad():
        # FlopCountAnalysis 接收一个“输入 args”的 tuple
        if isinstance(example_inputs, tuple):
            inputs = example_inputs
        else:
            inputs = (example_inputs,)

        flops = FlopCountAnalysis(model, inputs)
        total = flops.total()
    return int(total)


def measure_runtime(
    model: nn.Module,
    example_inputs: Any,
    device: Union[str, torch.device] = "cuda",
    warmup: int = 10,
    iters: int = 50,
    amp: bool = False,
) -> float:
    """
    估计模型前向推理时间（平均每次 forward 的 runtime，单位 ms）。

    Args:
        model: 要测试的模型
        example_inputs: 单个 batch 的输入（和正常训练 / 测试时一致）
        device: 设备字符串，比如 "cuda" / "cuda:0" / "cpu"
        warmup: 预热轮数（不计入统计）
        iters: 实际计时轮数
        amp: 是否在 autocast 半精度下测试

    Returns:
        每次 forward 的平均用时（毫秒）
    """
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    x = _to_device(example_inputs, dev)

    # 关闭梯度
    for p in model.parameters():
        p.requires_grad_(False)

    # 预热（特别是 CUDA，避免第一次 forward 很慢）
    with torch.no_grad():
        for _ in range(max(warmup, 1)):
            if amp and dev.type == "cuda":
                with torch.cuda.amp.autocast():
                    _ = _forward(model, x)
            else:
                _ = _forward(model, x)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    # 正式计时
    start = time.time()
    with torch.no_grad():
        for _ in range(max(iters, 1)):
            if amp and dev.type == "cuda":
                with torch.cuda.amp.autocast():
                    _ = _forward(model, x)
            else:
                _ = _forward(model, x)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.time() - start
    avg_ms = elapsed / max(iters, 1) * 1000.0
    return float(avg_ms)


def profile_model(
    model: nn.Module,
    example_inputs: Any,
    device: Union[str, torch.device] = "cuda",
    warmup: int = 10,
    iters: int = 50,
    amp: bool = False,
    with_flops: bool = True,
) -> Dict[str, Any]:
    """
    一次性给出参数量、FLOPs 和 runtime 的综合统计。

    返回字典示例：
    {
        "params_trainable": 3.21e7,
        "params_all": 3.21e7,
        "params_trainable_hr": "32.10M",
        "params_all_hr": "32.10M",
        "flops": 1.23e11,
        "flops_hr": "123.00G",
        "runtime_ms": 15.3
    }
    """
    stats: Dict[str, Any] = {}

    # 参数量
    p_train = count_parameters(model, trainable_only=True)
    p_all = count_parameters(model, trainable_only=False)
    stats["params_trainable"] = p_train
    stats["params_all"] = p_all
    stats["params_trainable_hr"] = human_readable(float(p_train), " params")
    stats["params_all_hr"] = human_readable(float(p_all), " params")

    # FLOPs（如果要求且 fvcore 可用）
    if with_flops:
        try:
            flops = compute_flops(model, example_inputs)
            stats["flops"] = flops
            stats["flops_hr"] = human_readable(float(flops), " FLOPs")
        except Exception as e:  # noqa: BLE001
            stats["flops"] = None
            stats["flops_hr"] = f"<unavailable: {e}>"

    # runtime
    runtime_ms = measure_runtime(
        model=model,
        example_inputs=example_inputs,
        device=device,
        warmup=warmup,
        iters=iters,
        amp=amp,
    )
    stats["runtime_ms"] = runtime_ms

    return stats


if __name__ == "__main__":
    """
    简单示例（以 EV-UAV 的 evspsegnet 为例）：

    用法：
        python -m utils.model_profile

    要求：
      - configs.configs.cfg 已正确指向数据路径
      - EvUAV 数据集可以正常加载一条样本
    """
    from configs.configs import cfg
    from model.evspsegnet import evspsegnet
    from dataset.ev_uav import EvUAV
    from dataset.basedataset import BaseDataLoader
    from torch.utils.data import DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 构建模型
    net = evspsegnet(cfg).to(device)

    # 取一个 batch 作为示例输入（和 train.py 保持一致）
    ds = EvUAV(cfg, mode="train")
    dl = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=BaseDataLoader.custom_collate,
    )
    sample_batch = next(iter(dl))
    example_x = sample_batch["voxel_ev"]  # train.py 中就是把这个丢进 net

    results = profile_model(
        net,
        example_inputs=example_x,
        device=device,
        warmup=5,
        iters=20,
        amp=False,
        with_flops=True,
    )

    print("=== Model Profile (evspsegnet) ===")
    for k, v in results.items():
        print(f"{k:>20}: {v}")
