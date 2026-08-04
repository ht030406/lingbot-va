# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
import torch.distributed as dist


def resolve_device_type(device_type="auto"):
    if device_type == "auto":
        try:
            import torch_npu  # noqa: F401

            if torch.npu.is_available():
                return "npu"
        except (ImportError, RuntimeError):
            pass
        if torch.cuda.is_available():
            return "cuda"
        raise RuntimeError("Neither an Ascend NPU nor a CUDA GPU is available")
    if device_type == "npu":
        try:
            import torch_npu  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("device_type='npu' requires torch_npu") from exc
        if not torch.npu.is_available():
            raise RuntimeError("device_type='npu' was requested but no NPU is available")
    elif device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device_type='cuda' was requested but CUDA is unavailable")
    elif device_type not in ("npu", "cuda"):
        raise ValueError(f"Unsupported device type: {device_type}")
    return device_type


def accelerator_device(device_type, local_rank):
    return torch.device(f"{device_type}:{local_rank}")


def synchronize(device_type):
    getattr(torch, device_type).synchronize()


def empty_cache(device_type):
    getattr(torch, device_type).empty_cache()


def _configure_model(model, shard_fn, param_dtype, device, eval_mode=True):
    """
    TODO
    """
    if eval_mode:
        model.eval().requires_grad_(False)
    if dist.is_initialized():
        dist.barrier()

    if dist.is_initialized():
        model = shard_fn(model)
    else:
        model.to(param_dtype)
        model.to(device)

    return model


def init_distributed(world_size, local_rank, rank, device_type="cuda"):
    accelerator = getattr(torch, device_type)
    accelerator.set_device(local_rank)
    backend = "hccl" if device_type == "npu" else "nccl"
    dist.init_process_group(backend=backend,
                            init_method="env://",
                            rank=rank,
                            world_size=world_size)

def dist_mean(local_tensor):
    if dist.is_initialized():
        dist.all_reduce(local_tensor, op=dist.ReduceOp.SUM)
        local_tensor /= dist.get_world_size()
    return local_tensor

def dist_max(local_tensor):
    if dist.is_initialized():
        dist.all_reduce(local_tensor, op=dist.ReduceOp.MAX)
    return local_tensor
