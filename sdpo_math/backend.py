"""Device-specific setup for a single native FSDP1 worker per local device."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist


class Backend:
    def __init__(self, name, deterministic):
        self.name = name
        rank = int(os.environ["LOCAL_RANK"])
        if name == "npu":
            if deterministic:
                os.environ["HCCL_DETERMINISTIC"] = "true"
                os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"
            import torch_npu  # registers the device and HCCL

            self.api = torch_npu.npu
            self.api.set_device(rank)
            self.api.set_compile_mode(jit_compile=False)
            if deterministic:
                self.api.set_deterministic_level(1)
            self.collective = "hccl"
            self.dtype = torch.float16
            self.dtype_name = "float16"
        elif name == "cuda":
            if deterministic:
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA PyTorch and at least one visible NVIDIA device are required")
            self.api = torch.cuda
            self.api.set_device(rank)
            if not self.api.is_bf16_supported():
                raise RuntimeError("The CUDA recipe requires BF16 support")
            if deterministic:
                torch.use_deterministic_algorithms(True)
            self.collective = "nccl"
            self.dtype = torch.bfloat16
            self.dtype_name = "bfloat16"
        else:
            raise ValueError(f"Unsupported backend: {name}")
        self.device = torch.device(name, rank)

    def init_distributed(self, minutes=75):
        # The pinned verl uses this composite group for both CPU and device tensors.
        dist.init_process_group(backend=f"cpu:gloo,{self.name}:{self.collective}",
                                timeout=timedelta(minutes=minutes))

    def synchronize(self):
        self.api.synchronize()

    def empty_cache(self):
        self.api.empty_cache()

    def peak_memory(self):
        return {"allocated": self.api.max_memory_allocated(), "reserved": self.api.max_memory_reserved()}

    def seed(self, seed):
        self.api.manual_seed(seed)

    def autocast(self):
        return torch.autocast(self.name, dtype=self.dtype)

    def configure_actor(self, worker):
        if self.name == "npu":
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
            from .cpu_adam import install_cpu_adam
            from .projection import install_actor_projection

            worker.actor.scaler = ShardedGradScaler(device=self.name, init_scale=1024.0, growth_interval=400)
            install_cpu_adam(worker.actor_optimizer)
            install_actor_projection(worker.actor, self)


def accelerator_rng():
    if torch.cuda.is_initialized():
        return {"cuda": torch.cuda.get_rng_state()}
    if hasattr(torch, "npu") and torch.npu.is_initialized():
        return {"npu": torch.npu.get_rng_state()}
    return {}
