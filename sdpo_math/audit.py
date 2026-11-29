"""Audit utilities adapted from the distributed SDPO experiment receipts."""
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.distributed as dist

from .backend import accelerator_rng

def stable_fingerprint(value: Any) -> str:
    """Hash structure and semantic values, including DTensor/ShardedTensor locals.

    Device addresses and placements' device strings are deliberately excluded;
    dtype, shape, sharding dimensions, offsets, and exact bytes are included.
    """
    digest = hashlib.sha256()

    def token(value: Any) -> None:
        digest.update(str(value).encode("utf-8") + b"\0")

    def visit(value: Any) -> None:
        # Test distributed tensor types before Tensor: DTensor is a subclass.
        if hasattr(value, "local_shards") and callable(value.local_shards):
            token("ShardedTensor")
            token(tuple(value.size()))
            token(str(value.dtype))
            shards = sorted(value.local_shards(), key=lambda s: tuple(s.metadata.shard_offsets))
            for shard in shards:
                token(tuple(shard.metadata.shard_offsets))
                token(tuple(shard.metadata.shard_sizes))
                visit(shard.tensor)
        elif hasattr(value, "to_local") and hasattr(value, "placements"):
            token("DTensor")
            token(tuple(value.shape))
            token(tuple(str(p) for p in value.placements))
            token(tuple(value.device_mesh.mesh.shape))
            visit(value.to_local())
        elif torch.is_tensor(value):
            tensor = value.detach().contiguous().cpu()
            token("Tensor")
            token(str(tensor.dtype))
            token(tuple(tensor.shape))
            digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            token("ndarray")
            token(array.dtype.str)
            token(tuple(array.shape))
            digest.update(memoryview(array))
        elif isinstance(value, dict):
            token("dict")
            for key in sorted(value, key=lambda x: (type(x).__name__, repr(x))):
                visit(key)
                visit(value[key])
            token("enddict")
        elif isinstance(value, (tuple, list)):
            token(type(value).__name__)
            for item in value:
                visit(item)
            token("endseq")
        elif isinstance(value, (str, int, float, bool, type(None), np.generic)):
            token(type(value).__name__)
            token(repr(value))
        elif isinstance(value, torch.dtype):
            token(str(value))
        else:
            raise TypeError(f"No semantic fingerprint encoding for {type(value)!r}")

    visit(value)
    return digest.hexdigest()


def capture_rng() -> dict[str, Any]:
    result = {"cpu": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate()}
    result.update(accelerator_rng())
    return result


def local_parameters(model: Any) -> dict[str, torch.Tensor]:
    return dict(model.named_parameters())


def local_parameter_hash(model: Any) -> str:
    return stable_fingerprint(local_parameters(model))


def capture_parameter_snapshot(model: Any, cpu: bool = False) -> dict[str, torch.Tensor]:
    """Keep pre-update local shards, optionally on CPU to conserve HBM."""
    return {name: (p.detach().cpu().clone() if cpu else p.detach().clone())
            for name, p in model.named_parameters()}



def optimizer_statistics(optimizer: Any) -> dict[str, Any]:
    steps, moments, nonzero_moments = [], 0, 0
    for state in optimizer.state.values():
        if "step" in state:
            step = state["step"]
            steps.append(int(step.item() if torch.is_tensor(step) else step))
        for name in ("exp_avg", "exp_avg_sq"):
            if name in state:
                moment = state[name]
                if hasattr(moment, "to_local"):
                    moment = moment.to_local()
                moments += 1
                nonzero_moments += int(bool(torch.count_nonzero(moment).item()))
    return {"optimizer_steps": sorted(set(steps)), "adam_moment_tensors": moments,
            "adam_nonzero_moment_tensors": nonzero_moments,
            "adam_state_nonzero": bool(steps) and min(steps) >= 1 and nonzero_moments > 0}



def snapshot_state(worker: Any, progress: dict[str, Any]) -> dict[str, Any]:
    """Small semantic manifest; no forward, RNG draws, model gather, or changes.

    `progress` must contain global_step and dataset_cursor. SDPO also records
    actor.teacher_update_count so restoring only actor weights cannot pass.
    """
    assert "global_step" in progress and "dataset_cursor" in progress, progress
    model, optimizer = worker.actor_module_fsdp, worker.actor_optimizer
    scheduler = worker.actor_lr_scheduler
    progress = dict(progress)
    actor = getattr(worker, "actor", None)
    teacher = getattr(actor, "teacher_module", None)
    states = {"actor_local_parameters": local_parameters(model),
              "actor_local_buffers": dict(model.named_buffers()),
              "optimizer": optimizer.state_dict(),
              "scheduler": scheduler.state_dict() if scheduler is not None else None,
              "rng": capture_rng()}
    if teacher is not None:
        states["teacher_local_parameters"] = local_parameters(teacher)
        states["teacher_local_buffers"] = dict(teacher.named_buffers())
        assert hasattr(actor, "teacher_update_count"), "Teacher EMA history counter missing"
        progress["teacher_update_count"] = int(actor.teacher_update_count)
        progress["teacher_update_rate"] = float(actor.config.self_distillation.teacher_update_rate)
    if getattr(actor, "scaler", None) is not None:
        states["scaler"] = actor.scaler.state_dict()
    states["progress"] = progress
    return {"format_version": 1, "process_id": os.getpid(),
            "rank": dist.get_rank() if dist.is_initialized() else 0,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            "fingerprints": {key: stable_fingerprint(value) for key, value in states.items()},
            "progress": progress, "optimizer": optimizer_statistics(optimizer),
            "actor_parameter_numel": sum(p.numel() for p in model.parameters()),
            "teacher_parameter_numel": sum(p.numel() for p in teacher.parameters()) if teacher is not None else 0}



def write_json(path: Path | str, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def collective_write(output_dir: Path | str, tag: str, local_record: dict[str, Any]) -> list[dict[str, Any]]:
    """Persist all ranks before aggregate checks; the native backend uses the local device.

    `all_gather_object` is acceptable here: only tiny JSON records cross ranks.
    A failing local assertion must be turned into a record before entering this
    helper, or the caller should let torchrun terminate its peer processes.
    """
    rank, size = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    record = {"rank": rank, "world_size": size, **local_record}
    write_json(Path(output_dir) / f"{tag}.rank_{rank:02d}.json", record)
    records = [None] * size
    if dist.is_initialized():
        dist.all_gather_object(records, record)
    else:
        records[0] = record
    assert [x["rank"] for x in records] == list(range(size)), "Missing/duplicate rank evidence"
    if rank == 0:
        write_json(Path(output_dir) / f"{tag}.all_ranks.json", {"world_size": size, "records": records})
    return records
