"""Project lifecycle hooks around the unmodified SDPO author loss and worker.

This module changes no loss, reward, rollout, or EMA formula.  All calls are SPMD:
every distributed actor rank must call attach/save/load in the same order.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import MethodType

import torch
import torch.distributed as dist
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.fsdp_workers import ActorRolloutRefWorker


def _sdpo_config(actor):
    cfg = getattr(actor.config, "self_distillation", None)
    if cfg is None or actor.config.policy_loss.get("loss_mode", "vanilla") != "sdpo":
        return None
    return cfg


def _teacher(worker):
    actor = worker.actor
    cfg = _sdpo_config(actor)
    if cfg is None:
        return None
    if cfg.get("teacher_regularization", "ema") != "ema":
        raise ValueError("These checkpoint gates validate the EMA teacher recipe only")
    teacher = actor.teacher_module
    if teacher is None or teacher is actor.actor_module:
        raise ValueError("SDPO requires an independent FSDP EMA teacher")
    if teacher is not worker.ref_module_fsdp:
        raise ValueError("Expected author's teacher_module == ref_module_fsdp")
    return teacher


def reshard_teacher_for_ema(module):
    """Free cached FSDP1 root full parameters before mutating local EMA shards.

    Torch FSDP1 does reshard root param.data in post-forward, but keeps its full
    buffer allocated.  Mutating local shards alone can leave that buffer stale.
    This uses the pinned Torch 2.10 internal primitive already relied on by verl.
    Only call after a no_grad teacher forward, never on a student's live graph.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._runtime_utils import _reshard

    if isinstance(module, FSDP):
        for child in FSDP.fsdp_modules(module):
            handle = child._handle
            if handle is not None and hasattr(handle.flat_param, "_local_shard"):
                _reshard(child, handle, handle.uses_sharded_strategy)
        return
    # These gates use FSDP1.  Refuse unknown sharding rather than accidentally
    # treating DTensor/global parameters as ordinary local tensors.
    if hasattr(module, "reshard"):
        raise ValueError("FSDP2 EMA is not validated by this FSDP1 lifecycle adapter")


def _layout(module):
    result = []
    for name, p in module.named_parameters():
        result.append({
            "name": name,
            "shape": list(p.shape),
            "dtype": str(p.dtype),
            "fqns": list(getattr(p, "_fqns", ())),
            "numels": list(getattr(p, "_numels", ())),
            "unsharded_size": list(getattr(p, "_unpadded_unsharded_size", ())),
        })
    return result


def validate_teacher_layout(student, teacher):
    """Prevent zip truncation, different wrap policies, dtype, or shard mapping."""
    student_layout, teacher_layout = _layout(student), _layout(teacher)
    if not student_layout or student_layout != teacher_layout:
        raise RuntimeError(
            "Student/teacher FSDP shard layouts differ. Use identical model dtype, "
            "wrap policy, use_orig_params, mesh and reshard strategy. "
            f"student={student_layout[:2]} teacher={teacher_layout[:2]}"
        )
    return hashlib.sha256(json.dumps(student_layout, sort_keys=True).encode()).hexdigest()


def _local_parameters_hash(module):
    digest = hashlib.sha256()
    for name, p in module.named_parameters():
        tensor = p.detach().to("cpu").contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _collective_same_progress(count, rate):
    if not dist.is_initialized():
        return
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, {"teacher_update_count": count, "teacher_update_rate": rate})
    if any(state != states[0] for state in states):
        raise RuntimeError(f"Distributed teachers have different EMA progress: {states}")


@torch.no_grad()
def ema_update_teacher(actor):
    """Author EMA arithmetic, with layout checks and persisted update count."""
    cfg = _sdpo_config(actor)
    if cfg is None or cfg.get("teacher_regularization", "ema") != "ema":
        return
    rate = float(cfg.get("teacher_update_rate", 0.0))
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"Invalid teacher EMA rate: {rate}")
    if rate == 0.0:
        return
    teacher = actor.teacher_module
    if teacher is None or teacher is actor.actor_module:
        raise ValueError("EMA teacher must be a separate module")
    reshard_teacher_for_ema(teacher)
    validate_teacher_layout(actor.actor_module, teacher)
    student_params = dict(actor.actor_module.named_parameters())
    audit_sink = getattr(actor, "ema_audit_sink", None)
    movement = 0.0
    for name, teacher_param in teacher.named_parameters():
        if teacher_param.grad is not None:
            raise RuntimeError(f"Teacher gradient leaked into {name}")
        student_param = student_params[name]
        if audit_sink is None:
            teacher_param.mul_(1.0 - rate).add_(
                student_param.detach().to(device=teacher_param.device, dtype=teacher_param.dtype),
                alpha=rate,
            )
        else:
            target = teacher_param.view(-1)
            source = student_param.detach().view(-1)
            for offset in range(0, target.numel(), 4*1024*1024):
                t = target[offset:offset+4*1024*1024]
                s = source[offset:offset+t.numel()].to(t)
                expected = t.clone().mul_(1.0-rate).add_(s, alpha=rate)
                movement = max(movement, float((t-expected).abs().max().item()))
                t.mul_(1.0-rate).add_(s, alpha=rate)
                if not torch.isfinite(t).all().item() or not torch.equal(t,expected):
                    raise AssertionError(f"Invalid EMA shard {name} at {offset}")
    if audit_sink is not None:
        audit_sink["ema_reference"] = {"exact":True, "max_abs_error":0.0,
            "max_abs_movement":movement, "zero_movement_allowed":True}
    actor.teacher_update_count = int(getattr(actor, "teacher_update_count", 0)) + 1
    _collective_same_progress(actor.teacher_update_count, rate)
    teacher.eval()


def attach_sdpo_teacher(worker):
    """Call after author Worker.init_model; GRPO workers are a no-op."""
    teacher = _teacher(worker)
    if teacher is None:
        return
    from omegaconf import OmegaConf
    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager

    teacher.requires_grad_(False)
    teacher.eval()
    validate_teacher_layout(worker.actor.actor_module, teacher)
    worker.actor.teacher_update_count = 0
    worker.actor._update_teacher = MethodType(ema_update_teacher, worker.actor)
    worker.teacher_checkpoint_manager = FSDPCheckpointManager(
        model=teacher,
        optimizer=None,
        lr_scheduler=None,
        processing_class=getattr(worker, "tokenizer", None),
        checkpoint_config=OmegaConf.create({"save_contents": ["model"], "load_contents": ["model"]}),
    )
    worker.teacher_audit = {"adapter": "ema-native-fsdp-checkpoint-v1", "attached": True}


def save_teacher_checkpoint(worker, local_path, global_step=0):
    teacher = _teacher(worker)
    if teacher is None:
        return
    if not hasattr(worker, "teacher_checkpoint_manager"):
        raise RuntimeError("Call attach_sdpo_teacher before saving")
    cfg = _sdpo_config(worker.actor)
    rate = float(cfg.get("teacher_update_rate", 0.0))
    count = int(worker.actor.teacher_update_count)
    _collective_same_progress(count, rate)
    reshard_teacher_for_ema(teacher)
    layout_digest = validate_teacher_layout(worker.actor.actor_module, teacher)
    teacher_path = Path(local_path) / "sdpo_teacher"
    worker.teacher_checkpoint_manager.save_checkpoint(
        str(teacher_path), global_step=int(global_step), max_ckpt_to_keep=None
    )
    reshard_teacher_for_ema(teacher)
    metadata = {
        "format_version": 1,
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "global_step": int(global_step),
        "teacher_update_count": count,
        "teacher_update_rate": rate,
        "layout_digest": layout_digest,
        "local_shard_sha256": _local_parameters_hash(teacher),
    }
    path = teacher_path / f"state_rank_{dist.get_rank()}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(path)
    dist.barrier()
    worker.teacher_audit["saved"] = metadata


def load_teacher_checkpoint(worker, local_path):
    teacher = _teacher(worker)
    if teacher is None or local_path is None:
        return
    if not hasattr(worker, "teacher_checkpoint_manager"):
        raise RuntimeError("Call attach_sdpo_teacher before loading")
    teacher_path = Path(local_path) / "sdpo_teacher"
    path = teacher_path / f"state_rank_{dist.get_rank()}.json"
    # Fail closed: old actor-only checkpoints cannot faithfully resume SDPO.
    metadata = json.loads(path.read_text())
    cfg = _sdpo_config(worker.actor)
    rate = float(cfg.get("teacher_update_rate", 0.0))
    if metadata["world_size"] != dist.get_world_size() or metadata["rank"] != dist.get_rank():
        raise RuntimeError("This native shard restore requires the same world size and rank layout")
    if metadata["teacher_update_rate"] != rate:
        raise RuntimeError("Teacher EMA rate changed across checkpoint restore")
    worker.teacher_checkpoint_manager.load_checkpoint(str(teacher_path), del_local_after_load=False)
    reshard_teacher_for_ema(teacher)
    layout = validate_teacher_layout(worker.actor.actor_module, teacher)
    if metadata["layout_digest"] != layout:
        raise RuntimeError("Teacher layout differs from saved teacher layout")
    if metadata["local_shard_sha256"] != _local_parameters_hash(teacher):
        raise RuntimeError("Restored teacher shard hash differs from checkpoint")
    worker.actor.teacher_update_count = int(metadata["teacher_update_count"])
    _collective_same_progress(worker.actor.teacher_update_count, rate)
    teacher.requires_grad_(False)
    teacher.eval()
    worker.teacher_audit["loaded"] = metadata



class ProjectActorRefWorker(ActorRolloutRefWorker):
    def __init__(self, config, role="actor", **kwargs):
        if role != "actor":
            raise ValueError("ProjectActorRefWorker expects role='actor'")
        super().__init__(config, role=role, **kwargs)
        self._is_ref = True

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        attach_sdpo_teacher(self)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        super().save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep)
        save_teacher_checkpoint(self, local_path, global_step)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        super().load_checkpoint(local_path, hdfs_path, del_local_after_load)
        load_teacher_checkpoint(self, local_path)
