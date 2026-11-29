"""Record actual raw and weighted SDPO losses without additional model passes."""
from functools import wraps
from pathlib import Path
import re

from .token_aggregation import globally_normalized_loss

COURTESY = re.compile(r"^\s*(?:thank(?:s| you)|you(?:'|’)re welcome|I appreciate)\b", re.I)


def measure(worker, corrected, update, mode, args, backend, step):
    import torch
    import torch.distributed as dist
    from . import audit
    from verl.workers.actor import dp_actor as module

    config = worker.actor.config
    world = dist.get_world_size()
    rank = dist.get_rank()
    tensors = corrected.batch
    width = len(tensors["response_mask"])
    global_batch_size = width * world
    if (global_batch_size != args.batch_size or config.use_dynamic_bsz
            or config.ppo_epochs != 1
            or config.ppo_mini_batch_size != width or config.loss_agg_mode != "token-mean"):
        raise ValueError("Unexpected SDPO microbatch or rank layout")
    tokens = tensors["response_mask"].sum(dim=1).long()
    active = tensors["self_distillation_mask"].reshape(-1).bool()
    local_active_tokens = tokens * active
    distributed_count = local_active_tokens.sum().to(device=backend.device, dtype=torch.int64)
    dist.all_reduce(distributed_count, op=dist.ReduceOp.SUM)
    total = int(distributed_count.item())
    native = module.compute_self_distillation_loss
    raw, weighted = [], []

    @wraps(native)
    def capture_raw(*a, **k):
        loss, metrics = native(*a, **k)
        raw.append(loss.detach())
        return loss, metrics

    def capture_update():
        impl = module.compute_self_distillation_loss

        @wraps(impl)
        def capture_weighted(*a, **k):
            loss, metrics = impl(*a, **k)
            weighted.append(loss.detach())
            return loss, metrics

        module.compute_self_distillation_loss = capture_weighted
        try:
            return update(corrected)
        finally:
            module.compute_self_distillation_loss = impl

    module.compute_self_distillation_loss = capture_raw
    try:
        if mode == "global_active_token":
            with globally_normalized_loss(module, corrected, world, total):
                result = capture_update()
        elif mode == "legacy_microbatch":
            result = capture_update()
        else:
            raise ValueError(mode)
    finally:
        module.compute_self_distillation_loss = native

    accum = width // config.ppo_micro_batch_size_per_gpu
    assert len(raw) == len(weighted) == accum
    assert worker.actor.gradient_accumulation == accum
    raw_losses, weighted_losses = torch.stack((torch.stack(raw), torch.stack(weighted))).cpu().tolist()
    response_tokens = tokens.cpu().tolist()
    active_counts = local_active_tokens.cpu().tolist()
    included = active.cpu().tolist()
    factors = ([global_batch_size * t / max(total, 1) for t in active_counts]
               if mode == "global_active_token" else [1.0] * width)
    micro_factors = factors if config.ppo_micro_batch_size_per_gpu == 1 else [1.0] * accum
    for before, after, factor in zip(raw_losses, weighted_losses, micro_factors, strict=True):
        if abs(before * factor - after) > 2e-7 + 3e-6 * abs(after):
            raise ValueError("Observed objective differs from recorded normalization weight")
    audit.write_json(Path(args.output) / "normalization" / f"step_{step:04d}.rank_{rank:02d}.json",
                     {"step": step, "rank": rank, "world_size": world, "scheduled_responses": global_batch_size,
                      "gradient_accumulation": accum, "microbatch_size": config.ppo_micro_batch_size_per_gpu, "global_active_tokens": total,
                      "local_active_tokens": sum(active_counts), "normalization": mode,
                      "response_tokens": response_tokens, "active": included, "active_tokens": active_counts,
                      "multipliers": factors, "raw_native_loss": raw_losses, "weighted_native_loss": weighted_losses})
    return result
