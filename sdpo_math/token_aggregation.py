"""Restore global active-token weighting for static one-response SDPO microbatches."""

from contextlib import contextmanager
from functools import wraps
from inspect import signature
import math
from operator import index


@contextmanager
def globally_normalized_loss(dp_actor_module, local_batch, world_size, active_tokens):
    """Scope the correction to one native actor update in the current process.

    The caller supplies the all-reduced active-token count for a single global
    update. Each rank must receive the same number of scheduled responses, use
    one response per microbatch and one PPO minibatch/epoch. Native gradient
    accumulation divides by the rank-local response count, and FSDP averages
    over ranks. The multiplier below cancels those two averages so the result
    equals the native loss evaluated once over all globally active tokens.
    """
    world_size = index(world_size)
    active_tokens = index(active_tokens)
    tensors = getattr(local_batch, "batch", local_batch)
    response_mask = tensors["response_mask"]
    if world_size < 1 or active_tokens < 0:
        raise ValueError("World size must be positive and global active tokens nonnegative")
    if response_mask.ndim != 2 or response_mask.shape[0] < 1:
        raise ValueError("The rank-local response mask must be a nonempty matrix")
    scheduled_responses = response_mask.shape[0] * world_size
    original = dp_actor_module.compute_self_distillation_loss
    call_signature = signature(original)

    @wraps(original)
    def normalized_loss(*args, **kwargs):
        call = call_signature.bind(*args, **kwargs)
        call.apply_defaults()
        if call.arguments["loss_agg_mode"] != "token-mean":
            raise ValueError("Global token aggregation requires native token-mean loss")
        mask = call.arguments["response_mask"]
        if mask.ndim != 2 or mask.shape[0] != 1:
            raise ValueError("Global token aggregation requires one response per microbatch")
        sequence_mask = call.arguments["self_distillation_mask"]
        if sequence_mask is not None:
            mask = mask * sequence_mask.unsqueeze(1)
        micro_tokens = float(mask.sum().item())
        if not math.isfinite(micro_tokens) or not 0 <= micro_tokens <= active_tokens:
            raise ValueError("Microbatch tokens exceed the supplied global active-token count")
        loss, metrics = original(*args, **kwargs)
        factor = scheduled_responses * micro_tokens / max(active_tokens, 1)
        return loss * factor, metrics

    dp_actor_module.compute_self_distillation_loss = normalized_loss
    try:
        yield
    finally:
        dp_actor_module.compute_self_distillation_loss = original
