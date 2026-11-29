"""Opt-in tensor access at the actor loss boundary for downstream extensions."""

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class RoutingBatch:
    prompt_ids: Any
    group_ids: Any
    response_ids: Any
    outcomes: torch.Tensor
    correct: torch.Tensor
    response_tokens: torch.Tensor
    response_mask: torch.Tensor
    behavior_log_probs: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    distillation_eligible: torch.Tensor


def routing_batch(proto):
    """Read the rank-local batch after the native behavior/current policy scoring."""
    tensor, metadata = proto.batch, proto.non_tensor_batch
    return RoutingBatch(metadata["prompt_id"], metadata["uid"], metadata["response_id"],
                        tensor["outcome_rewards"], tensor["correctness_mask"], tensor["responses"],
                        tensor["response_mask"],
                        tensor["rollout_log_probs"], tensor["old_log_probs"], tensor["advantages"],
                        tensor["self_distillation_mask"].bool())


def token_details(**inputs):
    """Call the native loss with detached teacher targets and token-level details.

    Student sampled-token log probabilities retain their gradient. Entropy is
    exact for a full-vocabulary distribution, and coarse-grained for Top-K+tail.
    No entropy estimate exists when only one sampled-token log probability is known.
    """
    from verl.trainer.ppo.core_algos import compute_self_distillation_loss

    for name in ("teacher_log_probs", "teacher_all_log_probs", "teacher_topk_log_probs"):
        if inputs.get(name) is not None:
            inputs[name] = inputs[name].detach()
    loss, metrics = compute_self_distillation_loss(return_token_details=True, **inputs)
    details = metrics["token_details"]
    teacher_logp = details["teacher_log_distribution"]
    details["teacher_entropy"] = (
        None if teacher_logp is None else -torch.special.xlogy(teacher_logp.exp(), teacher_logp.exp()).sum(-1)
    )
    details["current_log_probs"] = inputs["student_log_probs"]
    details["old_log_probs"] = inputs.get("old_log_probs")
    details["masked_response_loss_sum"] = (details["weighted_token_loss"] * details["loss_mask"]).sum(-1)
    return loss, details
