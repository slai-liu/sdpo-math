"""Trim masked tokens per response and reuse the full-normalization LM head."""

from contextlib import nullcontext
import json
import math
from types import MethodType

import torch

from .chunked_policy import install_model


def trim_response(micro_batch):
    ids = micro_batch["input_ids"]
    responses = micro_batch["responses"]
    mask = micro_batch["attention_mask"]
    if ids.ndim != 2 or ids.shape[0] != 1 or mask.shape != ids.shape:
        raise ValueError("The trimmed SDPO path expects one response per microbatch")
    width = responses.shape[1]
    mask_values = mask[0].tolist()
    prompt_mask = mask_values[:-width]
    response_mask = mask_values[-width:]
    start = prompt_mask.index(1)
    length = sum(response_mask)
    if (prompt_mask != [0] * start + [1] * (len(prompt_mask) - start)
            or response_mask != [1] * length + [0] * (width - length)
            or not length):
        raise ValueError("Expected left-padded prompt and right-padded, nonempty response")
    stop = ids.shape[1] - width + length
    return {
        "input_ids": ids[:, start:stop],
        "attention_mask": None,
        "position_ids": micro_batch["position_ids"][:, start:stop],
        "rl_responses": responses[:, :length],
    }, width - length


def install_actor_projection(actor, backend, chunk=256):
    """Preserve causal context and restore padding in tensors seen by verl."""
    if (actor.use_remove_padding or actor.use_fused_kernels
            or actor.use_ulysses_sp or actor.use_prefix_grouper):
        raise ValueError("Select the padded, unfused native verl actor")
    for fsdp in (actor.actor_module, actor.teacher_module):
        install_model(fsdp.module, chunk=chunk)

    def forward(self, micro_batch, temperature, calculate_entropy=False,
                return_all_logps=False, distill_topk=None, topk_indices=None, module=None):
        if return_all_logps and distill_topk is None and topk_indices is None:
            raise ValueError("Only sparse vocabulary outputs are supported")
        if micro_batch.get("multi_modal_inputs"):
            raise ValueError("This adapter is limited to text")
        model = self.actor_module if module is None else module
        trimmed, padding = trim_response(micro_batch)
        response_length = trimmed["rl_responses"].shape[1]
        indices = None if topk_indices is None else topk_indices[:, :response_length]
        long_context = trimmed["input_ids"].shape[1] >= 8192
        actor_backward = long_context and module is None and torch.is_grad_enabled()
        offload = (torch.autograd.graph.save_on_cpu(pin_memory=True, device_type=self.device_name)
                   if actor_backward else nullcontext())
        if long_context:
            backend.empty_cache()
        with offload, torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            result = model(**trimmed, use_cache=False, rl_temperature=temperature,
                           rl_distill_topk=distill_topk, rl_topk_indices=indices,
                           rl_calculate_entropy=calculate_entropy)
        if module is self.teacher_module:
            # All ranks must take the same cache path before the next teacher
            # forward. The root FSDP cache controls whether it all-gathers.
            from .teacher_lifecycle import reshard_teacher_for_ema
            reshard_teacher_for_ema(module)
        if long_context:
            backend.empty_cache()
            print(json.dumps({"phase": "long_context_forward_complete",
                              "rank": torch.distributed.get_rank(),
                              "active_sequence_tokens": trimmed["input_ids"].shape[-1],
                              "role": "teacher" if module is self.teacher_module else "actor",
                              "backward_activations_on_cpu": actor_backward,
                              "allocated_gib": backend.api.memory_allocated() / 1024**3,
                              "reserved_gib": backend.api.memory_reserved() / 1024**3}), flush=True)
        if padding:
            # Native verl masks these positions. Finite uniform logp also keeps
            # the top-k tail computation well-defined before masking.
            uniform_logp = -math.log(model.module.config.vocab_size)
            for name, values in result.items():
                shape = (1, padding, *values.shape[2:])
                fill = uniform_logp if name in ("log_probs", "topk_logps") else 0
                result[name] = torch.cat([values, values.new_full(shape, fill)], dim=1)
        return result

    actor._forward_micro_batch = MethodType(forward, actor)
