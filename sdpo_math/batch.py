"""Assemble native Student and teacher sequences after current-policy generation."""

import numpy as np
import torch

from .feedback import COURTESY, REFERENCE_VARIANTS, training_reference, verified_demonstrations


class NoTruncationTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def apply_chat_template(self, messages, **kwargs):
        if kwargs.get("truncation") and kwargs.get("max_length"):
            budget = kwargs.pop("max_length")
            kwargs["truncation"] = False
            result = self.tokenizer.apply_chat_template(messages, **kwargs)
            if result["input_ids"].shape[-1] >= budget:
                raise ValueError(f"Teacher reprompt exceeds its {budget}-token budget")
            return result
        return self.tokenizer.apply_chat_template(messages, **kwargs)


def object_vector(items):
    result = np.empty(len(items), dtype=object)
    for i, value in enumerate(items):
        result[i] = value
    return result


def payload_from_groups(worker, groups, args):
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    tokenizer = worker.tokenizer
    pad = tokenizer.pad_token_id
    samples = [(group, response, i) for group in groups for i, response in enumerate(group["responses"])]
    if not samples or pad is None:
        raise ValueError("A scheduled batch needs responses and a pad token")
    prompt_width = max(len(group["prompt_token_ids"]) for group in groups)
    response_width = max(len(r["response_token_ids"]) for _, r, _ in samples)
    prompts, responses, pmasks, rmasks, behavior = [], [], [], [], []
    rewards = torch.zeros(len(samples), response_width)
    prompt_ids, group_ids, response_ids, raw_prompt = [], [], [], []
    for index, (group, response, number) in enumerate(samples):
        pt, rt = group["prompt_token_ids"], response["response_token_ids"]
        if not pt or not rt:
            raise ValueError("An empty prompt or response cannot be silently discarded")
        prompts.append([pad] * (prompt_width - len(pt)) + pt)
        pmasks.append([0] * (prompt_width - len(pt)) + [1] * len(pt))
        responses.append(rt + [pad] * (response_width - len(rt)))
        rmasks.append([1] * len(rt) + [0] * (response_width - len(rt)))
        probs = response["rollout_log_probs"]
        if len(probs) != len(rt):
            raise ValueError("Behavior log-probabilities do not match the response length")
        behavior.append(probs + [0.0] * (response_width - len(rt)))
        rewards[index, len(rt) - 1] = response["reward"]
        prompt_ids.append(group["unique_id"])
        group_ids.append(group["group_id"])
        response_ids.append(f"{group['group_id']}/{number}")
        raw_prompt.append(group["messages"])

    prompt = torch.tensor(prompts, dtype=torch.long)
    response = torch.tensor(responses, dtype=torch.long)
    response_mask = torch.tensor(rmasks, dtype=torch.long)
    attention = torch.cat([torch.tensor(pmasks, dtype=torch.long), response_mask], -1)
    uid = object_vector(group_ids)
    advantages, returns = compute_grpo_outcome_advantage(rewards.clone(), response_mask, uid)
    outcomes = rewards.sum(-1)
    tensors = {
        "input_ids": torch.cat([prompt, response], -1), "attention_mask": attention,
        "position_ids": (attention.cumsum(-1) - 1).clamp_min(0),
        "responses": response, "response_mask": response_mask,
        "rollout_log_probs": torch.tensor(behavior, dtype=torch.float32),
        "old_log_probs": torch.zeros_like(rewards), "advantages": advantages, "returns": returns,
        "token_level_rewards": rewards, "outcome_rewards": outcomes, "correctness_mask": outcomes >= 1,
    }
    non = {"uid": uid, "raw_prompt": object_vector(raw_prompt), "prompt_id": object_vector(prompt_ids),
           "response_id": object_vector(response_ids)}
    trainer = object.__new__(RayPPOTrainer)
    trainer.tokenizer = NoTruncationTokenizer(tokenizer)
    trainer.config = OmegaConf.create({"actor_rollout_ref": worker.config, "data": {"apply_chat_template_kwargs": {}}})
    chosen, references = [], []
    for group in groups:
        positions = verified_demonstrations(group["responses"], args.variant, args.demo_order)
        offset = len(chosen)
        chosen.extend(None if j is None else offset + j for j in positions)
        ref = training_reference(group, args.variant) if args.variant in REFERENCE_VARIANTS else None
        references.extend([ref] * len(positions))

    if args.variant != "classic":
        def pick(index, successes, uids, texts, exclude_self, remove_thinking):
            if not exclude_self:
                raise ValueError("SDPO must exclude its current response from demonstrations")
            demo = chosen[index]
            if demo is None:
                return None
            if demo == index or demo not in successes[uids[index]]:
                raise ValueError("Demonstration is not a successful sibling")
            return trainer._remove_thinking_trace(texts[demo]) if remove_thinking else texts[demo]

        trainer._get_solution = pick

    padding = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        proto = DataProto.from_dict(tensors=tensors, non_tensors=non)
        feedback = {"feedback": references} if args.variant in REFERENCE_VARIANTS else None
        teacher_batch, metrics = trainer._maybe_build_self_distillation_batch(proto, rewards, feedback)
    finally:
        tokenizer.padding_side = padding

    tensors.update({name: tensor.cpu() for name, tensor in teacher_batch.batch.items()})
    expected = [j is not None or bool(ref) for j, ref in zip(chosen, references, strict=True)]
    if tensors["self_distillation_mask"].bool().tolist() != expected:
        raise ValueError("Upstream teacher mask disagrees with the declared feedback source")
    return {"tensors": tensors, "non_tensors": non,
            "meta_info": {"temperature": args.temperature, "pad_token_id": pad,
                          "teacher_reprompt_metrics": metrics}}


def supervision_statistics(payload, groups):
    t = payload["tensors"]
    active = t["self_distillation_mask"].bool()
    correct = t["correctness_mask"]
    lengths = t["response_mask"].sum(-1)
    samples = [r for g in groups for r in g["responses"]]
    return {"responses": len(samples), "correct": int(correct.sum()), "prompts": len(groups),
            "active_responses": int(active.sum()), "active_correct": int((correct & active).sum()),
            "active_errors": int((~correct & active).sum()), "active_tokens": int(lengths[active].sum()),
            "zero_supervision_batch": not bool(active.any()), "lengths": lengths.tolist(),
            "truncated": sum(r["finish_reason"] == "length" for r in samples),
            "missing_boxes": sum(r["grader"]["missing_box"] for r in samples),
            "courtesy_openings": sum(bool(COURTESY.match(r["response_text"])) for r in samples),
            "early_eos": sum(r["finish_reason"] == "eos" and r["completion_tokens"] < 8 for r in samples)}
