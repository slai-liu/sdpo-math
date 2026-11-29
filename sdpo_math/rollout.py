"""Generate complete groups with a rank-local copy of the current FSDP student."""

import copy
import gc
import hashlib
import math
import time
import traceback

import torch
import torch.distributed as dist

from .audit import stable_fingerprint, write_json
from .batch import payload_from_groups, supervision_statistics
from .feedback import messages


def sampling_seed(seed, unique_id):
    return int(hashlib.sha256(f"{seed}:{unique_id}".encode()).hexdigest(), 16) % (2**31)


def all_rank_errors(error, phase):
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    failures = {rank: value for rank, value in enumerate(errors) if value}
    if failures:
        raise RuntimeError(f"{phase} failed on distributed ranks: {failures}")


def generate_group(model, tokenizer, row, backend, args, grader, step):
    from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

    class BehaviorLogProb(LogitsProcessor):
        def __init__(self):
            self.previous = None
            self.log_z = None
            self.cursor = 0
            self.values = torch.empty((args.rollouts_per_prompt, args.max_response_length),
                                      device=backend.device, dtype=torch.float32)

        def record(self, tokens):
            sampled = self.previous.gather(-1, tokens[:, -1:]).squeeze(-1).float()
            self.values[:, self.cursor] = sampled - self.log_z
            self.cursor += 1

        def __call__(self, tokens, scores):
            if self.previous is not None:
                self.record(tokens)
            self.previous = scores
            self.log_z = scores.float().logsumexp(-1)
            return scores

    prompt = messages(row["problem"])
    ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    if len(ids) > args.max_prompt_length:
        raise ValueError(f"Question exceeds the configured prompt budget: {row['unique_id']}")
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    if not eos:
        raise ValueError("Expected an EOS token in the original model/tokenizer")
    config = GenerationConfig(do_sample=True, num_beams=1, num_return_sequences=args.rollouts_per_prompt,
                              temperature=args.temperature, top_p=1.0, top_k=0, typical_p=1.0,
                              repetition_penalty=1.0, no_repeat_ngram_size=0, min_length=0, min_new_tokens=0,
                              max_new_tokens=args.max_response_length, eos_token_id=eos,
                              pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
                              use_cache=True, renormalize_logits=False, remove_invalid_values=False)
    prefix = torch.tensor([ids], dtype=torch.long, device=backend.device)
    capture = BehaviorLogProb()
    with torch.no_grad(), backend.autocast():
        sequences = model.generate(input_ids=prefix, attention_mask=torch.ones_like(prefix),
                                   generation_config=config, logits_processor=LogitsProcessorList([capture]))
        capture.record(sequences)
    responses = []
    for tokens, probs in zip(sequences[:, len(ids):].cpu().tolist(),
                             capture.values[:, :capture.cursor].cpu().tolist(), strict=True):
        stop = next((i + 1 for i, token in enumerate(tokens) if token in eos), None)
        tokens = tokens[:stop]
        probs = probs[:len(tokens)]
        if not tokens or len(tokens) != len(probs) or not all(math.isfinite(p) for p in probs):
            raise ValueError("Sampler returned missing or non-finite behavior log probabilities")
        completion = tokenizer.decode(tokens, skip_special_tokens=True)
        decision = grader(row["answer"], completion)
        responses.append({"response_token_ids": tokens, "response_text": completion,
                          "rollout_log_probs": probs, "completion_tokens": len(tokens),
                          "finish_reason": "eos" if stop is not None else "length",
                          "reward": decision["reward"], "grader": decision})
    return {**row, "group_id": f"step{step}/{row['unique_id']}", "messages": prompt,
            "prompt_token_ids": ids, "responses": responses, "policy_global_step": step - 1}


class CurrentPolicyRollout:
    def __init__(self, worker, args, backend, grader):
        self.worker, self.args, self.backend, self.grader = worker, args, backend, grader
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        self.loaded_policy_step = None

    def replica(self):
        from accelerate import init_empty_weights
        from transformers import AutoModelForCausalLM, GenerationConfig

        rng = self.worker.checkpoint_manager.get_rng_state()
        error, model = None, None
        try:
            config = copy.deepcopy(self.worker.actor_model_config)
            config.use_cache = True
            with init_empty_weights(include_buffers=False):
                model = AutoModelForCausalLM.from_config(
                    config, dtype=self.backend.dtype, attn_implementation=config._attn_implementation
                )
            model.to_empty(device=self.backend.device)
            model.tie_weights()
            model.eval().requires_grad_(False)
            model.generation_config = GenerationConfig.from_pretrained(self.args.model)
        except Exception:
            error = traceback.format_exc()
        finally:
            self.worker.checkpoint_manager.load_rng_state(rng)
        all_rank_errors(error, "generation replica allocation")
        return model

    @torch.no_grad()
    def sync(self, model, policy_step, audit):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from .teacher_lifecycle import reshard_teacher_for_ema

        if self.loaded_policy_step == policy_step:
            raise RuntimeError("Each rollout must use a newly synchronized policy")
        actor = self.worker.actor_module_fsdp
        reshard_teacher_for_ema(actor)
        started = time.monotonic()
        error, master_hash = None, None
        with FSDP.summon_full_params(actor, recurse=True, writeback=False, rank0_only=False,
                                     offload_to_cpu=False):
            try:
                for accessor in ("named_parameters", "named_buffers"):
                    left = dict(getattr(actor, accessor)(remove_duplicate=False))
                    right = dict(getattr(model, accessor)(remove_duplicate=False))
                    if left.keys() != right.keys():
                        raise RuntimeError("Student/rollout replica tensor names differ")
                    for key, current in left.items():
                        target = right[key]
                        dtype_matches = (current.dtype == torch.float32 and target.dtype == self.backend.dtype
                                         if accessor == "named_parameters" else current.dtype == target.dtype)
                        if target.shape != current.shape or not dtype_matches:
                            raise RuntimeError(f"Rollout replica layout mismatch: {key}")
                        converted = current.to(target)
                        target.copy_(converted)
                        if audit and not torch.equal(target, converted):
                            raise RuntimeError(f"Rollout synchronized tensor differs: {key}")
                if audit:
                    master_hash = stable_fingerprint({"parameters": dict(actor.named_parameters(remove_duplicate=False)),
                                                      "buffers": dict(actor.named_buffers(remove_duplicate=False))})
            except Exception:
                error = traceback.format_exc()
        all_rank_errors(error, "current-policy replica synchronization")
        self.backend.synchronize()
        result = {"policy_global_step": policy_step, "seconds": time.monotonic() - started}
        if audit:
            forward_hash = stable_fingerprint(model.state_dict())
            hashes = [None] * self.world_size
            dist.all_gather_object(hashes, (master_hash, forward_hash))
            if len(set(hashes)) != 1:
                raise RuntimeError("Different policies were synchronized across ranks")
            result.update(actor_master_sha256=master_hash, forward_state_sha256=forward_hash)
        self.loaded_policy_step = policy_step
        return result

    def prepare(self, rows, step, cursor):
        args = self.args
        count = args.batch_size // args.rollouts_per_prompt
        scheduled = rows[cursor:cursor + count]
        if len(scheduled) != count:
            raise ValueError("The fixed training schedule is exhausted")
        audit = self.loaded_policy_step is None or step % args.save_every == 0 or step == args.steps
        model = self.replica()
        groups, error = [], None
        started = time.monotonic()
        try:
            sync = self.sync(model, step - 1, audit)
            for index in range(self.rank, count, self.world_size):
                item = scheduled[index]
                seed = sampling_seed(args.seed, item["unique_id"])
                rng = self.worker.checkpoint_manager.get_rng_state()
                try:
                    torch.random.default_generator.manual_seed(seed)
                    self.backend.seed(seed)
                    group = generate_group(model, self.worker.tokenizer, item, self.backend, args, self.grader, step)
                finally:
                    self.worker.checkpoint_manager.load_rng_state(rng)
                group.update(global_group_index=index, rollout_seed=seed, generating_rank=self.rank)
                write_json(args.output / "rollouts" / f"step_{step:04d}" / f"group_{index:03d}.json", group)
                groups.append(group)
        except Exception:
            error = traceback.format_exc()
        finally:
            del model
            gc.collect()
            self.backend.empty_cache()
        all_rank_errors(error, "generation and grading")
        gathered = [None] * self.world_size if self.rank == 0 else None
        dist.gather_object(groups, gathered, dst=0)
        result = [None]
        if self.rank == 0:
            try:
                ordered = sorted([g for rank_groups in gathered for g in rank_groups],
                                 key=lambda group: group["global_group_index"])
                if [g["global_group_index"] for g in ordered] != list(range(count)):
                    raise RuntimeError("Missing or duplicated groups after distributed rollout")
                batch = payload_from_groups(self.worker, ordered, args)
                result[0] = {"payload": batch, "statistics": supervision_statistics(batch, ordered)}
            except Exception:
                result[0] = {"error": traceback.format_exc()}
        dist.broadcast_object_list(result, src=0)
        if "error" in result[0]:
            raise RuntimeError(result[0]["error"])
        return result[0]["payload"], cursor + count, {
            "sync": sync, "local_rollout_seconds": time.monotonic() - started, **result[0]["statistics"]}
