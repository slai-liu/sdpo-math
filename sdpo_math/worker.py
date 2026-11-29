"""Configuration and batch contract for the pinned official native FSDP worker."""
import copy
from pathlib import Path

from .feedback import REFERENCE_VARIANTS, ROLE_ALIGNED

def build_worker_config(args, world_size, upstream_root):
    """Compose the pinned upstream config using one static local PPO minibatch."""
    global_batch_size = args.batch_size
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    if global_batch_size % world_size:
        raise ValueError(f'{global_batch_size=} must divide {world_size=}')
    if global_batch_size % args.rollouts_per_prompt:
        raise ValueError(f'{global_batch_size=} must divide rollout group size {args.rollouts_per_prompt}')
    local_rows = global_batch_size // world_size
    if local_rows % args.microbatch_size:
        raise ValueError(f'{local_rows=} must divide micro batch {args.microbatch_size}')
    with initialize_config_dir(config_dir=str(Path(upstream_root) / 'verl/trainer/config'), version_base=None):
        config = compose(config_name='ppo_trainer')
    with open_dict(config):
        config.algorithm.adv_estimator = 'grpo'
        config.algorithm.use_kl_in_reward = False
        config.trainer.device = args.backend
        config.trainer.n_gpus_per_node = world_size
        config.trainer.use_legacy_worker_impl = 'enable'
        config.data.train_batch_size = global_batch_size // args.rollouts_per_prompt
        ar = config.actor_rollout_ref
        ar.model.path = args.model
        ar.model.use_remove_padding = False
        ar.model.use_fused_kernels = False
        ar.model.enable_gradient_checkpointing = True
        ar.model.override_config = {'attn_implementation': args.attention, 'use_cache': False}
        ar.model.lora_rank = 0
        ar.actor.strategy = 'fsdp'
        ar.actor.ppo_mini_batch_size = global_batch_size // args.rollouts_per_prompt
        ar.actor.ppo_micro_batch_size = None
        ar.actor.ppo_micro_batch_size_per_gpu = args.microbatch_size
        ar.actor.use_dynamic_bsz = False
        ar.actor.use_torch_compile = False
        ar.actor.ulysses_sequence_parallel_size = 1
        ar.actor.use_remove_padding = False
        ar.actor.use_fused_kernels = False
        ar.actor.use_prefix_grouper = False
        ar.actor.calculate_entropy = False
        ar.actor.entropy_coeff = 0.0
        ar.actor.use_kl_loss = False
        ar.actor.ppo_epochs = 1
        ar.actor.shuffle = False
        ar.actor.optim.lr = args.learning_rate
        ar.actor.optim.total_training_steps = args.steps
        ar.actor.optim.lr_warmup_steps = args.warmup
        ar.actor.optim.weight_decay = args.weight_decay
        ar.actor.optim.lr_scheduler_type = 'constant'
        ar.actor.loss_agg_mode = 'token-mean'
        ar.actor.grad_clip = 1.0
        ar.actor.optim.override_optimizer_config = {'foreach': False, 'fused': False}
        ar.actor.checkpoint.save_contents = ['model', 'optimizer', 'extra']
        ar.actor.checkpoint.load_contents = ['model', 'optimizer', 'extra']
        ar.actor.fsdp_config.fsdp_size = -1
        ar.actor.fsdp_config.model_dtype = 'fp32'
        ar.actor.fsdp_config.dtype = 'float16' if args.backend == 'npu' else 'bfloat16'
        ar.actor.fsdp_config.use_orig_params = False
        ar.actor.fsdp_config.param_offload = False
        ar.actor.fsdp_config.optimizer_offload = False
        ar.actor.fsdp_config.reshard_after_forward = True
        ar.actor.fsdp_config.forward_prefetch = False
        ar.actor.fsdp_config.use_torch_compile = False
        ar.actor.fsdp_config.full_determinism = getattr(args, 'deterministic', False)
        ar.actor.policy_loss.loss_mode = 'sdpo'
        sd = ar.actor.self_distillation
        sd.full_logit_distillation = True
        sd.distillation_topk = args.student_topk or None
        sd.distillation_add_tail = True
        sd.alpha = args.alpha
        sd.teacher_regularization = 'ema'
        sd.teacher_update_rate = args.ema_rate
        sd.is_clip = 2.0
        sd.max_reprompt_len = args.max_reprompt_length
        sd.reprompt_truncation = "error"
        sd.dont_reprompt_on_self_success = True
        sd.include_environment_feedback = args.variant in REFERENCE_VARIANTS
        if sd.include_environment_feedback:
            sd.environment_feedback_only_without_solution = True
            sd.feedback_template = "\n\nVerified reference solution for this problem:\n{feedback_raw}\n"
            for name, value in ROLE_ALIGNED.items():
                sd[name] = value
        config.trainer.total_training_steps = args.steps
        config.trainer.sdpo_normalization = args.normalization
        # The rollout engine is intentionally not instantiated by this harness.
        # This valid native configuration supplies scoring temperature/batch sizes.
        ar.rollout.name = 'vllm'
        ar.rollout.mode = 'async'
        ar.rollout.n = args.rollouts_per_prompt
        ar.rollout.temperature = args.temperature
        ar.rollout.log_prob_micro_batch_size = None
        ar.rollout.log_prob_micro_batch_size_per_gpu = args.microbatch_size
        ar.rollout.log_prob_use_dynamic_bsz = False
        ar.rollout.log_prob_max_token_len_per_gpu = args.max_prompt_length + args.max_response_length
        ar.ref.log_prob_micro_batch_size = None
        ar.ref.log_prob_micro_batch_size_per_gpu = args.microbatch_size
        ar.ref.log_prob_use_dynamic_bsz = False
        ar.ref.log_prob_max_token_len_per_gpu = 8192
        ar.ref.use_torch_compile = False
        ar.ref.fsdp_config.fsdp_size = -1
        ar.ref.fsdp_config.model_dtype = 'fp32'
        ar.ref.fsdp_config.dtype = ar.actor.fsdp_config.dtype
        ar.ref.fsdp_config.use_orig_params = False
        ar.ref.fsdp_config.reshard_after_forward = True
        ar.ref.fsdp_config.forward_prefetch = False
        ar.ref.fsdp_config.full_determinism = getattr(args, 'deterministic', False)
    OmegaConf.resolve(config)
    return config


def local_batch(raw, rank, world_size, temperature):
    import numpy as np
    import torch
    from verl import DataProto
    tensors = raw['tensors']
    required = {'responses', 'response_mask', 'input_ids', 'attention_mask', 'position_ids', 'advantages'}
    required |= {'teacher_input_ids', 'teacher_attention_mask', 'teacher_position_ids', 'self_distillation_mask'}
    if not required.issubset(tensors):
        raise ValueError(f'Missing batch fields: {required - tensors.keys()}')
    n = tensors['input_ids'].shape[0]
    if n % world_size:
        raise ValueError(f'{n=} not divisible by {world_size=}')
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu' or tensor.shape[0] != n:
            raise ValueError(f'Bad tensor {name}')
    sl = slice(rank * (n // world_size), (rank + 1) * (n // world_size))
    values = {k: v[sl].clone() for k, v in tensors.items()}
    values.setdefault('old_log_probs', torch.zeros_like(values['responses'], dtype=torch.float32))
    non = {k: np.asarray(v, dtype=object)[sl].copy() for k, v in raw.get('non_tensors', {}).items()}
    meta = copy.deepcopy(raw.get('meta_info', {}))
    meta['temperature'] = temperature
    meta['global_token_num'] = tensors['attention_mask'].sum(-1).tolist()
    return DataProto.from_dict(tensors=values, non_tensors=non, meta_info=meta)
