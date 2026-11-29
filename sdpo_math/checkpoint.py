"""Preserve the native FSDP master tensors in a Transformers export."""
import copy
import gc
from pathlib import Path
import time

import torch
import torch.distributed as dist

def full_state(module):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig
    from .teacher_lifecycle import reshard_teacher_for_ema
    reshard_teacher_for_ema(module)
    with FSDP.state_dict_type(module,StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
        state=module.state_dict()
    return state


def export_hf_checkpoint(worker, directory):
    """SPMD full-state export; rank-zero CPU save; preserve all training RNG."""
    from accelerate import init_empty_weights
    from .audit import stable_fingerprint, write_json
    from transformers import AutoModelForCausalLM, GenerationConfig

    rng = worker.checkpoint_manager.get_rng_state()
    begin = time.monotonic()
    state = full_state(worker.actor_module_fsdp)
    result = [None]
    if dist.get_rank() == 0:
        try:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            config = copy.deepcopy(worker.actor_model_config)
            config.use_cache = True
            with init_empty_weights():
                model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32,
                                                        attn_implementation=config._attn_implementation)
            model.load_state_dict(state, strict=True, assign=True)
            model.tie_weights()
            source_hash = stable_fingerprint(state)
            if stable_fingerprint(model.state_dict()) != source_hash:
                raise AssertionError('CPU HF export does not contain the exact FSDP actor parameters')
            # Export neutral generation defaults for benchmark consumers. The
            # repository's two EOS IDs are preserved, without sampling or a
            # repetition penalty silently overriding evaluation settings.
            original_generation = GenerationConfig.from_pretrained(worker.config.model.path)
            model.generation_config = GenerationConfig(
                eos_token_id=original_generation.eos_token_id,
                pad_token_id=worker.tokenizer.pad_token_id,
                bos_token_id=worker.tokenizer.bos_token_id,
                do_sample=False,
                repetition_penalty=1.0, use_cache=True)
            model.save_pretrained(directory, safe_serialization=True, max_shard_size='4GB')
            worker.tokenizer.save_pretrained(directory)
            result[0] = {'directory': str(directory), 'actor_fp32_sha256': source_hash,
                         'dtype_saved': 'FP32', 'parameters': sum(p.numel() for p in model.parameters()),
                         'seconds': time.monotonic() - begin, 'rank_zero_cpu_serialization': True}
            write_json(directory / 'export_manifest.json', result[0])
            del model
            gc.collect()
        except Exception:
            import traceback
            result[0] = {'error': traceback.format_exc()}
    del state
    dist.broadcast_object_list(result, src=0)
    worker.checkpoint_manager.load_rng_state(rng)
    if 'error' in result[0]:
        raise RuntimeError(result[0]['error'])
    return result[0]
