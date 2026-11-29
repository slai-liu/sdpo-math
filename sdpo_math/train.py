"""Portable math SDPO driver built on the pinned native verl FSDP1 actor."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import time

from . import UPSTREAM_COMMIT
from .config import DEFAULTS, check_layout, parse, read_training_rows


def model_directory(name, revision):
    path = Path(name).expanduser()
    if path.is_dir():
        if revision:
            raise ValueError("Model revision applies to Hugging Face IDs only")
        return str(path.resolve())
    if path.is_absolute() or name.startswith("."):
        raise FileNotFoundError(name)
    from huggingface_hub import snapshot_download

    return snapshot_download(name, revision=revision, ignore_patterns=["*.bin", "*.gguf", "*.onnx", "*.md"])


def run_contract(args, world_size):
    version_keys = ("torch", "transformers", "verl", "ray", "tensordict")
    if args.backend == "npu":
        version_keys += ("torch-npu",)
    return {"algorithm": "sdpo", "upstream_commit": UPSTREAM_COMMIT, "world_size": world_size,
            "versions": {name: version(name) for name in version_keys},
            "model": args.model, "schedule_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "variant": args.variant, "normalization": args.normalization,
            "project_source_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path(__file__).parent.glob("*.py"))
            },
            **{k: getattr(args, k) for k in DEFAULTS}}


def finite_numbers(value):
    import math

    if isinstance(value, dict):
        return all(finite_numbers(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_numbers(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def assert_restore_exact(expected, actual):
    if expected["rank"] != actual["rank"] or expected["world_size"] != actual["world_size"]:
        raise ValueError("Native checkpoint requires the same rank layout")
    if expected["fingerprints"] != actual["fingerprints"]:
        different = sorted(k for k in expected["fingerprints"].keys() | actual["fingerprints"].keys()
                           if expected["fingerprints"].get(k) != actual["fingerprints"].get(k))
        raise ValueError(f"State differs before the first resumed forward: {different}")


def prepare_worker(config, backend):
    from .teacher_lifecycle import ProjectActorRefWorker

    worker = ProjectActorRefWorker(config.actor_rollout_ref)
    worker.init_model()
    backend.configure_actor(worker)
    return worker


def save_training_state(worker, progress, args, rank, step):
    import torch
    import torch.distributed as dist
    from .audit import snapshot_state, write_json

    checkpoint = args.output / "checkpoints" / f"global_step_{step}"
    worker.save_checkpoint(str(checkpoint), global_step=step)
    if worker.actor.scaler is not None:
        torch.save(worker.actor.scaler.state_dict(), checkpoint / f"scaler_rank_{rank}.pt")
    torch.save(progress, checkpoint / f"progress_rank_{rank}.pt")
    write_json(checkpoint / f"exact_state_rank_{rank}.json", snapshot_state(worker, progress))
    dist.barrier()
    if rank == 0:
        write_json(checkpoint / "complete.json", {"global_step": step, "world_size": dist.get_world_size()})
    dist.barrier()


def load_training_state(worker, args, rank, contract):
    import torch
    from .audit import snapshot_state

    checkpoint = args.resume_from
    if not (checkpoint / "complete.json").is_file():
        raise ValueError("Checkpoint has no complete all-rank marker")
    progress = torch.load(checkpoint / f"progress_rank_{rank}.pt", map_location="cpu", weights_only=True)
    if progress["contract"] != contract:
        raise ValueError("Resume recipe, software, schedule, model, or world size differs")
    worker.load_checkpoint(str(checkpoint), del_local_after_load=False)
    if worker.actor.scaler is not None:
        state = torch.load(checkpoint / f"scaler_rank_{rank}.pt", map_location="cpu", weights_only=True)
        worker.actor.scaler.load_state_dict(state)
    expected = json.loads((checkpoint / f"exact_state_rank_{rank}.json").read_text())
    assert_restore_exact(expected, snapshot_state(worker, progress))
    return progress


def execute(args, backend, upstream, grader):
    import numpy as np
    import torch
    import torch.distributed as dist
    from omegaconf import OmegaConf
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

    from . import audit
    from .checkpoint import export_hf_checkpoint
    from .normalization import measure
    from .rollout import CurrentPolicyRollout
    from .worker import build_worker_config, local_batch

    rank, world_size = dist.get_rank(), dist.get_world_size()
    check_layout(args, world_size)
    args.model = model_directory(args.model, args.model_revision)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    backend.seed(args.seed)
    rows = read_training_rows(args.data, args.variant)
    if len(rows) < args.steps * (args.batch_size // args.rollouts_per_prompt):
        raise ValueError("Not enough unique questions in the fixed training schedule")
    if rank == 0:
        if args.output.exists() and any(args.output.iterdir()) and args.resume_from is None:
            raise FileExistsError("Fresh training requires a new empty output directory")
        args.output.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    contract = run_contract(args, world_size)
    config = build_worker_config(args, world_size, upstream)
    worker = prepare_worker(config, backend)
    if worker.actor.config.ppo_mini_batch_size != args.batch_size // world_size:
        raise RuntimeError("The native actor does not have exactly one local minibatch")
    if audit.local_parameter_hash(worker.actor.actor_module) != audit.local_parameter_hash(worker.actor.teacher_module):
        raise RuntimeError("EMA teacher does not match the original student's weights")
    if args.resume_from is not None:
        progress = load_training_state(worker, args, rank, contract)
        dist.barrier()
        if rank == 0:
            audit.write_json(args.output / f"resume_step_{progress['global_step']}.json", {
                "all_local_states_match": True, "restored_step": progress["global_step"],
                "teacher_update_count": worker.actor.teacher_update_count})
    else:
        progress = {"global_step": 0, "dataset_cursor": 0, "teacher_update_count": 0, "contract": contract}
    if rank == 0:
        audit.write_json(args.output / "provenance.json", contract)
        OmegaConf.save(config, args.output / "resolved_config.yaml")

    correction = OmegaConf.create({"rollout_is": "token", "rollout_is_threshold": 2.0,
                                    "rollout_rs": None, "rollout_is_batch_normalize": False})
    rollout = CurrentPolicyRollout(worker, args, backend, grader)
    final_step = args.stop_after_step or args.steps
    if final_step <= progress["global_step"]:
        raise ValueError("The requested stop must follow the stored update")
    for step in range(progress["global_step"] + 1, final_step + 1):
        begin = time.monotonic()
        payload, cursor, diagnostics = rollout.prepare(rows, step, progress["dataset_cursor"])
        data = local_batch(payload, rank, world_size, args.temperature)
        old = worker.compute_log_prob(data)
        data.batch["old_log_probs"] = old.batch["old_log_probs"]
        corrected, importance = compute_rollout_correction_and_add_to_batch(data, correction)
        updated = measure(worker, corrected, worker.update_actor, args.normalization, args, backend, step)
        backend.synchronize()
        metrics = updated.meta_info["metrics"]
        optimizer = audit.optimizer_statistics(worker.actor_optimizer)
        if not finite_numbers(metrics) or optimizer["optimizer_steps"] != [step]:
            raise RuntimeError(f"Expected one finite optimizer update at step {step}: {metrics}")
        if worker.actor.teacher_update_count != step or any(p.grad is not None for p in worker.actor.teacher_module.parameters()):
            raise RuntimeError("EMA must advance once per optimizer update with no teacher gradients")
        progress.update(global_step=step, dataset_cursor=cursor, teacher_update_count=worker.actor.teacher_update_count)
        if step % args.save_every == 0 or step == final_step:
            save_training_state(worker, progress, args, rank, step)
        if step == args.steps:
            export_hf_checkpoint(worker, args.output / "hf_final")
        elif args.export_every and step % args.export_every == 0:
            export_hf_checkpoint(worker, args.output / "hf_checkpoints" / f"step_{step:04d}")
        audit.collective_write(args.output / "steps", f"step_{step:04d}", {
            "step": step, "metrics": metrics, "rollout": diagnostics,
            "optimizer": optimizer, "importance": importance, "progress": progress,
            "seconds": time.monotonic() - begin, "peak_memory_bytes": backend.peak_memory()})
        if rank == 0:
            print(json.dumps({"step": step, "progress": progress["teacher_update_count"],
                              "active_tokens": diagnostics["active_tokens"], "correct": diagnostics["correct"]}), flush=True)
    if rank == 0:
        audit.write_json(args.output / "training_summary.json", {
            "status": "complete" if final_step == args.steps else "stopped_at_requested_boundary",
            "completed_updates": final_step, "progress": progress,
            "final_export": str(args.output / "hf_final") if final_step == args.steps else None})
    dist.barrier()


def main(argv=None):
    args = parse(argv)
    import torch.distributed as dist
    from .backend import Backend
    from .grader import Grader
    from .upstream import require_upstream

    backend = Backend(args.backend, args.deterministic)
    upstream = require_upstream()
    backend.init_distributed()
    try:
        with Grader() as grader:
            execute(args, backend, upstream, grader)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
