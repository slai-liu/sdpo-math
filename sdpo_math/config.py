"""Parse explicit recipes for the launcher and for each torchrun worker."""

import argparse
import json
from pathlib import Path

import yaml

from .feedback import REFERENCE_VARIANTS, training_reference

DEFAULTS = dict(backend="cuda", steps=20, rollouts_per_prompt=8, batch_size=256,
                microbatch_size=1, seed=42, learning_rate=3e-6, ema_rate=0.05,
                max_response_length=8192, max_prompt_length=2048,
                max_reprompt_length=11520, save_every=5, export_every=5,
                warmup=5, weight_decay=0.01, alpha=0.5, student_topk=100, temperature=1.0,
                attention="sdpa", deterministic=False, demo_order="median")
VARIANTS = ("classic", "errors_only", "reference_full", "reference_prefix")
NORMALIZATIONS = ("legacy_microbatch", "global_active_token")


def parse(argv=None, *, launcher=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--model-revision")
    parser.add_argument("--data", "--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--normalization", choices=NORMALIZATIONS)
    parser.add_argument("--backend", choices=("cuda", "npu"))
    parser.add_argument("--demo-order", choices=("native", "first", "median"))
    parser.add_argument("--attention", choices=("eager", "sdpa", "flash_attention_2"))
    for name in ("steps", "rollouts_per_prompt", "batch_size", "microbatch_size", "seed",
                 "max_response_length", "max_prompt_length", "max_reprompt_length", "save_every",
                 "export_every", "warmup", "student_topk", "stop_after_step"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("learning_rate", "ema_rate", "alpha", "temperature", "weight_decay"):
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resume-from", type=Path)
    if launcher:
        parser.add_argument("--gpus", type=int, help="Total CUDA GPUs or Ascend devices")
        parser.add_argument("--gpus-per-node", type=int, default=1)
        parser.add_argument("--node-rank", type=int, default=0)
        parser.add_argument("--master-addr", default="127.0.0.1")
        parser.add_argument("--master-port", type=int, default=29500)
        parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    settings = DEFAULTS.copy()
    if args.config:
        values = yaml.safe_load(args.config.read_text()) or {}
        if not isinstance(values, dict) or set(values) - (set(DEFAULTS) | {"variant", "normalization"}):
            parser.error("Recipe contains unknown settings")
        settings.update(values)
    for key, value in settings.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    for name in ("model", "data", "output", "variant", "normalization"):
        if getattr(args, name, None) is None:
            parser.error(f"--{name} or an explicit recipe value is required")
    if args.backend not in ("cuda", "npu") or args.variant not in VARIANTS or args.normalization not in NORMALIZATIONS:
        parser.error("Invalid backend, variant, or normalization")
    if args.demo_order not in ("native", "first", "median") or args.attention not in ("eager", "sdpa", "flash_attention_2"):
        parser.error("Invalid demonstration order or attention backend")
    if min(args.steps, args.batch_size, args.rollouts_per_prompt, args.microbatch_size, args.save_every,
           args.max_response_length, args.max_prompt_length, args.max_reprompt_length) < 1:
        parser.error("Step, batch, length and save settings must be positive")
    if args.rollouts_per_prompt < 2 and args.variant in ("classic", "errors_only"):
        parser.error("Online sibling feedback requires two or more rollouts")
    if args.export_every < 0 or args.warmup < 0 or args.student_topk < 0 or args.seed < 0:
        parser.error("Export interval, warmup, top-k and seed must be nonnegative")
    if not (0 < args.ema_rate <= 1 and 0 <= args.alpha <= 1 and args.temperature > 0 and args.learning_rate > 0 and args.weight_decay >= 0):
        parser.error("Invalid EMA rate, JSD alpha, temperature, or learning rate")
    if args.stop_after_step is not None and not 1 <= args.stop_after_step <= args.steps:
        parser.error("Stop boundary must lie within the declared training steps")
    if args.student_topk == 0 and args.backend == "npu":
        parser.error("Ascend's historical memory-efficient projection requires sparse Top-K")
    if args.microbatch_size != 1 and (args.backend == "npu" or args.normalization == "global_active_token"):
        parser.error("Historical Ascend projection and global active-token mode require microbatch size 1")
    if args.data.is_dir():
        args.data = args.data / f"schedule_{args.seed}.jsonl"
    args.data = args.data.resolve()
    args.output = args.output.resolve()
    if not args.data.is_file():
        parser.error(f"Training schedule is missing: {args.data}")
    return args


def check_layout(args, world):
    if world < 1 or args.batch_size % world or args.batch_size % args.rollouts_per_prompt:
        raise ValueError("Global response batch must divide evenly across ranks and prompt groups")
    if (args.batch_size // world) % args.microbatch_size:
        raise ValueError("Each local batch must divide evenly into microbatches")


def read_training_rows(path, variant):
    rows, ids = [], set()
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            uid = row["unique_id"]
            source = row.get("source") or {}
            split = source.get("split", row.get("split", "train")) if isinstance(source, dict) else row.get("split", "train")
            if split != "train" or "math500" in str(source).lower() or "math-500" in str(source).lower():
                raise ValueError(f"Schedule contains a held-out row: {uid}")
            if not isinstance(uid, str) or uid in ids or not str(row["problem"]).strip():
                raise ValueError(f"Invalid or duplicate training ID: {uid}")
            if not isinstance(row.get("answer"), (str, int, float)) or not str(row["answer"]).strip():
                raise ValueError(f"Missing gold answer for verifier: {uid}")
            row["answer"] = str(row["answer"])
            if variant in REFERENCE_VARIANTS:
                training_reference(row, variant)
            ids.add(uid)
            rows.append(row)
    if not rows:
        raise ValueError("Training schedule is empty")
    return rows
