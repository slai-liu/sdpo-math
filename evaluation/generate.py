"""Portable vLLM inference using the historical BF16 greedy 16K protocol.

Imports vLLM only after CPU contract validation. Select visible devices through
the installed backend's normal environment variables. CUDA/H100 runtime has
not been validated by this release.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import traceback

from .common import SYSTEM, dataset, error_kind, read, require, science_contract, sha, user_content, write_new


def messages(row, name):
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_content(row, name)}]


def sampling_options(max_tokens=16384):
    return dict(n=1, temperature=0.0, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                max_tokens=max_tokens, seed=42, stop_token_ids=[151645, 151643])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Local exported model or Hugging Face model ID')
    parser.add_argument('--model-revision', help='Immutable model revision for a Hub ID')
    parser.add_argument('--label', required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--dataset-sha256', required=True)
    parser.add_argument('--dataset-name', required=True)
    parser.add_argument('--expected-count', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, choices=(256, 16384), default=16384)
    parser.add_argument('--memory-utilization', type=float, default=.5)
    parser.add_argument('--dry-run', action='store_true', help='Validate data and print contract without loading a model')
    args = parser.parse_args()
    require(0 <= args.shard_index < args.num_shards <= 100, 'Invalid shard index/count (maximum 100)')
    require(args.batch_size == 8 and 0 < args.memory_utilization <= .9, 'Historical protocol requires batch8 and memory utilization in (0,.9]')
    rows = dataset(args.dataset, args.dataset_sha256, args.expected_count, args.dataset_name)
    contract = science_contract(args)
    selected = [r for r in rows if r['dataset_index'] % args.num_shards == args.shard_index]
    require(selected, 'Empty shard; reduce --num-shards')
    if args.dry_run:
        print(json.dumps({'contract': contract, 'shard_index': args.shard_index,
                          'selected_count': len(selected), 'sampling': sampling_options(args.max_new_tokens)}, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    contract_file = args.output / 'contract.json'
    try:
        write_new(contract_file, contract)
    except FileExistsError:
        require(read(contract_file) == contract, 'Evaluation contract changed within output directory')
    target = args.output / f'shard_{args.shard_index:02d}.jsonl'
    # A second run uses a fresh directory. There is no accuracy-based retry.
    stream = target.open('x', encoding='utf-8')
    saved, failures, phase = set(), [], 'startup'

    def save(row, output, prompt=None):
        value = dict(row, **output, model_label=args.label, model_path=args.model,
                     backend='vllm', user_prompt=user_content(row, args.dataset_name), prompt=prompt,
                     truncated=output['finish_reason'] == 'length')
        stream.write(json.dumps(value, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
        saved.add(row['unique_id'])

    def failure(row, message, prompt=None):
        save(row, dict(completion='', prompt_tokens=None, completion_tokens=0, finish_reason='error',
                       stop_reason=None, generation_error=message, error_kind=error_kind(message, phase)), prompt)

    try:
        from vllm import LLM, SamplingParams
        extra = {'revision': args.model_revision, 'tokenizer_revision': args.model_revision} if args.model_revision else {}
        engine = LLM(model=args.model, tokenizer=args.model, trust_remote_code=False,
                     tensor_parallel_size=1, dtype='bfloat16', **contract['engine'],
                     seed=42, disable_log_stats=True, **extra)
        tokenizer = engine.get_tokenizer()
        sampling = SamplingParams(**sampling_options(args.max_new_tokens))
        phase = 'generation'
        for offset in range(0, len(selected), args.batch_size):
            batch = selected[offset:offset + args.batch_size]
            prompts = [tokenizer.apply_chat_template(messages(r, args.dataset_name), tokenize=False,
                                                     add_generation_prompt=True) for r in batch]
            try:
                outputs = engine.generate(prompts, sampling, use_tqdm=False)
                require(len(outputs) == len(batch), 'vLLM output count differs from requests')
            except Exception:
                message = traceback.format_exc()
                failures.append(message)
                for row, prompt in zip(batch, prompts, strict=True):
                    failure(row, message, prompt)
                continue
            for row, prompt, output in zip(batch, prompts, outputs, strict=True):
                completion = output.outputs[0]
                save(row, dict(completion=completion.text, prompt_tokens=len(output.prompt_token_ids),
                               completion_tokens=len(completion.token_ids), finish_reason=completion.finish_reason,
                               stop_reason=completion.stop_reason, generation_error=None, error_kind=None), prompt)
    except BaseException:
        message = traceback.format_exc()
        failures.append(message)
        for row in selected:
            if row['unique_id'] not in saved:
                failure(row, message)
    finally:
        stream.close()
        packages = {}
        for name in ('torch', 'transformers', 'vllm'):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = None
        write_new(args.output / f'shard_{args.shard_index:02d}.receipt.json',
                  {'rows': len(saved), 'sha256': sha(target), 'packages': packages,
                   'status': 'complete_with_errors' if failures else 'complete',
                   'errors': failures, 'hardware_claim': 'actual environment must be recorded by operator'})
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
