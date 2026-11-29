"""Standard-library-only frozen baseline contracts and immutable attempt fold."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

SYSTEM = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'
USER = '{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{}.'
INFRA_ERRORS = {'infrastructure_startup', 'infrastructure_runtime'}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def write_new(path, value):
    """Create once. A second attempt must use a new directory, never overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def atomic(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def dataset(path, digest, count, name):
    require(count > 0 and len(digest) == 64 and sha(path) == digest, 'Pinned dataset SHA256/count required')
    rows = jsonl(path)
    require(len(rows) == len({r['unique_id'] for r in rows}) == count, 'Dataset size/IDs differ from contract')
    require(name and all(isinstance(r.get('problem'), str) and r['problem'].strip() for r in rows), 'Named dataset with text questions required')
    require(all(isinstance(r.get('answer'), (str, list)) for r in rows), 'Explicit scalar/list answer field required')
    return [dict(r, dataset_index=i) for i, r in enumerate(rows)]


def model_metadata(path):
    root = Path(path).resolve()
    names = ('config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json')
    return {name: sha(root / name) for name in names if (root / name).is_file()}


def user_content(row, dataset_name):
    legacy = USER.replace('{problem}', row['problem'])
    override = row.get('user_prompt', row.get('prompt'))
    if dataset_name.lower() in ('math500', 'amc23'):
        require(override is None or override == legacy, 'MATH/AMC must retain the exact legacy user template')
        return legacy
    if override is None:
        return legacy
    require('olympiad' in dataset_name.lower() and isinstance(override, str) and override.strip(),
            'Only pinned Olympiad rows may provide a text user instruction override')
    return override


def science_contract(args):
    rows = dataset(args.dataset, args.dataset_sha256, args.expected_count, args.dataset_name)
    return {'model': str(args.model), 'model_revision': getattr(args, 'model_revision', None), 'model_metadata_sha256': model_metadata(args.model),
            'model_label': args.label, 'dataset_name': args.dataset_name, 'dataset_sha256': args.dataset_sha256,
            'expected_count': args.expected_count, 'system_prompt': SYSTEM, 'user_template': USER,
            'user_prompt_policy': 'MATH500/AMC23 exact legacy USER; Olympiad pinned row.user_prompt or row.prompt official instruction+question; no gold/solution, unchanged Qwen SYSTEM',
            'user_prompt_sha256_by_id': {r['unique_id']: hashlib.sha256(user_content(r, args.dataset_name).encode()).hexdigest() for r in rows},
            'backend': 'vllm', 'dtype': 'bfloat16', 'sampling': False, 'temperature': 0.0,
            'top_p': 1.0, 'top_k': -1, 'repetition_penalty': 1.0, 'n': 1, 'seed': 42,
            'max_new_tokens': args.max_new_tokens, 'stop_token_ids': [151645, 151643],
            'smoke': args.max_new_tokens != 16384,
            'tensor_parallel_size': 1, 'batch_size': args.batch_size, 'num_shards': args.num_shards,
            'engine': {'max_model_len': 32768, 'max_num_seqs': 8, 'max_num_batched_tokens': 8192,
                       'gpu_memory_utilization': args.memory_utilization, 'enforce_eager': True,
                       'enable_prefix_caching': False, 'generation_config': 'vllm'},
            'teacher_feedback': False, 'test_time_updates': False,
            'source_sha256': {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
            'runtime_status': 'portable vLLM recipe; H100 runtime not yet verified'}


def error_kind(text, phase):
    lower = text.lower()
    if any(x in lower for x in ('eaddrinuse', 'address already in use', 'tcpstore connection timeout',
                                'client socket has timed out', 'timed out after') ) and ('tcp' in lower or 'socket' in lower or 'eaddrinuse' in lower):
        return 'infrastructure_startup' if phase == 'startup' else 'infrastructure_runtime'
    if phase != 'startup' and ('enginedeaderror' in lower or 'enginecore encountered an issue' in lower):
        return 'infrastructure_runtime'
    return 'startup_configuration_or_unknown' if phase == 'startup' else 'generation_unknown'


def fold_attempts(output, shard, expected_ids):
    """First terminal result wins; an explicit infra error may be superseded.

    No grading/reward is consulted. Length-limited/wrong but successfully
    generated responses are terminal and cannot be retried by this function.
    Returned JSON strings preserve the exact successful response row bytes.
    """
    resolved, sources, contracts = {}, {}, []
    root = Path(output) / 'attempts' / f'shard_{shard:02d}'
    for directory in sorted(root.glob('attempt_[0-9][0-9][0-9][0-9]')):
        start = read(directory / 'manifest.start.json')
        require((directory / 'manifest.final.json').is_file(), 'Unfinished attempt requires explicit infrastructure review; do not blindly retry missing rows')
        final = read(directory / 'manifest.final.json')
        contracts.append(start['contract'])
        path = directory / 'rows.jsonl'
        if not path.exists():
            require(not start['request_ids'], 'Missing attempt rows; denominator may not be dropped')
            continue
        require(final['contract'] == start['contract'] and final['raw_sha256'] == sha(path), 'Immutable final attempt evidence changed')
        local_seen = set()
        for index, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            uid = row['unique_id']
            require(uid in expected_ids and uid not in local_seen, 'Unexpected/duplicate attempt request')
            local_seen.add(uid)
            if uid in resolved:
                old = resolved[uid][0]
                require(old.get('generation_error') and old.get('error_kind') in INFRA_ERRORS,
                        'Attempt tried to replace a terminal generated result')
            resolved[uid] = (row, line)
            sources[uid] = {'attempt': str(directory), 'line': index, 'row_sha256': hashlib.sha256(line.encode()).hexdigest()}
        require(local_seen == set(start['request_ids']), 'Attempt does not have one outcome per requested ID')
    require(not contracts or all(c == contracts[0] for c in contracts), 'Scientific contract changed between attempts')
    return resolved, sources
