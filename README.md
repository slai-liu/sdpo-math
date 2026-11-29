# SDPO Math

A reproducible mathematical reasoning baseline for Qwen2.5-1.5B-Instruct
and Qwen2.5-7B-Instruct. The historical runs used Ascend 910C.
The release supplies a shared FSDP1 training entry point for Ascend and CUDA,
data and evaluation tools, aggregate experiment records, and extension points
for a future H100 SRPO study.

## Relationship to official SDPO

Training uses the native actor and objective from
[lasgroup/SDPO](https://github.com/lasgroup/SDPO) at
[`7c457fc1b1f636ae794eb0362ba37d4743b06fbc`](https://github.com/lasgroup/SDPO/commit/7c457fc1b1f636ae794eb0362ba37d4743b06fbc),
including its vendored verl `0.7.0.dev`. The install script fetches this
pinned checkout. The project adds mathematical rollout grading, train-source
feedback, checkpoint audit and export tools, two normalization modes, and an
opt-in native loss observation patch.

## Training variants

| Setting | Teacher feedback |
| --- | --- |
| `classic` | Verified online success from the same prompt, excluding the response being distilled |
| `errors_only` | Same-prompt online success, with failed responses eligible for distillation |
| `reference_full` | Complete, verified-source training solution |
| `reference_prefix` | Training solution up to the final answer box |

All variants use a same-model EMA teacher. The `normalization` option is
required. `legacy_microbatch` preserves the historical per-response
microbatch semantics when microbatch size is one. `global_active_token` uses
the distributed active-token denominator. See the [implementation](docs/IMPLEMENTATION.md)
for exact options and the source of each component.

## Repository structure

| Path | Contents |
| --- | --- |
| `sdpo_math/` | Shared torchrun training driver, rollout, feedback, EMA, checkpoint, diagnostics, and routing interfaces |
| `upstream/`, `scripts/` | Pinned SDPO revision, license, opt-in patch, installer and smoke receipt checker |
| `environments/`, `configs/` | Separate CUDA and Ascend installation paths and explicit recipes |
| `data_tools/`, `evaluation/` | Dataset acquisition, fingerprinting, deduplication, scheduling, BF16 16K generation, scoring and paired comparisons |
| `results/` | Historical Ascend records, evaluation contracts, diagnostics and missing-result entries |
| `tests/`, `docs/` | CPU tests, reproducibility instructions, source mapping and H100/SRPO handoff |

## Installation and quick start

For NVIDIA H100, create a Python 3.11 virtual environment and run
`bash environments/cuda/install.sh` from the repository root. The proposed
stack uses PyTorch 2.10.0 with CUDA 12.8, NCCL, Transformers rollouts and
BF16. Start with the [H100 smoke test and resume check](docs/H100_SMOKE_TEST.md).
The release has CPU and static CUDA compatibility checks. CUDA runtime,
package installation on H100, and H100 performance remain unverified.

For Ascend 910C, activate your dedicated CANN/PyTorch environment and run
`bash environments/ascend/install.sh`. See the
[Ascend environment instructions](environments/ascend/README.md) for the
versions used by historical runs and the release device setup.

The [data guide](docs/DATA_AND_EVALUATION.md) gives exact download and
preparation commands, deterministic seed-42/1729 schedules, and the isolated
Math-Verify environment. After preparation, validate a formal training
command without loading any model or accelerator.

```bash
python -m sdpo_math.launch --config configs/h100-classic-1.5b.yaml \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --model-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --data data/schedules/classic_42.jsonl \
  --output outputs/h100-classic-42 --gpus 8 --gpus-per-node 8 --dry-run
```

Use the same command without `--dry-run` after the smoke test, with your
allocated device count. CLI options override recipe values, including learning
rate, seed, number of rollouts, batch and microbatch sizes, EMA rate, and
response cap. Native checkpoints and the final HF export are written inside
the chosen output directory.

## Evaluation and reproducibility

Evaluate MATH-500, AMC23 and the fixed 674-question English competition-math
OlympiadBench split with the same chat template, greedy decoding and 16,384
completion-token cap. The separate MATH Dev-500 comes from MATH training-source
clusters. The [data and evaluation guide](docs/DATA_AND_EVALUATION.md) documents
the inference model and backend options and the immutable evaluation
fingerprints. [Reproducibility](docs/REPRODUCIBILITY.md) gives the CPU verification
procedure and the historical/runtime validation boundary.

## Selected Ascend 910C results

All entries below are formally evaluated historical runs. The full records,
individual run contracts and negative results are in [results](results/README.md).

| Model and run | MATH-500 | AMC23 | OlympiadBench |
| --- | ---: | ---: | ---: |
| 1.5B historical original | 280/500 | 15/40 | 131/674 |
| 1.5B Classic, seed 42, step 20 | 292/500 | 17/40 | 145/674 |
| 7B historical original | 385/500 | 22/40 | 275/674 |
| 7B full reference, seed 42, step 16 | 386/500 | 23/40 | 284/674 |
| 7B full reference, seed 1729, step 16 | 384/500 | 23/40 | 273/674 |

The 1.5B loss normalization ablation records both seeds in
`results/normalization_benchmarks.csv` and uses its frozen rerun baseline.
Historical 7B prefix evidence is development-only. Missing formal results stay
explicitly marked in `results/missing_results.csv`. Remeasure the original and
trained models under a common H100 inference stack before comparing across
algorithms or hardware.

## Extending to SRPO

The [SRPO extension guide](docs/SRPO_EXTENSION.md) identifies the real actor
insertion point, prompt and response identities, group advantages, eligibility
and response masks, detached teacher distribution, student log probabilities,
and token-level distillation loss. The exposed entropy labels distinguish full
vocabulary, sparse Top-K and coarse Top-K plus tail. The joint SRPO objective
remains the downstream research task.

## Limitations, citations and acknowledgements

The release supports text-only Qwen-style prompt and rollout semantics.
Exact resume requires the same FSDP1 topology and software. The release
changes the execution path across hardware. Past results are evidence for the
historical Ascend jobs. Dataset downloads and model weights have independent
distribution terms. See [NOTICE](NOTICE) and [source ownership](docs/SOURCE_MAP.md).

- Hübotter et al., *Reinforcement Learning via Self-Distillation*,
  [arXiv:2601.20802](https://arxiv.org/abs/2601.20802).
- Li et al., *Unifying Group-Relative and Self-Distillation Policy Optimization
  via Sample Routing*, [arXiv:2604.02288](https://arxiv.org/abs/2604.02288).
- Acknowledgements to the official SDPO and verl contributors, Qwen, and the
  dataset and grading-tool authors credited in the source map and data guide.
