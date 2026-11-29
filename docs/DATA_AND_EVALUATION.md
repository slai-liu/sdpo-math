# Data and evaluation reproduction

The release contains preparation code, immutable source URLs, SHA256 fingerprints,
and aggregate training-probe counts. It contains no dataset questions, solutions,
model completions, or model weights. All commands below run from the repository
root. Change the three destination variables to suit your machine.

## Source identity and distribution

| Use | Repository and immutable revision | Subset and rows | Published license information |
| --- | --- | --- | --- |
| Training source | `EleutherAI/hendrycks_math@21a5633873b6a120296cce3e2df9d5550074f4a3` | All seven subject configurations, official `train`, 7,500 rows | MIT declared in the [pinned card](https://huggingface.co/datasets/EleutherAI/hendrycks_math/blob/21a5633873b6a120296cce3e2df9d5550074f4a3/README.md). |
| Formal MATH-500 | `HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | `test.jsonl`, all 500 rows | The [pinned card](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/blob/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/README.md) does not state a license; no redistribution permission is inferred. |
| Formal AMC23 | `math-ai/amc23@80815d37005feb82cd7f8fbc6901d5d3eff43057` | `test`, 40 free-response questions | The [pinned card](https://huggingface.co/datasets/math-ai/amc23/blob/80815d37005feb82cd7f8fbc6901d5d3eff43057/README.md) does not state a license; no redistribution permission is inferred. |
| Formal OlympiadBench | `Hothan/OlympiadBench@91184b52131e7fc9455fef848035173aea8cc01a` | `OE_TO_maths_en_COMP`, all 674 rows, held out despite the HF split name `train` | Apache-2.0 declared in the [pinned card](https://huggingface.co/datasets/Hothan/OlympiadBench/blob/91184b52131e7fc9455fef848035173aea8cc01a/README.md). |
| Olympiad prompt and grader code | `OpenBMB/OlympiadBench@ba5b26a7e2849940b598a9159c1190daa2b9175f` | Exact historical evaluator, judge, and MathJudger source files | [MIT license](https://github.com/OpenBMB/OlympiadBench/blob/ba5b26a7e2849940b598a9159c1190daa2b9175f/LICENSE), downloaded alongside those external files. |

Review source terms before downloading or redistributing content. The downloader
retrieves public, pinned publisher URLs into the selected local directory; it
does not grant additional rights or access gated content. Dataset license
declarations are recorded as publisher metadata, not a claim about every original
contest problem. No dataset content is included in this repository.

`data_tools/sources.json` records every raw-file URL and checksum.
`data_tools/fingerprints.json` records normalized file and schedule checksums.
`data_tools/historical_selection.json` records the 12 gold-parser exclusions and
aggregate training-source probe coverage used for historical scheduling.

AMC23 is the 40-question Qwen2.5-Math/math-ai free-response subset: 22 AMC12A and
18 AMC12B questions. It is not the full 50-question 2023 contest or the 83-question
2022/2023 AIMO collection. Preserve wording, signed integer answers, source row
order, and IDs. Do not reconstruct multiple-choice options. The historical audit
matched all 40 IDs, URLs, questions, and answers against
`QwenLM/Qwen2.5-Math@a45202bd16f1ec06f433442dc1152d0074773465`.

## Download and prepare

The pinned CPU preparation dependencies are separate from the training runtime.
The official Olympiad prompt renderer imports `tqdm`; it never receives the gold
answer or worked solution when constructing the model prompt.

```bash
SDPO_DATA="$PWD/data"
SDPO_EVAL="$PWD/eval"
SDPO_GRADERS="$PWD/.grader-deps"

python -m pip install -r data_tools/requirements.txt
python -m data_tools.download --output "$SDPO_DATA/raw"
python -m data_tools.benchmarks --raw-dir "$SDPO_DATA/raw" --output "$SDPO_DATA/benchmarks"
python -m data_tools.prepare --raw-dir "$SDPO_DATA/raw" --benchmarks "$SDPO_DATA/benchmarks" --output "$SDPO_DATA/study"
```

All preparation outputs must be new files/directories. Existing downloaded files
are checksum-verified and reused. No network lookup resolves `main` or a mutable
revision. To retrieve selected sources, add `--groups math math500 amc23
olympiadbench` with the desired groups.

The canonical split is reconstructed from the official MATH training source:

| File | Rows | SHA256 |
| --- | ---: | --- |
| `study/train.jsonl` | 6,919 | `ba3dc9e767fd1b31b89e5b1070aaa4749e2e67e1cbddd38bfada1977d8251568` |
| `study/development.jsonl` | 500 | `33f8e2cedfa3ed2a7d580aefc4ffbe62dfcbfad55689f5b82b8f664cc4fd3612` |
| `study/probe.jsonl` | 64 | `682be409f6d30804ff8a37b8e8a408ce09e9edcd595afe6c5ab9d5fadd96bd46` |
| `benchmarks/math500.jsonl` | 500 | `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` |
| `benchmarks/amc23.jsonl` | 40 | `b422431c7711ae12e8342f8a326cc8c008e45a36163b2beea1d6cbb5954cd9e4` |
| `benchmarks/olympiadbench.jsonl` | 674 | `db6d823712565210f2c68418cfa80d4575b740296f86b8e9d10051e9f56f41fa` |

The independent **MATH Dev-500** is `study/development.jsonl`, sampled from MATH
training-source clusters for checkpoint selection/monitoring. Formal **MATH-500**
is `benchmarks/math500.jsonl`, with a different source split and fingerprint.
They are never interchangeable. The 64-row probe is another reserved
training-source split used for feedback and sampling diagnostics.

Preparation preserves the original `src/sdpo_math_study/prepare.py` logic:

1. Extract the last balanced `boxed`/`fbox` label and require a level from 1 to 5.
2. Normalize NFKC text, `dfrac`/`tfrac` aliases, and whitespace, preserving case.
3. Quarantine exact and character-4-gram Jaccard neighbors at threshold 0.90
   against all three formal benchmarks.
4. Remove remaining exact training duplicates; cluster lexical near neighbors
   with connected components. Keep every member of a reserved development/probe
   cluster out of optimization training.
5. Select representatives using the original subject/level stratification and
   SHA256 salts under `math-study-v1`.

The 7,500 input rows have one disposition each: 6,919 train, 500 development,
64 probe, six invalid, seven formal-test neighbors, two exact training duplicates,
and two other members of reserved clusters. `overlap_audit.json` records IDs and
neighbor evidence locally. This is a lexical duplicate audit; semantic
equivalence and pretraining contamination are not certified. Historical short
64-row and expanded 2,048-row pilots used earlier exact-match-only audits; the
release's canonical reconstruction uses the later audited study split.

Canonical training rows contain `unique_id`, `problem`, `answer`, `subject`,
`level`, and `source`. Source metadata includes the raw train shard, immutable
revision, original row index, and parquet checksum. The default rows contain no
worked solution. The answer is for outcome verification.

## Fixed scheduling and privileged references

Both classic schedules reproduce the final normalization ablation's question
order. Twelve additional unparsed training gold labels are excluded from the
6,919-row canonical train split, leaving 6,907 eligible questions. Sampling uses
distinct questions without replacement. Training must consume the JSONL rows in
order and batch consecutive groups of `questions-per-batch`.

```bash
python -m data_tools.schedule --train "$SDPO_DATA/study/train.jsonl" --output "$SDPO_DATA/schedules/classic_42.jsonl" --seed 42 --steps 20 --questions-per-batch 32
python -m data_tools.schedule --train "$SDPO_DATA/study/train.jsonl" --output "$SDPO_DATA/schedules/classic_1729.jsonl" --seed 1729 --steps 20 --questions-per-batch 32
```

Classic order sorts SHA256(`math-sdpo-study:<seed>:<unique_id>`) and takes the
first 640 rows for 20 updates of 32 questions. Result checksums are
`8bc065e5332eb2eae8971e90aaa5d43efab3018d1fb8c9dc8d54a41f342c3d84`
(42) and `12c6819a58276faa2767c68eeafb112e0e24700460accc80e230e5b805f07f95`
(1729). The output manifest records counts, seed, strategy, and input/output
checksums. Different budgets are deterministic extensions.

Difficulty sampling preserves `study.py:prepare_difficulty`: smooth each level's
mixed-success rate with ten groups at the overall mixed rate, focus on the best
two levels, retain 35% unconditional coverage, and hash-interleave. The supplied
coverage comes from the reserved training-source probe with eight rollouts per
question, separately for each model. It uses no formal benchmark outcomes.

```bash
python -m data_tools.schedule --train "$SDPO_DATA/study/train.jsonl" --output "$SDPO_DATA/schedules/difficulty_42_15b.jsonl" --seed 42 --strategy difficulty --model-label qwen15b
python -m data_tools.schedule --train "$SDPO_DATA/study/train.jsonl" --output "$SDPO_DATA/schedules/difficulty_1729_15b.jsonl" --seed 1729 --strategy difficulty --model-label qwen15b
python -m data_tools.schedule --train "$SDPO_DATA/study/train.jsonl" --output "$SDPO_DATA/schedules/long_1729_7b.jsonl" --seed 1729 --strategy long --model-label qwen7b --steps 96 --questions-per-batch 16
```

Seed-42 difficulty schedules reproduce the historical files for both models.
Seed-1729 difficulty schedules are a deterministic extension using the archived
seed-42 probe rates, not a claim of a historical trained run; supply a new
training-source `--coverage` JSON with per-level `groups` and `mixed` counts to
change that evidence. `--strategy long` preserves `long_study.py:schedule`:
weighted fair scheduling across level and subject, the historical model-specific
level weights, and deterministic interleaving for both seeds.

To give a teacher a source-author worked solution, opt in explicitly:

```bash
python -m data_tools.schedule --train "$SDPO_DATA/study/train.jsonl" --output "$SDPO_DATA/schedules/reference_42.jsonl" --seed 42 --steps 20 --questions-per-batch 32 --reference complete --raw-dir "$SDPO_DATA/raw"
```

`--reference complete` joins `train_reference` and `train_reference_kind=complete`
after checking the raw shard checksum, train source split, row identity, problem,
and extracted answer. Use this complete input for either the trainer's full
reference or final-box-prefix variant; the trainer applies its selected context
transformation. These are privileged source-author annotations, not successful
student-generated sibling responses. Classic SDPO should use the default
`--reference none`.

The optional data transformation `--reference prefix` produces
`train_reference_kind=prefix`, preserving the historical substring before the
last `boxed`/`fbox` marker. Earlier occurrences of the answer remain. Consumers
must honor the kind field to prevent trimming twice or treating a prefix as a
complete solution. Reference-bearing schedules have their own fingerprints;
canonical default rows and classic hashes remain unchanged. The later targeted
7B curricula also used archived rollout-history buckets; the generic scheduling
commands above do not claim to regenerate those outcome-conditioned schedules.

## Grading dependencies

Use fresh CPU grading processes with separate dependency directories. Their
ANTLR and SymPy versions differ and must not be mixed in one interpreter.

```bash
python -m pip install --target "$SDPO_GRADERS/mathverify" -r evaluation/requirements-mathverify.txt
python -m pip install --require-hashes --target "$SDPO_GRADERS/olympiad" -r evaluation/requirements-olympiad.txt
```

The historical scalar grader uses Math-Verify 0.9.0, latex2sympy2-extended 1.11.0,
ANTLR 4.13.2, and SymPy 1.14.0. `evaluation.mathverify_compat.score_one(gold,
completion)` preserves exact whitespace-cleaned boxed equality plus historical
Math-Verify parsing/equivalence. A missing answer box is reported and still
allows the original whole-completion parser. AMC numerical answers use this
same scalar grader, not a multiple-choice-letter or percentage-scaling scorer.

OlympiadBench uses the pinned official inference MathJudger with SymPy 1.12,
ANTLR 4.11.0, and mpmath 1.3.0. The adapter preserves official answer extraction,
argument order, precision, tuple behavior, percentage handling, and the
whole-string `final_answer[0]` semantics. A list of components is not treated as
alternative acceptable answers. All 674 rows remain in the denominator,
including the known official wrapped-gold parsing issue at source ID 2349.
Each official grading call runs in a persistent spawned CPU process with a
parent-enforced 30-second deadline. A timed-out question is counted incorrect,
the child is killed, and the next question gets a fresh child; that question is
not retried or excluded.

## Generate, grade, and compare

Use a separate inference environment. On NVIDIA, the proposed isolated wheel
set is vLLM 0.20.1 with its bundled CUDA 12.9 PyTorch dependencies. Check the
local driver against the [vLLM installation reference](https://docs.vllm.ai/en/v0.20.1/getting_started/installation/gpu/).
This proposed inference stack has no H100 runtime result in this release.

```bash
python3.11 -m venv .venv-h100-eval
PYTHON="$PWD/.venv-h100-eval/bin/python" bash environments/cuda/install_evaluation.sh
```

Use the new interpreter for generation, and keep the CPU grader environments
separate. Use your site's matched vLLM-Ascend stack for Ascend generation.

The portable vLLM generation driver retains the historical scientific protocol:
Qwen system prompt, shared chat-template rendering with generation prompt,
BF16, TP1, greedy `n=1`, temperature 0, `top_p=1`, `top_k=-1`, repetition penalty
1, seed 42, stop IDs `[151645,151643]`, 16,384 maximum output tokens, model
length 32,768, batch size 8, eager execution, and no prefix caching. MATH/AMC use
the exact historical step-by-step user instruction. Olympiad uses the pinned
official metadata instruction plus the unchanged question, with no gold or
solution. Contracts record per-ID user-prompt hashes and source fingerprints.

```bash
python -m evaluation.generate --model Qwen/Qwen2.5-1.5B-Instruct --model-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --label original --dataset "$SDPO_DATA/benchmarks/math500.jsonl" --dataset-name math500 --expected-count 500 --dataset-sha256 35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132 --output "$SDPO_EVAL/math500/original" --dry-run

# On an installed accelerator inference runtime, remove --dry-run to generate.
# A local exported checkpoint path can replace the Hub model and revision.

python -m evaluation.grade_benchmark --dataset "$SDPO_DATA/benchmarks/math500.jsonl" --dataset-name math500 --expected-count 500 --dataset-sha256 35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132 --results "$SDPO_EVAL/math500/original" --label original --grader-deps "$SDPO_GRADERS/mathverify"

python -m evaluation.grade_benchmark --dataset "$SDPO_DATA/benchmarks/amc23.jsonl" --dataset-name amc23 --expected-count 40 --dataset-sha256 b422431c7711ae12e8342f8a326cc8c008e45a36163b2beea1d6cbb5954cd9e4 --results "$SDPO_EVAL/amc23/original" --label original --grader-deps "$SDPO_GRADERS/mathverify"

python -m evaluation.grade_benchmark --dataset "$SDPO_DATA/benchmarks/olympiadbench.jsonl" --dataset-name olympiadbench --expected-count 674 --dataset-sha256 db6d823712565210f2c68418cfa80d4575b740296f86b8e9d10051e9f56f41fa --results "$SDPO_EVAL/olympiadbench/original" --label original --grader-kind olympiad --grader-deps "$SDPO_GRADERS/olympiad" --official-source "$SDPO_DATA/raw/olympiadbench/official_source"

python -m evaluation.pairs --candidate "$SDPO_EVAL/math500/sdpo" --reference "$SDPO_EVAL/math500/original" --output "$SDPO_EVAL/math500/paired.json"
```

Run generation for each dataset/model before the corresponding grading command.
For independent TP1 workers, set device visibility using the inference backend's
normal environment variables and pass `--num-shards N --shard-index I` for each
`I` from 0 to N-1, sharing one output directory and one unchanged contract. The
historical formal evaluation used 16 shards; the portable default is one.
No worker writes over an existing shard. Use a fresh output directory for a new
evaluation. There are no automatic accuracy-based retries.

`--max-new-tokens 256` is a labeled generation smoke check. Formal comparisons
use 16,384. `--dry-run` checks dataset identity and prints the contract without
importing vLLM or loading a model. The portable CUDA path has CPU/static checks;
no H100 generation or training was performed for this release. Historical
published scores were obtained on Ascend 910C. Compare future models using one
common hardware/backend/protocol rather than treating H100 scores as identical
to historical Ascend measurements.

Grading writes `graded.jsonl`, `summary.json`, `errors.jsonl`, and
`truncated_cases.jsonl`. The summary includes accuracy, complete denominator,
generation/grading errors, length truncations, missing boxes, and subject/level
breakdowns. Missing canonical predictions become explicit incorrect rows.
Prediction IDs, source questions, gold answers, row positions, and model labels
are checked. Both grading and generation errors count incorrect.

Pairing requires identical question IDs, problem/gold content, rendered prompts,
prompt token counts, inference contracts, and grader contracts. It reports both
correct, gained, lost, both incorrect, each accuracy, and the accuracy difference
in percentage points. The confidence interval preserves the historical paired
question bootstrap: seed 42, 4,000 resamples, sorted indices 100 and 3,899.
Generation/grading errors cause pairing to stop by default; `--allow-errors`
explicitly includes their already-incorrect outcomes after inspection.

## CPU validation and provenance

```bash
python -B -m unittest discover -s tests -p 'test_data_eval*.py' -v

# Enable actual pinned grader integration tests, still CPU only:
SDPO_MATHVERIFY_DEPS="$SDPO_GRADERS/mathverify" SDPO_OLYMPIAD_DEPS="$SDPO_GRADERS/olympiad" SDPO_OLYMPIAD_SOURCE="$SDPO_DATA/raw/olympiadbench/official_source" python -B -m unittest discover -s tests -p 'test_data_eval*.py' -v
```

CPU release validation rebuilt all six benchmark/study JSONL files with exact
historical checksums; reproduced classic schedules for both seeds, difficulty
schedules for both models at seed 42, and four 96-update long schedules for both
seeds/models; checked complete/prefix reference joins; and compared seven scalar
and eleven Olympiad scoring cases against the historical graders, with identical
result dictionaries. No accelerator module was imported by those grading cases.
The optional integration tests also exercise missing predictions, truncation,
missing boxes, and a complete denominator using synthetic examples.

Release preparation/evaluation modules adapt project-authored historical code:

| Release path | Historical relative source | Retained behavior |
| --- | --- | --- |
| `data_tools/prepare.py` | `src/sdpo_math_study/prepare.py` | Split, exact/near-duplicate audit, representative selection |
| `data_tools/benchmarks.py` | `references/baseline_suite_v1/amc/prepare_amc23.py`, `references/baseline_suite_v1/olympiad/normalize_olympiad.py` | Exact subset normalization and byte serializers |
| `data_tools/schedule.py` | `src/sdpo_math_study/study.py`, `long_study.py`, final ablation `scripts/train_pipeline.py`, reference `reference_trials.py`/`prefix_trial.py` | Fixed schedules, level sampling, privileged train-reference joins |
| `evaluation/generate.py`, `common.py` | `src/baseline_suite_v2_long16k/benchmark_worker.py`, `common.py` | Prompt and BF16 greedy 16K contracts; configurable paths and backend-neutral launch |
| `evaluation/grade_benchmark.py`, `mathverify_compat.py`, `olympiad_adapter.py` | Same filenames under `src/baseline_suite_v2_long16k/` | Historical grading, timeout and denominator semantics |
| `evaluation/pairs.py` | `src/sdpo_math_study/long_evaluate.py` | Matched differences and paired bootstrap, with explicit four-cell counts |

The official Olympiad sources are fetched separately, checksum-checked, and
loaded from the operator-selected directory. They are not copied into this
release's project-authored Python modules.
