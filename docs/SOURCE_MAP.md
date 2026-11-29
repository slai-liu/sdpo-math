# Source provenance and implementation map

Audited on 2026-11-29. Historical source paths in this document are relative to the original, read-only experiment project, denoted `SOURCE_ROOT`. They identify evidence; they are not installation paths. Release paths are relative to this repository. Historical results were obtained on Ascend 910C; they do not establish H100 runtime support.

## Frozen upstream

The project used [lasgroup/SDPO](https://github.com/lasgroup/SDPO), commit [`7c457fc1b1f636ae794eb0362ba37d4743b06fbc`](https://github.com/lasgroup/SDPO/commit/7c457fc1b1f636ae794eb0362ba37d4743b06fbc), dated 2026-07-01. Its Git tree is `81deb56c9d5c6c15b52af146265f822227e3a1d4`. This is the fixed SDPO fork of verl, whose `verl/version/version` contains `0.7.0.dev`; its installed package metadata reports `0.7.0.dev0`. This version string does not identify a separate vanilla verl release or commit. The SDPO commit is the authoritative source pin.

The [SDPO paper](https://arxiv.org/abs/2601.20802) is *Reinforcement Learning via Self-Distillation*, submitted 2026-01-28 and revised as v2 on 2026-02-16. The [SRPO paper](https://arxiv.org/abs/2604.02288) is *Unifying Group-Relative and Self-Distillation Policy Optimization via Sample Routing*, submitted 2026-04-02. SRPO includes routing to GRPO and entropy-aware distillation weighting; an errors-only SDPO mask alone does not implement it.

Two local upstream checkouts must be distinguished:

| Historical source | State at audit | Actual use |
| --- | --- | --- |
| `software/distillation_2024_2026/SDPO` | Clean at the pinned commit | `author_source` in the math-study and final normalization-ablation provenance |
| `software/sdpo-author` | Same commit, one modified tracked file | Earlier distributed gates and the original/errors-only 7B pilot |
| `references/author_sdpo_snapshot` | Selected upstream files with checksums | Its manifest explicitly says `snapshot_only_not_executed: true`; it is corroborating evidence, not the executed trainer |

The earlier checkout's sole tracked modification is in the padded, non-fused path of `verl/workers/actor/dp_actor.py`: `logits = output.logits` becomes `logits = output.logits.float()` before temperature normalization. The recorded patch is `configs/environment/verl_ascend_integration.patch`, SHA-256 `4b89ae71e5c48058efb989cccb68f0c809ebc54f52585683176aa283782a0e0b`. Its modified actor file hashes to `caebf7fcb617d8c2e2abe66094b20a9f4b3b7b69b2f5e99dcdff3426b346a16e`. The final math experiments instead select the clean checkout and install a project projection adapter at runtime. A clean upstream Git status therefore does not mean that the experiment executed without project adapters.

The following clean-source hashes were recalculated. Remote raw files for `LICENSE`, the version file, `core_algos.py`, and `dp_actor.py` were also downloaded from the pinned official URL and matched byte for byte. A GitHub API commit request was rate limited; the raw-file verification succeeded.

| File inside the pinned upstream | SHA-256 |
| --- | --- |
| `LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `verl/version/version` | `27bbee83f581fad8661471ffa58a384cc04e1e236cb813cb1f430c68b44018b7` |
| `verl/trainer/ppo/core_algos.py` | `4f949c323f005b4945f1983bdf89a9ddbd53865d0d7511993c37fbe7c47d6903` |
| `verl/workers/actor/dp_actor.py` | `cfb30b67b30f61e63966e84a3bdcc894937e5d9eba0bcc42e6210030c03e7fbd` |
| `verl/trainer/ppo/ray_trainer.py` | `bb7312f2c503e62e219b4d7efc7fde196872eea7f34445430850a1436608a388` |
| `verl/workers/fsdp_workers.py` | `cbb13e80f4df109a6bb5b1771551bf7965b75a2935d5f619d54b871f83c2be80` |
| `README.md` | `776c32dc7a8624a932162867eb18e4c661194d72655ce4bd7b599a514b8604e7` |
| `requirements.txt` | `8291b4bc81bf1a78e71e45cb9c4aea490b654394637dab7fe3864a4ed7429a1d` |

## Executed historical call chain

The final normalization runs use `runs/sdpo_normalization_ablation_v1/src/train_ablation.py` as their entry point, not the subsequently evolving `src/sdpo_math_study/train.py`.

1. `train_ablation.py::main` checks the explicit arm recipe, injects the frozen sibling modules into the import path, installs scoring, precision, optimizer, and normalization adapters, then calls `expanded_train.main`.
2. `expanded_train.py::main` creates the native `ProjectActorRefWorker`, initializes native FSDP1 training, runs `PersistentRollout.prepare`, computes old-policy log probabilities, calls the native actor update, and saves training/teacher/RNG/progress state and HF exports.
3. `expanded_rollout.py::PersistentRollout` synchronizes a Transformers replica from the current actor before generation. The project `rollout_precision.py` replaces it with an FP16 phased replica that can be freed before backward. Full rollout groups are gathered and ordered before teacher construction and rank slicing.
4. `short_rollout.py::payload_from_groups` pads inputs, retains all scheduled trajectories, constructs group rewards/advantages, and calls upstream `RayPPOTrainer._maybe_build_self_distillation_batch`. That upstream helper calls `_collect_solutions_by_uid` and `_get_solution` to create teacher reprompts and the trajectory eligibility mask. The driver does not execute a Ray trainer cluster.
5. `ProjectActorRefWorker` extends upstream `ActorRolloutRefWorker`. The latter delegates to `DataParallelPPOActor.update_policy`, which forwards the student and a detached teacher over aligned response positions and passes student-selected Top-K indices into the teacher forward.
6. Upstream `core_algos.compute_self_distillation_loss` computes forward KL (`alpha=0`), reverse KL (`alpha=1`), or generalized JSD (`0<alpha<1`), with optional student-shared Top-K and tail bucket, detached importance ratios/clipping, rollout correction, token masking, and reduction. The validated math recipe uses `alpha=0.5`, Top-K 100, a tail bucket, and clip 2.0.
7. `measure_update.py::measure` supplies the all-reduced active-token count. For the global arm, `token_aggregation.py::globally_normalized_loss` wraps the actor's imported loss function for one update. The legacy arm leaves that reduction unchanged.
8. `teacher_lifecycle.py` attaches a separate frozen EMA teacher, verifies shard layouts, frees cached full FSDP1 teacher parameters before EMA, updates after the actor's optimizer step, and saves/restores teacher shards and update count. Native actor, optimizer, scheduler, RNG, progress, and FP16 scaler state have separate persistence hooks.

`verl_fsdp_gate.py` sets `rollout.name = 'vllm'` only to satisfy native configuration fields. The worker role is `actor_ref`, so that training path never instantiates a vLLM rollout engine. The executed online generation backend is Transformers. Historical formal benchmark inference separately used vLLM-Ascend.

## Ownership and function classification

| Historical file or group | Classification | Role and treatment |
| --- | --- | --- |
| Upstream `verl/trainer/ppo/{core_algos,ray_trainer,rollout_corr_helper}.py` | Official SDPO/verl | Divergences, IS correction, successful-sibling reprompts; retain the fixed upstream implementation |
| Upstream `verl/workers/{fsdp_workers.py,actor/dp_actor.py}` | Official SDPO/verl | Actor/teacher execution, alignment, accumulation, FSDP and optimizer/checkpoint machinery |
| `runs/sdpo_normalization_ablation_v1/src/expanded_train.py` | Project training driver | Executed fixed-curriculum loop, contracts, resume, monitoring, exports; not an upstream file despite invoking verl |
| `runs/sdpo_normalization_ablation_v1/src/{expanded_rollout,short_rollout}.py` | Project task and rollout integration | Current-policy replicas, deterministic sampling, payload and masks, global group construction, rank slicing, exports |
| `runs/sdpo_normalization_ablation_v1/src/train_ablation.py` | Validated project math/ablation logic | Frozen Math-Verify scoring, behavior log probabilities, explicit normalization mode, fixed recipe checks |
| `runs/sdpo_normalization_ablation_v1/src/{token_aggregation,measure_update}.py` | Validated project normalization and diagnostics | Correct global token weighting and measured per-response effects; preserve legacy semantics too |
| `src/sdpo_math_study/{train,repair}.py` | Project algorithm variants | Clean-demo selection, errors-only routing, role-aligned teacher context, full/prefix reference feedback; current bytes differ from earlier study adapters |
| `src/sdpo_7b_ascend_v1/pilot_worker.py::apply_target_mask` | Validated controlled variant | Original versus errors-only pilot changes only the trajectory distillation mask |
| `src/distributed/teacher_lifecycle.py` | Project correctness/lifecycle extension | EMA reshard/layout protection, independent teacher checkpoints, persisted EMA progress; arithmetic remains upstream EMA |
| `src/distributed/verl_fsdp_gate.py` | Hardware integration and historical gate | Native config creation, rank-local batch conversion and engineering validation; contains NPU-specific configuration |
| `src/sdpo_7b_ascend_v1/{fp16,cpu_adam,rollout_precision,projection}.py` | Ascend memory/precision integration | NPU scaler and synchronization, CPU Adam state, FP16 replicas, response trimming; requires device abstraction for CUDA |
| `src/teacher_distill_sdpo_v1/chunked_policy.py` | Project memory-efficient projection | Response-only LM-head chunks with full-vocabulary FP32 normalizers and shared Top-K; reused by the Ascend projection adapter |
| `runs/sdpo_math_7b_reference_v1/{reference_trials,prefix_trial}.py` | Historical orchestration and task preparation | Sources reference solutions from training data and truncates prefix references; useful semantics, not portable launchers |
| Device reservation, PID recovery, controller loops, course-evidence exporters, plotting/publishing helpers | Historical experiment operations | Evidence sources only; do not treat internal scheduling and machine paths as reusable training requirements |

## Release mapping

The release reorganizes the validated driver around one pinned upstream loss. CUDA uses native upstream student/teacher projection, BF16, and native FSDP execution. Ascend retains the project projection/precision/memory adapters. These are device-specific execution paths around the same upstream SDPO objective, rather than two independently maintained loss implementations. Refactoring and CPU parity checks do not establish H100 runtime equivalence.

| Historical source/function | Release file/function | Preserved responsibility or explicit change |
| --- | --- | --- |
| Frozen `train_ablation.py` and `expanded_train.py::main` | `sdpo_math/train.py::execute` | On-policy update loop, fixed schedule, old/behavior scoring, resume and checkpoint contracts; portable arguments replace experiment environment variables |
| `src/distributed/verl_fsdp_gate.py::build_worker_config` | `sdpo_math/worker.py::build_worker_config` | Pinned native FSDP1 actor/teacher configuration and explicit normalization; backend selected by the release configuration |
| `expanded_rollout.py::PersistentRollout`, with precision replacement | `sdpo_math/rollout.py::CurrentPolicyRollout` | Refresh the current-policy Transformers replica before each generation batch, gather complete groups, and release replica memory before training |
| `short_rollout.py::payload_from_groups`, task-specific payload wrappers | `sdpo_math/batch.py::payload_from_groups` | Build native SDPO reprompts globally before rank slicing; preserve rewards, masks, IDs and behavior log probabilities |
| `short_rollout.py::sampling_seed` | `sdpo_math/rollout.py::sampling_seed` | Deterministic SHA-256-derived seed for each scheduled question |
| `short_rollout.py::export_hf_checkpoint` | `sdpo_math/checkpoint.py::export_hf_checkpoint` | All-rank collection and rank-zero export of actual FP32 master tensors while preserving RNG state |
| `repair.py`, reference schedule preparation, controlled pilot mask | `sdpo_math/feedback.py::verified_demonstrations`, `training_reference` | Explicit classic/errors-only/full-reference/prefix-reference semantics; native versus cleaned demonstration selection is configurable |
| Final ablation `token_aggregation.py::globally_normalized_loss` | `sdpo_math/token_aggregation.py::globally_normalized_loss` | Byte-identical helper, SHA-256 `0af66790f00afd91539a869b017d1fd0baa079c2655bdad8ed8e6fc8f2a31a36` |
| Final ablation `measure_update.py::measure` | `sdpo_math/normalization.py::measure` | Measure native and weighted microbatch losses, derive the global active-token count, and enforce the required static batching contract |
| `src/distributed/teacher_lifecycle.py` | `sdpo_math/teacher_lifecycle.py::ProjectActorRefWorker`, `ema_update_teacher` | Independent frozen teacher, shard-layout safeguards, EMA timing and teacher save/restore |
| `fp16.py`, NPU operations spread through the old driver | `sdpo_math/backend.py::Backend`, `train.py::prepare_worker` | Device detection, synchronization, memory, cache, autocast, distributed initialization and Ascend-only scaler |
| Ascend `projection.py` and reused `chunked_policy.py` | `sdpo_math/projection.py::install_actor_projection`, `sdpo_math/chunked_policy.py::project_response` | Ascend-only response trimming and memory-efficient vocabulary projection; CUDA retains upstream projection |
| Ascend `cpu_adam.py` | `sdpo_math/cpu_adam.py::install_cpu_adam` | Ascend-only CPU Adam state adapter |
| Isolated training grader | `sdpo_math/grader.py::Grader` | Keep the Math-Verify subprocess separate from the Hydra trainer |
| No historical SRPO implementation | `sdpo_math/extension.py::{routing_batch,token_details}` | Observational access to routing inputs and native per-token loss; no GRPO/SRPO joint objective is installed |

`scripts/install_upstream.sh` obtains the fixed commit in an external checkout, applies `upstream/token-details.patch`, verifies source fingerprints, and installs it as the editable verl provider. The patch adds an optional `return_token_details=False` argument to the native loss and a detail-return path after its original computation. The default objective and empty metrics return remain unchanged. Teacher distributions in returned details are detached; entropy is labeled by full vocabulary, shared Top-K plus tail bucket, renormalized Top-K, or sampled-token-only availability. The patch does not add sample routing or entropy-weighted optimization.

The release patch SHA-256 is `1356622707f7b4e9048b80c1d38fa7cf2984ee205cfa2b77944d014adeb780b6`. The patched `core_algos.py` fingerprint checked by `sdpo_math/upstream.py::require_upstream` is `2357afc34fc288819ac58df37f1a0d679392a373b234a1c3c176b3522a4d334c`; the clean historical fingerprint remains `4f949c323f005b4945f1983bdf89a9ddbd53865d0d7511993c37fbe7c47d6903`. The release continues to require the original pinned hashes for `dp_actor.py`, `ray_trainer.py`, and `fsdp_workers.py`. The earlier Ascend `.float()` source patch is recorded as history and is not applied on top of this clean upstream checkout.

## Exact final normalization-source fingerprints

Both `src/` and `code_diff/executed_source/` in the final normalization-ablation directory contain matching bytes for these files. The four run contracts record the same train-adapter hash.

| File under `runs/sdpo_normalization_ablation_v1/src/` | SHA-256 |
| --- | --- |
| `train_ablation.py` | `fd0e43ebf89cbe2a2a0ca9d205a3798922e8cf3f042bbc93f9ed2a0929017478` |
| `expanded_train.py` | `bbdf6fd01e8c61aefb12d8441a840a7885172e775b9771d8b174e7b6e12427a2` |
| `expanded_rollout.py` | `d40aacb8f5218066184a9b3ef67b87717cc874f252e0838b10f1ee7130b3ed1b` |
| `short_rollout.py` | `be62bf45d974865bf62bad47ebadf3cab2ed0e77a186f35233d3ffc171293a40` |
| `token_aggregation.py` | `0af66790f00afd91539a869b017d1fd0baa079c2655bdad8ed8e6fc8f2a31a36` |
| `measure_update.py` | `0e9c41e6ed60c804c234d94346565d16699308ac035c787212683b711cd21df3` |

| Run | Seed | Explicit mode | Recipe SHA-256 |
| --- | --- | --- | --- |
| A42 | 42 | `legacy_microbatch` | `8af7aa0bc9942ac93dabdd7527e1ac1a83693cea9d253f21a1c4922b06df93cb` |
| A1729 | 1729 | `legacy_microbatch` | `91d0b010735464fcc4784aab1a22fc32cf2f0d10f2be31cefe05aa255ebda0e6` |
| B42 | 42 | `global_active_token` | `d4825ecb32f879bbbe3daea8bdc3253bc2343f01c9626ad38a4dfbb1b044d54f` |
| B1729 | 1729 | `global_active_token` | `f48b97d7f27dfcd26bf7eeca8c91c7f135a5a4bf5585be37f555711bdc7d7b47` |

For equal rank-local scheduled response counts, one response per microbatch, one PPO epoch and one minibatch per update, legacy reduction is the scheduled-response mean of per-response active-token means, with inactive responses contributing zero. Global reduction is the sum over all active tokens divided by their global count. The multiplier `scheduled_responses * micro_active_tokens / max(global_active_tokens, 1)` cancels the native accumulation and rank averages. All-zero batches still take the finite native optimizer/EMA path. Neither mode silently removes scheduled trajectories.

## Historical variants and source drift

| Experiment family | Actual implementation/contract | Distinction |
| --- | --- | --- |
| `sdpo_math_study_v1` and completed v2 runs | Math adapter SHA `5f91e59b781295568d7dd15004e389fe3f3031e9b0fffe443e497080ca8dafa8`; frozen as `runs/sdpo_normalization_ablation_v1/configs/historical_sources/math_train.py` | Classic sibling-only feedback; v2 7B uses shortest complete demonstration selection. Absence of a `normalization` contract field does not imply global normalization |
| `sdpo_7b_ascend_v1/pilot_fp16_v1/{original,errors_only}` | Seed 42, 2 ranks, 16 updates, global 8 responses, 4 rollouts per prompt, microbatch 1, LR `1e-6`, temperature `0.8`, response cap 16384 | Errors-only is exactly `upstream_mask & ~correct`. No clean-demo/median modification and no global-token wrapper; legacy reduction. CPU AdamW, weight decay 0, no warmup |
| `sdpo_math_study_v3` and `sdpo_math_7b_targeted_v1` | Repair configurations and recorded adapter hashes identify each revision | Later 7B errors-only variants additionally require a correct EOS-ended demonstration with a box and no courtesy opening, choose the median-length eligible demo, and enable the global-token wrapper. These are not the earlier controlled mask-only ablation |
| `sdpo_math_7b_reference_v1/missing` | `errors_only=true`, `train_reference='missing'` | Verified training reference fills failed trajectories without eligible sibling feedback. The directory `rejected_before_first_update` is an unsuccessful attempt, not a trained checkpoint |
| `sdpo_math_7b_reference_v1/all` | `train_reference='all'`, `errors_only=false`, role-aligned context; adapter SHA `2eb5fdcec7c42016e862d07924d0f4bef0c2c07419b1164da2e990b1c2f29b3f` | Every trajectory receives a full training reference; successful-sibling selection is deliberately suppressed. This is reference-augmented SDPO |
| `sdpo_math_7b_reference_v1/prefix` | Same adapter hash and routing as full reference, different prepared schedule | `prefix_trial.py` takes training-solution text before its final `\\boxed` or `\\fbox` marker. Earlier answer appearances remain. This is not an answer-free or student-generated reference |
| `sdpo_normalization_ablation_v1` | Frozen executable source and explicit A/B recipes above | Final controlled normalization comparison; prioritize its semantics and checks over evolving helper defaults |

Current `src/sdpo_math_study/train.py` hashes to `2eb5fdcec7c42016e862d07924d0f4bef0c2c07419b1164da2e990b1c2f29b3f`, and `repair.py` to `f7b2f32c3fc9e121e82db76c942cd1c02c59cb97eedac85c03ea6f3306688fbf`. In that current adapter, a non-null `repair` object activates global token normalization; an unrepaired arm retains legacy reduction. The normalization label must be reconstructed from executed code when it is absent from old provenance.

Current `pilot_worker.py` hashes to `8b4f5fd4163068dd445ba313c769040acdaf1397ff4908a4566d06bb2e7f6072`; the controlled pilot recorded `40d9cf6ae3c05fd9cd3189e163b497179f5156671a4fa758bbac54cb4d7308d4`. Current `rollout_precision.py` hashes to `fbc7826df6710378e5cc8298699987f58246941e34867223594a2915dedf7e39`; that pilot recorded `bf68669981d47acfa17e53aa4d47e0ffc01d5dab6760a54534cdcb4bd634cd33`. Preserve these differences; do not claim the latest helpers are byte-identical historical replay.

The pilot's inherited `parameters.forward` field says BF16, while its explicit `forward_dtype` says FP16. Its scaler/configuration path confirms FP16. This is an inherited provenance inconsistency, not evidence for two simultaneously used forward precisions. Raw evidence should remain unaltered.

## Observed Ascend dependencies

`configs/environment/distributed_manifest.json`, the two local package metadata trees, and run provenance were inspected without changing either environment. The historical training environment is Linux aarch64, Python **3.11.15**, **CANN 9.1.0**, driver **25.2.1**, HCCL, and native FSDP1. The dependency manifest is evidence of installed versions; it is not a portable wheel bundle.

| Package | Observed training version |
| --- | --- |
| PyTorch | `2.10.0` |
| torch-npu | `2.10.0.post4` |
| Transformers | `4.57.6` |
| verl | `0.7.0.dev0`, editable SDPO checkout at the pin above; runtime path overridden for math runs |
| Accelerate / PEFT | `1.10.1` / `0.17.1` |
| NumPy / pandas / PyArrow | `1.26.4` / `3.0.6` / `21.0.0` |
| datasets / torchdata | `4.8.4` / `0.11.0` |
| Ray / TensorDict | `2.53.0` / `0.10.0` |
| Hydra / OmegaConf | `1.3.2` / `2.3.1` |
| Math-Verify | `0.9.0` |
| latex2sympy2_extended | `1.11.0` |
| antlr4-python3-runtime / SymPy | `4.9.3` / `1.14.0` |
| safetensors / huggingface-hub | `0.8.0` / `0.36.2` |

No vLLM, vLLM-Ascend, Triton, or SGLang package was installed in the dedicated training environment. Its torch wheel has recorded SHA-256 `3282d9febd1e4e476630a099692b44fdc214ee9bf8ee5377732d9d9dfe5712e4` and is an aarch64 wheel; do not reuse it for x86 CUDA.

The effective mathematical scorer is isolated from the trainer. `src/sdpo_7b_ascend_v1/grader.py::Grader` starts a subprocess that initializes `envs/math500-grader-deps`, whose metadata reports Math-Verify `0.9.0`, latex2sympy2_extended `1.11.0`, ANTLR `4.13.2`, and SymPy `1.14.0`. The trainer retains ANTLR `4.9.3` for Hydra. The separate OlympiadBench grading overlay has SymPy `1.12` and ANTLR `4.11.0`. A single merged requirements file would erase this runtime separation.

The separate shared benchmark inference environment currently reports PyTorch `2.10.0`, torch-npu `2.10.0`, Transformers `4.57.6`, vLLM `0.23.0+empty`, and vLLM-Ascend `0.23.0`. The last three are editable installs. Current vLLM checkout commit is `0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`, with a modified `requirements/common.txt`; this current inspection alone does not establish the checkout state for every historical evaluation. It must not be presented as a pristine released vLLM package or merged into the training environment lock. Separate grader overlays used by individual benchmark workers must also retain their own contracts.

The [pinned upstream installation instructions](https://github.com/lasgroup/SDPO/blob/7c457fc1b1f636ae794eb0362ba37d4743b06fbc/README.md) describe Python 3.12.3 and an H100 local option with PyTorch 2.5.1/CUDA 12.4. The same commit's core requirements pin Transformers 4.57.1, TensorDict 0.10.0, Math-Verify 0.8.0, and other versions different from this project's Ascend stack. Its `requirements-full.txt` includes NGC aarch64 CUDA 13.1 internal/local wheels. These files are historical installation references, not proof of a resolved or H100-tested release environment. CUDA requirements and their actual validation status must be documented separately.

## License and distribution boundary

The pinned [upstream code license](https://github.com/lasgroup/SDPO/blob/7c457fc1b1f636ae794eb0362ba37d4743b06fbc/LICENSE) is Apache-2.0. The inspected upstream tree has a root `LICENSE` and no root `NOTICE`. Existing file notices must remain: for example, `core_algos.py` names Bytedance and the HuggingFace Team; `dp_actor.py` additionally names the SGLang Team and ModelBest. Do not replace these notices with project-only authorship.

When distributing upstream-derived files or patches, include the Apache license, preserve applicable copyright/attribution notices, and prominently identify modifications. If additional upstream material has a NOTICE, preserve applicable notices from it. External dependency and dataset licenses apply independently; the SDPO code license does not license model weights, datasets, papers, benchmark answers, or private evidence archives. This source audit does not authorize redistribution of any of those artifacts.

Project task logic, diagnostics, normalization adapters, lifecycle fixes, and hardware wrappers are identified above as project contributions. Calling an upstream function does not make a project driver an upstream file; wrapping an upstream function does not transfer its authorship. Any chosen repository license must preserve the upstream distribution terms.
