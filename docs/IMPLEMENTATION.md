# Implementation

## Shared training path

1. `sdpo_math/launch.py::command` validates the total device count and launches one
   worker per local device. `sdpo_math/backend.py::Backend` selects device, dtype,
   collective backend, RNG, autocast, memory queries, and the Ascend extensions.
2. `sdpo_math/worker.py::build_worker_config` composes the fixed upstream Hydra
   configuration. The release uses native FSDP1, one static minibatch per rank,
   one PPO epoch, FP32 optimizer masters, and a constant schedule after warmup.
3. `sdpo_math/rollout.py::CurrentPolicyRollout.prepare` copies the current student
   into a rank-local Transformers replica for each update. The group seed is
   SHA256(`<seed>:<unique_id>`) modulo 2³¹. The generator records log probabilities
   under the actual sampling distribution and scores the responses in an isolated
   CPU Math-Verify process. No generation replica remains on the accelerator
   for backward.
4. `sdpo_math/batch.py::payload_from_groups` collects complete groups, computes
   outcome rewards and group-relative advantages, and calls the upstream
   `RayPPOTrainer._maybe_build_self_distillation_batch`. Every response stays in
   its scheduled slot, including rows with no SDPO supervision. Teacher inputs
   carry the same response-token suffix as the student.
5. `sdpo_math/worker.py::local_batch` slices the ordered global batch. The native
   worker scores the old policy. The native rollout-correction helper applies
   token-wise importance weights with an upper bound of 2.0 using recorded
   behavior probabilities.
6. The fixed upstream `verl/workers/actor/dp_actor.py::DataParallelPPOActor.update_policy`
   computes student and detached teacher log probabilities. It supplies the
   same student-selected indices to the teacher for sparse distillation.
   `verl/trainer/ppo/core_algos.py::compute_self_distillation_loss` applies the
   trajectory and token masks, KL/JSD, tail bucket, and importance weights.
   At alpha 0 the native definition is KL(teacher ‖ student); at alpha 1 it is
   KL(student ‖ teacher). Intermediate alpha values use generalized JSD. The
   single-pass actor also retains native handling of the old-policy ratio.
7. `sdpo_math/teacher_lifecycle.py::ema_update_teacher` advances the
   independent same-architecture teacher after a finite actor optimizer step.
   Lifecycle hooks reshard cached teacher state before shard updates and
   persist EMA weights and metadata alongside native actor checkpoints.

## Feedback and normalization

| Variant | Main switch | Teacher context |
| --- | --- | --- |
| Classic | `--variant classic` | Native first verified successful sibling. Current response excluded. Correct responses remain eligible with another success. |
| Historical mask-only Errors-only | `--variant errors_only --demo-order native` | Same sibling choice as Classic. Correct rows remain in the batch with zero distillation mask. |
| Clean-demo Errors-only | `--variant errors_only --demo-order median` | Successful siblings must end normally, have a box, and lack the historical courtesy prefix. Lower median response length wins. The failed-response eligibility rule is the same as mask-only. |
| Reference full | `--variant reference_full` | Every row receives the complete source-author solution from the training split, with the historical role-aligned prompt. |
| Reference prefix | `--variant reference_prefix` | Same routing with the substring before the last answer-box marker, even if the derivation contains earlier answer mentions. |

`sdpo_math/feedback.py` exposes the selection and prefix functions. Classic and
Errors-only use only online success for feedback. The training gold label is
available to the verifier in every variant. The reference variants use a
separate worked training solution field and require train-split provenance.

The recipes insist on an explicit `normalization`. `legacy_microbatch` uses
the native masked token mean per microbatch and averages through native
accumulation. The historical microbatch size was one response.
`global_active_token` requires one response per microbatch, one local minibatch,
and a fixed number of scheduled responses per rank. It sums active token counts
across ranks and multiplies the native microbatch loss by
`B * T_i / max(T_global, 1)` before gradient accumulation. FSDP1 averages the
rank gradients. Both modes follow the same finite zero-supervision update path.
The exact audited helper lives in `sdpo_math/token_aggregation.py`.
`sdpo_math/normalization.py::measure` records the real local/global token count,
weights, and raw/weighted losses from the existing forward and backward.

## Device differences

- **CUDA** uses native upstream projection, NCCL, BF16, SDPA, and native AdamW.
  It has no dependency on the Ascend training or inference stack.
- **Ascend** uses the historical FP16 path, HCCL, dynamic sharded scaler, CPU AdamW,
  and compact Qwen response projection in `sdpo_math/projection.py` and
  `sdpo_math/chunked_policy.py`. These conserve memory while retaining
  full-vocabulary log normalization before selecting student Top-K support.
- Both use the same underlying upstream objective and EMA lifecycle. Neither
  backend switches to an external teacher. Device-specific optimizers and
  numerical precision make bitwise agreement across hardware inappropriate.

## Checkpoints and outputs

Native checkpoints contain the actor, optimizer, scheduler, RNG and same-model
teacher shards. The progress receipt records the schedule position, update
number, effective configuration, software versions and source hashes. Ascend
also writes the dynamic scaler state. Every rank writes its snapshot before the
`complete.json` marker. Resume verifies the same source, schedule, rank layout,
backend, precision, and state hashes before any new forward. Use a trusted local
checkpoint. PyTorch's native checkpoint reader loads optimizer and RNG state.

HF export gathers the FP32 actor on rank zero and verifies its state hash. Earlier
exports are under `hf_checkpoints/`; the configured terminal update is under
`hf_final/`. Full actor exports are inference artifacts; native shards are the
resume input. Rollouts, step summaries, and raw normalization receipts stay local.

See [source provenance](SOURCE_MAP.md) for historical file hashes and
[SRPO entry points](SRPO_EXTENSION.md) for tensor shapes and extension boundaries.
