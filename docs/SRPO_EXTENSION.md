# Extending the baseline to SRPO

Base an SRPO branch on the `v0.1.0` tag. This release provides the SDPO objective,
teacher, group data and inspection interfaces. The joint objective, routed GRPO
updates and SRPO entropy weighting remain future work. The Errors-only variant
implements a distillation mask.

## Routing boundary and tensor shapes

The full current-policy rollout is assembled in
`sdpo_math/batch.py::payload_from_groups`. It computes group-relative advantages
with native `compute_grpo_outcome_advantage` before rank slicing.
`sdpo_math/worker.py::local_batch` preserves ordering and metadata. In
`sdpo_math/train.py::execute`, after `worker.compute_log_prob(data)` and rollout
correction, pass the same rank-local `DataProto` to
`sdpo_math/extension.py::routing_batch`.

| Field | Shape for a local batch of size B, padded response width R | Source |
| --- | --- | --- |
| Prompt, group and response IDs | Three object arrays `[B]` | `prompt_id`, `uid`, `response_id` |
| Outcome reward, correctness and SDPO eligibility | Three tensors `[B]` | `outcome_rewards`, `correctness_mask`, `self_distillation_mask` |
| Response token IDs and mask | `[B,R]` each | `responses`, `response_mask` |
| Behavior and old scoring log probabilities | `[B,R]` each | `rollout_log_probs`, `old_log_probs` |
| Group-relative advantages | `[B,R]` | `advantages`, computed on the complete group |
| Teacher and student inputs | `[B,P_t+R]`, `[B,P_s+R]` | Teacher and student input IDs, attention masks and position IDs |

Add the joint objective branch in the pinned
`verl/workers/actor/dp_actor.py::DataParallelPPOActor.update_policy`. The insertion
point is after both `_forward_micro_batch` calls and before the current assignment
of `pg_loss, pg_metrics = compute_self_distillation_loss(...)`. The native actor
has current-policy sampled log probabilities `log_prob` and old probabilities
`model_inputs["old_log_probs"]` at this point. If correctness is needed inside the
actor, carry `correctness_mask` into its `select_keys` so the native splitting
keeps it aligned with every other tensor. Keep the unmodified SDPO path as the
existing default mode. Preserve the distinction between the recorded old scoring
policy and the native single-pass branch's local detached current log probability.

## Branch inputs and reductions

- **Correct branch.** Route correctness and response masks together. Pass
  sampled-token current/old policy log probabilities, group-relative
  advantages, and behavior importance weights to an explicit GRPO loss branch.
  Compute the group baseline before routing. Groups with equal rewards
  have zero group-relative advantage under the native group calculation.
- **Failed branch.** Intersect the failed-response mask, eligibility mask and
  response token mask. Use the existing same-prompt teacher and
  `sdpo_math/extension.py::token_details` to obtain a live, weighted
  `[M,R]` distillation loss and its mask for microbatch size M.
  `masked_response_loss_sum` is `[M]`. Teacher inputs are detached and
  inference remains inside `torch.no_grad()`.
- **Entropy.** Insert entropy weighting after teacher log-probability alignment
  and before the failed-branch reduction. The helper returns entropy as
  `[M,R]`. Its `teacher_distribution_granularity` explicitly describes
  `full_vocabulary` `[M,R,V]`, `student_topk_and_tail_bucket` `[M,R,K+1]`,
  `student_topk_renormalized` `[M,R,K]`, or `sampled_token_only`
  with no entropy estimate. The tail probability describes one merged bucket,
  so that entropy omits the distribution within the omitted vocabulary.
  Leave teacher logits and entropy detached for weighting.
- **Joint reductions.** Define the denominator of each masked branch before
  combining the scalars. For global token-mean reductions, SUM the respective
  active token counts across ranks. Use the same rank and microbatch scaling as
  the fixed FSDP accumulation, with a differentiable zero contribution for
  empty masks. If you choose entropy weights in the denominator, explicitly
  record the corresponding weighted denominator before training. The current
  global normalization helper applies the single SDPO branch's denominator.

On all-correct groups, the failed branch is empty and equal rewards yield zero
group-relative signal. On all-failed groups, a classic teacher has no successful
sibling, so its failed-branch eligibility is empty. A reference-enabled
experiment may supply different eligibility under its declared context rule.
Never reuse an unrelated question's teacher or invent a solution to fill an
empty target. Keep all scheduled rows. Maintain a common sequence of
collectives across ranks, including ranks with no active tokens. Use the native
post-optimizer EMA timing and checkpoint it through
`sdpo_math/teacher_lifecycle.py::ema_update_teacher`.

## Tests for the follow-up

- Exact disjoint masks, no active rows, all-correct and all-failed groups, and
  a failure with no teacher reference.
- Identical routing after data-parallel slicing and consistent group-normalized
  advantages from the full group.
- Each branch matches its independent scalar/gradient reference with uneven
  lengths and one empty rank. Verify zero gradients on masked teacher positions.
- Tied teacher-tail probabilities and distribution labels. Compare full
  vocabulary entropy against the deliberately coarse sparse representation.
- Scheduler, optimizer, EMA and RNG resume tests with a joint objective.
- Disable the joint objective and verify the fixed SDPO loss and gradients,
  as in `tests/test_release_core.py`.

See the [SRPO paper](https://arxiv.org/abs/2604.02288) for the research objective.
