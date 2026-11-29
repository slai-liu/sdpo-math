# Historical results

All measurements in this directory were obtained on **Ascend 910C**. None is an H100 measurement. These are compact exports of retained historical records; no model was run, retrained, or rescored for this release.

| File | Contents |
| --- | --- |
| `historical_benchmarks.csv` | 34 scored benchmark records: both original models, classic SDPO, the 7B Original/Errors-only comparison, full-reference dual seeds, and earlier positive and negative experiments |
| `historical_development.csv` | 37 development records, including both model sizes, both long-training seeds, the repaired short run, and full/prefix reference variants |
| `normalization_benchmarks.csv` | 18 records: historical and fresh baselines plus the four fixed step-20 normalization runs |
| `normalization_development.csv` | 17 monitoring records: baseline and every step 5/10/15/20 for both modes and seeds |
| `paired_counts.csv` | 77 previously recorded matched comparisons, including normalization modes and baseline replay |
| `historical_experiments.csv` | Training metadata for the 23 trained experiments represented above |
| `evaluation_contracts.json` | Nine distinct sanitized evaluation settings; rows retain the original contract and graded-output hashes |
| `teacher_feedback_summary.json` | Same-question feedback, full/prefix/unrelated reference controls, and matched actor/EMA context diagnostics |
| `missing_results.csv` | 20 precise unavailable-result/field entries; absence is never treated as a zero score |
| `source_manifest.json` | Historical source collection, artifact name, and SHA-256, without private locations |
| `validation.json` | Export integrity checks performed for this release, distinct from historical training verification |

CSV blank fields and JSON `null` mean unavailable or not applicable. In particular, original models have no training seed. `checkpoint_step` is an optimizer update number, and `accuracy` is a fraction over every scored question, not pass@k. `missing_boxes` counts absent boxed answers; it is not equivalent to an absent extracted answer. Training seeds and inference seeds are separate: the latter are retained inside evaluation contracts when recorded. Baselines are identified by exact evaluation IDs, with their stored accuracy copied alongside each result.

The primary formal contract uses vLLM, BF16 inference, greedy decoding, one answer per question, temperature 0, top-p 1, and at most 16,384 output tokens. The JSON contracts retain actual exceptions, shard settings, scorer versions, and prompt/template digests. They omit prompt content. The primary scorer is the recorded Math-Verify 0.9.0 stack; retain each row's contract for historical exceptions. Four earlier MATH-500 pilot records use a **4,096-token** cap and are marked `historical_4k_protocol`; their matched baselines must not be replaced by a 16K baseline.

`MATH-Dev-500` is an independent development split (SHA-256 begins `33f8e2ce`), distinct from formal `MATH-500` (`35dc4108`). Smaller historical development splits have their own names, row counts, and full fingerprints. `OlympiadBench-674` denotes only the actually used 674-question subset, not the entire benchmark.

Selected formal results, as percentages:

| Model / experiment | Seed | Step | Normalization | MATH-500 | AMC23 | OlympiadBench-674 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Original 1.5B | — | 0 | — | 56.0 | 37.5 | 19.44 |
| Classic 1.5B, first study | 42 | 20 | legacy | 58.4 | 42.5 | 21.51 |
| Original 7B | — | 0 | — | 77.0 | 55.0 | 40.80 |
| 7B Original SDPO arm | 42 | 16 | legacy | 76.2 | 55.0 | 39.91 |
| 7B Errors-only SDPO arm | 42 | 16 | legacy | 76.0 | 50.0 | 39.91 |
| 7B full-reference SDPO | 42 | 16 | global | 77.2 | 57.5 | 42.14 |
| 7B full-reference SDPO | 1729 | 16 | global | 76.8 | 57.5 | 40.50 |
| 1.5B normalization baseline replay | — | 0 | — | 55.8 | 37.5 | 19.58 |
| 1.5B normalization legacy arm | 42 | 20 | legacy | 58.4 | 42.5 | 21.51 |
| 1.5B normalization global arm | 42 | 20 | global | 57.8 | 30.0 | 20.92 |
| 1.5B normalization legacy arm | 1729 | 20 | legacy | 58.4 | 35.0 | 20.77 |
| 1.5B normalization global arm | 1729 | 20 | global | 54.8 | 35.0 | 19.88 |

Here `legacy` means `legacy_microbatch`, and `global` means `global_active_token`. Historical registry labels such as `token-mean` and `global_active_response_token_mean` are preserved in `source_normalization_label`; they are mapped to the audited execution semantics. A historical `token-mean` label alone did not imply a global token mean. Experiments from different families differ in more than normalization; only the dedicated dual-seed normalization experiment is the controlled normalization comparison.

The 7B **Original SDPO arm** is a trained classic-SDPO arm; it is distinct from the **original pretrained model** baseline. Errors-only masks correct responses and is not a complete SRPO objective. Full-reference and derivation-prefix variants use dataset author solutions, not student-generated successful sibling trajectories. Only the full-reference variant has retained formal dual-seed evaluations. The prefix variant has development results: seeds 42/1729 score 402/399 out of 500, against the matched 399/500 replay baseline. Older selection receipts used a 396/500 baseline; the exports retain the audited matching rule and do not mix those baselines.

Longer training had negative outcomes. On MATH-Dev-500, the 1.5B seed-42 run fell from the original 59.2% to 56.4% at step 64 and 14.6% at step 96; seed 1729 scored 57.6% and 49.0%. The 7B original development baseline was 79.2%; seeds 42/1729 scored 78.4%/77.6% at step 64 and 70.2%/74.6% at step 96. These runs failed the development gate and have no selected formal checkpoint. The older 1.5B 128-update pilot also declined from 56.0% to 47.4% on its matched 4K formal MATH-500 contract.

For paired tables, `n11` = both correct, `n01` = comparator wrong/candidate correct, `n10` = comparator correct/candidate wrong, and `n00` = both wrong. These counts were copied from stored paired evidence and checked against both accuracies. No pairing was inferred from marginal accuracies. Normalization formal results use one shared **fresh original-model replay**, whose MATH-500 score differs from the historical baseline by one answer. The baseline replay comparisons are retained. Development normalization deltas remain blank because no precomputed paired development table was exported; monitoring accuracies are available without inventing paired evidence.

Teacher diagnostics deliberately select training questions or difficult groups. The summary records its denominators, controls, checkpoint states, and 1,024-token generation cap. Fixed-prefix likelihood margins and student-shared Top-100-plus-tail JSD are diagnostic statistics, not formal benchmark improvements or full-vocabulary entropy. Some per-generation grades were never persisted, so aggregate counts are retained without new grading.

Original source files and experiment directories were read only. Raw questions, references, responses, prompts, weights, checkpoints, optimizer states, raw evidence archives, large logs, account/host details, and internal paths are excluded. The source manifest pins the private source tables for the owner to audit; it does not make the private evidence publicly accessible. Release integrity checks validate 106 accuracy rows, 77 paired tables, and 103 retained summary denominators. These checks are not a new training or inference test. For fair future comparisons, reevaluate the original models, SDPO, GRPO, and SRPO under one common H100 environment and evaluation contract.
