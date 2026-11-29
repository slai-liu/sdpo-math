# Reproducibility and validation

## Source and protocol identities

The source base is the official SDPO repository at the immutable revision in
`upstream/sdpo-revision.txt`. Use `scripts/install_upstream.sh` to apply the
opt-in token-details patch and verify the four critical upstream file hashes.
Logs and recipes record the hardware and actual software stack.
[Source mapping](SOURCE_MAP.md) traces the original Ascend ablations and variant
implementations to the portable entry points.

[Data and evaluation](DATA_AND_EVALUATION.md) documents exact canonical splits,
source URLs, deduplication, schedules, generation settings and scoring rules.
Formal MATH-500, the independent Dev-500, and the training-only probe each have
separate identities. Choose evaluation checkpoints before looking at formal
scores. Compare against a baseline on the same hardware, backend, revision and
scorer. Historical H100 scores are absent. The machine-readable results keep
historical Ascend baselines and the baseline rerun where applicable.

## Verification status

| Area | Status |
| --- | --- |
| Native objective and patched default parity | CPU verified; KL directions, JSD, IS, student-shared Top-K/tail, teacher stop-gradient and old/patched numerical and gradient agreement |
| EMA, mask/reprompt and normalization | CPU verified; real upstream tensor/batch contract, EMA update, historical normalization suite, zero-token and simulated multi-rank cases |
| Data and scores | CPU verified; exact historical normalized benchmark/split and schedule fingerprints, scalar and official Olympiad CPU graders, denominator, truncation and paired counts |
| Original Ascend run artifacts | Ascend verified in the historical experiment environment |
| Repackaged Ascend and CUDA code | CPU checked, CUDA import/config compatibility checked statically |
| H100 accelerator, CUDA dependency installation and cross-device parity | Pending H100 runtime smoke test |
| New evaluation on H100 | Pending run with an independent vLLM CUDA environment |

Run the CPU suite from the checkout root using the training Python environment
and the pinned upstream checkout. Set the isolated scorer interpreter as in
[H100 smoke test](H100_SMOKE_TEST.md). Install the grader `--target` stacks and
download the Olympiad grader source as in [Data and evaluation](DATA_AND_EVALUATION.md).

```bash
export SDPO_MATHVERIFY_DEPS="$PWD/.grader-deps/mathverify"
export SDPO_OLYMPIAD_DEPS="$PWD/.grader-deps/olympiad"
export SDPO_OLYMPIAD_SOURCE="$PWD/data/raw/olympiadbench/official_source"
python -B -m unittest discover -s tests -v
```

The release check completed 28 CPU tests with both isolated graders enabled.
A separate CPU projection check confirmed identical selected values and a
maximum gradient error of 1.20e-7 against dense Qwen2 projection. The native
actor modules imported with Ascend packages masked. Both projects built as
editable packages against the pinned checkout; accelerated dependency
installation was outside this check.

The generation dry-run and launcher tests run without allocating an
accelerator or opening weights. The reference implementation patch test
compares the installed observation patch against the pinned clean Git object
for both full and sparse KL/JSD. Historical raw metrics and generated text
remain with their original experiments. The release includes aggregate results,
contracts, hashes and a missing-results register for traceability.

## Publishing and branch handoff

Check the authenticated GitHub account and accessible repository before
publishing. Review the private visibility and collaborator list with the
project owner. New projects can be published using GitHub CLI from an authorized
account. These commands should be used on the local release repository with an
authenticated owner account and permission to create the private repository.

```bash
gh auth status --hostname github.com
gh api user --jq .login
gh repo view slai-liu/sdpo-math --json nameWithOwner,visibility,viewerPermission
# Run creation only after confirming the name is available and creation/push are authorized.
gh repo create slai-liu/sdpo-math --private --source . --remote origin --push
git push origin v0.1.0
```

If the destination already exists, review its history and permissions before any
push. Start downstream work with `git switch -c srpo-research v0.1.0`.
