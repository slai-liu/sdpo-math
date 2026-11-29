# NVIDIA H100 smoke test

The CUDA path has undergone CPU and static compatibility checks. The following
commands are the first runtime validation on H100. They require Linux, Python 3.11,
an H100 available to PyTorch, and a driver compatible with CUDA 12.8. All paths
are relative to the release checkout.

## Install

```bash
python3.11 -m venv .venv-h100
source .venv-h100/bin/activate
bash environments/cuda/install.sh
python3.11 -m venv .venv-mathverify
.venv-mathverify/bin/python -m pip install -r evaluation/requirements-mathverify.txt
export SDPO_MATH_GRADER_PYTHON="$PWD/.venv-mathverify/bin/python"
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); assert torch.cuda.is_bf16_supported()'
```

The training and Math-Verify interpreters keep their ANTLR dependencies
separate. Set `CUDA_VISIBLE_DEVICES` through your scheduler or shell. Keep the
same devices and world size for the paused and resumed halves.

## Prepare and start

Run the preparation commands in [Data and evaluation](DATA_AND_EVALUATION.md).
Use four training-source rows with complete references so zero online successes
can still exercise the teacher, backward, and global token-count path.

```bash
python -m data_tools.schedule \
  --train data/study/train.jsonl --raw-dir data/raw --output data/schedules/smoke42.jsonl \
  --seed 42 --steps 2 --questions-per-batch 2 --reference complete

model=Qwen/Qwen2.5-1.5B-Instruct
out=outputs/h100-smoke
python -m sdpo_math.launch --config configs/h100-smoke.yaml \
  --model "$model" --data data/schedules/smoke42.jsonl --output "$out" \
  --gpus 1 --gpus-per-node 1 --stop-after-step 1 --dry-run

python -m sdpo_math.launch --config configs/h100-smoke.yaml \
  --model "$model" --data data/schedules/smoke42.jsonl --output "$out" \
  --gpus 1 --gpus-per-node 1 --stop-after-step 1

python -m sdpo_math.launch --config configs/h100-smoke.yaml \
  --model "$model" --data data/schedules/smoke42.jsonl --output "$out" \
  --gpus 1 --gpus-per-node 1 --resume-from "$out/checkpoints/global_step_1"

python scripts/check_smoke.py "$out"
```

Use `--model-revision <commit>` for a frozen Hub snapshot or pass a local model
directory. The smoke test uses four sampled responses per update, 192 generated
tokens at most, and two optimizer updates. The output requires space for two
native checkpoints and two FP32 exports. Monitor peak memory and checkpoint
time. The smoke test is for execution, restoration and inference export checks.

A one-device smoke test exercises the CUDA path. To also exercise NCCL across
devices, use `--gpus 2 --gpus-per-node 2` for both launches and a distinct output
directory. Keep all other settings. A successful test should record equal
layout and state hashes on restore, two optimizer and EMA updates, finite
losses, nonzero eligible token counts, and an HF FP32 export. The formal
16K generation uses a separate inference environment. The
[data guide](DATA_AND_EVALUATION.md) documents the worker and scoring contract.

## 1.5B formal training

After the smoke test, use a fixed classic 20-update recipe. The example assumes
eight H100 devices are available on one node. Change device counts together and
reuse the same layout and backend when comparing two arms. Allocation and speed
depend on H100 memory, sequence lengths and software.

```bash
python -m data_tools.schedule --train data/study/train.jsonl \
  --output data/schedules/classic_42.jsonl --seed 42 --steps 20 --questions-per-batch 32
python -m sdpo_math.launch --config configs/h100-classic-1.5b.yaml \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --model-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --data data/schedules/classic_42.jsonl \
  --output outputs/h100-classic-42 --gpus 8 --gpus-per-node 8
```

For multi-node torchrun supply the total `--gpus`, `--gpus-per-node`, local
`--node-rank`, and a common `--master-addr` and `--master-port`. All workers
need the same accessible model, schedule, packages, and shared output directory.
The first production run should check memory at target response lengths before
committing a larger resource allocation. No 7B capacity is established here.
