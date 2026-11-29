# Proposed NVIDIA H100 stack

Use Linux, Python 3.11 and an NVIDIA driver compatible with CUDA 12.8. The installer
uses the PyTorch 2.10.0 CUDA 12.8 channel. This matches the historical trainer's
PyTorch major and minor release, including the FSDP1 APIs used for EMA and resume.
The upstream SDPO checkout is pinned to the exact source used by the Ascend study.
Refer to the [official PyTorch wheels](https://pytorch.org/get-started/previous-versions/#v2100)
and the [pinned upstream installation notes](https://github.com/lasgroup/SDPO/blob/7c457fc1b1f636ae794eb0362ba37d4743b06fbc/INSTALL.md).

The training rollout engine is Transformers 4.57.6 with a refreshed current
policy replica. Native verl FSDP1 uses NCCL, BF16, FP32 masters and native SDPA.
The training environment has no torch-npu, CANN, vLLM or vLLM-Ascend dependency.
Use a separate vLLM environment for evaluation and a separate Math-Verify 0.9.0
interpreter for grading. The CUDA stack and dependency pins are proposed.
H100 runtime validation is pending.
