# Ascend 910C stack

Historical trainer provenance records Linux aarch64, Python 3.11.15, torch 2.10.0,
torch-npu 2.10.0.post4, CANN 9.1.0, driver 25.2.1, Transformers 4.57.6,
and the pinned SDPO/verl 0.7.0.dev tree. Source your site's CANN environment in
a dedicated Python environment and provision the matching vendor PyTorch,
torch-npu, and torchvision wheels. Then run `bash environments/ascend/install.sh`.
The release installer has no permission to change system toolkits or drivers.

The Ascend preset uses HCCL, FP16 forwards with the checkpointed dynamic scaler,
FP32 parameters, memory-saving projection and CPU AdamW. Training uses Transformers
and scoring runs in the isolated Math-Verify 0.9.0 environment. Ascend evaluation
uses a separate vLLM-Ascend environment. The historical stack and executions
were verified in their original environment. The repackaged entry point is
covered by CPU tests and requires an accelerator smoke test.
