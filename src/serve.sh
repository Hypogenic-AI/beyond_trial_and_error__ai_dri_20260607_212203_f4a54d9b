#!/bin/bash
cd /workspaces/beyond_trial_and_error__ai_dri_20260607_212203_f4a54d9b
source .venv/bin/activate
export VLLM_LOGGING_LEVEL=INFO
export CUDA_VISIBLE_DEVICES=0
# No CUDA toolkit / C compiler in this env -> disable all JIT-compiled kernels
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_V1=1
exec python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-32B-Instruct-AWQ \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.92 \
  --max-model-len 4096 \
  --quantization awq_marlin \
  --enforce-eager \
  --port 8001
