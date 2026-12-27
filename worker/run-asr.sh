#!/usr/bin/env bash
set -e
cd "${OMNI_ROOT:?Set OMNI_ROOT to the SGLang-Omni installation directory}"
export PATH="$PWD/.venv/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MAX_JOBS=4
torch_lib=("$PWD"/.venv/lib/python*/site-packages/torch/lib)
export LD_LIBRARY_PATH="${torch_lib[0]}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python -u -m sglang_omni.cli serve \
  --model-path "${ASR_MODEL:?Set ASR_MODEL to the local Qwen3-ASR-1.7B directory}" \
  --model-name Qwen/Qwen3-ASR-1.7B \
  --host 127.0.0.1 \
  --port 18931 \
  --enable-realtime \
  --asr.engine.max_running_requests 4 \
  --asr.engine.kv_cache_bytes 2147483648 \
  --asr.engine.disable_cuda_graph true
