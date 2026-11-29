#!/usr/bin/env bash
# Qwen tool-calling server for this laptop. Run from WSL, not from Windows Python:
# this Quadro is compute capability 7.5, which vLLM still supports and current SGLang does not.
set -euo pipefail
if [[ ! -x "$HOME/vllm-venv/bin/python" ]]; then
  echo "vLLM is not installed in WSL. From Windows:" >&2
  echo "  wsl -e bash -lc 'python3 -m venv ~/vllm-venv && ~/vllm-venv/bin/pip install vllm'" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$HOME/vllm-venv/bin/activate"
VLLM_PY="$HOME/vllm-venv/bin/python"
# Triton (the attention backend that runs on this Turing GPU) compiles kernels with gcc.
# WSL has no system compiler, so use the user-space one from ~/gcc-env when it is present.
if [[ -d "$HOME/gcc-env/bin" ]]; then
  export CONDA_PREFIX="$HOME/gcc-env"
  export PATH="$CONDA_PREFIX/bin:$PATH"
  for f in "$CONDA_PREFIX/etc/conda/activate.d/"*.sh; do
    # shellcheck disable=SC1090
    source "$f"
  done
  # Triton compiles a small CUDA helper that includes Python.h. This WSL image has no
  # python3-dev package, so point gcc at the headers installed next to the compiler.
  if [[ -d "$CONDA_PREFIX/include/python3.12" ]]; then
    export CPATH="$CONDA_PREFIX/include/python3.12${CPATH:+:$CPATH}"
  fi
fi
export HF_HOME="${HF_HOME:-/mnt/d/huggingface-cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
echo $$ >/tmp/dta-vllm.pid
# AWQ weights already carry their dtype. Forcing float16 makes vLLM reject the 3B checkpoint.
DTYPE=(--dtype float16)
case "${DTA_LLM}" in
  *[Aa][Ww][Qq]*|*[Gg][Pp][Tt][Qq]*) DTYPE=() ;;
esac
exec "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
  --model "${DTA_LLM:-Qwen/Qwen2.5-3B-Instruct-AWQ}" \
  --host 0.0.0.0 \
  --port "${DTA_VLLM_PORT:-8010}" \
  "${DTYPE[@]}" \
  --max-model-len "${DTA_VLLM_MAX_LEN:-4096}" \
  --gpu-memory-utilization "${DTA_VLLM_MEM:-0.75}" \
  --max-num-seqs 1 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
