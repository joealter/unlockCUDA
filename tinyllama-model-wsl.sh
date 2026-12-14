#!/usr/bin/env bash
# Explicit setup and real-weight run. Keep dependencies outside the checkout.
set -euo pipefail
envdir="${XDG_DATA_HOME:-$HOME/.local/share}/unlockCUDA/tinyllama-venv"
if ! "$envdir/bin/python3" -m pip --version >/dev/null 2>&1; then
    python3 -m venv "$envdir" || { echo "Install python3-venv and retry."; exit 1; }
fi
export PATH="$envdir/bin:$PATH"
if ! python3 -c 'import torch, transformers, safetensors, sentencepiece; from transformers import LlamaForCausalLM; assert transformers.__version__=="4.57.3"' 2>/dev/null; then
    python3 -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
    python3 -m pip install 'transformers==4.57.3' safetensors sentencepiece
fi
if [[ "${1:-}" == "--project-test" ]]; then
    shift
    exec python3 "$(dirname "$0")/validate_model_project.py" "$@"
fi
exec bash "$(dirname "$0")/tinyllama-wsl.sh" --fetch-model "$@"
