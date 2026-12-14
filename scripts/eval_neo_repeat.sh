#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
exec "${RECUR_PYTHON:-.venv/bin/python}" -m recur_model.lm_eval_repeat --batch-size "${BATCH_SIZE:-1}" "$@"
