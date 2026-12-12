#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

# Set this to the runs directory on the evaluation machine.
runs_dir="runs"

usage() {
    printf 'Usage: bash scripts/eval_runs.sh [--dry-run]\n'
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --dry-run ) ]]; then
    usage >&2
    exit 2
fi

runs_dir=$(cd -- "$runs_dir" >/dev/null && pwd) || exit 2
dry_run=${1:-}
lm_eval=.venv/bin/lm-eval
if [[ -z $dry_run && ! -x $lm_eval ]]; then
    printf 'Could not run %s. Run from the repository root with lm-eval installed.\n' "$lm_eval" >&2
    exit 2
fi
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"

run_names=(r2 r4 r6 neo_fsr2 neo_fsr4 neo_fsr6 neo-stepfun neo_16 vanilla vanilla_16 vanilla_60)
status=0
for run_name in "${run_names[@]}"; do
    run_dir="$runs_dir/$run_name"
    checkpoint=
    latest_step=-1
    for candidate in "$run_dir"/checkpoint-*; do
        if [[ -d $candidate && ${candidate##*/} =~ ^checkpoint-([0-9]+)$ ]]; then
            step=$((10#${BASH_REMATCH[1]}))
            if (( step > latest_step )); then
                checkpoint=$candidate
                latest_step=$step
            fi
        fi
    done

    # Some runs store the final model directly in the run directory.
    if [[ -z $checkpoint && -f $run_dir/config.json ]]; then
        for weights in model.safetensors model.safetensors.index.json pytorch_model.bin pytorch_model.bin.index.json; do
            if [[ -f $run_dir/$weights ]]; then
                checkpoint=$run_dir
                break
            fi
        done
    fi
    if [[ -z $checkpoint ]]; then
        printf '[%s] No checkpoint found in %s\n' "$run_name" "$run_dir" >&2
        status=1
        continue
    fi

    output_path="$runs_dir/lm-eval/$run_name/eval"
    printf '[%s] %s -> %s\n' "$run_name" "$checkpoint" "$output_path"
    if [[ $dry_run == --dry-run ]]; then
        continue
    fi

    if "$lm_eval" run \
        --model hf \
        --model_args "pretrained=$checkpoint,trust_remote_code=True,backend=causal,dtype=float32" \
        --tasks mmlu commonsense_qa hellaswag piqa arc_easy \
        --num_fewshot 1 \
        --batch_size 16 \
        --device cuda:0 \
        --output_path "$output_path" \
        --log_samples; then
        continue
    else
        printf '[%s] lm-eval failed with exit code %s\n' "$run_name" "$?" >&2
        status=1
    fi
done

exit "$status"
