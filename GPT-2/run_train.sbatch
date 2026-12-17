#!/bin/bash
#SBATCH --job-name=gpt2
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --gpus=tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00

set -euo pipefail

# ログインノードでは直接学習せず、sbatch で実行する。
: "${SLURM_JOB_ID:?Run with sbatch from the GPT-2 directory}"
cd "${SLURM_SUBMIT_DIR:?Missing SLURM_SUBMIT_DIR}"

if [[ ! -f train.py || ! -f config.py ]]; then
    echo "Submit from the GPT-2 directory." >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    echo "Python environment is missing. See SERVER.md." >&2
    exit 1
fi
if [[ ! -s data/train.jsonl || ! -s data/val.jsonl ]]; then
    echo "Training or validation data is missing. See SERVER.md." >&2
    exit 1
fi

export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$PWD/.cache/tiktoken}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

# --smoke は1ステップだけ学習し、正式モデルとは別名で保存する。
if [[ "${1:-}" == "--smoke" ]]; then
    if [[ "$#" -ne 1 ]]; then
        echo "Use --smoke by itself, or pass training arguments directly." >&2
        exit 2
    fi
    set -- --batch-size 1 --max-steps 1 --checkpoint "checkpoints/smoke_${SLURM_JOB_ID}.pt"
fi

echo "===== Job started ====="
date
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
    # NVML の情報取得に失敗しても、実際の CUDA 利用可否は PyTorch で確認する。
    nvidia-smi || echo "Warning: nvidia-smi failed; checking CUDA with PyTorch." >&2
fi

# CUDA を明示し、GPU を利用できなければ学習を中止する。
.venv/bin/python -u train.py "$@" --device cuda

echo "===== Job finished ====="
date
