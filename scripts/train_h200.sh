#!/usr/bin/env bash
# Launch DDP fine-tuning on a multi-GPU H200 node (one process per GPU).
#
#   NGPU=5 scripts/train_h200.sh --epochs 50 --tag h200_ep50
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4 NGPU=5 scripts/train_h200.sh --epochs 50 --tag h200_ep50
#   NGPU=5 scripts/train_h200.sh --epochs 50 --tag h200_ep50 --resume outputs/goat_finetune/h200_ep50/checkpoint_last.pt
#
# Optional environment:
#   NGPU          number of GPUs / processes (default 5)
#   CONDA_SH      path to conda's etc/profile.d/conda.sh on the H200 machine (only needed with NG_CONDA_ENV)
#   NG_CONDA_ENV  conda env to activate (default: use the current shell's environment)
#   OMP_NUM_THREADS  CPU threads per process (default 4)
# All arguments after the script name are passed to scripts/train_h200_ddp.py (see --help there).
set -euo pipefail
cd "$(dirname "$0")/.."                       # project root: all paths are relative to it
if [ -n "${NG_CONDA_ENV:-}" ]; then
  source "${CONDA_SH:?set CONDA_SH=/path/to/conda/etc/profile.d/conda.sh}"
  conda activate "$NG_CONDA_ENV"
fi
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
NGPU="${NGPU:-5}"
mkdir -p outputs/goat_finetune/logs
LOG="outputs/goat_finetune/logs/train_h200_$(date +%Y%m%d_%H%M%S).log"
echo "torchrun --standalone --nproc_per_node=$NGPU scripts/train_h200_ddp.py $* | log: $LOG"
torchrun --standalone --nproc_per_node="$NGPU" scripts/train_h200_ddp.py "$@" 2>&1 | tee "$LOG"
