#!/usr/bin/env bash
# NeuroGuard 3D environment setup (conda env "khanh"). Re-runnable; does not touch system CUDA.
set -euo pipefail
cd "$(dirname "$0")"
# conda install location (system path, outside the project); override with CONDA_SH=/path/to/etc/profile.d/conda.sh
source "${CONDA_SH:-/opt/conda_lab/etc/profile.d/conda.sh}"
conda activate "${NG_CONDA_ENV:-khanh}"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_XET=1

python -m pip install --no-input torch==2.12.1+cu126 torchvision==0.27.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-input -r requirements.txt

python - <<'PY'
import torch, monai, nibabel, streamlit
print("PyTorch", torch.__version__, "| CUDA build", torch.version.cuda, "| MONAI", monai.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0); print("GPU:", p.name, f"{p.total_memory/2**30:.1f} GB")
PY

[ -f .env ] || cp .env.example .env
# Model: download pinned MONAI bundle revision + write assets/model_registry.json
[ -f assets/monai_bundle/models/model.pt ] && [ -f assets/model_registry.json ] || python scripts/download_model.py
# Data: use local TCIA zip/extracted data if present, otherwise print instructions
python scripts/prepare_dataset.py || echo ">> Dataset not ready: see 'python scripts/prepare_dataset.py --help-download'"
