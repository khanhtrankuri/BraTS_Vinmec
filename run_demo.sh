#!/usr/bin/env bash
# Verify the demo case (real AI result) and start the Streamlit app on http://localhost:8501 (localhost only).
set -euo pipefail
cd "$(dirname "$0")"
# conda install location (system path, outside the project); override with CONDA_SH=/path/to/etc/profile.d/conda.sh
source "${CONDA_SH:-/opt/conda_lab/etc/profile.d/conda.sh}"
conda activate "${NG_CONDA_ENV:-khanh}"
export PYTHONNOUSERSITE=1
python scripts/verify_demo.py --case-id "${DEMO_CASE:-TCGA-CS-4942}"
exec streamlit run app.py --server.address 127.0.0.1 --server.port "${PORT:-8501}"
