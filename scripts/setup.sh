#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --demo ) ]]; then
    echo "Usage: bash scripts/setup.sh [--demo]" >&2
    exit 2
fi
for cmd in uv git nvcc c++; do
    command -v "$cmd" >/dev/null || { echo "Required command missing: $cmd" >&2; exit 1; }
done
if [[ ! -e .venv ]]; then
    uv venv --python 3.11.13 .venv
fi
source .venv/bin/activate
python -c 'import sys; assert sys.version_info[:2] == (3, 11), "Expected Python 3.11"'
deps=(-r requirements.txt)
if [[ ${1:-} == --demo ]]; then deps+=(-r requirements-demo.txt); fi
uv pip install --python .venv/bin/python -c constraints.txt \
    --find-links https://download.pytorch.org/whl/cu124/torch/ \
    --find-links https://download.pytorch.org/whl/cu124/torchvision/ "${deps[@]}"
export MAX_JOBS="${MAX_JOBS:-2}"
uv pip install --python .venv/bin/python --no-build-isolation \
    --find-links https://data.pyg.org/whl/torch-2.5.1+cu124.html \
    'torch-scatter==2.1.2+pt25cu124' 'flash-attn==2.7.4.post1' \
    'pytorch3d @ git+https://github.com/facebookresearch/pytorch3d@75ebeeaea0908c5527e7b1e305fbc7681382db47'
uv pip check --python .venv/bin/python
python -c 'import torch, flash_attn, torch_scatter, pytorch3d._C, em3rf.models.denoiser; assert torch.cuda.is_available(), "CUDA not available"; print(torch.__version__, torch.cuda.get_device_name())'
