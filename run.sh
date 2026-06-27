#!/usr/bin/env bash
set -euo pipefail

echo "[run.sh] installing deps"
pip install -q --upgrade pip
pip install -q torch numpy transformers datasets 2>&1 | tail -n 2 || true

echo "[run.sh] python: $(python --version)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

export STEPS="${STEPS:-2000}"
echo "[run.sh] launching factorial (STEPS=$STEPS)"
python run.py
echo "[run.sh] done; EVAL.md written"
