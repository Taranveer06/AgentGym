#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required but not found."
  exit 1
fi

echo "[1/6] Creating virtual environment (.venv)"
python3 -m venv .venv

echo "[2/6] Activating virtual environment"
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[3/6] Installing project + dev + train dependencies"
python -m pip install --upgrade pip
python -m pip install -e ".[dev,train]"

echo "[4/6] Installing OpenEnv CLI"
python -m pip install openenv-core

echo "[5/6] Running smoke checks"
PYTHONPATH=. python -m pytest -q
openenv validate --verbose .

echo "[6/6] Running full local pipeline"
PYTHONPATH=. python scripts/offline_baseline.py
PYTHONPATH=. python scripts/generate_offline_corpus.py
PYTHONPATH=. python scripts/train_trl_sft.py
PYTHONPATH=. python train_adversarial.py
PYTHONPATH=. python scripts/eval_before_after.py
PYTHONPATH=. python scripts/verify_calculations.py
PYTHONPATH=. python scripts/run_demo.py
PYTHONPATH=. python scripts/generate_submission_plots.py

echo "Setup complete."
echo "To start UI: source .venv/bin/activate && python -m uvicorn server.app:app --host 0.0.0.0 --port 7860"
