#!/usr/bin/env bash
# =============================================================================
# ECG Arrhythmia Classification — Training Launcher Script
# =============================================================================
# Usage:
#   bash scripts/train_model.sh                  # Default config
#   bash scripts/train_model.sh --debug          # Verbose logging
#   CONFIG_PATH=configs/my_config.yaml bash scripts/train_model.sh
#
# Description:
#   Activates the virtual environment, validates the dataset,
#   and launches training with the specified configuration.
# =============================================================================

set -e  # Exit immediately on any error

# ── Configuration ─────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG_PATH="${CONFIG_PATH:-configs/training_config.yaml}"
VENV_DIR="${PROJECT_ROOT}/venv"
DATA_DIR="${PROJECT_ROOT}/data/mitdb"

# ── Argument Parsing ──────────────────────────────────────────────────────────
DEBUG_FLAG=""
for arg in "$@"; do
    case $arg in
        --debug) DEBUG_FLAG="--debug" ;;
        --config=*) CONFIG_PATH="${arg#*=}" ;;
    esac
done

# ── Change to project root ────────────────────────────────────────────────────
cd "$PROJECT_ROOT"

echo "============================================================"
echo "  ECG Arrhythmia Classification — Training"
echo "============================================================"
echo "  Project root: $PROJECT_ROOT"
echo "  Config:       $CONFIG_PATH"
echo "  Debug mode:   ${DEBUG_FLAG:-off}"
echo "============================================================"

# ── Activate virtual environment ─────────────────────────────────────────────
if [ -d "$VENV_DIR" ]; then
    echo "[1/4] Activating virtual environment..."
    source "$VENV_DIR/bin/activate"
    echo "      ✓ Python: $(python --version)"
    echo "      ✓ TensorFlow: $(python -c 'import tensorflow as tf; print(tf.__version__)' 2>/dev/null || echo 'not found')"
else
    echo "      Virtual environment not found at $VENV_DIR"
    echo "      Please run 'bash setup.sh' first."
    exit 1
fi

# ── Check dataset ─────────────────────────────────────────────────────────────
echo "[2/4] Checking MIT-BIH dataset..."
if [ -d "$DATA_DIR" ] && [ "$(ls -A $DATA_DIR/*.dat 2>/dev/null | wc -l)" -gt "10" ]; then
    N_RECORDS=$(ls "$DATA_DIR"/*.dat 2>/dev/null | wc -l | tr -d ' ')
    echo "      ✓ Found $N_RECORDS .dat files in $DATA_DIR"
else
    echo "      ⚠ MIT-BIH dataset not found in $DATA_DIR"
    echo "      Attempting automatic download..."
    python -c "
import wfdb
print('Downloading MIT-BIH Arrhythmia Database (~100 MB)...')
wfdb.dl_database('mitdb', dl_dir='data/mitdb')
print('Download complete.')
"
fi

# ── Create output directories ─────────────────────────────────────────────────
echo "[3/4] Creating output directories..."
mkdir -p outputs/checkpoints
mkdir -p outputs/predictions
mkdir -p outputs/tensorboard
echo "      ✓ Output directories ready"

# ── Launch training ───────────────────────────────────────────────────────────
echo "[4/4] Starting training..."
echo "      Config: $CONFIG_PATH"
echo "      Outputs: outputs/"
echo ""
echo "  To monitor training in TensorBoard:"
echo "  tensorboard --logdir outputs/tensorboard"
echo ""
echo "============================================================"

# Execute training
python training/train.py \
    --config "$CONFIG_PATH" \
    $DEBUG_FLAG

# ── Post-training summary ─────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Training Complete!"
echo "============================================================"

if [ -f "outputs/checkpoints/best_model.h5" ]; then
    MODEL_SIZE=$(du -sh outputs/checkpoints/best_model.h5 | cut -f1)
    echo "  Best model: outputs/checkpoints/best_model.h5 ($MODEL_SIZE)"
fi

if [ -f "outputs/predictions/evaluation_results.json" ]; then
    echo ""
    echo "  Final Results:"
    python -c "
import json
with open('outputs/predictions/evaluation_results.json') as f:
    r = json.load(f)
print(f'  Accuracy:  {r.get(\"accuracy\", 0):.4f} ({r.get(\"accuracy\", 0)*100:.2f}%)')
print(f'  Macro F1:  {r.get(\"macro_f1\", 0):.4f}')
print(f'  AUC-ROC:   {r.get(\"macro_auc\", 0):.4f}')
" 2>/dev/null || true
fi

echo ""
echo "  To run inference:"
echo "  python inference/realtime_inference.py --model outputs/checkpoints/best_model.h5"
echo "============================================================"
