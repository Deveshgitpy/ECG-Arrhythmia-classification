#!/usr/bin/env bash
# =============================================================================
# ECG Arrhythmia Classification — Environment Setup Script
# =============================================================================
# Usage: bash setup.sh
# This script creates a virtual environment, installs all dependencies,
# and optionally downloads the MIT-BIH dataset from PhysioNet.

set -e  # Exit on any error

VENV_DIR="venv"
PYTHON_MIN="3.8"
DATA_DIR="data/mitdb"

echo "============================================================"
echo "  ECG Arrhythmia Classification — Setup"
echo "============================================================"

# ── 1. Python version check ──────────────────────────────────────────────────
PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "[1/5] Detected Python $PYTHON_VERSION"

if python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)"; then
    echo "      ✓ Python version OK (>= $PYTHON_MIN)"
else
    echo "      ✗ Python $PYTHON_MIN+ is required. Please upgrade Python."
    exit 1
fi

# ── 2. Create virtual environment ────────────────────────────────────────────
echo "[2/5] Creating virtual environment in '$VENV_DIR'..."
if [ -d "$VENV_DIR" ]; then
    echo "      Virtual environment already exists. Skipping creation."
else
    python3 -m venv "$VENV_DIR"
    echo "      ✓ Virtual environment created."
fi

# Activate the virtual environment
source "$VENV_DIR/bin/activate"
echo "      ✓ Virtual environment activated."

# ── 3. Upgrade pip and install dependencies ───────────────────────────────────
echo "[3/5] Installing Python dependencies..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "      ✓ All dependencies installed."

# ── 4. Create output directories ─────────────────────────────────────────────
echo "[4/5] Creating output directories..."
mkdir -p outputs/checkpoints
mkdir -p outputs/predictions
mkdir -p data/mitdb
echo "      ✓ Output directories created."

# ── 5. Download MIT-BIH dataset ──────────────────────────────────────────────
echo "[5/5] MIT-BIH Dataset download..."
if [ -d "$DATA_DIR" ] && [ "$(ls -A $DATA_DIR 2>/dev/null | wc -l)" -gt "10" ]; then
    echo "      Dataset already present in '$DATA_DIR'. Skipping download."
else
    read -p "      Download MIT-BIH Arrhythmia Database now? (~100 MB) [y/N]: " DOWNLOAD
    if [[ "$DOWNLOAD" =~ ^[Yy]$ ]]; then
        echo "      Downloading MIT-BIH from PhysioNet..."
        python3 -c "
import wfdb
print('      Connecting to PhysioNet...')
wfdb.dl_database('mitdb', dl_dir='data/mitdb')
print('      ✓ MIT-BIH dataset downloaded to data/mitdb/')
"
    else
        echo "      Skipped. See data/dataset_instructions.md for manual download."
    fi
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Setup Complete!"
echo "============================================================"
echo ""
echo "  To activate the environment:"
echo "    source venv/bin/activate"
echo ""
echo "  To train the model:"
echo "    bash scripts/train_model.sh"
echo ""
echo "  To run real-time inference:"
echo "    python inference/realtime_inference.py --record data/mitdb/119"
echo ""
echo "  To explore the data:"
echo "    jupyter notebook notebooks/exploratory_ecg_analysis.ipynb"
echo "============================================================"
