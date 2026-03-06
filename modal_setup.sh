#!/usr/bin/env bash
# One-time Modal setup script.
# Run: bash modal_setup.sh

set -euo pipefail

echo "=== Circuit-Guided Surgical Pruning — Modal Setup ==="

# 1. Install Modal
echo "[1/5] Installing modal..."
pip install "modal>=0.56.0"

# 2. Authenticate with Modal (opens browser)
echo "[2/5] Authenticating with Modal..."
modal token new

# 3. Create the output volume
echo "[3/5] Creating Modal Volume: circuit-pruning-outputs..."
modal volume create circuit-pruning-outputs 2>/dev/null || echo "  Volume already exists."

# 4. Create the dataset volume
echo "[4/5] Creating Modal Volume: deepfake-datasets..."
modal volume create deepfake-datasets 2>/dev/null || echo "  Volume already exists."

# 5. Create the Secret group (remind user to fill it in)
echo "[5/5] Secret group 'circuit-pruning-secrets' must be created manually at:"
echo "  https://modal.com/secrets"
echo ""
echo "  Required keys:"
echo "    WANDB_API_KEY    — from https://wandb.ai/settings"
echo "    HF_TOKEN         — from https://huggingface.co/settings/tokens"
echo "    KAGGLE_USERNAME  — from https://www.kaggle.com/settings (for DFDC)"
echo "    KAGGLE_KEY       — from https://www.kaggle.com/settings → API → Create New Token"
echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Fill in secrets at https://modal.com/secrets"
echo "  2. Download datasets directly into Modal (no local upload, no FF++ password needed):"
echo "       modal run modal_jobs/modal_dataset_downloader.py::download_all"
echo "       (FF++ pulled from Kaggle: https://www.kaggle.com/datasets/xdxd003/ff-c23)"
echo "  3. Inspect what downloaded:"
echo "       modal run modal_jobs/modal_dataset_downloader.py::inspect"
echo "  4. Verify model setup:"
echo "       modal run modal_jobs/modal_app.py::verify_setup"
echo "  5. Run full pipeline:"
echo "       modal run --detach modal_jobs/modal_app.py"
