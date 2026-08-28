#!/usr/bin/env bash
set -euo pipefail

echo "=============================================="
echo "SBRC Ablation Experiments"
echo "=============================================="

echo ""
echo ">>> Experiment 1: StarNet Baseline"
python experiments/sbrc/ablation/train_starnet.py

echo ""
echo ">>> Experiment 2: WCA-StarNet (+WCA)"
python experiments/sbrc/ablation/train_WCA.py

echo ""
echo ">>> Experiment 3: MSA-StarNet (+MSA)"
python experiments/sbrc/ablation/train_MSA.py

echo ""
echo ">>> Experiment 4: WMDA-StarNet (final)"
python experiments/sbrc/ablation/train_WMDA.py

echo ""
echo "=============================================="
echo "All ablation experiments completed!"
echo "=============================================="
