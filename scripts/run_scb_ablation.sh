#!/usr/bin/env bash
set -euo pipefail

echo "=============================================="
echo "SCB-ST-Dataset4 Ablation Experiments"
echo "=============================================="

echo ""
echo ">>> Experiment 1: StarNet Baseline"
python experiments/scb_st_dataset4/ablation/train_starnet.py

echo ""
echo ">>> Experiment 2: WCA-StarNet (+WCA)"
python experiments/scb_st_dataset4/ablation/train_WCA.py

echo ""
echo ">>> Experiment 3: MSA-StarNet (+MSA)"
python experiments/scb_st_dataset4/ablation/train_MSA.py

echo ""
echo ">>> Experiment 4: WMDA-StarNet (final)"
python experiments/scb_st_dataset4/ablation/train_WMDA.py

echo ""
echo "=============================================="
echo "All SCB-ST-Dataset4 ablation experiments completed!"
echo "=============================================="
