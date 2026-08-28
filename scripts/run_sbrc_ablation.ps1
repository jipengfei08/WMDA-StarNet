$ErrorActionPreference = "Stop"

python experiments/sbrc/ablation/train_starnet.py
python experiments/sbrc/ablation/train_WCA.py
python experiments/sbrc/ablation/train_MSA.py
python experiments/sbrc/ablation/train_WMDA.py

