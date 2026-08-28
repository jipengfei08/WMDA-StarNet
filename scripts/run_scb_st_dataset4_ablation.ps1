$ErrorActionPreference = "Stop"

python experiments/scb_st_dataset4/ablation/train_starnet.py
python experiments/scb_st_dataset4/ablation/train_WCA.py
python experiments/scb_st_dataset4/ablation/train_MSA.py
python experiments/scb_st_dataset4/ablation/train_WMDA.py

