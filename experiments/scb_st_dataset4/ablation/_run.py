import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ablation_entries import run_ablation


def run(variant):
    run_ablation("scb_st_dataset4", variant)
