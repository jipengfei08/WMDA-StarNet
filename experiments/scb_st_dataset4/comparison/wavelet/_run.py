import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.comparison_entries import run_wavelet


def run(method):
    run_wavelet("scb_st_dataset4", method)
