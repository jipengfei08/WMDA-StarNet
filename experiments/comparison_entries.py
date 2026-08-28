"""Factory shared by the paper wavelet-comparison entries."""

from experiments._common import run_experiment
from models.comparison.starnet_wavelet import build_wavelet_starnet

WAVELET_LABELS = {
    "morlet": "Morlet-WMDA-StarNet",
    "bump": "Bump-WMDA-StarNet",
    "gaussian": "Gaussian-WMDA-StarNet",
    "gaussian_3rd": "Gaussian3rd-WMDA-StarNet",
    "haar": "Haar-WMDA-StarNet",
    "mexican_hat": "MexicanHat-WMDA-StarNet",
    "shannon": "Shannon-WMDA-StarNet",
    "sinc": "Sinc-WMDA-StarNet",
}


def run_wavelet(dataset, wavelet_type):
    run_experiment(
        dataset=dataset,
        group="comparison/wavelet",
        model_name=WAVELET_LABELS[wavelet_type],
        build_model=lambda num_classes, _img_size: build_wavelet_starnet(
            wavelet_type, num_classes
        ),
    )


__all__ = ["WAVELET_LABELS", "run_wavelet"]
