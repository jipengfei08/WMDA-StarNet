"""Factories shared by the four ablation entry points on both datasets."""

from experiments._common import run_experiment
from models.variants.MSA_starnet import build_MSA_starnet
from models.variants.WCA_starnet import build_WCA_starnet
from models.variants.WMDA_starnet import build_wmda_starnet
from models.variants.starnet_s150 import build_baseline


BUILDERS = {
    "starnet": ("StarNet-s150", build_baseline),
    "wca": ("WCA-StarNet", build_WCA_starnet),
    "msa": ("MSA-StarNet", build_MSA_starnet),
    "wmda": ("WMDA-StarNet", build_wmda_starnet),
}


def run_ablation(dataset, variant):
    model_name, builder = BUILDERS[variant]
    run_experiment(
        dataset=dataset,
        group="ablation",
        model_name=model_name,
        build_model=lambda num_classes, _img_size: builder(num_classes=num_classes),
    )


__all__ = ["BUILDERS", "run_ablation"]
