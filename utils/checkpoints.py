"""Checkpoint loading helpers, including original-research key compatibility."""

from __future__ import annotations

from collections import OrderedDict

import torch


LEGACY_KEY_RENAMES = ((".eca.", ".wca."), (".spatial_att.", ".msa."))


def _unwrap_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                return candidate
    return checkpoint


def normalize_state_dict_keys(state_dict):
    """Normalize DataParallel and legacy WCA/MSA attribute names."""

    normalized = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        for old, new in LEGACY_KEY_RENAMES:
            key = key.replace(old, new)
        normalized[key] = value
    return normalized


def load_model_checkpoint(model, checkpoint_path, map_location="cpu", strict=True):
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    state_dict = normalize_state_dict_keys(_unwrap_state_dict(checkpoint))
    return model.load_state_dict(state_dict, strict=strict)


__all__ = ["load_model_checkpoint", "normalize_state_dict_keys"]
