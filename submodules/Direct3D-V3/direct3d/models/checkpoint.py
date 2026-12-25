import torch
from safetensors import safe_open

from . import int8
from .sparse_dit import SparseDiT


def _present(names, key, prefix):
    """True when *key* is stored normally or as an INT8 (q8 + scale) pair."""
    return prefix + key in names or (
        prefix + key + int8.Q_SUFFIX in names and prefix + key + int8.S_SUFFIX in names
    )


def load_denoiser(path, config, dtype, *, allow_wrapped=False):
    """Load a SparseDiT checkpoint in full precision or INT8 (w8g32) format.

    INT8 weights (visualbruno/Direct3D-V3-1.1-int8, models/int8.py) are
    dequantized to *dtype* while loading, so the model is a regular
    SparseDiT afterwards and the rest of the pipeline is unchanged.
    """
    with torch.device("meta"):
        model = SparseDiT(**config)
    keys = list(model.state_dict().keys())
    with safe_open(path, framework="pt", device="cpu") as archive:
        names = set(archive.keys())
        metadata = archive.metadata() or {}
        group = int(metadata.get("group", int8.DEFAULT_GROUP))
        is_int8 = metadata.get("format") == int8.FORMAT or any(
            name.endswith(int8.Q_SUFFIX) for name in names
        )
        prefix = ""
        if not all(_present(names, key, "") for key in keys):
            prefixes = ("", "model.", "model.model.") if allow_wrapped else ()
            for candidate in prefixes:
                if all(_present(names, key, candidate) for key in keys):
                    prefix = candidate
                    break
            else:
                raise ValueError(f"Checkpoint {path} does not match the configured SparseDiT parameters.")
        tensors = {}
        for key in keys:
            q8_key = prefix + key + int8.Q_SUFFIX
            scale_key = prefix + key + int8.S_SUFFIX
            if is_int8 and q8_key in names and scale_key in names:
                tensors[key] = int8.dequantize(
                    archive.get_tensor(q8_key), archive.get_tensor(scale_key), group, dtype
                )
            else:
                tensors[key] = archive.get_tensor(prefix + key).to(dtype=dtype)
    model.load_state_dict(tensors, assign=True, strict=True)
    return model.eval()
