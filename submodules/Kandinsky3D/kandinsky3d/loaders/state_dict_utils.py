"""Remap legacy hub prefixes (dit.* / vae.*) to native kandinsky3d module names."""

from __future__ import annotations

from typing import Dict, Iterable


def remap_transformer_state_dict(state: Dict[str, object]) -> Dict[str, object]:
    if not any(key.startswith("dit.") for key in state):
        return dict(state)
    out: Dict[str, object] = {}
    for key, value in state.items():
        if key.startswith("dit."):
            key = key[len("dit.") :]
        out[key] = value
    return out


def remap_vae_state_dict(
    state: Dict[str, object], *,
    skip_prefixes: Iterable[str] = ("encoder.", "field.out_grad."),
) -> Dict[str, object]:
    """Select inference weights; original checkpoints also contain encoder/DC heads."""
    out: Dict[str, object] = {}
    for key, value in state.items():
        if key.startswith("vae."):
            key = key[len("vae.") :]
        if any(key.startswith(prefix) for prefix in skip_prefixes):
            continue
        out[key] = value
    return out
