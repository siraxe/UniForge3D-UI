"""Model exports resolve lazily so output types can be imported independently."""
import importlib

_EXPORTS = {
    "AutoencoderHybrid": ".autoencoders.autoencoder_hybrid",
    "HybridFlowTransformerModel": ".transformers.transformer_hybrid_flow",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
