"""Validate the public inference configuration before constructing a model."""

import inspect


def constructor_parameters(cls):
    return {
        name for name, parameter in inspect.signature(cls.__init__).parameters.items()
        if name != "self" and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
        )
    }


def validate_config(config, *, allowed, name, required=()):
    values = dict(config)
    unknown = values.keys() - allowed
    missing = set(required) - values.keys()
    if unknown or missing:
        raise ValueError(f"{name} has unknown keys {sorted(unknown)} and missing keys {sorted(missing)}")
    return values
