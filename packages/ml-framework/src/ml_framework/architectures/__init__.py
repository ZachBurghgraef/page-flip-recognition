"""Architectures: network families a Study can tune, and the registry of them.

An Architecture is built from a per-example input shape and a number of
outputs; the Project injects how it is trained. Adding one takes a new module
and `@register_architecture` on its class; `load_architectures()` finds it.
"""

from ml_framework.architectures.base import TRAINING_KEYS, Architecture
from ml_framework.architectures.registry import (
    ARCHITECTURES,
    DuplicateArchitectureError,
    load_architectures,
    register_architecture,
    unregistered_architectures,
)
from ml_framework.architectures.search_space import Choice, FloatRange, SearchSpace

__all__ = [
    "ARCHITECTURES",
    "TRAINING_KEYS",
    "Architecture",
    "Choice",
    "DuplicateArchitectureError",
    "FloatRange",
    "SearchSpace",
    "load_architectures",
    "register_architecture",
    "unregistered_architectures",
]
