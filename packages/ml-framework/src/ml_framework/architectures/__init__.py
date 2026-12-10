"""Architectures: network families a Study can tune, and the registry of them.

Adding an Architecture takes a new module in a package of Architectures and
`@register_architecture` on its class; `load_architectures(package)` finds it.
"""

from ml_framework.architectures.base import Architecture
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
    "Architecture",
    "Choice",
    "DuplicateArchitectureError",
    "FloatRange",
    "SearchSpace",
    "load_architectures",
    "register_architecture",
    "unregistered_architectures",
]
