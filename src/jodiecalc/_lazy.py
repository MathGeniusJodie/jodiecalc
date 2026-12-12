"""Deferred module imports, so plain arithmetic doesn't pay for loading sympy."""
from __future__ import annotations

import importlib.util
import sys

__all__ = ["lazy_import"]


def lazy_import(name):
    """Return module ``name``, executing it only on first attribute access.

    This is the ``importlib.util.LazyLoader`` recipe from the importlib docs."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.find_spec(name)
    if spec is None:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)
    loader = importlib.util.LazyLoader(spec.loader)
    spec.loader = loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module
