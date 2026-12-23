"""sympy-extras: a fully typed computer algebra system.

It has its own core of expressions (:mod:`sympy_extras.core`); the native
modules do not import SymPy, whose objects are accepted through the modules
named ``*_sympy`` and :mod:`sympy_extras.interop`. See the README for the
scope and the stability policy of this package.
"""
from __future__ import annotations

__version__ = "0.0.3"

__all__ = ["__version__"]
