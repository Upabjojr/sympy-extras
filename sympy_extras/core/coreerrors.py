"""The exceptions of the core."""
from __future__ import annotations

__all__ = ['BaseCoreError', 'NoLeadingTerm', 'NonCommutativeExpression', 'PoleError', 'PrecisionExhausted',
           'UnknownSignError']


class BaseCoreError(Exception):
    """The base class of the errors of the core."""


class NonCommutativeExpression(BaseCoreError):
    """An operation which needs commutative factors met noncommutative ones."""


class PoleError(BaseCoreError):
    """A series expansion was asked at a pole it cannot handle."""


class PrecisionExhausted(ArithmeticError):
    """A numerical evaluation could not reach the precision asked for."""


class UnknownSignError(NotImplementedError):
    """A limit or an expansion depends on the sign of an expression with
    symbols which their assumptions do not decide (``w**b`` at ``w = 0``
    for a symbol ``b``)."""


class NoLeadingTerm(NotImplementedError):
    """Gruntz's algorithm found no leading term ``c*w**e`` in the most
    rapidly varying ``w`` (the coefficient still depends on ``w``: a bounded
    oscillation such as ``floor(1/w)*w``); ``limit`` leaves the limit
    unevaluated."""
