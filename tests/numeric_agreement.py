"""The comparison of results which carry floats: the same tree of tuples,
and leaves whose values agree to a relative tolerance."""
from __future__ import annotations

from typing import Callable, Union

from sympy_extras.core import Expr, Tuple
from sympy_extras.core.basic import Basic

Outcome = Union[Basic, str]


def outcome(f: Callable[[], Basic]) -> Outcome:
    """The result, or the name of the exception; a port gap fails."""
    try:
        return f()
    except NotImplementedError as e:
        assert 'not ported' not in str(e), str(e)
        return 'NotImplementedError'
    except (ArithmeticError, TypeError, ValueError) as e:
        return type(e).__name__


def close(a: Basic, b: Basic, tolerance: float) -> bool:
    if a == b:
        return True
    if isinstance(a, Tuple) and isinstance(b, Tuple):
        return len(a.args) == len(b.args) and all(close(u, v, tolerance) for u, v in zip(a.args, b.args))
    if not isinstance(a, Expr) or not isinstance(b, Expr) or a.free_symbols != b.free_symbols:
        return False
    # the values at one point: each symbol at a decimal number
    point = {s: 0.37 + 0.11*k for k, s in enumerate(sorted(a.free_symbols, key=str))}
    u, v = complex(a.subs(point).evalf(20)), complex(b.subs(point).evalf(20))
    return abs(u - v) <= tolerance*max(1.0, abs(v))


def assert_close(rust: Callable[[], Basic], python: Callable[[], Basic], tolerance: float = 1e-10) -> None:
    got, expected = outcome(rust), outcome(python)
    if isinstance(got, str) or isinstance(expected, str):
        assert got == expected, (str(got), str(expected))
    else:
        assert close(got, expected, tolerance), (str(got), str(expected))
