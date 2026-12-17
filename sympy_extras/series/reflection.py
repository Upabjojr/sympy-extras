"""Limits of gamma and polygamma functions whose argument goes to ``-oo``,
across their poles: the functions are written by the reflection formulas

.. math::

    \\Gamma(u) = \\frac{\\pi}{\\sin(\\pi u)\\,\\Gamma(1 - u)}, \\qquad
    \\psi^{(m)}(u) = (-1)^m \\psi^{(m)}(1 - u) - \\pi\\frac{d^m}{du^m}\\cot(\\pi u)

with arguments going to ``oo`` and trigonometric functions
(https://dlmf.nist.gov/5.5.E3, https://dlmf.nist.gov/5.15.E6). The
expansions at infinity of ``gamma`` and ``digamma`` do not hold at ``-oo``:
the limit of ``gamma(1/2 - x)/gamma(-x)``, which is ``-sin(pi*x)/cos(pi*x)``
times a positive function, was 1.

>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import gamma
>>> x = Symbol('x')
>>> reflected(gamma(-x), x, oo, '-')
-pi/(sin(pi*x)*gamma(x + 1))
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.limits import limit
from sympy_extras.core.numbers import Integer, NegativeInfinity, pi
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['reflected']


def _crossing(e: Expr, z: Symbol, z0: Expr, dir: str) -> list[Expr]:
    """The gamma, polygamma and harmonic functions in ``e`` whose argument
    goes to ``-oo``."""
    from sympy_extras.functions.combinatorial.numbers import Harmonic
    from sympy_extras.functions.special.gamma_functions import Gamma, LogGamma, PolyGamma
    found: list[Expr] = []
    for node in sorted(e.atoms(Gamma, LogGamma, PolyGamma, Harmonic), key=str):
        if not isinstance(node, (Gamma, LogGamma, PolyGamma, Harmonic)):
            continue
        u = node.args[0] if isinstance(node, Harmonic) else node.args[-1]
        if not isinstance(u, Expr) or not u.has(z) or (isinstance(node, PolyGamma) and node.args[0].has(z)):
            continue
        try:
            end = limit(u, z, z0, dir)
        except (NotImplementedError, ValueError, PoleError):
            continue
        if isinstance(end, NegativeInfinity):
            found.append(node)
    return found


def reflected(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """``e`` without gamma and polygamma functions whose argument goes to
    ``-oo`` as ``z`` goes to ``z0``; ``e`` itself when there is none;
    ``None`` when one cannot be written otherwise (``loggamma``, whose
    branches change at every pole, ``harmonic``)."""
    from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, FallingFactorial, RisingFactorial
    from sympy_extras.functions.elementary.trigonometric import cot, sin
    from sympy_extras.functions.special.beta_functions import Beta
    from sympy_extras.functions.special.gamma_functions import Gamma, PolyGamma, gamma, polygamma
    from sympy_extras.simplify.gammasimp import gammasimp
    kinds = (Factorial, Binomial, RisingFactorial, FallingFactorial, Beta)
    with_gamma = e
    for kind in kinds:
        if any(node.has(z) for node in with_gamma.atoms(kind)):
            with_gamma = as_expr(with_gamma.rewrite(kind, Gamma))
    if not _crossing(with_gamma, z, z0, dir):
        return e
    simpler = gammasimp(with_gamma)
    crossing = _crossing(simpler, z, z0, dir)
    rules: dict[Basic, Basic] = {}
    for node in crossing:
        u = as_expr(node.args[-1])
        if isinstance(node, Gamma):
            rules[node] = pi/(sin((pi*u).expand())*gamma((1 - u).expand()))
        elif isinstance(node, PolyGamma) and isinstance(node.args[0], Integer) and node.args[0].p >= 0:
            m = node.args[0].p
            t = Dummy('t')
            cotangent = cot(pi*t)
            for _ in range(m):
                cotangent = cotangent.diff(t)
            rules[node] = (-1)**m*polygamma(m, (1 - u).expand()) - pi*as_expr(cotangent.subs(t, u.expand()))
        else:
            return None
    return as_expr(simpler._xreplace_evaluated(rules)) if rules else simpler
