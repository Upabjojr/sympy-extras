"""The residue of an expression at a point (SymPy's ``residue``): the
coefficient of ``1/(x - x0)`` in its Laurent series.

Examples
========

>>> from sympy_extras.core import Symbol, Integer
>>> from sympy_extras.functions import exp, gamma, sin
>>> from sympy_extras.series import residue
>>> x = Symbol('x')
>>> residue(1/x, x, 0), residue(exp(x)/x**3, x, 0), residue(1/sin(x)**2, x, 0)
(1, 1/2, 0)
>>> residue(gamma(x), x, Integer(-2))
1/2
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/residues.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; SymPy's as_coeff_mul(x) is spelled out; the essential
# singularities of entire functions of 1/x are not SymPy's.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Optional

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer
from sympy_extras.core.order import Order
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.functions.elementary.trigonometric import Cos, Sin

__all__ = ['residue']


def _coeff_mul(e: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """SymPy's ``e.as_coeff_mul(x)``, the dependent factors multiplied:
    the factors free of ``x`` and the others."""
    if isinstance(e, Mul):
        free = [f for f in e.args if isinstance(f, Expr) and not f.has(x)]
        dep = [f for f in e.args if isinstance(f, Expr) and f.has(x)]
        return mul(*free), mul(*dep)
    if e.has(x):
        return Integer(1), e
    return e, Integer(1)


def _essential_residue(e: Expr, x: Symbol) -> Optional[Expr]:
    """The residue at 0 of a sum of products of integer powers of ``x``
    and of functions of ``1/x`` which are entire (exponentials, sines,
    ... of polynomials in ``1/x``), when one of these occurs: such a
    function is analytic in ``w = 1/x`` for every ``w`` but 0, so that its
    Laurent series in ``x`` at 0 is the one in ``w`` at 0, and the residue
    is the coefficient of ``w``; ``None`` for another expression.

    ``x**2*exp(1/x)`` had the residue 0 (in SymPy too), and has 1/6."""
    w = Dummy('w')
    if not e.has(Exp, Sin, Cos, Sinh, Cosh):
        return None
    g = e.subs(x, 1/w)
    found = False
    least = 0
    for term in Add.make_args(g):
        shift = 0
        for factor in Mul.make_args(term):
            if not factor.has(w):
                continue
            base, exponent = factor.as_base_exp() if not isinstance(factor, Exp) else (factor, Integer(1))
            if base == w and isinstance(exponent, Integer):
                shift += exponent.p
                continue
            if not isinstance(exponent, Integer) or exponent.p < 0 or not isinstance(base, (Exp, Sin, Cos, Sinh, Cosh)):
                return None
            inner = base.args[0]
            if not isinstance(inner, Expr) or inner.is_polynomial(w) is not True:
                return None
            found = True
        least = min(least, shift)
    if not found:
        return None
    # (the orders below w are lost by the powers of w in the denominators)
    expansion = (g*w**(-least)).expand().series(w, Integer(0), 2 - least).removeO().expand()
    return expansion.coeff(w, 1 - least)


def _residue_of_symbolic_order(e: Expr, x: Symbol) -> Optional[Expr]:
    """The residue at 0 of ``k*exp(c*x + d)*x**(-n)`` for a positive integer
    ``n`` with symbols, ``k*exp(d)*c**(n - 1)/factorial(n - 1)``: the series
    has no term ``1/x`` to be read (sympy/sympy#31275, V217)."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.exponential import exp
    order: Expr = Integer(0)
    exponent: Expr = Integer(0)
    k: Expr = Integer(1)
    for factor in Mul.make_args(e):
        if not isinstance(factor, Expr):
            return None
        if not factor.has(x):
            k = k*factor
        elif isinstance(factor, Exp):
            exponent = exponent + as_expr(factor.args[0])
        elif isinstance(factor, Pow) and factor.base == x and not factor.exp.has(x):
            order = order - factor.exp
        elif factor == x:
            order = order - 1
        else:
            return None
    if not order.free_symbols or order.is_integer is not True or order.is_positive is not True:
        return None
    c = exponent.diff(x)
    if c.has(x):
        return None
    d = as_expr(exponent.subs(x, Integer(0)))
    return k*exp(d)*c**(order - 1)/factorial(order - 1)


# PORTED FROM SYMPY: sympy/series/residues.py:residue
@evaluating
def residue(expr: ExprLike, x: Symbol, x0: ExprLike) -> Expr:
    """The residue of ``expr`` at ``x = x0``: the coefficient of
    ``1/(x - x0)`` in the Laurent series (``NotImplementedError`` for a
    series of another form)."""
    e = to_expr(expr)
    point = to_expr(x0)
    if point != 0:
        shifted = e.subs(x, x + point)
        assert isinstance(shifted, Expr)
        e = shifted
    essential = _essential_residue(e, x)
    if essential is not None:
        return essential
    symbolic = _residue_of_symbolic_order(e, x)
    if symbolic is not None:
        return symbolic
    s = e
    for n in (0, 1, 2, 4, 8, 16, 32):
        s = e.nseries(x, n=n)
        order = s.getn()
        if not s.has(Order) or (order is not None and order.is_nonnegative is True):
            break
    collected = s.removeO().collect(x)
    res: Expr = Integer(0)
    for arg in (collected.args if isinstance(collected, Add) else (collected,)):
        assert isinstance(arg, Expr)
        c, m = _coeff_mul(arg, x)
        if not (m == 1 or m == x or (isinstance(m, Pow) and isinstance(m.args[1], Integer))):
            raise NotImplementedError('term of unexpected form: %s' % m)
        if m == 1/x:
            res = res + c
    return res
