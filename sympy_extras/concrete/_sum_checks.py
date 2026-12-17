"""Checks and repairs of the closed forms of ``eval_sum_hyper``.

``hyperexpand`` gives a formula for generic parameters and argument: at
the argument 1 its terms may be infinite one by one (``Sum(1/((k +
1/2)*(k + 2)), (k, 0, oo))`` was ``nan``), and at the integers which are
the only values of the limit ``n`` a quotient of gamma functions may be
undefined (``Sum((-1)**k*binomial(n, k)**2, (k, 0, n))`` was ``gamma(1 -
n/2)/(gamma(1 - n)*gamma(n/2 + 1))``, which is ``nan`` for every even
``n``). The first ones, rational functions of the index, are summed by
partial fractions; the second ones are reflected; a formula which is shown
wrong at some values of the limit is not returned.

>>> from sympy_extras.core import Rational, Symbol, oo
>>> k = Symbol('k', integer=True)
>>> partial_fraction_sum(1/((k + 1)*(k + Rational(1, 2))), k, 0, oo)
4*log(2)
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, Rational, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['partial_fraction_sum', 'checked_closed_form']


def partial_fraction_sum(f: Expr, i: Symbol, low: ExprLike, high: ExprLike) -> Optional[Expr]:
    """The sum of a rational function of the index with rational
    coefficients and rational poles off the range (a product of gamma
    functions which is one too), by partial fractions: polygamma functions,
    Hurwitz zeta functions and, for an integer pole and a symbolic end,
    harmonic numbers; ``None`` for another summand, a divergent series or a
    polynomial part."""
    from sympy_extras.functions.combinatorial.numbers import harmonic
    from sympy_extras.functions.special.gamma_functions import polygamma
    from sympy_extras.functions.special.zeta_functions import zeta
    from sympy_extras.polys.partfrac import apart
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.gammasimp import combsimp
    a, b = to_expr(low), to_expr(high)
    g = f if f.is_rational_function(i) else combsimp(f)
    if not g.is_rational_function(i) or g.free_symbols != {i} or not isinstance(a, Integer):
        return None
    try:
        parts = Add.make_args(apart(together(g), i))
    except (PolynomialError, CoercionFailed, ValueError, NotImplementedError):
        return None
    infinite = isinstance(b, Infinity)
    total: Expr = Integer(0)
    residues: Expr = Integer(0)
    for part in parts:
        numerator, denominator = part.as_numer_denom()
        if numerator.has(i):
            return None
        constant, moving = denominator.as_independent(i, as_Add=False)
        base, exponent = moving.as_base_exp()
        slope = base.diff(i)
        if not isinstance(exponent, Integer) or exponent.p < 1 or not isinstance(slope, Rational) or slope == 0:
            return None
        shift = (base/slope).expand() - i
        c = numerator/(constant*slope**exponent)
        if not isinstance(shift, Rational) or not c.is_number:
            return None
        first = a + shift
        if isinstance(first, Integer) and first <= 0:
            return None  # (a pole in the range, or below it: the zeta functions have none of their formulas there)
        m = exponent.p
        if infinite:
            if m == 1:
                residues = residues + c
                total = total - c*polygamma(0, first)
            else:
                total = total + c*zeta(m, first)
        elif isinstance(first, Integer):
            order = (Integer(m),) if m > 1 else ()
            total = total + c*(harmonic(b + shift, *order) - harmonic(first - 1, *order))
        elif m == 1:
            total = total + c*(polygamma(0, b + shift + 1) - polygamma(0, first))
        else:
            total = total + c*(zeta(m, first) - zeta(m, b + shift + 1))
    if residues.expand() != 0:
        return None
    return total.expand()


def checked_closed_form(f: Expr, i: Symbol, a: Expr, b: Expr, closed: Optional[Expr]) -> Optional[Expr]:
    """``closed`` with its polar numbers unpolarified when nothing shows
    it wrong; the sum of a rational function by partial fractions when
    ``closed`` is undefined, or complex for a real summand; the closed form
    with its gamma functions reflected when this is defined; else
    ``None``."""
    from sympy_extras.core.numbers import ImaginaryUnit
    from sympy_extras.functions.elementary.complexes import PolarLift, unpolarify
    from sympy_extras.functions.elementary.exponential import ExpPolar
    from sympy_extras.functions.special.zeta_functions import LerchPhi
    if closed is not None and closed.has(ExpPolar, PolarLift) and not f.has(ExpPolar, PolarLift):
        closed = unpolarify(_ordinary_terms(closed))
    undefined = closed is None or closed.has(NaN, ComplexInfinity)
    if closed is None or undefined or closed.has(LerchPhi, ExpPolar) \
            or (closed.has(ImaginaryUnit) and not f.has(ImaginaryUnit)):
        rational = partial_fraction_sum(f, i, a, b)
        if rational is not None:
            return rational
    if closed is None or undefined:
        return None
    closed = _powers_combined(_factors_cancelled(closed))
    if isinstance(b, Infinity):
        return closed
    if not _shown_wrong(f, i, a, b, closed):
        return _with_small_ends(f, i, a, b, closed)
    reflected = _reflected(closed, b)
    if reflected is not None and not _shown_wrong(f, i, a, b, reflected):
        return _with_small_ends(f, i, a, b, reflected)
    return None


def _with_small_ends(f: Expr, i: Symbol, a: Expr, b: Expr, closed: Expr) -> Expr:
    """``closed``, or an expanded form of it, defined at the ends ``n = 0``
    and ``n = 1`` where the sum is (an empty sum is 0): ``Sum(binomial(n,
    k), (k, 1, n))`` was ``n*(2**n/n - 1/n)``, undefined at ``n = 0``; a
    case for the value which is left."""
    from sympy_extras.core.relational import eq
    from sympy_extras.core.logic import true
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.polys.rationaltools import together
    ends = [s for s in a.free_symbols | b.free_symbols if isinstance(s, Symbol)]
    if len(ends) != 1 or ends[0].is_integer is not True:
        return closed
    n = ends[0]
    others: dict[Basic, Basic] = {s: Rational(7*(3 + index) + 2, 5) for index, s in
                                  enumerate(t for t in closed.free_symbols | f.free_symbols if t not in (n, i))}

    def defined(e: Expr, size: int) -> bool:
        at = as_expr(e._xreplace_evaluated(others))._xreplace_evaluated({n: Integer(size)})
        return not at.has(NaN, ComplexInfinity)

    missing: dict[int, Expr] = {}
    for size in (0, 1):
        if n.is_positive is True and size == 0 or defined(closed, size):
            continue
        low, high = as_expr(a.subs(n, size)), as_expr(b.subs(n, size))
        if isinstance(low, Integer) and isinstance(high, Integer) and -1 <= high.p - low.p <= 40:
            value = add(*[as_expr(as_expr(f.subs(n, size)).subs(i, j)) for j in range(low.p, high.p + 1)])
            if not value.has(NaN, ComplexInfinity, Infinity):
                missing[size] = value
    if not missing:
        return closed
    for other in (closed.expand(), together(closed), together(closed).expand()):
        if all(defined(other, size) for size in missing) and not _shown_wrong(f, i, a, b, other):
            return other
    return piecewise(*[(value, eq(n, size)) for size, value in missing.items()], (closed, true))


def _factors_cancelled(e: Expr) -> Expr:
    """``e`` with ``c*(a/c + b/c)``, ``c`` a symbol, as ``a + b``: defined
    for ``c = 0`` too (``n*(2**n/n - 1/n)``, the sum of ``binomial(n, k)``
    from 1 to ``n``)."""
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Mul):
        if not isinstance(node, Mul):
            continue
        for c in node.args:
            inverse = Pow(c, Integer(-1)) if isinstance(c, Symbol) else None
            total = next((a for a in node.args if isinstance(a, Add)
                          and all(inverse in Mul.make_args(term) for term in a.args)), None) if inverse is not None else None
            if total is not None:
                rules[node] = mul(*[a for a in node.args if a not in (c, total)],
                                  add(*[c*term for term in total.args]))
                break
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _powers_combined(e: Expr) -> Expr:
    """``e`` with the powers of one symbolic integer exponent in a product
    as a power of the expanded product of their bases where no base is left
    in a denominator: ``b**n*(1 + z/b)**n`` is ``(b + z)**n``, defined for
    ``b = 0`` too, as ``Sum(binomial(n, k)*z**k*b**(n - k), (k, 0, n))``."""
    from sympy_extras.simplify.radsimp import denom
    from sympy_extras.polys.rationaltools import together
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Mul):
        if not isinstance(node, Mul):
            continue
        groups: dict[Expr, list[Expr]] = {}
        for factor in node.args:
            if isinstance(factor, Pow) and factor.exp.is_integer is True and factor.exp.free_symbols:
                groups.setdefault(factor.exp, []).append(factor)
        for exponent, factors in groups.items():
            bases = [factor.base for factor in factors if isinstance(factor, Pow)]
            if len(bases) < 2 or not any(denom(together(base)).free_symbols for base in bases):
                continue
            base = mul(*bases).expand()
            if not denom(together(base)).free_symbols:
                rules[node] = mul(*[a for a in node.args if a not in factors])*base**exponent
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _ordinary_terms(e: Expr) -> Expr:
    """``e`` with the polar numbers which are terms of sums made ordinary:
    a sum is no polar number, and ``log(1 - exp_polar(5*I*pi/3))``, which
    ``unpolarify`` keeps, has no numerical value."""
    from sympy_extras.functions.elementary.complexes import unpolarify
    from sympy_extras.functions.elementary.exponential import ExpPolar
    while True:
        rules: dict[Basic, Basic] = {}
        for node in e.atoms(Add):
            if isinstance(node, Add) and node.has(ExpPolar) and unpolarify(node) != node:
                rules[node] = unpolarify(node)
        # (the innermost sums first)
        rules = {node: value for node, value in rules.items()
                 if not any(other != node and node.has(other) for other in rules)}
        if not rules:
            return e
        e = as_expr(e._xreplace_evaluated(rules))


def _shown_wrong(f: Expr, i: Symbol, a: Expr, b: Expr, closed: Expr) -> bool:
    """Whether ``closed`` is no number, or another one than the sum, at
    some small values of the integer symbols of the limits."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.concrete.summations import _numerically_different
    from sympy_extras.core.sorting import default_sort_key
    ends = sorted(a.free_symbols | b.free_symbols, key=default_sort_key)
    if not ends or not all(s.is_integer is True for s in ends):
        return False
    others = sorted((f.free_symbols | closed.free_symbols) - set(ends) - {i}, key=default_sort_key)
    point: dict[Basic, Basic] = {}
    integers: list[Basic] = list(ends)
    for index, s in enumerate(others):
        point[s] = Integer(7 + 2*index) if s.is_integer is True else Rational(7*(3 + index) + 2, 5)
    for size in (2, 3, 4, 5):
        values = dict(point)
        for index, end in enumerate(integers):
            values[end] = Integer(size + index)
        low, high = as_expr(a._xreplace_evaluated(values)), as_expr(b._xreplace_evaluated(values))
        if not (isinstance(low, Integer) and isinstance(high, Integer) and 0 <= high.p - low.p <= 40):
            continue
        at = as_expr(closed._xreplace_evaluated(values))
        term = as_expr(f._xreplace_evaluated(values))
        exact = add(*[as_expr(term.subs(i, j)) for j in range(low.p, high.p + 1)])
        if at.has(Sum) or exact.has(NaN, ComplexInfinity, Infinity):
            continue
        if _numerically_different(at, exact):
            return True
    return False


def _reflected(closed: Expr, b: Expr) -> Optional[Expr]:
    """``closed`` with ``gamma(c - m*n)``, ``m > 0``, by the reflection
    formula ``gamma(-u) = -pi/(sin(pi*u)*gamma(1 + u))``, and the quotients
    of the sines, ``sin(2*t) = 2*sin(t)*cos(t)``, reduced; ``None`` when
    there is no such gamma function."""
    from sympy_extras.functions.elementary.trigonometric import Sin, cos, sin
    from sympy_extras.functions.special.gamma_functions import Gamma, gamma
    symbols = [s for s in b.free_symbols if isinstance(s, Symbol)]
    if len(symbols) != 1:
        return None
    n = symbols[0]
    t = Dummy('t')  # (no integer: sin(pi*n) is 0)
    e = as_expr(closed._xreplace_evaluated({n: t}))
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Gamma):
        u = node.args[0]
        if not isinstance(u, Expr):
            continue
        slope = u.diff(t)
        constant = u.subs(t, 0)
        if not (isinstance(slope, Rational) and slope < 0 and isinstance(constant, Integer)):
            continue
        j = max(constant.p, 0)
        v = (j - u).expand()
        rules[node] = mul(*[u - k for k in range(1, j + 1)])*(-pi/(sin(pi*v)*gamma(1 + v)))
    if not rules:
        return None
    e = as_expr(e._xreplace_evaluated(rules))
    sines = {node.args[0] for node in e.atoms(Sin)}
    doubled: dict[Basic, Basic] = {}
    for argument in sines:
        if isinstance(argument, Expr) and (argument/2).expand() in sines:
            half = (argument/2).expand()
            doubled[sin(argument)] = 2*sin(half)*cos(half)
    e = as_expr(e._xreplace_evaluated(doubled)).expand()
    e = add(*[mul(*Mul.make_args(term)) for term in Add.make_args(e)])
    return as_expr(e._xreplace_evaluated({t: n}))
