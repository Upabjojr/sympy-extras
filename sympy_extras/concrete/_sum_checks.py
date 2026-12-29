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

A sum with the term ``1/0`` is not defined, and a closed form which has a
value there hides it: ``Sum(1/((k + b)*(k + b + 1)), (k, 0, n))`` telescopes
to ``1/b - 1/(b + n + 1)``, which is ``-1 - 1/n`` at ``b = -1``.
:func:`with_pole_cases` gives such values of the parameters a case, the
unevaluated sum; :func:`with_point_cases` the isolated values of the parameters at which
the closed form is undefined (``((z + 1)**(n + 1) - 1)/(z*(n + 1))`` at
``z = 0``), or a factor 0 hides a denominator of it which vanishes.

>>> from sympy_extras.core import Rational, Symbol, oo
>>> k = Symbol('k', integer=True)
>>> partial_fraction_sum(1/((k + 1)*(k + Rational(1, 2))), k, 0, oo)
4*log(2)
"""
from __future__ import annotations

import itertools
from typing import Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, Or, and_, or_
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational, nan, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['partial_fraction_sum', 'checked_closed_form', 'with_pole_cases', 'with_point_cases',
           'with_cases_at_zero_powers', 'with_cases_below_a_bound', 'with_range_condition', 'with_cases_at_the_ends',
           'joined_cases', 'sum_of_zero_powers', 'zero_powers', 'without_redundant_cases', 'with_constant_below']

#: the small integers at which the symbols of the condition of a pole are sampled
_SMALL = (3, 4, 5, 2, 1, 0, -1, -2, -3, -4)


def term_at(f: Expr, i: Symbol, j: Expr) -> Expr:
    """The term of ``f`` at ``i = j``: ``nan`` where a function of it is
    not defined and raises ``ValueError`` (``tribonacci(-1)``,
    ``fibonacci(0, x)``), as for a term ``1/0``. The checks evaluate the
    summand and the closed forms below the range (Karr's convention), where
    the sum of such a summand is not defined (known bugs, batch 29)."""
    try:
        return as_expr(f.subs(i, j))
    except ValueError:
        return nan


def value_at(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` after the substitution ``rule``, evaluated: ``nan`` where a
    function of it is not defined and raises ``ValueError`` (:func:`term_at`)."""
    try:
        return as_expr(e._xreplace_evaluated(rule))
    except ValueError:
        return nan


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
        closed = principal_polars(unpolarify(_ordinary_terms(closed)))
    undefined = closed is None or closed.has(NaN, ComplexInfinity)
    if closed is None or undefined or closed.has(LerchPhi, ExpPolar) \
            or (closed.has(ImaginaryUnit) and not f.has(ImaginaryUnit)):
        rational = partial_fraction_sum(f, i, a, b)
        if rational is not None:
            return rational
    if closed is None or undefined:
        return None
    closed = _powers_combined(_factors_cancelled(_divergent_lerchphis_cancelled(closed)))
    if isinstance(b, Infinity):
        return closed
    if not _shown_wrong(f, i, a, b, closed):
        return _with_small_ends(f, i, a, b, closed)
    reflected = _reflected(closed, b)
    if reflected is not None and not _shown_wrong(f, i, a, b, reflected):
        return _with_small_ends(f, i, a, b, reflected)
    return None


def principal_polars(e: Expr) -> Expr:
    """``e`` with each ``exp_polar(I*t)`` which is a number of the principal
    sheet where it stands made ``exp(I*t)``: anywhere for ``-pi < t <=
    pi``, where the functions with a branch cut take their principal
    value, and as a factor or a term, or in the argument of an entire
    function, for any real ``t``. ``exp(-I*pi*a)*lowergamma(a,
    exp_polar(I*pi))``, the sum of ``1/((a + k)*factorial(k))`` from 0 to
    ``oo``, is ``exp(-I*pi*a)*lowergamma(a, -1)``.

    Examples
    ========

    >>> from sympy_extras.core import I, pi, symbols
    >>> from sympy_extras.functions import exp, exp_polar, lowergamma
    >>> from sympy_extras.concrete._sum_checks import principal_polars
    >>> a = symbols('a')
    >>> principal_polars(exp(-I*pi*a)*lowergamma(a, exp_polar(I*pi)))
    exp(-I*pi*a)*lowergamma(a, -1)
    >>> principal_polars(a*exp_polar(3*I*pi/2)), principal_polars(lowergamma(a, a*exp_polar(I*pi)))
    (-I*a, lowergamma(a, a*exp_polar(I*pi)))
    """
    from sympy_extras.core.numbers import ImaginaryUnit
    from sympy_extras.functions.elementary.exponential import ExpPolar, exp
    safe: dict[Basic, bool] = {}

    def principal(node: Basic) -> bool:
        ratio = (as_expr(node.args[0])/(ImaginaryUnit()*pi)).expand()
        return isinstance(ratio, Rational) and -ratio.q < ratio.p <= ratio.q

    def walk(node: Basic, sheet: int) -> None:
        if isinstance(node, ExpPolar):
            ok = sheet == _ANY_SHEET or (sheet == _PRINCIPAL_SHEET and principal(node))
            safe[node] = safe.get(node, True) and ok
            return
        for argument, inside in _sheets_of_the_arguments(node, sheet):
            walk(argument, inside)

    walk(e, _ANY_SHEET)
    rules: dict[Basic, Basic] = {node: exp(as_expr(node.args[0])) for node, ok in safe.items() if ok}
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


#: a polar number taken as its value, on the principal sheet of a function with a branch cut, or on another one
_ANY_SHEET, _PRINCIPAL_SHEET, _OTHER_SHEET = 0, 1, 2


def _sheets_of_the_arguments(node: Basic, sheet: int) -> list[tuple[Basic, int]]:
    """The arguments of ``node`` with how a polar number there is taken
    (:data:`_ANY_SHEET`, ...): on the principal sheet in the argument of
    a function with a branch cut and in the base of a power with a
    noninteger exponent; in a product as the product is when the other
    factors are positive numbers, else on a sheet which is not known."""
    from sympy_extras.functions.elementary.exponential import Exp, ExpPolar
    from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.functions.special.error_functions import Erf, Erfc, Erfi
    from sympy_extras.functions.special.gamma_functions import LowerGamma, UpperGamma
    if sheet == _OTHER_SHEET:
        return [(argument, _OTHER_SHEET) for argument in node.args]
    if isinstance(node, Add) or (isinstance(node, Mul) and sheet == _ANY_SHEET):
        return [(argument, _ANY_SHEET) for argument in node.args]
    if isinstance(node, Mul):
        others = [argument for argument in node.args if not argument.has(ExpPolar)]
        positive = len(others) == len(node.args) - 1 and all(isinstance(o, Expr) and o.is_positive is True
                                                               for o in others)
        return [(argument, _PRINCIPAL_SHEET if positive else _OTHER_SHEET) for argument in node.args]
    if isinstance(node, Pow):
        return [(node.base, _ANY_SHEET if isinstance(node.exp, Integer) else _PRINCIPAL_SHEET), (node.exp, _ANY_SHEET)]
    if isinstance(node, (Exp, Sin, Cos, Sinh, Cosh, Erf, Erfc, Erfi)):
        return [(argument, _ANY_SHEET) for argument in node.args]
    if isinstance(node, (LowerGamma, UpperGamma)):
        return [(node.args[0], _ANY_SHEET), (node.args[1], _PRINCIPAL_SHEET)]
    return [(argument, _PRINCIPAL_SHEET) for argument in node.args]


def _divergent_lerchphis_cancelled(closed: Expr) -> Expr:
    """``closed`` with its divergent series ``lerchphi(1, 1, z) = sum(1/(k +
    z))`` written ``-digamma(z)`` when their coefficients add up to 0, so
    that the divergent parts cancel: the sum of ``1/(k**2 - a**2)`` from 1
    to ``oo`` was ``(lerchphi(1, 1, 1 - a) - lerchphi(1, 1, a + 1))/(2*a)``,
    which has no value (``oo - oo``) at any ``a``."""
    from sympy_extras.functions.special.gamma_functions import digamma
    from sympy_extras.functions.special.zeta_functions import LerchPhi
    divergent = [node for node in closed.atoms(LerchPhi)
                 if isinstance(node, LerchPhi) and node.args[0] == 1 and node.args[1] == 1]
    if not divergent:
        return closed
    expanded = closed.expand()
    coefficients = [expanded.coeff(node) for node in divergent]
    rest = (expanded - add(*[c*node for c, node in zip(coefficients, divergent)])).expand()
    if rest.has(*divergent) or add(*coefficients).cancel() != 0:
        return closed
    rule: dict[Basic, Basic] = {node: -digamma(as_expr(node.args[2])) for node in divergent}
    return as_expr(closed._xreplace_evaluated(rule))


def _with_small_ends(f: Expr, i: Symbol, a: Expr, b: Expr, closed: Expr) -> Expr:
    """``closed``, or an expanded form of it, defined at the ends ``n = 0``
    and ``n = 1`` where the sum is (an empty sum is 0): ``Sum(binomial(n,
    k), (k, 1, n))`` was ``n*(2**n/n - 1/n)``, undefined at ``n = 0``; a
    case for the value which is left."""
    from sympy_extras.core.relational import eq
    from sympy_extras.core.logic import true
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    from sympy_extras.polys.rationaltools import together
    ends = [s for s in a.free_symbols | b.free_symbols if isinstance(s, Symbol)]
    if len(ends) != 1 or ends[0].is_integer is False:
        return closed
    n = ends[0]
    parameters = sorted((t for t in closed.free_symbols | f.free_symbols if t not in (n, i)), key=str)
    # (a sample of small values too: a branch for Abs(z) <= 1 is not taken at z = 23/5)
    samples: list[dict[Basic, Basic]] = [{s: Rational(7*(3 + index) + 2, 5) for index, s in enumerate(parameters)},
                                         {s: Rational(1, 3 + index) for index, s in enumerate(parameters)}]

    def defined(e: Expr, size: int) -> bool:
        return not any(as_expr(as_expr(e._xreplace_evaluated(others))._xreplace_evaluated({n: Integer(size)}))
                       .has(NaN, ComplexInfinity) for others in samples)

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
    branches = [(pair.expr, pair.cond) for pair in closed.args] if isinstance(closed, Piecewise) else [(closed, true)]
    return piecewise(*[(value, eq(n, size)) for size, value in missing.items()], *branches)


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


def with_rising_factorials(closed: Expr, b: Expr) -> Expr:
    """``closed`` with the quotients ``gamma(u)/gamma(u + m)``, ``m`` an
    increasing linear function of the symbols of the upper limit ``b``
    and ``u`` with another symbol which may make it a nonpositive integer,
    as ``1/RisingFactorial(u, m)``, and their inverses: defined where both
    gamma functions have a pole. ``Sum((-1)**k*binomial(n, k)/(k + z),
    (k, 0, n))`` was ``gamma(n + 1)*gamma(z + 1)/(z*gamma(n + z + 1))``,
    undefined at ``z = -4``, ``n = 3``, where the sum is ``1/4``."""
    # (the nodes inside a replaced one in the next pass: gamma(n + 1)/gamma(n) outside, gamma(z + 1)/gamma(n + z +
    # 1) inside)
    for _ in range(4):
        replaced = _rising_factorials_once(closed, b)
        if replaced == closed:
            break
        closed = replaced
    return closed


def _rising_factorials_once(closed: Expr, b: Expr) -> Expr:
    """One pass of :func:`with_rising_factorials`."""
    from sympy_extras.functions.combinatorial.factorials import rf
    from sympy_extras.functions.special.gamma_functions import Gamma
    ends = {s for s in b.free_symbols if isinstance(s, Symbol)}
    rules: dict[Basic, Basic] = {}
    for node in closed.atoms(Mul):
        if not isinstance(node, Mul):
            continue
        above = [a for a in node.args if isinstance(a, Gamma)]
        below = [a for a in node.args if isinstance(a, Pow) and a.exp == -1 and isinstance(a.base, Gamma)]
        factors = [a for a in node.args if isinstance(a, Expr)]
        for u_node in above:
            for v_node in below:
                u, v = as_expr(u_node.args[0]), as_expr(v_node.base.args[0])
                m = (v - u).expand()
                inverse = False
                if isinstance(m, Integer) and 0 < abs(m.p) <= 8 and u.free_symbols and u.is_positive is not True \
                        and u.is_integer is not False and u_node in factors and v_node in factors:
                    # (an integer shift: gamma(a + 1)/gamma(a - 1), in the sum of binomial(a, k)/2**k from 2 to
                    # oo, was undefined at every integer a < 0, where it is a*(a - 1))
                    factors.remove(u_node)
                    factors.remove(v_node)
                    factors.append(rf(v, -m.p).expand(func=True) if m.p < 0 else 1/rf(u, m).expand(func=True))
                    continue
                if not m.free_symbols or not m.free_symbols <= ends:
                    continue
                slopes = [m.diff(s) for s in m.free_symbols if isinstance(s, Symbol)]
                if all(isinstance(slope, Rational) and slope < 0 for slope in slopes):
                    u, m, inverse = v, (-m).expand(), True
                elif not all(isinstance(slope, Rational) and slope > 0 for slope in slopes):
                    continue
                if not u.free_symbols - ends or u.is_positive is True or u.is_integer is False \
                        or u_node not in factors or v_node not in factors:
                    continue
                factors.remove(u_node)
                factors.remove(v_node)
                factors.append(rf(u, m) if inverse else 1/rf(u, m))
        if len(factors) != len(node.args):
            rules[node] = mul(*factors)
    return as_expr(closed._xreplace_evaluated(rules)) if rules else closed


def with_regular_gammas(closed: Expr, b: Expr) -> Expr:
    """``closed`` with the quotients ``lowergamma(u, w)/gamma(u + j)``,
    ``j`` an integer and ``u`` with a symbol not in the upper limit ``b``
    which may make it a nonpositive integer, as ``(1 - uppergamma(u, w)/
    gamma(u))/RisingFactorial(u, j)``, which is regular there
    (https://dlmf.nist.gov/8.2.E5). ``Sum(x**k/factorial(b + k), (k, 0,
    oo))`` had the factor ``b*lowergamma(b, x)/gamma(b + 1)``, which was 0
    at ``b = 0``, where the sum is ``exp(x)``."""
    from sympy_extras.functions.combinatorial.factorials import rf
    from sympy_extras.functions.special.gamma_functions import Gamma, LowerGamma, gamma, uppergamma
    ends = {s for s in b.free_symbols if isinstance(s, Symbol)}
    rules: dict[Basic, Basic] = {}
    for node in closed.atoms(Mul):
        if not isinstance(node, Mul):
            continue
        lower = [a for a in node.args if isinstance(a, LowerGamma)]
        below = [a for a in node.args if isinstance(a, Pow) and a.exp == -1 and isinstance(a.base, Gamma)]
        if len(lower) != 1 or not below:
            continue
        u, w = (as_expr(a) for a in lower[0].args)
        if not u.free_symbols - ends or u.is_positive is True or u.is_integer is False:
            continue
        for over in below:
            j = (as_expr(over.base.args[0]) - u).expand()
            if isinstance(j, Integer) and abs(j.p) <= 8:
                rest = mul(*[a for a in node.args if a not in (lower[0], over)])
                factor = rest*gamma(u)/gamma(u + j) if j.p < 0 else rest/rf(u, j).expand(func=True)
                rules[node] = factor.cancel()*(1 - uppergamma(u, w)/gamma(u))
                break
    return as_expr(closed._xreplace_evaluated(rules)) if rules else closed


def _linear_poles(f: Expr, i: Symbol) -> list[Expr]:
    """The zeros in ``i`` of the factors linear in it of the denominator
    of ``f`` (of the polynomial factors of it, when ``f`` is no rational
    function of ``i``)."""
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import cancel, factor_list
    found: list[Expr] = []
    parts: list[Expr] = []
    for term in Add.make_args(f):
        for factor in Mul.make_args(term):
            base, exponent = factor.as_base_exp()
            if isinstance(exponent, Rational) and exponent < 0 and base.has(i) and base.is_polynomial(i) is True:
                parts.append(base)
    for part in parts:
        try:
            _, factors = factor_list(part, i)
        except (PolynomialError, CoercionFailed, ValueError, NotImplementedError):
            continue
        for factor, _multiplicity in factors:
            slope = factor.diff(i)
            if slope.has(i) or slope == 0:
                continue
            try:
                root = cancel(-as_expr(factor.subs(i, 0))/slope)
            except (PolynomialError, CoercionFailed, ValueError, NotImplementedError):
                continue
            if root not in found:
                found.append(root)
    return found


def integer_in_range(first: Expr, last: Expr, a: Expr, b: Expr) -> Boolean:
    """The condition that one of the consecutive numbers ``first, ...,
    last`` is an integer of the range from ``a`` to ``b``, on the symbol
    itself when there is one, with the slope 1 or -1."""
    from sympy_extras.assumptions.facts import element
    from sympy_extras.sets import Integers
    subject = first
    low, high = a - last, b - first  # low <= 0 <= high
    symbols = [s for s in first.free_symbols if isinstance(s, Symbol)]
    if len(symbols) == 1:
        slope = first.diff(symbols[0])
        rest = as_expr(first.subs(symbols[0], 0))
        if slope in (1, -1) and isinstance(rest, Integer):
            subject = symbols[0]
            if not (a.free_symbols | b.free_symbols) & {subject}:
                shift = (last - first).expand()
                if slope == 1:
                    lower = subject >= (a - rest - shift).expand()
                    upper: Boolean = BooleanTrue() if isinstance(b, Infinity) else subject <= (b - rest).expand()
                else:
                    lower = subject <= (rest + shift - a).expand()
                    upper = BooleanTrue() if isinstance(b, Infinity) else subject >= (rest - b).expand()
                return and_(element(subject, Integers), lower, upper)
    above: Boolean = BooleanTrue() if isinstance(b, Infinity) else high.expand() >= 0
    return and_(element(subject, Integers), low.expand() <= 0, above)


def _pole_condition(f: Expr, i: Symbol, a: Expr, b: Expr) -> Boolean:
    """The condition on the parameters under which ``f`` has a pole at an
    integer of the range (of the poles of :func:`_linear_poles`)."""
    roots = _linear_poles(f, i)
    clusters: list[list[Expr]] = []
    numbers = [root for root in roots if isinstance(root, Integer)]
    if isinstance(a, Integer) and numbers:
        # the first one in the range
        start = a.p
        inside = sorted(root.p for root in numbers if root.p >= start)
        roots = [root for root in roots if not isinstance(root, Integer)] + [Integer(r) for r in inside[:1]]
    if isinstance(b, Infinity):
        # the last one of those which differ by integers
        roots = [root for root in roots if not any((other - root).expand().is_positive is True
                                                   and (other - root).expand().is_integer is True for other in roots)]
    for root in roots:
        # the poles r, r + 1, ..., r + m have one condition
        near = [c for c in clusters if (root - c[-1]).expand() == 1 or (c[0] - root).expand() == 1]
        merged = [root]
        for cluster in near:
            clusters.remove(cluster)
            merged = cluster + merged if (root - cluster[-1]).expand() == 1 else merged + cluster
        clusters.append(merged)
    conditions: list[Boolean] = []
    for cluster in clusters:
        try:
            conditions.append(integer_in_range(cluster[0], cluster[-1], a, b))
        except TypeError:
            continue  # (a pole which is no real number)
    return or_(*conditions)


def _gamma_poles(f: Expr, i: Symbol, a: Expr) -> list[Boolean]:
    """The conditions on the parameters under which a gamma function
    ``gamma(i + c)`` (or factorial) which is a factor of a term of ``f``
    has a pole at the lower limit ``a``."""
    from sympy_extras.functions.combinatorial.factorials import Factorial
    from sympy_extras.functions.special.gamma_functions import Gamma
    found: list[Boolean] = []
    for term in Add.make_args(f):
        for factor in Mul.make_args(term):
            base, exponent = factor.as_base_exp()
            if not isinstance(base, (Gamma, Factorial)) or not isinstance(exponent, Integer) or exponent.p < 0:
                continue
            u = as_expr(base.args[0]) + (1 if isinstance(base, Factorial) else 0)
            if u.diff(i) != 1:
                continue
            start = as_expr(u.subs(i, a)).expand()
            try:
                found.append(integer_in_range(-start, -start, Integer(0), Infinity()))
            except TypeError:
                continue
    return found


def _undefined_term(f: Expr, i: Symbol, j: Expr, point: dict[Basic, Basic]) -> bool:
    """Whether the term of ``f`` at ``i = j`` is undefined at ``point``:
    ``nan`` or ``zoo`` with the index substituted first, or with the index
    and the point substituted together (``k*binomial(n, k)/(k + z)`` at
    ``k = 0``, ``z = 0`` is ``0/0``; the index first gives ``0``, and the
    point first ``binomial(n, k)``, the factor ``k`` cancelled)."""
    if value_at(term_at(f, i, j), point).has(NaN, ComplexInfinity):
        return True
    together: dict[Basic, Basic] = dict(point)
    together[i] = j
    return value_at(f, together).has(NaN, ComplexInfinity)


def _hidden_at(value: Expr, condition: Boolean, f: Expr, i: Symbol, a: Expr, b: Expr) -> bool:
    """Whether ``value`` is a number at one of a few small values of the
    symbols where ``condition`` holds and ``f`` has an undefined term in
    the range from ``a`` to ``b``."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.sorting import default_sort_key
    from sympy_extras.concrete.summations import _allowed_value
    symbols = sorted((s for s in condition.free_symbols if isinstance(s, Symbol)), key=default_sort_key)
    if len(symbols) > 3:
        return False
    found = 0
    for choice in itertools.product(_SMALL, repeat=len(symbols)):
        if not all(_allowed_value(s, Integer(v)) for s, v in zip(symbols, choice)):
            continue
        point: dict[Basic, Basic] = {s: Integer(v) for s, v in zip(symbols, choice)}
        if not isinstance(condition._xreplace_evaluated(point), BooleanTrue):
            continue
        at = as_expr(value._xreplace_evaluated(point))
        if not at.has(NaN, ComplexInfinity, Sum):
            first, last = as_expr(a._xreplace_evaluated(point)), as_expr(b._xreplace_evaluated(point))
            if not isinstance(first, Integer):
                return True
            length = min(12, last.p - first.p + 1) if isinstance(last, Integer) else 12
            if any(_undefined_term(f, i, first + j, point) for j in range(length)):
                return True
        found += 1
        if found >= 40:
            break
    return False


def _binomial_poles(f: Expr, i: Symbol, a: Expr, b: Expr) -> list[Boolean]:
    """The conditions on the parameters under which a term of ``f``
    divides by a ``binomial(i + c, i)`` which is 0 at an integer ``i`` of
    the range from ``a >= 0`` to ``b``: those ``i >= -c`` for a negative
    integer ``c``."""
    from sympy_extras.functions.combinatorial.factorials import Binomial
    found: list[Boolean] = []
    if not isinstance(a, Integer) or a.p < 0:
        return found
    for term in Add.make_args(f):
        for factor in Mul.make_args(term):
            base, exponent = factor.as_base_exp()
            if not isinstance(base, Binomial) or not isinstance(exponent, Integer) or exponent.p >= 0 \
                    or base.args[1] != i:
                continue
            c = (as_expr(base.args[0]) - i).expand()
            if c.has(i):
                continue
            try:
                found.append(integer_in_range(-c, -c, Integer(1), b))
            except TypeError:
                continue
    return found


def _undefined_before_the_pole(value: Expr, condition: Boolean, f: Expr, i: Symbol, a: Expr, b: Expr,
                               empty: bool = False) -> bool:
    """Whether ``value`` is undefined at one of a few small values of the
    symbols where ``condition`` holds and the terms of ``f`` from ``a`` to
    ``b`` (at least one, or none with ``empty``) are defined."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.sorting import default_sort_key
    from sympy_extras.concrete.summations import _allowed_value
    symbols = sorted((s for s in condition.free_symbols | b.free_symbols if isinstance(s, Symbol)),
                     key=default_sort_key)
    if not isinstance(a, Integer) or len(symbols) > 3:
        return False
    for choice in itertools.product((-1, -2, -3, -4, 0, 1, 2, 3), repeat=len(symbols)):
        if not all(_allowed_value(s, Integer(v)) for s, v in zip(symbols, choice)):
            continue
        point: dict[Basic, Basic] = {s: Integer(v) for s, v in zip(symbols, choice)}
        last = as_expr(b._xreplace_evaluated(point))
        if not isinstance(last, Integer) or last.p < a.p - (1 if empty else 0) \
                or not isinstance(condition._xreplace_evaluated(point), BooleanTrue):
            continue
        at = as_expr(value._xreplace_evaluated(point))
        if at.has(NaN, ComplexInfinity) and not at.has(Sum) and not any(
                value_at(term_at(f, i, Integer(j)), point).has(NaN, ComplexInfinity)
                for j in range(a.p, last.p + 1)):
            return True
    return False


def with_pole_cases(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr, undefined: bool = True) -> Expr:
    """``value``, a closed form of the sum of ``f`` from ``a`` to ``b``,
    with the unevaluated sum for the parameters which put a pole of ``f``
    at an integer of the range, when ``value`` is a number at some of
    them; the sum itself when a pole is there whatever the parameters
    (``nan`` between two integers, as the sum of the terms). With
    ``undefined`` also for those which put it at an integer beyond the
    range, when ``value`` is undefined at some of them.

    Examples
    ========

    >>> from sympy_extras.core import oo, symbols
    >>> from sympy_extras.concrete._sum_checks import with_pole_cases
    >>> b, k = symbols('b k')
    >>> with_pole_cases(1/b, 1/((k + b)*(k + b + 1)), k, 0, oo)
    Piecewise((Sum(1/((b + k)*(b + k + 1)), (k, 0, oo)), Contains(b, Integers) & (b <= 0)), (1/b, True))
    >>> with_pole_cases(1/b**2, 1/(k + b)**2, k, 0, 0)
    b**(-2)
    """
    from sympy_extras.concrete.expr_with_limits import sum_
    from sympy_extras.core.logic import true
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    from sympy_extras.functions.special.hyper import Hyper
    low, high = to_expr(a), to_expr(b)
    if isinstance(low, (NegativeInfinity, Infinity)) or value.has(NaN, ComplexInfinity):
        return value
    # (hyper((-n, z), (z + 1,), -1), the sum of binomial(n, k)*z/(k + z), is another one at z = -n - 1, where a
    # lower parameter is the upper one which ends the series)
    condition = _pole_condition(f, i, low, high + 1 if value.has(Hyper) else high)
    if isinstance(condition, BooleanFalse) or not _hidden_at(value, condition, f, i, low, high):
        condition = BooleanFalse()
    if undefined and not isinstance(high, Infinity):
        # lerchphi(1, 2, z + 1) - lerchphi(1, 2, n + z + 1), the sum of 1/(k + z)**2 from 1 to n, is undefined for
        # every integer z < 0, and the sum is not for n < -z
        beyond = _pole_condition(f, i, low, Infinity())
        if not isinstance(beyond, (BooleanFalse, BooleanTrue)) \
                and _undefined_before_the_pole(value, beyond, f, i, low, high):
            condition = beyond
    for others in (or_(*_gamma_poles(f, i, low)), or_(*_binomial_poles(f, i, low, high))):
        # (the empty sum: ((n + z)*gamma(n + z)/gamma(n + 1) - gamma(z + 1))/z, the sum of gamma(k + z)/gamma(k + 1)
        # from 1 to n, was undefined at n = 0 for every integer z < 0)
        if not isinstance(others, BooleanFalse) and (_hidden_at(value, others, f, i, low, high) or (
                undefined and not isinstance(others, BooleanTrue)
                and _undefined_before_the_pole(value, others, f, i, low, high, empty=True))):
            condition = or_(condition, others)
    if isinstance(condition, BooleanFalse):
        return value
    if isinstance(condition, BooleanTrue) and isinstance(low, Integer) and isinstance(high, Integer):
        return nan
    # (the cases of the value side by side: those of a nested Piecewise had no cases at the isolated values)
    branches: list[tuple[Expr, Boolean]] = [(value, true)]
    if isinstance(value, Piecewise):
        branches = [(pair.expr, pair.cond) for pair in value.args]
    return piecewise((sum_(f, (i, low, high)), condition), *branches)


#: the seconds given to the search for the zeros of the denominators of a closed form, and to the sum at one of them
_POINT_SECONDS = 2.0


def zero_powers(term: Expr, k: Symbol) -> list[Pow]:
    """The powers of ``0`` with an exponent in ``k`` in ``term``."""
    return [node for node in preorder_traversal(term)
            if isinstance(node, Pow) and node.base.is_zero is True and node.exp.has(k)]


def sum_of_zero_powers(term: Expr, k: Symbol, lower: Expr, upper: Expr) -> Optional[Expr]:
    """The sum of ``term`` from ``lower`` to ``upper`` when its powers
    ``0**(c*k + d)`` (``c`` a positive integer, ``d`` a rational number)
    are ``0`` over the range except at the lower limit, where the exponent
    may vanish: the sum of ``term`` with them written ``0``, and the term
    at the lower limit, where they are ``1``, for its own; ``None`` when a
    power is not of this form or is infinite somewhere in the range."""
    from sympy_extras.concrete.summations import summation
    from sympy_extras.core.logic import true
    from sympy_extras.polys.polytools import Poly
    if not isinstance(lower, Integer):
        return None
    zeroed: dict[Basic, Basic] = {}
    at_lower = False
    for power in zero_powers(term, k):
        exponent = power.exp
        if exponent.is_polynomial(k) is not True:
            return None
        polynomial = Poly(exponent, k)
        if polynomial.degree() != 1:
            return None
        c, d = polynomial.nth(1), polynomial.nth(0)
        if not isinstance(c, Integer) or c.p <= 0 or not isinstance(d, Rational):
            return None
        vanishing = -d/c
        if (vanishing > lower) == true:
            # 0 to a negative power inside the range
            return None
        at_lower = at_lower or vanishing == lower
        zeroed[power] = Integer(0)
    rest = as_expr(term._xreplace_evaluated(zeroed))
    if rest == 0:
        # (not 0*oo, for an infinite sum)
        value: Expr = Integer(0)
    else:
        value = summation(rest, (k, lower, upper)) if rest.has(k) else rest*(upper - lower + 1)
    if at_lower:
        value = value + as_expr(term.subs(k, lower)) - as_expr(rest.subs(k, lower))
    return value


def _reaches(low: Expr, high: Expr) -> Boolean:
    """``high >= low``."""
    from sympy_extras.core.relational import ge
    from sympy_extras.functions.elementary.complexes import re
    length = (high - low).expand()
    if length.is_infinite is True or length.is_nonnegative is True:
        return and_()
    if length.is_extended_real is True:
        return ge(high, low)
    return ge(re(high), low)


def _cases_at(term: Expr, i: Symbol, low: Expr, high: Expr, point: dict[Symbol, Expr]) -> list[tuple[Expr, Boolean]]:
    """The sum of ``term``, the summand at the ``point``, as cases under
    the equations of the point: the value where it is found, the
    unevaluated sum where it is not. The value of a sum of powers
    ``0**k`` is that of its terms, from the first one to a last one: the
    unevaluated sum is left for an upper limit below the lower one (below
    that of the empty sum, where the first term has no power ``0**0``)."""
    from sympy_extras._special_values import _flattened, point_condition
    from sympy_extras._timeout import attempt
    from sympy_extras.concrete.expr_with_limits import sum_
    from sympy_extras.concrete.summations import eval_sum
    left: Expr = sum_(term, (i, low, high))
    powers = zero_powers(term, i)
    if term == 0:
        value: Optional[Expr] = Integer(0)
        condition = and_()
    elif powers:
        value = attempt(lambda: sum_of_zero_powers(term, i, low, high), _POINT_SECONDS, native=True)
        ones = any(as_expr(power.subs(i, low)) == 1 for power in powers)
        condition = _reaches(low if ones else low - 1, high)
    elif term.has(i):
        value = attempt(lambda: eval_sum(term, (i, low, high)), _POINT_SECONDS, native=True)
        condition = and_()
    else:
        value, condition = term*(high - low + 1), and_()
    if value is None or value.has(NaN, ComplexInfinity):
        return [(left, point_condition(point))]
    cases = [(e, and_(holds, condition)) for e, holds, _ in _flattened(value, point)]
    if not isinstance(condition, BooleanTrue):
        cases.append((left, point_condition(point)))
    return cases


def _last_of_the_empty_sum(a: Expr, b: Expr) -> Optional[tuple[Symbol, Expr]]:
    """The value of a symbol of ``b`` with ``b = a - 1``, allowed by its
    flags."""
    return _last_of_the_sum(a, b, 0)


def _last_of_the_sum(a: Expr, b: Expr, terms: int) -> Optional[tuple[Symbol, Expr]]:
    """The value of a symbol of ``b`` with ``b = a - 1 + terms``, allowed
    by its flags."""
    from sympy_extras.concrete.summations import _allowed_value
    from sympy_extras.core.sorting import default_sort_key
    length = (b - a + 1 - terms).expand()
    for s in sorted((s for s in b.free_symbols if isinstance(s, Symbol)), key=default_sort_key):
        slope = length.diff(s)
        if not isinstance(slope, Rational) or slope == 0:
            continue
        point = (s - length/slope).expand()
        if s not in point.free_symbols:
            return (s, point) if _allowed_value(s, point) else None
    return None


def _bad_at_the_empty_sum(closed: Expr, rule: dict[Basic, Basic], end: tuple[Symbol, Expr]) -> bool:
    """Whether ``closed`` at the parameters ``rule`` is undefined at the
    ``end`` where the sum is empty, the substitutions made in one order or
    in the other."""
    at_end: dict[Basic, Basic] = {end[0]: end[1]}
    for first, second in ((rule, at_end), (at_end, rule)):
        second = {s: e._xreplace_evaluated(first) for s, e in second.items()}
        at = as_expr(as_expr(closed._xreplace_evaluated(first))._xreplace_evaluated(second))
        if at.has(NaN, ComplexInfinity):
            return True
    return False


def _other_at_the_end(closed: Expr, rule: dict[Basic, Basic], end: tuple[Symbol, Expr], direct: Expr) -> bool:
    """Whether ``closed`` at the parameters ``rule`` and the ``end`` of the
    range, the substitutions made in one order or in the other, is a
    number other than the sum ``direct``."""
    at_end: dict[Basic, Basic] = {end[0]: end[1]}
    for first, second in ((rule, at_end), (at_end, rule)):
        second = {s: e._xreplace_evaluated(first) for s, e in second.items()}
        at = as_expr(as_expr(closed._xreplace_evaluated(first))._xreplace_evaluated(second))
        if not at.free_symbols and not at.has(NaN, ComplexInfinity) and (at - direct).expand() != 0:
            return True
    return False


def _wrong_below_the_range(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr, undefined: bool) -> bool:
    """Whether ``value`` is a number other than the sum of ``f`` for an
    upper limit ``b = a - 1`` (0), ``a - 2`` or ``a - 3`` (``-(f(b + 1) +
    ... + f(a - 1))``, Karr's convention), the other symbols at sample
    values, or at 0, -1 or 1 for the empty sum
    (``RisingFactorial(z + 1, n)/factorial(n)`` is 1 at ``z = 0`` for
    every ``n``). A value which is undefined there is not wrong, unless
    ``undefined``."""
    from sympy_extras.concrete.summations import _allowed_value, _numerically_different
    for below in range(3):
        end = _last_of_the_empty_sum(a, b + below)
        if end is None:
            return False
        at_end: dict[Basic, Basic] = {end[0]: end[1]}
        direct = value_at(-add(*[term_at(f, i, a - t) for t in range(1, below + 1)]), at_end)
        at = value_at(value, at_end)
        if not direct.has(NaN, ComplexInfinity) and (undefined or not at.has(NaN, ComplexInfinity)) and at != direct \
                and _numerically_different(at, direct):
            return True
        if below:
            continue
        for s in sorted((s for s in value.free_symbols - b.free_symbols if isinstance(s, Symbol)),
                        key=lambda s: s.name):
            for number in (Integer(0), Integer(-1), Integer(1)):
                if _allowed_value(s, number):
                    rule: dict[Basic, Basic] = {s: number}
                    at_both: dict[Basic, Basic] = {end[0]: end[1]._xreplace_evaluated(rule)}
                    at = value_at(value_at(value, rule), at_both)
                    if not at.has(NaN, ComplexInfinity) and _numerically_different(at, Integer(0)):
                        return True
    return False


#: the terms below the lower limit at which a summand is looked at for one which is undefined whatever the parameters
_TERMS_BELOW = 12
#: the farthest integer pole of a summand below the lower limit which is looked at
_FARTHEST_POLE_BELOW = 40


def _first_undefined_below(f: Expr, i: Symbol, a: Expr) -> Optional[int]:
    """The least ``t >= 1`` such that the term of ``f`` at ``i = a - t``
    is undefined (``nan`` or ``zoo``, the index substituted first) for
    every value of the parameters, among the first terms below ``a`` and
    the integer poles of ``f`` not far below it; ``None`` when none is
    found."""
    candidates = set(range(1, _TERMS_BELOW + 1))
    if isinstance(a, Integer):
        for root in _linear_poles(f, i):
            if isinstance(root, Integer) and 0 < a.p - root.p <= _FARTHEST_POLE_BELOW:
                candidates.add(a.p - root.p)
    for t in sorted(candidates):
        if term_at(f, i, a - t).has(NaN, ComplexInfinity):
            return t
    return None


def _defined_down_to(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Optional[Boolean]:
    """The condition ``b >= c`` under which ``value``, a closed form of the
    sum of ``f`` from ``a`` to ``b``, has the value of the sum, when it is a
    number at an upper limit below ``a`` where a term of the reversed range
    is undefined whatever the parameters, so that the sum is: by Karr's
    convention the sum up to ``b < a - 1`` is ``-(f(b + 1) + ... + f(a -
    1))``. ``c`` is the first undefined term ``a - t`` when ``value`` has the
    value of the sum at every upper limit from ``a - 1`` down to it (or is
    undefined there, a point which gets a case of its own afterwards), the
    first limit where it has another value otherwise. Only for an integer symbol of ``b``: a symbol which is no
    integer has these values at isolated points where the sum is not
    defined, which get no case (:mod:`sympy_extras._special_values`).
    ``None`` when ``value`` is not shown to be a number there."""
    from sympy_extras.concrete.summations import _numerically_different
    from sympy_extras.core.relational import ge
    t = _first_undefined_below(f, i, a)
    if t is None:
        return None
    shown = False
    for further in range(3):
        end = _last_of_the_sum(a, b, -t - further)
        if end is None or end[0].is_integer is not True:
            return None
        if not value_at(value, {end[0]: end[1]}).has(NaN, ComplexInfinity):
            shown = True
            break
    if not shown:
        return None
    for below in range(t):
        # (the upper limit a - 1 - below, whose reversed range has the terms from a - below on, all defined)
        end = _last_of_the_sum(a, b, -below)
        if end is None:
            return ge(b, a)
        at_end: dict[Basic, Basic] = {end[0]: end[1]}
        direct = value_at(-add(*[term_at(f, i, a - u) for u in range(1, below + 1)]), at_end)
        at = value_at(value, at_end)
        if at.has(NaN, ComplexInfinity):
            # (an isolated value where the closed form is undefined and the sum is not gets a case of its own
            # afterwards: the empty sum at n = 0 of (-1)**k*binomial(n, k)/(k + 2) from 0 to n - 1)
            continue
        if at != direct and (at - direct).expand() != 0 and _numerically_different(at, direct):
            return ge(b, a - below)
    return ge(b, a - t)


def with_range_condition(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr, undefined: bool = False) -> Expr:
    """``value``, a closed form of the sum of ``f`` from ``a`` to ``b``,
    on the condition ``b >= a`` and the unevaluated sum elsewhere, when it
    is shown not to be the sum for an upper limit below the lower one (the
    empty sum, 0, or one of Karr's convention); with ``undefined`` also
    when it is no number there and the sum is one.

    A closed form which is a number where a term of the reversed range is
    undefined whatever the parameters, so that the sum is, is not its
    value there either: for an integer symbol of ``b`` it is given on the
    condition ``b >= c``, ``c`` the first such term (or ``a``), and the
    unevaluated sum below (:func:`_defined_down_to`). The sum of
    ``(-1)**k*binomial(n, k)/(k + 1)`` from 0 to ``n`` was ``1/(n + 1)``,
    ``-1`` at ``n = -2``, where it is minus the term at ``k = -1``, ``0/0``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, symbols
    >>> from sympy_extras.functions import binomial
    >>> from sympy_extras.concrete._sum_checks import with_range_condition
    >>> k, n, z = symbols('k n z')
    >>> with_range_condition(z/(n + z), (-1)**k*binomial(n, k)/binomial(k + z, k), k, 0, n)
    Piecewise((z/(n + z), re(n) >= 0), (Sum((-1)**k*binomial(n, k)/binomial(k + z, k), (k, 0, n)), True))
    >>> with_range_condition(n**2/2 + n/2, k, k, 1, n)
    n**2/2 + n/2
    >>> m = Symbol('m', integer=True)
    >>> with_range_condition(1 - 1/(m + 2), 1/((k + 1)*(k + 2)), k, 0, m)
    Piecewise((1 - 1/(m + 2), m >= -1), (Sum(1/((k + 1)*(k + 2)), (k, 0, m)), True))
    """
    from sympy_extras.concrete.expr_with_limits import Sum, sum_
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import Equality
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = to_expr(a), to_expr(b)
    reached = _reaches(low, high)
    branches: list[tuple[Expr, Boolean]] = [(value, true)]
    if isinstance(value, Piecewise):
        branches = [(pair.expr, pair.cond) for pair in value.args]
    if isinstance(reached, (BooleanTrue, BooleanFalse)) \
            or (len(branches) > 1 and branches[-1][0].has(Sum)):
        # (a value by cases on the upper limit has those of eval_sum_hyper)
        return value
    if not _wrong_below_the_range(value, f, i, low, high, undefined):
        down_to = _defined_down_to(value, f, i, low, high)
        if down_to is None:
            return value
        reached = down_to

    def at_points(condition: Boolean) -> bool:
        # (the cases Eq(n, 0), ... were computed there, also those Eq(n, -2) | Eq(n, -1) of several points)
        equations = condition.args if isinstance(condition, Or) else (condition,)
        return all(isinstance(c, Equality) for c in equations) and bool(condition.free_symbols & high.free_symbols)
    return piecewise(*[(e, condition if at_points(condition) else and_(condition, reached))
                       for e, condition in branches], (sum_(f, (i, low, high)), true))


def _sum_at(f: Expr, i: Symbol, a: Expr, b: Expr, rule: dict[Basic, Basic]) -> Optional[Expr]:
    """The sum of the terms of ``f`` from ``a`` to ``b`` after the
    substitution ``rule``, when the range has then a number of terms (at
    most 20) and each of them is defined; ``None`` otherwise."""
    low, high = as_expr(a._xreplace_evaluated(rule)), as_expr(b._xreplace_evaluated(rule))
    length = (high - low).expand()
    if not isinstance(length, Integer) or not -10 <= length.p <= 20:
        return None
    # (the index first: binomial(-1, k) is zoo for a symbol k)
    terms = [value_at(term_at(f, i, high + j if length.p < -1 else low + j), rule)
             for j in (range(1, -length.p) if length.p < -1 else range(length.p + 1))]
    value = -add(*terms) if length.p < -1 else add(*terms)
    return None if value.has(NaN, ComplexInfinity) else value


def joined_cases(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Expr:
    """``value``, a closed form of the sum of ``f`` from ``a`` to ``b``
    which is a sum of multiples of the sums of its terms, each by cases:
    the cases of the whole sum. The terms have cases ``Eq(n, c)`` on the
    limit, where the sum is computed again, then one closed form on its
    condition and the unevaluated sum; ``value`` for any other one.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions.elementary.piecewise import piecewise
    >>> from sympy_extras.concrete.expr_with_limits import Sum
    >>> from sympy_extras.concrete._sum_checks import joined_cases
    >>> k, n, x = symbols('k n x')
    >>> first = piecewise((x**n, n > 2), (Sum(x**k, (k, 1, n)), True))
    >>> second = piecewise((x**(2*n), n > 2), (Sum(x**(2*k), (k, 1, n)), True))
    >>> joined_cases(3*first + second, 3*x**k + x**(2*k), k, 1, n)
    Piecewise((x**(2*n) + 3*x**n, n > 2), (Sum(x**(2*k) + 3*x**k, (k, 1, n)), True))
    """
    from sympy_extras.concrete.expr_with_limits import Sum, sum_
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import Equality
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = to_expr(a), to_expr(b)
    if isinstance(value, Piecewise) or not value.has(Piecewise):
        return value
    pieces = sorted((p for p in value.atoms(Piecewise) if isinstance(p, Piecewise)), key=str)
    points: list[Boolean] = []
    cases: list[tuple[Expr, Boolean]] = []
    closed: dict[Basic, Basic] = {}
    conditions: list[Boolean] = []
    for piece in pieces:
        pairs = piece.args
        if len(pairs) < 2 or pairs[-1].cond is not true or not isinstance(pairs[-1].expr, Sum):
            return value
        for pair in pairs[:-2]:
            for c in pair.cond.args if isinstance(pair.cond, Or) else (pair.cond,):
                if not isinstance(c, Equality) or not isinstance(c.lhs, Symbol) or c.lhs not in high.free_symbols:
                    return value
                if c not in points:
                    at = _sum_at(f, i, low, high, {c.lhs: c.rhs})
                    if at is None:
                        return value
                    points.append(c)
                    cases.append((at, c))
        general = pairs[-2]
        if general.expr.has(Piecewise, Sum):
            return value
        closed[piece] = general.expr
        if general.cond not in conditions:
            conditions.append(general.cond)
    whole = as_expr(value._xreplace_evaluated(closed))
    if whole.has(Piecewise, Sum, NaN, ComplexInfinity):
        return value
    return piecewise(*cases, (whole, and_(*conditions)), (sum_(f, (i, low, high)), true))


def _bound_below(condition: Boolean, high: Expr) -> Optional[tuple[Symbol, int]]:
    """``(n, c)`` when ``condition`` is ``n >= c``, or holds when this
    does, for an integer symbol ``n`` of ``high``."""
    from sympy_extras.core.relational import GreaterThan, StrictGreaterThan
    for c in condition.args if isinstance(condition, Or) else (condition,):
        if isinstance(c, (GreaterThan, StrictGreaterThan)) and isinstance(c.lhs, Symbol) and isinstance(c.rhs, Integer) \
                and c.lhs.is_integer is True and c.lhs in high.free_symbols:
            return c.lhs, c.rhs.p + (1 if isinstance(c, StrictGreaterThan) else 0)
    return None


def with_cases_below_a_bound(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Expr:
    """``value``, a closed form of the sum of ``f`` from ``a`` to ``b``
    under a condition which holds for ``n >= c``, for an integer ``n`` of
    ``b`` which is not negative: the closed form without its condition and
    the sums at ``n = 0, ..., c - 1`` where it is not shown to have their
    value. Under a condition ``(n >= 0) & ((n >= c) | ...)`` the same, the
    closed form for ``n >= 0``.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions.elementary.piecewise import piecewise
    >>> from sympy_extras.concrete.expr_with_limits import Sum
    >>> from sympy_extras.concrete._sum_checks import with_cases_below_a_bound
    >>> k, x = symbols('k x')
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> given = piecewise((x*(x**(n - 1) - 1)/(x - 1), (n >= 2) | (abs(x) < 1)), (Sum(x**k, (k, 1, n - 1)), True))
    >>> with_cases_below_a_bound(given, x**k, k, 1, n - 1)
    Piecewise((-1, Eq(n, 0)), (x*(x**(n - 1) - 1)/(x - 1), True))
    """
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import Equality, eq
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = to_expr(a), to_expr(b)
    if not isinstance(value, Piecewise) or len(value.args) < 2 or value.args[-1].cond is not true \
            or not isinstance(value.args[-1].expr, Sum):
        return value
    closed, condition = value.args[-2].expr, value.args[-2].cond
    if closed.has(Piecewise, Sum):
        return value
    conjuncts = list(condition.args) if isinstance(condition, And) else [condition]
    bounds = [_bound_below(c, high) for c in conjuncts]
    found = [bound for bound in bounds if bound is not None]
    if not found or len(found) < len(bounds) or any(s != found[0][0] for s, _ in found):
        return value
    n, bound = found[0][0], max(v for _, v in found)
    # (the values for which there is something to show: n >= 0 by the flags, or by a conjunct)
    start: Optional[int] = None
    stated: list[tuple[Expr, Boolean]] = []
    if n.is_nonnegative is True:
        start = 1 if n.is_positive is True else 0
    else:
        least = [v for c, (_, v) in zip(conjuncts, found) if not isinstance(c, Or)]
        if least:
            start = max(least)
            stated = [(value.args[-1].expr, true)]
    if start is None or bound - start > 8:
        return value
    while stated:
        # (the closed form for n >= 1 may hold down to the sum of one term; not to the empty one, where
        # RisingFactorial(z + 1, n)/gamma(n + 1) is 0 for a symbol z and undefined at z = 0)
        below: dict[Basic, Basic] = {n: Integer(start - 1)}
        length = as_expr((high - low)._xreplace_evaluated(below))
        direct = _sum_at(f, i, low, high, below)
        if not isinstance(length, Integer) or length.p < 0 or direct is None \
                or (as_expr(closed._xreplace_evaluated(below)) - direct).expand() != 0:
            break
        start -= 1
    cases: list[tuple[Expr, Boolean]] = [(pair.expr, pair.cond) for pair in value.args[:-2]]
    if not all(isinstance(c, Equality) for _, given in cases for c in (given.args if isinstance(given, Or) else (given,))):
        return value
    for v in range(start, bound):
        where = eq(n, Integer(v))
        if any(where in (given.args if isinstance(given, Or) else (given,)) for _, given in cases):
            continue
        rule: dict[Basic, Basic] = {n: Integer(v)}
        direct = _sum_at(f, i, low, high, rule)
        if direct is None:
            return value
        at = as_expr(closed._xreplace_evaluated(rule))
        if at.has(NaN, ComplexInfinity) or (at - direct).expand() != 0:
            cases.append((direct, where))
    return piecewise(*cases, (closed, n >= start if stated else true), *stated)


def with_cases_at_zero_powers(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Expr:
    """``value``, a closed form of the sum of ``f`` from ``a`` to ``b``,
    with a case for the parameter at which the base of a power in the
    limit vanishes and the small limits for which the value is undefined
    (the exponent is negative), from that of the empty sum on.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial
    >>> from sympy_extras.concrete._sum_checks import with_cases_at_zero_powers
    >>> k, n, z = symbols('k n z')
    >>> with_cases_at_zero_powers(n*z*(z + 1)**(n - 1), k*binomial(n, k)*z**k, k, 1, n)
    Piecewise((0, Eq(n, 0) & Eq(z, -1)), (n*z*(z + 1)**(n - 1), True))
    >>> with_cases_at_zero_powers((z + 1)**n - 1, binomial(n, k)*z**k, k, 1, n)
    (z + 1)**n - 1
    """
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.concrete.summations import _allowed_value
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import eq
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = to_expr(a), to_expr(b)
    branches: list[tuple[Expr, Boolean]] = [(value, true)]
    if isinstance(value, Piecewise):
        branches = [(pair.expr, pair.cond) for pair in value.args]
    cases: list[tuple[Expr, Boolean]] = []
    known: list[Boolean] = []
    # (the limits with no term, one, two and three terms)
    ends = [end for end in (_last_of_the_sum(low, high, terms) for terms in range(4)) if end is not None]
    for position, (closed, _) in enumerate(branches):
        if closed.has(Sum):
            continue
        powers = sorted((p for p in closed.atoms(Pow) if isinstance(p, Pow) and p.exp.free_symbols & high.free_symbols),
                        key=str)
        for power in powers:
            for s in sorted((s for s in power.base.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name):
                slope = power.base.diff(s)
                if s in high.free_symbols or not isinstance(slope, Rational) or slope == 0:
                    continue
                zero = (s - power.base/slope).expand()
                if not isinstance(zero, Rational) or not _allowed_value(s, zero):
                    break
                rule: dict[Basic, Basic] = {s: zero}
                for end in ends:
                    both: dict[Basic, Basic] = {**rule, end[0]: end[1]}
                    where = and_(eq(end[0], end[1]), eq(s, zero))
                    if where in known or not _may_be_taken(branches, position, both):
                        continue
                    # (also a number other than the sum: (1 - a**(-n - 1))/(1 - 1/a), the sum of a**(-k) from 0 to
                    # n, was 0 at a = 0, n = 0, the parameter substituted first, where the sum is 1)
                    bad = _bad_at_the_empty_sum(closed, rule, end)
                    direct = _sum_at(f, i, low, high, both)
                    if direct is not None and (bad or _other_at_the_end(closed, rule, end, direct)):
                        known.append(where)
                        cases.append((direct, where))
                break
    return piecewise(*cases, *branches) if cases else value


def with_cases_on_reversed_ranges(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Expr:
    """``value``, a closed form of the sum of ``f`` from ``a`` (an
    integer) to ``b`` (linear in one symbol), with a case for the value of
    a parameter at which the base of a power ``base**(c*i + d)`` of ``f``
    vanishes, over the whole half-line of the symbol of ``b`` where the
    range is reversed (``b < a - 1``): by Karr's convention the sum is
    ``-(f(b + 1) + ... + f(a - 1))`` there, whose powers of ``0`` are
    defined when the summed ones are not. The case is given when that sum
    is found (:func:`sum_of_zero_powers`, the index reflected), agrees
    with the terms added up at a few values of the limit, and ``value``
    is not that number six terms below the empty range.

    The sum of ``-5/(2*a**k)`` from 1 to ``n - 1`` has a pole at ``a = 0``
    for every ``n >= 2``, and is ``-(-5/2*0**0) = 5/2`` there for every
    ``n <= 0``: the cases at isolated values of ``n`` stopped at ``n =
    -3``.

    Examples
    ========

    >>> from sympy_extras.core import Rational, symbols
    >>> from sympy_extras.concrete.summations import summation
    >>> k, n = symbols('k n', integer=True)
    >>> a = symbols('a')
    >>> summation(-Rational(5, 2)/a**k, (k, 1, n - 1)).args[0]
    (5/2, Eq(a, 0) & (n < 1))
    """
    from sympy_extras._timeout import attempt
    from sympy_extras.concrete.summations import _allowed_value
    from sympy_extras.core.relational import eq, lt
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = to_expr(a), to_expr(b)
    if not isinstance(low, Integer) or _infinite(high):
        return value
    excluded = high.free_symbols | {i}
    parameters = sorted((s for s in f.free_symbols - excluded if isinstance(s, Symbol)), key=lambda s: s.name)
    if not parameters:
        return value
    farthest = _last_of_the_sum(low, high, -6)
    if farthest is None:
        return value
    reflected = as_expr(f._xreplace_evaluated({i: -i}))
    reversed_range = lt(high, low - 1)
    cases: list[tuple[Expr, Boolean]] = []
    points: list[dict[Basic, Basic]] = []
    for power in sorted((p for p in preorder_traversal(f) if isinstance(p, Pow) and p.exp.has(i)), key=str):
        symbols = [s for s in parameters if s in power.base.free_symbols]
        if len(symbols) != 1 or power.base.free_symbols - {symbols[0]}:
            continue
        p = symbols[0]
        slope = power.base.diff(p)
        if not isinstance(slope, Rational) or slope == 0:
            continue
        zero = (p - power.base/slope).expand()
        rule: dict[Basic, Basic] = {p: zero}
        if not isinstance(zero, Rational) or not _allowed_value(p, zero) or rule in points:
            continue
        points.append(rule)
        term = as_expr(reflected._xreplace_evaluated(rule))
        if not zero_powers(term, i):
            continue
        found = attempt(lambda: sum_of_zero_powers(term, i, 1 - low, -high - 1), _POINT_SECONDS, native=True)
        if found is None or found.has(NaN, ComplexInfinity) or found.has(i):
            continue
        reversed_value = -found
        at_farthest: dict[Basic, Basic] = {**rule, farthest[0]: farthest[1]}
        before = as_expr(value._xreplace_evaluated(at_farthest))
        if not before.has(NaN, ComplexInfinity) and (before - as_expr(reversed_value._xreplace_evaluated(at_farthest))).expand() == 0:
            continue
        agrees = True
        for terms in (-1, -2, -4, -6):
            end = _last_of_the_sum(low, high, terms)
            if end is None:
                agrees = False
                break
            direct = _sum_at(f, i, low, high, {**rule, end[0]: end[1]})
            if direct is None or (direct - as_expr(reversed_value._xreplace_evaluated({end[0]: end[1]}))).expand() != 0:
                agrees = False
                break
        if agrees:
            cases.append((reversed_value, and_(eq(p, zero), reversed_range)))
    if not cases:
        return value
    branches = [(pair.expr, pair.cond) for pair in value.args] if isinstance(value, Piecewise) else [(value, and_())]
    return piecewise(*cases, *branches)


#: the numbers of terms of the ranges at which the closed forms are compared with the sums at the joint points
_JOINT_TERMS = (0, 1, 2, 3, 4, 5, -1, -2, -3, -4)
#: the values around 0 of the arguments of the gamma functions at which the joint points are looked for
_JOINT_WINDOW = range(-3, 4)
#: the numbers of terms at which a value of a parameter is seen to be wrong for every n, not at a point
_FARTHER_TERMS = (7, 8)


def with_cases_at_joint_points(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Expr:
    """``value``, a closed form of the sum of ``f`` from ``a`` to ``b``,
    with a case for each isolated point made of a value of a parameter of
    ``f`` and one of a symbol of ``b`` at which the range has -4 to 5
    terms (the negative ones by Karr's convention), at which the closed
    form is undefined, or another number, the substitutions made in one
    order or in the other, while the terms of the range are defined. The
    candidates are the zeros of the denominators of ``value`` and the
    small integer values of the arguments of its gamma functions, rising
    factorials and hypergeometric parameters, there. A value of a
    parameter at which the closed form is wrong at 7 and 8 terms too gets
    a case of its own, the sum computed again there.

    The sum of ``(-1)**k*binomial(n, k)/binomial(a + k, k)`` from 0 to
    ``n`` is ``a/(a + n)``, which was 0 at ``a = 0``, ``n = 0``, where the
    sum is 1: neither value is special alone.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial
    >>> from sympy_extras.concrete._sum_checks import with_cases_at_joint_points
    >>> a, k = symbols('a k')
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> with_cases_at_joint_points(a/(a + n), (-1)**k*binomial(n, k)/binomial(a + k, k), k, 0, n)
    Piecewise((1, Eq(a, 0) & Eq(n, 0)), (a/(a + n), True))
    """
    from sympy_extras._special_values import _Deadline, point_condition
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import eq
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = to_expr(a), to_expr(b)
    if _infinite(low) or _infinite(high):
        return value
    excluded = low.free_symbols | high.free_symbols | {i}
    parameters = sorted((s for s in f.free_symbols - excluded if isinstance(s, Symbol)), key=lambda s: s.name)
    if not parameters:
        return value
    branches: list[tuple[Expr, Boolean]] = [(value, true)]
    if isinstance(value, Piecewise):
        branches = [(pair.expr, pair.cond) for pair in value.args]
    ends = [end for end in (_last_of_the_sum(low, high, terms) for terms in _JOINT_TERMS) if end is not None]
    farther = [end for end in (_last_of_the_sum(low, high, terms) for terms in _FARTHER_TERMS) if end is not None]
    deadline = _Deadline(_POINT_SECONDS)
    # (the value, then the parameter and the symbol of the limit, then the value of the parameter: those of the limit)
    found: dict[Expr, dict[tuple[Symbol, Symbol], dict[Expr, list[Expr]]]] = {}
    known: list[Boolean] = []
    # (the values of a parameter at which the closed form is wrong farther from the start too: a case of their own)
    alone: list[dict[Symbol, Expr]] = []
    looked: list[dict[Symbol, Expr]] = []
    cases: list[tuple[Expr, Boolean]] = []
    for position, (closed, _) in enumerate(branches):
        if not closed.free_symbols & set(parameters) or deadline.up():
            continue
        for end in ends:
            for point in _joint_candidates(closed, parameters, end):
                if deadline.up():
                    break
                if point in alone:
                    continue
                rule: dict[Basic, Basic] = {s: v for s, v in point.items()}
                where = and_(eq(end[0], end[1]), point_condition(point))
                if where in known or not _may_be_taken(branches, position, {**rule, end[0]: end[1]}):
                    continue
                direct = _sum_at(f, i, low, high, {**rule, end[0]: end[1]})
                if direct is None or direct.free_symbols:
                    continue
                if not _wrong_at_the_point(closed, rule, end, direct):
                    continue
                if point not in looked:
                    looked.append(point)
                    if farther and all(_wrong_at_the_end(f, i, low, high, closed, rule, other) for other in farther):
                        # (the sum of (-1)**k*binomial(a, k)/((k + 1)*RisingFactorial(a, k)) from 1 to n was -1 at
                        # a = 1 for n >= 4, where it is -1/2)
                        alone.append(point)
                        term = as_expr(f._xreplace_evaluated(rule))
                        cases.extend(_cases_at(term, i, low, high, point))
                        continue
                known.append(where)
                ((p, v),) = point.items()
                found.setdefault(direct, {}).setdefault((p, end[0]), {}).setdefault(v, []).append(end[1])
    for direct, by_symbols in found.items():
        # (the values of the parameter with the same values of the limit together: a grid is a conjunction)
        conditions: list[Boolean] = []
        for (p, m), by_value in by_symbols.items():
            grouped: list[tuple[list[Expr], list[Expr]]] = []
            for v, limits in by_value.items():
                if {p: v} in alone:
                    continue
                for values, same in grouped:
                    if same == limits:
                        values.append(v)
                        break
                else:
                    grouped.append(([v], limits))
            conditions.extend(and_(or_(*[eq(p, v) for v in values]), or_(*[eq(m, w) for w in limits]))
                              for values, limits in grouped)
        if conditions:
            cases.append((direct, or_(*conditions)))
    if not cases:
        return value
    # (the neighbouring cases of the same value as one, which piecewise would join in a conjunctive form)
    joined: list[tuple[Expr, Boolean]] = []
    for e, c in cases + branches:
        if joined and joined[-1][0] == e and not isinstance(c, BooleanTrue):
            joined[-1] = (e, or_(joined[-1][1], c))
        else:
            joined.append((e, c))
    return piecewise(*joined)


def _wrong_at_the_end(f: Expr, i: Symbol, low: Expr, high: Expr, closed: Expr, rule: dict[Basic, Basic],
                      end: tuple[Symbol, Expr]) -> bool:
    """Whether ``closed`` at the parameters ``rule`` and the ``end`` is
    undefined or another number than the sum there (defined)."""
    direct = _sum_at(f, i, low, high, {**rule, end[0]: end[1]})
    if direct is None or direct.free_symbols:
        return False
    return _wrong_at_the_point(closed, rule, end, direct)


def _wrong_at_the_point(closed: Expr, rule: dict[Basic, Basic], end: tuple[Symbol, Expr], direct: Expr) -> bool:
    """Whether ``closed`` at the parameters ``rule`` and the ``end`` of the
    range, the substitutions made in one order or in the other, is
    undefined or a number other than the sum ``direct``, numerically where
    the difference is no rational number (an unevaluated ``hyper((0,),
    (1,), 1)`` is 1); the sums left in it computed (undecided when they
    stay)."""
    from sympy_extras.concrete.expr_with_limits import Product, Sum
    from sympy_extras.concrete.summations import _numerically_different
    at_end: dict[Basic, Basic] = {end[0]: end[1]}
    for first, second in ((rule, at_end), (at_end, rule)):
        second = {s: e._xreplace_evaluated(first) for s, e in second.items()}
        at = as_expr(as_expr(closed._xreplace_evaluated(first))._xreplace_evaluated(second))
        if at.has(Sum, Product):
            at = as_expr(at.doit())
            if at.has(Sum, Product):
                continue
        if at.has(NaN, ComplexInfinity):
            return True
        if at.free_symbols or at == direct:
            continue
        difference = (at - direct).expand()
        if isinstance(difference, Rational) and difference != 0 or _numerically_different(at, direct):
            return True
    return False


def _infinite(e: Expr) -> bool:
    return e.has(Infinity, NegativeInfinity, ComplexInfinity)


def _joint_candidates(closed: Expr, parameters: list[Symbol], end: tuple[Symbol, Expr]) -> list[dict[Symbol, Expr]]:
    """The values of one parameter at which, with the ``end`` substituted,
    a denominator of ``closed`` vanishes or the argument of a gamma
    function, a rising or falling factorial, a factorial, a binomial or
    a parameter of a hypergeometric function is a small integer: the
    arguments linear in one parameter only, with rational coefficients."""
    from sympy_extras.concrete.summations import _allowed_value
    from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, FallingFactorial, RisingFactorial
    from sympy_extras.functions.special.gamma_functions import Gamma
    from sympy_extras.functions.special.hyper import Hyper
    at_end: dict[Basic, Basic] = {end[0]: end[1]}
    parts: list[tuple[Expr, bool]] = []
    for node in preorder_traversal(closed):
        if isinstance(node, Pow) and as_expr(node.exp._xreplace_evaluated(at_end)).is_negative is True:
            # (also a power whose exponent is negative at the end: (1 - a)**(n - 2) at n = 1)
            parts.append((node.base, False))
        elif isinstance(node, (Gamma, RisingFactorial, FallingFactorial, Factorial, Binomial)):
            parts.extend((as_expr(argument), True) for argument in node.args)
        elif isinstance(node, Hyper):
            parts.extend((p, True) for p in node.ap + node.bq)
    points: list[dict[Symbol, Expr]] = []
    for part, window in parts:
        at = as_expr(part._xreplace_evaluated(at_end)).expand()
        symbols = [s for s in parameters if s in at.free_symbols]
        if len(symbols) != 1 or at.free_symbols - set(parameters):
            continue
        p = symbols[0]
        slope = at.diff(p)
        if not isinstance(slope, Rational) or slope == 0:
            continue
        constant = as_expr(at._xreplace_evaluated({p: Integer(0)}))
        if not isinstance(constant, Rational):
            continue
        for j in (_JOINT_WINDOW if window else (0,)):
            point: dict[Symbol, Expr] = {p: (Integer(j) - constant)/slope}
            if point not in points and _allowed_value(p, point[p]):
                points.append(point)
    return points


def _taken_branch(value: Expr, rule: dict[Basic, Basic]) -> Optional[Expr]:
    """The branch of the ``Piecewise`` ``value`` taken at the point
    ``rule`` (the first whose condition is true there, the earlier ones
    false); ``value`` itself when it is no ``Piecewise``; ``None`` when a
    condition is not decided there."""
    from sympy_extras.functions.elementary.piecewise import Piecewise
    if not isinstance(value, Piecewise):
        return value
    for pair in value.args:
        try:
            held = pair.cond._xreplace_evaluated(rule)
        except (TypeError, ValueError):
            return None
        if isinstance(held, BooleanTrue):
            return pair.expr
        if not isinstance(held, BooleanFalse):
            return None
    return None


def with_cases_at_the_ends(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Expr:
    """``value``, a closed form of the sum of ``f`` from ``a`` to ``b``,
    with a case for each value of a symbol of ``b`` at which the range has
    -2 to 2 terms (the negative ones by Karr's convention) and ``value``
    is undefined while the terms are not: the telescoped Gosper
    certificate may have a pole at the end of the range. The sum of
    ``(-1)**k*binomial(n, k)/(k + 2)`` from 0 to ``n - 1`` was
    ``-((-1)**n*n*binomial(n, n - 1) + (-1)**n*binomial(n, n - 1) -
    n)/(n*(n + 1)*(n + 2))``, ``nan`` at ``n = 0``, the empty sum.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete._sum_checks import with_cases_at_the_ends
    >>> k = symbols('k', integer=True)
    >>> n = symbols('n', integer=True)
    >>> with_cases_at_the_ends((n**3 + n**2)/(2*n), k, k, 1, n)
    Piecewise((0, Eq(n, 0)), ((n**3 + n**2)/(2*n), True))
    """
    from sympy_extras._special_values import lower_gamma_pole
    from sympy_extras.core.relational import eq
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = to_expr(a), to_expr(b)
    if isinstance(high, Infinity) or isinstance(low, NegativeInfinity):
        return value
    cases: list[tuple[Expr, Boolean]] = []
    for terms in (0, 1, 2, -1, -2):
        end = _last_of_the_sum(low, high, terms)
        if end is None:
            continue
        rule: dict[Basic, Basic] = {end[0]: end[1]}
        at = value_at(value, rule)
        taken = _taken_branch(value, rule)
        if not at.has(NaN, ComplexInfinity) and not lower_gamma_pole(value if taken is None else taken,
                                                                    {end[0]: end[1]}):
            # (also at a pole of an incomplete gamma function times a factor which vanishes there: see
            # lower_gamma_pole; in the branch taken there, when it is known: the case n <= -2 of the sum of
            # 2**k*k/factorial(k + 1) from 0 to n got the cases Eq(n, -3) | Eq(n, -2) of its own value, for
            # the incomplete gamma function of another branch)
            continue
        direct = _sum_at(f, i, low, high, rule)
        if direct is not None:
            cases.append((direct, eq(end[0], end[1])))
    if not cases:
        return value
    branches = [(pair.expr, pair.cond) for pair in value.args] if isinstance(value, Piecewise) else [(value, and_())]
    return piecewise(*cases, *branches)


#: the terms of the reversed range at the end of which a constant sum below the range is computed
_CONSTANT_TERMS = 60
#: the upper limits below the range at which a closed form is compared with the constant sum there
_CONSTANT_CHECKS = 6


def _linear_in(e: Expr, i: Symbol) -> Optional[tuple[Integer, Expr]]:
    """The integer slope and the intercept of ``e`` as a linear function of
    ``i`` with an integer slope, ``None`` otherwise."""
    slope = e.diff(i)
    if not isinstance(slope, Integer) or slope.p == 0:
        return None
    intercept = (e - slope*i).expand()
    return None if intercept.has(i) else (slope, intercept)


def _gamma_threshold(slope: Integer, intercept: Expr, threshold: int) -> Optional[tuple[str, int]]:
    """Where ``u = slope*i + intercept`` is an integer at most ``threshold``
    (a pole of ``gamma(u)`` for ``0``, of ``factorial(u)`` for ``-1``) at an
    integer ``i``: ``('below', p)`` for every ``i <= p`` (a positive slope),
    ``('above', q)`` for every ``i >= q`` (a negative one), ``('never',
    0)`` for an intercept which is a rational number and no integer;
    ``None`` for another intercept."""
    from math import ceil, floor
    if isinstance(intercept, Integer):
        bound = Rational(threshold - intercept.p, slope.p)
        if slope.p > 0:
            return ('below', floor(bound.as_fraction()))
        return ('above', ceil(bound.as_fraction()))
    if isinstance(intercept, Rational):
        # (slope*i + p/q with q > 1 and an integer slope is no integer)
        return ('never', 0)
    return None


def _vanishing_below(f: Expr, i: Symbol) -> Optional[int]:
    """The greatest integer ``c`` such that every term of ``f`` at an
    integer ``i <= c`` is 0, as the term is evaluated (the index substituted
    first), proved from its factors; ``None`` when it is not proved.

    A term vanishes for every ``i <= p`` when it has a factor
    ``1/gamma(u)`` or ``1/factorial(u)`` of an argument ``u = s*i + m``
    with a positive integer slope and an integer intercept, at a pole for
    every ``i <= p``, and no factor which is infinite at an ``i <= c``:
    the other factors are free of ``i``; powers ``z**(s*i + m)`` of a
    ``z`` known nonzero; polynomials in ``i`` with rational coefficients,
    in the denominator without an integer zero at most ``c``; gamma
    functions and factorials of ``s*i + m`` with a rational ``m`` which is
    no integer, or a negative slope and no pole at most ``c``; rising and
    falling factorials ``rf(x, s*i + m)``, ``ff(x, s*i + m)`` of a rational
    ``x`` which is no integer. A factor ``binomial(u, s*i + m)`` (``s > 0``)
    vanishes where its lower argument is negative, and is finite at the
    integers, as is one of an integer lower argument free of ``i`` or of a
    negative slope. The terms of ``rf(1/2, k)/factorial(k + 1)`` vanish for
    ``k <= -2``, those of ``binomial(n - k, k)`` for ``k <= -1``.

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.functions import binomial, factorial, gamma, rf
    >>> from sympy_extras.concrete._sum_checks import _vanishing_below
    >>> k = Symbol('k', integer=True)
    >>> _vanishing_below(rf(Rational(1, 2), k)/factorial(k + 1), k), _vanishing_below(2**k/gamma(2*k + 3), k)
    (-2, -2)
    >>> _vanishing_below(gamma(k + 3)/factorial(k + 1), k) is None, _vanishing_below(1/factorial(k + 1)/k, k)
    (True, -2)
    >>> _vanishing_below(binomial(Symbol('n', integer=True) - k, k), k)
    -1
    """
    from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, FallingFactorial, RisingFactorial
    from sympy_extras.functions.special.gamma_functions import Gamma
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import factor_list
    found: Optional[int] = None
    for term in Add.make_args(f):
        if not term.has(i):
            if term.is_zero is True:
                continue
            return None
        zero: Optional[int] = None
        # (c is below every pole of a factor at a negative slope, and below every integer zero of a denominator)
        ceiling: Optional[int] = None
        for factor in Mul.make_args(term):
            base, exponent = factor.as_base_exp()
            if not factor.has(i):
                continue
            if not base.has(i):
                if _linear_in(exponent, i) is None or base.is_zero is not False:
                    return None
                continue
            if not isinstance(exponent, Integer) or exponent.p == 0:
                return None
            if isinstance(base, (Gamma, Factorial)):
                form = _linear_in(as_expr(base.args[0]), i)
                if form is None:
                    return None
                poles = _gamma_threshold(form[0], form[1], 0 if isinstance(base, Gamma) else -1)
                if poles is None:
                    return None
                kind, at = poles
                if kind == 'below':
                    if exponent.p > 0:
                        return None
                    zero = at if zero is None else max(zero, at)
                elif kind == 'above':
                    ceiling = at - 1 if ceiling is None else min(ceiling, at - 1)
                continue
            if isinstance(base, (RisingFactorial, FallingFactorial)):
                x, m = as_expr(base.args[0]), as_expr(base.args[1])
                if not isinstance(x, Rational) or isinstance(x, Integer) or _linear_in(m, i) is None:
                    return None
                continue
            if isinstance(base, Binomial):
                # (known bugs, batch 31: binomial(n - k, k), 0 for k <= -1) binomial(u, s*i + m) of an integer
                # lower argument: 0 where it is negative, a polynomial in u elsewhere (finite)
                lower = as_expr(base.args[1])
                if exponent.p < 0:
                    return None
                if not lower.has(i):
                    if not isinstance(lower, Integer):
                        return None
                    continue
                form = _linear_in(lower, i)
                if form is None or not isinstance(form[1], Integer):
                    return None
                poles = _gamma_threshold(form[0], form[1], -1)
                if poles is not None and poles[0] == 'below':
                    zero = poles[1] if zero is None else max(zero, poles[1])
                continue
            if base.is_polynomial(i) is not True or base.free_symbols - {i}:
                return None
            if exponent.p > 0:
                continue
            try:
                _, factors = factor_list(base, i)
            except (PolynomialError, CoercionFailed, ValueError, NotImplementedError):
                return None
            for part, _multiplicity in factors:
                form = _linear_in(part, i) if part.diff(i).diff(i) == 0 else None
                if form is None:
                    continue
                root = -form[1]/form[0]
                if isinstance(root, Integer):
                    ceiling = root.p - 1 if ceiling is None else min(ceiling, root.p - 1)
        if zero is None:
            return None
        bound = zero if ceiling is None else min(zero, ceiling)
        found = bound if found is None else min(found, bound)
    return found


def with_constant_below(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr) -> Expr:
    """``value``, a closed form of the sum of ``f`` from the integer ``a``
    to ``b`` (an integer, linear in an integer symbol), with the case ``b
    <= c`` of the constant value of the sum there when every term of ``f``
    at an integer ``i <= c`` is 0 (:func:`_vanishing_below`) and ``value``
    is not that number at the upper limits ``c``, ``c - 1``, ...: by Karr's
    convention the sum up to ``b < a - 1`` is ``-(f(b + 1) + ... + f(a -
    1))``, the same number for every ``b <= c``. The sum of
    ``rf(1/2, k)/factorial(k + 1)`` from 0 to ``n`` is ``2 - (2*n +
    1)*rf(1/2, n)/(n + 1)!`` in a form which was ``nan`` for every ``n <=
    -2`` (``zoo/zoo``), where the sum is 2 (known bugs, batch 30).

    Examples
    ========

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.functions import factorial, rf
    >>> from sympy_extras.concrete._sum_checks import with_constant_below
    >>> k, n = Symbol('k', integer=True), Symbol('n', integer=True)
    >>> f = rf(Rational(1, 2), k)/factorial(k + 1)
    >>> with_constant_below((2*factorial(n + 1) - (2*n + 1)*rf(Rational(1, 2), n))/factorial(n + 1), f, k, 0, n)
    Piecewise((2, n <= -2), ((-(2*n + 1)*RisingFactorial(1/2, n) + 2*factorial(n + 1))/factorial(n + 1), True))
    """
    from sympy_extras.core.relational import Equality, le
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = to_expr(a), to_expr(b)
    if not isinstance(low, Integer) or high.is_integer is not True or not high.free_symbols \
            or isinstance(high, Infinity):
        return value
    c = _vanishing_below(f, i)
    if c is None:
        return value
    c = min(c, low.p - 1)
    if low.p - 1 - c > _CONSTANT_TERMS:
        return value
    # (the index first, as term_at)
    terms = [term_at(f, i, Integer(j)) for j in range(c + 1, low.p)]
    if any(t.has(NaN, ComplexInfinity) for t in terms) \
            or any(not term_at(f, i, Integer(c - j)).is_zero for j in range(_CONSTANT_CHECKS)):
        return value
    constant = -add(*terms)
    same = True
    for j in range(_CONSTANT_CHECKS):
        end = _last_of_the_sum(low, high, c - j - low.p + 1)
        if end is None:
            same = False
            break
        at = value_at(value, {end[0]: end[1]})
        if at.has(NaN, ComplexInfinity) or (at - constant).expand() != 0:
            same = False
            break
    if same:
        return value
    branches = [(pair.expr, pair.cond) for pair in value.args] if isinstance(value, Piecewise) else [(value, and_())]

    def within(condition: Boolean) -> bool:
        # (a case at points of the range b <= c, Eq(n, -3) | Eq(n, -2), which the new case covers)
        equations = condition.args if isinstance(condition, Or) else (condition,)
        for e in equations:
            if not isinstance(e, Equality) or not isinstance(e.lhs, Symbol) or e.lhs not in high.free_symbols:
                return False
            last = value_at(high, {e.lhs: e.rhs})
            if not isinstance(last, Integer) or last.p > c:
                return False
        return True
    kept: list[tuple[Expr, Boolean]] = []
    for e, condition in branches:
        if within(condition):
            continue
        if _above(condition, high, c):
            # (the rest of the integers: the branches after it are never reached; known bugs, batch 31, the sum
            # of binomial(n - k, k) from 0 to n kept its unevaluated sum after 0 for n <= -1 and the
            # Fibonacci numbers for n >= 0)
            kept.append((e, and_()))
            break
        kept.append((e, condition))
    return piecewise((constant, le(high, Integer(c))), *kept)


def _above(condition: Boolean, high: Expr, c: int) -> bool:
    """Whether ``condition`` is a conjunction of lower bounds of the
    integer ``high`` by numbers which every integer above ``c`` satisfies
    (``(n >= -1) & (n > -1/2)`` for ``c = -1``).

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.concrete._sum_checks import _above
    >>> n = Symbol('n', integer=True)
    >>> _above((n >= -1) & (n > -Rational(1, 2)), n, -1), _above(n > 0, n, -1), _above(n < 5, n, -1)
    (True, False, False)
    """
    from sympy_extras.core.relational import GreaterThan, LessThan, StrictGreaterThan, StrictLessThan
    for part in (condition.args if isinstance(condition, And) else (condition,)):
        if isinstance(part, (GreaterThan, StrictGreaterThan)) and part.lhs == high:
            bound, strict = part.rhs, isinstance(part, StrictGreaterThan)
        elif isinstance(part, (LessThan, StrictLessThan)) and part.rhs == high:
            bound, strict = part.lhs, isinstance(part, StrictLessThan)
        else:
            return False
        if not isinstance(bound, Rational):
            return False
        if not (bound.p < (c + 1)*bound.q if strict else bound.p <= (c + 1)*bound.q):
            return False
    return True


def with_point_cases(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr, undefined: bool = True) -> Expr:
    """``value``, a closed form of the sum of ``f`` from ``a`` to ``b``,
    with a case for the isolated values of the parameters of ``f`` at
    which it is not the sum, the terms of the sum being defined there: the
    values where it is undefined, and those where a denominator of
    ``value`` vanishes and a factor 0 hides it. The sum is computed again
    at the point, and left unevaluated where it is not found. Without
    ``undefined`` only the values which are hidden, wrong ones, have a
    case.

    The sum of ``binomial(n, k)*z**k/(k + 1)`` from 0 to ``n`` is ``((z +
    1)**(n + 1) - 1)/(z*(n + 1))``, which was ``nan`` at ``z = 0``, where
    the sum is 1. The sum of ``binomial(n, k)*z**(n - k)`` from 1 to ``n``
    is a series in ``1/z``, ``z**(n - 1)*(z*(1 + 1/z)**n - z)`` for ``n >=
    1``, and ``0*zoo**n`` is 0: it was 0 at ``z = 0``, where the sum is 1.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial
    >>> from sympy_extras.concrete._sum_checks import with_point_cases
    >>> k, z = symbols('k z')
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> with_point_cases(((z + 1)**(n + 1) - 1)/(z*(n + 1)), binomial(n, k)*z**k/(k + 1), k, 0, n)
    Piecewise((1, Eq(z, 0)), (((z + 1)**(n + 1) - 1)/(z*(n + 1)), True))
    >>> with_point_cases(z**n*(z*(1 + 1/z)**n - z), binomial(n, k)*z**(n - k), k, 1, n)
    Piecewise((Sum(0**(-k + n)*binomial(n, k), (k, 1, n)), Eq(z, 0)), (z**n*(z*(1 + 1/z)**n - z), True))
    """
    from sympy_extras._special_values import point_condition, special_points, undefined_at
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import eq
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = to_expr(a), to_expr(b)
    excluded = low.free_symbols | high.free_symbols | {i}
    parameters = sorted((s for s in f.free_symbols - excluded if isinstance(s, Symbol)), key=lambda s: s.name)
    if not parameters:
        return value
    branches: list[tuple[Expr, Boolean]] = [(value, true)]
    if isinstance(value, Piecewise):
        branches = [(pair.expr, pair.cond) for pair in value.args]
    cases: list[tuple[Expr, Boolean]] = []
    known: list[Boolean] = []
    end = _last_of_the_empty_sum(low, high) if undefined else None
    empty: list[tuple[Expr, Boolean]] = []
    for position, (closed, _) in enumerate(branches):
        # (also the powers of a parameter, or of its square, whose exponent has another one: the sum of
        # x**k/factorial(k + a) from 1 is x*x**(-a - 1)*(1 - uppergamma(a + 1, x)/gamma(a + 1))*exp(x), which was
        # nan at x = 0, where the sum is 0; not (1 - x)**(-a), the sum of rf(a, k)*x**k/k!, which is 0 at x = 1 for
        # re(a) < 0, as the sum)
        powers = [node for node in closed.atoms(Pow) if isinstance(node, Pow) and (node.exp.is_negative is True or (
            _power_of_a_parameter(node.base, parameters) and node.exp.is_nonnegative is not True
            and not node.exp.is_number and not node.exp.free_symbols & excluded))]
        if not powers or closed.has(Sum):
            continue
        for point in special_points(closed, parameters, None, _POINT_SECONDS):
            rule: dict[Basic, Basic] = {s: v for s, v in point.items()}
            condition = point_condition(point)
            if condition in known or not _may_be_taken(branches, position, rule):
                continue
            if undefined_at(closed, point):
                if not undefined:
                    continue
            elif not any(as_expr(power.base._xreplace_evaluated(rule)).is_zero is True for power in powers):
                continue
            term = as_expr(f._xreplace_evaluated(rule))
            if term.has(NaN, ComplexInfinity) or _infinite_at(term, i, low):
                # (the sum is not defined, but for the empty one: -((-z - 1)*gamma(n + 1)/(z*RisingFactorial(z + 1, n))
                # + (z + 1)/z)/(z + 1), the sum of (-1)**k*binomial(n, k)/(k + z) from 1 to n, was nan at n = 0, z = -1)
                if end is not None and condition not in [c for _, c in empty] \
                        and _bad_at_the_empty_sum(closed, rule, end) \
                        and _may_be_taken(branches, position, {**rule, end[0]: end[1]}):
                    empty.append((Integer(0), condition))
                continue
            known.append(condition)
            cases.extend(_cases_at(term, i, low, high, point))
    if empty and end is not None:
        at_end = eq(end[0], end[1])
        cases.insert(0, (Integer(0), and_(empty[0][1], at_end) if len(empty) == 1 else at_end))
    return piecewise(*cases, *branches) if cases else value


def _power_of_a_parameter(base: Expr, parameters: list[Symbol]) -> bool:
    """Whether ``base`` is one of the ``parameters`` or an integer power of
    one (``x``, ``x**2``)."""
    if isinstance(base, Pow) and isinstance(base.exp, Integer):
        base = as_expr(base.base)
    return isinstance(base, Symbol) and base in parameters


def _infinite_at(term: Expr, i: Symbol, low: Expr) -> bool:
    """Whether the term at the lower limit is ``1/0`` (also where the
    denominator is expanded, ``k**2 - k*b - k + b`` at ``k = 1``)."""
    if as_expr(term.subs(i, low)).has(NaN, ComplexInfinity):
        return True
    return any(as_expr(power.base.subs(i, low)).expand() == 0 for power in term.atoms(Pow)
               if isinstance(power, Pow) and power.exp.is_negative is True)


def _may_be_taken(branches: list[tuple[Expr, Boolean]], position: int, rule: dict[Basic, Basic]) -> bool:
    """Whether the branch at ``position`` may be the one taken after the
    substitution ``rule``: its condition is not false, and that of no
    branch before it is true."""
    for index, (_, condition) in enumerate(branches[:position + 1]):
        try:
            # (evaluated: Eq(z**2, 1) is true at z = 1)
            at = condition._xreplace_evaluated(rule)
        except TypeError:
            # (an invalid comparison: undecided)
            continue
        if index < position and isinstance(at, BooleanTrue):
            return False
        if index == position and isinstance(at, BooleanFalse):
            return False
    return True


def _denominator_factors(e: Expr) -> Optional[list[Expr]]:
    """The factors with a symbol of the denominator of ``e`` as written
    (not cancelled); ``None`` when they are not found."""
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import factor_list
    den = e.as_numer_denom()[1]
    if not den.free_symbols:
        return []
    try:
        _, found = factor_list(den)
    except (PolynomialError, CoercionFailed, NotImplementedError, ValueError):
        return None
    return [factor for factor, _ in found if factor.free_symbols]


def _same_function(u: Expr, v: Expr) -> bool:
    """Whether ``v`` is the function ``u`` of its symbols (their difference
    cancels to 0) and is defined wherever ``u`` is: each factor of its
    denominator divides that of ``u`` (up to the sign)."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import cancel
    if v.has(NaN, ComplexInfinity, Sum):
        return False
    if u != v:
        try:
            difference = cancel(u - v)
        except (PolynomialError, CoercionFailed, NotImplementedError, ValueError):
            return False
        if difference != 0:
            return False
    of_u, of_v = _denominator_factors(u), _denominator_factors(v)
    if of_u is None or of_v is None:
        return False
    return all(any((f - g).expand() == 0 or (f + g).expand() == 0 for g in of_u) for f in of_v)


def _given_by_the_others(e: Expr, later: list[tuple[Expr, Boolean]], point: dict[Basic, Basic]) -> bool:
    """Whether the branches ``later`` of a ``Piecewise`` have the value ``e``
    wherever the ``point`` (equations for some of the symbols) holds: each
    branch which may be taken there has the value of ``e`` where its
    condition holds (at the point of an equation, as a function of the
    symbols elsewhere), and one of them holds whatever the other symbols."""
    from sympy_extras._special_values import condition_point
    from sympy_extras.concrete.expr_with_limits import Sum
    at = value_at(e, point)
    if at.has(NaN, ComplexInfinity, Sum):
        return False
    # (the points of the branches before: a branch at one of them is not taken there)
    taken: list[dict[Basic, Basic]] = []
    for x, condition in later:
        try:
            held = condition._xreplace_evaluated(point)
        except (TypeError, ValueError):
            return False
        if isinstance(held, BooleanFalse):
            continue
        there = value_at(x, point)
        if isinstance(held, BooleanTrue):
            return _same_function(at, there)
        if not isinstance(held, Boolean):
            return False
        inner = [condition_point(c) for c in (held.args if isinstance(held, Or) else (held,))]
        if all(p is not None for p in inner):
            for p in inner:
                assert p is not None
                rule: dict[Basic, Basic] = {s: v for s, v in p.items()}
                if any(all(rule.get(s) == v for s, v in before.items()) for before in taken):
                    continue
                if not _same_function(value_at(at, rule), value_at(there, rule)):
                    return False
                taken.append(rule)
        elif not _same_function(at, there):
            return False
    return False


#: values of the other symbols at which a case to drop is compared with the branches after it
_SAMPLE_RATIONALS = (Rational(3, 7), Rational(-5, 11), Rational(13, 5))
_SAMPLE_INTEGERS = (Integer(3), Integer(5), Integer(2))


def _samples(symbols: list[Symbol]) -> Optional[list[dict[Basic, Basic]]]:
    """Three points of the ``symbols`` (integers for an integer symbol),
    allowed by their facts; ``None`` when a symbol allows none."""
    from sympy_extras.concrete.summations import _allowed_value
    found: list[dict[Basic, Basic]] = []
    for j in range(3):
        point: dict[Basic, Basic] = {}
        for index, s in enumerate(symbols):
            values = _SAMPLE_INTEGERS if s.is_integer is True else _SAMPLE_RATIONALS
            allowed = [v for v in values[(j + index) % 3:] + values[:(j + index) % 3] if _allowed_value(s, v)]
            if not allowed:
                return None
            point[s] = allowed[0]
        found.append(point)
    return found


def _same_at_samples(current: Expr, candidate: Expr, point: dict[Basic, Basic]) -> bool:
    """Whether the ``Piecewise`` ``current`` and ``candidate`` (without a
    case) have the same defined values at the ``point``, the other symbols
    given sample values first: the comparison of :func:`_given_by_the_others`
    substitutes the point first, and ``x*x**(-a - 1)`` is 0 at ``x = 0``
    then, ``nan`` at ``x = 0`` for every number ``a > -1``."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.sorting import default_sort_key
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import cancel
    symbols = sorted((x for x in current.free_symbols | candidate.free_symbols
                      if isinstance(x, Symbol) and x not in point), key=default_sort_key)
    samples = _samples(symbols)
    if samples is None:
        return False
    for sample in samples:
        u, v = value_at(value_at(current, sample), point), value_at(value_at(candidate, sample), point)
        if u.has(NaN, ComplexInfinity, Sum) or v.has(NaN, ComplexInfinity, Sum) or u.free_symbols or v.free_symbols:
            return False
        if u != v:
            try:
                if cancel(u - v) != 0:
                    return False
            except (PolynomialError, CoercionFailed, NotImplementedError, ValueError):
                return False
    return True


def without_redundant_cases(value: Expr) -> Expr:
    """``value`` without the cases at points (a condition of equations
    ``Eq(s, c)``, or a disjunction of them) where the branches after them
    are shown to have the same value: the case at the point is dropped
    when every later branch which may be taken there has its value, as a
    function of the symbols the point leaves free, and is defined wherever
    it is (:func:`_given_by_the_others`), and the values with the case and
    without it agree at the point when the other symbols are given sample
    values first (:func:`_same_at_samples`). A case is kept where this is
    not shown. The cases at ``c = 0, n = 1`` and ``n = 2`` of the
    q-Chu–Vandermonde sum, whose values were those of the general branch,
    unsimplified, were left (known bugs, batch 29).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.core.relational import Eq
    >>> from sympy_extras.functions.elementary.piecewise import piecewise
    >>> from sympy_extras.concrete._sum_checks import without_redundant_cases
    >>> b, c, n = symbols('b c n')
    >>> without_redundant_cases(piecewise((b*(1 - c) + c*b, Eq(n, 1)), (b**n, True)))
    b**n
    >>> without_redundant_cases(piecewise((1, Eq(b, 0)), (1/(b + 1) + b/(b + 1), True)))
    b/(b + 1) + 1/(b + 1)
    >>> without_redundant_cases(piecewise((1, Eq(b, -1)), (1/(b + 1) + b/(b + 1), True)))
    Piecewise((1, Eq(b, -1)), (b/(b + 1) + 1/(b + 1), True))
    """
    from sympy_extras._special_values import condition_point
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    if not isinstance(value, Piecewise):
        return value
    branches = [(pair.expr, pair.cond) for pair in value.args]
    kept: list[tuple[Expr, Boolean]] = []
    for position, (e, condition) in enumerate(branches):
        points = [condition_point(c) for c in (condition.args if isinstance(condition, Or) else (condition,))]
        found: list[dict[Basic, Basic]] = [{s: v for s, v in p.items()} for p in points if p]
        if len(found) == len(points) and position < len(branches) - 1 \
                and all(_given_by_the_others(e, branches[position + 1:], p) for p in found):
            # (and the same values with the other symbols given first)
            current, candidate = piecewise(*kept, *branches[position:]), piecewise(*kept, *branches[position + 1:])
            if all(_same_at_samples(current, candidate, p) for p in found):
                continue
        kept.append((e, condition))
    return value if len(kept) == len(branches) else piecewise(*kept)
