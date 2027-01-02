"""The evaluation of sums (SymPy's ``Sum.doit``, ``summation``,
``eval_sum``): definite sums of few terms term by term, the symbolic
methods (linearity, telescoping, powers of the index by Bernoulli
polynomials and harmonic numbers, geometric sums), then Gosper's
algorithm, the hypergeometric and the residue methods.

Ported from SymPy's ``sympy.concrete.summations`` (Gosper's algorithm
in :mod:`~sympy_extras.concrete.gosper`); the module loads no SymPy. The
residue method takes the poles SymPy writes as ``CRootOf`` by the
residue of a pole of order ``m`` at an algebraic point (SymPy's series
there does not simplify: its ``Sum(1/(i**4 + i + 1), (i, -oo, oo))`` is
``0``) and the coefficients our Poly does not take by the closed forms of
the native ``ex_roots`` (SymPy raises ``NotImplementedError`` for the
sorted roots over ``EX``); the equations of the denominators and the
deltas are solved by the native port of SymPy's ``solve``
(:func:`~sympy_extras.solvers.solvers.solve_equation`). Not SymPy's
either, in the hypergeometric method: a sum of an integer number of terms
whose series from the lower limit has a condition (its first terms 0 for
some parameters) is summed in the reverse order too, a series which ends
at the upper limit is the sum whatever the terms beyond, and the closed
forms are written with factorials and binomials
(:mod:`~sympy_extras.concrete.presentation`): Vandermonde's sum is
``binomial(m + n, n)`` for every nonnegative ``m``.

Examples
========

>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.concrete.summations import summation
>>> i, n, x = Symbol('i', integer=True), Symbol('n', integer=True), Symbol('x')
>>> summation(i**2, (i, 1, n)), summation(x**i, (i, 0, n))
(n**3/3 + n**2/2 + n/6, Piecewise((n + 1, Eq(x, 1)), ((1 - x**(n + 1))/(1 - x), True)))
>>> summation(1/(i*(i + 1)), (i, 1, n)), summation(i, (i, 1, 4))
(Piecewise((1 - 1/(n + 1), n >= 0), (Sum(1/(i*(i + 1)), (i, 1, n)), True)), 10)

(below ``n = 0`` the reversed range has the term at ``i = 0``, ``1/0``:
the closed form, 2 at ``n = -2``, is not the sum there.)
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/concrete/summations.py (Sum.doit, summation,
# telescopic_direct, telescopic, eval_sum, eval_sum_direct,
# eval_sum_symbolic, eval_sum_hyper, eval_sum_residue,
# Sum.eval_zeta_function, _dummy_with_inherited_properties_concrete)
# (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the residues at CRootOf poles by the formula of a pole of
# order m; the roots over EX by the native ex_roots.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Final, Optional, Union

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, I, Infinity, Integer, NaN, NegativeInfinity, oo, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol, Wild

from .expr_with_limits import LimitLike, Limits, Product, Sum, sum_
from .gosper import _UPoly

__all__ = ['summation', 'sum_doit', 'eval_sum', 'eval_sum_direct', 'eval_sum_symbolic', 'telescopic']

ZERO = Integer(0)
ONE = Integer(1)


def _e(b: Basic) -> Expr:
    assert isinstance(b, Expr)
    return b


def _is_true(b: Basic) -> bool:
    return b is true


def _two_terms(e: Expr) -> tuple[Expr, Expr]:
    """SymPy's ``as_two_terms``: the first argument and the rest."""
    args = [a for a in e.args if isinstance(a, Expr)]
    rest = add(*args[1:]) if isinstance(e, Add) else mul(*args[1:])
    return args[0], rest


# ---------------------------------------------------------------------
# the solutions of equations


def _solve(e: Expr, v: Symbol) -> list[Expr]:
    """SymPy's ``solve(e, v)``, natively
    (:func:`sympy_extras.concrete.delta._solve`): ``NotImplementedError``
    when no native method lists the solutions."""
    from .delta import _solve as solve_natively
    return solve_natively(e, v)


def _shift_candidates(e: Expr, m: Symbol) -> list[Expr]:
    """The solutions of ``e = 0`` for ``m`` among which :func:`telescopic`
    looks for the integer shift (it keeps the integers it checks, so their
    order does not matter): for an equation rational in ``m`` SymPy's
    ``solveset`` (the excluded points removed), SymPy's ``solve``
    otherwise (both native)."""
    from sympy_extras.polys.rationalsolve import solveset_rational
    found = solveset_rational(e, m)
    if found is None:
        return _solve(e, m)
    solutions, excluded = found
    return [s for s in solutions if s not in excluded]


# PORTED FROM SYMPY: sympy/concrete/summations.py:telescopic_direct
def telescopic_direct(L: Expr, R: Expr, n: int, limits: Limits) -> Optional[Expr]:
    """The sum of ``L + R`` when ``R`` is ``-L`` shifted by ``n``; ``None``
    for an infinite range on which the limit of the term at the infinite
    end is not shown to be finite."""
    i, a, b = limits
    if isinstance(b, Infinity) or isinstance(a, NegativeInfinity):
        # not SymPy's, which writes the term 1/(c + oo) when nothing is known of c, and takes the term at oo by
        # substitution: -x**(oo + 1)/(oo + 1) is 0, so that the sum of x**k/k - x**(k + 1)/(k + 1) from 2 was
        # x**2/2 for every x, also where |x| > 1 and the sum diverges
        end = _finite_limit(R, i, oo) if isinstance(b, Infinity) else None
        start = _finite_limit(L, i, -oo) if isinstance(a, NegativeInfinity) else None
        condition: Boolean = true
        if isinstance(b, Infinity) and end is None:
            # (the term at oo vanishes where its geometric part does not grow: -x**(k + 1)/(k + 1) for |x| <= 1, and
            # the sum of x**k/k - x**(k + 1)/(k + 1) from 2 is x**2/2 there, not the hypergeometric series it was)
            vanishing = _vanishing_condition(R, i)
            if vanishing is None:
                return None
            end, condition = ZERO, vanishing
        if isinstance(a, NegativeInfinity) and start is None:
            vanishing = _vanishing_condition(_e(L.subs(i, -i)), i)
            if vanishing is None:
                return None
            start, condition = ZERO, and_(condition, vanishing)
        first = n*start if start is not None else add(*[_e(L.subs(i, a + m)) for m in range(n)])
        last = n*end if end is not None else add(*[_e(R.subs(i, b - m)) for m in range(n)])
        if condition == true:
            return first + last
        from sympy_extras.functions.elementary.piecewise import piecewise
        return piecewise((first + last, condition), (sum_(L + R, limits), true))
    return add(*[_e(L.subs(i, a + m)) + _e(R.subs(i, b - m)) for m in range(n)])


def _vanishing_condition(e: Expr, i: Symbol) -> Optional[Boolean]:
    """The condition on the parameters under which ``e``, a product of
    powers ``c**(p*i + q)`` (``c``, ``p`` and ``q`` free of ``i``), of a
    rational function of ``i`` and of factors free of ``i``, tends to 0 as
    ``i`` tends to oo: ``Abs(r) <= 1``, ``r`` the product of the ``c**p``,
    where the rational function tends to 0, ``Abs(r) < 1`` otherwise;
    ``None`` for another ``e`` or without powers."""
    from sympy_extras.core.power import Pow
    from sympy_extras.core.relational import Le, Lt
    from sympy_extras.functions.elementary.complexes import Abs
    ratio: Expr = ONE
    rest: list[Expr] = []
    for factor in Mul.make_args(e):
        factor = _e(factor)
        if i not in factor.free_symbols:
            continue
        if isinstance(factor, Pow) and i not in factor.base.free_symbols:
            exponent = factor.exp.expand()
            slope = _e(exponent.diff(i))
            if i in slope.free_symbols:
                return None
            ratio = ratio * factor.base**slope
        else:
            rest.append(factor)
    if ratio == 1 or i in ratio.free_symbols:
        return None
    h = mul(*rest)
    if not h.is_rational_function(i):
        return None
    tail = _finite_limit(h, i, oo)
    return Le(Abs(ratio), ONE) if tail is not None and tail == 0 else Lt(Abs(ratio), ONE)


def _finite_limit(e: Expr, i: Symbol, point: Expr) -> Optional[Expr]:
    """The limit of ``e`` at ``point`` (an infinity) when it is shown to be
    a finite number or expression, ``None`` otherwise."""
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import Limit, limit
    try:
        found = limit(e, i, point)
    except (NotImplementedError, ValueError, PoleError):
        return None
    if found.is_finite is not True or found.has(Limit, AccumBounds, NaN) or i in found.free_symbols:
        return None
    return found


# PORTED FROM SYMPY: sympy/concrete/summations.py:telescopic
def telescopic(L: Expr, R: Expr, limits: Limits) -> Optional[Expr]:
    """The sum of ``L + R`` by telescoping, ``None`` when ``R`` is not
    ``-L`` shifted by an integer."""
    i, a, b = limits
    if isinstance(L, Add) or isinstance(R, Add):
        return None
    k = Wild('k')
    sol = (-R).match(_e(L.subs(i, i + k)))
    s: Optional[Expr] = None
    if sol and k in sol:
        s = _e(sol[k])
        if not (isinstance(s, Integer) and _e(L.subs(i, i + s)) + R == 0):
            s = None
    if s is None:
        m = Dummy('m')
        try:
            found = _shift_candidates(_e(L.subs(i, i + m)) + R, m)
        except NotImplementedError:
            return None
        found = [si for si in found if isinstance(si, Integer) and (_e(L.subs(i, i + si)) + R).expand().is_zero]
        if len(found) != 1:
            return None
        s = found[0]
    assert isinstance(s, Integer)
    if s.p < 0:
        return telescopic_direct(R, L, abs(s.p), limits)
    if s.p > 0:
        return telescopic_direct(L, R, s.p, limits)
    return None


# PORTED FROM SYMPY: sympy/concrete/summations.py:eval_sum
def eval_sum(f: Expr, limits: Limits, special_values: bool = True) -> Optional[Expr]:
    """The sum of ``f`` over one limit, ``None`` when no method works;
    with ``special_values`` a case for the isolated values of the
    parameters at which the closed form is undefined."""
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    from sympy_extras.functions.special.tensor_functions import KroneckerDeltaNode
    i, a, b = limits
    if f.is_zero is True:
        return ZERO
    if i not in f.free_symbols:
        return f * (b - a + 1)
    if a == b:
        return _e(f.subs(i, a))
    f = _binomials_as_polynomials(f, i)
    if a.is_comparable and b.is_comparable and _is_true(a > b) and _whole_or_infinite(a - b):
        # Karr's convention: the sum over (i, a, b) with a > b is minus the
        # sum over (i, b + 1, a - 1). SymPy forgets the sign here, where the
        # reversed infinite sums arrive: Sum(2**(-x), (x, oo, 0)) was 1
        # instead of -1 (sympy/sympy#31275, V46). Limits which differ by no
        # integer are taken in the closed form, in either order: reversed,
        # (5/2, 1) went to (2, 3/2) and back, a RecursionError
        # (sympy/sympy#32058 SE11)
        if a - b == ONE:
            return ZERO
        reversed_sum = eval_sum(f, (i, b + ONE, a - ONE), special_values)
        return None if reversed_sum is None else -reversed_sum
    if not isinstance(f, Piecewise) and f.has(Piecewise):
        # a factor with cases which the index does not decide (exp(-i*l1)*Piecewise((i + 1, Eq(exp(-l2), 1)), ...),
        # the inner sum of sympy/sympy#5953): the cases outside
        from sympy_extras.functions.elementary.piecewise import piecewise_fold
        if not any(isinstance(node, Piecewise) and any(i in pair.cond.free_symbols for pair in node.args)
                   for node in f.atoms(Piecewise)):
            folded = piecewise_fold(f)
            if isinstance(folded, Piecewise):
                f = folded
    if isinstance(f, Piecewise):
        if not any(i in pair.cond.free_symbols for pair in f.args):
            newargs: list[tuple[Expr, Boolean]] = []
            summed = False
            for pair in f.args:
                newexpr = eval_sum(pair.expr, limits, special_values)
                if newexpr is None:
                    # the branch stays a sum, the others are summed: the
                    # outer sum of Wester's R23, whose inner sum is a
                    # Piecewise with the sum itself in its last branch,
                    # stayed whole (sympy/sympy#31275 V303)
                    newargs.append((sum_(pair.expr, limits), pair.cond))
                    continue
                summed = True
                newargs.append((newexpr, pair.cond))
            return piecewise(*newargs) if summed else None
    if f.has(KroneckerDeltaNode):
        from .delta import _has_simple_delta, deltasummation
        f = _e(f.replace(lambda e: isinstance(e, Sum), lambda e: _e(e).factor()))
        if _has_simple_delta(f, limits[0]):
            return deltasummation(f, limits)
    dif = b - a
    definite = isinstance(dif, Integer)
    if isinstance(dif, Integer) and dif.p < 100:
        return eval_sum_direct(f, (i, a, b))
    if isinstance(f, Piecewise):
        return None
    finite = _finite_support_sum(f, (i, a, b))
    if finite is not None:
        return finite
    dixon = _dixon_sum(f, i) if a == -oo and b == oo else None
    if dixon is not None:
        return dixon
    value = _summed_whole(f, (i, a, b))
    if value is None:
        value = eval_sum_symbolic(f.expand(), (i, a, b))
    if value is None:
        # (not SymPy's: the methods of sympy_extras.concrete._sum_methods)
        from ._sum_methods import sum_by_methods
        value = sum_by_methods(f, i, a, b)
    if value is not None:
        try:
            value = _checked_value(value, f, i, a, b, special_values)
        except ValueError:
            # (a function evaluated by a check at a point where it raises: the checks take tribonacci(-1),
            # fibonacci(0, x), ... as undefined, see _sum_checks.term_at; another such point leaves the sum
            # unevaluated rather than unchecked, or an error)
            return None
        # (a pole in the range whatever the parameters: not evaluated)
        return None if value == sum_(f, (i, a, b)) else value
    powers = _exponentials_as_powers(f, i)
    if powers is not None:
        found = eval_sum(powers[0], limits, special_values)
        if found is not None:
            return _e(found.xreplace(powers[1]))
    if definite:
        return eval_sum_direct(f, (i, a, b))
    return None


def _whole_or_infinite(d: Expr) -> bool:
    """Whether the difference ``d`` of two limits is an integer or infinite."""
    return isinstance(d, (Integer, Infinity, NegativeInfinity)) or d.is_integer is True


def _checked_value(value: Expr, f: Expr, i: Symbol, a: Expr, b: Expr, special_values: bool) -> Expr:
    """``value``, the sum of ``f`` from ``a`` to ``b`` found by a method of
    :func:`eval_sum`, with the cases of :mod:`~sympy_extras.concrete._sum_checks`:
    the limits below the range, the poles, the isolated values of the
    parameters, the ends of the range, the redundant cases dropped."""
    from ._sum_checks import (joined_cases, with_cases_at_joint_points, with_cases_at_the_ends,
                              with_cases_at_zero_powers, with_cases_below_a_bound, with_cases_on_reversed_ranges,
                              with_constant_below, with_point_cases, with_pole_cases, with_range_condition,
                              without_redundant_cases)
    # (the sum of z**k*(k + 1)*binomial(n, k) from 2 was the sum of two Piecewise, without a case at z = 0)
    value = joined_cases(_merge_point_cases(value), f, i, a, b)
    value = with_range_condition(with_cases_below_a_bound(value, f, i, a, b), f, i, a, b)
    value = with_pole_cases(value, f, i, a, b, special_values)
    value = with_point_cases(value, f, i, a, b, special_values)
    if special_values:
        value = with_cases_on_reversed_ranges(with_cases_at_zero_powers(value, f, i, a, b), f, i, a, b)
        value = with_cases_at_joint_points(value, f, i, a, b)
    # (the sum of rf(1/2, k)/factorial(k + 1) from 0 to n had cases at n = -2 and n = -3 only, nan below)
    value = with_constant_below(value, f, i, a, b)
    value = _without_undefined_branches(with_cases_at_the_ends(value, f, i, a, b), f, (i, a, b))
    # (the cases of the q-Chu-Vandermonde sum at c = 0, n = 1 and n = 2 had the value of the general branch)
    return without_redundant_cases(value)


def _exponentials_as_powers(f: Expr, i: Symbol) -> Optional[tuple[Expr, dict[Basic, Basic]]]:
    """``f`` with its exponentials of the index written as powers of new
    symbols, with the substitution back: in each term the exponentials
    multiply to ``exp(c*i + d)``, which is ``exp(d)*X**i`` with ``X`` a
    symbol for ``exp(c)`` (``exp(u)**(i + 1)`` is ``exp(u*(i + 1))``, the
    index being an integer); the methods find the sums of the powers and
    not those of the exponentials (sympy/sympy#5953: ``exp(-l1*i -
    l2*j)`` summed over ``j <= i`` and ``i``). ``None`` when ``f`` has no
    such exponential or one whose exponent is not linear in ``i``."""
    from sympy_extras.core.function import diff, expand
    from sympy_extras.functions.elementary.exponential import Exp, exp
    if not any(isinstance(node, Exp) and node.has(i) for node in f.atoms(Exp)) and not any(
            isinstance(node, Pow) and isinstance(node.base, Exp) and node.exp.has(i) for node in f.atoms(Pow)):
        return None
    rule: dict[Basic, Basic] = {}
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and isinstance(node.base, Exp) and node.exp.has(i):
            # (an integer exponent p*i + q, the index being an integer)
            step = diff(node.exp, i)
            if not isinstance(step, Integer) or not isinstance(expand(node.exp - step * i), Integer):
                return None
            rule[node] = exp(_e(node.base.args[0]) * node.exp)
    g = _e(f.xreplace(rule)) if rule else f
    # each exponential exp(c*i + d) as exp(d)*Y**i, a symbol Y for each c
    slopes: dict[Dummy, Expr] = {}
    rule = {}
    for node in g.atoms(Exp):
        if not isinstance(node, Exp) or not node.has(i):
            continue
        exponent = expand(_e(node.args[0]))
        c = diff(exponent, i)
        if c.has(i) or c == ZERO:
            return None
        Y = next((Y for Y, known in slopes.items() if known == c), None)
        if Y is None:
            Y = Dummy('Y')
            slopes[Y] = c
        rule[node] = exp(expand(exponent - c * i)) * Y**i
    g = _e(g.xreplace(rule))
    if g.has(Exp) and any(isinstance(node, Exp) and node.has(i) for node in g.atoms(Exp)):
        return None
    # the powers of the symbols in a term as one power: Y1**i*Y2**i is X**i with X for exp(c1 + c2)
    symbols: dict[Expr, Dummy] = {}
    terms: list[Expr] = []
    for term in Add.make_args(expand(g)):
        slope: Expr = ZERO
        others: list[Expr] = []
        for factor in Mul.make_args(term):
            if isinstance(factor, Pow) and isinstance(factor.base, Dummy) and factor.base in slopes and factor.exp == i:
                slope = slope + slopes[factor.base]
            else:
                others.append(factor)
        if any(Y in factor.free_symbols for factor in others for Y in slopes):
            return None
        if slope == ZERO:
            terms.append(mul(*others))
            continue
        slope = expand(slope)
        if slope not in symbols:
            symbols[slope] = Dummy('X', nonzero=True)
        terms.append(mul(*others) * symbols[slope]**i)
    if not symbols:
        return None
    return add(*terms), {X: exp(c) for c, X in symbols.items()}


#: the longest support of a summand summed term by term by :func:`_finite_support_sum`
_MAX_SUPPORT = 100


def _support(f: Expr, i: Symbol) -> Optional[tuple[int, int]]:
    """``(s0, s1)`` when ``f`` is zero at every integer ``i`` outside ``s0
    <= i <= s1`` and finite at every integer: a product of factors
    ``binomial(N, i + c)`` or ``binomial(N, c - i)``, ``N >= 0`` and ``c``
    integers (zero outside ``0 <= i + c <= N``), the other factors
    polynomials in ``i`` or powers whose base is free of it; ``None``
    otherwise."""
    from sympy_extras.functions.combinatorial.factorials import Binomial
    lo: Optional[int] = None
    hi: Optional[int] = None
    for factor in Mul.make_args(f):
        if i not in factor.free_symbols:
            continue
        if isinstance(factor, Binomial):
            N, j = (_e(arg) for arg in factor.args)
            c = j.subs(i, ZERO)
            slope = (j - c).expand()
            if isinstance(N, Integer) and N.p >= 0 and isinstance(c, Integer) and slope in (i, -i):
                if slope == i:
                    s0, s1 = -c.p, N.p - c.p
                else:
                    s0, s1 = c.p - N.p, c.p
                lo = s0 if lo is None else max(lo, s0)
                hi = s1 if hi is None else min(hi, s1)
                continue
            return None
        if factor.is_polynomial(i):
            continue
        if isinstance(factor, Pow) and i not in factor.base.free_symbols and factor.exp.is_polynomial(i):
            continue
        return None
    if lo is None or hi is None:
        return None
    return (lo, hi)


def _finite_support_sum(f: Expr, limits: Limits) -> Optional[Expr]:
    """The sum of a summand zero outside a finite range of integers
    (:func:`_support`) between symbolic limits: ``T(b) - T(a - 1)``,
    ``T(m)`` the sum from the start of the support to ``m``, a
    ``Piecewise`` of the partial sums, ``0`` below the support and the
    whole sum above it (Karr's convention whatever the order of the
    limits). The conditions compare the limit with integers: the sum is
    over the integers ``k`` with ``a <= k <= b`` also for a limit which
    is not an integer. The sum of ``binomial(6, k)`` from ``0`` to ``m``
    was left unevaluated (sympy/sympy#31943)."""
    from sympy_extras.functions.elementary.piecewise import piecewise
    i, a, b = limits
    if isinstance(a, Integer) and isinstance(b, Integer) or a == oo or b == -oo:
        return None
    support = _support(f, i)
    if support is None:
        return None
    s0, s1 = support
    if s1 < s0:
        return ZERO
    if s1 - s0 > _MAX_SUPPORT:
        return None
    partial: list[Expr] = []
    running: Expr = ZERO
    for k in range(s0, s1 + 1):
        term = _e(f.subs(i, Integer(k)))
        if term.has(NaN, ComplexInfinity):
            return None
        running = running + term
        partial.append(running)

    def T(m: Expr) -> Expr:
        if m == oo:
            return partial[-1]
        if m == -oo:
            return ZERO
        pairs: list[tuple[Expr, Boolean]] = [(ZERO, m < s0)]
        for k in range(s0, s1):
            if partial[k - s0] == pairs[-1][0]:
                pairs[-1] = (pairs[-1][0], m < k + 1)
            else:
                pairs.append((partial[k - s0], m < k + 1))
        if partial[-1] == pairs[-1][0]:
            pairs[-1] = (pairs[-1][0], true)
        else:
            pairs.append((partial[-1], true))
        return piecewise(*pairs)
    return _e(T(b) - T(a - ONE))


def _dixon_sum(f: Expr, i: Symbol) -> Optional[Expr]:
    """Dixon's identity: the sum over every integer ``i`` of
    ``(-1)**i*binomial(a + b, a + i)*binomial(b + c, b + i)*binomial(c + a,
    c + i)`` is ``gamma(a + b + c + 1)/(gamma(a + 1)*gamma(b + 1)*gamma(c +
    1))`` for nonnegative ``a``, ``b``, ``c`` (sympy/sympy#31275 V302: it
    was two hypergeometric functions at 1). ``None`` for another
    summand."""
    from itertools import permutations

    from sympy_extras.core.function import expand
    from sympy_extras.functions.combinatorial.factorials import Binomial, factorial
    constant: Expr = ONE
    sign: Expr = ONE
    pairs: list[tuple[Expr, Expr]] = []
    for factor in Mul.make_args(f):
        if isinstance(factor, Binomial):
            upper, lower = _e(factor.args[0]), _e(factor.args[1])
            if upper.has(i):
                return None
            shift = expand(lower - i)
            if shift.has(i):
                # binomial(n, m - i) = binomial(n, n - m + i)
                shift = expand(upper - lower - i)
            if shift.has(i):
                return None
            pairs.append((upper, shift))
        elif factor.has(i):
            sign = sign * factor
        else:
            constant = constant * factor
    if len(pairs) != 3 or i.is_integer is not True and any(p.free_symbols & {i} for _, p in pairs):
        return None
    if not isinstance(sign, Pow) or sign.base != Integer(-1):
        return None
    left = expand(sign.exp - i)
    if left.has(i):
        left = expand(sign.exp + i)
    if left.has(i):
        return None
    for (n1, a), (n2, b), (n3, c) in permutations(pairs):
        if expand(n1 - a - b) == ZERO and expand(n2 - b - c) == ZERO and expand(n3 - c - a) == ZERO \
                and all(p.is_extended_nonnegative is True and p.is_finite is True for p in (a, b, c)):
            value = factorial(expand(a + b + c)) / (factorial(a) * factorial(b) * factorial(c))
            return constant * _e(Integer(-1)**left) * value
    return None


#: the largest lower index of a binomial coefficient written as a polynomial of its upper one
_POLYNOMIAL_BINOMIALS = 8


def _binomials_as_polynomials(f: Expr, i: Symbol) -> Expr:
    """``f`` with each ``binomial(u, j)``, ``u`` with the index ``i`` and
    ``j`` an integer from 1 to :data:`_POLYNOMIAL_BINOMIALS`, written as
    the polynomial ``u*(u - 1)*...*(u - j + 1)/j!``, which it is for every
    ``u``. Gosper's algorithm divided by the zeros of the binomial: the
    sum of ``binomial(k, 3)*x**k`` from 0 to ``n`` had the factor
    ``binomial(n, 3)/(n*(n - 1)*(n - 2))``, which was ``nan`` at ``n =
    2``, where the sum is 0 (and took a minute)."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.functions.combinatorial.factorials import Binomial, ff, factorial
    rules: dict[Basic, Basic] = {}
    for node in preorder_traversal(f):
        if not isinstance(node, Binomial) or node in rules:
            continue
        u, j = (_e(arg) for arg in node.args)
        if isinstance(j, Integer) and 1 <= j.p <= _POLYNOMIAL_BINOMIALS and i in u.free_symbols:
            rules[node] = (ff(u, j).expand(func=True) / factorial(j)).expand()
    return _e(f.xreplace(rules)) if rules else f


def _summed_whole(f: Expr, limits: Limits) -> Optional[Expr]:
    """The sum of ``f`` before it is expanded into its terms: two terms
    which telescope, a hypergeometric term with factorials, binomials,
    gamma functions or a sign ``(-1)**k`` by Gosper's algorithm (over a
    finite range); ``None`` otherwise. Not SymPy's: the expanded terms
    are summed one by one, each as a hypergeometric series, and the sum of
    ``-k*rf(a, k)/k! + (k + 1)*rf(a, k + 1)/(k + 1)!`` from 0 to ``n``
    took minutes, that of ``(-1)**k*(2*k + a + 1)/((k + a)*(k + a +
    1))`` 90 seconds."""
    i, a, b = limits
    if isinstance(f, Add) and len(f.args) == 2:
        L, R = _two_terms(f)
        telescoped = telescopic(L, R, limits)
        if telescoped is not None:
            return telescoped
    if _infinite_part(a) or _infinite_part(b) or not _combinatorial_or_alternating(f, i) \
            or f.is_hypergeometric(i) is not True:
        return None
    return _gosper_sum(f, f, limits)


def _combinatorial_or_alternating(f: Expr, i: Symbol) -> bool:
    """Whether ``f`` has a factorial, binomial, rising or falling
    factorial or gamma function of ``i``, or a power of a negative number
    with ``i`` in the exponent and a denominator with ``i``."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.core.power import Pow
    from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, FallingFactorial, RisingFactorial
    from sympy_extras.functions.special.gamma_functions import Gamma
    for node in preorder_traversal(f):
        if isinstance(node, (Binomial, Factorial, FallingFactorial, RisingFactorial, Gamma)) and node.has(i):
            return True
        if isinstance(node, Pow) and _e(node.args[1]).has(i) and _e(node.args[0]).is_negative is True:
            # (a rational function times the sign: a power alone, (-1)**(2*k), is a geometric sum)
            return f.as_numer_denom()[1].has(i)
    return False


def _without_undefined_branches(value: Expr, f: Expr, limits: Limits) -> Expr:
    """``value`` with the unevaluated sum for each of its branches (all of
    it if it is no ``Piecewise``) which has ``zoo`` or ``nan`` among its
    terms, for upper limits which are symbols: the sum of ``1/(k*(k -
    1))`` from 1 to ``n`` was ``zoo - 1/n``, also at ``n = 0``, the empty
    sum; that of ``a**k`` from -1 to ``n`` had the branch ``zoo +
    0**(n + 1)`` at ``a = 0``, also at ``n = -2``. The infinite sums are
    left alone."""
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    low, high = limits[1], limits[2]
    if (isinstance(low, Integer) and isinstance(high, Integer)) or _infinite_part(low) or _infinite_part(high):
        # (and the infinite sums: nan for the divergent Sum(k, (k, -oo, oo)) as in SymPy)
        return value
    left = sum_(f, limits)

    def undefined(e: Basic) -> bool:
        # (outside the inner Piecewise, whose undefined branches may never be taken)
        if isinstance(e, (NaN, ComplexInfinity)):
            return True
        return not isinstance(e, Piecewise) and any(undefined(arg) for arg in e.args)
    if isinstance(value, Piecewise):
        return piecewise(*[(left if undefined(pair.expr) else pair.expr, pair.cond) for pair in value.args])
    return left if undefined(value) else value


def _infinite_part(e: Expr) -> bool:
    """Whether ``e`` has an infinity."""
    return e.has(Infinity, NegativeInfinity, ComplexInfinity)


# PORTED FROM SYMPY: sympy/concrete/summations.py:eval_sum_direct
def eval_sum_direct(expr: Expr, limits: Limits) -> Optional[Expr]:
    """A definite sum term by term (the factors and terms free of the
    index taken out first)."""
    from sympy_extras.polys.partfrac import apart
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    i, a, b = limits
    dif = b - a
    if isinstance(expr, Mul):
        without_i, with_i = expr.as_independent(i)
        if without_i != 1:
            s = eval_sum_direct(with_i, (i, a, b))
            if s:
                r = without_i * s
                if not isinstance(r, NaN):
                    return r
        else:
            L, R = _two_terms(expr)
            if not L.has(i):
                sR = eval_sum_direct(R, (i, a, b))
                if sR:
                    return L * sR
            if not R.has(i):
                sL = eval_sum_direct(L, (i, a, b))
                if sL:
                    return sL * R
    try:
        expr = apart(expr, i)
    except (PolynomialError, CoercionFailed, ValueError):
        pass  # our apart refuses a coefficient domain it does not take
    if isinstance(expr, Add):
        without_i, with_i = expr.as_independent(i)
        if without_i != 0:
            s = eval_sum_direct(with_i, (i, a, b))
            if s:
                r = without_i * (dif + 1) + s
                if not isinstance(r, NaN):
                    return r
        else:
            L, R = _two_terms(expr)
            lsum = eval_sum_direct(L, (i, a, b))
            rsum = eval_sum_direct(R, (i, a, b))
            if lsum is not None and rsum is not None:
                r = lsum + rsum
                if not isinstance(r, NaN):
                    return r
    assert isinstance(dif, Integer)
    return add(*[_e(expr.subs(i, a + j)) for j in range(dif.p + 1)])


# PORTED FROM SYMPY: sympy/concrete/summations.py:eval_sum_symbolic
def eval_sum_symbolic(f: Expr, limits: Limits) -> Optional[Expr]:
    """A sum by the symbolic methods: linearity, telescoping, powers of
    the index, geometric sums, Gosper's algorithm, the hypergeometric and
    residue methods, the factored summand."""
    from sympy_extras.core.relational import eq
    from sympy_extras.functions.combinatorial.numbers import bernoulli, harmonic
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.polys.partfrac import apart
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import factor
    from sympy_extras.simplify.powsimp import powsimp
    f_orig = f
    i, a, b = limits
    if not f.has(i):
        return f * (b - a + 1)
    divergent = _divergent_polynomial(f, limits)
    if divergent is not None:
        return divergent
    if isinstance(f, Mul):
        without_i, with_i = f.as_independent(i)
        if without_i != 1:
            s = eval_sum_symbolic(with_i, (i, a, b))
            if s:
                r = without_i * s
                if not isinstance(r, NaN):
                    return r
        else:
            L, R = _two_terms(f)
            if not L.has(i):
                sR = eval_sum_symbolic(R, (i, a, b))
                if sR:
                    return L * sR
            if not R.has(i):
                sL = eval_sum_symbolic(L, (i, a, b))
                if sL:
                    return sL * R
    try:
        f = apart(f, i)
    except (PolynomialError, CoercionFailed, ValueError):
        pass  # our apart refuses a coefficient domain it does not take
    if isinstance(f, Add):
        L, R = _two_terms(f)
        lrsum = telescopic(L, R, (i, a, b))
        if lrsum:
            return lrsum
        without_i, with_i = f.as_independent(i)
        if without_i != 0:
            s = eval_sum_symbolic(with_i, (i, a, b))
            if s:
                r = without_i * (b - a + 1) + s
                if not isinstance(r, NaN):
                    return r
        else:
            lsum = eval_sum_symbolic(L, (i, a, b))
            rsum = eval_sum_symbolic(R, (i, a, b))
            if lsum is not None and rsum is not None:
                r = lsum + rsum
                # (two divergent parts whose infinities do not cancel by numbers: the partial fractions of a
                # convergent sum, A/(n + 1) - A/(n + 5/2) with a symbolic A, were summed to oo*(10/9 - 4*a/9)
                # + oo*(8*a/9 - 20/9) + ...; SymPy has the same)
                if not isinstance(r, NaN) and not (_infinite_part(lsum) and _infinite_part(rsum)
                                                   and not isinstance(r, (Infinity, NegativeInfinity, ComplexInfinity))):
                    return r
    nw = Wild('n')
    result = f.match(i**nw)
    if result is not None:
        n = _e(result[nw])
        if isinstance(n, Integer):
            if n.p >= 0:
                if isinstance(b, Infinity) and not isinstance(a, NegativeInfinity):
                    return oo
                if isinstance(a, NegativeInfinity) and not isinstance(b, Infinity):
                    # (not SymPy's oo for the odd powers too, sympy/sympy#31288 S2)
                    return oo if n.p % 2 == 0 else NegativeInfinity()
                return ((bernoulli(n + 1, b + 1) - bernoulli(n + 1, a)) / (n + 1)).expand()
            if isinstance(a, Integer) and a.p >= 1:
                if n.p == -1:
                    return harmonic(b) - harmonic(a - 1)
                return harmonic(b, abs(n.p)) - harmonic(a - 1, abs(n.p))
    if not (a.has(Infinity) or a.has(NegativeInfinity) or b.has(Infinity) or b.has(NegativeInfinity)):
        c1, c2, c3 = Wild('c1', exclude=[i]), Wild('c2', exclude=[i]), Wild('c3', exclude=[i])
        wexp = Wild('wexp')
        e = powsimp(f).match(c1**wexp)
        if e is not None and c1 not in e:
            # a summand equal to 1 matches with wexp = 0 and c1 left free
            # (SymPy's subs leaves c1 and finds q = 1); it raised KeyError
            e[c1] = ONE
        if e is not None and (_e(e[c1]).is_zero is True or _e(e[c1]).is_infinite is True):
            # zoo**k is 1 at k = 0 and zoo after: no geometric sum (it was 0)
            e = None
        if e is not None:
            exponent = _e(e.pop(wexp))
            e_exp = exponent.expand().match(c2 * i + c3)
            if e_exp is not None:
                e.update(e_exp)
                p = _e((c1**c3).subs(e))
                q = _e((c1**c2).subs(e))
                r = p * (q**a - q**(b + 1)) / (1 - q)
                l_ = p * (b - a + 1)
                return piecewise((l_, eq(q, ONE)), (r, True))
        gosper = _gosper_sum(f, f_orig, limits)
        if gosper is not None:
            return gosper
    h = eval_sum_hyper(f_orig, (i, a, b))
    if h is not None:
        return h
    # (not SymPy's, summation round task SA: eval_sum_residue, the cotangents of complex poles in real functions)
    from .rational import residue_sum
    rr = residue_sum(f_orig, i, a, b)
    if rr is not None:
        return rr
    factored = factor(f_orig)
    if factored != f_orig:
        return eval_sum_symbolic(factored, (i, a, b))
    return None


def _divergent_polynomial(f: Expr, limits: Limits) -> Optional[Expr]:
    """The sum of a polynomial in the index with a leading coefficient of
    known sign over a range with an infinite bound, by the sign of the
    leading term there (``k**3 + k**2`` from ``-oo`` is ``-oo``, whose two
    terms diverge to infinities of different signs); ``None`` for another
    summand and when the two ends of ``(-oo, oo)`` have different signs."""
    i, a, b = limits
    left, right = isinstance(a, NegativeInfinity), isinstance(b, Infinity)
    if not (left or right) or isinstance(a, Infinity) or isinstance(b, NegativeInfinity) \
            or f.is_polynomial(i) is not True:
        return None
    try:
        p = _UPoly.of(f, i)
    except ValueError:
        return None
    if p.degree() < 1 or not all(c.is_finite is True for c in (p.nth(j) for j in range(p.degree() + 1))):
        return None
    odd = p.degree() % 2 == 1
    if left and right and odd:
        return None
    if p.lc().is_positive is True:
        return NegativeInfinity() if left and odd else oo
    if p.lc().is_negative is True:
        return oo if left and odd else NegativeInfinity()
    return None


def _gosper_sum(f: Expr, f_orig: Expr, limits: Limits) -> Optional[Expr]:
    """The sum of ``f`` (the summand ``f_orig`` before its partial
    fractions) by Gosper's algorithm, with the cases of the poles of the
    certificate and of the denominator of the value in the parameters;
    ``None`` when ``f`` is not Gosper-summable."""
    from sympy_extras.core.relational import Eq
    from sympy_extras.core.sorting import ordered
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import denom
    from .gosper import gosper_definite, gosper_term
    i, a, b = limits
    certificate = gosper_term(f, i)
    gr = gosper_definite(f, certificate, (i, a, b)) if certificate is not None else None
    cases = _certificate_cases(f_orig, certificate, gr, limits) if certificate is not None and gr is not None \
        else []
    if isinstance(gr, (Mul, Add)):
        non_limit = gr.free_symbols - (a.free_symbols | b.free_symbols)
        den = denom(together(gr))
        den_sym = non_limit & den.free_symbols
        args: list[tuple[Expr, Boolean]] = []
        for v in ordered(list(den_sym)):
            assert isinstance(v, Symbol)
            try:
                sols = _solve(den, v)
            except NotImplementedError:
                continue
            # (not SymPy's, which takes the first solution only: k*binomial(a, k)/binomial(n, k) summed from 1
            # to n has the denominator (a - n - 2)*(a - n - 1), and the value was nan on a = n + 2)
            for sol in sols:
                inner = sum_(_e(f_orig.subs(v, sol)), limits)
                at = sum_doit(inner) if isinstance(inner, Sum) else inner
                if not at.has(NaN, ComplexInfinity):  # (not SymPy's: a term 1/0 at the point)
                    args.append((at, Eq(v, sol)))
            break
        args.append((gr, true))
        return piecewise(*(cases + args))
    if gr is not None and not isinstance(gr, NaN):
        return piecewise(*(cases + [(gr, true)])) if cases else gr
    return None


def _certificate_cases(f: Expr, certificate: Expr, value: Expr, limits: Limits) -> list[tuple[Expr, Boolean]]:
    """The cases of the isolated values of the parameters at which the
    Gosper certificate of ``f`` has a pole, where the telescoped ``value``
    need not hold: ``(-1)**j*binomial(k, j)`` has the certificate
    ``-j/k``, and the sum over ``0 <= j <= k`` is ``0`` but for ``k = 0``,
    where it is ``1`` (issue #75). For each factor of the denominator of
    the certificate free of the index and each of its symbols, the
    solutions the facts of the symbol allow get a case, the sum computed
    again there; a case whose value is that of ``value`` at the point is
    left out. Not SymPy's: its ``Sum.doit`` gives ``0``."""
    from sympy_extras.core.relational import Eq
    from sympy_extras.core.sorting import ordered
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import factor_list
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import denom
    i, a, b = limits
    den = denom(together(certificate))
    if not den.free_symbols - {i}:
        return []
    try:
        _, factors = factor_list(den)
    except (PolynomialError, CoercionFailed):
        return []
    cases: list[tuple[Expr, Boolean]] = []
    seen: set[tuple[Symbol, Expr]] = set()
    for fac, _multiplicity in factors:
        if fac.has(i) or not fac.free_symbols:
            continue
        for v in ordered(list(fac.free_symbols)):
            assert isinstance(v, Symbol)
            try:
                sols = _solve(fac, v)
            except NotImplementedError:
                continue
            for r in sols:
                if (v, r) in seen or not _allowed_value(v, r):
                    continue
                seen.add((v, r))
                point = {v: r}
                inner = sum_(_e(f.subs(point)), (i, _e(a.subs(point)), _e(b.subs(point))))
                at = sum_doit(inner) if isinstance(inner, Sum) else inner
                if isinstance(at, Sum) or at.has(NaN, ComplexInfinity):
                    continue  # (zoo: a term 1/0 at the point)
                generic = _e(value.subs(point))
                if not generic.has(NaN) and (at - generic).expand() == 0:
                    continue
                cases.append((at, Eq(v, r)))
            break
    return cases


def _merge_point_cases(value: Expr) -> Expr:
    """``value`` with its ``Piecewise`` subexpressions of point cases
    (conditions ``Eq(v, c)``, ``v`` a symbol and ``c`` a number, then
    ``True``) merged into one ``Piecewise`` outside: the terms of an
    expanded summand each bring their cases of :func:`_certificate_cases`
    (``k**3*Piecewise((1, Eq(k, 0)), (0, True)) - 8*Piecewise(...)``), the
    sum has one case per point, the value computed there, and none where
    it agrees with the generic value. ``value`` itself otherwise."""
    from sympy_extras.core.relational import Equality, Eq
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    if isinstance(value, Piecewise) or not value.has(Piecewise):
        return value
    points: list[tuple[Symbol, Expr]] = []
    pieces = [p for p in value.atoms(Piecewise) if isinstance(p, Piecewise)]
    generic_rule: dict[Basic, Basic] = {}
    for pw in pieces:
        pairs = pw.args
        if pairs[-1].cond is not true:
            return value
        for pair in pairs[:-1]:
            cond = pair.cond
            if not isinstance(cond, Equality):
                return value
            v, c = cond.args
            if not isinstance(v, Symbol) or not isinstance(c, Expr) or not c.is_number or pair.expr.has(Piecewise):
                return value
            if (v, c) not in points:
                points.append((v, c))
        generic_rule[pw] = pairs[-1].expr
    generic = _e(value._xreplace_evaluated(generic_rule))
    if generic.has(Piecewise):
        return value
    cases: list[tuple[Expr, Boolean]] = []
    for v, c in points:
        at = _e(value.subs(v, c))
        if at.has(Piecewise) or at.has(NaN):
            return value
        if (at - _e(generic.subs(v, c))).expand() != 0:
            cases.append((at, Eq(v, c)))
    return piecewise(*(cases + [(generic, true)]))


def _allowed_value(v: Symbol, r: Expr) -> bool:
    """Whether the facts of ``v`` allow the value ``r`` (not refuted)."""
    if v.is_integer is True and r.is_integer is False:
        return False
    if v.is_real is True and r.is_real is False:
        return False
    refuted = ((v.is_nonnegative, r.is_negative), (v.is_positive, r.is_nonpositive),
               (v.is_nonpositive, r.is_positive), (v.is_negative, r.is_nonnegative))
    return not any(fact is True and test is True for fact, test in refuted)


Condition = Union[bool, Boolean]


def _cond(c: Condition) -> Boolean:
    from sympy_extras.core.logic import false
    if isinstance(c, bool):
        return true if c else false
    return _without_moduli_in_denominators(c)


def _without_moduli_in_denominators(c: Boolean) -> Boolean:
    """The condition of convergence of a series in ``1/z`` with its
    relations multiplied by their denominators: ``1/Abs(z) < 1`` as
    ``Abs(z) > 1`` and ``Ne(1/z, -1)`` as ``Ne(z, -1)``, which have a
    truth value at ``z = 0`` too (``zoo < 1`` raises ``TypeError``)."""
    from sympy_extras.core.relational import Le, Lt, Ne, le, lt, ne
    rule: dict[Basic, Basic] = {}
    for relation in c.atoms(Lt, Le, Ne):
        if not isinstance(relation, (Lt, Le, Ne)) or not isinstance(relation.rhs, Integer) or relation.rhs == 0:
            continue
        numerator, denominator = relation.lhs.as_numer_denom()
        if not denominator.free_symbols:
            continue
        if isinstance(relation, Ne):
            rule[relation] = ne(denominator*relation.rhs, numerator)
        elif denominator.is_extended_nonnegative is True:
            rule[relation] = (lt if isinstance(relation, Lt) else le)(numerator, denominator*relation.rhs)
    replaced = c.xreplace(rule) if rule else c
    return replaced if isinstance(replaced, Boolean) else c


# PORTED FROM SYMPY: sympy/concrete/summations.py:_eval_sum_hyper
#: the terms 0 at the start of a series looked at before its term is simplified
_LEADING_ZEROS = 64


def _eval_sum_hyper(f: Expr, i: Symbol, a: Expr) -> Optional[tuple[Expr, Condition]]:
    """The sum of ``f`` from ``a`` to ``oo`` as a hypergeometric function
    expanded, with its condition of convergence; ``None`` when ``f`` is not
    a hypergeometric term of the needed form."""
    from sympy_extras.core.numbers import Float
    from sympy_extras.functions.special.hyper import Hyper, hyper
    from sympy_extras.polys.polytools import factor
    from sympy_extras.simplify.gammasimp import combsimp
    from sympy_extras.simplify.hyperexpand import hyperexpand
    from sympy_extras.simplify.radsimp import fraction
    from sympy_extras.simplify.simplify import nsimplify, simplify
    from .gosper import hypersimp, _UPoly
    if a != 0:
        # (a new index which is only nonnegative: the index of the sum from a = 1 is positive, and its assumptions
        # simplified the ratio of the terms from 0: binomial(2, k + 2)/binomial(2, k + 1) is 0 for k >= 1, and the sum
        # of x**k*binomial(2, k) from 1 was 2*x instead of 2*x + x**2)
        j = Dummy(i.name, integer=True, nonnegative=True)
        return _eval_sum_hyper(_e(f.subs(i, j + a)), j, ZERO)
    if _e(f.subs(i, ZERO)) == 0:
        # not SymPy's, which shifts by one and simplifies the term at each
        # step: the first term which is not 0 is looked for at the integers
        # (a term 0 at every one of them, rf(0, k), made the recursion run
        # for minutes)
        for first in range(1, _LEADING_ZEROS + 1):
            if _e(f.subs(i, Integer(first))) != 0:
                return _eval_sum_hyper(_e(f.subs(i, i + first)), i, ZERO)
        if simplify(_e(f.subs(i, Dummy('i', integer=True, positive=True)))) == 0:
            return ZERO, True
        return None
    hs = hypersimp(f, i)
    if hs is None:
        return None
    if isinstance(hs, Float):
        hs = nsimplify(hs)
    numer, denom = fraction(factor(hs))
    top, topl = _coeff_mul(numer, i)
    bot, botl = _coeff_mul(denom, i)
    ab: list[Expr] = [top, bot]
    params: list[list[Expr]] = [[], []]
    for k, facs in enumerate((topl, botl)):
        for fac in facs:
            multiplicity = 1
            if fac.is_Pow:
                exponent = _e(fac.args[1])
                if not isinstance(exponent, Integer):
                    return None
                multiplicity = exponent.p
                fac = _e(fac.args[0])
            try:
                p = _UPoly.of(fac, i)
            except ValueError:
                return None
            if p.degree() != 1:
                return None
            m, n = p.nth(1), p.nth(0)
            ab[k] = ab[k] * m**multiplicity
            params[k] += [n / m] * multiplicity
    ap = params[0] + [ONE]
    bq = params[1]
    x = ab[0] / ab[1]
    h = hyper(ap, bq, x)
    statement: Condition = h.convergence_statement if isinstance(h, Hyper) else True
    head = _e(combsimp(f, generic=True).subs(i, ZERO))
    if head == 0 and _e(f.subs(i, ZERO)).is_number:
        # (not the first term of the summand simplified for a generic index where it is 0 and the term is a number
        # which is not: binomial(k - 1, k) is 0 for k >= 1, and its sum from 0 was 0 instead of its first term
        # binomial(-1, 0) = 1; a first term with a parameter, binomial(n, n + 1) in a tail, stays generic, see
        # _under_the_condition)
        head = _e(f.subs(i, ZERO))
    return head * hyperexpand(h), statement


def _coeff_mul(e: Expr, x: Symbol) -> tuple[Expr, list[Expr]]:
    """SymPy's ``e.as_coeff_mul(x)``: the factors free of ``x`` and the
    others."""
    factors = [a for a in (e.args if isinstance(e, Mul) else (e,)) if isinstance(a, Expr)]
    if not isinstance(e, Mul):
        return (ONE, [e]) if e.has(x) else (e, [])
    return mul(*[a for a in factors if not a.has(x)]), [a for a in factors if a.has(x)]


def _count_illegal(e: Expr) -> int:
    """SymPy's count of ``oo``, ``-oo``, ``zoo`` and ``nan`` in ``e``."""
    from sympy_extras.core.basic import preorder_traversal
    return sum(1 for node in preorder_traversal(e)
               if isinstance(node, (Infinity, NegativeInfinity, ComplexInfinity, NaN)))


def _short_sum_cases(f: Expr, i: Symbol, a: Expr, b: Expr, closed: Expr, cond: Boolean) -> list[tuple[Expr, Boolean]]:
    """The cases of the sum of ``f`` from ``a`` to ``b`` at the values
    of a symbol of ``b`` with ``b = a - 1, a - 2, a - 3`` where the
    closed form ``closed`` (valid under ``cond``) is shown not to have
    the value of the sum (it is not a number there, or has another
    numerical value at sample values of the symbols), 0 for ``b = a - 1``
    and ``-(f(b + 1) + ... +
    f(a - 1))`` below (Karr's convention).

    The closed form is the difference of two series expanded by
    ``hyperexpand``, the second one with ``b`` in its parameters, and an
    expansion is one for generic parameters: that of ``hyper((1,), (n +
    2,), x)`` is ``(n + 1)*x**(-n - 1)*exp(x)*lowergamma(n + 1, x)``, which
    is not ``exp(x)`` at ``n = -1``, so that ``Sum(x**i/factorial(i), (i,
    0, n))`` was ``exp(x)`` at ``n = -1`` (SymPy's too), an empty sum."""
    from sympy_extras.core.function import diff, expand
    from sympy_extras.core.logic import false
    from sympy_extras.core.numbers import Rational
    from sympy_extras.core.relational import eq
    from sympy_extras.core.sorting import default_sort_key
    cases: list[tuple[Expr, Boolean]] = []
    symbols = sorted((s for s in b.free_symbols if s != i), key=default_sort_key)
    for below in range(3):
        length = expand(b - a + 1 + below)
        for s in symbols:
            slope = diff(length, s)
            if not isinstance(slope, Rational) or slope.p == 0:
                continue
            point = expand(s - length/slope)
            if s in point.free_symbols:
                continue
            if s.is_integer is True and point.is_integer is False:
                break
            where = eq(s, point)
            if where is false or cond.subs(s, point) is false:
                break
            # (also the s of the summand, and of the lower limit)
            value = _e((-add(*[_e(f.subs(i, a - t)) for t in range(1, below + 1)])).subs(s, point))
            at_point = _e(closed.subs(s, point))
            if _count_illegal(value) == 0 and at_point != value and expand(at_point - value) != 0 \
                    and _numerically_different(at_point, value):
                cases.append((value, where))
            break
    return cases


def _numerically_different(u: Expr, v: Expr) -> bool:
    """Whether ``u`` is not a number (``nan``, an infinity) or the two
    expressions have different reliable numerical values at a sample
    point of their symbols (integers for the symbols which are
    integers); ``False`` when no values are found: the closed form of a
    sum is kept where it is not shown to be wrong."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.core.numbers import Rational
    from sympy_extras.core.sorting import default_sort_key
    if _count_illegal(u) > 0:
        return True
    symbols = sorted(u.free_symbols | v.free_symbols, key=default_sort_key)
    for start in (3, 8):
        values: dict[Symbol, Expr] = {}
        for index, s in enumerate(symbols):
            values[s] = Integer(start + 2*index) if s.is_integer is True else Rational(7*(start + index) + 2, 5)
        first, second = reliable_complex(u, 25, values), reliable_complex(v, 25, values)
        if first is not None and second is not None and abs(first - second) > 1e-12*max(1.0, abs(first), abs(second)):
            return True
    return False


def eval_sum_hyper(f: Expr, limits: Limits) -> Optional[Expr]:
    """The sum of a hypergeometric term by :func:`_hyperexpanded_sum`,
    checked (:mod:`sympy_extras.concrete._sum_checks`): SymPy's is ``nan``
    for ``Sum(1/((k + 1/2)*(k + 2)), (k, 0, oo))``."""
    from ._sum_checks import checked_closed_form, with_regular_gammas, with_rising_factorials
    i, a, b = limits
    if f.is_hypergeometric(i) is False or isinstance(b - a, Integer):
        return None
    if isinstance(a, NegativeInfinity):
        return _hyperexpanded_sum(f, limits)
    closed = checked_closed_form(f, i, a, b, _hyperexpanded_sum(f, limits))
    if closed is None:
        return None
    # (not SymPy's: the quotients of gamma functions at integers as factorials and binomials, gamma(2*n + 1)/
    # gamma(n + 1)**2 as binomial(2*n, n), concrete.presentation)
    from .presentation import combinatorial_form
    return combinatorial_form(with_rising_factorials(with_regular_gammas(closed, b), b))


def _under_the_condition(head: Expr, tail: Expr, b: Expr, of_head: Boolean, cond: Boolean) -> tuple[Expr, Boolean]:
    """``head - tail`` (the series from the lower limit and from ``b +
    1``) and its condition ``cond``; the head alone for ``n >= 0``, on its
    own condition ``of_head``, when the tail vanishes for the nonnegative
    values of an integer symbol ``n`` of ``b``.

    The factor ``binomial(n, n + 1)`` is 0 for ``n >= 0`` and 1 for ``n =
    -1``: it stayed in the sum of ``(-1)**k*binomial(n, k)/(k + z)`` for
    an integer ``n`` of unknown sign, which was ``nan`` at ``z = -4``,
    ``n = 3``."""
    from sympy_extras.core.logic import BooleanFalse, and_
    from sympy_extras.core.sorting import default_sort_key
    for s in sorted((s for s in b.free_symbols if isinstance(s, Symbol)), key=default_sort_key):
        if s.is_integer is not True or s.is_nonnegative is not None:
            continue
        if _e(tail.subs(s, Dummy(s.name, integer=True, nonnegative=True))) == 0:
            if isinstance(of_head.subs(s, Dummy(s.name, integer=True, negative=True)), BooleanFalse):
                return head, of_head
            n = Dummy(s.name, integer=True, nonnegative=True)
            holds = of_head.subs(s, n).subs(n, s)
            return head, and_(holds, s >= 0) if isinstance(holds, Boolean) else cond
    return head - tail, cond


def _tail_from(f: Expr, i: Symbol, start: Expr, parametric: bool = False) -> Boolean:
    """The condition on the symbols of ``start`` under which the series
    of ``f`` from ``start``, written by the ratio of its consecutive terms
    from the first one (:func:`_eval_sum_hyper`), is the sum of its terms:
    no pole of the ratio ``f(i + 1)/f(i)`` at an integer ``i >= start``,
    where a term ``0`` may be followed by nonzero ones. The ratio of
    ``binomial(n, k)**2/2**k`` has its pole at ``k = -1``: the series from
    ``n``, ``binomial(n, n)**2/2**n``, is the sum from ``n`` for ``n >=
    -1`` only, and the sum from 0 to ``n - 1``, ``hyper((-n, -n), (1,),
    1/2) - binomial(n, n)**2/2**n``, was ``104`` at ``n = -3`` instead of
    0 (Karr's convention, the terms at negative ``k`` being 0). For a
    number ``start`` ``false`` when a term from ``start`` to the pole is
    not 0 (the leading zeros are skipped): the series of ``(k - 10)/((k -
    1)*k*(k + 2))`` from 2 ends at its zero ``k = 10``, and the sum to
    ``oo`` was ``-76/55``, that of the terms from 2 to 9, instead of
    ``-4/3``. With ``parametric`` (a finite sum, whose terms beyond a pole
    of the term are not in the range) also the condition that a pole which
    depends on the parameters is not such an integer: the sum of
    ``2**k*k**2*binomial(n, k)/RisingFactorial(a + 1, k)`` from 0 to ``n -
    1`` was 1.7293... at ``a = -2, n = 1``, where it is 0."""
    from sympy_extras.core.logic import and_, false, not_
    from ._sum_checks import integer_in_range
    from sympy_extras.core.relational import ge, gt
    from sympy_extras.polys.polytools import factor
    from sympy_extras.simplify.radsimp import fraction
    from .gosper import hypersimp, _UPoly
    if start.free_symbols and not any(s.is_integer is True for s in start.free_symbols):
        return true
    ratio = hypersimp(f, i)
    if ratio is None:
        return true
    holds: list[Boolean] = []
    factorial_zeros = _rising_factorial_zeros(f, i) if parametric else []
    denominator = fraction(factor(ratio))[1]
    for fac in (denominator.args if isinstance(denominator, Mul) else (denominator,)):
        if not isinstance(fac, Expr):
            continue
        if fac.is_Pow:
            fac = _e(fac.args[0])
        if not fac.has(i):
            continue
        try:
            p = _UPoly.of(fac, i)
        except ValueError:
            continue
        if p.degree() != 1:
            continue
        pole = -p.nth(0)/p.nth(1)
        if parametric and pole.free_symbols and not pole.has(i):
            # (only the zeros of the rising factorials in the denominator: a pole of the term itself, k + z in its
            # denominator, has the cases of with_pole_cases, and 1/factorial(b + k) is 0 before the pole)
            if not any((pole - r).expand() == 0 for r in factorial_zeros):
                continue
            try:
                holds.append(not_(integer_in_range(pole, pole, start, Infinity())))
            except TypeError:
                pass
            continue
        if not isinstance(pole, Integer):
            continue
        # (the first index past the pole is a start which is no longer reached: start > pole)
        length = (start - pole).expand()
        if isinstance(length, Integer):
            if length.p < 1 and (-length.p > 60 or any(
                    _e(f.subs(i, start + j)).is_zero is not True for j in range(-length.p + 1))):
                return false
            continue
        symbols = [s for s in length.free_symbols if isinstance(s, Symbol)]
        if len(symbols) == 1 and length.diff(symbols[0]) == 1 and symbols[0].is_integer is True:
            holds.append(ge(symbols[0], (symbols[0] - length + 1).expand()))
        else:
            holds.append(gt(length, ZERO))
    return and_(*holds)


def _rising_factorial_zeros(f: Expr, i: Symbol) -> list[Expr]:
    """The poles ``-c - d`` of the ratio of consecutive terms of ``f`` which
    come from a factor ``RisingFactorial(c, i + d)`` of its denominator
    (``c`` free of ``i``): past them the factor is 0 when ``c`` is a
    nonpositive integer."""
    from sympy_extras.functions.combinatorial.factorials import RisingFactorial
    zeros: list[Expr] = []
    for term in Add.make_args(f):
        for factor in Mul.make_args(term):
            base, exponent = factor.as_base_exp()
            if not isinstance(base, RisingFactorial) or not isinstance(exponent, Integer) or exponent.p >= 0:
                continue
            c, m = _e(base.args[0]), _e(base.args[1])
            if c.has(i) or m.diff(i) != 1:
                continue
            zeros.append((-c - (m - i)).expand())
    return zeros


def _no_zero_inside(f: Expr, i: Symbol, a: Expr, b: Expr) -> Boolean:
    """The condition on the parameters under which no zero of a factor
    linear in ``i`` of the numerator of ``f`` which depends on them is an
    integer from ``a`` to ``b``: the series by the ratio of the terms ends
    there (:func:`_tail_from`), and a zero beyond ``b`` ends the series of
    the tail too. The sum of ``(k*(a - 2) + 5/4)/((a + k)*(k + 2)*(a + k +
    1))`` from 0 to ``oo`` was ``10/21`` at ``a = 3/4``, where the term is
    0 at ``k = 1``, instead of 0.2295907547..."""
    from sympy_extras.core.logic import and_, not_
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polytools import factor_list
    from sympy_extras.polys.rationaltools import together
    from ._sum_checks import integer_in_range
    from .gosper import _UPoly
    # (the polynomial factors: (a/2)**k*(a + k*(a - 2) + 2) is 0 at k = 3 for a = 1)
    numerator = mul(*[g for g in Mul.make_args(together(f).as_numer_denom()[0]) if g.is_polynomial(i) is True])
    if not numerator.has(i):
        return true
    try:
        _, factors = factor_list(numerator, i)
    except (PolynomialError, CoercionFailed, NotImplementedError):
        return true
    holds: list[Boolean] = []
    for fac, _ in factors:
        try:
            p = _UPoly.of(fac, i)
        except ValueError:
            continue
        if p.degree() != 1:
            continue
        zero = (-p.nth(0)/p.nth(1)).cancel()
        if not zero.free_symbols or zero.has(i):
            continue
        try:
            holds.append(not_(integer_in_range(zero, zero, a, b)))
        except TypeError:
            continue
    return and_(*holds)


def _difference_of_series(f: Expr, i: Symbol, a: Expr, b: Expr) -> Optional[tuple[list[tuple[Expr, Boolean]], Expr,
                                                                                  Boolean]]:
    """The finite sum of ``f`` from ``a`` to ``b`` (a symbolic number of
    terms) as the series from ``a`` less the series from ``b + 1``: the
    cases of the short sums below the range (:func:`_short_sum_cases`),
    the closed form and the condition under which it is the sum; ``None``
    when a series is not found, or with an infinity which ``f`` has not, or
    never converges (SymPy's ``eval_sum_hyper`` for a finite range)."""
    from sympy_extras.core.logic import and_, false
    from sympy_extras.core.relational import ge
    had = _count_illegal(f)
    res1 = _eval_sum_hyper(f, i, a)
    if res1 is None or _count_illegal(res1[0]) > had:
        return None
    res2 = _eval_sum_hyper(f, i, b + 1)
    if (res2 is None or _count_illegal(res2[0]) > had) and (b - a).is_integer is True and _ends_at(f, i, b):
        # (not SymPy's: the series from a ends at b, the ratio of the terms being 0 there, and is the sum for
        # b >= a whatever the terms beyond: those of binomial(n, k)**2/binomial(2*n, 2*k) are 0/0, the series from
        # n + 1 nan, and the sum from 0 to n, 4**n/binomial(2*n, n), was left alone. Only for an integer b - a: the
        # series from a reaches b then)
        closed, cond = res1[0], and_(_cond(res1[1]), ge(b, a))
    elif res2 is None or _count_illegal(res2[0]) > had:
        return None
    else:
        cond = and_(_cond(res1[1]), _cond(res2[1]))
        if cond is false:
            return None
        closed, cond = _under_the_condition(res1[0], res2[0], b, _cond(res1[1]), cond)
    # (the short sums below the range by the terms, then the closed form where its tail is the series)
    short = _short_sum_cases(f, i, a, b, closed, cond)
    return short, closed, and_(cond, _terms_condition(f, i, a, b))


def _terms_condition(f: Expr, i: Symbol, a: Expr, b: Expr) -> Boolean:
    """The part of the condition of :func:`_difference_of_series` which
    needs no series: the series from ``a`` and from ``b + 1`` are the sums
    of their terms (:func:`_tail_from`) and no term from ``a`` to ``b`` is
    a zero which ends them (:func:`_no_zero_inside`). The whole condition
    is ``true`` only when this part is."""
    from sympy_extras.core.logic import and_
    return and_(_tail_from(f, i, a, True), _tail_from(f, i, b + 1, True), _no_zero_inside(f, i, a, b))


def _terms_hold(f: Expr, i: Symbol, a: Expr, b: Expr) -> bool:
    """Whether :func:`_terms_condition` is ``true``: its parts one by
    one, the cheapest first (no ratio of the terms), until one is not."""
    return (_no_zero_inside(f, i, a, b) is true and _tail_from(f, i, b + 1, True) is true
            and _tail_from(f, i, a, True) is true)


def _ends_at(f: Expr, i: Symbol, b: Expr) -> bool:
    """Whether the ratio ``f(i + 1)/f(i)`` of the terms has the factor ``i -
    b`` in its numerator, ``b`` symbolic: the series of the terms by their
    ratio has no term after ``f(b)``."""
    from sympy_extras.polys.polytools import factor
    from sympy_extras.simplify.radsimp import fraction
    from .gosper import hypersimp
    if not b.free_symbols:
        return False
    ratio = hypersimp(f, i)
    if ratio is None:
        return False
    numerator = fraction(factor(ratio))[0]
    for fac in Mul.make_args(numerator):
        base = fac.as_base_exp()[0]
        if base.has(i) and ((base - (i - b)).expand() == 0 or (base + (i - b)).expand() == 0):
            return True
    return False


# PORTED FROM SYMPY: sympy/concrete/summations.py:eval_sum_hyper
def _hyperexpanded_sum(f: Expr, limits: Limits) -> Optional[Expr]:
    """An infinite (or symbolic) sum of a hypergeometric term by
    hyperexpand, as a ``Piecewise`` on the condition of convergence; a
    sum of an integer number of terms whose series from the lower limit has
    a condition is summed in the reverse order too (not SymPy's), and that
    closed form is taken when it holds for all the parameters."""
    from sympy_extras.core.logic import and_, false
    from sympy_extras.functions.elementary.piecewise import piecewise
    i, a, b = limits
    if f.is_hypergeometric(i) is False:
        return None
    if isinstance(b - a, Integer):
        return None
    old_sum = sum_(f, (i, a, b))
    if not isinstance(b, Infinity):
        if isinstance(a, NegativeInfinity):
            reflected = _e(f.subs(i, -i))
            if isinstance(b, Integer):
                # (the reflected series from -b is the sum of its terms only up to a zero of the term which ends
                # it: the sum of k*2**k from -oo to 3 was 34, the terms from 3 down to 1, instead of 32,
                # sympy/sympy#32058 SE2)
                series = _series_of_terms(reflected, i, -b)
                if series is None or series[1] is false:
                    return None
                return piecewise((series[0], series[1]), (old_sum, true))
            res = _eval_sum_hyper(reflected, i, -b)
            if res is not None:
                return piecewise((res[0], _cond(res[1])), (old_sum, true))
            return None
        found = _difference_of_series(f, i, a, b)
        if (found is None or found[2] is not true) and (b - a).is_integer is True:
            # (not SymPy's: the terms in the reverse order, f(a + b - i), where the condition of the series from a
            # is not always met. The sum of binomial(n, k)*binomial(m, n - k) from 0 to n, Vandermonde's
            # binomial(m + n, n) for all nonnegative integers m, n, was left a sum for m < n: its series from 0
            # has the lower parameter m - n + 1, a nonpositive integer there, its first terms being 0 up to
            # k = n - m, and only the series of hypergeometric terms which start at their first nonzero term are
            # their sums. In the reverse order the series starts at binomial(n, n)*binomial(m, 0) = 1. The order
            # is reversed for an integer number of terms b - a + 1 only: for another b the two series are two
            # continuations of the sum which differ, and Karr's sum over a reversed range is minus the sum of the
            # reversed terms there too)
            backwards = _e(f.subs(i, a + b - i))
            # (beside a series from a with a condition, the reversed one is taken only under no condition: its
            # series are summed only when the conditions which need no series hold, and they are a part of its
            # condition. Known bugs, batch 29: the reversed series of every sum whose condition was not True took a
            # third of the time of the sums of z**k*p(k)*binomial(n, k), and were never taken)
            wanted = found is None or found[2] is false or _terms_hold(backwards, i, a, b)
            other = _difference_of_series(backwards, i, a, b) if backwards != f and wanted else None
            from sympy_extras.functions.special.hyper import Hyper
            if other is not None and (found is None or found[2] is false or (other[2] is true
                                                                            and not other[1].has(Hyper))):
                # (when the series from a has no sum, or the reversed one is a closed form for all the parameters:
                # a terminating series in the reverse order is no better, and the two closed forms side by side
                # as branches lose the cases of the isolated values of the parameters (with_point_cases))
                found = other
        if found is None:
            return None
        short, closed, cond = found
        return piecewise(*short, (closed, cond), (old_sum, true))
    if isinstance(a, NegativeInfinity):
        # (each half is the sum of its terms up to a zero of the term which ends it, as from a number)
        r1 = _series_of_terms(_e(f.subs(i, -i)), i, ONE)
        r2 = _series_of_terms(f, i, ZERO)
        if r1 is None or r2 is None:
            return None
        cond = and_(r1[1], r2[1])
        if cond is false or _as_set_is_empty(cond):
            return None
        return piecewise((r1[0] + r2[0], cond), (old_sum, true))
    found_series = _series_of_terms(f, i, a)
    if found_series is None:
        return None
    r, c = found_series
    if c is false:
        if r.is_number:
            shifted = _e(f.subs(i, Dummy('i', integer=True, positive=True) + a))
            if shifted.is_positive is True or shifted.is_zero is True:
                return oo
            if shifted.is_negative is True:
                return -oo
        return None
    return piecewise((r, _cond(c)), (old_sum, true))


#: the most terms before the last integer pole of the ratio of the terms
#: which :func:`_series_of_terms` adds one by one
_TERMS_BEFORE_POLE: Final = 100


def _series_of_terms(f: Expr, i: Symbol, a: Expr) -> Optional[tuple[Expr, Boolean]]:
    """The sum of ``f`` from ``a`` to ``oo`` by the hypergeometric series
    of its terms (:func:`_eval_sum_hyper`) and the condition under which it
    is the sum: convergence, no pole of the ratio of the terms past ``a``
    (:func:`_tail_from`), no zero of the term which ends the series
    (:func:`_no_zero_inside`); ``false`` for a series which does not
    converge, ``None`` when there is no series. From an integer ``a`` the
    terms up to the last integer pole of the ratio ``f(i + 1)/f(i)`` are
    added one by one and the series starts after it: past a zero term the
    terms start again, which the series written by the ratio from ``a``
    does not see (the sum of ``k/2**k`` from -2 was left unevaluated, and
    the one of ``k*2**k`` from -oo to 3, the reflected series from -3, was
    34, the terms down to 1, instead of 32, sympy/sympy#32058 SE2)."""
    from sympy_extras.core.logic import and_, false
    if isinstance(a, Integer):
        last = _last_integer_pole(f, i, a)
        if last is not None:
            if last - a.p >= _TERMS_BEFORE_POLE:
                return None
            terms = [_e(f.subs(i, Integer(k))) for k in range(a.p, last + 1)]
            if any(_count_illegal(t) for t in terms):
                return None
            rest = _series_of_terms(f, i, Integer(last + 1))
            if rest is None or _count_illegal(_e(f.subs(i, Integer(last + 1)))):
                return None
            return add(*terms) + rest[0], rest[1]
    res = _eval_sum_hyper(f, i, a)
    if res is None:
        return None
    head = _tail_from(f, i, a)
    if head is false:
        return None
    return res[0], and_(_cond(res[1]), head, _no_zero_inside(f, i, a, oo))


def _last_integer_pole(f: Expr, i: Symbol, a: Integer) -> Optional[int]:
    """The largest integer ``p >= a`` at which the ratio ``f(i + 1)/f(i)``
    of the terms of ``f`` has a pole, ``None`` when there is none."""
    from sympy_extras.polys.polytools import factor
    from sympy_extras.simplify.radsimp import fraction
    from .gosper import hypersimp, _UPoly
    ratio = hypersimp(f, i)
    if ratio is None:
        return None
    denominator = fraction(factor(ratio))[1]
    poles: list[int] = []
    for fac in Mul.make_args(denominator):
        base = fac.as_base_exp()[0]
        if not base.has(i):
            continue
        try:
            p = _UPoly.of(base, i)
        except ValueError:
            continue
        if p.degree() != 1:
            continue
        pole = -p.nth(0)/p.nth(1)
        if isinstance(pole, Integer) and pole.p >= a.p:
            poles.append(pole.p)
    return max(poles) if poles else None


def _as_set_is_empty(cond: Boolean) -> bool:
    """SymPy's ``cond.as_set() == S.EmptySet``: by the native
    :func:`~sympy_extras.assumptions.solve.solve` over the reals for a
    condition in one symbol; ``False`` (not known to be empty) when it
    leaves a condition set or for other conditions (``as_set`` takes
    none)."""
    from sympy_extras.core.logic import BooleanFalse, BooleanTrue
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.sets import EmptySetClass, Reals
    from sympy_extras.assumptions.solve import solve
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    if isinstance(cond, (BooleanTrue, BooleanFalse)):
        return isinstance(cond, BooleanFalse)
    symbols = [s for s in cond.free_symbols if isinstance(s, Symbol)]
    if len(symbols) != 1 or len(cond.free_symbols) != 1:
        return False
    # as_set takes the symbol for a real number, whatever its assumptions
    plain = Dummy(symbols[0].name)
    relaxed = cond._xreplace_evaluated({symbols[0]: plain})
    if not isinstance(relaxed, Boolean):
        return False
    found = attempt(lambda: solve(relaxed, plain, domain=Reals), settings.timeout, native=True)
    if found is not None and not isinstance(found, ConditionSet) and not found.has(ConditionSet):
        return isinstance(found, EmptySetClass)
    # undecided: the sum is kept on the condition (SymPy's as_set raises
    # NotImplementedError, or leaves a condition set, on the conditions
    # the native solver does not decide)
    return False


def _rational_coefficients(p: _UPoly) -> bool:
    from sympy_extras.core.numbers import Rational
    return all(isinstance(c, Rational) for c in p.c)


def _distinct_roots(denom: _UPoly, i: Symbol) -> list[Expr]:
    """SymPy's ``denom.sqf_part().all_roots()``: with rational coefficients
    the roots in SymPy's order (radicals for the factors of degree two and
    the binomials, ``CRootOf`` otherwise); with others the closed forms of
    the native ``ex_roots`` (``NotImplementedError``, as SymPy raises for
    the sorted roots over such a domain, when it has none)."""
    from sympy_extras.polys.complexrootof import all_roots
    from sympy_extras.polys.polyroots import ex_roots
    if _rational_coefficients(denom):
        found = all_roots(denom.as_expr(i), i)
    else:
        sqf = denom
        if denom.degree() > 2:
            sqf = denom.quo(denom.gcd(denom.diff()))
        found = ex_roots(sqf.as_expr(i), i)
        if len(found) != sqf.degree():
            raise NotImplementedError('sorted roots of %s are not supported' % (denom.as_expr(i),))
    distinct: list[Expr] = []
    for r in found:
        if r not in distinct:
            distinct.append(r)
    return distinct


def _multiplicity(denom: _UPoly, r: Expr) -> int:
    """The multiplicity of the root ``r`` (a ``CRootOf``, whose polynomial
    is irreducible) of ``denom``, a polynomial with rational
    coefficients."""
    from sympy_extras.polys.complexrootof import ComplexRootOf
    assert isinstance(r, ComplexRootOf)
    minimal = _UPoly.of(r.expr, r.variable)
    k = 0
    p = denom
    while True:
        q, remainder = p.divmod(minimal)
        if not remainder.is_zero():
            return k
        k += 1
        p = q


def _algebraic_residue(numer: _UPoly, denom: _UPoly, kernel: Expr, z: Dummy, r: Expr, m: int) -> Expr:
    """The residue of ``numer/denom*kernel(z)`` at the root ``r`` of
    multiplicity ``m`` of ``denom``, ``kernel`` analytic there: with
    ``denom = (z - r)**m*R`` (``R`` by the division by ``z - t``, the
    remainders zero at ``t = r``), the coefficient
    ``(numer*kernel/R)**(m - 1)(r)/(m - 1)!``; ``numer(r)*kernel(r)/
    denom'(r)`` for a simple pole. It takes the roots SymPy writes as
    ``CRootOf``, at which the series of :func:`~sympy_extras.series.residues.residue`
    does not simplify."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    if m == 1:
        value = numer.as_expr(r) * _e(kernel.subs(z, r)) / denom.diff().as_expr(r)
        return value
    t = Dummy('t')
    quotient = list(denom.c)
    for _ in range(m):
        # synthetic division by z - t, the remainder dropped
        top = len(quotient) - 1
        out: list[Expr] = [ZERO] * top
        carry: Expr = ZERO
        for k in range(top, 0, -1):
            carry = quotient[k] + carry * t
            out[k - 1] = carry
        quotient = out
    reduced = add(*[c * z**k for k, c in enumerate(quotient)])
    g = numer.as_expr(z) * kernel / reduced
    for _ in range(m - 1):
        g = g.diff(z)
    value = _e(g.subs(z, t)) / factorial(Integer(m - 1))
    return _e(value.subs(t, r))


# PORTED FROM SYMPY: sympy/concrete/summations.py:eval_sum_residue
def eval_sum_residue(f: Expr, limits: Limits) -> Optional[Expr]:
    """An infinite sum of a rational function (or ``(-1)**i`` times one) by
    the residues of ``f*pi*cot(pi*z)`` (``csc`` when alternating) at its
    poles; ``None`` when the method does not apply."""
    from sympy_extras.core.numbers import pi
    from sympy_extras.functions.elementary.trigonometric import cot, csc
    from sympy_extras.polys.complexrootof import ComplexRootOf
    from sympy_extras.series.residues import residue
    from .gosper import _UPoly
    i, a, b = limits
    if a.is_comparable and b.is_comparable and _is_true(a > b):
        # Karr's convention, with the sign (see eval_sum)
        if a - b == ONE:
            return ZERO
        reversed_sum = eval_sum_residue(f, (i, b + ONE, a - ONE))
        return None if reversed_sum is None else -reversed_sum

    def is_even_function(numer: _UPoly, denom: _UPoly) -> bool:
        nm = [k for k, c in enumerate(numer.c) if c != 0]
        dm = [k for k, c in enumerate(denom.c) if c != 0]
        return (all(k % 2 == 0 for k in nm) and all(k % 2 == 0 for k in dm)) or \
            (all(k % 2 == 1 for k in nm) and all(k % 2 == 1 for k in dm))

    def match_rational(g: Expr) -> Optional[tuple[_UPoly, _UPoly]]:
        numer, denom = g.as_numer_denom()
        try:
            return _UPoly.of(numer, i), _UPoly.of(denom, i)
        except ValueError:
            return None

    def get_poles(denom: _UPoly) -> Optional[tuple[list[Expr], list[Expr]]]:
        found = _distinct_roots(denom, i)
        if any(r.is_integer is None for r in found):
            return None
        return [r for r in found if r.is_integer is True], [r for r in found if r.is_integer is False]

    z = Dummy('z')

    def residues(numer: _UPoly, denom: _UPoly, alternating: bool, poles: list[Expr]) -> list[Expr]:
        kernel = csc(pi * z) if alternating else cot(pi * z)
        g = _e((numer.as_expr(i) / denom.as_expr(i)).subs(i, z))
        out: list[Expr] = []
        for root in poles:
            if isinstance(root, ComplexRootOf):
                out.append(_algebraic_residue(numer, denom, kernel, z, root, _multiplicity(denom, root)))
            else:
                out.append(residue(g * kernel, z, root))
        return out

    if f.free_symbols - {i}:
        return None
    if not (isinstance(a, (Integer, Infinity, NegativeInfinity)) and isinstance(b, (Integer, Infinity, NegativeInfinity))):
        return None
    if not isinstance(a, NegativeInfinity) and not isinstance(b, Infinity):
        return None
    match = match_rational(f)
    alternating = False
    if match is None:
        match = match_rational(f / Integer(-1)**i)
        if match is None:
            return None
        alternating = True
    numer, denom = match
    if denom.degree() - numer.degree() < 2:
        return None
    if isinstance(a, NegativeInfinity) and isinstance(b, Infinity):
        poles = get_poles(denom)
        if poles is None:
            return None
        int_roots, nonint_roots = poles
        if int_roots:
            return None
        return -pi * add(*residues(numer, denom, alternating, nonint_roots))
    if not (a.is_finite is True and isinstance(b, Infinity)):
        return None
    if not is_even_function(numer, denom):
        n = denom.degree()
        shift = -denom.nth(n - 1) / denom.nth(n) / n
        if not isinstance(shift, Integer) or shift == 0:
            return None
        numer, denom = numer.shift(shift), denom.shift(shift)
        if not is_even_function(numer, denom):
            return None
        if alternating:
            g = Integer(-1)**i * (Integer(-1)**shift * numer.as_expr(i) / denom.as_expr(i))
        else:
            g = numer.as_expr(i) / denom.as_expr(i)
        return eval_sum_residue(g, (i, a - shift, b - shift))
    poles = get_poles(denom)
    if poles is None:
        return None
    int_roots, nonint_roots = poles
    ints = [r.p for r in int_roots if isinstance(r, Integer)]
    assert isinstance(a, Integer)
    if ints:
        if len(ints) != max(ints) - min(ints) + 1:
            return None
        if a.p <= max(ints):
            return None
    full_sum = -pi * add(*residues(numer, denom, alternating, list(int_roots) + list(nonint_roots)))
    if not ints:
        # SymPy's xreplace re-evaluates: the values of the terms
        half_sum = (full_sum + _e(f.subs(i, ZERO))) / 2
        extraneous_neg = [_e(f.subs(i, Integer(i0))) for i0 in range(a.p, 0)]
        extraneous_pos = [_e(f.subs(i, Integer(i0))) for i0 in range(0, a.p)]
        return half_sum + add(*extraneous_neg) - add(*extraneous_pos)
    half_sum = full_sum / 2
    extraneous = [_e(f.subs(i, Integer(i0))) for i0 in range(max(ints) + 1, a.p)]
    return half_sum - add(*extraneous)


_ASSUMPTIONS = ['extended_nonnegative', 'nonnegative', 'extended_nonpositive', 'nonpositive', 'extended_positive',
                'positive', 'extended_negative', 'negative', 'integer', 'rational', 'finite', 'zero', 'real',
                'extended_real']


# PORTED FROM SYMPY: sympy/concrete/summations.py:_dummy_with_inherited_properties_concrete
def _dummy_with_inherited_properties(limits: Limits) -> Optional[Dummy]:
    """A dummy with the facts of the variable and those shared by both
    bounds, ``None`` when the bounds add nothing."""
    from sympy_extras.core.assumptions import facts_of, is_consistent
    x, a, b = limits
    keep: dict[str, bool] = {}
    added: dict[str, bool] = {}
    facts = facts_of(x)
    for name in _ASSUMPTIONS:
        if facts.get(name) is True:
            keep[name] = True
        elif all(facts_of(e).get(name) is True for e in (a, b)):
            added[name] = True
    keep.update(added)
    if added and is_consistent(keep):
        return Dummy('d', **keep)
    return None


# PORTED FROM SYMPY: sympy/concrete/summations.py:Sum.eval_zeta_function
def _eval_zeta_function(s: Sum, f: Expr, limits: Limits) -> Optional[Expr]:
    """``(w*i + y)**(-z)`` summed from ``a`` to ``oo`` as the Hurwitz zeta
    function ``zeta(z, q)/w**z``, ``q = y/w + a``, on the condition that
    ``-q`` is not a nonnegative integer and ``re(z) > 1`` (the sum ``s``
    kept otherwise); ``None`` for another summand."""
    from sympy_extras.core.logic import and_, not_
    from sympy_extras.functions.elementary.complexes import re
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.functions.special.zeta_functions import zeta
    from sympy_extras.sets.fancysets import Naturals0
    from sympy_extras.sets.sets import contains
    i, a, b = limits
    sign: Expr = ONE
    if a.is_comparable and b.is_comparable and _is_true(a > b):
        # Karr's convention, with the sign (see eval_sum)
        a, b, sign = b + ONE, a - ONE, -ONE
    if not isinstance(b, Infinity) or a.is_finite is False:
        # (not SymPy's: a sum from -oo was zeta(z, -oo), sympy/sympy#31288 S8)
        return None
    w, y, z = Wild('w', exclude=[i]), Wild('y', exclude=[i]), Wild('z', exclude=[i])
    result = f.match((w * i + y)**(-z))
    if not result:
        return None
    rw, ry, rz = _e(result[w]), _e(result[y]), _e(result[z])
    q = ry / rw + a
    coeff = _zeta_factor(rw, q, rz)
    if coeff is None:
        return None
    return piecewise((sign * coeff * zeta(rz, q), and_(not_(contains(-q, Naturals0)), re(rz) > ONE)), (s, true))


def _zeta_factor(w: Expr, q: Expr, z: Expr) -> Optional[Expr]:
    """The factor ``c`` with ``(w*(j + q))**(-z) = c*(j + q)**(-z)`` for
    every ``j = 0, 1, ...``: ``w**(-z)`` when the arguments of ``w`` and
    ``j + q`` add up to one in ``(-pi, pi]``, ``w**(-z)*exp(2*pi*I*z)``
    for a negative ``w`` and ``q`` in the upper half-plane, where they add
    up to more; ``None`` when it is not known. SymPy takes ``w**(-z)``
    always, which has the wrong sign for ``(-k - I)**(-3/2)``
    (sympy/sympy#31288, S7)."""
    from sympy_extras.functions.elementary.complexes import im
    from sympy_extras.functions.elementary.exponential import exp
    if z.is_integer is True or w.is_positive is True or q.is_positive is True:
        return 1 / w**z
    if w.is_negative is True:
        above = im(q)
        if above.is_negative is True:
            return 1 / w**z
        if above.is_positive is True:
            return exp(2 * pi * I * z) / w**z
    return None


def _as_sum(e: Basic) -> Sum:
    assert isinstance(e, Sum)
    return e


def _rounded_parts(s: Sum) -> dict[Basic, Basic]:
    """An integer dummy for each largest ``floor`` or ``ceiling`` in the
    limits of ``s`` (of an expression free of the indices). The methods
    treat an integer parameter ``n`` and check their closed forms at its
    values; the limit ``floor(z)`` was a coefficient outside the domains
    of the polynomials, and the sum of ``(z - k)*binomial(3, k)`` up to it
    raised ``CoercionFailed`` (sympy/sympy#31294 C10)."""
    from sympy_extras.functions.elementary.integers import Ceiling, Floor
    indices = {limit[0] for limit in s.limits}
    parts: dict[Basic, Basic] = {}

    def collect(e: Basic) -> None:
        if isinstance(e, (Floor, Ceiling)) and e.free_symbols and not e.free_symbols & indices:
            if e not in parts:
                parts[e] = Dummy('n', integer=True, nonnegative=True) if e.is_nonnegative is True \
                    else Dummy('n', integer=True)
            return
        for arg in e.args:
            collect(arg)
    for _, a, b in s.limits:
        collect(a)
        collect(b)
    return parts


# PORTED FROM SYMPY: sympy/concrete/summations.py:Sum.doit
@evaluating
def sum_doit(s: Sum, deep: bool = True, special_values: bool = True) -> Expr:
    """The sum evaluated: each limit summed by :func:`eval_sum`, the sum
    kept where no method works."""
    from sympy_extras.functions.elementary.piecewise import Piecewise
    rounded = _rounded_parts(s)
    if rounded:
        value = sum_doit(_as_sum(s.xreplace(rounded)), deep, special_values)
        return _e(value.xreplace({n: part for part, n in rounded.items()}))
    termwise = _inner_sums_termwise(s) if deep else None
    if termwise is not None:
        return termwise
    if deep and (len(s.limits) == 2 or isinstance(s.function, (Sum, Piecewise))):
        # (not SymPy's: the cases in the index which an inner sum leaves, and a double sum in the exchanged order where
        # its order leaves a sum, sympy_extras.concrete.multisums)
        from .multisums import multiple_sum
        multiple = multiple_sum(s, special_values)
        if multiple is not None:
            return multiple
    f = s.function.doit() if deep else s.function
    reps: dict[Basic, Basic] = {}
    for xab in s.limits:
        d = _dummy_with_inherited_properties(xab)
        if d is not None:
            reps[xab[0]] = d
    if reps:
        undo = {v: k for k, v in reps.items()}
        # (the bound variables only, as in product_doit: Sum(k, (k, 1, 3), (j, 1, Abs(k))) was 6*k)
        return _e(sum_doit(_as_sum(s._rename_bound(reps)), deep, special_values).xreplace(undo))
    for n, limit in enumerate(s.limits):
        i, a, b = limit
        given = f
        if deep:
            # (the limits evaluated: an unevaluated -1 + 1, from an xreplace of n - 1 at n = 1, was no integer, and
            # the sum stayed unevaluated)
            a, b = a.doit(), b.doit()
        dif = b - a
        if dif == -1:
            return ZERO
        if dif.is_integer is True and dif.is_negative is True:
            a, b = b + 1, a - 1
            f = -f
        newf = eval_sum(f, (i, a, b), special_values)
        if newf is None and isinstance(b, Infinity):
            # not SymPy's: the Fourier series of the Bernoulli polynomials, sum(sin(k)/k) = (pi - 1)/2
            from .fouriersums import fourier_series_sum
            newf = fourier_series_sum(f, i, a)
        if newf is not None and len(s.limits) == 1 and isinstance(b, Infinity) and not isinstance(newf, Piecewise) \
                and newf.has(Infinity, NegativeInfinity) and newf.free_symbols - {i}:
            # (a divergent sum whose infinity vanishes with its factor: oo*(a + b + 3) for (a + b + 3)/k, nan
            # at a + b = -3, where the sum is 0)
            converging = _where_converging(sum_(f, (i, a, b)), f, (i, a, b), special_values, newf)
            if converging is not None:
                return converging
        if newf is None:
            if f == s.function:
                zeta_function = _eval_zeta_function(s, f, (i, a, b))
                if zeta_function is not None:
                    return zeta_function
                if len(s.limits) == 1:
                    converging = _where_converging(s, f, (i, a, b), special_values)
                    if converging is not None:
                        return converging
                return s
            # (the summand before its sign was changed for the reversed limits, which are not swapped here,
            # sympy/sympy#31288 P2)
            left = sum_(given, *s.limits[n:])
            if n == len(s.limits) - 1 and isinstance(left, Sum):
                converging = _where_converging(left, f, (i, a, b), special_values)
                if converging is not None:
                    return converging
            return left
        f = newf
    if deep and not isinstance(f, Piecewise):
        return f.doit()
    return f


#: the most terms of a sum of sums whose limits depend on its index which
#: :func:`_inner_sums_termwise` adds one by one
_TERMWISE_TERMS: Final = 200


def _inner_sums_termwise(s: Sum) -> Optional[Expr]:
    """A sum over a range of at most :data:`_TERMWISE_TERMS` integers whose
    summand has a sum or a product with limits in its index, as the sum of
    its terms, each one evaluated at its integer (not SymPy's: the inner sum
    was evaluated first for a symbolic index and its closed form then taken
    at each integer, so that ``Sum(Sum(j!/(j + 1)!**2, (j, 0, k - 1)), (k,
    0, 1))``, which is ``1``, was a combination of ``E``,
    ``Ei(1)`` and ``hyper((1, 2), (3, 3), 1)``, the tail of the series at
    the index). ``None`` otherwise."""
    if len(s.limits) != 1:
        return None
    i, a, b = s.limits[0]
    a, b = a.doit(), b.doit()
    if not isinstance(a, Integer) or not isinstance(b, Integer) or not 0 <= int(b) - int(a) < _TERMWISE_TERMS:
        return None
    from sympy_extras.core.basic import preorder_traversal
    if not any(isinstance(node, (Sum, Product)) and any(e.has(i) for limit in node.limits for e in limit[1:])
               for node in preorder_traversal(s.function)):
        return None
    return add(*[_e(_e(s.function.subs(i, Integer(v))).doit()) for v in range(int(a), int(b) + 1)])


def _where_converging(s: Expr, f: Expr, limits: Limits, special_values: bool,
                      otherwise: Optional[Expr] = None) -> Optional[Expr]:
    """The sum ``s`` (unevaluated) of ``f``, a rational function of the index, to
    infinity, which does not converge for the generic values of its
    parameters, with a case for each set of values of one or two of them
    at which it does (:mod:`~sympy_extras.concrete._common_zeros`): the
    sum of ``(a*k + b)/(k*(k + 1))`` from 1, which was left unevaluated,
    is ``b`` at ``a = 0``, that of ``((a - b)*k + 1)/(k**2 + 1)`` is
    ``(pi*coth(pi) - 1)/2`` on ``a = b``; the last case is ``otherwise``
    (the closed form with an infinity, ``oo*(a + b + 3)`` for ``(a + b +
    3)/k``, ``nan`` where the sum is 0) when it is given, ``s`` otherwise.
    ``None`` when there are none."""
    from sympy_extras.core.logic import and_
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    from ._common_zeros import common_zeros, sum_convergence_conditions
    i, a, b = limits
    if not isinstance(b, Infinity) or _infinite_part(a):
        return None
    parameters = sorted((p for p in f.free_symbols - {i} - a.free_symbols if isinstance(p, Symbol)),
                        key=lambda p: p.name)
    if not parameters or len(parameters) > 2:
        return None
    conditions = sum_convergence_conditions(f, i, parameters)
    if conditions is None:
        return None
    pairs: list[tuple[Expr, Boolean]] = []
    for condition, rule in common_zeros(conditions, parameters):
        at = _e(f._xreplace_evaluated({p: v for p, v in rule.items()}))
        value = summation(at, (i, a, b), special_values=special_values)
        branches = [(pair.expr, and_(condition, pair.cond)) for pair in value.args] \
            if isinstance(value, Piecewise) else [(value, condition)]
        for expr, where in branches:
            if not expr.has(Sum) and not expr.has(NaN, ComplexInfinity, Infinity, NegativeInfinity):
                pairs.append((expr, where))
    if not pairs:
        return None
    return piecewise(*pairs, (s if otherwise is None else otherwise, true))


@evaluating
def summation(f: ExprLike, *limits: LimitLike, special_values: bool = True) -> Expr:
    """The sum of ``f`` over the limits (SymPy's ``summation``:
    ``Sum(f, *limits).doit(deep=False)``), with a case for the isolated
    values of the parameters at which the closed form is undefined
    unless ``special_values`` is ``False`` (complex ones too, for a
    parameter not known to be real, with
    ``settings.complex_special_values``: docs/conventions.md, *Complex
    isolated values of the parameters*). A range from ``a`` to ``b <
    a - 1`` is minus the sum from ``b + 1`` to ``a - 1`` (Karr's
    convention); limits which differ by no integer are taken in the
    closed form, in either order (see docs/conventions.md, "Sums over
    reversed ranges")."""
    s = sum_(to_expr(f), *limits)
    if not isinstance(s, Sum):
        return s
    return sum_doit(s, deep=False, special_values=special_values)

