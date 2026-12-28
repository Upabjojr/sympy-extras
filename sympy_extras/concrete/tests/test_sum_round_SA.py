"""Summation round, task SA: sums of rational functions whose denominators
have irrational or complex roots, in the polygamma functions of the poles
and, by the reflection formula, in ``pi*cot``, ``pi*coth``, ``pi*tanh`` and
real forms (:func:`~sympy_extras.concrete.rational.polygamma_sum`).

Every value is checked against the sum itself: mpmath's ``nsum`` for the
infinite sums, the terms added for a symbolic end, at real and complex
values of the parameters."""
from __future__ import annotations

import random
from typing import Optional

import mpmath
import sympy

from sympy_extras._numeric import reliable_complex
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.rational import (_confirmed, abramov_decomposition, polygamma_sum, rational_sum,
                                            residue_sum)
from sympy_extras.concrete.summations import summation
from sympy_extras.core import Add, Expr, I, Integer, Rational, Symbol, add, oo, pi, sqrt
from sympy_extras.core.numbers import NegativeInfinity
from sympy_extras.functions import coth, tanh
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import Cot
from sympy_extras.functions.special.gamma_functions import PolyGamma
from sympy_extras.interop import to_sympy
from sympy_extras.polys.complexrootof import ComplexRootOf
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.rootoftools import RootSum

k, n, m = Symbol('k'), Symbol('n'), Symbol('m')
a, b = Symbol('a'), Symbol('b')
ZERO = Integer(0)


def _value(e: Expr, values: Optional[dict[Symbol, Expr]] = None) -> complex:
    found = reliable_complex(e, 30, values)
    assert found is not None, e
    return found


def _nsum(term: Expr, low: Expr, high: Expr, values: Optional[dict[Symbol, Expr]] = None) -> complex:
    """mpmath's nsum of the term (its parameters at ``values``), the term
    evaluated by SymPy's lambdify; the terms of a sum summed one by one
    (the extrapolation of a sum of an alternating and a monotonic series
    is wrong in the third digit)."""
    substituted = term.subs(values) if values else term
    lower = mpmath.ninf if isinstance(low, NegativeInfinity) else int(_value(low).real)
    upper = mpmath.inf if high == oo else int(_value(high).real)
    total = 0j
    for part in Add.make_args(substituted):
        function = sympy.lambdify(to_sympy(k), to_sympy(part), 'mpmath')

        def at(x: mpmath.mpf) -> mpmath.mpc:
            return mpmath.mpc(function(mpmath.mpf(int(x))))

        with mpmath.workdps(30):
            total += complex(mpmath.nsum(at, [lower, upper]))
    return total


def _generic(s: Expr) -> Expr:
    """The last branch of a ``Piecewise``, the generic value."""
    return s.args[-1].expr if isinstance(s, Piecewise) else s


def _case(s: Expr, condition: str) -> Expr:
    """The value of the branch of ``s`` whose condition prints as ``condition``."""
    assert isinstance(s, Piecewise), s
    for pair in s.args:
        if str(pair.cond) == condition:
            return pair.expr
    raise AssertionError('no case %s in %s' % (condition, s))


def _close(u: complex, v: complex) -> bool:
    return abs(u - v) <= 1e-9*max(1.0, abs(v))


def _check_infinite(term: Expr, low: Expr, high: Expr = oo, value: Optional[Expr] = None,
                    values: Optional[dict[Symbol, Expr]] = None) -> Expr:
    found = summation(term, (k, low, high)) if value is None else value
    assert not found.has(Sum), (term, found)
    assert _close(_value(found, values), _nsum(term, low, high, values)), (term, found)
    return found


def _check_finite(term: Expr, low: int, value: Expr, values: Optional[dict[Symbol, Expr]] = None) -> None:
    assert not value.has(Sum), (term, value)
    for top in range(low, low + 7):
        point: dict[Symbol, Expr] = {n: Integer(top)}
        if values:
            point.update(values)
        exact = add(*[term.subs(point).subs(k, Integer(j)) for j in range(low, top + 1)])
        assert _close(_value(value, point), _value(exact)), (term, top, value)


def test_infinite_sums_with_complex_poles() -> None:
    # the bug: these sums were left unevaluated (the conjugate poles -1/2 +- sqrt(3)*I/2 of the first: no
    # integer shift makes the summand even, so that SymPy's residue method does not take it)
    s = _check_infinite(1/(k**2 + k + 1), Integer(0))
    assert cancel(s - pi*tanh(sqrt(3)*pi/2)/sqrt(3)) == ZERO
    s = _check_infinite(1/(k**3 + 1), Integer(0))
    assert s.has(PolyGamma) and s.has(tanh(sqrt(3)*pi/2))
    _check_infinite(1/(k**2 - k + Rational(1, 3)), Integer(0))
    _check_infinite(1/((2*k + 1)**2 + 1), Integer(0))
    _check_infinite(1/(k*(k**2 + 1)), Integer(1))
    _check_infinite(1/((k**2 + 1)*((k + 1)**2 + 1)*(k**2 + 3)), Integer(0))
    _check_infinite(1/(k**3 + 2), Integer(1))
    # a cubic without roots in radicals of a small size: the sum over its roots
    s = _check_infinite(1/(k**3 + k + 1), Integer(0))
    assert s.has(RootSum)


def test_real_forms_of_the_residue_sums() -> None:
    # the bug: SymPy's residue method left the cotangents of the complex poles of 1/(k**4 + 1) complex,
    # -1/2 - pi*(sqrt(2)*(-2 + 2*I)/(16*tan(sqrt(2)*pi*(1 - I)/2)) - ...)/2, in 10 seconds; the poles of
    # 1/(k**6 + 1) were CRootOf
    for term, low in ((1/(k**4 + 1), Integer(1)), (1/(k**4 + 1), -oo), ((-1)**k/(k**4 + 1), Integer(0)),
                      (1/(k**6 + 1), Integer(0)), (1/(k**4 + 4), Integer(0)), (k**2/(k**4 + 4), Integer(1)),
                      (1/(k**2 + 1)**2, Integer(0))):
        s = _check_infinite(term, low)
        assert not s.has(I) and not s.has(ComplexRootOf) and not s.has(PolyGamma), (term, s)
    residues = residue_sum(1/(k**4 + 1), k, Integer(1), oo)
    assert residues is not None and not residues.has(I)


def test_reflections_of_even_summands() -> None:
    # the values SymPy's residue method had, now also with parameters (they were left unevaluated)
    s = _check_infinite(1/(k**2 + 1), Integer(0))
    assert not s.has(I)
    points: list[dict[Symbol, Expr]] = [{a: Rational(1, 3)}, {a: Integer(2)}, {a: 1 + I}, {a: Rational(-7, 5)}]
    for values in points:
        s = summation(1/(k**2 + a**2), (k, 0, oo))
        _check_infinite(1/(k**2 + a**2), Integer(0), value=s, values=values)
        s = summation(1/(k**2 + a**2), (k, -oo, oo))
        _check_infinite(1/(k**2 + a**2), -oo, value=_generic(s), values=values)
        s = summation((-1)**k/(k**2 + a**2), (k, 1, oo))
        _check_infinite((-1)**k/(k**2 + a**2), Integer(1), value=_generic(s), values=values)


def test_isolated_values_of_the_parameters() -> None:
    # 1/(k**2 + a**2) from 1: pi*coth(pi*a)/(2*a) - 1/(2*a**2), undefined at a = 0, where the sum is pi**2/6
    s = summation(1/(k**2 + a**2), (k, 1, oo))
    assert _case(s, 'Eq(a, 0)') == pi**2/6
    _check_infinite(1/(k**2 + a**2), Integer(1), value=_generic(s), values={a: Rational(3, 7)})
    # from 0 the term k = 0 is 1/0 at a = 0: no case there
    s = summation(1/(k**2 + a**2), (k, 0, oo))
    assert not s.has(Sum) and not isinstance(s, Piecewise)
    # the two poles of 1/(k**2 + a*k + 1) merge at a = 2 and a = -2
    s = summation(1/(k**2 + a*k + 1), (k, 0, oo))
    assert _case(s, 'Eq(a, 2)') == pi**2/6
    _check_infinite(1/(k**2 + a*k + 1), Integer(0), value=_generic(s), values={a: Rational(1, 3)})
    _check_infinite(1/(k**2 + a*k + 1), Integer(0), value=_generic(s), values={a: Integer(3)})
    # 1/((k + a)*(k + b)): polygamma functions, undefined at a = b
    pair = polygamma_sum(1/((k + a)*(k + b)), k, Integer(0), oo)
    assert pair is not None and cancel(pair*(a - b)).has(PolyGamma)
    _check_infinite(1/((k + a)*(k + b)), Integer(0), value=pair, values={a: Rational(1, 3), b: Rational(7, 4)})
    _check_infinite(1/((k + a)*(k + b)), Integer(0), value=pair, values={a: 1 + I, b: Rational(7, 4)})
    _case(summation(1/((k + a)*(k + b)), (k, 0, oo)), 'Eq(a, b)')


def test_finite_sums() -> None:
    # the bug: Sum(1/(k**2 + 1), (k, 0, n)) was left unevaluated; it is in polygamma functions at
    # n + 1 +- I and the reflected constant (1 + pi*coth(pi))/2
    s = summation(1/(k**2 + 1), (k, 0, n))
    assert s.has(PolyGamma) and s.has(pi)
    _check_finite(1/(k**2 + 1), 0, s)
    for term in (1/(k**2 + 1)**2, (-1)**k/(k**2 + 1), k**2/(k**2 + 1), (-1)**k*k**2/(k**2 + 1),
                 1/(k**3 + 1), k/(k**2 + 1) + (-1)**k):
        _check_finite(term, 0, summation(term, (k, 0, n)))
    _check_finite(1/(k**4 + 1), 1, summation(1/(k**4 + 1), (k, 1, n)))
    s = summation(1/(k**2 + a**2), (k, 0, n))
    points: list[dict[Symbol, Expr]] = [{a: Rational(2, 3)}, {a: 1 + 2*I}]
    for values in points:
        _check_finite(1/(k**2 + a**2), 0, _generic(s), values)
    # two symbolic ends
    s = summation(1/(k**2 + 1), (k, m, n))
    for low, top in ((0, 3), (2, 5), (-3, 4)):
        exact = add(*[Integer(1)/(j**2 + 1) for j in range(low, top + 1)])
        assert _close(_value(s, {m: Integer(low), n: Integer(top)}), _value(exact))
    # rational_sum sums its remainder by these methods (it was left a Sum)
    s = rational_sum(1/(k**2 + 1), (k, 0, n))
    _check_finite(1/(k**2 + 1), 0, s)


def test_alternating_sums() -> None:
    # (-1)**k*R(k): the digamma functions at z/2 and (z + 1)/2, reflected to pi*csc
    s = _check_infinite((-1)**k/(k**2 + 1), Integer(0))
    assert not s.has(PolyGamma)
    _check_infinite((-1)**k/(k**2 + k + 1), Integer(0))
    _check_infinite((-1)**(k + 1)/(k**2 + 2*k + 2), Integer(0))
    _check_infinite((-1)**k*k/(k**2 + 1), Integer(1))
    s = _check_infinite((-1)**k/(k**2 + 1) + 3*(-1)**k/((k + 2)**2 + 1), Integer(0))
    assert not s.has(PolyGamma)
    _check_infinite(1/(k**2 + 1) + (-1)**k/(k**2 + 4), Integer(0))


def test_sums_from_minus_infinity_and_over_the_integers() -> None:
    _check_infinite(1/(k**2 + 1), -oo, Integer(-1))
    _check_infinite(1/(k**2 + k + 1), -oo, Integer(3))
    s = _check_infinite(1/(k**2 + k + 1), -oo, oo)
    assert not s.has(I)
    _check_infinite((-1)**k/(k**2 + 2), -oo, oo)


def test_double_poles() -> None:
    _check_infinite(1/(k**2 + 1)**2, Integer(0))
    _check_infinite(1/(k**2 + k + 1)**2, Integer(0))
    _check_infinite((-1)**k/(k**2 + 1)**2, Integer(1))
    s = polygamma_sum(1/(k**2 + k + 1)**2, k, Integer(0), oo)
    assert s is not None and not s.has(PolyGamma) and not s.has(I)


def test_refused_sums() -> None:
    # divergent sums, a pole in the range, a number of terms
    assert polygamma_sum(k/(k**2 + 1), k, Integer(0), oo) is None
    assert polygamma_sum((-1)**k*k**2/(k**2 + 1), k, Integer(0), oo) is None
    assert polygamma_sum(1/((k - 3)*(k**2 + 1)), k, Integer(0), oo) is None
    assert polygamma_sum(1/(k**2 + 1), k, Integer(0), Integer(500)) is None
    assert polygamma_sum(k**2, k, Integer(0), n) is None
    assert polygamma_sum(2**k/(k**2 + 1), k, Integer(0), n) is None
    # a value the sum does not confirm is not returned
    wrong = pi*tanh(sqrt(3)*pi/2)/sqrt(3) + Rational(1, 10**6)
    assert not _confirmed(wrong, 1/(k**2 + k + 1), k, Integer(0), oo)
    right = pi*tanh(sqrt(3)*pi/2)/sqrt(3)
    assert _confirmed(right, 1/(k**2 + k + 1), k, Integer(0), oo)
    finite = summation(1/(k**2 + 1), (k, 0, n))
    assert _confirmed(finite, 1/(k**2 + 1), k, Integer(0), n)
    assert not _confirmed(finite + Rational(1, 10**8), 1/(k**2 + 1), k, Integer(0), n)


def test_a_start_far_from_the_poles() -> None:
    # the reflection of the poles added one rational term for each step to their centre: 15 s from k = 1000
    for start in (1000, 10**5, 10**30):
        for term in (1/(k**2 + 1), (-1)**k/(k**2 + 1), 1/(k**2 + k + 1)):
            value = polygamma_sum(term, k, Integer(start), oo)
            assert value is None or not value.has(Cot), (term, start)
    near = polygamma_sum(1/(k**2 + 1), k, Integer(10), oo)
    assert near == pi*coth(pi)/2 - Rational(12336551, 8381425)


def test_alternating_abramov_decomposition() -> None:
    # f = -g(k + 1) - g(k) + h for the alternating sums
    rng = random.Random(5)
    terms = [1/(k**2 + 1) + 1/((k + 2)**2 + 1), (2*k + 1)/(k*(k + 1)), k**3 + 1/(k**2 + 3), k**2 + k,
             1/((k + 1)*(k + 3)) + 1/(k**2 + k + 1)]
    for _ in range(6):
        shift = rng.randint(1, 3)
        terms.append(Integer(rng.randint(1, 4))/(k**2 + 2) + Integer(rng.randint(-3, 3))/((k + shift)**2 + 2))
    for term in terms:
        d = abramov_decomposition(term, k, sign=-1)
        assert cancel(-d.g.subs(k, k + 1) - d.g + d.h - term) == ZERO, term
    d = abramov_decomposition(1/(k**2 + 1) + 1/((k + 2)**2 + 1), k, sign=-1)
    assert cancel(d.h - 2/(k**2 + 1)) == ZERO
    d = abramov_decomposition(1/(k**2 + 1) + 1/((k + 1)**2 + 1), k, sign=-1)
    assert d.h == ZERO
