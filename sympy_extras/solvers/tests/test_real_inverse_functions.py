"""Tests of the real solutions of ``f(x) = a`` for the functions whose
inversion holds on a range only: the inverse trigonometric and
hyperbolic functions (the principal range), the absolute value, the two
real branches of Lambert's function, the sine, the cosine and the
tangent (the range of the function), and a power with a real exponent.

SymPy is no oracle here: ``solveset(Eq(asin(x), a), x, Reals)`` is
``Intersection({sin(a)}, Reals)`` there, which is ``{sin(2)}`` at
``a = 2``, and ``asin(sin(2))`` is ``pi - 2``. The sets are checked at
values of the parameter on both sides of each end of the range and at
the ends: every element is real and solves the equation with the
principal function (reliable numerical values), and the number of
elements is the number of real roots, known by hand and, at the values
inside the ranges, counted by a scan of the function over the real line
with ``cmath``. The functions are the real ones: a value which is not
real is no value of them (``acosh(1/2)`` is ``I*pi/3``, and
``acosh(x) = I*pi/3`` has no solution here)."""
from __future__ import annotations

import cmath
from typing import Callable, Optional

from sympy_extras._numeric import reliable_complex
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, I, Integer, Rational, Symbol, and_, eq, ne, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.functions import (Abs, acos, acosh, acot, acoth, acsc, acsch, asec, asech, asin, asinh, atan, atanh,
    cos, cosh, exp, im, log, re, sin, tan)
from sympy_extras.functions.elementary.exponential import LambertW
from sympy_extras.sets import Integers, Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.sets.sets import Contains, EmptySet, EmptySetClass, FiniteSet, Set, Union, finite_set
from sympy_extras.solvers.solveset import solveset

x, a = Symbol('x'), Symbol('a')
r, s = Symbol('r', real=True), Symbol('s', real=True)


def _lambert_minus_one(u: Expr) -> Expr:
    return LambertW(u, -1)


def _solved(solutions: Set) -> bool:
    """Whether no condition of the set is a condition on the unknown."""
    if isinstance(solutions, ConditionSet):
        return not solutions.condition.has(x) and _solved(solutions.base_set)
    if isinstance(solutions, Union):
        return all(isinstance(member, Set) and _solved(member) for member in solutions.args)
    return True


def _roots_at(solutions: Basic, f: Expr, value: Expr, parameter: Symbol) -> int:
    """The number of elements of the solution set of ``f = parameter``
    at the value, each checked to be real and to solve the equation."""
    at_value = solutions.subs(parameter, value)
    if isinstance(at_value, EmptySetClass):
        return 0
    assert isinstance(at_value, FiniteSet), (solutions, value, at_value)
    for element in at_value.args:
        number = reliable_complex(as_expr(element), 20)
        assert number is not None and abs(number.imag) < 1e-12, (solutions, value, element)
        residual: Optional[complex] = reliable_complex(as_expr(f.subs(x, element)) - value, 20)
        assert residual is not None and abs(residual) < 1e-9, (solutions, value, element, residual)
    return len(at_value.args)


def _scanned(function: Callable[[complex], complex], value: float) -> int:
    """The number of real ``x`` in (-60, 60) with ``function(x) = value``
    by the changes of sign on a grid, where the function is real and
    continuous."""
    count = 0
    previous: Optional[complex] = None
    for step in range(-59997, 60000, 5):
        point = step/1000.0
        try:
            current: Optional[complex] = function(complex(point, 0.0)) - value
        except (ValueError, ZeroDivisionError, OverflowError):
            current = None
        if current is not None and abs(current.imag) > 1e-9:
            current = None
        if previous is not None and current is not None and previous.real*current.real < 0 \
                and abs(previous - current) < 0.5:
            count += 1
        previous = current
    return count


#: each function with the values of the right side and the numbers of real roots there
_CASES: list[tuple[Callable[[Expr], Expr], list[tuple[Expr, int]]]] = [
    (asin, [(-pi/2, 1), (pi/2, 1), (Integer(0), 1), (Integer(1), 1), (Rational(-3, 2), 1), (Integer(2), 0),
            (Integer(-2), 0), (I, 0), (1 + I, 0)]),
    (acos, [(Integer(0), 1), (pi, 1), (Integer(2), 1), (Integer(3), 1), (Rational(-1, 2), 0), (Integer(4), 0),
            (I, 0), (1 + I, 0)]),
    (atan, [(Integer(1), 1), (Integer(-1), 1), (Rational(3, 2), 1), (pi/2, 0), (-pi/2, 0), (Integer(2), 0),
            (Integer(-2), 0), (I, 0)]),
    (acot, [(pi/2, 1), (Integer(1), 1), (Integer(-1), 1), (Rational(3, 2), 1), (-pi/2, 0), (Integer(0), 0),
            (Integer(2), 0), (Integer(-2), 0), (I, 0)]),
    (asec, [(Integer(0), 1), (pi, 1), (Integer(1), 1), (Integer(2), 1), (pi/2, 0), (Integer(-1), 0), (Integer(4), 0),
            (I, 0)]),
    (acsc, [(pi/2, 1), (-pi/2, 1), (Integer(1), 1), (Integer(-1), 1), (Integer(0), 0), (Integer(2), 0),
            (Integer(-2), 0), (I, 0)]),
    (asinh, [(Integer(2), 1), (Integer(-3), 1), (Integer(0), 1), (I, 0), (1 + I, 0)]),
    (acosh, [(Integer(0), 1), (Integer(2), 1), (Rational(1, 2), 1), (Integer(-1), 0), (I, 0), (I*pi/3, 0)]),
    (atanh, [(Integer(2), 1), (Integer(0), 1), (Integer(-3), 1), (I, 0), (1 + I*pi/2, 0)]),
    (acoth, [(Integer(2), 1), (Integer(-1), 1), (Integer(0), 0), (I, 0)]),
    (asech, [(Integer(0), 1), (Integer(2), 1), (Integer(-1), 0), (I, 0)]),
    (acsch, [(Integer(2), 1), (Integer(-1), 1), (Integer(0), 0), (I, 0)]),
    (Abs, [(Integer(2), 2), (Rational(1, 3), 2), (Integer(0), 1), (Integer(-1), 0), (I, 0)]),
    (LambertW, [(Integer(-1), 1), (Integer(0), 1), (Integer(2), 1), (Rational(-1, 2), 1), (Integer(-2), 0),
                (I, 0)]),
    (_lambert_minus_one, [(Integer(-1), 1), (Integer(-2), 1), (Integer(-5), 1), (Rational(-1, 2), 0),
                          (Integer(0), 0), (Integer(1), 0), (I, 0)]),
]

_SCANNED: list[tuple[Callable[[Expr], Expr], Callable[[complex], complex]]] = [
    (asin, cmath.asin), (acos, cmath.acos), (atan, cmath.atan), (acot, lambda z: cmath.atan(1/z)),
    (asinh, cmath.asinh), (acosh, cmath.acosh), (atanh, cmath.atanh), (Abs, lambda z: complex(abs(z), 0.0)),
]


def test_inverse_functions_over_the_reals_by_their_ranges() -> None:
    # (they were left unsolved, a ConditionSet of the equation: solveset(Eq(asin(x), a), x, Reals))
    for function, values in _CASES:
        f = function(x)
        for parameter in (a, r):
            found = solveset(Eq(f, parameter), x, Reals)
            assert _solved(found), (f, found)
            for value, expected in values:
                if parameter == r and value.has(I):
                    continue
                assert _roots_at(found, f, value, parameter) == expected, (f, value, found)
                # a number on the right: the same roots
                assert _roots_at(solveset(Eq(f, value), x, Reals), f, value, parameter) == expected, (f, value)


def test_the_counts_of_real_roots_against_a_scan() -> None:
    # the numbers of roots at values inside the ranges and outside them (not at their ends, where the
    # graph ends on the value), counted on the real line without the solver
    samples = [Rational(1, 3), Rational(-2, 3), Rational(7, 5), Rational(-7, 5), Integer(2), Rational(-9, 4),
               Rational(5, 2), Rational(-5, 2)]
    for function, numeric in _SCANNED:
        f = function(x)
        found = solveset(Eq(f, r), x, Reals)
        for value in samples:
            expected = _scanned(numeric, float(value.p)/float(value.q))
            assert _roots_at(found, f, value, r) == expected, (f, value, found, expected)


def test_the_conditions_of_the_inverse_functions() -> None:
    half = pi/2
    assert solveset(Eq(asin(x), r), x, Reals) == condition_set(x, and_(-half <= r, r <= half), finite_set(sin(r)))
    assert solveset(Eq(asin(x), a), x, Reals) \
        == condition_set(x, and_(eq(im(a), 0), -half <= re(a), re(a) <= half), finite_set(sin(a)))
    assert solveset(Eq(acos(x), r), x, Reals) == condition_set(x, and_(r >= 0, r <= pi), finite_set(cos(r)))
    assert solveset(Eq(atan(x), r), x, Reals) == condition_set(x, and_(-half < r, r < half), finite_set(tan(r)))
    assert solveset(Eq(acosh(x), r), x, Reals) == condition_set(x, r >= 0, finite_set(cosh(r)))
    assert solveset(Eq(acosh(x), a), x, Reals) \
        == condition_set(x, and_(eq(im(a), 0), re(a) >= 0), finite_set(cosh(a)))
    assert solveset(Eq(Abs(x), r), x, Reals) == condition_set(x, r >= 0, finite_set(-r, r))
    assert solveset(Eq(LambertW(x), r), x, Reals) == condition_set(x, r >= -1, finite_set(r*exp(r)))
    assert solveset(Eq(LambertW(x, -1), r), x, Reals) == condition_set(x, r <= -1, finite_set(r*exp(r)))
    assert solveset(Eq(acot(x), r), x, Reals).subs(r, Integer(0)) == EmptySet
    # a branch of Lambert's function which is real nowhere on the real line: not written
    other = solveset(Eq(LambertW(x, 2), r), x, Reals)
    assert isinstance(other, ConditionSet) and other.condition.has(x)
    # with domain=Reals the parameters are real numbers
    assert solve(Eq(asin(x), a), x, domain=Reals) == condition_set(x, and_(-half <= a, a <= half), finite_set(sin(a)))
    assert solve(Eq(acosh(x), a), x, domain=Reals) == condition_set(x, a >= 0, finite_set(cosh(a)))
    assert solve(Eq(Abs(x), a), x, domain=Reals) == condition_set(x, a >= 0, finite_set(-a, a))
    assert solve(Eq(asin(x), a), x, (a > 2), domain=Reals).is_empty is True
    assert solve(Eq(acosh(x), a), x, (a > 2), domain=Reals) == finite_set(cosh(a))


def _images_at(solutions: Set, parameter: Symbol, value: Expr) -> Optional[list[ImageSet]]:
    at_value = solutions.subs(parameter, value)
    if isinstance(at_value, EmptySetClass):
        return []
    pieces = at_value.args if isinstance(at_value, Union) else (at_value,)
    images: list[ImageSet] = []
    for piece in pieces:
        if not isinstance(piece, ImageSet):
            return None
        images.append(piece)
    return images


def _periodic_roots(solutions: Set, f: Expr, parameter: Symbol, value: Expr, period: float) -> int:
    """The number of solutions in one period, each image of the integers
    checked at three integers."""
    images = _images_at(solutions, parameter, value)
    assert images is not None, (solutions, value)
    residues: list[float] = []
    for image in images:
        k, expression = image.variables[0], image.image
        assert isinstance(expression, Expr) and image.base_sets == (Integers,)
        for integer in (-2, 0, 3):
            element = as_expr(expression.subs(k, Integer(integer)))
            number = reliable_complex(element, 20)
            assert number is not None and abs(number.imag) < 1e-12, (solutions, value, element)
            residual = reliable_complex(as_expr(f.subs(x, element)) - value, 20)
            assert residual is not None and abs(residual) < 1e-9, (solutions, value, element)
            if integer == 0:
                reduced = number.real % period
                if not any(min(abs(reduced - other), period - abs(reduced - other)) < 1e-9 for other in residues):
                    residues.append(reduced)
    return len(residues)


def test_sine_cosine_and_tangent_with_a_parameter() -> None:
    # (ConditionSet(x, Eq(sin(x), a), Reals) before)
    two_pi = 2*cmath.pi
    cases: list[tuple[Expr, float, list[tuple[Expr, int]]]] = [
        (sin(x), two_pi, [(Rational(1, 2), 2), (Integer(0), 2), (Integer(1), 1), (Integer(-1), 1),
                          (Rational(-3, 4), 2), (Integer(2), 0), (Rational(-11, 10), 0), (I, 0)]),
        (cos(x), two_pi, [(Rational(1, 2), 2), (Integer(0), 2), (Integer(1), 1), (Integer(-1), 1),
                          (Rational(-3, 4), 2), (Integer(2), 0), (Rational(-11, 10), 0), (I, 0)]),
        (tan(x), cmath.pi, [(Integer(3), 1), (Integer(0), 1), (Integer(-50), 1), (I, 0), (2 + I, 0)]),
        (sin(2*x + 1), two_pi/2, [(Rational(1, 2), 2), (Integer(1), 1), (Integer(2), 0)]),
    ]
    for f, period, values in cases:
        for parameter in (a, r):
            found = solveset(Eq(f, parameter), x, Reals)
            assert _solved(found), (f, found)
            for value, expected in values:
                if parameter == r and value.has(I):
                    continue
                assert _periodic_roots(found, f, parameter, value, period) == expected, (f, value, found)
    found = solveset(Eq(sin(x), r), x, Reals)
    assert isinstance(found, ConditionSet) and found.condition == and_(r >= -1, r <= 1)
    assert solve(Eq(cos(x), a), x, (a > 1), domain=Reals).is_empty is True


def test_compositions_through_the_kernels() -> None:
    half = pi/2
    # the argument of the function inverted in its turn
    found = solveset(Eq(asin(2*x + 1), r), x, Reals)
    assert found == condition_set(x, and_(-half <= r, r <= half), finite_set(sin(r)/2 - Rational(1, 2)))
    f = asin(2*x + 1)
    assert [_roots_at(found, f, value, r) for value in (Integer(1), -half, Integer(2))] == [1, 1, 0]
    # a function of the unknown under a kernel: log(asin(x)) = a asks for a real a and exp(a) <= pi/2
    f = log(asin(x))
    found = solveset(Eq(f, a), x, Reals)
    assert _solved(found)
    values = [Integer(0), log(half), Integer(-3), Integer(1), I, 2*I*pi]
    assert [_roots_at(found, f, value, a) for value in values] == [1, 1, 1, 0, 0, 0]
    # an inverse function of a kernel
    f = asin(log(x))
    found = solveset(Eq(f, r), x, Reals)
    assert [_roots_at(found, f, value, r) for value in (Integer(1), half, Integer(-1), Integer(2))] == [1, 1, 1, 0]
    f = acosh(sqrt(x))
    found = solveset(Eq(f, r), x, Reals)
    assert [_roots_at(found, f, value, r) for value in (Integer(1), Integer(0), Integer(-1))] == [1, 1, 0]
    f = 2*atan(x) + 1
    found = solveset(Eq(f, r), x, Reals)
    assert [_roots_at(found, f, value, r) for value in (Integer(1), Integer(4), 1 + pi, Integer(5))] == [1, 1, 0, 0]
    f = Abs(exp(x) - 2)
    found = solveset(Eq(f, r), x, Reals)
    assert [_roots_at(found, f, value, r) for value in (Integer(1), Integer(2), Integer(3), Integer(0), Integer(-1))] \
        == [2, 1, 1, 1, 0]


def test_power_with_a_real_exponent() -> None:
    # x**s = r for a real exponent s (ConditionSet(x, Eq(x**s, r), Reals) before): a positive x for
    # r > 0, a negative one for an integer s of the right parity, 0 for r = 0 and s > 0, every x for
    # s = 0 and r = 1
    f = x**s
    found = solveset(Eq(f, r), x, Reals)
    assert _solved(found)
    cases: list[tuple[Expr, Expr, int]] = [
        (Integer(2), Integer(4), 2), (Integer(2), Integer(-4), 0), (Integer(3), Integer(8), 1),
        (Integer(3), Integer(-8), 1), (Rational(1, 2), Integer(4), 1), (Rational(1, 2), Integer(-4), 0),
        (Integer(-1), Integer(2), 1), (Integer(-1), Integer(-2), 1), (Integer(-2), Integer(4), 2),
        (Integer(-2), Integer(-4), 0), (sqrt(2), Integer(3), 1), (sqrt(2), Integer(-3), 0), (pi, Integer(-1), 0),
        (Integer(2), Integer(0), 1), (Rational(1, 3), Integer(0), 1), (Integer(-2), Integer(0), 0),
        (Integer(0), Integer(2), 0), (Rational(5, 2), Integer(7), 1), (Integer(4), Integer(16), 2),
        (Integer(5), Integer(-32), 1), (Integer(5), Integer(32), 1),
    ]
    for exponent, value, expected in cases:
        at_exponent = found.subs(s, exponent)
        assert _roots_at(at_exponent, x**exponent, value, r) == expected, (exponent, value, at_exponent)
    assert found.subs(s, Integer(0)).subs(r, Integer(1)) == Reals
    # a parameter which is not known to be real on the right
    general = solveset(Eq(f, a), x, Reals)
    assert [_roots_at(general.subs(s, exponent), x**exponent, value, a)
            for exponent, value in ((Integer(2), Integer(4)), (Integer(3), Integer(-8)), (Integer(2), I),
                                    (Rational(1, 2), 2*I))] == [2, 1, 0, 0]
    # a number as the exponent
    assert solveset(Eq(x**pi, 2), x, Reals) == finite_set(Integer(2)**(1/pi))
    assert solveset(Eq(x**pi, -2), x, Reals).is_empty is True
    assert solveset(Eq(x**sqrt(2), r), x, Reals) \
        == Union(condition_set(x, r > 0, finite_set(r**(1/sqrt(2)))), condition_set(x, eq(r, 0), finite_set(Integer(0))))
    # an exponent which is not known to be real: the real solutions are spread over the branches of
    # the logarithm (x = E solves x**I = exp(I)), and the equation is left as it is
    b = Symbol('b')
    unsolved = solveset(Eq(x**b, a), x, Reals)
    assert isinstance(unsolved, ConditionSet) and unsolved.condition.has(x)
    assert Contains(s/2, Integers) in found.atoms(Contains) and ne(s, 0) in found.atoms(type(ne(s, 0)))
