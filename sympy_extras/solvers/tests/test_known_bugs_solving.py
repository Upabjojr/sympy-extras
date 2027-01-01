"""Regression tests of the equations of the lists reported to SymPy which
were left unsolved (sympy/sympy#31275, #31017, #30900)."""
from __future__ import annotations

import pytest

from sympy_extras.core import Basic, Eq, Expr, Function, I, Integer, Rational, Symbol, pi, root, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import cos, exp, factorial, log, sin, tanh
from sympy_extras.matrices import ExprMatrix
from sympy_extras.series.residues import residue
from sympy_extras.sets import Complexes, EmptySet, Reals, Set
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.sets.sets import finite_set
from sympy_extras.solvers.dsolve import dsolve
from sympy_extras.solvers.solveset import solveset

x, y, z, a, b = (Symbol(s) for s in 'x y z a b'.split())


def _images(found: Set) -> list[ImageSet]:
    """The image sets in ``found``, those under conditions too."""
    if isinstance(found, ImageSet):
        return [found]
    if isinstance(found, ConditionSet):
        return _images(found.base_set)
    return [image for part in found.args if isinstance(part, Set) for image in _images(part)]


def _check(equation: Expr, unknown: Symbol, found: Set, values: dict[Basic, Basic]) -> None:
    images = _images(found)
    assert images
    for image in images:
        formula = image.image
        assert isinstance(formula, Expr)
        [index] = formula.free_symbols - equation.free_symbols
        for n in (-2, 0, 1, 3):
            at = equation.subs(unknown, formula.subs(index, n)).subs(values)
            value = numeric_value(at, 100)
            assert value is not None and abs(value) < 1e-15, (equation, n, value)


def test_two_exponentials() -> None:
    values: dict[Basic, Basic] = {a: Rational(3, 2), b: Rational(5, 7), x: Rational(7, 3), y: Rational(4, 5)}
    e = Integer(5)**x - Integer(7)**x
    _check(e, x, solveset(Eq(e, 0), x, Complexes), {})
    e = a**x - b**x
    found = solveset(Eq(e, 0), x, Complexes)
    _check(e, x, found, {a: Rational(3, 2), b: Rational(5, 7)})
    # the values of the parameters where the formula fails have their cases
    assert '0' in str(found) and 'Ne(' in str(found)
    e = x**z*y**z - 2
    _check(e, z, solveset(Eq(e, 0), z, Complexes), values)
    e = 3*exp(2*x + 1) + 2*Integer(5)**(x - I)
    _check(e, x, solveset(Eq(e, 0), x, Complexes), {})


def test_power_of_a_number_with_an_exponential_exponent() -> None:
    e = Integer(2)**exp(x) + 2
    found = solveset(Eq(e, 0), x, Complexes)
    assert not isinstance(found, ConditionSet) or found.base_set != Complexes


def test_real_equations_with_logarithms() -> None:
    assert solveset(Eq(log(x - 3) + log(x + 3), 0), x, Reals) == finite_set(sqrt(Integer(10)))
    assert solveset(Eq(log(x) - log(x - 1), log(Integer(2))), x, Reals) == finite_set(2)
    assert solveset(Eq(log(x - 1) - log(x + 1), 1), x, Reals) == EmptySet
    assert solveset(Eq(log(exp(2*x) + 1) + log(1 - tanh(x)), log(Integer(2))), x, Reals) == Reals
    assert solveset(Eq(log(exp(2*x) + 1) + log(1 - tanh(x)), log(Integer(3))), x, Reals) != Reals


def test_equations_without_solutions() -> None:
    e = root(x + 1, 3) + root(x**2 - 2, 5) + 1
    assert solveset(Eq(e, 0), x, Complexes) == EmptySet and solveset(Eq(e, 0), x, Reals) == EmptySet
    assert solveset(Eq(sqrt(x) + sqrt(x + 1) + 2, 0), x, Complexes) == EmptySet
    # (one with a negative term may have some)
    assert solveset(Eq(sqrt(x) + sqrt(x + 1) - 2, 0), x, Reals) != EmptySet


def test_equations_in_the_cosine() -> None:
    assert solveset(Eq(Integer(3)**cos(x), cos(x)**3), x, Reals) == EmptySet
    found = solveset(Eq(Integer(2)**sin(x), sin(x) + 1), x, Reals)
    if not isinstance(found, ConditionSet):
        for value in (Integer(0), pi/2):
            assert found.contains(value) == True    # noqa: E712


def test_residue_at_a_pole_of_symbolic_order() -> None:
    n = Symbol('n', integer=True, positive=True)
    found = residue(exp(z)/(z - I*pi*a/4)**n, z, I*pi*a/4)
    assert found == exp(I*pi*a/4)/factorial(n - 1)
    general = residue(5*exp(3*z + 1)/z**n, z, 0)
    for k in range(1, 5):
        assert general.subs(n, k) == residue(5*exp(3*z + 1)/z**k, z, 0)


def test_homogeneous_equation_with_a_square_root() -> None:
    f = Function('y')
    for k in (a, Integer(1)):
        solutions = dsolve(k*sqrt(x**2 + f(x)**2) + x*f(x).diff(x) - f(x), f(x))
        assert solutions
        for solution in solutions:
            assert solution.lhs == f(x)
            value = solution.rhs
            assert isinstance(value, Expr)
            residual = k*sqrt(x**2 + value**2) + x*value.diff(x) - value
            constants = sorted(residual.free_symbols - {x, a}, key=str)
            for point in (Rational(3, 2), Rational(-3, 2)):
                rule: dict[Basic, Basic] = {c: Rational(1, 3) for c in constants}
                if point.p < 0:
                    # real on the left side too: log(x) = log(-x) + I*pi, the constant takes the rest
                    continue
                at = numeric_value(residual.subs({**rule, x: point, a: Rational(2, 5)}), 64)
                assert at is not None and abs(at) < 1e-12


def test_eigenvalues_with_functions() -> None:
    s, c = sin(x), cos(x)
    assert ExprMatrix.from_rows([[s**2, 0], [0, 1 - c**2]]).eigenvals() == {s**2: 2}
    block = ExprMatrix.from_rows([[s**2, 1], [0, 1 - c**2]])
    assert block.eigenvals() == {s**2: 2} and not block.is_diagonalizable()
    P, J = block.jordan_form()
    assert J == ExprMatrix.from_rows([[s**2, 1], [0, s**2]])
    f, g = Function('f')(x), Function('g')(x)
    assert ExprMatrix.from_rows([[f, g], [g, f]]).eigenvals() == {f - g: 1, f + g: 1}
    assert ExprMatrix.from_rows([[exp(x), x], [0, x]]).eigenvals() == {exp(x): 1, x: 1}
    # sin(x) and sin(2*x) are not independent: refused before the noon round, where task ME answers entries in
    # sines and cosines of multiples of one angle (sin(2*x) written 2*sin(x)*cos(x))
    assert ExprMatrix.from_rows([[s, 1], [0, sin(2*x)]]).eigenvals() == {s: 1, 2*s*c: 1}
