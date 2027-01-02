"""Noon round, task PA: the full partial fraction decomposition with
parameters and algebraic numbers together (it raised "not ported yet"),
and the cases of the isolated values of the parameters (``cases=True``).

Every decomposition is checked against the rational function at values
of the parameters of both signs and complex ones, and at real and complex
points: the sums over the roots of a ``RootSum`` are taken over the roots
which mpmath's ``polyroots`` finds at 60 digits (an oracle independent
of the package's roots), the agreement asked to 40 digits."""
from __future__ import annotations

from typing import Optional

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, sqrt
from sympy_extras.core._precision import working_digits
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.core.numbers import Float
from sympy_extras.core.relational import Eq
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.polys.domains.sparsepolynomialring import IntegerPolynomialRing
from sympy_extras.polys.partfrac import _TowerField, apart
from sympy_extras.polys.rootoftools import RootSum, polynomial_coefficients

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
_BITS = 200


def _number(v: mpmath.mpc) -> Expr:
    return Float(mpmath.nstr(v.real, 70), 70) + I*Float(mpmath.nstr(v.imag, 70), 70)


def _value(e: Expr, at: dict[Basic, Basic]) -> Optional[mpmath.mpc]:
    """The value of ``e`` at ``at``, each ``RootSum`` the sum of its
    function over the roots of its polynomial which mpmath finds."""
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(RootSum):
        assert isinstance(node, RootSum)
        coefficients = [numeric_value(c, _BITS) for c in polynomial_coefficients(node.expr.xreplace(at), node.variable)]
        if any(c is None for c in coefficients):
            return None
        with working_digits(60):
            roots = mpmath.polyroots(coefficients, maxsteps=500, extraprec=400)
        body = node.fun.expr.xreplace(at)
        total: Expr = Integer(0)
        for r in roots:
            term = body.xreplace({node.fun.variables[0]: _number(r)})
            assert isinstance(term, Expr)
            total = total + term
        rule[node] = total
    replaced = e.xreplace(rule).xreplace(at)
    assert isinstance(replaced, Expr)
    return numeric_value(replaced, _BITS)


_PARAMETERS: list[dict[Symbol, Expr]] = [
    {a: Rational(7, 3), b: Rational(5, 2)}, {a: Rational(-9, 4), b: Rational(-2, 7)},
    {a: Rational(3, 5) + I*Rational(4, 3), b: Rational(-1, 2) + I*Rational(2, 5)}]
_POINTS: list[Expr] = [Rational(-17, 5), Rational(3, 11) + I*Rational(7, 5)]


def _agrees(f: Expr, found: Expr) -> bool:
    for values in _PARAMETERS:
        for v in _POINTS:
            at: dict[Basic, Basic] = {s: w for s, w in values.items()}
            at[x] = v
            want, got = numeric_value(f.xreplace(at), _BITS), _value(found, at)
            if want is None or got is None or abs(want - got) > mpmath.mpf(10)**-40 * max(1, abs(want)):
                return False
    return True


def test_full_decomposition_with_parameters_and_algebraic_numbers() -> None:
    # these raised NotImplementedError ("the full partial fraction decomposition with algebraic coefficients and
    # parameters together is not ported yet"): a repeated factor of degree two or more
    cases: list[Expr] = [
        1/((x**2 + a)**2*(x - I)), 1/((x**2 + a)**2*(x - sqrt(2))), 1/(x**3 + a*x + I)**2, 1/(x**2 + I*a)**2,
        x/((x**2 + sqrt(2)*a)**2*(x + 1)), 1/(x**2 - 2*a*x + I)**2, (x**5 + I)/((x**2 + a)**2*(x - I)**2),
        1/(x**2 + a*I)**3, 1/((x**2 + a*x + b)**2*(x - I)), (x**2 + sqrt(3)*a)/((x**2 - sqrt(3))**2*(x - a)),
        1/(a*x**2 + I*x + 1)**2, (a*x**3 + I)/(x**2 + 2**Rational(1, 3)*a)**2, 1/((x**2 + a)*(x**2 + I)**2),
        (x + sqrt(2) + I)/((x**2 + a)**2*(x - sqrt(2))), 1/(x**3 - a*I)**2, 1/((x**2 + sqrt(2)*x + a)**3)]
    for f in cases:
        found = apart(f, x, full=True)
        assert found.has(RootSum), f
        assert _agrees(f, found), f


def test_one_sum_for_each_irreducible_factor() -> None:
    # the terms of coprime factors of one multiplicity are sums over each factor (the square-free decomposition
    # gave one sum over their product, RootSum(_a**5 + _a**3*(a + 1) + _a**2*I + _a*a + I*a, ...)); the terms of
    # the linear factors are written with their roots
    f = (x + I*a)/((x**2 + a)*(x**3 + x + I))
    found = apart(f, x, full=True)
    assert sorted(node.degree for node in found.atoms(RootSum) if isinstance(node, RootSum)) == [2, 3]
    assert _agrees(f, found)
    g = 1/((x - I)*(a*x + 1)*(x**2 + a)**2)
    found = apart(g, x, full=True)
    assert [node.degree for node in found.atoms(RootSum) if isinstance(node, RootSum)] == [2, 2]
    assert _agrees(g, found)


def test_tower_field_arithmetic() -> None:
    # QQ(a, b)(theta) with theta**3 = 2: products and the inverses by the fraction-free elimination
    R = IntegerPolynomialRing(['a', 'b'])
    K = _TowerField(R, [1, 0, 0, -2])
    A, B = R.from_expr(a), R.from_expr(b)
    u = K.new([A, R.from_int(3), R.add(A, B)], R.from_expr(2*a**2 - b))
    v = K.new([R.one, R.zero], R.one)
    assert K.mul(v, K.mul(v, v)) == K.from_int(2)
    for w in (u, K.add(u, v), K.mul(u, u), K.new([R.mul(A, A), B], R.one)):
        assert K.is_one(K.mul(w, K.invert(w)))
    assert K.is_zero(K.sub(K.add(u, v), K.add(v, u)))


def _check_cases(f: Expr, found: Expr) -> None:
    from sympy_extras._special_values import condition_point, replaced_at_point
    assert isinstance(found, Piecewise)
    for branch in found.args:
        value, condition = branch.args
        assert isinstance(condition, Boolean)
        point = condition_point(condition)
        assert point is not None, condition
        g = replaced_at_point(f, point)
        assert isinstance(value, Expr)
        assert _agrees(g, value), (f, condition)


def test_cases_of_isolated_parameter_values() -> None:
    # the generic decomposition divides by a - 1, a, a - b ...: cases=True gives the values where it is undefined
    # cases of their own
    found = apart(1/((x - a)*(x - 1)), x, cases=True)
    assert isinstance(found, Piecewise) and found.args[0].args == ((x - 1)**-2, Eq(a, 1))
    _check_cases(1/((x - a)*(x - 1)), found)
    found = apart(1/(x**2 + a), x, full=True, cases=True)
    assert isinstance(found, Piecewise) and found.args[0].args == (x**-2, Eq(a, 0))
    found = apart(1/((x - a)*(x - b)), x, cases=True)
    assert isinstance(found, Piecewise) and found.args[0].args == ((x - b)**-2, Eq(a, b))
    for f, full in ((1/((x**2 + a)**2*(x - I)), True), (1/((a*x + 1)*(x + 1)), True), (1/(x**2 - 2*a*x + 1)**2, True),
                    (1/(x**3 + a*x + sqrt(2)), True), (x/(x**2 + a*x + b), True), (1/(a*x**2 + x + 1), True),
                    ((x + a)/((x - 1)**2*(x - a)), False), (x**3/((a*x - 1)**2*(x + 2)), False),
                    (1/((x - a)*(x - b)*(x - 1)), True)):
        found = apart(f, x, full=full, cases=True)
        _check_cases(f, found)
    # no parameters, or no real point: the generic decomposition
    assert apart(1/((x - 1)*(x + 2)), x, cases=True) == apart(1/((x - 1)*(x + 2)), x)
    from sympy_extras.settings import configure
    with configure(complex_special_values=False):
        assert not isinstance(apart(1/((x - I*a)*(x + 1)), x, cases=True), Piecewise)
    # the complex points a = I (a double pole) and a = -I (the generic form divides by a**2 + 1) with
    # settings.complex_special_values, on by default
    found = apart(1/((x - I*a)*(x + 1)), x, cases=True)
    assert isinstance(found, Piecewise) and [branch.cond for branch in found.args[:2]] == [Eq(a, -I), Eq(a, I)]
    _check_cases(1/((x - I*a)*(x + 1)), found)


def test_cases_where_a_sum_loses_roots() -> None:
    # I*RootSum(_a**2*a + I, Lambda(_a, _a/(-_a + x)))/2 has no denominator which vanishes at a = 0, where its
    # polynomial is the constant I: the sum over no roots is 0 there, not 1/I
    f = 1/(a*x**2 + I)
    found = apart(f, x, full=True, cases=True)
    assert isinstance(found, Piecewise) and found.args[0].args == (-I, Eq(a, 0))
    _check_cases(f, found)


def test_full_decomposition_with_a_transcendental_coefficient() -> None:
    # pi, E, log(2), exp(a) (with exp(2*a) = exp(a)**2) raised NotImplementedError with full=True: one
    # transcendental number or function is a parameter of its own
    from sympy_extras.core import E, pi
    from sympy_extras.functions import exp, log
    cases: list[Expr] = [1/(x**2 + pi), 1/(x**2 + pi)**2, 1/((x - exp(a))**2*(x**2 + 1)), 1/(x**3 + log(Integer(2))*x + 1),
                         1/((x - I)*(x**2 + pi*a)), 1/(x**2 + E)**2, 1/(x**2 + log(a))**2, 1/(x**2 + exp(a) + exp(2*a))]
    for f in cases:
        found = apart(f, x, full=True)
        assert found.has(RootSum), f
        assert _agrees(f, found), f
    # radicals of the parameters, and pi with E (Schanuel's conjecture), since batch 40 (task B40M); two logarithms,
    # whose independence is not assumed, are refused
    for f in (1/(x**2 + sqrt(a)), 1/((x**2 + E)*(x**2 + pi))):
        assert _agrees(f, apart(f, x, full=True)), f
    import pytest
    with pytest.raises(NotImplementedError):
        apart(1/((x**2 + log(Integer(2)))*(x**2 + log(Integer(3)))), x, full=True)


def test_decomposition_with_algebraic_numbers_in_the_numerator_only() -> None:
    # raised CoercionFailed ("ZZ_I not ported yet", "in EX"): the denominator has no algebraic number, or the
    # linear system of the undetermined numerators was not solved; now over QQ(a)(theta) by the extended
    # Euclidean algorithm
    cases: list[Expr] = [(3*a*x/2 + 2*x**2 - I/2)/x**6, (a/2 - 2*2**Rational(1, 3)*x)/((x - a)*(x - 2)),
                         (a*x + sqrt(2))/(x**2 + 1)**3, (a*x**2 + I)/((x - 1)**2*(x + 2))]
    for f in cases:
        found = apart(f, x)
        assert _agrees(f, found), f
    assert apart((a*x + sqrt(2))/(x**2 + 1)**3, x) == (a*x + sqrt(2))/(x**2 + 1)**3


def test_no_cancellation_over_EX_and_inverses_by_elimination() -> None:
    # minutes: the cancellation over EX first (with and without full), then the Euclidean algorithm over
    # QQ(a, b)(theta) for the inverses modulo the factors (40 s of CPU for the second); now one second each
    from sympy_extras._timeout import clock
    from sympy_extras.settings import settings
    cases: list[Expr] = [
        (-3*a*x**3 + 2*b*x**2 + 3*sqrt(3)/2)/((b + x)**3*(x + 1)*(x**2 - 3*x - 2**Rational(1, 3))),
        1/((x - sqrt(3)/2)**3*(x**2 - x + Rational(3, 2))*(sqrt(3)*a*x**2 + 3*b*x + x**3 + 1))]
    for f in cases:
        for full in (True, False):
            start = clock()
            found = apart(f, x, full=full)
            assert clock() - start < 20*settings.time_scale, (f, full)
            assert _agrees(f, found), (f, full)
