"""Tests of the native Trager algorithm (:mod:`sympy_extras.integrals.trager`)
on the objects of the core; the old API on SymPy objects is tested in
test_trager.py through :mod:`sympy_extras.integrals.trager_sympy`."""
from __future__ import annotations

from fractions import Fraction

from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import log, sqrt
from sympy_extras.integrals import trager
from sympy_extras.integrals.trager import (hermite_reduce_algebraic, is_nonelementary_algebraic,
                                           trager_antiderivative, trager_reduce)
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.polyclasses import DensePoly
from sympy_extras.polys.polyerrors import NotInvertible
from sympy_extras.polys.polytools import cancel
from sympy_extras.simplify.simplify import simplify

x, a, b, c = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('c')


def _is_antiderivative(F: Expr, f: Expr) -> bool:
    return cancel(diff(F, x) - f) == 0 or simplify(diff(F, x) - f) == 0


def test_square_roots() -> None:
    cases = [
        (1 / (x * sqrt(x**2 + 1)), '-log((sqrt(x**2 + 1) + 1)/x)'),
        (x / sqrt(x**4 + 1), 'log(x**2 + sqrt(x**4 + 1))/2'),
        (1 / sqrt(x**2 - 1), 'log(x + sqrt(x**2 - 1))'),
        (1 / (x * sqrt(x**3 + 1)), '-log((x**3/2 + sqrt(x**3 + 1) + 1)/x**3)/3'),
    ]
    for f, expected in cases:
        F = trager_antiderivative(f, x)
        assert F is not None and str(F) == expected, (f, F)
        assert _is_antiderivative(F, f)
    # residues in QQ(sqrt(2), I) and QQ<I>: logarithms with complex
    # coefficients, written in real form since the integration round of
    # 2026-12-29 (task T4: arctangents)
    for f in [(x**2 - 1) / ((x**2 + 1) * sqrt(x**4 + 1)), 1 / ((x**2 + 1) * sqrt(x**2 + 2))]:
        F = trager_antiderivative(f, x)
        assert F is not None and not F.has(I) and _is_antiderivative(F, f)


def test_hermite_reduction_and_the_remainder() -> None:
    assert str(hermite_reduce_algebraic(x**2 / sqrt(x**2 + 1), x)) == '(x*sqrt(x**2 + 1)/2, -1/(2*sqrt(x**2 + 1)))'
    assert str(trager_reduce(1 / sqrt(x**3 + 1), x)) == '(0, 1/sqrt(x**3 + 1))'
    f = (2 * x**2 + 1) / ((x**2 + 1) * sqrt(x**4 + x**2 + 1))
    found = trager_reduce(f, x)
    assert found is not None
    F, h = found
    assert str(h) == '3/(2*sqrt(x**4 + x**2 + 1))' and _is_antiderivative(F, f - h)
    assert is_nonelementary_algebraic(f, x) is True
    assert is_nonelementary_algebraic(x / sqrt(x**4 + 1), x) is False
    # (undecided before round 32: the divisor is not torsion, test_round32_TR.py)
    assert is_nonelementary_algebraic(1 / ((x - 1) * sqrt(x**3 + 1)), x) is True


def test_parameters() -> None:
    # the logarithmic part over QQ(a)
    F = trager_antiderivative(1 / sqrt(x**2 + a), x)
    assert F is not None and _is_antiderivative(F, 1 / sqrt(x**2 + a))
    # the parameters of the typed polynomials are known by their names:
    # the answer had the plain symbol p in place of the positive one
    p = Symbol('p', positive=True)
    F = trager_antiderivative(1 / sqrt(x**2 + p), x)
    assert F is not None and F.free_symbols == {x, p}
    # the integrand f - h checked is 0, free of p: the sample points were
    # all refused (p + x**2 has no value) and the reduction was None
    assert str(hermite_reduce_algebraic(1 / sqrt(x**2 + p), x)) == '(0, 1/sqrt(p + x**2))'
    # FriCAS's test 295: residues algebraic over QQ(a, b, c), the parameters
    # made rational and the algorithm rerun (the radicand of the new
    # parameters has rational coefficients in them, QQ(delta), not EX:
    # it was left undecided)
    f = sqrt(a + b * x**2 + c * x**4) / (a - c * x**4)
    F = trager_antiderivative(f, x)
    assert F is not None and F.has(sqrt(a + b * x**2 + c * x**4))


def test_rational_parameters() -> None:
    found = trager._rational_parameters([sqrt(b - 2 * sqrt(a) * sqrt(c)) / 4, sqrt(c)], [a, b, c])
    assert found is not None
    substitution, back = found
    assert set(substitution) <= {a, b, c}
    assert all(isinstance(value, Expr) and not any(trager._half_integer(node) for node in trager._pows(value))
               for value in substitution.values())
    assert all(isinstance(value, Expr) and any(trager._half_integer(node) for node in trager._pows(value))
               for value in back.values())
    # a root linear in no parameter: no reparametrization
    assert trager._rational_parameters([sqrt(a**2 + 1)], [a]) is None


def test_roots_of_index_n() -> None:
    cases = [x**2 * (x**3 + 1)**Rational(1, 3), x**2 * (x**3 + a)**Rational(1, 3), 1 / (x * (x**3 + 1)**Rational(1, 3)),
             1 / (x**3 + 1)**Rational(1, 3), 1 / (x * (x**4 + 1)**Rational(1, 4))]
    for f in cases:
        F = trager_antiderivative(f, x)
        assert F is not None, f
        assert not F.has(I), f
    assert trager_antiderivative(x / (x**3 + 1)**Rational(1, 3), x) is None
    parsed = trager._root_components(1 / (1 + (x**3 + 1)**Rational(1, 3)), x)
    assert parsed is not None
    P, n, components = parsed
    assert n == 3 and [cancel(component * (x**3 + 2)) for component in components] == [1, -1, 1]
    # not squarefree, a square root, two radicands: not this route
    assert trager._root_components((x**2 * (x + 1))**Rational(1, 3), x) is None
    assert trager._root_components(sqrt(x**3 + 1), x) is None
    assert trager._root_components((x + 1)**Rational(1, 3) * (x + 2)**Rational(1, 3), x) is None


def test_the_arctangents_of_index_n_do_not_jump_inside_the_real_domain() -> None:
    import mpmath
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.integrals.definite import _numeric_function
    # the bug: the antiderivative of 1/(x**3 + 1)**(1/3) had atan(sqrt(3)*(x**3 + 1)**(1/3)/(2*x + (x**3 +
    # 1)**(1/3))), which jumps by pi at x = -3**(1/3)/3: its increase over (-79/100, 16/25) was -0.3567 where
    # the integral is 1.4571 (sqrt(3)*pi/3 apart)
    for f, low, high in ((1 / (x**3 + 1)**Rational(1, 3), Rational(-79, 100), Rational(16, 25)),
                         (1 / (x**4 + 1)**Rational(1, 4), Rational(-2), Rational(3, 2))):
        F = trager_antiderivative(f, x)
        assert F is not None, f
        with mpmath.workdps(30):
            increase = numeric_value(F.subs(x, high) - F.subs(x, low), 100)
            assert increase is not None
            ends = [mpmath.mpf(end.p) / end.q for end in (low, high) if isinstance(end, Rational)]
            quadrature = mpmath.quad(_numeric_function(f, x), ends)
            assert abs(increase - quadrature) < 1e-20, f


def test_a_linear_radicand_is_one_rational_integral() -> None:
    import mpmath
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.elementary.exponential import Log
    from sympy_extras.integrals.definite import _numeric_function
    # the bug: the components of 1/(sqrt(x) + x**(1/3)) in x**(k/6), integrated one by one, have poles at x = 1
    # which cancel in their sum, and their logarithms, -log(x - 1) + 2*log(x**(1/6) - 1) - 2*log(x**(1/3) - 1)
    # - ..., made the antiderivative 2*I*pi off for 0 < x < 1: its increase over (1/2, 3/2) was not real
    for f in (1 / (sqrt(x) + x**Rational(1, 3)), 1 / (sqrt(3*x - 2) + (3*x - 2)**Rational(1, 3))):
        F = trager_antiderivative(f, x)
        assert F is not None, f
        assert len(F.atoms(Log)) == 1, F
        with mpmath.workdps(30):
            increase = numeric_value(F.subs(x, Rational(3, 2)) - F.subs(x, Rational(9, 10)), 100)
            assert increase is not None
            quadrature = mpmath.quad(_numeric_function(f, x), [mpmath.mpf(9)/10, mpmath.mpf(3)/2])
            assert abs(increase - quadrature) < 1e-20, f


def test_hermite_reduction_and_residues_on_the_curve_of_index_n() -> None:
    P = DensePoly.from_expr(x**3 + 1, x, QQ)
    y = (x**3 + 1)**Rational(1, 3)
    A = 1 / (x**4 * (x**3 + 1))
    reduced = trager._hermite_index_n(A, P, 3, 2, x)
    assert reduced is not None
    terms, M, D = reduced
    assert D.to_expr() == x and all(T.to_expr() != 1 for _, T in terms)
    exact: Expr = Integer(0)
    for S_, T_ in terms:
        exact = exact + S_.to_expr() * y**2 / T_.to_expr()
    assert simplify(diff(exact, x) + M.to_expr() * y**2 / (D.to_expr() * (x**3 + 1)) - A * y**2) == 0
    for A_ in [x / (x**3 + 1), 1 / (x**2 * (x**3 + 1)), 1 / ((x + 1) * (x**3 + 1))]:
        assert trager._hermite_index_n(A_, P, 3, 2, x) is None, A_
    one = DensePoly.from_expr(Integer(1), x, QQ)
    assert trager._residue_at_infinity(one, one, P, 3, 2) == 1
    assert trager._residue_at_infinity(one, DensePoly.from_expr(x, x, QQ), P, 3, 2) == 0
    N = trager._NumberField([Rational(-1, 2) + sqrt(3) * I / 2])
    K = N.field
    zeta = N.coordinates[Rational(-1, 2) + sqrt(3) * I / 2]
    basis = trager._rational_basis([K.one, zeta, K.mul(zeta, zeta)], K)
    assert basis is not None and basis[0] == [0, 1]
    assert basis[1] == [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)], [Fraction(-1), Fraction(-1)]]


def test_the_inverse_modulo_a_polynomial_over_the_gaussian_parametric_field() -> None:
    F = trager._algebraic_parametric(trager._gaussian(), [a, b])
    G = F.from_expr(x**2 - (a**2 + b**2) / 4, x)
    p = F.from_expr(4 * x**3, x).mul_ground(F.element(I * b / (a**2 + b**2)))
    inverse = trager._inverse(p, G)
    assert F.poly_expr((p * inverse).rem(G)) == 1
    try:
        trager._inverse(F.from_expr(x, x), F.from_expr(x**2, x))
        assert False
    except NotInvertible:
        pass


def test_number_fields_of_the_constants() -> None:
    N = trager._NumberField([sqrt(2), I])
    assert N.degree == 4
    L = trager._algebraic(N)
    assert L.expr(L.element(sqrt(2) * I + 1)) == 1 + sqrt(2) * I
    assert L.expr(L.domain.mul(L.element(sqrt(2)), L.element(sqrt(2)))) == 2


def test_the_general_curve() -> None:
    F = trager_antiderivative(sqrt(x) + sqrt(x + 1), x)
    assert F is not None and _is_antiderivative(F, sqrt(x) + sqrt(x + 1))
    F = trager_antiderivative(sqrt(x) * sqrt(x + 1), x)
    assert F is not None and F.has(sqrt(x) * sqrt(x + 1))


def _imaginary_part_at(F: Expr, point: Expr) -> float:
    from sympy_extras.core.evalf import numeric_value
    value = numeric_value(F.subs(x, point), 100)
    assert value is not None
    return float(value.imag)


def test_logarithms_do_not_jump_where_the_integrand_is_continuous() -> None:
    # the derivative of log(3*x - 1 + (2*x - 3)*y), y = sqrt(2*x**2 + x - 2),
    # was integrated to log(N/d)/2 + log(8*d)/2 with d of degree 4: the two
    # logarithms jump by I*pi/2 each, in the same direction, at the real
    # roots of d, where the integrand is continuous (F(-1.5) - F(-3.3) was
    # off by I*pi); now log(N)/2
    y = sqrt(2 * x**2 + x - 2)
    f = diff(log(3 * x - 1 + (2 * x - 3) * y), x)
    F = trager_antiderivative(f, x)
    assert F is not None and _is_antiderivative(F, f)
    for left, right in [(Rational(-33, 10), Rational(-3, 2)), (Rational(216, 100), Rational(257, 100))]:
        assert abs(_imaginary_part_at(F, right) - _imaginary_part_at(F, left)) < 1e-20
    # the same with opposite coefficients: -log(N/d)/4 + log(18*d)/4 jumped
    # by I*pi/2 at the root x = 0 of d; now the conjugate logarithm
    P = -2 * x**4 + 3 * x**3 + 3 * x**2 + 3 * x + 1
    g = 3 * sqrt(P) + log(-x - 3 * sqrt(P) - 3) / 2
    f = diff(g, x)
    F = trager_antiderivative(f, x)
    assert F is not None and _is_antiderivative(F, f)
    assert abs(_imaginary_part_at(F, Rational(7, 100)) - _imaginary_part_at(F, Rational(-18, 100))) < 1e-20


def test_square_root_component_logarithms_do_not_jump() -> None:
    # the bug: the derivative of log(y + 1)/3, y = (1 - 3*x - 2*x**2)**(1/4), integrated to -log(y - 1)/6 +
    # log(y + 1)/6 + log(N)/12 with N = x**2 + 3*x/2 + sqrt(1 - 3*x - 2*x**2) - 1 = -(y**2 - 1)**2/2: the first
    # term jumps by I*pi/6 at x = -3/2 (y = 1), where the integrand is continuous; now log(y + 1)/3
    for P, c, left, right in [(1 - 3 * x - 2 * x**2, 1, Rational(-16, 10), Rational(-139, 100)),
                              (x**2 - 3 * x, 2, Rational(-439, 100), Rational(-108, 100))]:
        y = P**Rational(1, 4)
        f = diff(log(y + c) / 3, x)
        F = trager_antiderivative(f, x)
        assert F is not None and _is_antiderivative(F, f)
        assert abs(_imaginary_part_at(F, right) - _imaginary_part_at(F, left)) < 1e-20, F
