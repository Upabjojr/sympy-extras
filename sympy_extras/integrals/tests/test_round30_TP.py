"""Integration round 30, task TP: the logarithmic part of Trager's
algorithm on a general curve with symbolic parameters
(:mod:`sympy_extras.integrals.curves_parametric_logs`).

The residues are algebraic over the field `\\mathbb{Q}(a)` of the
parameters; the antiderivatives are checked by differentiation at real
points of both signs and at complex points, for positive, negative and
complex values of the parameters. Every verdict is for generic values of
the parameters (docs/conventions.md, "Parameters on a general curve")."""
from __future__ import annotations

import random
import subprocess
import sys

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.numbers import I
from sympy_extras.core.power import pow
from sympy_extras.functions import sqrt
from sympy_extras.integrals import curves_parametric_logs as logs
from sympy_extras.integrals.curves import curve_antiderivative, curve_reduce, is_nonelementary_on_curve
from sympy_extras.integrals.curves import _combination, _hermite_steps
from sympy_extras.integrals.curves_parametric import (ParametricIntegrand, _regular_integer, _Transformed,
                                                      integrate_on_parametric_curve, parametric_curve_reduce)
from sympy_extras.polys.domains.sparsefractionfield import SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing

x = Symbol('x')
a = Symbol('a')
b = Symbol('b')

#: values of a parameter: positive, negative, complex
PARAMETER_VALUES = [Rational(3, 2), Rational(-2), Rational(1, 2) + I]


def _vanishes(e: Expr, parameters: list[Symbol]) -> None:
    """``e`` is zero at real points of both signs and at complex points,
    for positive, negative and complex values of the parameters."""
    for value in PARAMETER_VALUES:
        fixed: dict[Symbol, Expr] = {p: value + k for k, p in enumerate(parameters)}
        rng = random.Random(7)
        checked = 0
        for _ in range(30):
            point = Rational(rng.randint(-300, 300), 100)
            found = reliable_complex(e, 30, {x: point, **fixed})
            if found is None:
                continue
            assert abs(found) < 1e-15, (e, value, point, found)
            checked += 1
            if checked >= 3:
                break
        assert checked > 0, (e, value)
        for complex_point in [Rational(1, 3) + I / 2, -Rational(7, 5) + 2 * I]:
            found = reliable_complex(e, 30, {x: complex_point, **fixed})
            if found is not None:
                assert abs(found) < 1e-15, (e, value, complex_point, found)


def _elementary(f: Expr, parameters: list[Symbol]) -> Expr:
    """The antiderivative found, checked."""
    result = integrate_on_parametric_curve(f, x)
    assert result.nonelementary is False and result.reason == 'elementary', (f, result.reason)
    assert result.logarithms is not None and result.logarithms.terms
    F = result.elementary_part()
    _vanishes(diff(F, x) - f, parameters)
    return F


def test_residue_field() -> None:
    # Q(a)(sqrt(a**2 + 1)) and Q(a)(cbrt(a), zeta_3): the tower, the
    # roots of the polynomial split, their expressions in radicals
    C = SparseFractionField(RationalPolynomialRing(('a',)))
    one = C.one
    a_ = C.gens[0]
    field, roots = logs.splitting_field([one, C.zero, C.neg(C.add(C.mul(a_, a_), one))], C)
    assert field.degree == 2 and len(roots) == 2
    assert {field.expression(r) for r in roots} == {sqrt(a**2 + 1), -sqrt(a**2 + 1)}
    # t**3 - a: a field of degree 6 (the cube roots of unity adjoined)
    field, roots = logs.splitting_field([one, C.zero, C.zero, C.neg(a_)], C)
    assert field.degree == 6 and len(roots) == 3
    K = field.K
    for r in roots:
        assert K.sub(K.mul(K.mul(r, r), r), field.constant(a_)) == K.zero
        e = field.expression(r)
        assert e is not None
        for value in PARAMETER_VALUES:
            found = reliable_complex(pow(e, 3) - a, 30, {a: value})
            assert found is not None and abs(found) < 1e-15


def test_genus_zero_logarithms() -> None:
    # Before: None (the logarithmic part was not computed with parameters).
    # The curve y**2 = x**2 + 1 has genus zero: every divisor of degree
    # zero is principal (over the field of the residues, Hilbert's
    # theorem 90), the residues +-1/sqrt(a**2 + 1) give one logarithm.
    F = _elementary(1 / ((x - a) * sqrt(x**2 + 1)), [a])
    assert F.has(sqrt(a**2 + 1))
    # residues +-1/sqrt(a): sqrt(a) of the parameter only in the answer
    _elementary(1 / (x * sqrt(x**2 + a)), [a])
    # two parameters
    _elementary(1 / ((x - a) * sqrt(x**2 + b)), [a, b])


def test_genus_one_torsion() -> None:
    # Before: None. y**2 = x**4 + 1 has genus one; the residues of
    # x/((x**2 - a) y) are +-1/(2 sqrt(a**2 + 1)) at the four places
    # above x**2 = a, the divisor of the residues is principal (the
    # function is that of the substitution u = x**2, a curve of genus
    # zero), found with n = 1 and checked exactly over the field of the
    # residues.
    _elementary(x / ((x**2 - a) * sqrt(x**4 + 1)), [a])


def test_genus_one_cube_roots() -> None:
    # Before: None. y**3 = x**3 + a has genus one; the residues of
    # 1/(x y) at the three places above x = 0 are the cube roots of
    # 1/a over 3 (a field of degree 6 over Q(a)); their divisors are
    # torsion (orders found at a good specialisation of a, then the
    # function found over Q(a)(cbrt(a), zeta_3)) and the logarithms
    # integrate 1/(x y) exactly.
    _elementary(1 / (x * pow(x**3 + a, Rational(1, 3))), [a])
    # with a Hermite part: (x**3 + a)**(1/3)/x**2 (round 29's example of
    # the Hermite reduction with parameters, its remainder undecided then)
    _elementary(pow(x**3 + a, Rational(1, 3)) / x**2, [a])


def test_parameters_in_the_rational_part() -> None:
    # Before: None (test_round29_T2 asserted it). The curve y**3 = x**3 + 1
    # has no parameter, the residues are a/3 times the cube roots of
    # unity: two divisors of torsion, a logarithm each.
    _elementary(a / (x * pow(x**3 + 1, Rational(1, 3))), [a])


def _logarithmic_part(f: Expr) -> logs.LogarithmicPart:
    """The logarithmic part of ``f`` itself (not round 29's test at a
    specialisation, which integrate_on_parametric_curve runs after it)."""
    integrand = ParametricIntegrand(f, x)
    T = _Transformed(integrand, _regular_integer(integrand))
    E = T.field
    basis = E.normal_basis()
    orders = E.pole_orders_at_infinity(basis)
    _, A, D = _hermite_steps(E, basis, T.integrand_element)
    return logs.logarithmic_part(E, basis, orders, A, D, _combination(E, A, D, basis), integrand.curve_coefficients)


def test_not_torsion_by_the_logarithmic_part() -> None:
    # Already True by round 29's test at a specialisation; now also by the
    # logarithmic part itself: at a good specialisation of a the reduction
    # of the divisor of the residues has no principal multiple dividing
    # the bound on the torsion (reduction modulo primes), and the
    # reduction is injective on the torsion (a smooth family of curves, a
    # place of residue characteristic zero), so the generic divisor is
    # not torsion and the integral not elementary (Trager's theorem).
    for f in [1 / ((x - a) * sqrt(x**3 + 1)), x / ((x - a) * pow(x**3 + 1, Rational(1, 3)))]:
        found = _logarithmic_part(f)
        assert found.nonelementary is True and found.reason == 'not torsion', f
        assert is_nonelementary_on_curve(f, x) is True


def test_modular_exclusion_agrees_with_the_number_field() -> None:
    # The multiples excluded modulo a prime are not principal over the
    # number field of the specialisation (the reduction of a matrix has a
    # rank at most that of the matrix), and the multiples principal there
    # are not excluded. On x**3 + y**3 = 1 the three points at infinity are
    # flexes: their differences are of order 3.
    f = x / ((x - a) * pow(x**3 + 1, Rational(1, 3)))
    integrand = ParametricIntegrand(f, x)
    T = _Transformed(integrand, _regular_integer(integrand))
    E = T.field
    basis = E.normal_basis()
    orders = E.pole_orders_at_infinity(basis)
    _, A, D = _hermite_steps(E, basis, T.integrand_element)
    C = E.K
    assert isinstance(C, SparseFractionField)
    D0 = E.R.exquo(D, E.R.gcd(D, logs._basis_discriminant(E, basis)))
    setup = logs._setup_on(E, basis, orders, D0, logs._alpha(E, A, D, D0))
    field, residues = logs.splitting_field(logs._residue_polynomial(setup), C)
    special = logs._good_specialisation(E, basis, setup, field, residues, integrand.curve_coefficients, 1)
    assert special is not None and special.modular is not None and special.bound == 9
    principal_somewhere = False
    for j in range(1, len(residues)):
        c = [0] * len(residues)
        c[0], c[j] = 1, -1
        for n in [1, 3]:
            modular = special.modular.principal_multiple(c, n) is not None
            exact = special.principal(c, n)
            assert exact <= modular, (c, n)
            principal_somewhere = principal_somewhere or exact
    assert principal_somewhere


def test_curve_with_the_parameter_not_torsion() -> None:
    # Before: None (round 29's test at a specialisation needs a curve
    # without parameters). On y**2 = x**3 + a the residues of 1/((x - 1)
    # y) are +-1/sqrt(a + 1) at the points P = (1, sqrt(a + 1)) and -P:
    # the divisor P - (-P) is not torsion at a good specialisation, so
    # neither generically.
    f = 1 / ((x - 1) * sqrt(x**3 + a))
    result = integrate_on_parametric_curve(f, x)
    assert result.nonelementary is True and result.reason == 'not torsion'
    _vanishes(diff(result.elementary_part(), x) + result.remainder_expr() - f, [a])


def test_public_functions() -> None:
    # curve_antiderivative and curve_reduce dispatch to the parametric
    # code: an antiderivative with logarithms, nothing left
    f = 1 / ((x - a) * sqrt(x**2 + 1))
    F = curve_antiderivative(f, x)
    assert F is not None
    _vanishes(diff(F, x) - f, [a])
    reduced = curve_reduce(f, x)
    assert reduced is not None and reduced[1] == 0
    assert is_nonelementary_on_curve(f, x) is False
    # a differential of the first kind is left as it was
    reduced = parametric_curve_reduce(pow(x**2 - a, Rational(1, 3)), x)
    assert reduced is not None and reduced[1] != 0


_NATIVE = r'''
import sys
from sympy_extras.core import symbols, Rational
from sympy_extras.functions import sqrt
from sympy_extras.integrals.curves import curve_antiderivative, is_nonelementary_on_curve
x, a = symbols('x a')
assert curve_antiderivative(1/((x - a)*sqrt(x**2 + 1)), x) is not None
assert curve_antiderivative(1/(x*(x**3 + a)**Rational(1, 3)), x) is not None
assert is_nonelementary_on_curve(1/((x - 1)*sqrt(x**3 + a)), x) is True
print('SYMPY' if 'sympy' in sys.modules else 'FREE')
'''


def test_native_module_does_not_load_sympy() -> None:
    # curves_parametric_logs is native: the residues, their field, the
    # divisors and the expressions in radicals run without SymPy
    out = subprocess.run([sys.executable, '-c', _NATIVE], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == 'FREE', out.stdout
