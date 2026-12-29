"""Tests of the native Almkvist–Zeilberger algorithm on the objects of the
core (:mod:`sympy_extras.integrals.telescoping`)."""
from __future__ import annotations

from sympy_extras.core import Function, Integer, Rational, Symbol, diff, expand, oo, I
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, cosh, exp, sin, sqrt
from sympy_extras.functions.elementary.exponential import Exp
from sympy_extras.integrals.telescoping import (DifferentialTelescoper, _Context, _nullspace, almkvist_zeilberger,
                                                holonomic_integral,
                                                holonomic_ode, is_hyperexponential, logarithmic_derivative)
from sympy_extras.polys.polytools import cancel
from sympy_extras.settings import configure
from sympy_extras.simplify.simplify import simplify

x = Symbol('x')
t = Symbol('t', positive=True)


def _telescopes(F: Expr) -> None:
    """The telescoper of ``F`` exists and satisfies its identity."""
    found = almkvist_zeilberger(F, x, t)
    assert found is not None, F
    assert found.check(), F
    lhs = sum((a*diff(F, (t, j)) for j, a in enumerate(found.coefficients)), Integer(0))
    # checked independently of DifferentialTelescoper.check: by the
    # exponential form
    difference = ((lhs - diff(found.certificate*F, x))/F).rewrite(Exp)
    cancelled = cancel(expand(difference))
    assert cancelled == 0 or simplify(cancelled) == 0, F


def test_telescopers_satisfy_their_identity() -> None:
    for F in [exp(-x**2 - t**2/x**2), 1/(x**2 + t**2), exp(-x**2)*exp(2*x*t), exp(-t*x)*x**3/(x**2 + t**2),
              x**2*exp(-t*x), exp(-x)*sin(t*x), exp(-x**2)*cosh(2*t*x)]:
        _telescopes(F)


def test_known_telescopers() -> None:
    found = almkvist_zeilberger(exp(-x**2 - t**2/x**2), x, t)
    assert found is not None and found.coefficients == [-4, 0, 1] and found.certificate == 2/x
    found = almkvist_zeilberger(1/(x**2 + t**2), x, t)
    assert found is not None and found.coefficients == [1, t] and found.certificate == -x
    # an integrand with a hyperexponential antiderivative: order zero
    found = almkvist_zeilberger(x*exp(-t*x**2), x, t)
    assert found is not None and found.order == 0
    assert almkvist_zeilberger(exp(exp(x))*t, x, t) is None
    # not hyperexponential in t: the logarithmic derivative log(x)
    assert almkvist_zeilberger(x**t*exp(-x), x, t) is None


def test_gaussian_coefficients() -> None:
    # the cosine written as exponentials: the polynomials have their
    # coefficients in QQ_I(t), and the terms share their telescoper
    found = almkvist_zeilberger(exp(-x**2)*cos(2*t*x), x, t)
    assert found is not None and found.coefficients == [2*t, 1] and found.check()
    u = Symbol('u')
    found = almkvist_zeilberger(exp(-x**2 + I*u*x), x, u)
    assert found is not None and found.check()
    # a transcendental constant is a generator of the coefficient field
    _telescopes(exp(-x**2)*exp(sqrt(2)*t*x))


def test_logarithmic_derivatives() -> None:
    assert logarithmic_derivative(x**t*exp(-x**2), x) == (t - 2*x**2)/x
    assert logarithmic_derivative(exp(exp(x)), x) is None
    assert logarithmic_derivative(Integer(0), x) is None
    assert is_hyperexponential(exp(-x*t)*x**3/(x**2 + t**2), x, t)
    assert not is_hyperexponential(exp(-x*t)*sin(x), x, t)


def test_equations_of_the_integral() -> None:
    I_ = Function('I')(t)
    equation = holonomic_ode(exp(-x**2)*exp(2*x*t), x, -oo, oo, t)
    assert equation is not None and equation.lhs == -2*t*I_ + diff(I_, t) and equation.rhs == 0
    # a boundary term which is not finite: no equation
    assert holonomic_ode(exp(x*t), x, 0, oo, t) is None


def test_integrals_of_order_zero() -> None:
    # the equation I(t) = [R F] needs neither initial values nor dsolve
    with configure(numerical_checks=False):
        found = holonomic_integral(x*exp(-t*x**2), x, 0, oo, t)
    assert found is not None and found.value == 1/(2*t)


def test_null_spaces_over_the_parameters() -> None:
    a = Symbol('a')
    basis = _nullspace([[a, Integer(1), Integer(0)], [Integer(0), a, Integer(1)]], 3)
    assert basis is not None and len(basis) == 1
    v = basis[0]
    assert v[2] == 1 and cancel(a*v[0] + v[1]) == 0 and cancel(a*v[1] + v[2]) == 0
    # Gaussian entries
    basis = _nullspace([[I, Integer(1)]], 2)
    assert basis == [[I, Integer(1)]]
    # an entry outside the rational functions
    assert _nullspace([[exp(a), Integer(1)]], 2) is not None
    assert _nullspace([[Rational(1, 2), x]], 2) is not None


def test_factorisation_over_the_field() -> None:
    # over QQ(t) x**2 + t**2 is irreducible; over QQ_I(t) it splits
    rational = _Context([x**2 + t**2], x)
    _, factors = rational.poly(x**2 + t**2).factor_list()
    assert len(factors) == 1
    gaussian = _Context([x**2 + t**2, I*x], x)
    _, factors = gaussian.poly(x**2 + t**2).factor_list()
    assert sorted(str(gaussian.poly_expr(f.monic())) for f, _ in factors) == ['-I*t + x', 'I*t + x']


def test_symbols_named_like_the_internal_variables() -> None:
    # the typed polynomials know their variables by name: the generators
    # are renamed, so a parameter called like an internal name is safe
    k = Symbol('_k0')
    kx = Symbol('_kx')
    _telescopes(exp(-x**2)*exp(2*x*t)*k)
    found = almkvist_zeilberger(1/(x**2 + kx**2), x, kx)
    assert found is not None and found.coefficients == [1, kx]


def test_checks_reject_wrong_certificates() -> None:
    # the check on the hyperexponential terms proves the identity; a wrong
    # certificate or operator is rejected by it and by the simplification
    F = 1/(x**2 + t**2)
    assert DifferentialTelescoper(F, x, t, [Integer(1), t], -x).check()
    assert not DifferentialTelescoper(F, x, t, [Integer(1), t], 1 - x).check()
    assert not DifferentialTelescoper(F, x, t, [Integer(2), t], -x).check()
    # a sum of non-similar terms: the certificate is not rational
    G = exp(-t*x**2) + exp(-t**2*x**2)
    found = almkvist_zeilberger(G, x, t, max_order=0)
    assert found is None
    from sympy_extras.integrals.reduction import reduction_telescoper
    found = reduction_telescoper(G, x, t)
    assert found is not None and found._check_by_terms() and found.check()
    wrong = DifferentialTelescoper(G, x, t, found.coefficients, found.certificate + x)
    assert not wrong.check()


def test_singularities_inside_the_range() -> None:
    # sympy/sympy#32047 HA6: the boundary values of the certificate were
    # taken at the ends only, across a pole inside the range: the
    # integral of t/(1 - x)**2 over (0, 2), which diverges, was -2*t
    # (I(t) = [t/(1 - x)]_0^2), that of t/(1 - x)**3 was 0 (a principal
    # value), that of exp(-t/x)/x**2 over (-1, 1), infinite as x tends
    # to 0 from below, -2*sinh(t)/t
    from sympy_extras.integrals.reduction import reduction_integral, reduction_ode
    assert holonomic_integral(t/(1 - x)**2, x, 0, 2, t) is None
    assert holonomic_ode(t/(1 - x)**2, x, 0, 2, t) is None
    assert reduction_integral(t/(1 - x)**2, x, 0, 2, t) is None
    assert reduction_ode(t/(1 - x)**2, x, 0, 2, t) is None
    assert holonomic_integral(t/(1 - x)**3, x, 0, 2, t) is None
    assert holonomic_integral(exp(-t/x)/x**2, x, -1, 1, t) is None
    assert reduction_integral(exp(-t/x)/x**2, x, -1, 1, t) is None
    # the certificate continuous at the singular point: the integral is
    # the sum of the two halves, 2*t*(1 - I) for the principal branch of
    # x**(-1/2) (-2*I*t over (-1, 0), 2*t over (0, 1))
    found = holonomic_integral(t/sqrt(x), x, -1, 1, t)
    assert found is not None and expand(found.value - 2*t*(1 - I)) == 0
    found = holonomic_integral(exp(-t/x)/x**2, x, 0, 1, t)
    assert found is not None and expand(found.value - exp(-t)/t) == 0
