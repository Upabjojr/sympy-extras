"""Regression tests for the findings of sympy/sympy#31281 in the special
functions which the ports shared with SymPy (M4-M6, M8, M12, Z*, J*, G*),
the values checked against mpmath."""
from __future__ import annotations

from itertools import product
from typing import Callable

import mpmath
import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, expand_func, nan, oo, zoo
from sympy_extras.core.evalf import to_complex, to_float
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Derivative
from sympy_extras.core.limits import limit
from sympy_extras.core.order import Order
from sympy_extras.functions import (AssocLegendre, BesselI, BesselK, Heaviside, HermiteProb, LowerGamma,
                                    MathieuS, PolyGamma, SingularityFunction, Zeta, airyai, airyaiprime, airybi,
                                    airybiprime, assoc_laguerre, assoc_legendre, besseli, besselj, besselk, bessely,
                                    conjugate, dirac_delta, dirichlet_eta, erf, erfc, erfcinv, erfi, erfinv, exp, expint,
                                    fresnelc, fresnels, hankel1, hankel2, heaviside, hermite, hermite_prob, hn1,
                                    hn2, hyper, jacobi, laguerre, lerchphi, lowergamma, mathieuc,
                                    mathieus, mathieusprime, meijerg, polygamma, riemann_xi, 
                                    sinh, zeta)
from sympy_extras.functions.special.tensor_functions import eval_levicivita

x, z, a, s = Symbol('x'), Symbol('z'), Symbol('a'), Symbol('s')
p = Symbol('p', positive=True)
nu = Symbol('nu')
n = Symbol('n', integer=True, nonnegative=True)
k = Symbol('k', integer=True)
m = Symbol('m', integer=True, negative=True)
one = Integer(1)


def _without_order(e: Expr) -> Expr:
    return e.xreplace({o: Integer(0) for o in e.atoms(Order)})


def _close(e: Expr, reference: complex, tolerance: float = 1e-11) -> bool:
    return bool(abs(to_complex(e) - complex(reference)) <= tolerance*max(1, abs(complex(reference))))


# --- delta and step functions, tensors

def test_deltas_and_steps_as_singularity_functions() -> None:
    """M4: the slope of the argument and the further roots were dropped."""
    r = Symbol('r', real=True)
    assert dirac_delta(2*r - 2).rewrite('SingularityFunction') == SingularityFunction(r, one, Integer(-1))/2
    assert dirac_delta(r**2 - 1).rewrite('SingularityFunction') == (
        SingularityFunction(r, one, Integer(-1))/2 + SingularityFunction(r, Integer(-1), Integer(-1))/2)
    assert dirac_delta(1 - r, 1).rewrite('SingularityFunction') == -SingularityFunction(r, one, Integer(-2))
    for argument in (1 - r, 3*r - 2, r**2 - 1):
        step = heaviside(argument).rewrite('SingularityFunction')
        for point in (Integer(-2), Rational(1, 2), Rational(3, 4), Integer(2)):
            assert step.subs(r, point).doit() == heaviside(argument.subs(r, point)), (argument, point)


def test_singularity_functions_as_steps() -> None:
    """M6: no factor of the derivative of the argument, and no crash
    without a symbol."""
    assert SingularityFunction(2*x, 0, -1).rewrite('Heaviside') == dirac_delta(2*x)
    assert SingularityFunction(1, a, -1).rewrite('Heaviside') == dirac_delta(1 - a)


def test_singularity_series_at_the_shift() -> None:
    """M5: the side from which the shift is approached."""
    for exponent in (0, 1, 2):
        f = SingularityFunction(x, 0, exponent)
        assert f.as_leading_term(x, cdir=1) == x**exponent
        assert f.as_leading_term(x, cdir=-1) == 0
        g = SingularityFunction(-x, 0, exponent)
        assert g.as_leading_term(x, cdir=1) == 0
        assert g.as_leading_term(x, cdir=-1) == (-x)**exponent


def test_levicivita_is_the_sign_of_the_order() -> None:
    """M8: the product of the differences over the factorials was 42 for
    (1, 3, 8)-like indices."""
    assert eval_levicivita(1, 3, 5) == 1 and eval_levicivita(5, 3, 1) == -1 and eval_levicivita(2, 7, 4) == -1
    assert eval_levicivita(1, 2, 3) == 1 and eval_levicivita(1, 3, 2) == -1 and eval_levicivita(1, 1, 2) == 0
    for indices in product((0, 2, 5, 9), repeat=3):
        inversions = sum(1 for i in range(3) for j in range(i + 1, 3) if indices[i] > indices[j])
        assert eval_levicivita(*indices) == (0 if len(set(indices)) < 3 else (-1)**inversions)


def test_facts_of_heaviside_with_a_value_at_zero() -> None:
    """M12."""
    r = Symbol('r', real=True)
    assert Heaviside(r, nan).is_real is None and Heaviside(r, I).is_real is None
    assert Heaviside(r, Rational(1, 2)).is_real is True


# --- zeta, xi, lerchphi

def test_zeta_functions_at_infinity() -> None:
    """Z1: a**(-s) goes to 0 for a > 1 and to oo for a < 1."""
    for f in (zeta, dirichlet_eta):
        assert f(oo) == 1 and f(oo, 1) == 1 and f(oo, 3) == 0 and f(oo, Rational(1, 2)) == oo
        assert f(oo, a) not in (0, 1)


def test_riemann_xi_at_negative_even_integers() -> None:
    """Z2: nan."""
    for order in (-2, -4, -6):
        t = mpmath.mpf(1 - order)
        reference = t*(t - 1)/2*mpmath.pi**(-t/2)*mpmath.gamma(t/2)*mpmath.zeta(t)
        assert _close(riemann_xi(order), reference)
        assert _close(riemann_xi(s).subs(s, order), reference)
    assert _close(riemann_xi(Rational(-3, 2)), to_complex(riemann_xi(Rational(5, 2))))


def test_facts_of_zeta() -> None:
    """Z12."""
    order = Symbol('order', integer=True, nonpositive=True)
    assert Zeta(Integer(2), order).is_finite is None and Zeta(-oo).is_finite is None
    assert zeta(3).is_finite is True and Zeta(Integer(2), p).is_finite is True
    assert Zeta(s).is_finite is None


def test_lerchphi_series_at_zero() -> None:
    """Z6: nan or a PoleError; the defining series."""
    for f, order, shift in ((x, 2, Rational(1, 2)), (x**2, 2, Rational(1, 3)), (-3*x, 1, Integer(2)),
                            (x + x**2, 3, Rational(5, 2))):
        expansion = _without_order(lerchphi(f, order, shift).series(x, 0, 4))
        point = Rational(1, 1000)
        reference = mpmath.lerchphi(to_float(f.subs(x, point)), order, to_float(shift))
        assert _close(expansion.subs(x, point), reference, 1e-9), (f, order, shift)
    general = _without_order(lerchphi(x, s, a).series(x, 0, 3))
    assert general.subs(x, 0) == a**(-s)
    assert lerchphi(0, 2, Rational(1, 2)) == 4
    assert lerchphi(x, 2, Rational(1, 2)).as_leading_term(x) == 4


# --- error functions


def test_inverse_error_functions_next_to_the_ends() -> None:
    """Z7: oo for erfcinv(10**(-20)) and wrong digits before."""
    for exponent in (5, 10, 15, 17, 20, 30, 200):
        y = Rational(1, 10**exponent)
        with mpmath.workdps(60):
            for digits in (15, 40):
                value = mpmath.mpf(str(erfcinv(y).evalf(digits)))
                back = mpmath.erfc(value)*mpmath.mpf(10)**exponent
                assert abs(back - 1) < mpmath.mpf(10)**(4 - digits), (exponent, digits)
            assert abs(mpmath.mpf(str(erfcinv(2 - y).evalf(30))) + mpmath.mpf(str(erfcinv(y).evalf(30)))) < 1e-28
            assert abs(mpmath.mpf(str(erfinv(1 - y).evalf(30))) - mpmath.mpf(str(erfcinv(y).evalf(30)))) < 1e-28
            assert abs(mpmath.mpf(str(erfinv(y - 1).evalf(30))) + mpmath.mpf(str(erfcinv(y).evalf(30)))) < 1e-28
    for middle in (Rational(1, 3), Rational(-19, 20), Rational(1, 17)):
        assert _close(erf(erfinv(x)).subs(x, middle), to_float(middle))
        assert _close(erfinv(middle), mpmath.erfinv(to_float(middle)))


def test_fresnel_series_at_infinity() -> None:
    """Z5: right for a multiple of the variable only."""
    point = 37
    references: list[tuple[Callable[[Expr], Expr], Callable[[mpmath.mpf], mpmath.mpf]]] = [
        (fresnels, mpmath.fresnels), (fresnelc, mpmath.fresnelc)]
    for inner in (p, p + 1, 2*p - 3, p**2, p - p**2):
        for f, reference in references:
            expansion = _without_order(f(inner).series(p, oo, 8))
            assert _close(expansion.subs(p, point), reference(to_float(inner.subs(p, point))), 1e-9), (f(inner))


def test_error_functions_next_to_minus_infinity() -> None:
    """Z4, Z13: the expansion at oo was taken, and the leading term of the
    complementary function was 0."""
    inner = p - p**2
    point = Rational(5, 2)
    value = to_float(inner.subs(p, point))
    expansion = _without_order(erf(inner).series(p, oo, 12))
    assert abs(to_float(expansion.subs(p, point)) - float(mpmath.erf(value))) < 1e-7
    assert limit(erfc(inner), p, oo) == 2 and limit(erf(inner), p, oo) == -1
    lead = erfc(1/p).as_leading_term(p)
    for point in (Rational(1, 20), Rational(1, 25)):
        with mpmath.workdps(30):
            quotient = mpmath.mpf(str(lead.subs(p, point).evalf(20)))/mpmath.erfc(1/mpmath.mpf(str(point.evalf(25))))
        assert abs(quotient - 1) < 2e-3
    for f in (2*erfc(p), p*erfc(p), expint(Rational(5, 2), p)):
        assert _without_order(f.series(p, oo, 3)) == 0
    growing = _without_order(erfi(inner).series(p, oo, 14))
    reference = mpmath.erfi(-mpmath.mpf(20))
    assert abs(to_complex(growing.subs(p, 5))/complex(reference) - 1) < 1e-6


def test_facts_of_error_functions() -> None:
    """Z11: no False for complex arguments, where the functions have zeros
    and real values."""
    c = Symbol('c', complex=True, zero=False)
    w = Symbol('w', complex=True, extended_real=False)
    assert abs(mpmath.erfi(mpmath.findroot(mpmath.erfi, 1.88 - 1.45j))) < 1e-12
    for f in (erfi, fresnels, fresnelc):
        assert f(c).is_zero is None and f(w).is_extended_real is None
        assert f(p).is_zero is False and f(p).is_extended_real is True


# --- Bessel functions

def test_conjugates_of_spherical_hankel_functions() -> None:
    """J2: the two kinds are exchanged, as for hankel1 and hankel2."""
    assert conjugate(hn1(2, p)) == hn2(2, p) and conjugate(hn2(2, p)) == hn1(2, p)
    assert conjugate(hankel1(2, p)) == hankel2(2, p)
    value = to_complex(hn1(2, Rational(7, 10)))
    assert _close(conjugate(hn1(2, p)).subs(p, Rational(7, 10)), value.conjugate())


def test_functions_of_the_second_kind_are_not_meromorphic_at_zero() -> None:
    """J3: a logarithm at every integer order."""
    for order in (0, 1, -2, 3):
        for f in (bessely, besselk, hankel1, hankel2):
            assert f(order, x).is_meromorphic(x, Integer(0)) is False, (f, order)
        assert besselj(order, x).is_meromorphic(x, Integer(0)) is True


def test_leading_terms_of_bessel_functions_of_negative_order() -> None:
    """J6: 0 for a negative integer."""
    point = Rational(1, 1000)
    for f, reference in ((besselj, mpmath.besselj), (besseli, mpmath.besseli)):
        lead = f(m, x).as_leading_term(x)
        for order in (-1, -2, -3):
            quotient = to_complex(lead.subs({m: order, x: point}))/complex(reference(order, mpmath.mpf(1)/1000))
            assert abs(quotient - 1) < 1e-5, (f, order)
        with pytest.raises(NotImplementedError):
            f(k, x).as_leading_term(x)


def test_series_of_a_symbolic_order_at_infinity() -> None:
    """J7: TypeError."""
    for f, reference in ((besseli, mpmath.besseli), (besselk, mpmath.besselk)):
        expansion = _without_order(f(nu, x).series(x, oo, 6))
        for order in (Rational(1, 3), Rational(5, 2), Integer(1)):
            value = to_complex(expansion.subs(nu, order).subs(x, 40))
            assert abs(value/complex(reference(to_float(order), 40)) - 1) < 1e-6, (f, order)


def test_spherical_functions_on_the_other_sheets() -> None:
    """J10: the rewriting through polar numbers in the left half-plane."""
    points = (-Rational(13, 10) + 2*I/5, Rational(-3, 2), Rational(-1, 2) + 3*I/2, 2 + I, -1 - I)
    for order in (Rational(1, 3), Rational(-1, 3), Rational(1, 2)):
        rewritten = besselk(order, z).rewrite('yn')
        for point in points:
            reference = mpmath.besselk(to_float(order), to_complex(point))
            assert _close(rewritten.subs(z, point), reference), (order, point)


def test_airy_functions_of_complex_arguments() -> None:
    """J13: real values off the real axis."""
    w = Symbol('w', complex=True, extended_real=False)
    root = mpmath.findroot(lambda t: mpmath.airyai(t*mpmath.expjpi(mpmath.mpf(1)/4)).imag, 3)
    assert abs(mpmath.airyai(root*mpmath.expjpi(mpmath.mpf(1)/4)).imag) < 1e-12
    for f in (airyai, airybi, airyaiprime, airybiprime):
        assert f(w).is_extended_real is None and f(p).is_extended_real is True


def test_besseli_at_infinite_arguments() -> None:
    """J20: 0 next to the imaginary axis only."""
    assert isinstance(besseli(0, oo + oo*I), BesselI)
    assert besseli(0, I*oo) == 0 and besseli(0, 3 + I*oo) == 0
    assert isinstance(besselk(0, z), BesselK)


# --- hypergeometric functions

def test_gauss_formula_only_where_the_series_converges() -> None:
    """J14: a finite value for a divergent series, and nan for one which
    ends."""
    divergent = hyper([Rational(1, 2), 1], [Rational(1, 3)], 1)
    assert expand_func(divergent) == divergent
    assert expand_func(hyper([-2, 1], [-3], 1)) == 2
    for top, bottom in ((Rational(1, 3), Integer(-5)), (Integer(5), Integer(-3)), (Integer(2), Rational(1, 2)),
                        (Integer(3), Integer(1))):
        value = sum(mpmath.rf(-2, j)*mpmath.rf(to_float(top), j)/mpmath.rf(to_float(bottom), j)/mpmath.factorial(j)
                    for j in range(3))
        assert _close(expand_func(hyper([-2, top], [bottom], 1)), value), (top, bottom)
    assert _close(expand_func(hyper([Rational(1, 3), Rational(1, 4)], [2], 1)), mpmath.hyp2f1(1/3, 1/4, 2, 1))


def test_parameter_derivative_of_a_meijer_function() -> None:
    """J16: the digamma functions of the unpaired parameters were left
    out."""
    for f in (meijerg([a], [], [0], [], z), meijerg([a, Rational(1, 3)], [], [0], [Rational(7, 3)], z)):
        assert isinstance(f.diff(a), Derivative)
    # exp(-z)*z**a: every other parameter has its partner
    paired = meijerg([], [], [a], [], z).diff(a)
    assert _close(paired.subs({a: Rational(3, 10), z: Rational(7, 10)}),
                  mpmath.exp(-0.7)*mpmath.mpf(0.7)**0.3*mpmath.log(0.7))


def test_mathieu_conjugate_on_the_cut() -> None:
    """J19: mathieus(-1, 0, t) is imaginary."""
    t, q = Symbol('t', real=True), Symbol('q', real=True)
    odd = conjugate(mathieus(-1, q, t))
    assert odd == conjugate(MathieuS(Integer(-1), q, t))
    assert odd.subs(q, 0) == -I*sinh(t)
    assert conjugate(mathieus(1, q, t)) == mathieus(1, q, t)
    assert conjugate(mathieuc(-1, q, t)) == mathieuc(-1, q, t)
    assert conjugate(mathieusprime(a, q, t)) != mathieusprime(conjugate(a), q, t)


# --- gamma functions

def test_lowergamma_at_zero() -> None:
    """G8: 0 for re(a) > 0 only."""
    assert lowergamma(Rational(1, 2), 0) == 0 and lowergamma(p, 0) == 0
    assert lowergamma(Rational(-1, 2), 0) == zoo
    assert lowergamma(a, 0) == LowerGamma(a, Integer(0)) and lowergamma(a, 0).is_zero is None
    assert abs(mpmath.gammainc(-0.5, 0, mpmath.mpf(10)**-10)) > 1e4


def test_polygamma_at_infinity_and_its_facts() -> None:
    """G9, G14."""
    order = Symbol('order', integer=True)
    assert polygamma(-1, oo) == oo and polygamma(-2, oo) == oo and polygamma(0, oo) == oo
    assert polygamma(2, oo) == 0 and isinstance(polygamma(order, oo), PolyGamma)
    pole, real = Symbol('pole', integer=True, nonpositive=True), Symbol('real', real=True)
    assert PolyGamma(one, pole).is_positive is not True and PolyGamma(one, real).is_positive is None
    assert PolyGamma(Integer(0), pole).is_finite is not True and PolyGamma(Integer(0), pole).is_complex is not True
    assert PolyGamma(one, p).is_positive is True and PolyGamma(Integer(2), p).is_negative is True
    apart = Symbol('apart', real=True, integer=False)
    assert PolyGamma(one, apart).is_positive is True


def test_polygamma_as_harmonic_numbers() -> None:
    """G10: zoo for a negative order."""
    order = Symbol('order', integer=True)
    for left in (polygamma(-2, x), polygamma(order, x)):
        assert left.rewrite('harmonic') == left
    for value in (0, 1, 2):
        rewritten = polygamma(value, x).rewrite('harmonic').subs(x, 4)
        assert _close(rewritten, mpmath.polygamma(value, 4)), value


# --- orthogonal polynomials

def test_assoc_legendre_of_other_orders() -> None:
    """G1: the reflection holds for an integer order only."""
    assert isinstance(assoc_legendre(2, -a, x), AssocLegendre)
    assert assoc_legendre(2, -k, x).subs(k, 1).subs(x, Rational(1, 3)) == assoc_legendre(2, -1, Rational(1, 3))
    value = to_complex(assoc_legendre(1, Rational(-1, 2), Rational(3, 7)))
    assert abs(value - complex(mpmath.legenp(1, -0.5, mpmath.mpf(3)/7))) < 1e-12


def test_assoc_legendre_with_an_order_beyond_the_degree() -> None:
    """G19: a ValueError, which the derivative met at the lowest degree."""
    for degree in range(4):
        for order in range(1, 4):
            for point in (Rational(3, 7), Rational(-1, 3)):
                t = mpmath.mpf(point.p)/point.q
                reference = ((1 - t)/(1 + t))**(mpmath.mpf(order)/2)*mpmath.hyp2f1(
                    -degree, degree + 1, 1 + order, (1 - t)/2)/mpmath.factorial(order)
                assert _close(assoc_legendre(degree, -order, point), reference), (degree, order, point)
                if order > degree:
                    assert assoc_legendre(degree, order, point) == 0
        if degree == 0:
            continue  # (the reflection for a symbolic degree has the factor 1/n)
        assert _close(assoc_legendre(n, -1, x).diff(x).subs(n, degree).subs(x, Rational(3, 7)),
                      to_complex(assoc_legendre(degree, -1, x).diff(x).subs(x, Rational(3, 7))))
    assert assoc_legendre(0, -3, 1) == 0 and assoc_legendre(0, -3, -1) == zoo


def test_assoc_laguerre_with_a_negative_integer_parameter() -> None:
    """G6, G13."""
    for alpha in (-3, -2, -1, 0, 2):
        at_zero = assoc_laguerre(n, alpha, 0)
        for degree in range(5):
            direct = assoc_laguerre(degree, alpha, x)
            assert at_zero.subs(n, degree) == direct.subs(x, 0), (alpha, degree)
            total = assoc_laguerre(n, alpha, x).rewrite('Sum').subs(n, degree).doit()
            assert (total - direct).expand() == 0, (alpha, degree)


def _jacobi(degree: int, first: float, second: float, point: float) -> mpmath.mpf:
    """DLMF 18.5.8 (mpmath's series does not converge to a value 0)."""
    return mpmath.fsum(mpmath.binomial(degree + first, degree - j)*mpmath.binomial(degree + second, j)
                       * mpmath.mpf((point - 1)/2)**j*mpmath.mpf((point + 1)/2)**(degree - j)
                       for j in range(degree + 1))


def test_jacobi_of_opposite_symbolic_parameters() -> None:
    """G1: the values which go through assoc_legendre, and the ends 1 and
    -1, where they were 0 or infinite."""
    for sign, point in product((1, -1), (Integer(0), one, -one, Rational(2, 7), Rational(-3, 5))):
        value = jacobi(n, sign*a, -sign*a, point)
        for degree, parameter in product(range(4), (Rational(1, 3), Rational(-3, 4), Rational(9, 4))):
            number = sign*to_float(parameter)
            assert _close(value.subs(n, degree).subs(a, parameter),
                          _jacobi(degree, number, -number, to_float(point))), (sign, point, degree, parameter)
        for degree, parameter in product(range(4), (one, Rational(1, 2))):
            number = sign*to_float(parameter)
            if degree == 0 and parameter == 1:
                continue  # (assoc_legendre(n, 1, x) over n)
            assert _close(jacobi(n, sign*parameter, -sign*parameter, point).subs(n, degree),
                          _jacobi(degree, number, -number, to_float(point))), (sign, point, degree, parameter)


def test_jacobi_at_infinity() -> None:
    """G16: ValueError for an integer a + b."""
    degree = Symbol('degree', integer=True, positive=True)
    assert jacobi(degree, 1, 2, oo) == oo and jacobi(degree, Rational(1, 3), Rational(1, 4), oo) == oo
    # the leading coefficient of jacobi(1, -1, -1, x) is 0
    assert jacobi(degree, -1, -1, oo) != oo


def test_derivatives_at_the_lowest_degree() -> None:
    """G19, G20: the function of the degree -1 in the derivative."""
    point = Rational(3, 7)
    for order in (0, 1, 2):
        derivative = assoc_legendre(n, order, x).diff(x)
        for degree in (0, 1, 2, 3):
            reference = assoc_legendre(degree, order, x).diff(x).subs(x, point)
            assert _close(derivative.subs(n, degree).subs(x, point), to_complex(reference)), (degree, order)
    for f in (hermite(n, x), hermite_prob(n, x), laguerre(n, x), jacobi(n, 1, 2, x), assoc_laguerre(n, 2, x)):
        assert f.diff(x).subs(n, 0) == 0, f
    assert assoc_laguerre(-1, 2, x) == 0
    # exp(x), no polynomial
    assert laguerre(-1, x) == exp(x)
    assert hermite_prob(-2, x) == HermiteProb(Integer(-2), x)
