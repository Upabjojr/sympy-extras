"""Most of these tests come from the examples in Bronstein's book (the
Risch algorithm on the typed core)."""
from __future__ import annotations

from typing import Optional, Union

from pytest import raises

from sympy_extras.core import E, I, Rational, S, pi
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.core.function import Function, Lambda, diff, expand_log
from sympy_extras.core.relational import Ne
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import (acot, asin, atan, cos, cot, csc, exp, log, piecewise as Piecewise, sec, sin,
                                    sqrt, tan)
from sympy_extras.integrals.risch.risch import (gcdex_diophantine, frac_in, as_poly_1t,
    derivation, derivation_element, splitfactor, splitfactor_sqf, canonical_representation,
    hermite_reduce, polynomial_reduce, residue_reduce, residue_reduce_to_basic,
    integrate_primitive, integrate_hyperexponential_polynomial,
    integrate_hyperexponential, integrate_hypertangent_polynomial,
    integrate_hypertangent_reduced, integrate_hypertangent,
    integrate_nonlinear_no_specials, integer_powers, DifferentialExtension,
    risch_integrate, risch_integrate_separate, DecrementLevel, NonElementaryIntegral, recognize_log_derivative,
    recognize_derivative, laurent_series, LaurentPolynomial)
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
from sympy_extras.polys.polytools import cancel, factor
from sympy_extras.polys.rationaltools import together
from sympy_extras.polys.rootoftools import RootSum

x, t, nu, z, a, y = Symbol('x'), Symbol('t'), Symbol('nu'), Symbol('z'), Symbol('a'), Symbol('y')
t0, t1, t2 = Symbol('t0'), Symbol('t1'), Symbol('t2')
i = Symbol('i')


def P(e: Union[Expr, int], gen: Optional[Symbol] = None) -> TowerPoly:
    """SymPy's ``Poly(e, gen)`` (the only free symbol by default)."""
    if gen is None:
        free = sorted(e.free_symbols, key=str) if isinstance(e, Expr) else []
        if len(free) != 1:
            raise ValueError('a generator is needed for %s' % (e,))
        gen = free[0]
    return TowerPoly.from_expr(e, gen)


def HQ(r: tuple[tuple[TowerPoly, TowerPoly], ...]) -> tuple[RationalFunction, ...]:
    """The fractions of a result of hermite_reduce (SymPy's numerators and
    denominators up to a common factor)."""
    return tuple(a.as_element()/d.as_element() for a, d in r)


def R(e: Union[Expr, int]) -> RationalFunction:
    return RationalFunction.from_int(e) if isinstance(e, int) else RationalFunction.from_expr(e)


def test_gcdex_diophantine() -> None:
    assert gcdex_diophantine(P(x**4 - 2*x**3 - 6*x**2 + 12*x + 15),
    P(x**3 + x**2 - 4*x - 4), P(x**2 - 1)) == \
        (P((-x**2 + 4*x - 3)/5), P((x**3 - 7*x**2 + 16*x - 10)/5))
    assert gcdex_diophantine(P(x**3 + 6*x + 7), P(x**2 + 3*x + 2), P(x + 1)) == \
        (P(Rational(1, 13), x), P(-x/13 + Rational(3, 13), x))


def test_frac_in() -> None:
    assert frac_in(P((x + 1)/x*t, t), x) == \
        (P(t*x + t, x), P(x, x))
    assert frac_in((x + 1)/x*t, x) == \
        (P(t*x + t, x), P(x, x))
    assert frac_in((P((x + 1)/x*t, t), P(t + 1, t)), x) == \
        (P(t*x + t, x), P((1 + t)*x, x))
    raises(ValueError, lambda: frac_in((x + 1)/log(x)*t, x))
    assert frac_in(P((2 + 2*x + x*(1 + x))/(1 + x)**2, t), x, cancel=True) == \
        (P(x + 2, x), P(x + 1, x))


def L(coefficients: dict[int, Expr]) -> LaurentPolynomial:
    """SymPy's ``Poly(..., t, z)`` with ``z == 1/t``: the coefficients by
    their exponent."""
    return LaurentPolynomial({k: R(c) for k, c in coefficients.items()}, t)


def test_as_poly_1t() -> None:
    # SymPy's Poly(t + 2*z, t, z) with z == 1/t
    assert as_poly_1t(2/t + t, t, z) == L({1: S.One, -1: Rational(2)})
    assert as_poly_1t(2/t + 3/t**2, t, z) == L({-1: Rational(2), -2: Rational(3)})
    assert as_poly_1t(2/((exp(2) + 1)*t), t, z) == L({-1: 2/(exp(2) + 1)})
    assert as_poly_1t(2/((exp(2) + 1)*t) + t, t, z) == L({1: S.One, -1: 2/(exp(2) + 1)})
    assert as_poly_1t(S.Zero, t, z) == L({})


def test_derivation() -> None:
    p = P(4*x**4*t**5 + (-4*x**3 - 4*x**4)*t**4 + (-3*x**2 + 2*x**3)*t**3 +
        (2*x + 7*x**2 + 2*x**3)*t**2 + (1 - 4*x - 4*x**2)*t - 1 + 2*x, t)
    DE = DifferentialExtension.manual([P(1, x), P(-t**2 - 3/(2*x)*t + 1/(2*x), t)])
    assert derivation(p, DE) == P(-20*x**4*t**6 + (2*x**3 + 16*x**4)*t**5 +
        (21*x**2 + 12*x**3)*t**4 + (x*Rational(7, 2) - 25*x**2 - 12*x**3)*t**3 +
        (-5 - x*Rational(15, 2) + 7*x**2)*t**2 - (3 - 8*x - 10*x**2 - 4*x**3)/(2*x)*t +
        (1 - 4*x**2)/(2*x), t)
    assert derivation(P(1, t), DE) == P(0, t)
    assert derivation(P(t, t), DE) == DE.d
    assert derivation(P(t**2 + 1/x*t + (1 - 2*x)/(4*x**2), t), DE) == \
        P(-2*t**3 - 4/x*t**2 - (5 - 2*x)/(2*x**2)*t - (1 - 2*x)/(2*x**3), t)
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t1), P(t, t)])
    assert derivation(P(x*t*t1, t), DE) == P(t*t1 + x*t*t1 + t, t)
    assert derivation(P(x*t*t1, t), DE, coefficientD=True) == \
        P((1 + t1)*t, t)
    DE = DifferentialExtension.manual([P(1, x)])
    assert derivation(P(x, x), DE) == P(1, x)
    # Test basic option
    assert derivation_element(R((x + 1)/(x - 1)), DE) == R(-2/(1 - 2*x + x**2))
    DE = DifferentialExtension.manual([P(1, x), P(t, t)])
    assert derivation_element(R((t + 1)/(t - 1)), DE) == R(-2*t/(1 - 2*t + t**2))
    assert derivation_element(R(t + 1), DE) == R(t)


def test_splitfactor() -> None:
    p = P(4*x**4*t**5 + (-4*x**3 - 4*x**4)*t**4 + (-3*x**2 + 2*x**3)*t**3 +
        (2*x + 7*x**2 + 2*x**3)*t**2 + (1 - 4*x - 4*x**2)*t - 1 + 2*x, t)
    DE = DifferentialExtension.manual([P(1, x), P(-t**2 - 3/(2*x)*t + 1/(2*x), t)])
    assert splitfactor(p, DE) == (P(4*x**4*t**3 + (-8*x**3 - 4*x**4)*t**2 +
        (4*x**2 + 8*x**3)*t - 4*x**2, t),
        P(t**2 + 1/x*t + (1 - 2*x)/(4*x**2), t))
    assert splitfactor(P(x, t), DE) == (P(x, t), P(1, t))
    # a polynomial in the variable z of a resultant is split in z (SymPy's
    # Poly in t over ZZ(x, z), the factors up to units of k)
    r = P(-4*x**4*z**2 + 4*x**6*z**2 - z*x**3 - 4*x**5*z**3 + 4*x**3*z**3 + x**4 + z*x**5 - x**6, z)
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)])
    n_, s_ = splitfactor(r, DE, coefficientD=True)
    assert (n_.monic(), s_.monic()) == (P(z - x, z), P(z**2 - Rational(1, 4), z))
    assert n_*s_ == r
    (nn,), (ss,) = splitfactor_sqf(r, DE, coefficientD=True)
    assert (nn[0].monic(), nn[1], ss[0].monic(), ss[1]) == (P(z - x, z), 1, P(z**2 - Rational(1, 4), z), 1)
    assert splitfactor(P(0, t), DE) == (P(0, t), P(1, t))
    assert splitfactor_sqf(P(0, t), DE) == (((P(0, t), 1),), ())


def test_canonical_representation() -> None:
    DE = DifferentialExtension.manual([P(1, x), P(1 + t**2, t)])
    assert canonical_representation(P(x - t, t), P(t**2, t), DE) == \
        (P(0, t), (P(0, t),
        P(1, t)), (P(-t + x, t),
        P(t**2, t)))
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)])
    assert canonical_representation(P(t**5 + t**3 + x**2*t + 1, t),
    P((t**2 + 1)**3, t), DE) == \
        (P(0, t), (P(t**5 + t**3 + x**2*t + 1, t),
         P(t**6 + 3*t**4 + 3*t**2 + 1, t)),
        (P(0, t), P(1, t)))


def test_hermite_reduce() -> None:
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)])

    assert HQ(hermite_reduce(P(x - t, t), P(t**2, t), DE)) == HQ(((P(-x, t), P(t, t)),
         (P(0, t), P(1, t)),
         (P(-x, t), P(1, t))))

    DE = DifferentialExtension.manual([P(1, x), P(-t**2 - t/x - (1 - nu**2/x**2), t)])

    assert HQ(hermite_reduce(
            P(x**2*t**5 + x*t**4 - nu**2*t**3 - x*(x**2 + 1)*t**2 - (x**2 - nu**2)*t - x**5/4, t),
            P(x**2*t**4 + x**2*(x**2 + 2)*t**2 + x**2 + x**4 + x**6/4, t), DE)) == HQ(((P(-x**2 - 4, t), P(4*t**2 + 2*x**2 + 4, t)),
         (P((-2*nu**2 - x**4)*t - (2*x**3 + 2*x), t),
          P(2*x**2*t**2 + x**4 + 2*x**2, t)),
         (P(x*t + 1, t), P(x, t))))

    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)])

    a = P((-2 + 3*x)*t**3 + (-1 + x)*t**2 + (-4*x + 2*x**2)*t + x**2, t)
    d = P(x*t**6 - 4*x**2*t**5 + 6*x**3*t**4 - 4*x**4*t**3 + x**5*t**2, t)

    assert HQ(hermite_reduce(a, d, DE)) == HQ(((P(3*t**2 + t + 3*x, t),
          P(3*t**4 - 9*x*t**3 + 9*x**2*t**2 - 3*x**3*t, t)),
         (P(0, t), P(1, t)),
         (P(0, t), P(1, t))))

    assert HQ(hermite_reduce(
            P(-t**2 + 2*t + 2, t),
            P(-x*t**2 + 2*x*t - x, t), DE)) == HQ(((P(3, t), P(t - 1, t)),
         (P(0, t), P(1, t)),
         (P(1, t), P(x, t))))

    assert HQ(hermite_reduce(
            P(-x**2*t**6 + (-1 - 2*x**3 + x**4)*t**3 + (-3 - 3*x**4)*t**2 -
                2*x*t - x - 3*x**2, t),
            P(x**4*t**6 - 2*x**2*t**3 + 1, t), DE)) == HQ(((P(x**3*t + x**4 + 1, t), P(x**3*t**3 - x, t)),
         (P(0, t), P(1, t)),
         (P(-1, t), P(x**2, t))))

    assert HQ(hermite_reduce(
            P((-2 + 3*x)*t**3 + (-1 + x)*t**2 + (-4*x + 2*x**2)*t + x**2, t),
            P(x*t**6 - 4*x**2*t**5 + 6*x**3*t**4 - 4*x**4*t**3 + x**5*t**2, t), DE)) == HQ(((P(3*t**2 + t + 3*x, t),
          P(3*t**4 - 9*x*t**3 + 9*x**2*t**2 - 3*x**3*t, t)),
         (P(0, t), P(1, t)),
         (P(0, t), P(1, t))))


def test_polynomial_reduce() -> None:
    DE = DifferentialExtension.manual([P(1, x), P(1 + t**2, t)])
    assert polynomial_reduce(P(1 + x*t + t**2, t), DE) == \
        (P(t, t), P(x*t, t))
    assert polynomial_reduce(P(0, t), DE) == \
        (P(0, t), P(0, t))


def test_laurent_series() -> None:
    # Example 2.7.1 from Bronstein.  The principal parts at the zeros of
    # t**2 - 1 are -9/(t - 1)**2 - 3/(t + 1)**2 - 4/(t + 1) (this is also
    # what apart() gives, together with 4/(t - 2)).
    DE = DifferentialExtension.manual([P(1, x), P(1, t)])
    a = P(36, t)
    d = P((t - 2)*(t**2 - 1)**2, t)
    F = P(t**2 - 1, t)
    n = 2
    assert laurent_series(a, d, F, n, DE) == \
        (P(-4*t**3 - 8*t**2 - 8*t - 16, t), P(t**4 - 2*t**2 + 1, t),
        [P(-3*t**3 - 6*t**2, t), P(-2*t**6 - 6*t**5 + 8*t**3, t)])
    # Example 2.7.2, first factor: the principal part at t == 2 is 4/(t - 2)
    assert laurent_series(a, d, P(t - 2, t), 1, DE)[:2] == \
        (P(4, t), P(t - 2, t))
    # Special irreducible factors (p | Dp) admit no inverse of D(F) mod
    # F, so the construction does not apply (this used to crash with
    # ExactQuotientFailed)
    DE = DifferentialExtension.manual([P(1, x), P(t, t)])
    raises(NotImplementedError, lambda: laurent_series(
        P(1, t), P(t**2, t), P(t, t), 2, DE))
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)])
    raises(NotImplementedError, lambda: laurent_series(
        P(t, t), P((t**2 + 1)**2, t), P(t**2 + 1, t), 2, DE))


def test_recognize_derivative() -> None:
    DE = DifferentialExtension.manual([P(1, t)])
    a = P(36, t)
    d = P((t - 2)*(t**2 - 1)**2, t)
    assert recognize_derivative(a, d, DE) == False
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)])
    a = P(2, t)
    d = P(t**2 - 1, t)
    assert recognize_derivative(a, d, DE) == False
    assert recognize_derivative(P(x*t, t), P(1, t), DE) == True
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)])
    assert recognize_derivative(P(t, t), P(1, t), DE) == True
    # Repeated factors in the denominator used to crash with
    # ExactQuotientFailed (the multiplicity from the squarefree
    # factorization was ignored), and the recognition check compared
    # object identities, so it could not return True on any input that
    # entered the loop.
    DE = DifferentialExtension.manual([P(1, x)])
    # D(1/x) == -1/x**2 and D(-1/x) == 1/x**2 are derivatives
    assert recognize_derivative(P(-1, x), P(x**2, x), DE) == True
    assert recognize_derivative(P(1, x), P(x**2, x), DE) == True
    # 1/x and (x + 1)/x**2 == 1/x + 1/x**2 have nonzero residues
    assert recognize_derivative(P(1, x), P(x, x), DE) == False
    assert recognize_derivative(P(x + 1, x), P(x**2, x), DE) == False
    # residues at complex poles are detected via polynomial divisibility
    assert recognize_derivative(P(x, x), P((x**2 + 1)**2, x), DE) == True
    assert recognize_derivative(P(1, x), P((x**2 + 1)**2, x), DE) == False
    assert recognize_derivative(P(-2*x, x), P((x**2 - 1)**2, x), DE) == True
    # Multiplicity 3: D(1/(x**2 + 1)**2) == -4*x/(x**2 + 1)**3
    assert recognize_derivative(P(-4*x, x), P((x**2 + 1)**3, x), DE) == True
    assert recognize_derivative(P(1, x), P((x**2 + 1)**3, x), DE) == False
    # Poles at nonconstant normal primes used to be ignored entirely,
    # giving false positives.  A simple such pole always has a nonzero
    # residue: 1/(t + x) with t = log(x) is not a derivative.
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)])
    assert recognize_derivative(P(1, t), P(t + x, t), DE) == False
    # Higher-order poles at nonconstant primes need residue machinery that
    # is only justified for constant roots, so they raise for now (e.g.
    # D(1/(t + x)) == -(1 + 1/x)/(t + x)**2 would need it).
    raises(NotImplementedError, lambda: recognize_derivative(
        P(-1 - 1/x, t), P((t + x)**2, t), DE))
    # Poles at special primes need residue machinery the Laurent series
    # construction cannot provide, so they raise too (these used to
    # crash with ExactQuotientFailed): 1/t**2 with t = exp(x), and
    # t/(t**2 + 1)**2 with t = tan(x)
    DE = DifferentialExtension.manual([P(1, x), P(t, t)])
    raises(NotImplementedError, lambda: recognize_derivative(
        P(1, t), P(t**2, t), DE))
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)])
    raises(NotImplementedError, lambda: recognize_derivative(
        P(t, t), P((t**2 + 1)**2, t), DE))
    # ... but a conclusive False from a decidable factor is returned
    # even in the presence of an undecidable special factor: the simple
    # pole at t == 2 has a nonzero residue
    DE = DifferentialExtension.manual([P(1, x), P(t, t)])
    assert recognize_derivative(P(1, t), P(t*(t - 2), t), DE) == False


def test_recognize_log_derivative() -> None:

    a = P(2*x**2 + 4*x*t - 2*t - x**2*t, t)
    d = P((2*x + t)*(t + x**2), t)
    DE = DifferentialExtension.manual([P(1, x), P(t, t)])
    assert recognize_log_derivative(a, d, DE, z) == True
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)])
    # These two used to wrongly return True: their Rothstein-Trager
    # resultants have the nonconstant roots -x*(x - 1)/(x + 1) and -x, x,
    # respectively, which are not integers.  Nonconstant roots land in the
    # normal part of the splitting factorization, which used to be ignored.
    assert recognize_log_derivative(P(t + 1, t), P(t + x, t), DE) == False
    assert recognize_log_derivative(P(2, t), P(t**2 - 1, t), DE) == False
    # ... but log derivatives with nonconstant-looking denominators are
    # still recognized: D(t + x)/(t + x) has the integer root 1
    assert recognize_log_derivative(P(1 + 1/x, t), P(t + x, t),
        DE) == True
    DE = DifferentialExtension.manual([P(1, x)])
    assert recognize_log_derivative(P(1, x), P(x**2 - 2, x), DE) == False
    assert recognize_log_derivative(P(1, x), P(x**2 + x, x), DE) == True
    # If f == Dv/v, the proper part of f is simple, so a non-normal
    # denominator is conclusive.  These used to wrongly return True
    # (their Rothstein-Trager resultants are constants, so the integer
    # root check was vacuous): 1/x**2, 1/t**2 with t = log(x), and
    # 1/t**2 with t = exp(x) (t special)
    assert recognize_log_derivative(P(1, x), P(x**2, x), DE) == False
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)])
    assert recognize_log_derivative(P(1, t), P(t**2, t), DE) == False
    DE = DifferentialExtension.manual([P(1, x), P(t, t)])
    assert recognize_log_derivative(P(1, t), P(t**2, t), DE) == False
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)])
    assert recognize_log_derivative(P(1, t), P(t**2 - 2, t), DE) == False
    assert recognize_log_derivative(P(1, t), P(t**2 + t, t), DE) == False
    DE = DifferentialExtension.manual([P(1, x)])
    # 1/(x**2 + 1) is not Dv/v for any rational v: the Rothstein-Trager
    # resultant has the non-integer complex roots -I/2, I/2, which used to
    # be missed entirely (only real roots were checked, and there are none).
    assert recognize_log_derivative(P(1, x), P(x**2 + 1, x), DE) == False
    # ... but complex poles with integer residues are fine:
    # (2*x + 2)/(x**2 + 2*x + 2) == D(x**2 + 2*x + 2)/(x**2 + 2*x + 2)
    assert recognize_log_derivative(P(2*x + 2, x), P(x**2 + 2*x + 2, x),
        DE) == True


def test_residue_reduce() -> None:
    a = P(2*t**2 - t - x**2, t)
    d = P(t**3 - x**2*t, t)
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)], Tfuncs=[log])
    assert residue_reduce(a, d, DE, z, invert=False) == \
        ([(P(z**2 - Rational(1, 4), z),
          P((1 + 3*x*z - 6*z**2 - 2*x**2 + 4*x**2*z**2)*t - x*z + x**2 +
              2*x**2*z**2 - 2*z*x**3, t))], False)
    assert residue_reduce(a, d, DE, z, invert=True) == \
        ([(P(z**2 - Rational(1, 4), z), P(t + 2*x*z, t))], False)
    assert residue_reduce(P(-2/x, t), P(t**2 - 1, t), DE, z, invert=False) == \
        ([(P(z**2 - 1, z), P(-2*z*t/x - 2/x, t))], True)
    ans = residue_reduce(P(-2/x, t), P(t**2 - 1, t), DE, z, invert=True)
    assert ans == ([(P(z**2 - 1, z), P(t + z, t))], True)
    assert residue_reduce_to_basic(ans[0], DE, z) == -log(-1 + log(x)) + log(1 + log(x))

    DE = DifferentialExtension.manual([P(1, x), P(-t**2 - t/x - (1 - nu**2/x**2), t)])
    # TODO: Skip or make faster
    assert residue_reduce(P((-2*nu**2 - x**4)/(2*x**2)*t - (1 + x**2)/x, t),
    P(t**2 + 1 + x**2/2, t), DE, z) == \
        ([(P(z + S.Half, z), P(t**2 + 1 + x**2/2, t))], True)
    DE = DifferentialExtension.manual([P(1, x), P(1 + t**2, t)])
    assert residue_reduce(P(-2*x*t + 1 - x**2, t),
    P(t**2 + 2*x*t + 1 + x**2, t), DE, z) == \
        ([(P(z**2 + Rational(1, 4), z), P(t + x + 2*z, t))], True)
    DE = DifferentialExtension.manual([P(1, x), P(t, t)])
    assert residue_reduce(P(t, t), P(t + sqrt(2), t), DE, z) == \
        ([(P(z - 1, z), P(t + sqrt(2), t))], True)

    # issue 26502: the leading coefficient of the subresultant remainder has
    # a non-monomial denominator in x
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)], Tfuncs=[log])
    assert residue_reduce(P(-2*x*t - 2*x - 2, t),
        P((x**3 + 2*x**2 + x)*t**2 - x, t), DE, z) == \
        ([(P(z**2 - 1, z), P(t + z/(x + 1), t))], True)


def test_integrate_hyperexponential() -> None:
    # TODO: Add tests for integrate_hyperexponential() from the book
    a = P((1 + 2*t1 + t1**2 + 2*t1**3)*t**2 + (1 + t1**2)*t + 1 + t1**2, t)
    d = P(1, t)
    DE = DifferentialExtension.manual([P(1, x), P(1 + t1**2, t1),
        P(t*(1 + t1**2), t)], Tfuncs=[tan, Lambda(i, exp(tan(i)))])
    assert integrate_hyperexponential(a, d, DE) == \
        (exp(2*tan(x))*tan(x) + exp(tan(x)), 1 + t1**2, True)
    a = P((t1**3 + (x + 1)*t1**2 + t1 + x + 2)*t, t)
    assert integrate_hyperexponential(a, d, DE) == \
        ((x + tan(x))*exp(tan(x)), 0, True)

    a = P(t, t)
    d = P(1, t)
    DE = DifferentialExtension.manual([P(1, x), P(2*x*t, t)], Tfuncs=[Lambda(i, exp(x**2))])

    assert integrate_hyperexponential(a, d, DE) == \
        (0, NonElementaryIntegral(exp(x**2), x), False)

    DE = DifferentialExtension.manual([P(1, x), P(t, t)], Tfuncs=[exp])
    assert integrate_hyperexponential(a, d, DE) == (exp(x), 0, True)

    a = P(25*t**6 - 10*t**5 + 7*t**4 - 8*t**3 + 13*t**2 + 2*t - 1, t)
    d = P(25*t**6 + 35*t**4 + 11*t**2 + 1, t)
    assert integrate_hyperexponential(a, d, DE) == \
        (-(11 - 10*exp(x))/(5 + 25*exp(2*x)) + log(1 + exp(2*x)), -1, True)
    DE = DifferentialExtension.manual([P(1, x), P(t0, t0), P(t0*t, t)], Tfuncs=[exp, Lambda(i, exp(exp(i)))])
    assert integrate_hyperexponential(P(2*t0*t**2, t), P(1, t), DE) == (exp(2*exp(x)), 0, True)

    DE = DifferentialExtension.manual([P(1, x), P(t0, t0), P(-t0*t, t)], Tfuncs=[exp, Lambda(i, exp(-exp(i)))])
    assert integrate_hyperexponential(P(-27*exp(9) - 162*t0*exp(9) +
    27*x*t0*exp(9), t), P((36*exp(18) + x**2*exp(18) - 12*x*exp(18))*t, t), DE) == \
        (27*exp(exp(x))/(-6*exp(9) + x*exp(9)), 0, True)

    DE = DifferentialExtension.manual([P(1, x), P(t, t)], Tfuncs=[exp])
    assert integrate_hyperexponential(P(x**2/2*t, t), P(1, t), DE) == \
        ((2 - 2*x + x**2)*exp(x)/2, 0, True)
    assert integrate_hyperexponential(P(1 + t, t), P(t, t), DE) == \
        (-exp(-x), 1, True)  # x - exp(-x)
    assert integrate_hyperexponential(P(x, t), P(t + 1, t), DE) == \
        (0, NonElementaryIntegral(x/(1 + exp(x)), x), False)

    DE = DifferentialExtension.manual([P(1, x), P(1/x, t0), P(2*x*t1, t1)], Tfuncs=[log, Lambda(i, exp(i**2))])

    elem, nonelem, b = integrate_hyperexponential(P((8*x**7 - 12*x**5 + 6*x**3 - x)*t1**4 +
        (8*t0*x**7 - 8*t0*x**6 - 4*t0*x**5 + 2*t0*x**3 + 2*t0*x**2 - t0*x +
        24*x**8 - 36*x**6 - 4*x**5 + 22*x**4 + 4*x**3 - 7*x**2 - x + 1)*t1**3
        + (8*t0*x**8 - 4*t0*x**6 - 16*t0*x**5 - 2*t0*x**4 + 12*t0*x**3 +
        t0*x**2 - 2*t0*x + 24*x**9 - 36*x**7 - 8*x**6 + 22*x**5 + 12*x**4 -
        7*x**3 - 6*x**2 + x + 1)*t1**2 + (8*t0*x**8 - 8*t0*x**6 - 16*t0*x**5 +
        6*t0*x**4 + 10*t0*x**3 - 2*t0*x**2 - t0*x + 8*x**10 - 12*x**8 - 4*x**7
        + 2*x**6 + 12*x**5 + 3*x**4 - 9*x**3 - x**2 + 2*x)*t1 + 8*t0*x**7 -
        12*t0*x**6 - 4*t0*x**5 + 8*t0*x**4 - t0*x**2 - 4*x**7 + 4*x**6 +
        4*x**5 - 4*x**4 - x**3 + x**2, t1), P((8*x**7 - 12*x**5 + 6*x**3 -
        x)*t1**4 + (24*x**8 + 8*x**7 - 36*x**6 - 12*x**5 + 18*x**4 + 6*x**3 -
        3*x**2 - x)*t1**3 + (24*x**9 + 24*x**8 - 36*x**7 - 36*x**6 + 18*x**5 +
        18*x**4 - 3*x**3 - 3*x**2)*t1**2 + (8*x**10 + 24*x**9 - 12*x**8 -
        36*x**7 + 6*x**6 + 18*x**5 - x**4 - 3*x**3)*t1 + 8*x**10 - 12*x**8 +
        6*x**6 - x**4, t1), DE)

    assert factor(elem) == -((x - 1)*log(x)/((x + exp(x**2))*(2*x**2 - 1)))
    assert (nonelem, b) == (NonElementaryIntegral(exp(x**2)/(exp(x**2) + 1), x), False)

def test_integrate_hyperexponential_polynomial() -> None:
    # Without proper cancellation within integrate_hyperexponential_polynomial(),
    # this will take a long time to complete, and will return a complicated
    # expression
    p = as_poly_1t((-28*x**11*t0 - 6*x**8*t0 + 6*x**9*t0 - 15*x**8*t0**2 +
        15*x**7*t0**2 + 84*x**10*t0**2 - 140*x**9*t0**3 - 20*x**6*t0**3 +
        20*x**7*t0**3 - 15*x**6*t0**4 + 15*x**5*t0**4 + 140*x**8*t0**4 -
        84*x**7*t0**5 - 6*x**4*t0**5 + 6*x**5*t0**5 + x**3*t0**6 - x**4*t0**6 +
        28*x**6*t0**6 - 4*x**5*t0**7 + x**9 - x**10 + 4*x**12)/(-8*x**11*t0 +
        28*x**10*t0**2 - 56*x**9*t0**3 + 70*x**8*t0**4 - 56*x**7*t0**5 +
        28*x**6*t0**6 - 8*x**5*t0**7 + x**4*t0**8 + x**12)*t1**2 +
        (-28*x**11*t0 - 12*x**8*t0 + 12*x**9*t0 - 30*x**8*t0**2 +
        30*x**7*t0**2 + 84*x**10*t0**2 - 140*x**9*t0**3 - 40*x**6*t0**3 +
        40*x**7*t0**3 - 30*x**6*t0**4 + 30*x**5*t0**4 + 140*x**8*t0**4 -
        84*x**7*t0**5 - 12*x**4*t0**5 + 12*x**5*t0**5 - 2*x**4*t0**6 +
        2*x**3*t0**6 + 28*x**6*t0**6 - 4*x**5*t0**7 + 2*x**9 - 2*x**10 +
        4*x**12)/(-8*x**11*t0 + 28*x**10*t0**2 - 56*x**9*t0**3 +
        70*x**8*t0**4 - 56*x**7*t0**5 + 28*x**6*t0**6 - 8*x**5*t0**7 +
        x**4*t0**8 + x**12)*t1 + (-2*x**2*t0 + 2*x**3*t0 + x*t0**2 -
        x**2*t0**2 + x**3 - x**4)/(-4*x**5*t0 + 6*x**4*t0**2 - 4*x**3*t0**3 +
        x**2*t0**4 + x**6), t1)
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t0), P(2*x*t1, t1)])
    qa, qd, b = integrate_hyperexponential_polynomial(p, DE, z)
    # SymPy's (qa, qd) up to a common factor
    assert b is True and qa.as_element()/qd.as_element() == \
        R(((x - t0)*t1**2 + (-2*t0 + 2*x)*t1)/(-2*x*t0 + x**2 + t0**2))

    DE = DifferentialExtension.manual([P(1, x), P(t0, t0)])
    assert integrate_hyperexponential_polynomial(as_poly_1t(S.Zero, t0, z), DE, z) == (
        P(0, t0), P(1, t0), True)


def test_integrate_hyperexponential_returns_piecewise() -> None:
    a, b = Symbol('a'), Symbol('b')
    DE = DifferentialExtension(a**x, x)
    assert integrate_hyperexponential(DE.fa, DE.fd, DE) == (Piecewise(
        (exp(x*log(a))/log(a), Ne(log(a), 0)), (x, True)), 0, True)
    DE = DifferentialExtension(a**(b*x), x)
    assert integrate_hyperexponential(DE.fa, DE.fd, DE) == (Piecewise(
        (exp(b*x*log(a))/(b*log(a)), Ne(b*log(a), 0)), (x, True)), 0, True)
    DE = DifferentialExtension(exp(a*x), x)
    assert integrate_hyperexponential(DE.fa, DE.fd, DE) == (Piecewise(
        (exp(a*x)/a, Ne(a, 0)), (x, True)), 0, True)
    DE = DifferentialExtension(x*exp(a*x), x)
    assert integrate_hyperexponential(DE.fa, DE.fd, DE) == (Piecewise(
        ((a*x - 1)*exp(a*x)/a**2, Ne(a**2, 0)), (x**2/2, True)), 0, True)
    DE = DifferentialExtension(x**2*exp(a*x), x)
    assert integrate_hyperexponential(DE.fa, DE.fd, DE) == (Piecewise(
        ((x**2*a**2 - 2*a*x + 2)*exp(a*x)/a**3, Ne(a**3, 0)),
        (x**3/3, True)), 0, True)
    DE = DifferentialExtension(x**y + z, y)
    assert integrate_hyperexponential(DE.fa, DE.fd, DE) == (Piecewise(
        (exp(log(x)*y)/log(x), Ne(log(x), 0)), (y, True)), z, True)
    DE = DifferentialExtension(x**y + z + x**(2*y), y)
    # (SymPy's numerator and denominator have the common factor log(x))
    assert integrate_hyperexponential(DE.fa, DE.fd, DE) == (Piecewise(
        ((exp(2*log(x)*y) + 2*exp(log(x)*y))/(2*log(x)), Ne(log(x), 0)),
            (2*y, True),
        ), z, True)
    # TODO: Add a test where two different parts of the extension use a
    # Piecewise, like y**x + z**x.


def test_issue_13947() -> None:
    a, t, s = Symbol('a'), Symbol('t'), Symbol('s')
    assert risch_integrate(2**(-pi)/(2**t + 1), t) == \
        2**(-pi)*t - 2**(-pi)*log(2**t + 1)/log(2)
    assert risch_integrate(a**(t - s)/(a**t + 1), t) == \
        exp(-s*log(a))*log(a**t + 1)/log(a)


def test_integrate_primitive() -> None:
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)], Tfuncs=[log])
    assert integrate_primitive(P(t, t), P(1, t), DE) == (x*log(x), -1, True)
    assert integrate_primitive(P(x, t), P(t, t), DE) == (0, NonElementaryIntegral(x/log(x), x), False)

    DE = DifferentialExtension.manual([P(1, x), P(1/x, t1), P(1/(x + 1), t2)], Tfuncs=[log, Lambda(i, log(i + 1))])
    assert integrate_primitive(P(t1, t2), P(t2, t2), DE) == \
        (0, NonElementaryIntegral(log(x)/log(1 + x), x), False)

    DE = DifferentialExtension.manual([P(1, x), P(1/x, t1), P(1/(x*t1), t2)], Tfuncs=[log, Lambda(i, log(log(i)))])
    assert integrate_primitive(P(t2, t2), P(t1, t2), DE) == \
        (0, NonElementaryIntegral(log(log(x))/log(x), x), False)

    DE = DifferentialExtension.manual([P(1, x), P(1/x, t0)], Tfuncs=[log])
    assert integrate_primitive(P(x**2*t0**3 + (3*x**2 + x)*t0**2 + (3*x**2
    + 2*x)*t0 + x**2 + x, t0), P(x**2*t0**4 + 4*x**2*t0**3 + 6*x**2*t0**2 +
    4*x**2*t0 + x**2, t0), DE) == \
        (-1/(log(x) + 1), NonElementaryIntegral(1/(log(x) + 1), x), False)

def test_integrate_hypertangent_polynomial() -> None:
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)])
    assert integrate_hypertangent_polynomial(P(t**2 + x*t + 1, t), DE) == \
        (P(t, t), P(x/2, t))
    DE = DifferentialExtension.manual([P(1, x), P(a*(t**2 + 1), t)])
    assert integrate_hypertangent_polynomial(P(t**5, t), DE) == \
        (P(1/(4*a)*t**4 - 1/(2*a)*t**2, t), P(1/(2*a), t))


def test_integrate_hypertangent_reduced() -> None:
    # Example 5.10.2 (t == tan(x/2)): sin(x)/x == 2*t/(x*(t**2 + 1)) has
    # no elementary integral
    DE = DifferentialExtension.manual([P(1, x), P((t**2 + 1)/2, t)])
    assert integrate_hypertangent_reduced(P(2*t/x, t), P(t**2 + 1, t),
        DE) == (P(0, t), P(1, t), False)
    # Example 5.10.3 (t == tan(x)): the three reduction steps
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)])
    pa = P(t**5 + t**3 + x**2*t + 1, t)
    pd = P((t**2 + 1)**3, t)
    qa, qd, b = integrate_hypertangent_reduced(pa, pd, DE)
    assert b is True
    assert cancel(qa.as_expr()/qd.as_expr() -
        (5*(x/3 + 1)*t/16 - S(43)/96)/(t**2 + 1) -
        (5*(x/3 + 1)*t/24 + S(77)/288)/(t**2 + 1)**2 -
        ((x/3 + 1)*t/6 - (x**2 - S(1)/18)/6)/(t**2 + 1)**3) == 0
    # p - Dq == 5*(1 + x/3)/16 is in k[t]
    assert cancel(pa.as_expr()/pd.as_expr() - (qd*derivation(qa, DE) -
        qa*derivation(qd, DE)).as_expr()/(qd**2).as_expr()) == \
        S(5)/16 + 5*x/48
    # Already polynomial: nothing to do
    assert integrate_hypertangent_reduced(P(t**2 + x, t), P(1, t), DE) == \
        (P(0, t), P(1, t), True)
    # Not reduced
    raises(ValueError, lambda: integrate_hypertangent_reduced(P(1, t),
        P(t, t), DE))


def test_integrate_hypertangent() -> None:
    # Example 5.10.1: tan(x)**2 + x*tan(x) + 1 == D(tan(x)) + x*tan(x), and
    # x*tan(x) has no elementary integral
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)], Tfuncs=[tan])
    assert integrate_hypertangent(P(t**2 + x*t + 1, t), P(1, t), DE) == \
        (tan(x), NonElementaryIntegral(x*tan(x), x), False)
    # Example 5.10.3
    ans, rem, b = integrate_hypertangent(P(t**5 + t**3 + x**2*t + 1, t),
        P((t**2 + 1)**3, t), DE)
    assert (b, rem) == (True, S(5)/16 + 5*x/48)  # 5*(1 + x/3)/16
    assert cancel(ans.diff(x) + rem - (tan(x)**5 + tan(x)**3 + x**2*tan(x) + 1)/
        (tan(x)**2 + 1)**3) == 0
    # tan(x) == D(log(tan(x)**2 + 1))/2 (c == 1/2 in the polynomial part)
    assert integrate_hypertangent(P(t, t), P(1, t), DE) == \
        (log(tan(x)**2 + 1)/2, 0, True)
    # Exercise 5.6 f): the residue part gives the real arc-tangent
    assert integrate_hypertangent(P(t**2 + 2, t), P((t + x)**2 + 1, t),
        DE) == (atan(x + tan(x)), 0, True)
    # Example 5.10.2 through the whole routine (t == tan(x/2))
    DE = DifferentialExtension.manual([P(1, x), P((t**2 + 1)/2, t)], Tfuncs=[Lambda(i, tan(i/2))])
    assert integrate_hypertangent(P(2*t, t), P(x*(t**2 + 1), t), DE) == \
        (0, NonElementaryIntegral(2*tan(x/2)/(x*tan(x/2)**2 + x), x), False)


def test_integrate_nonlinear_no_specials() -> None:
    a, d, = P(x**2*t**5 + x*t**4 - nu**2*t**3 - x*(x**2 + 1)*t**2 - (x**2 -
    nu**2)*t - x**5/4, t), P(x**2*t**4 + x**2*(x**2 + 2)*t**2 + x**2 + x**4 + x**6/4, t)
    # f(x) == phi_nu(x), the logarithmic derivative of J_v, the Bessel function,
    # which has no specials (see Chapter 5, note 4 of Bronstein's book).
    f = Function('phi_nu')
    DE = DifferentialExtension.manual([P(1, x),
        P(-t**2 - t/x - (1 - nu**2/x**2), t)], Tfuncs=[f])
    assert integrate_nonlinear_no_specials(a, d, DE) == \
        (-log(1 + f(x)**2 + x**2/2)/2 + (- 4 - x**2)/(4 + 2*x**2 + 4*f(x)**2), True)
    assert integrate_nonlinear_no_specials(P(t, t), P(1, t), DE) == \
        (0, False)


def test_integer_powers() -> None:
    assert integer_powers([x, x/2, x**2 + 1, x*Rational(2, 3)]) == [
            (x/6, [(x, 6), (x/2, 3), (x*Rational(2, 3), 4)]),
            (1 + x**2, [(1 + x**2, 1)])]


def test_DifferentialExtension_exp() -> None:
    assert DifferentialExtension(exp(x) + exp(x**2), x)._important_attrs == \
        (P(t1 + t0, t1), P(1, t1), [P(1, x), P(t0, t0),
        P(2*x*t1, t1)], [x, t0, t1], [Lambda(i, exp(i)),
        Lambda(i, exp(i**2))], [], ['exp', 'exp'], [x, x**2])
    assert DifferentialExtension(exp(x) + exp(2*x), x)._important_attrs == \
        (P(t0**2 + t0, t0), P(1, t0), [P(1, x), P(t0, t0)], [x, t0],
        [Lambda(i, exp(i))], [], ['exp'], [x])
    assert DifferentialExtension(exp(x) + exp(x/2), x)._important_attrs == \
        (P(t0**2 + t0, t0), P(1, t0), [P(1, x), P(t0/2, t0)],
        [x, t0], [Lambda(i, exp(i/2))], [], ['exp'], [x/2])
    assert DifferentialExtension(exp(x) + exp(x**2) + exp(x + x**2), x)._important_attrs == \
        (P((1 + t0)*t1 + t0, t1), P(1, t1), [P(1, x), P(t0, t0),
        P(2*x*t1, t1)], [x, t0, t1], [Lambda(i, exp(i)),
        Lambda(i, exp(i**2))], [], ['exp', 'exp'], [x, x**2])
    assert DifferentialExtension(exp(x) + exp(x**2) + exp(x + x**2 + 1), x)._important_attrs == \
        (P((1 + E*t0)*t1 + t0, t1), P(1, t1), [P(1, x),
        P(t0, t0), P(2*x*t1, t1)], [x, t0, t1], [Lambda(i, exp(i)),
        Lambda(i, exp(i**2))], [], ['exp', 'exp'], [x, x**2])
    # exp(x/2 + x**2) makes the tower use exp(x/2) internally; the answer
    # must stay in that exact form, not be rewritten into the principal
    # root sqrt(exp(x)) the user never wrote (which differs from exp(x/2)
    # by a locally constant sign off the real line), so no backsubs pair
    # is recorded.
    assert DifferentialExtension(exp(x) + exp(x**2) + exp(x/2 + x**2), x)._important_attrs == \
        (P((t0 + 1)*t1 + t0**2, t1), P(1, t1), [P(1, x),
        P(t0/2, t0), P(2*x*t1, t1)], [x, t0, t1],
        [Lambda(i, exp(i/2)), Lambda(i, exp(i**2))],
        [], ['exp', 'exp'], [x/2, x**2])
    assert DifferentialExtension(exp(x) + exp(x**2) + exp(x/2 + x**2 + 3), x)._important_attrs == \
        (P((t0*exp(3) + 1)*t1 + t0**2, t1), P(1, t1), [P(1, x),
        P(t0/2, t0), P(2*x*t1, t1)], [x, t0, t1], [Lambda(i, exp(i/2)),
        Lambda(i, exp(i**2))], [], ['exp', 'exp'],
        [x/2, x**2])
    # A user-written radical of an exponential folds to an opaque
    # locally constant ratio times exp(x/2); backsubs restores it exactly.
    DE = DifferentialExtension(sqrt(exp(x)), x)
    c = DE.backsubs[-1][0]
    assert DE._important_attrs == \
        (P(c*t0, t0), P(1, t0), [P(1, x), P(t0/2, t0)], [x, t0],
        [Lambda(i, exp(i/2))], [(c, exp(-x/2)*sqrt(exp(x)))], ['exp'], [x/2])

    assert DifferentialExtension(exp(x/2), x)._important_attrs == \
        (P(t0, t0), P(1, t0), [P(1, x), P(t0/2, t0)], [x, t0],
        [Lambda(i, exp(i/2))], [], ['exp'], [x/2])


def test_DifferentialExtension_log() -> None:
    # log(2*x**2 + 2*x) is rewritten in terms of the other two logarithms
    # plus an opaque locally-constant branch term (restored by backsubs),
    # not the principal-branch constant log(2), which is only valid where
    # the arguments are all positive.
    DE = DifferentialExtension(log(x)*log(x + 1)*log(2*x**2 + 2*x), x)
    c = DE.backsubs[-1][0]
    assert DE._important_attrs == \
        (P(t0*t1**2 + (c*t0 + t0**2)*t1, t1), P(1, t1),
        [P(1, x), P(1/x, t0),
        P(1/(x + 1), t1)], [x, t0, t1],
        [Lambda(i, log(i)), Lambda(i, log(i + 1))],
        [(c, log(2*x**2 + 2*x) - log(x) - log(x + 1))], ['log', 'log'],
        [x, x + 1])
    assert DifferentialExtension(x**x*log(x), x)._important_attrs == \
        (P(t0*t1, t1), P(1, t1), [P(1, x), P(1/x, t0),
        P((1 + t0)*t1, t1)], [x, t0, t1], [Lambda(i, log(i)),
        Lambda(i, exp(t0*i))], [(exp(x*log(x)), x**x)], ['log', 'exp'],
        [x, t0*x])


def test_DifferentialExtension_symlog() -> None:
    # See comment on test_risch_integrate below
    DE = DifferentialExtension(log(x**x), x)
    c = DE.backsubs[-1][0]
    assert DE._important_attrs == \
        (P(t0*x + c, t1), P(1, t1), [P(1, x), P(1/x, t0), P((t0 +
            1)*t1, t1)], [x, t0, t1], [Lambda(i, log(i)), Lambda(i, exp(i*t0))],
            [(exp(x*log(x)), x**x), (c, log(x**x) - x*log(x))],
            ['log', 'exp'], [x, t0*x])
    assert DifferentialExtension(log(x**y), x)._important_attrs == \
        (P(y*t0, t0), P(1, t0), [P(1, x), P(1/x, t0)], [x, t0],
        [Lambda(i, log(i))], [(y*log(x), log(x**y))], ['log'],
        [x])
    assert DifferentialExtension(log(sqrt(x)), x)._important_attrs == \
        (P(t0, t0), P(2, t0), [P(1, x), P(1/x, t0)], [x, t0],
        [Lambda(i, log(i))], [(log(x)/2, log(sqrt(x)))], ['log'],
        [x])


def test_DifferentialExtension_handle_first() -> None:
    assert DifferentialExtension(exp(x)*log(x), x, handle_first='log')._important_attrs == \
        (P(t0*t1, t1), P(1, t1), [P(1, x), P(1/x, t0),
        P(t1, t1)], [x, t0, t1], [Lambda(i, log(i)), Lambda(i, exp(i))],
        [], ['log', 'exp'], [x, x])
    assert DifferentialExtension(exp(x)*log(x), x, handle_first='exp')._important_attrs == \
        (P(t0*t1, t1), P(1, t1), [P(1, x), P(t0, t0),
        P(1/x, t1)], [x, t0, t1], [Lambda(i, exp(i)), Lambda(i, log(i))],
        [], ['exp', 'log'], [x, x])

    # This one must have the log first, regardless of what we set it to
    # (because the log is inside of the exponential: x**x == exp(x*log(x)))
    assert DifferentialExtension(-x**x*log(x)**2 + x**x - x**x/x, x,
    handle_first='exp')._important_attrs == \
        DifferentialExtension(-x**x*log(x)**2 + x**x - x**x/x, x,
        handle_first='log')._important_attrs == \
        (P((-1 + x - x*t0**2)*t1, t1), P(x, t1),
            [P(1, x), P(1/x, t0), P((1 + t0)*t1, t1)], [x, t0, t1],
            [Lambda(i, log(i)), Lambda(i, exp(t0*i))], [(exp(x*log(x)), x**x)],
            ['log', 'exp'], [x, t0*x])


def test_DifferentialExtension_all_attrs() -> None:
    # Test 'unimportant' attributes
    DE = DifferentialExtension(exp(x)*log(x), x, handle_first='exp')
    assert DE.f == exp(x)*log(x)
    assert DE.newf == t0*t1
    assert DE.x == x
    assert DE.cases == ['base', 'exp', 'primitive']
    assert DE.case == 'primitive'

    assert DE.level == -1
    assert DE.t == t1 == DE.T[DE.level]
    assert DE.d == P(1/x, t1) == DE.D[DE.level]
    raises(ValueError, lambda: DE.increment_level())
    DE.decrement_level()
    assert DE.level == -2
    assert DE.t == t0 == DE.T[DE.level]
    assert DE.d == P(t0, t0) == DE.D[DE.level]
    assert DE.case == 'exp'
    DE.decrement_level()
    assert DE.level == -3
    assert DE.t == x == DE.T[DE.level] == DE.x
    assert DE.d == P(1, x) == DE.D[DE.level]
    assert DE.case == 'base'
    raises(ValueError, lambda: DE.decrement_level())
    DE.increment_level()
    DE.increment_level()
    assert DE.level == -1
    assert DE.t == t1 == DE.T[DE.level]
    assert DE.d == P(1/x, t1) == DE.D[DE.level]
    assert DE.case == 'primitive'

    # Test methods
    assert DE.indices('log') == [2]
    assert DE.indices('exp') == [1]


def test_DifferentialExtension_extension_flag() -> None:
    DE = DifferentialExtension.manual([P(1, x), P(t, t)])
    # the attributes not given are empty (SymPy's None)
    assert DE._important_attrs == (P(0, t), P(1, t), [P(1, x), P(t, t)], [x, t],
        [], [], [], [])
    assert DE.d == P(t, t)
    assert DE.t == t
    assert DE.level == -1
    assert DE.cases == ['base', 'exp']
    assert DE.x == x
    assert DE.case == 'exp'

    DE = DifferentialExtension.manual([P(1, x), P(t, t)], exts=['exp'], extargs=[x])
    assert DE._important_attrs == (P(0, t), P(1, t), [P(1, x), P(t, t)], [x, t],
        [], [], ['exp'], [x])


def test_DifferentialExtension_misc() -> None:
    # Odd ends
    assert DifferentialExtension(sin(y)*exp(x), x)._important_attrs == \
        (P(sin(y)*t0, t0), P(1, t0),
        [P(1, x), P(t0, t0)], [x, t0],
        [Lambda(i, exp(i))], [], ['exp'], [x])
    # asin and acos used to fall through to the generic "Couldn't find an
    # elementary transcendental extension" error instead of the informative
    # one (the hyperbolic functions, refused with them before, are now
    # rewritten through exponentials: test_risch_task1.py)
    raises(NotImplementedError, lambda: DifferentialExtension(asin(x), x))
    try:
        DifferentialExtension(asin(x), x)
    except NotImplementedError as e:
        assert "algebraic" in str(e)
    assert DifferentialExtension(10**x, x)._important_attrs == \
        (P(t0, t0), P(1, t0), [P(1, x), P(log(10)*t0, t0)], [x, t0],
        [Lambda(i, exp(i*log(10)))], [(exp(x*log(10)), 10**x)], ['exp'],
        [x*log(10)])
    DE = DifferentialExtension(log(x) + log(x**2), x)
    c = DE.backsubs[-1][0]
    assert DE._important_attrs == \
        (P(3*t0 + c, t0), P(1, t0), [P(1, x), P(1/x, t0)], [x, t0],
        [Lambda(i, log(i))], [(c, log(x**2) - 2*log(x))], ['log'], [x])
    assert DifferentialExtension(S.Zero, x)._important_attrs == \
        (P(0, x), P(1, x), [P(1, x)], [x], [], [], [], [])
    assert DifferentialExtension(tan(as_expr(atan(x).rewrite(Log))), x)._important_attrs == \
        (P(x, x), P(1, x), [P(1, x)], [x], [], [], [], [])


def test_DifferentialExtension_tan() -> None:
    # t0 == tan(x), a hypertangent monomial with Dt0 == t0**2 + 1
    assert DifferentialExtension(tan(x), x)._important_attrs == \
        (P(t0, t0), P(1, t0), [P(1, x), P(t0**2 + 1, t0)], [x, t0],
        [Lambda(i, tan(i))], [], ['tan'], [x])
    # Arguments that are integer multiples of each other (up to constants)
    # share the generator, through the multiple-angle and addition
    # formulas: tan(x) == 2*t0/(1 - t0**2) with t0 == tan(x/2), and
    # tan(x + 1) == (t0 + tan(1))/(1 - t0*tan(1)) with t0 == tan(x)
    # (SymPy's -t0**3 + 3*t0 over 1 - t0**2: the denominator has a
    # positive leading coefficient here)
    assert DifferentialExtension(tan(x) + tan(x/2), x)._important_attrs == \
        (P(t0**3 - 3*t0, t0), P(t0**2 - 1, t0),
        [P(1, x), P(t0**2/2 + S.Half, t0)], [x, t0],
        [Lambda(i, tan(i/2))], [], ['tan'], [x/2])
    DE = DifferentialExtension(tan(x) + tan(x + 1), x)
    assert DE.T == [x, t0] and DE.exts == ['tan'] and DE.extargs == [x]
    assert cancel(DE.fa.as_expr()/DE.fd.as_expr() -
        (t0 + (t0 + tan(1))/(1 - t0*tan(1)))) == 0
    # sin, cos, sec, csc and cot are rewritten through the tangent of the
    # half angle (resp. 1/tan), the trigonometric functions of constants
    # are left alone
    assert DifferentialExtension(sin(x), x)._important_attrs == \
        (P(2*t0, t0), P(t0**2 + 1, t0),
        [P(1, x), P(t0**2/2 + S.Half, t0)], [x, t0],
        [Lambda(i, tan(i/2))], [], ['tan'], [x/2])
    assert DifferentialExtension(cos(x) + sec(x) + csc(x) + sin(y), x).T == [x, t0]
    assert DifferentialExtension(cot(x), x)._important_attrs == \
        (P(1, t0), P(t0, t0), [P(1, x), P(t0**2 + 1, t0)], [x, t0],
        [Lambda(i, tan(i))], [], ['tan'], [x])
    # tan(atan(x)) == x (note that SymPy already evaluates it); over
    # QQ(x, atan(x)), tan(2*atan(x)) is 2*x/(1 - x**2) by the structure
    # theorem (n == 1), whereas tan(atan(x)/2) is algebraic (n == 2)
    DE = DifferentialExtension(atan(x) + tan(2*atan(x)), x)
    assert DE.T == [x, t0] and DE.exts == ['atan'] and DE.extargs == [x]
    assert cancel(DE.fa.as_expr()/DE.fd.as_expr() - (t0 + 2*x/(1 - x**2))) == 0
    raises(NotImplementedError, lambda: DifferentialExtension(tan(atan(x)/2), x))
    # Nested towers in both orders
    assert DifferentialExtension(exp(tan(x)), x)._important_attrs == \
        (P(t1, t1), P(1, t1), [P(1, x), P(t0**2 + 1, t0),
        P((t0**2 + 1)*t1, t1)], [x, t0, t1],
        [Lambda(i, tan(i)), Lambda(i, exp(t0))], [], ['tan', 'exp'], [x, t0])
    assert DifferentialExtension(tan(log(x)), x)._important_attrs == \
        (P(t1, t1), P(1, t1), [P(1, x), P(1/x, t0),
        P((t1**2 + 1)/x, t1)], [x, t0, t1],
        [Lambda(i, log(i)), Lambda(i, tan(t0))], [], ['log', 'tan'], [x, t0])
    # With I present, the complex rewriting is used, as before
    assert DifferentialExtension(I*tan(x), x).exts == ['exp']


def test_DifferentialExtension_atan() -> None:
    # t0 == atan(x), a primitive monomial with Dt0 == 1/(x**2 + 1)
    assert DifferentialExtension(atan(x), x)._important_attrs == \
        (P(t0, t0), P(1, t0), [P(1, x), P(1/(x**2 + 1), t0)],
        [x, t0], [Lambda(i, atan(i))], [], ['atan'], [x])
    # atan(1/x) == -atan(x) + c with c == atan(x) + atan(1/x) locally
    # constant (it is sign(x)*pi/2), kept as an opaque constant that is
    # restored on backsubstitution, as for logarithms
    DE = DifferentialExtension(atan(x) + atan(1/x), x)
    c = DE.backsubs[-1][0]
    assert DE._important_attrs == \
        (P(c, t0), P(1, t0), [P(1, x), P(1/(x**2 + 1), t0)],
        [x, t0], [Lambda(i, atan(i))], [(c, atan(1/x) + atan(x))], ['atan'], [x])
    # atan(2*x/(1 - x**2)) == 2*atan(x) + c
    DE = DifferentialExtension(atan(2*x/(1 - x**2)) + atan(x), x)
    c = DE.backsubs[-1][0]
    assert DE.fa == P(3*t0 + c, t0) and DE.backsubs == \
        [(c, -2*atan(x) + atan(2*x/(1 - x**2)))]
    # atan(tan(x)) == x + c
    DE = DifferentialExtension(atan(tan(x)), x)
    c = DE.backsubs[-1][0]
    assert DE._important_attrs == \
        (P(c + x, t0), P(1, t0), [P(1, x), P(t0**2 + 1, t0)],
        [x, t0], [Lambda(i, tan(i))], [(c, -x + atan(tan(x)))], ['tan'], [x])
    # acot(u) is atan(1/u) plus an opaque constant
    DE = DifferentialExtension(acot(x), x)
    c = DE.backsubs[-1][0]
    assert DE._important_attrs == \
        (P(t0 + c, t0), P(1, t0), [P(1, x), P(-1/(x**2 + 1), t0)],
        [x, t0], [Lambda(i, atan(1/i))], [(c, acot(x) - atan(1/x))], ['atan'],
        [1/x])
    # Nested trigonometric functions are rewritten inside out:
    # acot(sin(x)) == atan(1/sin(x)) + c with sin(x) == 2*t0/(t0**2 + 1),
    # t0 == tan(x/2), and t1 == atan((t0**2 + 1)/(2*t0))
    DE = DifferentialExtension(acot(sin(x)), x)
    c = DE.backsubs[-1][0]
    assert DE._important_attrs == \
        (P(t1 + c, t1), P(1, t1), [P(1, x), P(t0**2/2 + S.Half, t0),
        P((t0**4 - 1)/(t0**4 + 6*t0**2 + 1), t1)], [x, t0, t1],
        [Lambda(i, tan(i/2)), Lambda(i, atan((t0**2 + 1)/(2*t0)))],
        [(c, acot(sin(x)) - atan(1/sin(x)))], ['tan', 'atan'],
        [x/2, (t0**2 + 1)/(2*t0)])
    # ... and the other nesting order, where the branch constant of the
    # rewritten acot ends up inside a tangent argument: t0 == atan(1/x),
    # t1 == tan(x + t0)
    DE = DifferentialExtension(tan(acot(x) + x), x)
    c = DE.backsubs[-1][0]
    assert DE.T == [x, t0, t1] and DE.exts == ['atan', 'tan']
    assert DE.extargs == [1/x, t0 + x] and DE.backsubs == \
        [(c, acot(x) - atan(1/x))]
    assert cancel(DE.fa.as_expr()/DE.fd.as_expr() -
        (t1 + tan(c))/(1 - t1*tan(c))) == 0
    # (sin(acot(x)) and friends evaluate to algebraic expressions before
    # they ever reach the extension building, and sin of an arc-tangent
    # plus a constant needs the algebraic tan(atan(x)/2))
    raises(NotImplementedError, lambda: DifferentialExtension(sin(acot(x)), x))
    raises(NotImplementedError, lambda: DifferentialExtension(sin(acot(x) + 1), x))
    # The acot rewriting survives the restart of the exponential part
    # (exp(x/2 + 1) over QQ(x, exp(x)) pulls out the constant and
    # rebuilds the tower from scratch)
    DE = DifferentialExtension(acot(x) + exp(x) + exp(x/2 + 1), x)
    c = DE.backsubs[-1][0]
    assert DE._important_attrs == \
        (P(t0**2 + exp(1)*t0 + t1 + c, t1), P(1, t1), [P(1, x),
        P(t0/2, t0), P(-1/(x**2 + 1), t1)], [x, t0, t1],
        [Lambda(i, exp(i/2)), Lambda(i, atan(1/i))],
        [(c, acot(x) - atan(1/x))], ['exp', 'atan'], [x/2, 1/x])
    # atan of a non-rational function is a new monomial over the tower
    assert DifferentialExtension(atan(exp(x)), x)._important_attrs == \
        (P(t1, t1), P(1, t1), [P(1, x), P(t0, t0),
        P(t0/(t0**2 + 1), t1)], [x, t0, t1],
        [Lambda(i, exp(i)), Lambda(i, atan(t0))], [], ['exp', 'atan'], [x, t0])


def test_DifferentialExtension_Rothstein() -> None:
    # Rothstein's integral
    f = (2581284541*exp(x) + 1757211400)/(39916800*exp(3*x) +
    119750400*exp(x)**2 + 119750400*exp(x) + 39916800)*exp(1/(exp(x) + 1) - 10*x)
    assert DifferentialExtension(f, x)._important_attrs == \
        (P((1757211400 + 2581284541*t0)*t1, t1), P(39916800 +
        119750400*t0 + 119750400*t0**2 + 39916800*t0**3, t1),
        [P(1, x), P(t0, t0), P(-(10 + 21*t0 + 10*t0**2)/(1 + 2*t0 +
        t0**2)*t1, t1)], [x, t0, t1],
        [Lambda(i, exp(i)), Lambda(i, exp(1/(t0 + 1) - 10*i))], [],
        ['exp', 'exp'], [x, 1/(t0 + 1) - 10*x])


class _TestingException(Exception):
    """Dummy Exception class for testing."""
    pass


def test_DecrementLevel() -> None:
    DE = DifferentialExtension(x*log(exp(x) + 1), x)
    assert DE.level == -1
    assert DE.t == t1
    assert DE.d == P(t0/(t0 + 1), t1)
    assert DE.case == 'primitive'

    with DecrementLevel(DE):
        assert DE.level == -2
        assert DE.t == t0
        assert DE.d == P(t0, t0)
        assert DE.case == 'exp'

        with DecrementLevel(DE):
            assert DE.level == -3
            assert DE.t == x
            assert DE.d == P(1, x)
            assert DE.case == 'base'

        assert DE.level == -2
        assert DE.t == t0
        assert DE.d == P(t0, t0)
        assert DE.case == 'exp'

    assert DE.level == -1
    assert DE.t == t1
    assert DE.d == P(t0/(t0 + 1), t1)
    assert DE.case == 'primitive'

    # Test that __exit__ is called after an exception correctly
    try:
        with DecrementLevel(DE):
            raise _TestingException
    except _TestingException:
        pass
    else:
        raise AssertionError("Did not raise.")

    assert DE.level == -1
    assert DE.t == t1
    assert DE.d == P(t0/(t0 + 1), t1)
    assert DE.case == 'primitive'


def test_risch_integrate() -> None:
    assert risch_integrate(t0*exp(x), x) == t0*exp(x)
    assert risch_integrate(sin(x), x, rewrite_complex=True) == -exp(I*x)/2 - exp(-I*x)/2

    # From my GSoC writeup
    assert risch_integrate((1 + 2*x**2 + x**4 + 2*x**3*exp(2*x**2))/
    (x**4*exp(x**2) + 2*x**2*exp(x**2) + exp(x**2)), x) == \
        NonElementaryIntegral(exp(-x**2), x) + exp(x**2)/(1 + x**2)


    assert risch_integrate(S.Zero, x) == 0

    # also tests prde_cancel()
    e1 = log(x/exp(x) + 1)
    ans1 = risch_integrate(e1, x)
    assert ans1 == (x*log(x*exp(-x) + 1) + NonElementaryIntegral((x**2 - x)/(x + exp(x)), x))
    assert cancel(diff(ans1, x) - e1) == 0

    # also tests issue #10798
    e2 = (log(-1/y)/2 - log(1/y)/2)/y - (log(1 - 1/y)/2 - log(1 + 1/y)/2)/y
    ans2 = risch_integrate(e2, y)
    assert ans2 == log(1/y)*log(1 - 1/y)/2 - log(1/y)*log(1 + 1/y)/2 + \
            NonElementaryIntegral((y**2*(log(-1/y) - log(1/y)) - 2*y*log(1/y)
                - log(-1/y) + log(1/y))/(2*y**3 - 2*y), y)
    assert expand_log(cancel(diff(ans2, y) - e2), force=True) == 0

    # These are tested here in addition to in test_DifferentialExtension above
    # (symlogs) to test that backsubs works correctly.  The integrals should be
    # written in terms of the original logarithms in the integrands.

    # The answer carries the locally-constant difference
    # log(x**x) - x*log(x) explicitly (it vanishes on the domain where
    # x**x is real, but not identically), so the original log(x**x)
    # notation reappears through it.
    assert risch_integrate(log(x**x), x) == \
        x**2*log(x)/2 - x**2/4 + x*(log(x**x) - x*log(x))

    assert risch_integrate(log(x**y), x) == x*log(x**y) - x*y
    assert risch_integrate(log(sqrt(x)), x) == x*log(sqrt(x)) - x/2

    # A restart (from the exponential radical path) clears backsubs, so
    # the branch-constant Dummy recorded by _log_part() must be folded
    # back into newf first, or it leaks into the result as a free symbol.
    ans = risch_integrate(log(x) + log(x**2) + exp(x) + exp(x/2 + 1), x)
    assert ans.free_symbols == {x}
    assert cancel(diff(ans, x) - (log(x) + log(x**2) + exp(x) +
        exp(x/2 + 1))) == 0

    # Mixed notation: sqrt(exp(x)) and exp(x/2) are different functions
    # off the real line (a locally constant sign apart), and both keep
    # their identity: the radical is folded with an opaque ratio that is
    # restored exactly, so the answer differentiates back to the mixed
    # integrand on every component.
    ans = risch_integrate(sqrt(exp(x)) + exp(x/2), x)
    assert cancel((ans - 2*sqrt(exp(x)) - 2*exp(x/2)).expand()) == 0
    # A pure user radical keeps its notation.
    assert risch_integrate(sqrt(exp(x)), x) == 2*sqrt(exp(x))

    # Example 6.2.1
    expr = (exp(x) - x**2 + 2*x)/((exp(x) + x)**2*x**2)*exp((x**2 - 1)/x + 1/(exp(x) + x))
    assert risch_integrate(expr, x) == exp(-x)*exp(1/(x + exp(x)) + (x**2 - 1)/x)

    # issue 28407
    # TODO: exp(exp(x)) - exp(-exp(x)) would be a simpler return form
    expr = exp(x + exp(x)) + exp(x - exp(x))
    assert risch_integrate(expr, x) == \
        (exp(2*x)*exp(-x + exp(x)) - exp(x - exp(x)))*exp(-x)

    # Ensure the results from integrate_hyperexponential() are in a simple
    # form, i.e., this doesn't return something like (1 + exp(-2*x))*exp(x)/2

    # sinh(x).rewrite(exp)
    expr = exp(x)/2 - exp(-x)/2
    assert risch_integrate(expr, x) == exp(x)/2 + exp(-x)/2

    # sin(x).rewrite(exp)
    expr = -I*(exp(I*x) - exp(-I*x))/2
    assert risch_integrate(expr, x) == -exp(I*x)/2 - exp(-I*x)/2

    # issue 26502
    expr = (-2*x*log(x) - 2*x - 2)/(x**3*log(x)**2 + 2*x**2*log(x)**2 +
        x*log(x)**2 - x)
    assert risch_integrate(expr, x) == \
        log(log(x) + 1/(x + 1)) - log(log(x) - 1/(x + 1))

def test_risch_integrate_trig() -> None:
    # Hypertangent towers end-to-end (Section 5.10)
    assert risch_integrate(tan(x), x) == log(tan(x)**2 + 1)/2
    assert risch_integrate(tan(x)**2, x) == tan(x) - x
    assert risch_integrate(tan(x)**5, x) == \
        log(tan(x)**2 + 1)/2 + tan(x)**4/4 - tan(x)**2/2
    # Example 5.10.1
    assert risch_integrate(tan(x)**2 + x*tan(x) + 1, x) == \
        tan(x) + NonElementaryIntegral(x*tan(x), x)
    # Example 5.10.2
    assert risch_integrate(sin(x)/x, x) == NonElementaryIntegral(sin(x)/x, x)
    # Example 5.10.3
    f = (tan(x)**5 + tan(x)**3 + x**2*tan(x) + 1)/(tan(x)**2 + 1)**3
    ans = risch_integrate(f, x)
    assert not ans.has(NonElementaryIntegral) and cancel(ans.diff(x) - f) == 0
    # Exercise 5.6 f)
    assert risch_integrate((2 + tan(x)**2)/(1 + (tan(x) + x)**2), x) == \
        atan(x + tan(x))
    # A hyperexponential monomial over a hypertangent one: rischDE at the
    # tangent level, including its special denominator
    assert risch_integrate(exp(tan(x))*(1 + x*(1 + tan(x)**2)), x) == \
        x*exp(tan(x))
    # Arc-tangent towers (primitive case with the real structure theorems)
    assert risch_integrate(atan(x), x) == x*atan(x) - log(x**2 + 1)/2
    assert risch_integrate(x*atan(x), x) == \
        x**2*atan(x)/2 - x/2 + atan(x)/2
    assert risch_integrate(1/((x**2 + 1)*atan(x)), x) == log(atan(x))
    assert risch_integrate(atan(x)/(x**2 + 1), x) == atan(x)**2/2
    # The half-angle rewriting of sin and cos is undone in the answers
    # (see test_restore_sincos); arc-tangents of polynomials in the
    # half-angle tangent stay as they are
    assert risch_integrate(sin(x), x) == -cos(x)
    assert risch_integrate(1/(2 + cos(x)), x) == \
        2*sqrt(3)*atan(sqrt(3)*tan(x/2)/3)/3
    # Opaque constants for piecewise-constant differences
    assert risch_integrate(atan(x) + atan(1/x), x) == x*(atan(x) + atan(1/x))
    assert risch_integrate(acot(x), x) == \
        x*(acot(x) - atan(1/x)) + x*atan(1/x) + log(x**2 + 1)/2
    # Algebraic tangents
    raises(NotImplementedError, lambda: risch_integrate(
        (tan(atan(x)/3)**2 + 1)/(x**2 + 1), x))
    # (integrate(..., risch=True) is SymPy's own entry point; the port is
    # called directly)
    assert risch_integrate(sin(x), x) == -cos(x)


def test_restore_sincos() -> None:
    # Rational functions of the half-angle tangents are rewritten through
    # the sines and cosines the user wrote, also inside the arguments of
    # other functions and in the nonelementary part; additive constants
    # are dropped from the answer
    assert risch_integrate(sin(x)**2, x) == x/2 - sin(x)*cos(x)/2
    assert risch_integrate(sin(x)**3, x) == cos(x)**3/3 - cos(x)
    assert risch_integrate(cos(x)**3, x) == sin(x) - sin(x)**3/3
    assert risch_integrate(1/(1 + sin(x)), x) == (sin(x) - 1)/cos(x)
    assert risch_integrate(sin(x)/cos(x)**2, x) == 1/cos(x)
    assert risch_integrate(x*cos(x), x) == x*sin(x) + cos(x)
    assert risch_integrate(exp(x)*sin(x), x) == \
        exp(x)*sin(x)/2 - exp(x)*cos(x)/2
    assert risch_integrate(exp(sin(x))*cos(x), x) == exp(sin(x))
    assert risch_integrate(log(sin(x))*cos(x), x) == \
        log(sin(x))*sin(x) - sin(x)
    assert risch_integrate(exp(x)*sin(exp(x)), x) == -cos(exp(x))
    assert risch_integrate(sin(sin(x))*cos(x), x) == -cos(sin(x))
    # The record survives the exponential restart
    assert risch_integrate(sin(x) + exp(x) + exp(x/2 + 1), x) == \
        2*E*exp(x/2) + exp(x) - cos(x)
    assert risch_integrate(sin(3*x), x) == -cos(3*x)/3
    assert risch_integrate(log(x)*sin(x), x) == \
        NonElementaryIntegral(log(x)*sin(x), x)
    # Logarithms with commensurable coefficients are combined into one,
    # constant factors being dropped from its argument, when that is
    # shorter
    assert risch_integrate(sin(x)/(cos(x) + 2), x) == -log(cos(x) + 2)
    assert risch_integrate(cos(x)/(sin(x) + 2), x) == log(sin(x) + 2)
    assert risch_integrate(sec(x), x) == log((sin(x) + 1)/cos(x))
    assert risch_integrate(sin(x) + tan(x), x) == -log(cos(x)) - cos(x)
    assert risch_integrate(sin(x)*cos(x)/(sin(x)**2 + 1), x) == \
        log(2 - cos(x)**2)/2
    # The tangent form is kept when it is shorter
    assert risch_integrate(1/sin(x), x) == log(tan(x/2))
    assert risch_integrate(1/(1 + cos(x))**2, x) == \
        tan(x/2)**3/6 + tan(x/2)/2
    # A tangent or cotangent the user wrote stays a tangent
    assert risch_integrate(tan(x), x) == log(tan(x)**2 + 1)/2
    assert risch_integrate(cot(x), x) == \
        log(tan(x)) - log(tan(x)**2 + 1)/2
    assert risch_integrate(sin(x)*tan(x/2), x) == \
        x - 2*tan(x/2)/(tan(x/2)**2 + 1)
    # A generator whose double angle is not an angle the user wrote
    assert risch_integrate(sin(x/2) + sin(x), x) == \
        2*sin(x/2)**2 - 2*cos(x/2)


def test_risch_integrate_symbolic_constant() -> None:
    # A symbolic constant in the exponential argument; the generic answer
    # holds for y != 0 and the degenerate case is handled by conds
    assert risch_integrate(exp(x*y), x) == \
        Piecewise((exp(x*y)/y, Ne(y, 0)), (x, True))


def test_risch_integrate_float() -> None:
    assert risch_integrate((-60*exp(x) - 19.2*exp(4*x))*exp(4*x), x) == -2.4*exp(8*x) - 12.0*exp(5*x)


def test_risch_integrate_log_to_atan() -> None:
    # Residues that come in complex-conjugate pairs give real arc-tangents
    # instead of complex logarithms (Bronstein, Section 2.8).
    e = exp(x)/((exp(x) + 1)**2 + 1)
    ans = risch_integrate(e, x)
    assert ans == atan(exp(x) + 1)
    assert cancel(diff(ans, x) - e) == 0

    assert risch_integrate(exp(x)/(exp(2*x) + 1), x) == atan(exp(x))
    assert risch_integrate(1/(x*(log(x)**2 + 1)), x) == atan(log(x))
    assert risch_integrate(1/(x**2 + 1), x) == atan(x)

    # Real and complex residues in a single term
    e = (exp(2*x) + 2*exp(x) + 7)*exp(x)/(2*(exp(x) + 3)*(exp(2*x) + 1))
    ans = risch_integrate(e, x)
    assert ans == log(exp(x) + 3)/2 + atan(exp(x))
    assert cancel(diff(ans, x) - e) == 0

    # Complex residues with a nonzero real part give both a log and an
    # atan term
    e = (exp(x) + 4)*exp(x)/((exp(x) + 1)**2 + 1)
    ans = risch_integrate(e, x)
    assert ans == log(exp(2*x) + 2*exp(x) + 2)/2 + 3*atan(exp(x) + 1)
    assert cancel(diff(ans, x) - e) == 0

    # Real irrational residues also give explicit logarithms when the
    # roots can be computed
    assert risch_integrate(exp(x)/(exp(2*x) - 2), x) == \
        sqrt(2)*log(exp(x) - sqrt(2))/4 - sqrt(2)*log(exp(x) + sqrt(2))/4

    # Terms whose residues cannot all be computed explicitly fall back
    # to a RootSum
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)], Tfuncs=[log])
    H = [(P(z**5 - z - 1, z), P(t + z, t))]
    # (SymPy 1.14's RootSum renames the variable of the Lambda to a Dummy)
    r = residue_reduce_to_basic(H, DE, z)
    assert isinstance(r, RootSum) and r.expr.subs(r.variable, z) == z**5 - z - 1
    fun = r.args[1]
    assert isinstance(fun, Lambda)
    assert fun.expr.subs(fun.variables[0], z) == z*log(z + log(x))


def test_integrate_primitive_nonelementary_residual() -> None:
    # When integrate_primitive_polynomial() fails partway (b == False after
    # a nonzero partial q has been computed), the elementary part and the
    # NonElementaryIntegral residual must still satisfy f == D(g) + i.
    for f in [log(x)*log(log(x)),  # fails after one reduction step (q != 0)
              log(log(x))**2 + log(log(x))/log(x),
              log(log(x))/log(x)]:
        g, i = risch_integrate_separate(f, x)
        assert isinstance(i, NonElementaryIntegral)
        assert cancel(together(diff(g, x) + i.function - f)) == 0


def test_risch_integrate_cancellation() -> None:
    # Requires the parametric Liouvillian cancellation case at the
    # exponential level (prde_cancel_liouvillian() via limited_integrate());
    # this used to hang because the coefficient shift i*Dt/t was computed
    # at the wrong level.
    e = exp(x)*log(exp(x) + 1)
    assert risch_integrate(e, x) == \
        exp(x)*log(exp(x) + 1) - exp(x) + log(exp(x) + 1)

    # Requires the structure-theorem fallback of parametric_log_deriv()
    # (the heuristic alone raises NotImplementedError on this one)
    e = log(exp(x) + log(x))
    g, i = risch_integrate_separate(e, x)
    assert isinstance(i, NonElementaryIntegral)
    assert cancel(together(diff(g, x) + i.function - e)) == 0

    # Purely elementary results through the same fallback (these raised
    # NotImplementedError before)
    for F in [(x - 1)*log(exp(x) + log(x)), exp(x)*log(exp(x) + log(x))]:
        e = cancel(diff(F, x))
        ans = risch_integrate(e, x)
        assert not ans.has(NonElementaryIntegral)
        assert cancel(together(diff(ans, x) - e)) == 0


def test_bound_degree_limited_integrate() -> None:
    # bound_degree() used to raise "TypeError: '>' not supported between
    # instances of 'Poly' and 'int'" on these when the sharp primitive-case
    # bound from limited_integrate() fired.  It also now only uses the bound
    # when it is an integer, as required by Lemma 6.3.3.
    for F in [exp(1/log(x))/log(x), (1 + 1/log(x))*exp(1/log(x)),
              exp(x/log(x)), exp(1/log(x))/(x*log(x)), exp(1/(x*log(x)))]:
        f = cancel(diff(F, x))
        ans = risch_integrate(f, x)
        assert not ans.has(NonElementaryIntegral)
        assert cancel(diff(ans, x) - f) == 0


def test_NonElementaryIntegral() -> None:
    assert isinstance(risch_integrate(exp(x**2), x), NonElementaryIntegral)
    assert isinstance(risch_integrate(x**x*log(x), x), NonElementaryIntegral)
    # Make sure methods of Integral still give back a NonElementaryIntegral
    assert isinstance(NonElementaryIntegral(x**x*t0, x).subs(t0, log(x)), NonElementaryIntegral)


def test_xtothex() -> None:
    a = risch_integrate(x**x, x)
    assert a == NonElementaryIntegral(x**x, x)
    assert isinstance(a, NonElementaryIntegral)


def test_DifferentialExtension_equality() -> None:
    DE1 = DE2 = DifferentialExtension(log(x), x)
    assert DE1 == DE2


def test_DifferentialExtension_printing() -> None:
    DE = DifferentialExtension(exp(2*x**2) + log(exp(x**2) + 1), x)
    # (SymPy's repr lists every attribute)
    assert repr(DE) == ("DifferentialExtension(fa=TowerPoly(t0**2 + t1, t1), fd=TowerPoly(1, t1), "
        "D=[TowerPoly(1, x), TowerPoly(2*t0*x, t0), TowerPoly(2*t0*x/(t0 + 1), t1)], T=[x, t0, t1], "
        "exts=['exp', 'log'], extargs=[x**2, t0 + 1], level=-1)")
    assert str(DE) == ("DifferentialExtension({fa=TowerPoly(t0**2 + t1, t1), "
        "fd=TowerPoly(1, t1), D=[TowerPoly(1, x), TowerPoly(2*t0*x, t0), "
        "TowerPoly(2*t0*x/(t0 + 1), t1)]})")


def test_issue_23948() -> None:
    f = (
        ( (-2*x**5 + 28*x**4 - 144*x**3 + 324*x**2 - 270*x)*log(x)**2
         +(-4*x**6 + 56*x**5 - 288*x**4 + 648*x**3 - 540*x**2)*log(x)
         +(2*x**5 - 28*x**4 + 144*x**3 - 324*x**2 + 270*x)*exp(x)
         +(2*x**5 - 28*x**4 + 144*x**3 - 324*x**2 + 270*x)*log(5)
         -2*x**7 + 26*x**6 - 116*x**5 + 180*x**4 + 54*x**3 - 270*x**2
        )*log(-log(x)**2 - 2*x*log(x) + exp(x) + log(5) - x**2 - x)**2
       +( (4*x**5 - 44*x**4 + 168*x**3 - 216*x**2 - 108*x + 324)*log(x)
         +(-2*x**5 + 24*x**4 - 108*x**3 + 216*x**2 - 162*x)*exp(x)
         +4*x**6 - 42*x**5 + 144*x**4 - 108*x**3 - 324*x**2 + 486*x
        )*log(-log(x)**2 - 2*x*log(x) + exp(x) + log(5) - x**2 - x)
    )/(x*exp(x)**2*log(x)**2 + 2*x**2*exp(x)**2*log(x) - x*exp(x)**3
       +(-x*log(5) + x**3 + x**2)*exp(x)**2)

    F = ((x**4 - 12*x**3 + 54*x**2 - 108*x + 81)*exp(-2*x)
        *log(-x**2 - 2*x*log(x) - x + exp(x) - log(x)**2 + log(5))**2)

    assert risch_integrate(f, x) == F


def test_parameters_in_the_constant_field() -> None:
    # FriCAS's integ.input: exp(v*log(x)), x**(v - 1)*a**(b*x) with symbolic
    # v, a, b; the structure equation's solution has a symbol in it (no
    # rational solution for a generic value: a new monomial, not a
    # NotImplementedError), and the rational roots of a polynomial with
    # parameters in its coefficients come from roots(), real_roots
    # refusing ZZ[v]
    a, b, v = Symbol('a'), Symbol('b'), Symbol('v')
    for f in (exp(v*log(-log(x))), (a*x + a)*exp(a*log(x))/(a*x*log(x) + b*x),
              exp(b*x*log(a) + (v - 1)*log(x)), x*exp(v*log(-log(x**2 + 1)))):
        assert isinstance(risch_integrate(f, x), NonElementaryIntegral), f


def test_exponential_over_another_exponential_gets_no_wrong_case() -> None:
    # the bug: exp(x)*exp(-a*x), the monomial exp(-a*x) over exp(x), had the
    # case exp(x) at a = 1 (the exponential taken for 1 where the
    # denominator a - 1 vanishes, while it is exp(-x) there and the
    # antiderivative is x); the case is kept where the exponent vanishes
    # with the denominator (exp(a*x) at a = 0)
    assert risch_integrate(exp(x)*exp(-a*x), x) == -exp(x)*exp(-a*x)/(a - 1)
    assert risch_integrate(exp(2*x)*exp(a*x), x) == exp(2*x)*exp(a*x)/(a + 2)
    assert risch_integrate(exp(a*x), x) == Piecewise((exp(a*x)/a, Ne(a, 0)), (x, True))
    assert risch_integrate(exp((1 - a)*x), x) == Piecewise((-exp(x*(1 - a))/(a - 1), Ne(a, 1)), (x, True))
