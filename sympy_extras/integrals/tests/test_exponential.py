"""Tests of the antiderivatives of exponentials of powers and of rational
functions of an exponential."""
from __future__ import annotations

from sympy import (symbols, exp, sqrt, pi, erf, erfi, Ei, uppergamma, hyper, Piecewise, Rational,
                   diff, simplify, atan, log)

from sympy_extras._typing_sympy import as_expr
from sympy_extras.assumptions.ask_sympy import Assumptions
from sympy_extras.integrals.conditions_sympy import numerically_equal
from sympy_extras.integrals.exponential_sympy import exponential_antiderivative, power_exponential, exponential_rational

x = symbols('x')
v = symbols('v', positive=True)
a = symbols('a', negative=True)
b, c = symbols('b c')


def _checks(F: object, f: object, facts: Assumptions = None) -> bool:
    F_, f_ = as_expr(F), as_expr(f)
    return simplify(diff(F_, x) - f_) == 0 or numerically_equal(as_expr(diff(F_, x)), f_, facts)


def test_incomplete_gamma_forms() -> None:
    # a < 0 known: the real incomplete gamma form of DLMF 8.2.4
    F = power_exponential(x**(v - 1) * exp(a * x**2), x, [x > 0])
    assert F == -(-a)**(-v / 2) * uppergamma(v / 2, -a * x**2) / 2
    assert _checks(F, x**(v - 1) * exp(a * x**2), [x > 0])
    F = power_exponential(x**(v - 1) * exp(-x), x, [x > 0])
    assert F == -uppergamma(v, x) and _checks(F, x**(v - 1) * exp(-x), [x > 0])
    # a constant in the exponent and a coefficient
    F = power_exponential(3 * x**(v - 1) * exp(a * x**3 + c), x, [x > 0])
    assert F is not None and F.has(uppergamma) and _checks(F, 3 * x**(v - 1) * exp(a * x**3 + c), [x > 0])
    # the sign of a unknown or positive: the confluent form, real for every a
    p = symbols('p', positive=True)
    F = power_exponential(x**(v - 1) * exp(p * x**2), x, [x > 0])
    assert F == x**v * hyper((v / 2,), (v / 2 + 1,), p * x**2) / v
    assert _checks(F, x**(v - 1) * exp(p * x**2), [x > 0])
    F = power_exponential(x**(v - 1) * exp(b * x**2), x, [x > 0])
    assert F is not None and F.has(hyper) and _checks(F, x**(v - 1) * exp(b * x**2), [x > 0, b > 0])
    # a negative power of x: n < 0
    F = power_exponential(exp(a / x) / x**3, x, [x > 0])
    assert _checks(F, exp(a / x) / x**3, [x > 0])
    F = power_exponential(exp(-x**3) / x**2, x, [x > 0])
    assert F == -uppergamma(-Rational(1, 3), x**3) / 3


def test_elementary_and_error_function_cases() -> None:
    assert power_exponential(exp(-x**2), x) == sqrt(pi) * erf(x) / 2
    assert power_exponential(exp(x**2), x) == sqrt(pi) * erfi(x) / 2
    F = power_exponential(exp(b * x**2), x)
    assert isinstance(F, Piecewise) and _checks(F, exp(b * x**2), [b < 0]) and _checks(F, exp(b * x**2), [b > 0])
    assert power_exponential(x**2 * exp(x**2), x) == x * exp(x**2) / 2 - sqrt(pi) * erfi(x) / 4
    assert power_exponential(x**3 * exp(x**2), x) == x**2 * exp(x**2) / 2 - exp(x**2) / 2
    assert power_exponential(exp(2 * x) / x, x) == Ei(2 * x)
    assert power_exponential(x**5 * exp(-x**3), x) == -x**3 * exp(-x**3) / 3 - exp(-x**3) / 3
    # s a negative integer: upwards to the exponential integral
    F = power_exponential(exp(x**2) / x**3, x)
    assert F is not None and F.has(Ei) and _checks(F, exp(x**2) / x**3, [x > 0])
    F = power_exponential(exp(sqrt(x)), x)
    assert F == 2 * sqrt(x) * exp(sqrt(x)) - 2 * exp(sqrt(x))
    # sums of terms
    F = power_exponential(exp(-x**2) + x * exp(-x**2), x)
    assert F == sqrt(pi) * erf(x) / 2 - exp(-x**2) / 2


def test_quadratic_exponents() -> None:
    F = exponential_antiderivative(x * exp(x**2 + 2 * x), x)
    assert F is not None and _checks(F, x * exp(x**2 + 2 * x))
    F = exponential_antiderivative((2 * x + 4) * exp(-x**2 - 2 * x - 1), x)
    assert F == sqrt(pi) * erf(x + 1) - exp(-(x + 1)**2)
    F = exponential_antiderivative(x**2 * exp(a * x**2 + b * x), x)
    assert F is not None and F.has(erf) and _checks(F, x**2 * exp(a * x**2 + b * x))
    F = exponential_antiderivative(exp(a * x**2 + b * x), x)
    assert F is not None and _checks(F, exp(a * x**2 + b * x))


def test_rational_functions_of_the_exponential() -> None:
    assert exponential_rational(exp(x) / (exp(2 * x) + 1), x) == atan(exp(x))
    assert exponential_rational(1 / (exp(x) + 1), x) == x - log(exp(x) + 1)
    F = exponential_rational(exp(3 * x) / (exp(2 * x) - 1), x)
    assert F is not None and _checks(F, exp(3 * x) / (exp(2 * x) - 1), [x > 1])
    # symbolic rate
    r = symbols('r', positive=True)
    F = exponential_rational(exp(r * x) / (exp(2 * r * x) + 1), x)
    assert F == atan(exp(r * x)) / r
    # binomials of the exponential by t**q = a + b exp(c x)
    assert exponential_rational(exp(x) / sqrt(exp(x) + 1), x) == 2 * sqrt(exp(x) + 1)
    F = exponential_rational((exp(x) + 2)**Rational(3, 2) / (exp(x) + 1), x)
    assert F is not None and _checks(F, (exp(x) + 2)**Rational(3, 2) / (exp(x) + 1))
    F = exponential_rational((exp(x) + 1)**Rational(1, 3) / exp(x), x)
    assert F is not None and _checks(F, (exp(x) + 1)**Rational(1, 3) / exp(x))


def test_outside_the_module() -> None:
    assert exponential_antiderivative(exp(x**2) * exp(x**3), x) is None      # two powers
    assert exponential_antiderivative(exp(x) * log(x), x) is None            # not of the forms
    assert exponential_antiderivative(x**2 / (x**2 + 1), x) is None          # no exponential
    assert exponential_antiderivative(exp(x) / (exp(x) + x), x) is None      # not rational in exp(x)
    assert power_exponential(exp(exp(x)), x) is None


def test_the_generator_of_the_exponentials_has_a_canonical_sign() -> None:
    # the bug: the rates of the exponentials came from a set, and when
    # exp(-x) came first the substitution was u = exp(-x), which turned
    # (exp(x) + 1)**(1/3) into (1/u + 1)**(1/3), refused; one run in two
    # returned None depending on SymPy's random generator
    # (the generator itself is tested on the core in test_exponential_native.py)
    import sympy.core.random as srandom
    for seed in range(4):
        srandom.seed(seed)
        F = exponential_rational((exp(x) + 1)**Rational(1, 3) / exp(x), x)
        assert F is not None and _checks(F, (exp(x) + 1)**Rational(1, 3) / exp(x)), seed


def test_a_linear_shift_reaches_the_exponential_integrals() -> None:
    # Maxima's rtest_integrate 114-118 and 133-134: exp(c*z)/(a*z + b)**k
    # and (a*z + b)**w*exp(c*z + d) go through t = a*z + b to the first
    # form, the exponential integral E_k and the incomplete gamma
    from sympy import Ei, diff, exp, simplify, symbols
    from sympy_extras.integrals.exponential_sympy import exponential_antiderivative
    from sympy_extras.integrals.indefinite_sympy import is_antiderivative
    a, b, c, d, w, z = symbols('a b c d w z')
    F = exponential_antiderivative(exp(2*z)/(z + 1)**2, z)
    assert F is not None and F.has(Ei) and simplify(diff(F, z) - exp(2*z)/(z + 1)**2) == 0
    for f in (exp(c*z)/(a*z + b)**2, exp(c*z)/(a*z + b)**3, (a*z + b)**w*exp(c*z + d)):
        F = exponential_antiderivative(f, z)
        assert F is not None and is_antiderivative(F, f, z) is True, f


def test_symbolic_exponents_and_summed_exponents() -> None:
    # Maxima's rtest_integrate 7, 78 and 274: a**(b*z**r) with a symbolic
    # r, once written as an exponential, is the incomplete gamma family
    # with n = r, and a**(b*z**2)*h**(c*z**2) combines into an exponential
    # whose exponent is a sum, one monomial after factoring
    from sympy import exp, log, symbols
    from sympy_extras.integrals.exponential_sympy import power_exponential
    from sympy_extras.integrals.indefinite_sympy import is_antiderivative
    A, a, b, c, h, r, v, z = symbols('A a b c h r v z')
    for f in (z**(v - 1)*exp(A*z**r), exp(A*z**r), exp(b*z**2*log(a) + c*z**2*log(h))):
        F = power_exponential(f, z)
        assert F is not None and is_antiderivative(F, f, z) is True, f


def test_linear_factors_shift_and_the_confluent_form_for_odd_powers() -> None:
    # (x + 1)*exp(-(x + 1)**3) through t = x + 1 (a plain linear factor is a
    # shift); the incomplete gamma form -uppergamma(s, -a*x**n) is real for
    # -a*x**n > 0 only, so for an odd n without x > 0 the confluent form,
    # real on the whole line
    from sympy import exp, hyper, symbols, uppergamma
    from sympy_extras.integrals.exponential_sympy import exponential_antiderivative
    from sympy_extras.integrals.indefinite_sympy import is_antiderivative
    x = symbols('x')
    f = (x + 1) * exp(-x**3 - 3 * x**2 - 3 * x)
    F = exponential_antiderivative(f, x)
    assert F is not None and F.has(hyper) and not F.has(uppergamma) and is_antiderivative(F, f, x) is True
    G = exponential_antiderivative(x * exp(-x**3), x, [x > 0])
    assert G is not None and G.has(uppergamma) and is_antiderivative(G, x * exp(-x**3), x, [x > 0]) is True
    H = exponential_antiderivative(x * exp(-x**4), x)   # an even power: the gamma form, real on the line (erfc here)
    assert H is not None and not H.has(hyper)
    # -sqrt(pi)*erfc(sqrt(x**4))/4: sqrt(x**4) is -x**2 where re(x**2) < 0,
    # so it holds for a real x only (the check of the branches, batch 35)
    r = symbols('r', real=True)
    assert is_antiderivative(H.subs(x, r), r * exp(-r**4), r) is True
    assert is_antiderivative(H, x * exp(-x**4), x) is False


def test_nested_powers_by_the_incomplete_gamma_function() -> None:
    # Maxima's rtest_integrate 20, 14, 22, 65: (z**r)**p is not z**(r*p) off
    # the positive axis, but the Gamma form with the nested power kept is
    # an antiderivative everywhere (checked by differentiation)
    from sympy import uppergamma, diff, cancel
    from sympy_extras.integrals.exponential_sympy import nested_power_exponential
    z, a, r, p = symbols('z a r p')
    F = nested_power_exponential(exp(a * (z**r)**p), z)
    assert F == -z * uppergamma(1 / (p * r), -a * (z**r)**p) / (p * r * (-a * (z**r)**p)**(1 / (p * r)))
    assert nested_power_exponential(exp(a * sqrt(z**2)), z) == z * exp(a * sqrt(z**2)) / (a * sqrt(z**2))
    # a nested power in the prefactor
    F = nested_power_exponential(exp(a * z) / sqrt(z**3), z)
    assert F is not None and cancel(diff(F, z) - exp(a * z) / sqrt(z**3)) == 0
    # a plain power is the module's first route, not this one
    assert nested_power_exponential(exp(a * z**2), z) is None
    assert exponential_antiderivative(z**2 * exp(a * (z**r)**p), z) is not None


def test_rational_functions_times_an_exponential_by_the_exponential_integral() -> None:
    # Maxima's rtest_integrate 125, 126: the roots of the denominator symbolic
    from sympy import diff, simplify
    from sympy_extras.integrals.exponential_sympy import rational_exponential
    z, a, b, c = symbols('z a b c')
    F = rational_exponential(exp(c * z) / (a * z**2 + b), z)
    assert F is not None and F.has(Ei) and simplify(diff(F, z) - exp(c * z) / (a * z**2 + b)) == 0
    assert rational_exponential(exp(c * z) / (z**2 - 1), z) == exp(c) * Ei(c * (z - 1)) / 2 - exp(-c) * Ei(c * (z + 1)) / 2
    # a repeated root by the by-parts reduction
    from sympy import E
    assert rational_exponential(exp(z) / (z - 1)**2, z) == E * Ei(z - 1) - exp(z) / (z - 1)


def test_exponentials_of_a_square_and_its_reciprocal_by_the_error_function() -> None:
    # Maxima's rtest_integrate 145, 147: d**(a*z**2 + b/z**2) through the
    # dispatcher's rewriting, exp(-x**2 - 1/x**2) directly
    from sympy import diff, simplify, erf
    from sympy_extras.integrals.exponential_sympy import reciprocal_square_exponential
    from sympy_extras.integrals.indefinite_sympy import indefinite_integral
    x, z, a, b, d = symbols('x z a b d')
    F = reciprocal_square_exponential(exp(-x**2 - 1 / x**2), x)
    assert F == sqrt(pi) * (exp(-2) * erf(x - 1 / x) + exp(2) * erf(x + 1 / x)) / 4
    F = reciprocal_square_exponential(exp(a * z**2 + b / z**2), z)
    assert F is not None and simplify(diff(F, z) - exp(a * z**2 + b / z**2)) == 0
    assert indefinite_integral(d**(a * z**2 + b / z**2), z).has(erf)


def test_repeated_roots_in_the_exponential_integral_route() -> None:
    # Maxima's rtest_integrate 127, 128, 131, 132 (Mathematica gives the
    # same Ei forms): the Laurent coefficients at a repeated symbolic root
    # and the by-parts reduction of exp(c*x)/(x - r)**k
    from sympy import diff, simplify, E
    from sympy_extras.integrals.exponential_sympy import rational_exponential
    z, a, b, c = symbols('z a b c')
    assert rational_exponential(exp(z) / (z - 1)**2, z) == E * Ei(z - 1) - exp(z) / (z - 1)
    F = rational_exponential(exp(c * z) / (a * z**2 + b)**2, z)
    assert F is not None and F.has(Ei) and simplify(diff(F, z) - exp(c * z) / (a * z**2 + b)**2) == 0


def test_the_error_function_of_a_composite_argument() -> None:
    # FriCAS's integ 121 and 132 (Mathematica: erfi(x + 1/x) and
    # erfi(1 + x + log(x)**2), both times sqrt(pi)/2): the square read off
    # the exponent by factoring, with the constant kept in it
    from sympy import erfi, log, diff, simplify
    from sympy_extras.integrals.exponential_sympy import composite_gaussian
    x = symbols('x')
    assert composite_gaussian((1 - 1 / x**2) * exp(-(x + 1 / x)**2), x) == sqrt(pi) * erf((x**2 + 1) / x) / 2
    F = composite_gaussian((x**2 - 1) * exp((x**4 + 2 * x**2 + 1) / x**2) / x**2, x)
    assert F == sqrt(pi) * erfi((x**2 + 1) / x) / 2
    f = (x + 2 * log(x)) * exp(x**2 + 2 * x + (2 * x + 2) * log(x)**2 + log(x)**4 + 1) / x
    F = composite_gaussian(f, x)
    assert F == sqrt(pi) * erfi(x + log(x)**2 + 1) / 2 and simplify(diff(F, x) - f) == 0
    # exp((x + 1/x)**2)/x**2 has no g' factor: with h = x - 1/x, whose
    # square is g**2 - 4, it is a pair of error functions (FriCAS's integ
    # 122; Mathematica gives the same pair)
    F = composite_gaussian(exp((x + 1 / x)**2) / x**2, x)
    assert F == -sqrt(pi) * erfi((x**2 + 1) / x) / 4 + sqrt(pi) * exp(4) * erfi(x - 1 / x) / 4
    # a sum with a plain monomial, and the logarithmic substitution with
    # powers of x (FriCAS's integ 200, 127, 128)
    from sympy_extras.integrals.indefinite_sympy import verified_antiderivative
    found = verified_antiderivative((1 - exp(-x**2))**2 / x**3, x)
    assert found is not None and found[1] == 'exponential' and found[0].has(Ei)
    found = verified_antiderivative(exp(-log(x)**2 - 1) / x**3, x)
    assert found is not None and found[0] == sqrt(pi) * erf(log(x) + 1) / 2
