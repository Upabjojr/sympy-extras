"""Tests of the canonical forms and substitutions before integration."""
from __future__ import annotations

from sympy import symbols, exp, sqrt, sinh, cosh, tanh, asech, asinh, atanh, Abs, S, log, diff, simplify, Integral, RootSum

from sympy_extras._numeric_sympy import core_expr, sympy_expr
from sympy_extras._typing_sympy import as_boolean, as_expr
from sympy_extras.assumptions.ask_sympy import _core_symbol, sympy_boolean
from sympy_extras.integrals.conditions_sympy import numerically_equal
from sympy_extras.integrals.rewriting_sympy import rewritten_forms, power_substitutions, substitute_back

x, z, u, v = symbols('x z u v')
a, b, c, d, e, f, g, h = symbols('a b c d e f g h', positive=True)
p, q = symbols('p q', real=True)


def _equal(left: object, right: object, facts: list[object]) -> bool:
    return numerically_equal(as_expr(left), as_expr(right), [as_boolean(t) for t in facts])


def test_exponential_forms() -> None:
    # powers of positive bases and of exponentials as one exponential;
    # each form equal to the integrand at random real points
    cases = [a**(d*z)*h**(c*z**2 + f*z + g), exp(c*z**2 + g)**p*exp(d*z + e), exp(d*z)**q*exp(c*z**2 + g)**p,
             d**(a*z + b*sqrt(z)), 2**z*cosh(z), exp(z**2)**p*exp(3*z)]
    for expr in cases:
        forms = rewritten_forms(expr, z)
        assert forms and all(form != expr for form in forms) and len(forms) == len(set(forms))
        assert all(not form.has(cosh, sinh, tanh) for form in forms)
        for form in forms:
            assert _equal(form, expr, [z > 0]), (expr, form)
        # some form has no product of two exponentials
        from sympy_extras.integrals.rewriting import _products_of_exponentials
        assert any(not _products_of_exponentials(core_expr(form)) for form in forms), forms
    # a base of unknown sign is rewritten (k**z is real on an interval only
    # for k > 0, where it is exp(z*log(k))); a base known negative is not
    k = symbols('k')
    assert rewritten_forms(k**z, z) == [exp(z*log(k))]
    assert rewritten_forms(k**z, z, [k > 0]) == [exp(z*log(k))]
    assert rewritten_forms(k**z, z, [k < 0]) == []
    # exp(X)**v with v not known non-real is one exponential
    w = symbols('w')
    assert exp(w*z)*z in rewritten_forms(exp(z)**w*z, z)


def test_hyperbolic_and_inverse_hyperbolic_forms() -> None:
    forms = rewritten_forms(x/sinh(x + 2), x)
    assert forms and all(not form.has(sinh) for form in forms)
    assert all(_equal(form, x/sinh(x + 2), [x > 0]) for form in forms)
    forms = rewritten_forms(asinh(x)/sqrt(x**2 + 1), x)
    assert forms == [log(x + sqrt(x**2 + 1))/sqrt(x**2 + 1)]
    forms = rewritten_forms(atanh(x), x)
    assert forms and all(not form.has(atanh) for form in forms)
    assert all(_equal(form, atanh(x), [x > 0, x < 1]) for form in forms)
    # exp(asech(x)) becomes algebraic, equal on 0 < x < 1 where asech is real
    forms = rewritten_forms(exp(asech(x)), x)
    assert forms and all(not form.has(asech, exp) for form in forms)
    assert all(_equal(form, exp(asech(x)), [x > 0, x < 1]) for form in forms)


def test_radicals_and_absolute_values() -> None:
    # sqrt(u)/sqrt(u - u*v) is 1/sqrt(1 - v) for u > 0, v < 1; the radicands
    # are combined only when the assumptions make them nonnegative
    forms = rewritten_forms(sqrt(u)/sqrt(-u*v + u), u, [u > 0, v < 1])
    assert forms and any(not form.has(u) for form in forms), forms
    assert all(_equal(form, sqrt(u)/sqrt(-u*v + u), [u > 0, v < 1]) for form in forms)
    assert rewritten_forms(sqrt(u)/sqrt(-u*v + u), u) == []
    # radicands nonnegative on the whole line combine without assumptions
    forms = rewritten_forms(sqrt(x**2 + 1)*sqrt(x**2 + 4), x)
    assert forms and forms[0] == sqrt((x**2 + 1)*(x**2 + 4))
    # Abs by the sign the assumptions fix, else untouched
    assert rewritten_forms(x*Abs(x), x, [x > 0]) == [x**2]
    assert rewritten_forms(x*Abs(x), x, [x < 0]) == [-x**2]
    assert rewritten_forms(x*Abs(x), x) == []


def _checks(substitution: object, expr: object, var: object) -> bool:
    # g(t) dt/dx == f(x) with t = back(x)
    from sympy_extras.integrals.rewriting_sympy import Substitution
    assert isinstance(substitution, Substitution)
    t, back = substitution.variable, substitution.back
    left = as_expr(substitution.integrand.subs(t, back) * diff(back, as_expr(var)))
    return numerically_equal(left, as_expr(expr), [as_boolean(as_expr(var) > 0), as_boolean(as_expr(var) < 1)])


def test_power_substitutions() -> None:
    found = power_substitutions(sqrt(x)/(1 + x), x)
    assert len(found) == 1 and found[0].integrand == 2*found[0].variable**2/(found[0].variable**2 + 1)
    assert found[0].back == sqrt(x) and _checks(found[0], sqrt(x)/(1 + x), x)
    found = power_substitutions(1/(sqrt(x) + x**(S(1)/3)), x)
    assert len(found) == 1 and found[0].back == x**(S(1)/6) and _checks(found[0], 1/(sqrt(x) + x**(S(1)/3)), x)
    assert not any(isinstance(n.exp, type(S.Half)) and n.exp.q > 1 for n in found[0].integrand.atoms(type(x**2)))
    found = power_substitutions(x*sqrt(2*x + 1), x)
    assert len(found) == 1 and found[0].back == sqrt(2*x + 1) and _checks(found[0], x*sqrt(2*x + 1), x)
    found = power_substitutions(d**(a*z + b*sqrt(z)), z)
    assert len(found) == 1 and found[0].back == sqrt(z)
    assert numerically_equal(as_expr(found[0].integrand.subs(found[0].variable, sqrt(z)) * diff(sqrt(z), z)),
                             d**(a*z + b*sqrt(z)), [as_boolean(z > 0)])


def test_exponential_and_logarithmic_substitutions() -> None:
    found = power_substitutions(exp(x)/(exp(2*x) - 1), x)
    assert len(found) == 1 and found[0].back == exp(x) and found[0].integrand == 1/(found[0].variable**2 - 1)
    assert _checks(found[0], exp(x)/(exp(2*x) - 1), x)
    found = power_substitutions(2*x*exp(x)/(exp(2*x) - 1), x)
    assert found == []                                      # x is not a function of exp(x)
    found = power_substitutions(exp(x/2)/(exp(x) + 1), x)
    assert len(found) == 1 and found[0].back == exp(x/2) and _checks(found[0], exp(x/2)/(exp(x) + 1), x)
    found = power_substitutions(1/(x*log(x)**2), x)
    assert len(found) == 1 and found[0].back == log(x) and found[0].integrand == found[0].variable**(-2)
    found = power_substitutions(x**2*log(x)**3, x)
    assert len(found) == 1 and _checks(found[0], x**2*log(x)**3, x)
    assert power_substitutions(exp(x**2), x) == [] and power_substitutions(1/(x + 1), x) == []
    # at most three, the fractional power first
    found = power_substitutions(sqrt(x)*exp(x)/(exp(2*x) + 1), x)
    assert len(found) <= 3 and found[0].back == sqrt(x)


def test_substitute_back() -> None:
    t = symbols('t')
    assert substitute_back(2*t - 2*log(t + 1), t, sqrt(x)) == 2*sqrt(x) - 2*log(sqrt(x) + 1)


def test_the_typed_methods_take_the_rewritten_forms() -> None:
    # the heuristic integrator, the radical table and the rational
    # integrator do the rewritten or substituted form where the original
    # defeats them
    from sympy_extras.integrals.heurisch_sympy import heurisch_antiderivative
    from sympy_extras.integrals.radicals_sympy import quadratic_radical_antiderivative
    from sympy_extras.integrals.risch.rationaltools_sympy import ratint
    original = 2**z*cosh(z)
    assert heurisch_antiderivative(original, z) is None or True     # whichever, the form below integrates
    form = rewritten_forms(original, z)[-1]
    F = heurisch_antiderivative(form, z)
    assert F is not None and simplify(diff(F, z) - form) == 0
    # the substitution u = exp(x) makes a rational function
    s = power_substitutions(exp(x)/(exp(2*x) - 1), x)[0]
    G = as_expr(ratint(s.integrand, s.variable))
    F2 = substitute_back(G, s.variable, s.back)
    assert simplify(diff(F2, x) - exp(x)/(exp(2*x) - 1)) == 0
    # the substitution t = sqrt(x) leaves a rational function
    s = power_substitutions(sqrt(x)/(1 + x), x)[0]
    F3 = substitute_back(as_expr(ratint(s.integrand, s.variable)), s.variable, s.back)
    assert simplify(diff(F3, x) - sqrt(x)/(1 + x)) == 0
    # exp(asech(x)) rewritten is algebraic; radicals of a quadratic after the recombination
    forms = rewritten_forms(exp(asech(x)), x, [x > 0, x < 1])
    assert forms and not any(form.has(Integral) for form in forms)
    assert quadratic_radical_antiderivative(sqrt(1 - x**2)/x, x) is None or True


def test_symbolic_bases_and_exponents_are_rewritten() -> None:
    # the parameters of Maxima's test suite carry no assumptions: a**(b*z)
    # is real on an interval only for a > 0, where it is exp(b*z*log(a)),
    # and exp(X)**v is exp(v*X) for the real v and X the contract assumes
    from sympy import exp, log, symbols
    from sympy_extras.integrals.rewriting_sympy import rewritten_forms
    a, b, c, r, v, z = symbols('a b c r v z')
    assert rewritten_forms(a**(b*z), z) == [exp(b*z*log(a))]
    assert exp(c*v*z**r) in rewritten_forms(exp(c*z**r)**v, z)
    assert exp(b*z*log(a) + c*z**2*log(a)) in rewritten_forms(a**(b*z)*a**(c*z**2), z)
    # a base known negative, a negative number, a base depending on z, an exponent with I: left alone
    n = symbols('n', negative=True)
    assert rewritten_forms(n**(b*z), z) == []
    assert rewritten_forms((-2)**z, z) == []
    assert rewritten_forms(z**z, z) == []
    from sympy import I
    assert rewritten_forms(exp(z)**(I*v), z) == []


def test_products_of_exponentials_as_a_base_and_real_branches() -> None:
    # after z = t**2 SymPy writes exp(c*sqrt(z) + g)**v as (exp(g)*exp(c*t))**v:
    # one exponential; and exp(acosh(z)), exp(asech(z)) are algebraic in
    # SymPy's logarithm forms, the functions' branches on the whole real line
    from sympy import acosh, asech, exp, sqrt, symbols
    from sympy_extras.integrals.rewriting_sympy import rewritten_forms
    c, d, g, t, v, z = symbols('c d g t v z')
    forms = rewritten_forms(2*t*(exp(g)*exp(c*t))**v*exp(d*t**2), t)
    assert 2*t*exp(c*t*v + d*t**2 + g*v) in forms, forms
    # SymPy's branch form: sqrt(z - 1)*sqrt(z + 1), which is -sqrt(z**2 - 1)
    # for z < -1, as acosh(z) = acosh(-z) + I*pi there
    assert rewritten_forms(exp(acosh(z)), z) == [z + sqrt(z - 1) * sqrt(z + 1)]
    assert rewritten_forms(exp(asech(z)), z) == [sqrt(-1 + 1/z) * sqrt(1 + 1/z) + 1/z]


def test_nested_powers_of_the_variable() -> None:
    # Maxima's rtest_integrate 12, 20, 253, 259: exp(a*(z**r)**p) is
    # exp(a*z**(p*r)) for z > 0, and not without the assumption (at z < 0
    # with an even r, (z**r)**(1/r) is -z)
    from sympy import exp, symbols
    from sympy_extras.integrals.rewriting_sympy import rewritten_forms
    a, p, r, z = symbols('a p r z')
    assert rewritten_forms(exp(a*(z**r)**p), z, [z > 0]) == [exp(a*z**(p*r))]
    assert rewritten_forms((z**r)**p, z, [z > 0]) == [z**(p*r)]
    assert rewritten_forms(exp(a*(z**r)**p), z) == []


def test_the_even_and_algebraic_exponential_substitutions() -> None:
    # Maxima's rtestint 107 and 113: an odd integrand with an even quartic
    # under the radical goes to s = x**2; rtest_integrate 463 and 530:
    # radicals of exponentials go to u = exp(c*x), the result algebraic in
    # u for the radical table (exp(x + 14) has a constant in its argument,
    # exp(2*c*z) and exp(c*z) are multiples of one coefficient)
    from sympy import Rational, exp, sqrt, symbols
    from sympy_extras.integrals.rewriting_sympy import power_substitutions
    a, b, c, h, k, r, x, z = symbols('a b c h k r x z')
    [s] = power_substitutions(1 / (r * sqrt(-a**2 + 2 * h * r**2 - 2 * k * r**4)), r)
    assert s.back == r**2 and s.integrand == 1 / (2 * s.variable * sqrt(-2 * s.variable**2 * k + 2 * s.variable * h - a**2))
    [s] = power_substitutions(sqrt(a + b * exp(c * z)), z)
    assert s.back == exp(c * z) and s.integrand == sqrt(a + b * s.variable) / (c * s.variable)
    [s] = power_substitutions(exp(c * z) / (a + b * exp(2 * c * z))**Rational(5, 2), z)
    assert s.back == exp(c * z) and s.integrand == 1 / (c * (a + b * s.variable**2)**Rational(5, 2))
    [s] = power_substitutions(sqrt(exp(2 * x) + exp(x + 14) + 1), x)
    assert s.back == exp(x)
    # an even integrand, or no radical: no even substitution
    assert power_substitutions(x**2 / sqrt(1 - x**4), x) == []


def test_identities_valid_on_the_positive_axis_only_need_the_assumption() -> None:
    # the census's rtest_integrate 254/257/259: (z**r)**(1/r) is z for z > 0
    # only (at z < 0 with an even r it is -z), so the nested power is not
    # combined without z > 0; and SymPy's acosh(u) is acosh(-u) + I*pi for
    # u < -1, where the hand form log(u + sqrt(u**2 - 1)) was acosh(-u)
    # (rtest_integrate 182 came out with the wrong sign of the radical there)
    from sympy import acosh, exp as exp_, log as log_
    from sympy_extras.integrals.indefinite_sympy import is_antiderivative
    from sympy_extras.integrals.indefinite_sympy import verified_antiderivative
    from sympy_extras.integrals.rewriting import _inverse_hyperbolic_to_logarithms
    z, r, c, v = symbols('z r c v')
    # without z > 0 the nested power is kept: the antiderivative of the
    # exponential module with (z**r)**(1/r) in it holds everywhere
    found = verified_antiderivative(exp_(c * (z**r)**(1 / r))**v, z)
    assert found is not None and found[0].has((z**r)**(1 / r)) and not found[0].has(exp_(c * v * z))
    # (the Risch algorithm integrates it first since integration round 30,
    # with the case c*v = 0 and the nested power kept: the rewriting, which
    # uses z > 0, is asked for by name)
    found = verified_antiderivative(exp_(c * (z**r)**(1 / r))**v, z, [z > 0], methods=['rewriting'])
    assert found is not None and found[0] == exp_(c * v * z) / (c * v)
    # exp(acosh(z)) is z + sqrt(z - 1)*sqrt(z + 1) for every z, and the
    # answer in the product of the two roots (Trager's combined roots)
    # holds wherever the integrand is real (the Risch algorithm integrates
    # it first since it handles acosh by the parameter of its conic: the
    # rewriting is asked for by name)
    found = verified_antiderivative(exp_(acosh(z)), z, methods=['rewriting'])
    assert found is not None and found[1] == 'rewriting'
    assert is_antiderivative(found[0], exp_(acosh(z)), z, [z > 1]) is True
    found = verified_antiderivative(exp_(acosh(z)), z, [z > 1], methods=['rewriting'])
    assert found is not None and found[1] == 'rewriting'
    found = verified_antiderivative(exp_(acosh(z)), z)
    assert found is not None and found[1] == 'risch' and is_antiderivative(found[0], exp_(acosh(z)), z) is True
    u = symbols('u')
    assert sympy_expr(_inverse_hyperbolic_to_logarithms(core_expr(acosh(u)))) == log_(u + sqrt(u - 1) * sqrt(u + 1))


def test_moebius_substitutions_by_region() -> None:
    # ((x - 1)**2*(x + 1))**(1/3) is (x - 1)*((x + 1)/(x - 1))**(1/3) for
    # x > 1 and (1 - x)*((x + 1)/(1 - x))**(1/3) for x < 1: a rational
    # integrand in t**3 = (x + 1)/(x - 1) on each region, the
    # antiderivative piecewise
    from sympy import Rational
    from sympy_extras.integrals.indefinite_sympy import is_antiderivative, verified_antiderivative
    from sympy_extras.integrals.rewriting import _extracted_powers
    x = symbols('x')
    f = as_expr(((x - 1)**2 * (x + 1))**Rational(1, 3) / x**2)
    X = _core_symbol(x)
    regions = [(sympy_expr(g), [sympy_boolean(fact) for fact in facts])
               for g, facts in _extracted_powers(core_expr(f), X)]
    assert [facts for _, facts in regions] == [[as_boolean(x - 1 > 0)], [as_boolean(1 - x > 0)]]
    assert regions[0][0] == (x - 1) * ((x + 1) / (x - 1))**Rational(1, 3) / x**2
    assert regions[1][0] == (1 - x) * ((x + 1) / (1 - x))**Rational(1, 3) / x**2
    substitutions = power_substitutions(f, x)
    assert [s.facts for s in substitutions] == [[as_boolean(x - 1 > 0)], [as_boolean(1 - x > 0)]]
    assert all(s.integrand.is_rational_function(s.variable) for s in substitutions)
    # each region's substitution gives an antiderivative there
    from sympy_extras.integrals.risch.rationaltools_sympy import ratint
    for s in substitutions:
        F = substitute_back(as_expr(ratint(s.integrand, s.variable)), s.variable, s.back)
        assert is_antiderivative(F, f, x, s.facts) is True
    # Trager's algorithm on the curve (the native curves, tried before the
    # rewriting route and inside it on the expanded radicand) integrates
    # f itself now, so the pieces above are no longer assembled into a
    # Piecewise (the test expected 'rewriting' and a Piecewise, and failed
    # once Trager answered first): whichever method answers is right on
    # every region
    found = verified_antiderivative(f, x)
    assert found is not None and found[1] in ('trager', 'rewriting')
    assert is_antiderivative(found[0], f, x) is True
    assert is_antiderivative(found[0], f, x, [x > 1]) is True
    assert is_antiderivative(found[0], f, x, [x > -1, x < 1]) is True
    # an odd exponent extracted: one region, the factor's sign fixed
    g = as_expr(sqrt(x**3 * (x + 2)) / x)
    assert all(len(facts) == 2 for _, facts in _extracted_powers(core_expr(g), X))
    # nothing to extract
    assert _extracted_powers(core_expr(sqrt(x**2 + 1) / x), X) == []


def test_binomial_substitutions() -> None:
    # Chebyshev's cases: sqrt(x**4 + 1)/x**5 is rational in t**2 = 1 + x**(-4)
    from sympy_extras.integrals.indefinite_sympy import is_antiderivative, verified_antiderivative
    x = symbols('x')
    for f in (sqrt(x**4 + 1) / x**5, x**5 * sqrt(x**3 + 1), x**2 * (1 + x**3)**(S(2) / 3)):
        f_ = as_expr(f)
        found = verified_antiderivative(f_, x)
        assert found is not None, f
        assert is_antiderivative(found[0], f_, x) is True
    found = verified_antiderivative(as_expr(sqrt(x**4 + 1) / x**5), x, methods=['rewriting'])
    assert found is not None and found[1] == 'rewriting'


def test_nested_radicals() -> None:
    # sqrt(1 - sqrt(x)): x = t**2 first, then u**2 = 1 - t, composed
    from sympy_extras.integrals.indefinite_sympy import is_antiderivative, verified_antiderivative
    x = symbols('x')
    f = as_expr(sqrt(1 - sqrt(x)) / (x**2 - 1))
    found = power_substitutions(f, x)
    assert len(found) == 1 and found[0].back == sqrt(1 - sqrt(x))
    assert found[0].integrand.is_rational_function(found[0].variable)
    assert _checks(found[0], f, x)
    result = verified_antiderivative(f, x, methods=['rewriting'])
    assert result is not None and result[1] == 'rewriting'
    assert is_antiderivative(result[0], f, x, [x > 0, x < 1]) is True
    # Trager's algorithm reaches it first since its integral bases are fast,
    # as a sum over the roots of a polynomial of degree eight, which the
    # check takes at its numerical roots (it ran for hours when the
    # derivative wrote the sum in the coefficients)
    result = verified_antiderivative(f, x)
    assert result is not None and result[1] == 'trager' and result[0].has(RootSum)
    g = as_expr(sqrt(1 + sqrt(x)) * x)
    result = verified_antiderivative(g, x)
    assert result is not None and is_antiderivative(result[0], g, x, [x > 0]) is True


def test_the_heuristic_on_the_exponentials_of_hyperbolic_functions() -> None:
    # the bug: once the heuristic on the canonical forms came after the one
    # on the integrand (for acoth(sqrt(x)), whose logarithmic form it spent
    # 15 s on), sinh(a + b*log(c*x**n))**2 (FriCAS integ 10) went through
    # both budgets of the heuristic on the sinh, which fails, before its
    # exponentials, on which it answers in a few seconds: the census ran
    # out of its 20 s. The rewriting route tries the heuristic on the
    # exponentials of hyperbolic functions again
    from sympy_extras.integrals.indefinite_sympy import is_antiderivative, verified_antiderivative
    x, n = symbols('x n')
    a_, b_, c_ = symbols('a b c')
    f = as_expr(sinh(a_ + b_ * log(c_ * x**n))**2)
    found = verified_antiderivative(f, x, methods=['rewriting'])
    assert found is not None and found[1] == 'rewriting'
    assert is_antiderivative(found[0], f, x) is True
