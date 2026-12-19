"""Tests of the native port of SymPy's ``solveset``
(sympy_extras.solvers.solveset): the expected sets are SymPy's (SymPy 1.14)
or hand computations, the elements checked by substitution."""
from __future__ import annotations

from sympy_extras.core import Basic, Eq, Expr, I, Ne, Rational, Symbol, as_expr, oo, pi, sqrt
from sympy_extras.functions import cos, exp, log, sin, sinh, tan, zeta
from sympy_extras.sets import Complexes, ConditionSet, EmptySet, FiniteSet, ImageSet, Interval, Reals
from sympy_extras.sets.sets import Union, interval
from sympy_extras.solvers.solveset import real_polynomial_solutions, solveset

x, a, n = Symbol('x'), Symbol('a'), Symbol('n')


def test_real_polynomials_with_irrational_coefficients() -> None:
    found = solveset(Eq(x**2*(sqrt(2) - 1)**2 - 1, 0), x, Reals)
    assert isinstance(found, FiniteSet) and len(found.elements) == 2
    for r in found.elements:
        assert abs(complex((r**2*(sqrt(2) - 1)**2 - 1).evalf(30))) < 1e-25
    # the biquadratic of SymPy's {-sqrt(2*sqrt(2) + 3), sqrt(2*sqrt(2) + 3)}
    quartic = 8*x**4 + x**2*(-48 - 32*sqrt(2)) + 96*sqrt(2) + 136
    found = solveset(Eq(quartic, 0), x, Reals)
    assert isinstance(found, FiniteSet) and len(found.elements) == 2
    for r in found.elements:
        assert abs(complex(quartic.subs(x, r).evalf(30))) < 1e-20
    assert solveset(Eq(2*x - I, 0), x, Reals) == EmptySet
    assert real_polynomial_solutions(x**3 - pi, x, '==') == FiniteSet(pi**Rational(1, 3))


def test_real_inequalities() -> None:
    r = sqrt(sqrt(2) + 2)
    assert solveset(x**2 - 2 > sqrt(2), x, Reals) == Union(interval(-oo, -r, True, True), interval(r, oo, True, True))
    assert real_polynomial_solutions(x**2 - sqrt(2), x, '<') == interval(-2**Rational(1, 4), 2**Rational(1, 4), True, True)
    # a parametric even binomial: SymPy's Interval.open(-exp(a/2), exp(a/2))
    b = Symbol('b', real=True)
    found = solveset(exp(b) > x**2, x, Reals)
    assert isinstance(found, Interval) and found.left_open and found.right_open


def test_negative_powers_of_a_root_exclude_the_zero_of_the_radicand() -> None:
    # sympy/sympy#31275, V252: [0, 1) and [0, oo) before, the cleared relation holding at x = 0 where
    # 1/sqrt(x) and 1/x**(1/3) are not defined (through solveset; solve_transcendental has its own test)
    assert solveset(1/sqrt(x) > 1, x, Reals) == interval(0, 1, True, True)
    assert solveset(sqrt(x) + 1/x**Rational(1, 3) > 1, x, Reals) == interval(0, oo, True, True)
    # a root which is not in a denominator keeps its endpoint
    assert solveset(sqrt(x) < 1, x, Reals) == interval(0, 1, False, True)


def test_unsolved_relations_are_condition_sets() -> None:
    assert isinstance(solveset(Eq(x, cos(x)), x, Reals), ConditionSet)
    assert isinstance(solveset(x**2/4 - cos(x) >= 0, x, Reals), ConditionSet)
    assert isinstance(solveset(Ne(x*exp(x), 1), x, Reals), ConditionSet)
    assert isinstance(solveset(Eq(zeta(x), 0), x, Reals), ConditionSet)


def test_complex_equations() -> None:
    assert solveset(Eq(2*x - I, 0), x, Complexes) == FiniteSet(I/2)
    assert str(solveset(Eq(sinh(x), I), x, Complexes)) == 'ImageSet(Lambda(_n, 2*_n*I*pi + I*pi/2), Integers)'
    # (the generic solutions; at a = 0 every number is one, a case of its own without generic=True)
    found = solveset(Eq(sin(a*x), 0), x, Complexes, generic=True)
    assert isinstance(found, Union) and all(isinstance(s, ImageSet) for s in found.sets)
    # a radical equation without solution (SymPy: EmptySet)
    c = Symbol('c')
    assert solveset(Eq(sqrt(2)*sqrt(c) - sqrt(2*c*x**2 - 2*c*x)/(x - 1), 0), x, Complexes) == EmptySet
    # the roots of a numerical quartic are written a + b*I: Ferrari's
    # formulas put a square root on its branch cut, where evalf picked the
    # conjugate (the bug: a "root" with residual 1.87 after the conversion)
    found = solveset(Eq(x**4 + x + 1, 0), x, Complexes)
    assert isinstance(found, FiniteSet) and len(found.elements) == 4
    for r in found.elements:
        assert abs(complex((r**4 + r + 1).evalf(40))) < 1e-25


def test_periodic_and_logarithmic_real_equations() -> None:
    found = solveset(Eq(sin(pi/n), 0), n, Reals)
    assert str(found) == 'Union(ImageSet(Lambda(_n, 1/(2*_n)), Integers), ImageSet(Lambda(_n, 1/(2*_n + 1)), Integers))'
    # SymPy's solveset gave {-1, 2}: -1 is not a solution over the reals
    assert solveset(Eq(log(x) + log(x - 1), log(2)), x, Reals) == FiniteSet(2)
    assert isinstance(solveset(Eq(cos(x/2), 0), x, Reals), Union)
    assert solveset(Eq(tan(x), 1), x, Reals) != EmptySet


def test_branches_of_lambert_function_over_the_complex_numbers() -> None:
    # (a*x + b)*exp(c*x + d) + e = 0 was a ConditionSet over the complex numbers: the solutions are
    # (W_n(z) - c*b/a)/c for the branches of Lambert's function (found with sympy/sympy#31275 V276)
    import mpmath
    y = Symbol('y')
    equations = [4*x*exp(2*x) + 4*exp(2*x) + 1, x*exp(x) - 1, (3*x - 2)*exp(1 - x/2) + 5,
                 x*exp(x + y) + 2*exp(x) - y, x*exp(x) - a]
    for f in equations:
        solved = solveset(Eq(f, 0), x, Complexes)
        # (where the constant term vanishes the root of the linear factor is the solution: the family is
        # under Ne(constant, 0), the root under Eq(constant, 0))
        found = solved.subs({y: 2, a: 3}) if f.has(a) or f.has(y) else solved
        assert isinstance(found, ImageSet), f
        index = found.variables[0]
        image = as_expr(found.image)
        assert image.has(index)
        for k in range(-3, 4):
            value = image.subs(index, k).subs(y, 2).subs(a, 3)
            assert abs(complex(f.subs(x, value).subs(y, 2).subs(a, 3).evalf(30))) < 1e-20, (f, k)
    # the branches of x*exp(x) = 1 against mpmath's
    found = solveset(Eq(x*exp(x) - 1, 0), x, Complexes)
    assert isinstance(found, ImageSet)
    for k in (-2, -1, 0, 1, 2):
        branch = as_expr(found.image).subs(found.variables[0], k)
        assert abs(complex(branch.evalf(20)) - complex(mpmath.lambertw(1, k))) < 1e-12
    # not of this form: unsolved as before
    assert isinstance(solveset(Eq(x**2*exp(x) - 1, 0), x, Complexes), ConditionSet)
    assert isinstance(solveset(Eq(x*exp(x) + x - 1, 0), x, Complexes), ConditionSet)
    # over the reals the real branches, as before
    assert solveset(Eq(4*x*exp(2*x) + 4*exp(2*x) + 1, 0), x, Reals) == EmptySet


def test_parametric_roots_at_a_pole_are_conditional() -> None:
    # {b/2 - sqrt(4*a + b**2 - 4*b)/2, b/2 + sqrt(4*a + b**2 - 4*b)/2} before, without SymPy's
    # Complement with {1}: at a = 1, b = 2 both roots are 1, the pole of (x**2 - 1)/(x - 1) = x + 1
    b = Symbol('b')
    found = solveset(Eq((x**2 - a)/(x - 1) - b, 0), x, Complexes)
    assert found.subs({a: 1, b: 2}) == EmptySet
    assert found.subs({a: 1, b: 0}) == FiniteSet(-1)
    at = found.subs({a: 2, b: 3})
    assert isinstance(at, FiniteSet) and len(at.elements) == 2
    for r in at.elements:
        assert abs(complex((r**2 - 3*r + 1).evalf(30))) < 1e-25
    # {a} for (x - a)/(x - b) = 0 held at a = b too
    assert solveset(Eq((x - a)/(x - b), 0), x, Complexes).subs(b, a) == EmptySet
    # a root where the denominator is a number over something is never a pole: no condition
    # (it was {a + 1/b} at b = 0 too, where there is no solution)
    assert solveset(Eq(1/(x - a) - b, 0), x, Complexes) == ConditionSet(x, Ne(b, 0), FiniteSet(a + 1/b))
    assert solveset(Eq(1/(x - a) - b, 0), x, Complexes, generic=True) == FiniteSet(a + 1/b)


def test_real_logarithms_need_positive_arguments() -> None:
    # {4*(1 + 4*exp(3/2) + 3*exp(3))/(1 - 9*exp(3))} before, about -1.76: there both arguments are
    # negative, the complex logarithms differ by a real number but the real ones are not defined
    assert solveset(Eq(log(3*x + 4) - log(x - 4) + Rational(3, 2), 0), x, Reals) == EmptySet
    found = solveset(Eq(log(x + 4) - log(x - 4) - 1, 0), x, Reals)
    assert isinstance(found, FiniteSet) and len(found.elements) == 1
    r = found.elements[0]
    assert complex((r - 4).evalf(20)).real > 0
    assert abs(complex((log(r + 4) - log(r - 4) - 1).evalf(30))) < 1e-25


def test_poles_which_together_cancels_are_not_solutions() -> None:
    # {0} before over the reals and the complex numbers: together(1 + (x**2 - x)/x) is x, and the
    # pole x = 0 of (x**2 - x)/x was taken for a root
    f = 1 + (x**2 - x)/x
    assert solveset(Eq(f, 0), x, Reals) == EmptySet
    assert solveset(Eq(f, 0), x, Complexes) == EmptySet
    # Interval(0, oo) before: f >= 0 does not hold at x = 0
    assert solveset(f >= 0, x, Reals) == interval(0, oo, True, True)
    # {0, -1/2 - I/2, -1/2 + I/2} before over the complex numbers, {0} over the reals
    g = 3 + (4*x**4 + 4*x**3 - 4*x**2 - 3*x)/(2*x**2 + x)
    assert solveset(Eq(g, 0), x, Reals) == EmptySet
    assert solveset(Eq(g, 0), x, Complexes) == FiniteSet(Rational(-1, 2) - I/2, Rational(-1, 2) + I/2)


def _members(s: Basic, count: int) -> list[Basic]:
    """The elements of a union of finite sets and images of the integers,
    the images at -count..count."""
    if isinstance(s, FiniteSet):
        return list(s.elements)
    if isinstance(s, Union):
        found: list[Basic] = []
        for part in s.sets:
            found.extend(_members(part, count))
        return found
    assert isinstance(s, ImageSet)
    (k,) = s.variables
    return [s.image.subs(k, m) for m in range(-count, count + 1)]


def _check_roots(f: Expr, s: Basic, number: int) -> None:
    """Every listed member is a root of f, and there are number of them for
    each value of the integer (the branches)."""
    found = _members(s, 3)
    assert len(found) == 7*number if not isinstance(s, FiniteSet) else number
    for r in found:
        value = as_expr(f.subs(x, as_expr(r))).evalf(30)
        assert abs(complex(value)) < 1e-20


def test_exponential_equations_over_the_complex_numbers() -> None:
    # ConditionSet(x, Eq(2**x - 5, 0), Complexes) before: 2**x = exp(x*log(2))
    found = solveset(Eq(2**x - 5, 0), x, Complexes)
    _check_roots(2**x - 5, found, 1)
    # ConditionSet before: a quadratic in exp(x), roots -1 + sqrt(5) and -1 - sqrt(5)
    f = exp(2*x) + 2*exp(x) - 4
    _check_roots(f, solveset(Eq(f, 0), x, Complexes), 2)
    g = 4**x - 2**x - 1
    _check_roots(g, solveset(Eq(g, 0), x, Complexes), 2)
    h = exp(x/2) + exp(x) - 2
    _check_roots(h, solveset(Eq(h, 0), x, Complexes), 2)
    # exp(x + I) and exp(2*x + 2*I) are one variable and its square
    k = exp(2*x + 2*I) - 3*exp(x + I) + 2
    _check_roots(k, solveset(Eq(k, 0), x, Complexes), 2)
    # exp(x) = a has no solution at a = 0, where log(a) + 2*I*pi*n was given
    found = solveset(Eq(exp(x), a), x, Complexes)
    assert isinstance(found, ConditionSet) and found.condition == Ne(a, 0)
    assert found.subs(a, 0) == EmptySet
    _check_roots(exp(x) - 3, found.subs(a, 3), 1)
    assert solveset(Eq(exp(x), 0), x, Complexes) == EmptySet


def test_logarithmic_equations_over_the_complex_numbers() -> None:
    # ConditionSet(x, Eq(log(x), a), Complexes) before: exp(a) where -pi < im(a) <= pi
    found = solveset(Eq(log(x), a), x, Complexes)
    assert isinstance(found, ConditionSet)
    assert found.subs(a, 2) == FiniteSet(exp(2))
    assert found.subs(a, I*pi) == FiniteSet(-1)
    assert found.subs(a, -I*pi) == EmptySet
    assert found.subs(a, 4*I) == EmptySet
    assert solveset(Eq(log(2*x + 1), 3), x, Complexes) == FiniteSet(exp(3)/2 - Rational(1, 2))
    assert solveset(Eq(log(x), -I*pi), x, Complexes) == EmptySet
    real = Symbol('r', real=True)
    assert solveset(Eq(log(x), real), x, Complexes) == FiniteSet(exp(real))


def test_lambert_equation_with_a_negative_exponent() -> None:
    # ConditionSet before: x*exp(-x) - 6 was brought together as (x - 6*exp(x))/exp(x), and the
    # denominator exp(x), which does not vanish, stopped the branches of Lambert's function
    f = x*exp(-x) - 6
    found = solveset(Eq(f, 0), x, Complexes)
    assert isinstance(found, ImageSet)
    _check_roots(f, found, 1)
    # LambertW(0, n) for x*exp(x) = a at a = 0 before, -oo for n != 0: there the root of x is the solution
    found = solveset(Eq(x*exp(x), a), x, Complexes)
    assert found.subs(a, 0) == FiniteSet(0)
    _check_roots(x*exp(x) - 2, found.subs(a, 2), 1)


def _numeric_members(s: Basic) -> list[complex]:
    """The elements of a finite set (or of a union of finite sets) as
    complex numbers."""
    from sympy_extras._numeric import reliable_complex
    if s == EmptySet:
        return []
    if isinstance(s, Union):
        return [z for part in s.args for z in _numeric_members(part)]
    assert isinstance(s, FiniteSet), s
    found: list[complex] = []
    for e in s.elements:
        z = reliable_complex(as_expr(e), 30)
        assert z is not None, (s, e)
        found.append(z)
    return found


def _at(s: Basic, p: Symbol, v: Expr) -> Basic:
    replaced = s._xreplace_evaluated({p: v})
    assert isinstance(replaced, Basic)
    return replaced


def test_polynomials_whose_leading_coefficient_vanishes() -> None:
    # the bug: the roots of a*x**2 + x - 1 were (-1 +- sqrt(4*a + 1))/(2*a),
    # EmptySet over the reals and {nan} over the complex numbers at a = 0,
    # where the equation is x - 1 = 0: the case of the vanishing leading
    # coefficient is now one of its own
    r = Symbol('r', real=True)
    for domain in (Reals, Complexes):
        found = solveset(Eq(r*x**2 + x - 1, 0), x, domain)
        assert _numeric_members(_at(found, r, Rational(0))) == [1.0]
        assert sorted(z.real for z in _numeric_members(_at(found, r, Rational(2)))) == [-1.0, 0.5]
        # the degree drops by two, and at a = 1/2 by one
        found = solveset(Eq((2*r - 1)*x**3 + r*x**2 + x + 3, 0), x, domain)
        members = _numeric_members(_at(found, r, Rational(1, 2)))
        assert all(abs(z**2/2 + z + 3) < 1e-12 for z in members) and len(members) == (2 if domain == Complexes else 0)
    # with a parameter which is never zero, as before
    assert solveset(Eq(Symbol('p', positive=True)*x - 1, 0), x, Reals) == FiniteSet(1/Symbol('p', positive=True))


def test_cardano_formula_at_its_degenerate_values() -> None:
    # the bug: the roots of (1 - a)*x**3 + 3*x**2 + 3*x - a - 1 by Cardano's
    # formula were nan at a = 0 (its cube root vanishes where the depressed
    # cubic has no linear term), and the real root 2**(1/3) - 1 was missing
    # over the reals; the value is a case of its own
    r = Symbol('r', real=True)
    e = (1 - r)*x**3 + 3*x**2 + 3*x - r - 1
    for domain in (Reals, Complexes):
        found = solveset(Eq(e, 0), x, domain)
        members = _numeric_members(_at(found, r, Rational(0)))
        assert len(members) == (1 if domain == Reals else 3)
        for z in members:
            assert abs(-z**3 - 3*z**2 - 3*z + 1) < 1e-12
        assert any(abs(z - (2**(1/3) - 1)) < 1e-12 for z in members)


def test_radical_equation_which_holds_on_an_interval_at_a_parameter_value() -> None:
    # the bug: sqrt(x**2 + a) - x = 0 had no solution (the elimination of the
    # root left a, free of x, which was taken for a nonzero constant), and at
    # a = 0 every x >= 0 is one: the equation is left unsolved
    r = Symbol('r', real=True)
    for domain in (Reals, Complexes):
        found = solveset(Eq(sqrt(x**2 + r) - x, 0), x, domain)
        assert isinstance(found, ConditionSet), found
    assert solveset(Eq(sqrt(x**2 + 1) - x, 0), x, Reals) == EmptySet


def test_periodic_equations_whose_slope_vanishes() -> None:
    # the bug: sin(a*x) = 1/2 had the images (12*n*pi + pi)/(6*a), zoo at
    # a = 0, where there is no solution, and sin(a*x) = 0 holds for every x
    # there; exp(a*x) = 2 over the complex numbers had (2*n*I*pi + log(2))/a
    r = Symbol('r', real=True)
    for domain in (Reals, Complexes):
        assert _at(solveset(Eq(sin(r*x), Rational(1, 2)), x, domain), r, Rational(0)) == EmptySet
        assert _at(solveset(Eq(sin(r*x), 0), x, domain), r, Rational(0)) == domain
        found = _at(solveset(Eq(sin(r*x), Rational(1, 2)), x, domain), r, Rational(2))
        assert isinstance(found, Union) and all(isinstance(s, ImageSet) for s in found.args)
    assert _at(solveset(Eq(exp(r*x), 2), x, Complexes), r, Rational(0)) == EmptySet
    # (r - 1)*x + 2 is never constant where sin(2) = 0 fails: no case
    found = solveset(Eq(sin((r - 1)*x + 2), 0), x, Complexes)
    assert _at(found, r, Rational(1)) == EmptySet

