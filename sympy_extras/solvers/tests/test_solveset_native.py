"""Tests of the native port of SymPy's ``solveset``
(sympy_extras.solvers.solveset): the expected sets are SymPy's (SymPy 1.14)
or hand computations, the elements checked by substitution."""
from __future__ import annotations

from sympy_extras.core import Basic, Eq, Expr, I, Ne, Rational, Symbol, as_expr, oo, pi, sqrt
from sympy_extras.functions import cos, exp, log, sin, sinh, tan, zeta
from sympy_extras.sets import Complexes, ConditionSet, EmptySet, FiniteSet, ImageSet, Interval, Naturals0, Reals
from sympy_extras.sets.sets import Union, complement, interval
from sympy_extras.core.evalf import numeric_value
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
    assert isinstance(solveset(Eq(zeta(x), 0), x, Reals), ConditionSet)


def _ends(found: Basic) -> list[float]:
    assert isinstance(found, Union)
    values: list[float] = []
    for part in found.args:
        assert isinstance(part, Interval)
        for end in (part.start, part.end):
            if end not in (oo, -oo):
                value = numeric_value(end, 100)
                assert value is not None
                values.append(float(value.real))
    return values


def test_relations_solved_by_the_inequality_solver() -> None:
    # these stayed ConditionSets until the gaps-round hook sent the relations
    # left by solveset's direct methods to inequality_set: x**2/4 = cos(x) at
    # x = +-1.2015382993 (x**2/4 >= 1 > cos(x) beyond 2, x/2 + sin(x) > 0 on
    # (0, 2)), x*exp(x) = 1 at W(1) = 0.5671432904
    ends = _ends(solveset(x**2/4 - cos(x) >= 0, x, Reals))
    assert [round(v, 9) for v in ends] == [-1.201538299, 1.201538299]
    ends = _ends(solveset(Ne(x*exp(x), 1), x, Reals))
    assert [round(v, 9) for v in ends] == [0.56714329, 0.56714329]


def test_complex_equations() -> None:
    assert solveset(Eq(2*x - I, 0), x, Complexes) == FiniteSet(I/2)
    assert str(solveset(Eq(sinh(x), I), x, Complexes)) == 'ImageSet(Lambda(_n, 2*_n*I*pi + I*pi/2), Integers)'
    # (the generic solutions; at a = 0 every number is one, a case of its own without generic=True)
    found = solveset(Eq(sin(a*x), 0), x, Complexes, generic=True)
    # (one family pi*n/a since the noon round, task ST: the union joins the residues 2*pi*n/a and (2*pi*n + pi)/a)
    assert str(found) == 'ImageSet(Lambda(_n, _n*pi/a), Integers)'
    # a radical equation without solution for c != 0 (SymPy: EmptySet); at c = 0 every x but the pole 1 is one,
    # which the EmptySet left out (batch 40, task B40S: the eliminant is free of x)
    c = Symbol('c')
    assert solveset(Eq(sqrt(2)*sqrt(c) - sqrt(2*c*x**2 - 2*c*x)/(x - 1), 0), x, Complexes) == \
        ConditionSet(x, Eq(c, 0), complement(Complexes, FiniteSet(1)))
    # the roots of a numerical quartic are written a + b*I: Ferrari's
    # formulas put a square root on its branch cut, where evalf picked the
    # conjugate (the bug: a "root" with residual 1.87 after the conversion)
    found = solveset(Eq(x**4 + x + 1, 0), x, Complexes)
    assert isinstance(found, FiniteSet) and len(found.elements) == 4
    for r in found.elements:
        assert abs(complex((r**4 + r + 1).evalf(40))) < 1e-25


def test_periodic_and_logarithmic_real_equations() -> None:
    found = solveset(Eq(sin(pi/n), 0), n, Reals)
    # (the image 1/(2*n) was over all the integers: zoo, no solution, at n = 0)
    assert str(found) == ('Union(ImageSet(Lambda(_n, 1/(2*_n)), Complement(Integers, {0})), '
                          'ImageSet(Lambda(_n, 1/(2*_n + 1)), Integers))')
    # SymPy's solveset gave {-1, 2}: -1 is not a solution over the reals
    assert solveset(Eq(log(x) + log(x - 1), log(2)), x, Reals) == FiniteSet(2)
    # (pi + 4*pi*k and 3*pi + 4*pi*k as the one family pi + 2*pi*k since the solvers round)
    found = solveset(Eq(cos(x/2), 0), x, Reals)
    parts = found.sets if isinstance(found, Union) else (found,)
    assert all(isinstance(part, ImageSet) for part in parts)
    from sympy_extras.core.numbers import Integer
    members = {float((as_expr(part.image).subs(part.variables[0], Integer(m))/pi).evalf(20))
               for part in parts if isinstance(part, ImageSet) for m in range(-3, 4)}
    assert {-3.0, -1.0, 1.0, 3.0} <= members and not members & {-2.0, 0.0, 2.0}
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


def test_cardano_and_ferrari_formulas_at_their_degenerate_values() -> None:
    # the bug: the roots of x**3 + (2 - a - b)*x + 5 - 3*a + 2*b were nan at a = 4, b = -2 (two parameters:
    # only one was looked into), where the equation is x**3 - 11 = 0, those of x**4 + 2*a*x - 3 by Ferrari's
    # formula at a = 0 and those of x**4 + (2*a + 5*b - 1)*x - 1 where 2*a + 5*b = 1; the generic solutions
    # (generic=True, those of solve without cases) too
    import mpmath
    from sympy_extras.core import Integer
    u, v = Symbol('u', real=True), Symbol('v', real=True)
    # (and at a point of a case which leaves a parameter, where the equation solved again had the
    # coefficient of its depressed cubic zero but not written 0, nan again: x**3 - (3*a + 1)*x**2 - (3*b +
    # 3)*x - 1 at a = -7, b = -409/9; and (x - a - 1)**3 = 2 was nan for every real a, SymPy's too)
    from sympy_extras.core import expand
    examples: list[tuple[Expr, dict[Basic, Basic]]] = [
        (x**3 + (2 - u - v)*x + 5 - 3*u + 2*v, {u: Integer(4), v: Integer(-2)}),
        (x**4 + 2*u*x - 3, {u: Integer(0)}),
        (x**4 + (2*u + 5*v - 1)*x - 1, {u: Integer(3), v: Integer(-1)}),
        (x**3 - (3*u + 1)*x**2 - (3*v + 3)*x - 1, {u: Integer(-7), v: Rational(-409, 9)}),
        (expand((x - u - 1)**3 - 2), {u: Integer(2)})]
    for f, point in examples:
        at_point = as_expr(f._xreplace_evaluated(point))
        coefficients = [float(at_point.coeff(x, k)) for k in range(4, -1, -1)]
        while coefficients and coefficients[0] == 0:
            coefficients.pop(0)
        wanted = [complex(z) for z in mpmath.polyroots(coefficients, maxsteps=200, extraprec=200)]
        for domain in (Complexes, Reals):
            expected = sorted((z for z in wanted if domain == Complexes or abs(z.imag) < 1e-12),
                              key=lambda z: (round(z.real, 9), round(z.imag, 9)))
            for generic in (False, True):
                found = solveset(Eq(f, 0), x, domain, generic=generic)
                replaced = found._xreplace_evaluated(point)
                assert isinstance(replaced, Basic)
                members = sorted(_numeric_members(replaced), key=lambda z: (round(z.real, 9), round(z.imag, 9)))
                assert len(members) == len(expected), (f, domain, generic, replaced)
                assert all(abs(p - q) < 1e-9 for p, q in zip(members, expected)), (f, domain, members, expected)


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



def _image_members(s: Basic, count: int) -> list[Expr]:
    """The elements of a union of finite sets and images of integers (one
    or more variables, each over the integers or the integers but some),
    every variable at -count..count in its base."""
    from itertools import product
    from sympy_extras.core.logic import true
    from sympy_extras.core.numbers import Integer
    if s == EmptySet:
        return []
    if isinstance(s, FiniteSet):
        return list(s.elements)
    if isinstance(s, Union):
        return [e for part in s.sets for e in _image_members(part, count)]
    assert isinstance(s, ImageSet), s
    ranges = [[Integer(m) for m in range(-count, count + 1) if base.contains(Integer(m)) is true]
              for base in s.base_sets]
    found: list[Expr] = []
    for values in product(*ranges):
        found.append(as_expr(s.image._xreplace_evaluated(dict(zip(s.variables, values)))))
    return found


def _residual(f: Expr, r: Expr) -> complex:
    from sympy_extras._numeric import reliable_complex
    z = reliable_complex(as_expr(f.subs(x, r)), 30)
    assert z is not None, (f, r)
    return z


def test_tangent_does_not_take_its_asymptotic_values() -> None:
    # the bug: tan(x) = I gave ImageSet(Lambda(_n, _n*pi + oo*I), Integers)
    # (atan(I) = oo*I), tanh(x) = 1 the images n*I*pi + oo: no solution
    from sympy_extras.functions import tanh
    assert solveset(Eq(tan(x), I), x, Complexes) == EmptySet
    assert solveset(Eq(tan(2*x + 1), -I), x, Complexes) == EmptySet
    assert solveset(Eq(tanh(x), 1), x, Complexes) == EmptySet
    # and tan(x) = a had no case for a = I, -I
    found = solveset(Eq(tan(x), a), x, Complexes)
    assert _at(found, a, I) == EmptySet and _at(found, a, -I) == EmptySet
    for r in _image_members(_at(found, a, Rational(2)), 2):
        assert abs(_residual(tan(x) - 2, r)) < 1e-20
    assert _at(solveset(Eq(tanh(x), a), x, Complexes), a, -Rational(1)) == EmptySet


def test_factors_divided_by_may_vanish() -> None:
    # the bug: a*exp(x) = 1 had the images log(1/a) + 2*I*pi*n, zoo at a = 0,
    # where there is no solution; a*sin(x) = 1 had asin(1/a) there
    assert _at(solveset(Eq(a*exp(x), 1), x, Complexes), a, Rational(0)) == EmptySet
    assert _at(solveset(Eq(a*sin(x), 1), x, Complexes), a, Rational(0)) == EmptySet
    assert _at(solveset(Eq(a*log(x), 1), x, Complexes), a, Rational(0)) == EmptySet
    # a*(exp(x) + 1) = 0 holds for every x at a = 0
    assert _at(solveset(Eq(a*(exp(x) + 1), 0), x, Complexes), a, Rational(0)) == Complexes
    for r in _image_members(_at(solveset(Eq(a*exp(x), 1), x, Complexes), a, Rational(3)), 2):
        assert abs(_residual(3*exp(x) - 1, r)) < 1e-20


def test_lambert_equation_whose_divisors_vanish() -> None:
    # the bug: x*exp(a*x) = 1 gave LambertW(a, n)/a, not a number at a = 0,
    # where the equation is x = 1
    found = solveset(Eq(x*exp(a*x), 1), x, Complexes)
    assert _at(found, a, Rational(0)) == FiniteSet(1)
    for r in _image_members(_at(found, a, Rational(2)), 2):
        assert abs(_residual(x*exp(2*x) - 1, r)) < 1e-20
    # at a = 1, (a - 1)*x*exp(x) + a = 0 is 1 = 0
    assert _at(solveset(Eq((a - 1)*x*exp(x) + a, 0), x, Complexes), a, Rational(1)) == EmptySet


def test_inner_equations_of_periodic_functions_have_all_their_solutions() -> None:
    import cmath
    from sympy_extras.functions import LambertW
    # the bug: exp(exp(x)) = 1 had the images log(2*I*pi*n) only, without the
    # other logarithms log(2*I*pi*n) + 2*I*pi*k, and log(0) at n = 0
    cases = [(exp(exp(x)) - 1, log(2*pi*I) + 2*pi*I),
             (sin(exp(x)), log(-pi) - 2*pi*I),
             (exp(sin(x)) - 1, 2*pi + I*log(2*pi + sqrt(4*pi**2 + 1))),
             (tan(exp(x)) - 1, log(pi/4) + 4*pi*I),
             # sin(x*exp(x)) = 0 had the principal branch of Lambert's function only
             (sin(x*exp(x)), LambertW(pi, -1))]
    for f, solution in cases:
        assert abs(_residual(f, solution)) < 1e-20
        found = solveset(Eq(f, 0), x, Complexes)
        members = _image_members(found, 2)
        for r in members:
            assert abs(_residual(f, r)) < 1e-20, (f, r)
        z = complex(as_expr(solution).evalf(30))
        assert any(cmath.isclose(complex(r.evalf(30)), z, abs_tol=1e-12) for r in members), (f, found)


def test_images_with_a_pole_at_an_integer_omit_it() -> None:
    # the bug: sin(1/x) = 0 had the image 1/(2*pi*n), zoo at n = 0; exp(1/x) = 1
    # and sinh(1/x) = 0 the same
    for f in (sin(1/x), exp(1/x) - 1, sinh(1/x), sin(x**-2)):
        for domain in (Complexes, Reals):
            found = solveset(Eq(f, 0), x, domain)
            if isinstance(found, ConditionSet):
                continue
            for r in _image_members(found, 3):
                assert r.is_finite is not False and abs(_residual(f, r)) < 1e-20, (f, found, r)


def test_real_solutions_of_periodic_functions_of_nonlinear_arguments_are_real() -> None:
    # the bug: sin(exp(x)) = 1/2 over the reals had the images log(2*pi*n + pi/6),
    # not real for n < 0, and sin(x*exp(x)) = 0 those of LambertW(2*pi*n)
    for f in (sin(exp(x)) - Rational(1, 2), sin(x*exp(x)), tan(exp(x)) - 1):
        found = solveset(Eq(f, 0), x, Reals)
        if isinstance(found, ConditionSet):
            continue
        for r in _image_members(found, 3):
            assert r.is_real is True, (f, found, r)


def test_numerator_free_of_the_unknown_may_vanish() -> None:
    # the bug: a/x = 0 over the complex numbers was EmptySet, also at a = 0,
    # where it holds for every x but the pole 0; (a - 1)/(x**2 + 1) = 0 the same
    # at a = 1
    from sympy_extras.sets.sets import complement, finite_set
    assert _at(solveset(Eq(a/x, 0), x, Complexes), a, Rational(0)) == complement(Complexes, FiniteSet(0))
    assert _at(solveset(Eq(a/x, 0), x, Complexes), a, Rational(2)) == EmptySet
    assert _at(solveset(Eq((a - 1)/(x**2 + 1), 0), x, Complexes), a, Rational(1)) == \
        complement(Complexes, finite_set(I, -I))
    assert solveset(Eq(2/x, 0), x, Complexes) == EmptySet
    # sin(a/x) = 0 had the images a/(2*pi*n): {0} at a = 0, where every x but 0 is a solution
    found = solveset(Eq(sin(a/x), 0), x, Complexes)
    assert _at(found, a, Rational(0)) == complement(Complexes, FiniteSet(0))
    for r in _image_members(_at(found, a, Rational(3)), 3):
        assert abs(_residual(sin(3/x), r)) < 1e-20


def test_real_images_with_their_poles_omitted_stay_solved() -> None:
    # the bug (of 5cf510e7): sin(3/n) = 0 over the reals became a ConditionSet,
    # the images 3/(pi*(2*k + 1)) not being seen as real; they are, on every
    # integer of their base, from which the pole k = 0 of 3/(2*k*pi) is left out
    from sympy_extras.core.numbers import Integer
    from sympy_extras.sets.sets import Complement
    for f in (sin(3/n), cos(1/n) - 1, tan(1/n) - 1):
        found = solveset(Eq(f, 0), n, Reals)
        assert not isinstance(found, ConditionSet), (f, found)
        parts = found.sets if isinstance(found, Union) else (found,)
        for part in parts:
            assert isinstance(part, ImageSet)
            (k,) = part.variables
            image = part.image
            assert isinstance(image, Expr)
            for m in range(-4, 5):
                inside = part.base_sets[0].contains(Integer(m))
                value = as_expr(image.subs(k, Integer(m)))
                if value.is_finite is not True:
                    # no point at a pole
                    assert inside is not True and isinstance(part.base_sets[0], Complement), (f, part, m)
                    continue
                assert value.is_real is True
                if inside is True:
                    assert abs(complex(as_expr(f.subs(n, value)).evalf(30))) < 1e-20, (f, value)
    # sin(exp(x)) = 1/2 over the reals: log(2*pi*k + pi/6) is not real for k < 0, the families are over the
    # nonnegative integers (since the solvers round; a ConditionSet before)
    found = solveset(Eq(sin(exp(x)), Rational(1, 2)), x, Reals)
    assert isinstance(found, Union)
    for part in found.sets:
        assert isinstance(part, ImageSet) and part.base_sets[0] == Naturals0
        for m in range(4):
            value = as_expr(as_expr(part.image).subs(part.variables[0], Integer(m)))
            assert value.is_real is True
            assert abs(complex(as_expr(sin(exp(value)) - Rational(1, 2)).evalf(30))) < 1e-20


def test_logarithms_cancelled_by_expansion_keep_their_domain() -> None:
    # sympy/sympy#31254: log(x) - log(2*x) + log(2) expands to 0, but is undefined at x = 0 and not real at
    # x < 0; the whole line (Reals, Complexes) was returned, and {-1} for a nonzero rest
    from sympy_extras.sets.sets import complement
    f = log(x) - log(2*x) + log(2)
    assert solveset(Eq(f, 0), x, Reals) == interval(0, oo, True, True)
    assert solveset(Eq(f, 0), x, Complexes) == complement(Complexes, FiniteSet(0))
    assert solveset(Eq(f, 0), x, Complexes, generic=True) == complement(Complexes, FiniteSet(0))
    # x = -1 solves it over C (log(-2) - log(-1) = log(2)), and x = 0 never does
    g = log(2*x) - log(x) - log(2) + x + 1
    assert solveset(Eq(g, 0), x, Reals) == EmptySet
    assert solveset(Eq(g, 0), x, Complexes) == FiniteSet(-1)
    assert solveset(Eq(g - 1, 0), x, Complexes) == EmptySet
    h = log(x) - log(3*x) + log(3) + x**2 - 1
    assert solveset(Eq(h, 0), x, Reals) == FiniteSet(1)
    assert solveset(Eq(h, 0), x, Complexes) == FiniteSet(-1, 1)
    # the issue's other examples (smichr's table)
    assert solveset(Eq(log(x - 3) + log(x + 3), 0), x, Reals) == FiniteSet(sqrt(10))
    assert solveset(Eq(log(x + 1) - log(2*x - 1), 0), x, Reals) == FiniteSet(2)
