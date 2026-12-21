"""Tests of the native port of SymPy's ``solve`` (sympy_extras.solvers.solvers
and sympy_extras.solvers.bivariate): every solution is checked by
substitution, and the expected sets are those of SymPy's ``solve`` (SymPy
1.14) or hand computations."""
from __future__ import annotations

from sympy_extras.core import Dummy, Eq, Function, I, Integer, Rational, Symbol, and_, eq, nan, or_, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue
from sympy_extras.functions import Piecewise, arg, asin, atan, cos, exp, im, log, sin
from sympy_extras.functions.elementary.exponential import LambertW
from sympy_extras.functions.elementary.piecewise import ExprCondPair
from sympy_extras.solvers.bivariate import solve_lambert
from sympy_extras.solvers.solvers import checksol, invert, solve_equation, solve_system, zero_truth

x, y, a, b, C1, C2 = Symbol('x'), Symbol('y'), Symbol('a'), Symbol('b'), Symbol('C1'), Symbol('C2')


def _residual_is_small(e: Expr, v: Symbol, value: Expr, values: dict[Symbol, Expr]) -> bool:
    residual = e.subs(v, value).subs(values)
    assert isinstance(residual, Expr)
    return abs(complex(residual.evalf(30))) < 1e-20


def _checked(e: Expr, v: Symbol, expected_count: int) -> list[Expr]:
    found = solve_equation(e, v)
    assert found is not None
    assert len(found) == expected_count, found
    values: dict[Symbol, Expr] = {s: Rational(7 + 2*k, 5) for k, s in enumerate(sorted(e.free_symbols - {v},
                                                                                      key=lambda s: s.name))}
    for value in found:
        assert _residual_is_small(e, v, value, values), (e, value)
    return found


def test_polynomials() -> None:
    assert solve_equation(x**2 - a, x) == [-sqrt(a), sqrt(a)]
    _checked(x**3 - 1, x, 3)
    _checked(x**3 - x**3*sin(a) + 2, x, 3)       # coefficients outside the domains of Poly
    _checked(x**4 - (4 + 2*sqrt(2))*x**2 + 1, x, 4)
    assert solve_equation(x - x + 1, x) == []
    assert solve_equation(1/x, x) == []


def test_rational_functions_drop_the_poles() -> None:
    # SymPy's solve: -_v*y**3/(_v*y + 1) for -p/(p*y + y**3) - v
    p, v = Symbol('p'), Symbol('v')
    assert solve_equation(-p/(p*y + y**3) - v, p) == [-v*y**3/(v*y + 1)]
    assert solve_equation((x**2 - 1)/(x - 1), x) == [-1]


def test_generators() -> None:
    # (exp(C1*x + C2) solves log(y) = C1*x + C2 where -pi < im(C1*x + C2) <= pi, sympy/sympy#31275 V261,
    # conditional roots: a case for complex symbols, the root for real ones and for the candidates of
    # cases=False, which the solvers of differential equations ask for)
    assert solve_equation(log(y) - C1*x - C2, y, cases=False) == [exp(C1*x + C2)]
    real = {s: Symbol(s.name, real=True) for s in (C1, x, C2)}
    assert solve_equation((log(y) - C1*x - C2).subs(real), y) == [exp(C1*x + C2).subs(real)]
    strip = and_(-pi < im(C1*x + C2), im(C1*x + C2) <= pi)
    assert solve_equation(log(y) - C1*x - C2, y) == [Piecewise((exp(C1*x + C2), strip), (nan, True))]
    assert solve_equation(exp(2*x) - 3*exp(x) + 2, x) == [0, log(2)]
    _checked(x**Rational(2, 3) - 4, x, 1)
    # the arctangent inverted: SymPy's solve of a Riccati solution for y (a root in the range of the
    # arctangent: the case is the root at the values of the check)
    _checked(-C1 + log(x) - 2*sqrt(3)*atan(2*sqrt(3)*x*y/3 + sqrt(3)/3)/3, y, 1)


def test_radicals() -> None:
    assert solve_equation(sqrt(x) + 1, x) == []
    # (a**2/4 is a root where sqrt(a**2) = a only, sympy/sympy#31275 V261: a case, not SymPy's [a**2/4];
    # its condition is written on a, no longer as Eq(-a + sqrt(a**2), 0))
    half_plane = or_(eq(a, 0), and_(-pi/2 < arg(a), arg(a) <= pi/2))
    assert solve_equation(2*sqrt(x) - a, x) == [Piecewise((a**2/4, half_plane), (nan, True))]
    assert solve_equation(2*sqrt(x) - Symbol('p', positive=True), x) == [Symbol('p', positive=True)**2/4]
    # x - sqrt(x**2 - 1) eliminates to a nonzero constant: no solution
    assert solve_equation(x - sqrt(x**2 - 1), x) == []
    # a radical of a rational base (charpit): SymPy's solve gives the three
    # cube roots, which it cannot check; the real one solves the equation
    # for positive values of the symbols
    u = Symbol('u')
    e = 2*u/(3*sqrt(1/(u*a))) - a*y - b - x
    found = solve_equation(e, u)
    assert found is not None and len(found) == 3
    values: dict[Symbol, Expr] = {a: Rational(7, 5), b: Rational(9, 5), x: Rational(11, 5), y: Rational(13, 5)}
    assert any(_residual_is_small(e, u, value, values) for value in found)
    # with the opposite sign the real root is provably extraneous for positive
    # values of the symbols (checksol with positive symbols): the candidates
    # are the two complex ones, as SymPy's
    opposite = -2*u/(3*sqrt(1/(u*a))) - a*y - b - x
    other = solve_equation(opposite, u, cases=False)
    assert other is not None and len(other) == 2
    # (the real root holds for other values of the parameters, at a = -1, b = 2, x = -1, y = 1: it is
    # a case too since the conditional roots of sympy/sympy#31275 V261, where the roots which positive
    # symbols refute are no longer dropped; it is none at the positive values)
    cases = solve_equation(opposite, u)
    assert cases is not None and len(cases) == 3 and all(isinstance(r, Piecewise) for r in cases)
    real_root = cases[0].args[0]
    assert isinstance(real_root, ExprCondPair) and real_root.expr not in other
    assert cases[0].subs(values) == nan
    elsewhere: dict[Symbol, Expr] = {a: Integer(-1), b: Integer(2), x: Integer(-1), y: Integer(1)}
    assert _residual_is_small(opposite, u, real_root.expr, elsewhere)


def test_cardano_candidates_are_checked_at_their_exact_roots() -> None:
    # the root 0.7816... of the eliminated cubic (Cardano's radicals with
    # an imaginary part exactly zero, which reliable values do not decide)
    # was kept although 5*sqrt(x)/3 + 3 + 1/(3*(x - 1)) is 2.947 there
    e = 5*sqrt(x)/3 + 3 + 1/(3*(x - 1))
    found = solve_equation(e, x)
    assert found is not None and len(found) == 1
    assert _residual_is_small(e, x, found[0], {})


def test_the_sine_and_the_cosine_have_two_inverses() -> None:
    # SymPy's multi_inverses: [pi - asin(3/2), asin(3/2)]; only asin(3/2)
    # was returned
    assert solve_equation(sin(x) - Rational(3, 2), x) == [pi - asin(Rational(3, 2)), asin(Rational(3, 2))]
    _checked(cos(2*x) - Rational(1, 3), x, 2)


def test_lambert() -> None:
    assert solve_equation(x*exp(x) - 1, x) == [LambertW(1)]
    found = solve_equation(x - exp(x) + 2, x)
    assert found is not None and len(found) == 2
    for value in found:
        assert abs(complex((value - exp(value) + 2).evalf(30))) < 1e-20
    found_log = solve_lambert(x + log(x) - 2, x)
    assert found_log is not None and abs(complex((found_log[0] + log(found_log[0]) - 2).evalf(30))) < 1e-20
    assert solve_lambert(x**2 - 2, x) is None


def test_an_integral_with_the_unknown_in_its_limits_has_no_solution() -> None:
    # SymPy's solve gives [] for Integral(g(y), (y, f)) - c, and
    # checkodesol then goes on: no inversion is attempted for a node which
    # is not a function (a wrapped SymPy Integral)
    from sympy_extras.solvers.solvers import _by_generator
    f = Dummy('f')
    g = Function('g')
    assert _by_generator(g(f) - 1, f, 0) is None


def test_invert_and_checks() -> None:
    assert invert(2*exp(x + 1) - y, x) == (log(y/2) - 1, x)
    assert checksol(x**2 - 2, x, sqrt(2)) is True
    assert checksol(x**2 - 2, x, Rational(3, 2)) is False
    # with positive symbols the candidate fails (SymPy's checksol posifies)
    assert checksol(x + sqrt(x**2), x, -a) is None
    assert checksol(x + sqrt(x**2), x, a) is False
    assert zero_truth(sqrt(2)**2 - 2) is True and zero_truth(I) is False


def test_systems() -> None:
    assert solve_system([x + y - 2, x - y], [x, y]) == [{x: 1, y: 1}]
    assert solve_system([x*y - 1, x - y], [x, y]) == [{x: -1, y: -1}, {x: 1, y: 1}]
    assert solve_system([x + y - a], [x, y]) == [{x: a - y}]
    assert solve_system([x**2 + 1, x - 1], [x]) == []
    # an inconsistent system of an Abel equation's undetermined
    # coefficients: SymPy's solve gave [] after 3.8 s
    a0, a1, a2 = Symbol('a0'), Symbol('a1'), Symbol('a2')
    system = [-a2**3, -3*a1*a2**2, -3*a0*a2**2 - 3*a1**2*a2, -6*a0*a1*a2 - a1**3, -3*a0**2*a2 - 3*a0*a1**2,
              -3*a0**2*a1 + 2*a2 - 1, -a0**3 + a1]
    assert solve_system(system, [a0, a1, a2]) == []
    # a positive-dimensional system: every family satisfies the equations
    z = Symbol('z')
    families = solve_system([x*z - y, x - y*z], [x, y, z])
    assert families is not None and len(families) == 3
    for family in families:
        for e in (x*z - y, x - y*z):
            assert zero_truth(e.subs(family)) is True


def test_the_cube_roots_keep_sympys_form() -> None:
    # the roots of (k + m)**3 = k**3/(-1)**k came out with the root of unity
    # distributed, -k*w/2 - sqrt(3)*k*I*w/2 - k with w = (k**3/(-1)**k)**(1/3),
    # at which the assumptions took 8.75 s to (not) decide a residual (the
    # README example x*log(sin(x)) over (0, pi/2) then ran out of time);
    # SymPy writes k*(-1/2 - sqrt(3)*I/2)*((-1)**(-k))**(1/3) - k
    k = Symbol('k', integer=True, positive=True)
    m = Symbol('m')
    found = solve_equation((-1)**k/(4*k**3) - 1/(4*(k + m)**3), m)
    assert found is not None and len(found) == 3
    assert str(found[1]) == 'k*(-1/2 - sqrt(3)*I/2)*((-1)**(-k))**(1/3) - k'
    for value in found:
        assert _residual_is_small((-1)**k/(4*k**3) - 1/(4*(k + m)**3), m, value, {k: Rational(3)})


def test_quadratic_roots_with_parameters_are_distributed() -> None:
    # (-k*sqrt(c) - k)/sqrt(c) took the assumptions 3.9 s at the points of a
    # solution set; SymPy's roots_quadratic writes -k - k/sqrt(c)
    from sympy_extras.core import Eq
    from sympy_extras.sets import Complexes
    from sympy_extras.solvers.solveset import solveset
    k = Symbol('k', integer=True, positive=True)
    m = Symbol('m')
    found = solveset(Eq(2/(k + m)**2 - 2*cos(k*pi/2)/k**2, 0), m, Complexes)
    # (under the condition that the leading coefficient is not zero: at an odd k the equation is 2 = 0)
    assert str(found) == 'ConditionSet(m, Ne(cos(pi*k/2), 0), {-k - k/sqrt(cos(pi*k/2)), -k + k/sqrt(cos(pi*k/2))})'


def test_systems_with_float_coefficients_keep_their_solutions() -> None:
    # sympy/sympy#31275 V254: the float roots were substituted into the equations, the rounding error
    # they leave refuted them, and solve_system([y**2 - 2.0, x], [x, y]) was []. A float is the rational
    # number it stores: the exact system is solved and checked, the solutions are written with floats
    import math

    from sympy_extras.core import Float
    from sympy_extras.core.evalf import to_complex
    x, y = Symbol('x'), Symbol('y')

    def values(system: list[Expr]) -> list[tuple[complex, complex]]:
        solutions = solve_system(system, [x, y])
        assert solutions is not None
        assert all(isinstance(s[y], Float) for s in solutions)
        return [(to_complex(s[x]), to_complex(s[y])) for s in solutions]

    circle = [((x - 5)**2/250000 + (y - 5.0/10)**2/250000) - 1, x]
    root = math.sqrt(249975)
    found = values(circle)
    assert len(found) == 2 and all(px == 0 for px, _ in found)
    assert abs(found[0][1] - (0.5 - root)) < 1e-9 and abs(found[1][1] - (0.5 + root)) < 1e-9
    found = values([y**2 - 2.0, x])
    assert len(found) == 2 and all(px == 0 for px, _ in found)
    assert abs(found[0][1] + math.sqrt(2)) < 1e-14 and abs(found[1][1] - math.sqrt(2)) < 1e-14
    # (this one was found before the fix: its roots happened to pass)
    found = values([y**2 - y - 2.5, x])
    assert abs(found[0][1] - (0.5 - math.sqrt(11)/2)) < 1e-14 and abs(found[1][1] - (0.5 + math.sqrt(11)/2)) < 1e-14
    # the precision of the floats of the system is the precision of the solutions
    precise = solve_system([y**2 - Float('2.0', 30), x], [x, y])
    assert precise is not None and len(precise) == 2
    assert str(precise[1][y]).startswith('1.4142135623730950488016887242')
    # an inconsistent system stays without solutions
    assert solve_system([x**2 + 1.0, x - 1], [x]) == []


def test_a_root_under_a_condition_on_the_parameters_is_a_case() -> None:
    # sympy/sympy#31275 V261: solve_equation(4*x*(1 - a*sqrt(x)), x) was [0, a**(-2)], and a**(-2) is a
    # root only where a*sqrt(a**(-2)) = 1 (not at a = -1: 4*(1 + 1) = 8). A root which values of the
    # parameters refute is the case Piecewise((root, Eq(residual, 0)), (nan, True))
    from sympy_extras.core import as_expr
    from sympy_extras.core.evalf import to_complex
    p = Symbol('p', positive=True)
    f = 4*x*(1 - a*sqrt(x))
    found = solve_equation(f, x)
    assert found is not None and len(found) == 2 and found[0] == 0
    case = found[1]
    assert isinstance(case, Piecewise) and case != a**(-2)
    # at a = 2 the case is the root 1/4, at a = -1 it is no number: f(1) = 8
    assert case.subs(a, Integer(2)) == Rational(1, 4) and f.subs({x: Rational(1, 4), a: Integer(2)}) == 0
    assert case.subs(a, Integer(-1)) == nan and f.subs({x: Integer(1), a: Integer(-1)}) == 8
    # the condition holds exactly where the root solves the equation, at every point of a grid of
    # Gaussian rational values of the parameters (on the real and the imaginary axis, in each quadrant
    # and on their bisectors, where the principal square roots change their sign). The values are
    # algebraic numbers, and "zero" is exact: a value clear of zero by a reliable numerical value, the
    # others by their minimal polynomial. (Five hand-picked points were compared within 1e-12 before.)
    from sympy_extras._numeric import reliable_value
    from sympy_extras.polys.numberfields.minpoly import minimal_polynomial

    def exactly_zero(e: Expr) -> bool:
        if e.is_zero is not None:
            return e.is_zero
        value = reliable_value(e, 40)
        if value is not None and abs(to_complex(value)) > 1e-20:
            return False
        w = Dummy('w')
        return minimal_polynomial(e, w) == w

    axis = [Integer(2), Integer(-2), Rational(1, 3), Rational(-1, 3), Integer(1), Integer(-1)]
    grid = axis + [I*v for v in axis] + [1 + I, 1 - I, -1 + I, -1 - I, Rational(1, 2) + 2*I, -2 - I/3, 3 - 4*I, -3 + 4*I]
    others = [Integer(3), Rational(-1, 3), 1 + I, -2 - I]
    compared = 0
    for g in (f, sqrt(x) - a, a*sqrt(x) - b, x - sqrt(a*x), 1/sqrt(x) - a, sqrt(x - 1) - a*x):
        roots = solve_equation(g, x)
        assert roots is not None and any(isinstance(r, Piecewise) for r in roots), g
        for r in roots:
            if not isinstance(r, Piecewise):
                continue
            pair = r.args[0]
            assert isinstance(pair, ExprCondPair)
            for first in grid:
                for second in (others if g.has(b) else others[:1]):
                    values: dict[Symbol, Expr] = {a: first, b: second}
                    held = pair.cond.subs(values)
                    if isinstance(held, Eq):
                        claimed = exactly_zero(as_expr(held.lhs - held.rhs))
                    else:
                        assert isinstance(held, (BooleanTrue, BooleanFalse)), (g, r, values)
                        claimed = isinstance(held, BooleanTrue)
                    solves = exactly_zero(as_expr(g.subs(x, pair.expr).subs(values)))
                    assert claimed == solves, (g, r, values)
                    compared += 1
    assert compared >= 6*len(grid)
    # the candidates without their conditions, for a caller which verifies its results
    assert solve_equation(f, x, cases=False) == [0, a**(-2)]
    # a root which holds for every value of the parameters stays as it is: the assumptions decide,
    # the roots of polynomials are not cases, nor the principal values of the inverse functions
    assert solve_equation(4*x*(1 - p*sqrt(x)), x) == [0, p**(-2)]
    assert solve_equation(sqrt(x) - sqrt(a), x) == [a]
    assert solve_equation(x**2 - a, x) == [-sqrt(a), sqrt(a)]
    # (the principal value of an inverse function is a case too since the conditional roots of
    # sympy/sympy#31275 V261: exp(a) solves log(x) = a for -pi < im(a) <= pi; see test_conditional_roots)
    assert solve_equation(log(x) - a, x, cases=False) == [exp(a)]
    assert solve_equation(log(x) - Symbol('r', real=True), x) == [exp(Symbol('r', real=True))]
    assert solve_equation(sqrt(x) + p, x) == []


def _system_solutions(system: list[Expr], unknowns: list[Symbol], count: int) -> list[dict[Symbol, Expr]]:
    """The solutions of a zero-dimensional system: as many as expected, each
    one checked by substitution into every equation at 30 digits."""
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    found = solve_system(system, unknowns)
    assert found is not None and len(found) == count, found
    for s in found:
        rule: dict[Basic, Basic] = {k: v for k, v in s.items()}
        for e in system:
            numerator, denominator = fraction(together(e))
            assert abs(to_complex(as_expr(numerator.subs(rule)).evalf(30))) < 1e-20, (s, e)
            assert abs(to_complex(as_expr(denominator.subs(rule)).evalf(30))) > 1e-20, (s, e)
    return found


def test_systems_keep_the_roots_of_a_cube_root_lifting() -> None:
    # x was solved first from x**3 = 2*y**3 + 6*y**2 (degree 3 < 7, the degree of the univariate
    # polynomial of the basis); at the radical roots of y**3 + 6*y**2 + 9*y + 16 the remaining
    # equation became a constant which is zero for one cube root only, but which no expansion
    # writes 0, and _branches took it for an inconsistency: [{x: 0, y: -3}, {x: 0, y: 0}] came out,
    # three of the five solutions lost
    _system_solutions([x**3 + 4*x*y, 2*x*y + y**3 + 3*y**2], [x, y], 5)
    # (-3*x**2 - 4*x*y + 2*y**2 = 0 and -x**3 + 4*x*y + y**3 = 0 were [{x: 0, y: 0}], two lost)
    _system_solutions([-3*x**2 - 4*x*y + 2*y**2, -x**3 + 4*x*y + y**3], [x, y], 3)


def test_systems_drop_the_poles_of_the_equations() -> None:
    # (2, -2) was a solution of (-2*x*y - 4*x)/(x - 2) = 0: the numerator vanishes there but so does
    # the denominator, the equation is undefined; _verified did not look at the denominators
    _system_solutions([(-3*x**2 - 4*x*y + 2*y)/(3*x + 4), (-2*x*y - 4*x)/(x - 2)], [x, y], 2)
    _system_solutions([(x*y - 2*x)/(3*y), (-x*y - 2*y**2)/(2*y + 1)], [x, y], 1)
    _system_solutions([(3 - 3*x)/(2*x + 2*y - 2), (x*y + 3*y**2)/(3*x - 2*y + 2)], [x, y], 1)


def test_systems_in_shape_position_are_solved_by_the_shape_lemma() -> None:
    from time import perf_counter
    # the general system of two quadrics took more than ten minutes: the lex basis is
    # [x - p(y), q(y)] with q an irreducible quartic, whose roots in radicals were substituted into
    # the cubic p and cancelled (the gcds over ZZ_I[radicals] of the cancellation), then every
    # solution checked by the zero test; the shape lemma gives x as p(r) mod q at each root r
    started = perf_counter()
    _system_solutions([3*x**2 + 4*x*y - 3*x - 5*y**2 + 2, 4*x**2 - 5*x*y + 4*x + 5*y**2 + 5*y + 2], [x, y], 4)
    assert perf_counter() - started < 30
    z = Symbol('z')
    # three unknowns, degrees (1, 2, 2): four solutions, the degree of the lex basis
    _system_solutions([3*x - 2*y + z - 1, x**2 + y*z - 2*y + 3, y**2 - x*z + z - 2], [x, y, z], 4)
    # a cubic factor and a linear one: the remainder of p by each factor
    _system_solutions([x - y**2, (y**3 - 2)*(y - 1)], [x, y], 4)
    # a denominator: the solution where it vanishes is still dropped
    _system_solutions([(x - y**2)/(x - 1), (y**3 - 2)*(y - 1)], [x, y], 3)


def test_roots_where_the_leading_coefficient_vanishes_have_their_cases() -> None:
    # the bug: the roots of a*x**2 + b*x + c were (-b +- sqrt(b**2 - 4*a*c))/(2*a) alone, nan at a = 0
    # where -c/b is a root; those of a*x**3 + x + 1 were Cardano's alone, nan or zoo at a = 0 where -1 is one
    from sympy_extras._numeric import reliable_complex
    x, a, b, c = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('c')

    def roots_at(f: Expr, values: dict[Basic, Basic]) -> list[complex]:
        found = solve_equation(f, x)
        assert found is not None
        listed: list[complex] = []
        for r in found:
            v = as_expr(r.xreplace(values)).doit()
            if v.has(nan):
                continue
            z = reliable_complex(v, 20)
            assert z is not None, v
            listed.append(z)
        return listed

    quadratic = a*x**2 + b*x + c
    cases: list[tuple[dict[Basic, Basic], list[float]]] = [
        ({a: Integer(0), b: Integer(2), c: Integer(3)}, [-1.5]),
        ({a: Integer(1), b: Integer(-3), c: Integer(2)}, [1.0, 2.0]),
        ({a: Integer(0), b: Integer(0), c: Integer(3)}, [])]
    for values, expected in cases:
        got = roots_at(quadratic, values)
        assert sorted(z.real for z in got) == expected and all(abs(z.imag) < 1e-12 for z in got), (values, got)
    for value, count in [(Integer(0), 1), (Integer(2), 3), (Rational(-1, 5), 3)]:
        got = roots_at(a*x**3 + x + 1, {a: value})
        assert len(got) == count, (value, got)
        for z in got:
            assert abs(complex(value.evalf(20))*z**3 + z + 1) < 1e-9
    # the polynomial of lower degree is solved with the value of the parameter: -1/2 at a = 1
    got = roots_at((a - 1)*x**2 + 2*x + a, {a: Integer(1)})
    assert got == [-0.5]
    # (the generic roots alone when asked)
    generic = solve_equation(quadratic, x, lead_cases=False)
    assert generic is not None and not any(isinstance(r, Piecewise) for r in generic)
