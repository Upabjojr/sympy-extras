"""The native transcendental solver on objects of the core: the solutions
are checked by substitution into the equation (exact evaluation of the
elementary functions at the points), the intervals against hand
computations."""
from __future__ import annotations

from sympy_extras.core import Eq, I, Integer, Rational, Symbol, E, and_, eq, sqrt, cbrt, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.evalf import N
from sympy_extras.core.expr import as_expr
from sympy_extras.core.logic import true
from sympy_extras.core.relational import Relational
from sympy_extras.functions import Abs, abs_, cos, cosh, exp, im, log, re, sin, sinh, tan
from sympy_extras.sets import EmptySet, Integers, finite_set, interval
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.sets.sets import FiniteSet, Set, Union
from sympy_extras.solvers.transcendental import Reduction, polynomialize, solve_transcendental

x = Symbol('x')
a = Symbol('a')


def _holds(equation: Relational, value: Expr) -> bool:
    """The equation at the value: exactly, or within 10**-25 at 30 digits
    (sinh(log(2 + sqrt(5))) is not written 2)."""
    if equation._xreplace_evaluated({x: value}) is true:
        return True
    difference = as_expr((equation.lhs - equation.rhs)._xreplace_evaluated({x: value}))
    return (abs_(N(difference, 30)) < Rational(1, 10**25)) is true


def _image_points(s: Set) -> list[Expr]:
    """The points of the images of the integers for k in -2..2."""
    points: list[Expr] = []
    for part in (s.args if isinstance(s, Union) else (s,)):
        assert isinstance(part, ImageSet) and part.base_sets == (Integers,), part
        image = part.image
        assert isinstance(image, Expr)
        k = part.variables[0]
        for n in range(-2, 3):
            point = image.subs(k, Integer(n))
            assert isinstance(point, Expr)
            points.append(point)
    return points


def test_polynomialize_native() -> None:
    r = polynomialize(Eq(exp(2*x) - 3*exp(x) + 2, 0), x)
    assert isinstance(r, Reduction) and r.family == 'exp' and r.argument == x
    t = r.variable
    assert r.formula == Eq(t**2 - 3*t + 2, 0) and r.kernel() == exp(x)
    r = polynomialize(Eq(2**x + 4**x, 6), x)
    assert r is not None and r.family == 'exp' and r.argument == x*log(2)
    r = polynomialize(Eq(sin(2*x), cos(x)), x)
    assert r is not None and r.family == 'trig' and r.kernel() == tan(x/2)
    r = polynomialize(Eq(sqrt(x + 1) + cbrt(x + 1), 2), x)
    assert r is not None and r.family == 'root' and r.order == 6
    r = polynomialize(Eq(log(x)**2, 3*log(x) - 2), x)
    assert r is not None and r.family == 'log'
    assert polynomialize(Eq(exp(x) + sin(x), 1), x) is None
    assert polynomialize(Eq(x*exp(x), 1), x) is None
    assert polynomialize(Eq(exp(x) + exp(x**2), 1), x) is None


def test_exponential_equations_native() -> None:
    for equation, expected in ((Eq(exp(2*x) - 3*exp(x) + 2, 0), finite_set(0, log(2))),
                               (Eq(exp(3*x) - 6*exp(2*x) + 11*exp(x) - 6, 0), finite_set(0, log(2), log(3))),
                               (Eq(sinh(x), 2), finite_set(log(2 + sqrt(5)))),
                               (Eq(cosh(x), 1), finite_set(0)),
                               (Eq(2**x, 8), finite_set(3)),
                               (Eq(exp(x + 1), 3), finite_set(log(3) - 1)),
                               (Eq(exp(x), pi), finite_set(log(pi)))):
        found = solve_transcendental(equation, x)
        assert found == expected, (equation, found)
        assert isinstance(found, FiniteSet)
        for v in found.args:
            assert isinstance(v, Expr) and _holds(equation, v), (equation, v)
    assert solve_transcendental(Eq(exp(x), -1), x) is EmptySet
    assert solve_transcendental(exp(x) > 2, x) == interval(log(2), oo, True, True)
    assert solve_transcendental(exp(2*x) - 5*exp(x) + 6 <= 0, x) == interval(log(2), log(3))
    # the kernel with a parameter: SymPy's solveset is not needed when the
    # solver is given (here: the parameter positive)
    found = solve_transcendental(Eq(exp(x), a), x, solver=lambda f, v: finite_set(a) if f == Eq(v - a, 0) else None,
                                 decide=lambda c: True if c == (a > 0) else None)
    assert found == finite_set(log(a))
    undecided = solve_transcendental(Eq(exp(x), a), x, solver=lambda f, v: finite_set(a), decide=lambda c: None)
    # (the parameter is not known to be real: the condition says so, and a value which is not real
    # can be substituted; a > 0 at a = I was an error of the core)
    assert isinstance(undecided, ConditionSet) and undecided.args[1] == and_(eq(im(a), 0), re(a) > 0)
    assert undecided.subs(a, I) is EmptySet and undecided.subs(a, -1) is EmptySet
    assert undecided.subs(a, 2) == finite_set(log(2))


def test_trigonometric_equations_native() -> None:
    for equation, roots in ((Eq(sin(x) + cos(x), 1), [Integer(0), pi/2]),
                            (Eq(cos(x), -1), [pi]),
                            (Eq(tan(x), 1), [pi/4, 5*pi/4]),
                            (Eq(sin(2*x), cos(x)), [pi/6, pi/2, 5*pi/6, 3*pi/2]),
                            (Eq(sin(2*x), Rational(1, 2)), [pi/12, 5*pi/12, 13*pi/12])):
        found = solve_transcendental(equation, x)
        assert found is not None, equation
        points = _image_points(found)
        for p in points:
            assert _holds(equation, p), (equation, p)
        for r in roots:
            assert any((p - r).is_zero for p in points), (equation, r, points)
    assert solve_transcendental(Eq(sin(x), 2), x) is EmptySet


def test_logarithms_roots_and_absolute_values_native() -> None:
    assert solve_transcendental(Eq(log(x)**2, 3*log(x) - 2), x) == finite_set(E, exp(2))
    assert solve_transcendental(log(x) > 1, x) == interval(E, oo, True, True)
    assert solve_transcendental(Eq(log(x**2 - 3), 0), x) == finite_set(-2, 2)
    assert solve_transcendental(Eq(sqrt(x + 1) + cbrt(x + 1), 2), x) == finite_set(0)
    assert solve_transcendental(sqrt(x) < 2, x) == interval(0, 4, False, True)
    assert solve_transcendental(Eq(x**Rational(3, 2), 8), x) == finite_set(4)
    assert solve_transcendental(Eq(Abs(x - 1) + Abs(x + 1), 3), x) == finite_set(Rational(-3, 2), Rational(3, 2))
    assert solve_transcendental(Abs(exp(x) - 3) < 1, x) == interval(log(2), log(4), True, True)


def test_unreducible_native() -> None:
    assert solve_transcendental(Eq(log(x) + log(x + 1), 1), x) is None


def test_negative_bases_are_not_exponentials() -> None:
    # (-1)**x was rewritten exp(x*log(-1)) = exp(I*pi*x): the solutions of
    # (-1)**x = 1 came out as {0}, without 2, 4, ..., and (-2)**x = 4 had
    # none (x = 2 is one); a power of a negative base is not reduced as an
    # exponential, it is real at the integers only (solvers round, task TE:
    # these were left unsolved, None)
    found = solve_transcendental(Eq((-1)**x - 1, 0), x)
    assert isinstance(found, ImageSet) and found.base_sets == (Integers,)
    assert found.image == 2*found.variables[0]
    assert solve_transcendental(Eq((-2)**x - 4, 0), x) == finite_set(Integer(2))
    assert solve_transcendental(Eq((-2)**x - 8, 0), x) == EmptySet
    assert solve_transcendental(Eq(2**x - 4, 0), x) == finite_set(Integer(2))


def test_unknown_outside_a_root_of_a_linear_argument() -> None:
    # x - sqrt(x) = 0 was not reduced (x outside the root): None; x is
    # y**2 for y = sqrt(x); x = sqrt(x + 2) has the root 2 only (-1 is
    # extraneous), and x + 1 = x**(1/3) none (the principal root)
    assert solve_transcendental(Eq(x - sqrt(x), 0), x) == finite_set(Integer(0), Integer(1))
    assert solve_transcendental(Eq(x - sqrt(x + 2), 0), x) == finite_set(Integer(2))
    assert solve_transcendental(Eq(x + 1 - cbrt(x), 0), x) == EmptySet


def test_rational_after_the_absolute_values() -> None:
    # 1/Abs(x) > 1 is rational in x once the absolute value is split: it
    # gave None (no kernel), the set is (-1, 0) U (0, 1)
    found = solve_transcendental(1/Abs(x) > 1, x)
    assert found is not None
    for inside in (Rational(-1, 2), Rational(1, 2), Rational(9, 10)):
        assert found.contains(inside) is true
    for outside in (Integer(-1), Integer(0), Integer(1), Integer(2)):
        assert found.contains(outside) is not true


def test_relations_decided_by_the_assumptions() -> None:
    # Eq(exp(v) + 2, 0) evaluates to False for a real v: the reduction
    # found no kernel in False and gave None, the set is empty
    v = Symbol('v', real=True)
    assert solve_transcendental(Eq(exp(v) + 2, 0), v) == EmptySet
    assert solve_transcendental(exp(v) + 2 > 0, v) == interval(-oo, oo)


def test_lambert_can_be_disabled() -> None:
    # without the Lambert W candidates (SymPy's solve) nothing is found
    assert solve_transcendental(Eq(x*exp(x), 1), x, lambert=False) is None


def test_lambert_native() -> None:
    # the candidates come from SymPy's solve (through the face); the
    # branch -1 gives the second real root of x*exp(-x) = 1/4
    from sympy_extras.functions import LambertW
    found = solve_transcendental(Eq(x*exp(x), 1), x)
    assert found == finite_set(LambertW(Integer(1)))
    two = solve_transcendental(Eq(x*exp(-x), Rational(1, 4)), x)
    assert isinstance(two, FiniteSet) and len(two.args) == 2
    for v in two.args:
        assert isinstance(v, Basic) and v.has(LambertW)


def test_root_kernel_vanishing_in_a_denominator() -> None:
    # the kernel of a root is nonnegative, not positive: its negative
    # powers are not defined at the zero of the radicand, which the
    # cleared relation used to include (sympy/sympy#31275, V252:
    # u**5 - u**2 + 1 > 0 for every u > 0, so that the answer is x > 0)
    assert solve_transcendental(sqrt(x) + 1/cbrt(x) > 1, x) == interval(0, oo, True, True)
    assert solve_transcendental(1/sqrt(x) > 1, x) == interval(0, 1, True, True)
    assert solve_transcendental(1/sqrt(x) > -1, x) == interval(0, oo, True, True)
    assert solve_transcendental(sqrt(x) + 1/x >= 1, x) == interval(0, oo, True, True)
    assert solve_transcendental(1/sqrt(x - 1) >= 1, x) == interval(1, 2, True, False)
    # a root in the numerator keeps its endpoint
    assert solve_transcendental(sqrt(x) < 1, x) == interval(0, 1, False, True)


def test_denominators_lost_in_the_cases() -> None:
    # x/Abs(x) > -1 was [0, oo), Abs(x - 1)/(x - 1) > -2 and (2*x - 2)/(x - 1)
    # >= -3 the real line: the replacement of Abs and together cancelled
    # the denominators, and the points where they vanish were solutions
    from sympy_extras.sets.sets import Reals
    assert solve_transcendental(x/Abs(x) > -1, x) == interval(0, oo, True, True)
    one = Reals - finite_set(1)
    assert solve_transcendental(Abs(x - 1)/(x - 1) > -2, x) == one
    assert solve_transcendental((2*x - 2)/(x - 1) >= -3, x) == one
    assert solve_transcendental((2*x - 2)/Abs(x - 1) >= 0, x) == interval(1, oo, True, True)


def test_radical_inequality_with_a_root_at_the_bound_of_a_tail() -> None:
    # sqrt(x) + sqrt(3*x - 2) >= 2 was solved as (2/3, oo) by assumptions.solve:
    # the root 1 of the isolation was lost (the bound of a tail), the
    # solution is [1, oo)
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.sets.sets import Reals
    assert solve(sqrt(x) + sqrt(3*x - 2) >= 2, x, domain=Reals) == interval(1, oo)

