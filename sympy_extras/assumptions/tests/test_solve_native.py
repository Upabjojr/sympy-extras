"""The native solve on objects of the core, checked by substitution and
against hand computations (the SymPy face is tested in test_solve.py and
the solvers' tests)."""
from __future__ import annotations

from fractions import Fraction

from sympy_extras.core import Basic, Eq, Expr, I, Integer, Rational, Symbol, Tuple, as_expr, sqrt
from sympy_extras.core import And, Ge, Gt, Le, Lt, Or, nan, oo, pi, zoo
from sympy_extras.core.relational import Relational
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, to_boolean, true
from sympy_extras.core.mod import Mod
from sympy_extras.functions import atan, cos, cot, csc, exp, log, sec, sin, tan
from sympy_extras.sets import (ConditionSet, Complexes, EmptySet, FiniteSet, ImageSet, Integers, Naturals0, PointSet,
    Reals, Union, finite_set, interval)
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.solve import _refuted, _same_number, solve
from sympy_extras.sets.sets import Contains, point_set
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan

x, y, a, b = Symbol('x'), Symbol('y'), Symbol('a'), Symbol('b')


def _vanishes(f: Expr, values: dict[Basic, Basic]) -> bool:
    e = as_expr(f.xreplace(values)).doit()
    return abs(complex(e.evalf(30))) < 1e-20


def test_rational_equations_over_the_complex_numbers() -> None:
    assert solve(x**2 - 2, x) == finite_set(-sqrt(2), sqrt(2))
    assert solve(x**2 + 1, x) == finite_set(-I, I)
    assert solve(x**2 - a, x) == finite_set(-sqrt(a), sqrt(a))
    assert solve(a*x - 1, x, a > 0) == finite_set(1/a)
    assert solve(1/x - 2, x, x > 0) == finite_set(Rational(1, 2))
    # the assumptions choose among the solutions
    assert solve(x**2 - a**2, x, (a > 0) & (x < 0)) == finite_set(-a)
    # (the candidates were left under the condition on the unknown, ConditionSet(x, x > 0, {-sqrt(a),
    # sqrt(a)}): the condition at each candidate is one on the parameter, and -sqrt(a) is positive for none)
    found = solve(x**2 - a, x, x > 0)
    assert isinstance(found, ConditionSet) and found.base_set == finite_set(sqrt(a)) and not found.condition.has(x)
    assert [found.subs(a, value) for value in (Integer(4), Integer(-4), I, Integer(0))] \
        == [finite_set(Integer(2)), EmptySet, EmptySet, EmptySet]
    assert solve(x**2 - 2, x, (x > 0) & (x < 0)) == EmptySet


def test_real_unknowns_and_domains() -> None:
    assert solve(x**2 - 2, x, x > 0) == finite_set(sqrt(2))
    assert solve(x**2 + 1, x, domain=Reals) == EmptySet
    found = solve((x**2 - 2 > 0) & (x < 3), x, domain=Reals)
    assert isinstance(found, Union) and len(found.args) == 2
    assert solve(x**2 - 4, x, element(x, Integers) & (x > 0)) == finite_set(2)
    assert solve(2*x - 1, x, element(x, Integers)) == EmptySet
    assert solve(exp(x) - 2, x, x > 1) == EmptySet
    assert solve(exp(x) - 2, x, x > 0) == finite_set(log(2))
    found = solve(sin(x) > 0, x, (x > 0) & (x < 10))
    assert isinstance(found, Union) and all(isinstance(piece, type(interval(0, 1))) for piece in found.args)


def test_sympy_issue_31275_V252_negative_powers_of_a_root() -> None:
    # [0, 1) and [0, oo) before: 1/sqrt(x) and 1/x**(1/3) are not defined at x = 0, which the relation
    # with the denominators cleared included (the solver itself is tested in test_transcendental_native.py)
    assert solve(1/sqrt(x) > 1, x, domain=Reals) == interval(0, 1, True, True)
    from sympy_extras.core import oo
    assert solve(sqrt(x) + 1/x**Rational(1, 3) > 1, x, domain=Reals) == interval(0, oo, True, True)


def test_systems() -> None:
    found = solve([x**2 + y**2 - 1, x - y], [x, y], x > 0)
    assert isinstance(found, PointSet) and found == point_set(Tuple(sqrt(2)/2, sqrt(2)/2))
    found = solve([x**2 + y**2 - 5, x*y - 2], [x, y])
    assert isinstance(found, PointSet) and len(found) == 4
    for point in found.points:
        u, v = point.args
        assert _vanishes(x**2 + y**2 - 5, {x: u, y: v}) and _vanishes(x*y - 2, {x: u, y: v})
    found = solve([x**2 + y**2 <= 1, x + y >= 1], [x, y], domain=Reals)
    assert isinstance(found, ConditionSet) and found.symbols == (x, y)
    assert solve(Eq(3*x + 5*y, 22), [x, y], (x >= 0) & (y >= 0), domain=Integers) == point_set(Tuple(4, 2))
    image = solve(Eq(3*x + 5*y, 22), [x, y], domain=Integers)
    assert isinstance(image, ImageSet) and len(image.variables) == 1
    t = image.variables[0]
    values = image.image
    assert isinstance(values, Tuple)
    for k in range(-3, 4):
        u, v = [as_expr(c.subs(t, Integer(k))) for c in values.args]
        assert 3*u + 5*v == 22


def test_integer_linear_equation_with_two_parameters() -> None:
    # solve(Eq(x + y + z, 3), [x, y, z], domain=Integers) raised ValueError('Incompatible signature'):
    # the image set of two parameters was given one product set in place of one base set per parameter
    z = Symbol('z')
    found = solve(Eq(x + y + z, 3), [x, y, z], domain=Integers)
    assert isinstance(found, ImageSet) and len(found.variables) == 2 and found.base_sets == (Integers, Integers)
    # under x >= -3 (a ConditionSet of the image of Integers**2 before task DD) x runs over a half-line: the
    # image of Naturals0 for x and of Integers for y, which reaches every solution
    found = solve(Eq(-3*x + z, 3), [x, y, z], x >= -3, domain=Integers)
    assert isinstance(found, ImageSet) and found.base_sets == (Naturals0, Integers) and isinstance(found.image, Tuple)
    s, t = found.variables
    reached = set()
    for i in range(0, 9):
        for j in range(-4, 5):
            u, v, w = [as_expr(c.subs({s: Integer(i), t: Integer(j)})) for c in found.image.args]
            assert w == 3 + 3*u and u >= -3
            reached.add((u, v))
    assert reached == {(i, j) for i in range(-3, 6) for j in range(-4, 5)}
    image = solve(Eq(x + y + z, 3), [x, y, z], domain=Integers)
    assert isinstance(image, ImageSet) and isinstance(image.image, Tuple)
    s, t = image.variables
    reached = set()
    for i in range(-4, 5):
        for j in range(-4, 5):
            u, v, w = [as_expr(c.subs({s: Integer(i), t: Integer(j)})) for c in image.image.args]
            assert u + v + w == 3
            reached.add((u, v))
    assert len(reached) == 81


def test_cases_of_the_parameters() -> None:
    assert str(solve(a*x - 1, x, cases=True)) == 'ConditionSet(x, Ne(a, 0), {1/a})'
    found = solve(a*x - b, x, cases=True)
    assert isinstance(found, Union) and len(found.args) == 2
    assert solve(a*x - b, x, a > 0, cases=True) == finite_set(b/a)
    assert solve(Eq(x**2, a), x, a < 0, domain=Reals, cases=True) == EmptySet
    assert solve(x**2 - 2, x, cases=True) == finite_set(-sqrt(2), sqrt(2))
    assert solve(a*x - b, x, Eq(a, 0), cases=True) == ConditionSet(x, Eq(a, 0) & Eq(b, 0), Complexes)


def test_helpers() -> None:
    # two radical forms of one number are one solution (sympy-extras#50)
    assert _same_number(Rational(15, 26) + 3*sqrt(3)/13, sqrt(45*sqrt(3)/169 + Rational(333, 676))) is True
    assert _same_number(I, -I) is False
    equations = [x**5 - x - 1 - y, y**2 - 2]
    assert _refuted(PointSet(Tuple(x, sqrt(2))), equations, [x, y]) is True
    assert _refuted(PointSet(Tuple(1/y, y)), [x*y - 1], [x, y]) is False


def test_errors() -> None:
    from sympy_extras._testing import untyped
    try:
        solve(Integer(1), [])
    except ValueError:
        pass
    else:
        raise AssertionError('no unknown')
    try:
        untyped(solve)(Reals, x)
    except TypeError:
        pass
    else:
        raise AssertionError('a set is not an equation')
    assert isinstance(solve(x - 1, x, true), FiniteSet)


def test_solutions_contradicting_the_flags_of_the_unknown_are_dropped() -> None:
    from sympy_extras.core import pi
    from sympy_extras.core.relational import eq
    k = Symbol('k', integer=True)
    p = Symbol('p', positive=True)
    # pi*k = 1 gave {1/pi} for an integer k, which 1/pi is not (SymPy's
    # solve drops it, as the native solve did for 2*k = 1)
    assert solve(eq(pi*k - 1, Integer(0)), k) == EmptySet
    assert solve(2*k - 1, k) == EmptySet
    # p**2 = 4 gave {-2, 2} for a positive p
    assert solve(p**2 - 4, p) == finite_set(2)
    # k**2 = 2 gave {-sqrt(2), sqrt(2)} for an integer k
    assert solve(k**2 - 2, k) == EmptySet
    # a solution whose flags cannot be decided is a solution under the
    # condition that it has them (it was kept for every value of the
    # parameters, {1/a}, which is no integer at a = 3: this test pinned
    # that convention; test_solve_flag_conditions.py), the facts about the
    # parameters decide the others
    from sympy_extras.sets.conditionset import condition_set
    from sympy_extras.sets.sets import Contains
    conditional = solve(a*k - 1, k)
    assert conditional == condition_set(k, Contains(1/a, Integers), finite_set(1/a))
    assert conditional.subs(a, Rational(1, 2)) == finite_set(2) and conditional.subs(a, Integer(3)) == EmptySet
    q = Symbol('q', positive=True)
    assert solve(a*q + 1, q, a > 0) == EmptySet
    assert solve(a*q + 1, q, a < 0) == finite_set(-1/a)
    # systems: the points are checked for every unknown
    assert solve([x + y - 1, x - y], [x, y]) == point_set(Tuple(Rational(1, 2), Rational(1, 2)))
    m = Symbol('m', integer=True)
    assert solve([x + m - 1, x - m], [x, m]) == EmptySet


def test_a_point_real_only_where_the_condition_fails() -> None:
    # I*y for a real y is real at y = 0 only, where it is 0: outside (p, q)
    # for p > 0, a case of the parameters for p < 0 < q (Q.real(I*y) is no
    # longer False for a real y, sympy-extras#25, and the zeros of
    # x**2 + y**2 on (p, q) were left undecided)
    x, y, p, q = Symbol('x'), Symbol('y'), Symbol('p'), Symbol('q')
    assert solve(x**2 + y**2, x, [x > p, x < q, p > 0, q > 0], domain=Reals) == EmptySet
    assert isinstance(solve(x**2 + y**2, x, [x > p, x < q, p < 0, q > 0], domain=Reals), ConditionSet)


def test_sympy_issue_31275_V276_system_with_transcendental_equations() -> None:
    # "the system cannot be solved" (NotImplementedError); SymPy's nonlinsolve returns {(x, 0),
    # (-exp(y) - 1/2, y)}, which its own test pins: neither satisfies the second equation
    # (sympy/sympy#22413). The solutions are (LambertW(-exp(2)/2, n)/2 - 1, 0) and, with
    # x = -exp(y) - 1/2, those of an equation in y alone
    import cmath
    first = 4*y*(2*x + 2*exp(y) + 1)*exp(2*x)
    second = 4*x*exp(2*x) + 4*y*exp(2*x + y) + 4*exp(2*x + y) + 1
    found = solve([Eq(first, 0), Eq(second, 0)], [x, y])
    assert isinstance(found, Union)
    families = [s for s in found.sets if isinstance(s, ImageSet)]
    conditions = [s for s in found.sets if isinstance(s, ConditionSet)]
    assert len(families) == 1 and len(conditions) == 1 and len(found.sets) == 2
    n = families[0].variables[0]
    image = families[0].image
    assert isinstance(image, Tuple) and image.args[1] == 0
    for k in range(-2, 3):
        values: dict[Basic, Basic] = {x: as_expr(image.args[0]).subs(n, k), y: Integer(0)}
        assert _vanishes(first, values) and _vanishes(second, values)
    # a solution with y != 0, found numerically (Newton's method on the second equation at
    # x = -exp(y) - 1/2): it satisfies the condition of the set, and the condition has the first equation
    from sympy_extras.core import Float
    point = complex(1.0407812886383698, 1.218274716694042)
    y0 = Float(point.real) + Float(point.imag)*I
    x0 = Float((-cmath.exp(point) - 0.5).real) + Float((-cmath.exp(point) - 0.5).imag)*I
    relations = conditions[0].condition.args
    assert Eq(x, -exp(y) - Rational(1, 2)) in relations and len(relations) == 2
    for relation in relations:
        assert isinstance(relation, Eq)
        residual = as_expr(relation.lhs - relation.rhs).subs(x, x0).subs(y, y0)
        assert abs(complex(residual.evalf(20))) < 1e-12
    assert abs(complex(second.subs(x, x0).subs(y, y0).evalf(20))) < 1e-12
    # over the reals the first family is empty
    real = solve([Eq(first, 0), Eq(second, 0)], [x, y], domain=Reals)
    assert isinstance(real, ConditionSet)


def test_systems_by_factors_and_substitution() -> None:
    # NotImplementedError before for every system with a transcendental equation
    found = solve([Eq(sin(x), 0), Eq(y, x)], [x, y])
    # (one family (n*pi, n*pi) since the noon round, task ST: the union joins the residues 2*n*pi and 2*n*pi + pi)
    pieces = found.sets if isinstance(found, Union) else (found,)
    assert all(isinstance(s, ImageSet) for s in pieces)
    for s in pieces:
        assert isinstance(s, ImageSet) and isinstance(s.image, Tuple)
        for k in (-1, 0, 2):
            px, py = [as_expr(c).subs(s.variables[0], k) for c in s.image.args]
            assert sin(px) == 0 and px == py
    assert solve([Eq(exp(x), 2), Eq(y, x - log(2))], [x, y], domain=Reals) == point_set(Tuple(log(2), Integer(0)))
    # the points which are not in the domain or fail a condition are dropped
    assert solve([Eq(exp(x), 2), Eq(y, log(x - 1))], [x, y], domain=Reals) == EmptySet
    assert solve([Eq(x*exp(y), 0), Eq(x + y, 1), x > 0], [x, y]) == EmptySet
    assert solve([Eq(exp(x) + y, 0), Eq(exp(x) + y, 1)], [x, y]) == EmptySet
    # a factor which is solved and one which was not: since the solvers round, task SY, y + exp(y) = 0 is
    # solved by Lambert's function over the complex numbers, y = -W_n(1), x = 1 + W_n(1)
    mixed = solve([Eq(y*(x - exp(y) - 1), 0), Eq(x + y, 1)], [x, y])
    assert isinstance(mixed, Union) and point_set(Tuple(Integer(1), Integer(0))) in mixed.sets
    # (a point which the set of the other factor contains is in its union with it, as in SymPy's unions of
    # finite sets: (1, 0) solves x = exp(y) too, known bugs batch 33; x = exp(y) = 1 - y is x = W_n(E), the
    # point at n = 0)
    absorbed = solve([Eq(y*(x - exp(y)), 0), Eq(x + y, 1)], [x, y])
    for found, other in ((mixed, x - exp(y) - 1), (absorbed, x - exp(y))):
        assert isinstance(found, Union)
        families = [part for part in found.sets if isinstance(part, ImageSet)]
        assert len(families) == 1 and len(found.sets) == 2
        image = families[0].image
        assert isinstance(image, Tuple)
        for k in range(-2, 3):
            values: dict[Basic, Basic] = {x: as_expr(image.args[0]).subs(families[0].variables[0], k),
                                          y: as_expr(image.args[1]).subs(families[0].variables[0], k)}
            assert _vanishes(other, values) and _vanishes(x + y - 1, values)
    assert point_set(Tuple(Integer(1), Integer(0))) in absorbed.sets


def test_equations_with_float_coefficients_keep_their_solutions() -> None:
    # sympy/sympy#31275 V254: solve(y**2 = 2.0) and the system of the circle with x = 0 were EmptySet,
    # the float roots refuted by their rounding error in the equation; y**3 = 2.0 had its real root
    # only. The floats are the rational numbers they store, the solutions are written with floats
    import math

    from sympy_extras.core import And, Float
    from sympy_extras.core.evalf import to_complex
    x, y = Symbol('x'), Symbol('y')

    def numbers(result: Basic) -> list[complex]:
        assert isinstance(result, FiniteSet)
        found = [to_complex(as_expr(e)) for e in result.args]
        return sorted(found, key=lambda c: (c.real, c.imag))

    found = numbers(solve(Eq(y**2 - 2.0, 0), y))
    assert len(found) == 2 and abs(found[0] + math.sqrt(2)) < 1e-14 and abs(found[1] - math.sqrt(2)) < 1e-14
    assert all(isinstance(e, Float) for e in solve(Eq(y**2, 2.5), y).args)
    assert len(numbers(solve(Eq(y**3 - 2.0, 0), y))) == 3
    assert numbers(solve(Eq(y**2 - 2.0, 0), y, y > 0.5)) == [found[1]]
    circle = solve(And(Eq(((x - 5)**2/250000 + (y - 5.0/10)**2/250000) - 1, 0), Eq(x, 0)), [x, y])
    assert isinstance(circle, PointSet) and len(circle.args) == 2
    ys = sorted(to_complex(as_expr(as_expr_tuple(point)[1])).real for point in circle.args)
    assert abs(ys[0] - (0.5 - math.sqrt(249975))) < 1e-9 and abs(ys[1] - (0.5 + math.sqrt(249975))) < 1e-9


def as_expr_tuple(point: Basic) -> tuple[Basic, ...]:
    assert isinstance(point, Tuple)
    return point.args


def _conditional_roots(found: Basic, unknown: Symbol) -> list[Expr]:
    """The candidates of a conditional answer ``ConditionSet(x,
    condition, {candidates})``, or of a union of such sets."""
    if isinstance(found, Union):
        return [root for member in found.args for root in _conditional_roots(member, unknown)]
    assert isinstance(found, ConditionSet) and found.sym == unknown
    base = found.base_set
    assert isinstance(base, FiniteSet)
    return [as_expr(e) for e in base.elements]


def test_complex_roots_against_real_bounds() -> None:
    # solve(x**3 - p, x, [x > 0, x < 1], domain=Reals) with a positive p
    # raised TypeError("invalid comparison of non-real -p**(1/3)/2 - ..."):
    # the complex cube roots were substituted in the bounds
    p = Symbol('p', positive=True)
    n = Symbol('n', negative=True)
    bounds = [x > 0, x < 1]
    for k in (2, 3, 4, 5, 6):
        root = p**Rational(1, k)
        for found in (solve(x**k - p, x, bounds, domain=Reals), solve(x**k - p, x, bounds)):
            # the positive real root, where it is below 1
            assert _conditional_roots(found, x) == [root]
            assert isinstance(found, ConditionSet)
            assert found.condition.xreplace({x: root}).subs(p, Rational(1, 8)) == true
            assert found.condition.xreplace({x: root}).subs(p, 8) != true
    # no positive root
    for f in (x**3 + p, x**4 + p, x**2 + p, x**3 - n, x**4 - n):
        assert solve(f, x, bounds, domain=Reals) == EmptySet
        assert solve(f, x, bounds) == EmptySet
    assert _conditional_roots(solve(x**3 + n, x, bounds, domain=Reals), x) == [(-n)**Rational(1, 3)]
    # the assumption as a statement
    assert _conditional_roots(solve(x**3 - a, x, [x > 0, x < 1, a > 0], domain=Reals), x) == [a**Rational(1, 3)]
    assert solve(x**3 + a, x, [x > 0, x < 1, a > 0], domain=Reals) == EmptySet
    # a parameter of unknown sign: nothing is compared, nothing is lost
    r = Symbol('r', real=True)
    for f in (x**2 - r, x**3 - r, x**4 - r, x**3 + r):
        candidates = _conditional_roots(solve(f, x, bounds, domain=Reals), x)
        at_positive = [as_expr(c.subs(r, Rational(1, 64))) for c in candidates]
        at_negative = [as_expr(c.subs(r, -Rational(1, 64))) for c in candidates]
        values = at_negative if f == x**3 + r else at_positive
        inside = [v for v in values if v.is_extended_real is True and (v > 0) == true and (v < 1) == true]
        assert len(inside) == 1 and as_expr(f.subs(r, -Rational(1, 64) if f == x**3 + r else Rational(1, 64))
                                            .subs(x, inside[0])).expand() == 0


def test_real_roots_in_a_form_which_does_not_show_them() -> None:
    # the real solutions of x**3 + p = 0 for a positive p were the three
    # cube roots (-1)**(1/3)*p**(1/3), ... of which two are not real, and
    # the real one, -p**(1/3), was written with (-1)**(1/3) and (-1)**(5/6)
    p = Symbol('p', positive=True)
    n = Symbol('n', negative=True)
    assert solve(x**3 + p, x, domain=Reals) == finite_set(-p**Rational(1, 3))
    assert solve(x**3 + p, x, x < 0, domain=Reals) == finite_set(-p**Rational(1, 3))
    assert solve(x**3 - p, x, domain=Reals) == finite_set(p**Rational(1, 3))
    assert solve(x**3 - p, x, x < 0, domain=Reals) == EmptySet
    assert solve(x**3 - n, x, domain=Reals) == finite_set(-(-n)**Rational(1, 3))
    assert solve(x**4 - p, x, domain=Reals) == finite_set(-p**Rational(1, 4), p**Rational(1, 4))
    assert solve(x**4 - n, x, domain=Reals) == EmptySet
    # over the complex numbers the three roots stay
    complex_roots = solve(x**3 + p, x)
    assert isinstance(complex_roots, FiniteSet) and len(complex_roots.elements) == 3


def _holds_at(formula: Boolean, point: Expr) -> bool:
    """The truth at a real number from the numerical values, false at a
    pole."""
    if isinstance(formula, (And, Or)):
        found = [_holds_at(to_boolean(part), point) for part in formula.args]
        return all(found) if isinstance(formula, And) else any(found)
    assert isinstance(formula, Relational)
    value = as_expr((formula.lhs - formula.rhs).subs(x, point))
    if value.has(zoo, nan):
        return False
    number = float(value.evalf(40).as_real_imag()[0])
    sign = 0 if abs(number) < 1e-25 else 1 if number > 0 else -1
    return sign in {'>': (1,), '>=': (0, 1), '<': (-1,), '<=': (-1, 0)}[formula.rel_op]


def _check_periodic(formula: Boolean, *special: Expr) -> None:
    """The solutions against the formula at points of several periods, at
    multiples of pi/4 and at the ``special`` ones."""
    found = solve(formula, x)
    assert not any(node.has(x) for node in found.atoms(Sin, Cos, Tan, Cot, Sec, Csc)), formula
    points: list[Expr] = [Rational(k, 7) for k in range(-45, 46)] + [k*pi/4 for k in range(-5, 6)] + list(special)
    for point in points:
        inside = isinstance(to_boolean(found.contains(point)), BooleanTrue)
        assert inside == _holds_at(formula, point), (formula, point)


def test_inequalities_of_a_tangent_and_a_number() -> None:
    # the bug: tan(x) > 2 was ConditionSet(x, tan(x) > 2, Reals), while tan(x) > a was solved
    assert solve(Gt(tan(x), 2), x) == ConditionSet(
        x, Contains(Mod(x, pi), interval(atan(Integer(2)), pi/2, True, True)), Reals)
    assert solve(Gt(tan(x), 2), x, (x > 1) & (x < 5)) == Union(
        interval(atan(Integer(2)), pi/2, True, True), interval(pi + atan(Integer(2)), 3*pi/2, True, True))
    for c in (Integer(2), Integer(0), Rational(-1, 2), -sqrt(3)):
        for f, angle in ((tan(x), atan(c)), (cot(x), pi/2 - atan(c))):
            for relation in (Gt(f, c), Ge(f, c), Lt(f, c), Le(f, c)):
                _check_periodic(relation, angle, angle + pi)
    # linear arguments, with either sign of the slope, and a factor
    for u in (2*x + 1, 1 - 3*x, x/2, pi/3 - x):
        for f in (sin(u), cos(u), tan(u), cot(u)):
            _check_periodic(Gt(f, Rational(1, 3)))
            _check_periodic(Ge(1 - 2*f, 1), Rational(-1, 2), Rational(1, 3))


def test_inequalities_with_poles_over_a_period() -> None:
    # (N/D > 0 by the zeros of N*D; these stayed ConditionSets of themselves)
    for formula in (tan(x)**2 <= 3, tan(x) + cot(x) > 2, sec(x) > 2, csc(x) <= -2, tan(x)*cos(x) < Rational(1, 2),
                    sin(x) + tan(x) > 0, sin(x)/cos(x) > 2, 1/(2*sin(x) - 1) >= 1, tan(x) >= cot(x)):
        _check_periodic(formula, pi/6, pi/3)
    # several relations of one period
    _check_periodic(And(tan(x) > 2, tan(x) < 5))
    _check_periodic(And(sin(x) > 0, cos(x) < 0))
    _check_periodic(Or(tan(x) > 2, tan(x) < -1))


def test_inequalities_in_exponentials_of_integer_unknowns() -> None:
    # solve([exp(m) + exp(n) < 30], [m, n], domain=Integers) and [exp(m*n) < 3] raised NotImplementedError: no
    # relation bounds an unknown linearly. Each unknown is now solved after the others by the univariate solver,
    # its cases on them solved in turn; checked against the integer points of a box (and points 1/3 apart over
    # the reals) with mpmath
    import itertools

    import mpmath
    from sympy_extras.core.logic import BooleanFalse, or_
    from sympy_extras.sets.sets import EmptySetClass, Union as SetUnion
    m, n = Symbol('m'), Symbol('n')
    e = mpmath.e

    def member(found: object, values: dict[Basic, Basic]) -> Boolean:
        if isinstance(found, EmptySetClass):
            return BooleanFalse()
        if isinstance(found, SetUnion):
            return or_(*[member(part, values) for part in found.args])
        assert isinstance(found, ConditionSet), found
        return to_boolean(found.condition._xreplace_evaluated(values))

    with mpmath.workdps(40):
        systems = [([exp(m) + exp(n) < 30], lambda u, v: e**u + e**v < 30),
                   ([exp(m*n) < 3], lambda u, v: e**(u*v) < 3),
                   ([exp(m) - exp(n) > 2], lambda u, v: e**u - e**v > 2),
                   ([exp(m)*exp(n) > 5, m < 2, n < 2], lambda u, v: e**(u + v) > 5 and u < 2 and v < 2),
                   ([exp(m**2) + exp(n) < 100], lambda u, v: e**(u*u) + e**v < 100)]
        for statements, oracle in systems:
            found = solve(statements, [m, n], domain=Integers)
            for u, v in itertools.product(range(-6, 7), repeat=2):
                truth = member(found, {m: Integer(u), n: Integer(v)})
                assert isinstance(truth, (BooleanTrue, BooleanFalse)), (statements, u, v, truth)
                assert isinstance(truth, BooleanTrue) == bool(oracle(u, v)), (statements, u, v)
            real = solve(statements, [m, n], domain=Reals)
            for i, j in itertools.product(range(-13, 14, 4), repeat=2):
                truth = member(real, {m: Rational(i, 3), n: Rational(j, 3)})
                assert isinstance(truth, (BooleanTrue, BooleanFalse)), (statements, i, j, truth)
                assert isinstance(truth, BooleanTrue) == bool(oracle(mpmath.mpf(i)/3, mpmath.mpf(j)/3)), (statements, i, j)


def test_inequalities_of_an_unknown_and_a_transcendental_function_on_their_domain() -> None:
    # the bug: tan(x) > x under 0 < x < 10, tan(x) < 2*x under 0 < x < 4 and log(x) > x - 2 were ConditionSets:
    # the isolation of the real roots refused a region with a pole of the tangent or outside the domain of the
    # logarithm. The poles in the region are now removed, the region of the logarithm is (0, oo); the
    # solutions are checked against the formula at points 1/7 apart
    from sympy_extras.solvers.isolation import TranscendentalRoot
    for formula, assumptions in ((tan(x) > x, (x > 0) & (x < 10)), (tan(x) < 2*x, (x > 0) & (x < 4)),
                                 (log(x) > x - 2, true), (tan(x) > x, (x > -pi/2) & (x < pi/2))):
        found = solve(formula, x, assumptions)
        assert not found.has(ConditionSet), (formula, found)
        for k in range(-70, 71):
            point = Rational(k, 7)
            inside = isinstance(to_boolean(found.contains(point)), BooleanTrue)
            wanted = _holds_at(formula, point) and _holds_at(to_boolean(assumptions), point) \
                if assumptions is not true else (point > 0) is true and _holds_at(formula, point)
            assert inside == wanted, (formula, point)
    assert solve(tan(x) > x, x, (x > -pi/2) & (x < pi/2)) == interval(0, pi/2, True, True)
    found = solve([tan(x) > x, x > 0, x < 10], x)
    assert isinstance(found, Union) and len(found.args) == 3 and found.has(TranscendentalRoot)
    # infinitely many poles and roots on the real line: no finite description, the ConditionSet stays
    assert isinstance(solve(tan(x) > x, x), ConditionSet)
    # a relation Ne holds where a side is not real (x = -1 for log(x) != x - 2): not solved on (0, oo) alone
    from sympy_extras.core import Ne
    assert isinstance(solve(to_boolean(Ne(log(x), x - 2)), x), ConditionSet)


def test_inequalities_in_exponentials_solved_for_the_other_unknown() -> None:
    # the bug: solve([exp(m) < n + exp(n)/5], [m, n], domain=Integers) raised NotImplementedError: the
    # inequality is not solved for n with m as a parameter. It is solved for m, m < log(n + exp(n)/5) where
    # n + exp(n)/5 > 0; checked against the integer points of a box with mpmath
    import itertools

    import mpmath
    from sympy_extras.core.logic import BooleanFalse
    m, n = Symbol('m'), Symbol('n')
    found = solve([exp(m) < n + exp(n)/5], [m, n], domain=Integers)
    assert isinstance(found, ConditionSet)
    with mpmath.workdps(40):
        for u, v in itertools.product(range(-7, 8), repeat=2):
            truth = to_boolean(found.condition._xreplace_evaluated({m: Integer(u), n: Integer(v)}))
            assert isinstance(truth, (BooleanTrue, BooleanFalse)), (u, v, truth)
            assert isinstance(truth, BooleanTrue) == bool(mpmath.e**u < v + mpmath.e**v/5), (u, v)


def test_values_which_the_conditions_exclude_are_cases() -> None:
    # the roots of the quadratic in exp(x) under Ne(2*a, 0) alone before: no solution at a = 0, where
    # b*exp(-x) = c has x = log(b/c) (b = -4, c = -2/3: log(6)); every real number at a = b = c = 0
    c = Symbol('c')
    found = solve(Eq(a*exp(x) + b*exp(-x), c), x, domain=Reals)
    at = found.subs({a: Integer(0), b: Integer(-4), c: Rational(-2, 3)})
    assert isinstance(at, FiniteSet) and len(at.elements) == 1
    assert abs(complex((at.elements[0] - log(6)).evalf(30))) < 1e-25
    assert found.subs({a: 0, b: 1, c: -1}) == EmptySet
    assert found.subs({a: 0, b: 0, c: 0}) == Reals
    # elsewhere the generic roots, checked by substitution
    at = found.subs({a: 1, b: 2, c: 3})
    assert isinstance(at, FiniteSet) and len(at.elements) == 2
    for r in at.elements:
        assert _vanishes(exp(x) + 2*exp(-x) - 3, {x: r})
    # a*exp(x) = c: every real number at a = c = 0
    assert solve(Eq(a*exp(x), c), x, domain=Reals).subs({a: 0, c: 0}) == Reals


def test_cancelled_poles_are_not_solutions() -> None:
    # {0, -1/2 - I/2, -1/2 + I/2} and {0} over the reals before: x = 0 is a pole of the left-hand
    # side which together cancelled (facts.normalize lost Ne(x, 0))
    f = 3 + (4*x**4 + 4*x**3 - 4*x**2 - 3*x)/(2*x**2 + x)
    assert solve(f, x) == finite_set(Rational(-1, 2) - I/2, Rational(-1, 2) + I/2)
    assert solve(f, x, domain=Reals) == EmptySet
    assert solve(1 + (x**2 - x)/x, x, domain=Reals) == EmptySet
    # interval(0, oo) before
    assert solve(1 + (x**2 - x)/x >= 0, x, domain=Reals) == interval(0, oo, True, True)


def test_quartic_roots_of_a_rational_equation_are_checked_numerically() -> None:
    # about 60 s before, at the time limit, against 0.3 s for solveset: each quartic root in radicals
    # was checked by bringing the equation at it together and by its minimal polynomial, and each pair
    # of roots was compared by simplifying their difference
    import time
    from sympy_extras.settings import configure
    f = -4 - (2*x**5 - 3*x**4 - 5*x**3 + x**2)/(2*x)
    with configure(timeout=10):
        started = time.perf_counter()
        found = solve(f, x, domain=Complexes)
        assert time.perf_counter() - started < 30
    assert isinstance(found, FiniteSet) and len(found.elements) == 4
    for r in found.elements:
        assert _vanishes(f, {x: r})
    # the quartic roots in radicals of the numerator were left under Ne(x + 1, 0), the pole
    g = 2 + (-x**4 + 2*x**3 + 4*x - 5)/(x + 1)
    found = solve(g, x, domain=Complexes)
    assert isinstance(found, FiniteSet) and len(found.elements) == 4
    for r in found.elements:
        assert _vanishes(g, {x: r})
    # a pole is still no solution, and a repeated root is listed once
    assert solve((x**3 - x)/x, x, domain=Complexes) == finite_set(-1, 1)
    assert solve((x - 1)**2*(x**2 + x + 1)/(x - 2), x, domain=Complexes) == \
        finite_set(1, Rational(-1, 2) - sqrt(3)*I/2, Rational(-1, 2) + sqrt(3)*I/2)


def test_exponential_and_logarithmic_equations_over_the_complex_numbers() -> None:
    # ConditionSet(x, Eq(2**x - 5, 0), Complexes) and the like before
    for f, branches in [(2**x - 5, 1), (exp(2*x) + 2*exp(x) - 4, 2), (x*exp(-x) - 6, 1)]:
        found = solve(f, x, domain=Complexes)
        parts = found.sets if isinstance(found, Union) else (found,)
        assert len(parts) == branches
        for part in parts:
            assert isinstance(part, ImageSet)
            (k,) = part.variables
            for m in range(-3, 4):
                assert _vanishes(f, {x: part.image.subs(k, m)})
    # log(a) + 2*I*pi*n at a = 0 before, where exp(x) = a has no solution
    found = solve(exp(x) - a, x, domain=Complexes)
    assert found.subs(a, 0) == EmptySet
    assert isinstance(found.subs(a, 2), ImageSet)
    assert solve(log(x) - a, x, domain=Complexes).subs(a, 4*I) == EmptySet
    assert solve(log(x) - 2, x, domain=Complexes) == finite_set(exp(2))


def test_systems_with_a_family_under_a_condition_on_the_parameters() -> None:
    # exp(x) = a is solved under Ne(a, 0): the branch of the system with the images under that condition
    # made the splitting give up (a family with a condition was refused)
    found = solve([exp(x) - a, y - x], [x, y], domain=Complexes)
    assert found.subs(a, 0) == EmptySet
    at = found.subs(a, 3)
    assert isinstance(at, ImageSet)
    (k,) = at.variables
    point = at.image
    assert isinstance(point, Tuple)
    for m in range(-2, 3):
        values: dict[Basic, Basic] = {x: point.args[0].subs(k, m), y: point.args[1].subs(k, m)}
        assert _vanishes(exp(x) - 3, values) and _vanishes(y - x, values)


def test_radical_inequality_keeps_the_ends_of_its_domain() -> None:
    # sqrt(x**2 + 3*x - 2) <= 2 - x was (-oo, -sqrt(17)/2 - 3/2) U
    # (-3/2 + sqrt(17)/2, 6/7]: the ends of the domain, where the root is 0,
    # were left out because the sign there was undecided
    from sympy_extras.sets.sets import union
    found = solve(sqrt(x**2 + 3*x - 2) <= 2 - x, x, domain=Reals)
    low, high = -sqrt(17)/2 - Rational(3, 2), sqrt(17)/2 - Rational(3, 2)
    assert found == union(interval(-oo, low), interval(high, Rational(6, 7)))
    for end in (low, high):
        assert found.contains(end) is true


def test_generic_roots_of_cubics_and_quartics_have_the_cases_of_their_formulas() -> None:
    # the bug: solve(x**3 + (2 - a - b)*x + 5 - 3*a + 2*b, x) was Cardano's roots alone, nan at a = 4,
    # b = -2 where the equation is x**3 = 11; solve(x**4 + 2*a*x - 3, x) Ferrari's, nan at a = 0
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.core import Integer
    cubic = solve(x**3 + (2 - a - b)*x + 5 - 3*a + 2*b, x)
    rule: dict[Basic, Basic] = {a: Integer(4), b: Integer(-2)}
    at_point = cubic._xreplace_evaluated(rule)
    assert isinstance(at_point, FiniteSet) and len(at_point.args) == 3, at_point
    for r in at_point.args:
        z = reliable_complex(as_expr(r), 20)
        assert z is not None and abs(z**3 - 11) < 1e-9
    quartic = solve(x**4 + 2*a*x - 3, x)
    at_zero = quartic._xreplace_evaluated({a: Integer(0)})
    assert isinstance(at_zero, FiniteSet) and len(at_zero.args) == 4, at_zero
    for r in at_zero.args:
        z = reliable_complex(as_expr(r), 20)
        assert z is not None and abs(z**4 - 3) < 1e-9


def _exceeds(p: Fraction, q: Fraction, r: Fraction) -> bool:
    """Whether sqrt(p) - sqrt(q) - 2*sqrt(r) > -1 for rational p, q, r >= 0, from enclosures of the roots
    by bisection in rational numbers (which must decide it)."""
    def enclosure(v: Fraction) -> tuple[Fraction, Fraction]:
        low, high = Fraction(0), max(Fraction(1), v)
        for _ in range(100):
            middle = (low + high)/2
            if middle*middle <= v:
                low = middle
            else:
                high = middle
        return low, high

    (p0, p1), (q0, q1), (r0, r1) = enclosure(p), enclosure(q), enclosure(r)
    assert p0 - q1 - 2*r1 + 1 > 0 or p1 - q0 - 2*r0 + 1 < 0
    return p0 - q1 - 2*r1 + 1 > 0


def test_sums_of_square_roots_in_inequalities() -> None:
    # the bug: an inequality with two roots of different bases stayed a ConditionSet: sqrt(2*x - 2) -
    # sqrt(3*x + 4) - 2 <= 0 holds wherever it is defined, x >= 1; the roots are now isolated and
    # squared under the conditions of their signs (the roots as variables projected away)
    assert solve(sqrt(2*x - 2) - sqrt(3*x + 4) - 2 <= 0, x, domain=Reals) == interval(1, oo)
    assert solve(sqrt(x + 5) - sqrt(x) > 1, x, domain=Reals) == interval(0, 4, False, True)
    f = sqrt(x**2 + 1) - sqrt(x) - 2*sqrt(3 - x) > -1
    found = solve(f, x, domain=Reals)
    assert not found.has(ConditionSet), found
    for k in range(-20, 41):
        v = Fraction(k, 10)
        defined = v >= 0 and v <= 3
        holds = defined and _exceeds(v**2 + 1, v, 3 - v)
        assert (found.contains(Rational(v.numerator, v.denominator)) is true) == bool(holds), v


def test_unsolved_condition_sets_are_met_with_the_domain_of_their_condition() -> None:
    # the bug: under the rule 'formula' the alternative with the root was left as
    # ConditionSet(x, x*cos(x)**3 - sqrt(x + 2) + exp(x) < 0, Interval.open(-oo, -3)) beside the one on
    # (-3, oo), where sqrt(x + 2) is not even real
    f = (sqrt(x + 2) - x*cos(x)**3 - exp(x) > 0) | (1/(x + 3) > 1)
    found = solve(f, x, domain=Reals)
    assert isinstance(found, ConditionSet) and found.base_set == interval(-2, oo), found
    branch = solve(f, x, domain=Reals, domain_rule='branch')
    assert branch.contains(Rational(-5, 2)) is true and branch.contains(-4) is not true, branch
    from sympy_extras.core.logic import false
    assert not any(isinstance(part, ConditionSet) and part.base_set.contains(-4) is not false
                   for part in (branch.args if isinstance(branch, Union) else (branch,))), branch


def test_square_roots_in_two_unknowns() -> None:
    # the bug: roots of polynomials which are not linear in two unknowns raised NotImplementedError;
    # the roots are now variables projected away by the cylindrical decomposition
    from typing import Callable

    # (exact: sqrt(2)*sqrt(-x) > 2*y - 3 and sqrt(x*y - 1) < 3*x + 1 squared under their signs)
    def holds_f(u: Fraction, v: Fraction) -> bool:
        return u <= 0 and -3*u*v + 3*v**2 + 2 >= 0 and (2*v - 3 < 0 or -2*u > (2*v - 3)**2)

    def holds_g(u: Fraction, v: Fraction) -> bool:
        return u*v - 1 >= 0 and 3*u + 1 > 0 and u*v - 1 < (3*u + 1)**2 and (v - 1 >= 0 or 3*u - v - 2 <= 0)

    f = (-3*x*y + 3*y**2 + 2 >= 0) & (-2*y + sqrt(2)*sqrt(-x) + 3 > 0)
    g = (-3*x + sqrt(x*y - 1) - 1 < 0) & ((y - 1 >= 0) | (3*x - y - 2 <= 0))
    def member(s: Basic, point: tuple[Rational, Rational]) -> bool:
        if isinstance(s, Union):
            return any(member(part, point) for part in s.args)
        if isinstance(s, PointSet):
            return any(p.args == point for p in s.args if isinstance(p, Tuple))
        assert isinstance(s, ConditionSet), s
        truth = s.condition._xreplace_evaluated({x: point[0], y: point[1]})
        assert isinstance(truth, (BooleanTrue, BooleanFalse)), truth
        return truth is true

    cases: list[tuple[Boolean, Callable[[Fraction, Fraction], bool]]] = [(f, holds_f), (g, holds_g)]
    for formula, holds in cases:
        found = solve(formula, [x, y], domain=Reals)
        for i in range(-6, 7):
            for j in range(-6, 7):
                u, v = Fraction(i, 2), Fraction(j, 2)
                point = (Rational(u.numerator, u.denominator), Rational(v.numerator, v.denominator))
                assert member(found, point) == holds(u, v), (formula, u, v)


def test_logarithms_cancelled_by_expansion_keep_their_domain() -> None:
    # sympy/sympy#31254: the polynomial translation expanded log(x) - log(2*x) + log(2) to 0, so the whole
    # real line was returned over the reals; over the complex numbers EmptySet
    from sympy_extras.assumptions.facts import to_polynomial
    from sympy_extras.sets.sets import complement
    f = log(x) - log(2*x) + log(2)
    assert to_polynomial(Eq(f, 0), {x}) is None
    assert solve(f, x, domain=Reals) == interval(0, oo, True, True)
    xr = Symbol('x', real=True)
    assert solve(f.subs(x, xr), xr) == interval(0, oo, True, True)
    assert solve(f, x) == complement(Complexes, FiniteSet(0))
    g = log(2*x) - log(x) - log(2) + x + 1
    assert solve(g, x, domain=Reals) == EmptySet
    assert solve(g, x) == FiniteSet(-1)
