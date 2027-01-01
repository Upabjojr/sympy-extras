"""The solvers round and the findings of SymPy #32180 and #32183 in the Rust
port against the Python: inequalities with rounding functions, logarithms and
extrema (``solvers/inequalities_*.py``), the equations over the complex
numbers of ``solvers/solveset.py``, sets (images, condition sets, intervals
with ends equal by value, bounds of unions), ranges of monotone functions and
the simplification of relations with an infinite coefficient, on the inputs of
the regression tests ``solvers/tests/test_solvers_round_IN.py``,
``sets/tests/test_sympy_issue_32183_{A,B,c}.py``,
``assumptions/tests/test_sympy_issue_32183_c.py`` and
``{assumptions,logic}/tests/test_sympy_issue_32180_c.py``."""
from __future__ import annotations

import random
import re
from itertools import product
from typing import Callable, Final, Optional, Union

import pytest

from sympy_extras.assumptions.analysis import decide_relational, signs_multivariate
from sympy_extras.assumptions.facts import Facts
from sympy_extras.assumptions.intervals import Box, Openness, corner_signs, monotone_range
from sympy_extras.assumptions.refine import simplify_relational
from sympy_extras.core import (And, Derivative, Eq, Expr, Function, Gt, I, Integer, Lt, Mod, Ne, Rational, Symbol, Tuple,
                               oo, pi, sqrt)
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import as_expr
from sympy_extras.core.logic import Boolean, to_boolean
from sympy_extras.core.relational import Relational
from sympy_extras.functions import (Abs, Max, Min, acos, acot, arg, asin, atan, ceiling, cos, cosh, exp, floor, frac, log,
                                    sin, sinh, tan, tanh)
from sympy_extras.logic.boolsimp import simplify_boolean
from sympy_extras.sets import (Complexes, EmptySet, ImageSet, Integers, Intersection, Interval, Naturals, Naturals0, Reals,
                               Set, complement, condition_set, finite_set, image_set, intersection, interval, point_set,
                               product_set, set_of_sets, union)
from sympy_extras.solvers import inequalities as entry
from sympy_extras.solvers.inequalities_cases import solve_by_cases_of_extrema, solve_by_constant_pieces
from sympy_extras.solvers.inequalities_floor import solve_floor_relations
from sympy_extras.solvers.inequalities_integers import (IntegerRange, integer_bounds, integer_points, integer_ranges,
                                                        range_set, solve_over_integers, tightened_over_integers)
from sympy_extras.solvers.inequalities_logarithmic import solve_by_combined_logarithms, solve_by_logarithms
from sympy_extras.solvers.solveset import solveset

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE: Final[Symbol] = Symbol('NONE')
x = Symbol('x', real=True)
u, v, w, z = Symbol('u'), Symbol('v'), Symbol('w'), Symbol('z')
a, b, m, n = Symbol('a'), Symbol('b'), Symbol('m'), Symbol('n')
r, s = Symbol('r', real=True), Symbol('s', real=True)
R = Rational
half = Rational(1, 2)
Answer = Union[Basic, bool, None]


def _text(f: Callable[[], Answer]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _call(name: str, *args: Basic) -> Answer:
    found = rc.logic_call(name, list(args))
    assert found is None or isinstance(found, (Basic, bool))
    return found


def _or_none(found: Optional[Basic]) -> Basic:
    return NONE if found is None else found


def _points(found: Set) -> list[str]:
    """The members of the families for small parameters (the other symbols at
    fixed numbers), in a fixed order: which of ``2*_n*pi + s`` and
    ``-2*_n*pi + s`` the Python writes depends on the hash seed."""
    at: dict[Basic, Basic] = {s: Rational(2 * i + 3, 7)
                              for i, s in enumerate(sorted(found.free_symbols, key=lambda s: s.name))}
    points: set[str] = set()
    for family in found.atoms(ImageSet):
        assert isinstance(family, ImageSet)
        for n in range(-6, 7):
            rule: dict[Basic, Basic] = dict(at)
            rule.update({v: Integer(n) for v in family.variables})
            member = family.image.xreplace(rule)
            values = member.args if isinstance(member, Tuple) else (member,)
            numbers = [complex(as_expr(v).evalf(20)) for v in values]
            if abs(numbers[0].real) < 15:
                points.add(' '.join(f'{z.real:.9f} {z.imag:.9f}' for z in numbers).replace('-0.000000000', '0.000000000'))
    return sorted(points)


def _agree(rust: Callable[[], Answer], python: Callable[[], Answer], turned: bool = False) -> str:
    """The same text; with ``turned``, families over the integers with the
    same members are the same: the Python writes ``2*_n*pi + c`` or
    ``-2*_n*pi + c`` after the order of its sets, which depends on the hash
    seed."""
    text, expected = _text(rust), _text(python)
    if turned and text != expected:
        found, wanted = rust(), python()
        assert isinstance(found, Set) and isinstance(wanted, Set), (text, expected)
        assert len(found.args) == len(wanted.args) and found.atoms(ImageSet) and _points(found) == _points(wanted), (
            text, expected)
        return text
    assert text == expected
    return text


def _ids(value: object) -> str:
    return str(value)


# ---------------------------------------------------------------------------
# inequalities in one unknown

Method = Callable[[Boolean, Symbol], Optional[Set]]
METHODS: dict[str, Method] = {
    'floor': solve_floor_relations, 'extrema': solve_by_cases_of_extrema, 'constant_pieces': solve_by_constant_pieces,
    'logarithms': solve_by_logarithms, 'combined_logarithms': solve_by_combined_logarithms,
    'unsolved': entry.solve_unsolved_univariate}

FLOORS: list[Boolean] = [
    floor(x)**2 - 3*floor(x) + 2 <= 0, Eq(floor(x), 2), Ne(floor(x), 0), Eq(floor(log(x)), 0), Eq(floor(sqrt(x)), 2),
    1/floor(x) > R(1, 3), floor(x)**2 < 2*floor(x) + 3, floor(x/pi) > 1, x - floor(x) < half, floor(x) > x - R(1, 3),
    Mod(x, 3) < 1, frac(x) > half, ceiling(x) - floor(x) > 0, floor(x) + floor(-x) < 0, frac(x + half) > R(3, 4),
    Eq(floor(2*x) - 2*floor(x), 1), Mod(2*x, 3) >= 1, floor(x) > x/2, floor(x) > x/2 + R(1, 4), x*floor(x) < 3,
    x + floor(x) > R(5, 2), Eq(x, 2*floor(x) + half), floor(x) < -x, floor(x/3) + floor(x/2) < 2,
    (x >= 4) | (frac(x) < R(1, 4)), frac(x) < frac(2*x), floor(x)*frac(x) < half, floor(x) > a, x**2 > 1]


@pytest.mark.parametrize('formula', FLOORS, ids=_ids)
def test_floor_relations(formula: Boolean) -> None:
    _agree(lambda: _call('inequalities', Symbol('floor'), formula, x), lambda: _or_none(solve_floor_relations(formula, x)))


def test_floor_relations_known() -> None:
    known = {0: 'Interval.Ropen(1, 3)', 17: 'Interval(1, oo)', 19: 'Interval.open(-3/2, 2)', 26: 'NONE', 27: 'NONE',
             8: 'ConditionSet(x, Contains(Mod(x, 1), Interval.Ropen(0, 1/2)), Reals)'}
    for index, text in known.items():
        assert str(_call('inequalities', Symbol('floor'), FLOORS[index], x)) == text


OTHERS: list[tuple[str, Boolean]] = [
    ('logarithms', 2**x > 3**x), ('logarithms', x**x > 1), ('logarithms', x**x <= 1), ('logarithms', Abs(x)**x > 1),
    ('logarithms', 2**x*3**(2*x) < 6**(x + 1)), ('logarithms', x**2 > 1),
    ('combined_logarithms', log(x, 2) + log(x - 2, 2) < 3), ('combined_logarithms', 2*log(x) - log(x + 6) >= 0),
    ('combined_logarithms', log(x) + log(1 - x) < log(R(3, 16))), ('combined_logarithms', log(x) < 1),
    ('extrema', Max(x, 1/x) > 2), ('extrema', Min(sin(x), cos(x)) > 0), ('extrema', Max(x**2, 2 - x, 1) <= 4),
    ('extrema', x > 1), ('constant_pieces', atan(x) + atan(1/x) > 0), ('constant_pieces', Eq(asin(x) + acos(x), pi/2)),
    ('constant_pieces', Eq(atan(x) - atan((x - 1)/(x + 1)), pi/4)),
    ('constant_pieces', atan(x) - atan((x - 1)/(x + 1)) < 0), ('constant_pieces', atan(x) + acot(x) > 0),
    ('constant_pieces', x**2 > 1), ('unsolved', floor(x)**2 - 3*floor(x) + 2 <= 0), ('unsolved', x**2 > 1)]


@pytest.mark.parametrize('name,formula', OTHERS, ids=_ids)
def test_methods(name: str, formula: Boolean) -> None:
    method = METHODS[name]
    _agree(lambda: _call('inequalities', Symbol(name), formula, x), lambda: _or_none(method(formula, x)))


SETS: list[tuple[Boolean, Symbol, Optional[Set]]] = [
    (floor(u) > u/2, u, None), (log(u, 2) + log(u - 2, 2) < 3, u, None), (u**2 < 10, u, Integers),
    (2**u < 100, u, Integers), (u**2 - 5*u + 6 > 0, u, Integers), (frac(u) > half, u, None), (2**u > 3**u, u, None),
    (Max(u, 1/u) > 2, u, None), (atan(u) + atan(1/u) > 0, u, None), (Min(sin(x), cos(x)) > 0, x, None),
    (u**2 < 4, u, None)]


@pytest.mark.parametrize('formula,unknown,domain', SETS, ids=_ids)
def test_inequality_set(formula: Boolean, unknown: Symbol, domain: Optional[Set]) -> None:
    extra = [] if domain is None else [domain]
    where = Reals if domain is None else domain
    _agree(lambda: _call('inequalities', Symbol('set'), formula, unknown, *extra),
           lambda: entry.inequality_set(formula, unknown, where))


def test_entry_points() -> None:
    for formula in (floor(u) > u/2, 2**u > 3**u, log(u) + log(u - 1) > 1, u**2 > 1, floor(u) > v):
        _agree(lambda: _call('inequalities', Symbol('is_unsolved'), formula, u),
               lambda: to_boolean(entry.unsolved_by_solve(formula, u)))
    for solved in (condition_set(x, Min(sin(x), cos(x)) > 0, Reals), interval(0, 1),
                   entry.inequality_set(frac(x) > half, x)):
        _agree(lambda: _call('inequalities', Symbol('is_solved'), solved),
               lambda: to_boolean(entry.is_solved(solved)))
    for statement in (Abs(u - 1) + Abs(u + 2) < 5, sin(u) > 0, u**2 < 4):
        _agree(lambda: _call('inequalities', Symbol('univariate'), statement, u),
               lambda: entry.solve_univariate_inequality(statement, u))
    systems: list[tuple[list[Boolean], list[Symbol]]] = [([u**2 < 4, u > 1], []),
                                                         ([u + v < 1, u > 0, v > 0], [u, v])]
    for statements, unknowns in systems:
        _agree(lambda: _call('inequalities', Symbol('reduce'), Tuple(*statements), Tuple(*unknowns)),
               lambda: entry.reduce_inequalities(statements, unknowns))


# ---------------------------------------------------------------------------
# the integers of a set

def _pair(bounds: IntegerRange) -> Basic:
    return Tuple(*[NONE if k is None else Integer(k) for k in bounds])


def test_integer_bounds_and_points() -> None:
    for s_ in (Interval(-sqrt(10), sqrt(10), True, True), Interval(R(5, 2), oo, True, True),
               Interval(-oo, 2*log(10)/log(2), True, True), Interval(log(10), exp(Integer(2)), True, False),
               Interval(2, 5, True, True), Interval(2, 5), Interval(R(1, 3), R(2, 3)), Interval(r, 5),
               Interval(log(8)/log(2), 5, True, False)):
        bounds = integer_bounds(s_)
        _agree(lambda: _call('inequalities', Symbol('integer_bounds'), s_),
               lambda: NONE if bounds is None else _pair(bounds))
    sets: list[Set] = [
        intersection(Integers, Interval(-sqrt(10), sqrt(10), True, True)),
        intersection(Integers, Interval(-oo, 2*log(10)/log(2), True, True)),
        union(intersection(Integers, Interval(-oo, 2, True, True)), intersection(Integers, Interval(3, oo, True, True))),
        intersection(Integers, Interval(r, oo, True, True)), complement(Integers, finite_set(0, 3)),
        union(finite_set(1, 2), intersection(Integers, Interval(3, 10))), EmptySet, Integers, interval(0, 1)]
    for s_2 in sets:
        _agree(lambda: _call('inequalities', Symbol('integer_points'), s_2), lambda: integer_points(s_2))
        ranges = integer_ranges(s_2)
        _agree(lambda: _call('inequalities', Symbol('integer_ranges'), s_2),
               lambda: NONE if ranges is None else Tuple(*[_pair(p) for p in ranges]))
    spans: list[IntegerRange] = [(None, None), (4, 2), (1, 3), (None, 7), (0, 5000)]
    for span in spans:
        low, high = _pair(span).args
        _agree(lambda: _call('inequalities', Symbol('range_set'), low, high), lambda: range_set(span))


def test_regions_over_the_integers() -> None:
    cases: list[tuple[Boolean, list[Symbol]]] = [
        ((u > 0) & (v > 0) & (u*v < 6), [u, v]), ((u > 0) & (v > 0) & (w > 0) & (u + v + w < 5), [u, v, w]),
        (u**3 < 30, [u]), (2**u < 10, [u]), (u*v < 1, [u]), (u/2 - R(1, 3) > 0, [u])]
    for formula, unknowns in cases:
        _agree(lambda: _call('inequalities', Symbol('tightened'), formula, Tuple(*unknowns)),
               lambda: _or_none(tightened_over_integers(formula, unknowns)))
        _agree(lambda: _call('inequalities', Symbol('over_integers'), formula, Tuple(*unknowns)),
               lambda: _or_none(solve_over_integers(formula, unknowns)))


# ---------------------------------------------------------------------------
# solveset

EQUATIONS: list[tuple[Basic, Set]] = [
    (Eq(tan(u + I), tan(1 + I)), Complexes), (Eq(cos(u + I), cos(I)), Complexes), (Eq(exp(u), exp(I)), Complexes),
    (Eq(tanh(u), tanh(Integer(1))), Complexes), (Eq(sinh(u), sinh(Integer(2))), Complexes),
    (Eq(sin(u), cos(u)), Complexes), (Eq(tan(u), I), Complexes), (Eq(u + exp(u), 2), Complexes),
    (Eq(log(u) + log(R(5, 2) - u), 0), Complexes), (Eq(log(u), log(2*u - 1)), Complexes), (Eq(sqrt(u), a), Complexes),
    # arguments which are not real over the reals, and the last fallback in exponentials
    (Eq(cos(u + I), cos(I)), Reals), (Eq(sin(u + 2*I), sin(2*I)), Reals), (Eq(cosh(u + I), cosh(I)), Reals),
    (Eq(2*exp(u) + 3*u, -1), Complexes), (Eq(sin(u) + cos(u), exp(I*u)), Complexes)]


@pytest.mark.parametrize('equation,domain', EQUATIONS, ids=_ids)
def test_solveset(equation: Basic, domain: Set) -> None:
    assert isinstance(equation, Relational)
    _agree(lambda: _call('transcendental', Symbol('solveset'), equation, u, domain),
           lambda: solveset(equation, u, domain), turned=True)


# ---------------------------------------------------------------------------
# sets

def test_image_sets() -> None:
    boxes = product_set(finite_set(1, 2), finite_set(5, 6))
    cases: list[tuple[Tuple, Expr, list[Set]]] = [
        (Tuple(Tuple(u, v)), u, [boxes]), (Tuple(Tuple(u, v)), v, [boxes]),
        (Tuple(Tuple(u, v)), u, [product_set(interval(0, 1), interval(5, 6))]),
        (Tuple(Tuple(u, v)), u, [product_set(Integers, Naturals)]), (Tuple(u, v), u, [Integers, Naturals]),
        (Tuple(u, v), v, [interval(0, 1), finite_set(3)]),
        (Tuple(Tuple(u, v)), u + v, [point_set((1, 2), (3, 5), (-2, 4))]),
        (Tuple(Tuple(u, v), z), u*z, [product_set(finite_set(1, 2), finite_set(0)), finite_set(3, 4)]),
        (Tuple(Tuple(u, v), z), u*z, [point_set((1, 0), (2, 0)), finite_set(3, 4)]),
        (Tuple(Tuple(u, Tuple(v, z))), u + v*z, [point_set(Tuple(1, Tuple(2, 3)), Tuple(4, Tuple(5, 6)))]),
        (Tuple(Tuple(u, v)), v, [union(product_set(interval(0, 1), finite_set(7)),
                                       product_set(interval(2, 3), finite_set(8)))]),
        (Tuple(Tuple(u, v)), u, [EmptySet]), (Tuple(u, v), u, [interval(0, 1), EmptySet]),
        (Tuple(u, v), u, [interval(0, 1), interval(0, r)]), (Tuple(u), u**2, [EmptySet]),
        (Tuple(Tuple(u, v)), u, [product_set(Integers, Integers, Integers)]),
        (Tuple(Tuple(u, v)), u, [point_set((1, 2, 3))]),
        (Tuple(Tuple(u, v)), u, [ImageSet(Tuple(z), Tuple(z, z), Integers)]),
        (Tuple(Integer(1)), u, [interval(0, 1)])]
    for signature, image, bases in cases:
        _agree(lambda: _call('image_set', signature, image, *bases), lambda: image_set(signature, image, *bases))


def test_membership_in_image_sets() -> None:
    pairs_of_integers = ImageSet(Tuple(a, b), Tuple(a, b), Integers, Integers)
    cases: list[tuple[Set, Union[Expr, Tuple]]] = [
        (ImageSet(Tuple(a, b), a, Integers, Integers), Tuple(1, 2)), (pairs_of_integers, Tuple(Tuple(1, 2), 3)),
        (pairs_of_integers, Tuple(finite_set(1), 3)), (pairs_of_integers, Tuple(1, 3)),
        (ImageSet(Tuple(a, b), Tuple(a + 1, b), interval(0, 1), Integers), Tuple(Tuple(1, 2), 3)),
        (ImageSet(Tuple(a, b), Tuple(a, b), point_set((1, 2)), Integers), Tuple(Tuple(1, 2), 3)),
        (ImageSet(Tuple(a, b), Tuple(a, b), set_of_sets(finite_set(1)), Integers), Tuple(finite_set(1), 3)),
        (ImageSet(Tuple(u, v), u, Integers, EmptySet), Integer(3)),
        (ImageSet(Tuple(u, v), Tuple(u, Integer(1)), Integers, EmptySet), Tuple(3, 1))]
    for s_, point in cases:
        _agree(lambda: _call('contains', point, s_), lambda: s_.contains(point))
    empty = ImageSet(Tuple(u, v), u, Integers, EmptySet)
    _agree(lambda: _call('is_empty', empty), lambda: empty.is_empty)


def test_substitution_keeps_the_bound_variables() -> None:
    squares = image_set(n, n**2, Naturals)
    outer = image_set(v, v + n, squares)
    below = condition_set(u, u < v, Reals)
    cases: list[tuple[Set, Expr, Expr]] = [
        (squares, n, Integer(10)), (outer, n, Integer(10)), (outer, v, Integer(3)),
        (image_set(n, n*v, Naturals), n, v), (image_set(n, n**2 + n, interval(0, n)), n, Integer(1)),
        (image_set(n, n**2 + v, Naturals), n**2, z), (image_set(n, n**2 + n, interval(0, n)), n, m),
        (image_set(n, n**2 + v, Naturals), v, Integer(1)), (below, u, v), (below, u, m), (below, v, Integer(2)),
        (condition_set(n, n > 0, interval(-1, n)), n, Integer(1)),
        (condition_set(u, u < 2, finite_set(1, 3, v)), v, I)]
    for s_, old, new in cases:
        _agree(lambda: _call('series', Symbol('subs'), s_, old, new), lambda: s_.subs(old, new))


def test_undefined_function_as_the_unknown() -> None:
    f = Function('f')(u)
    assert isinstance(f, Expr)
    conditions: list[tuple[Boolean, Set]] = [(f < 1, Reals), (f < 1, finite_set(0, 2)), (f < u, Reals),
                                             (Derivative(f, u) < 1, Reals)]
    for condition, base in conditions:
        _agree(lambda: _call('condition_set', f, condition, base), lambda: condition_set(f, condition, base))
    found = condition_set(f, f < u, Reals)
    for point in (Integer(0), Integer(2), I):
        _agree(lambda: _call('contains', point, found), lambda: found.contains(point))


A5, B5 = (1 + sqrt(2))**2, 3 + 2*sqrt(2)
FORMS: list[tuple[Expr, int]] = [(Integer(0), 0), (Integer(2), 2), ((sqrt(3) - 1)*(sqrt(3) + 1), 2), (A5, 5), (B5, 5),
                                 (sqrt(17 + 12*sqrt(2)), 5), (Integer(9), 9)]


def _interval(start: Expr, end: Expr, left_open: bool, right_open: bool) -> tuple[Basic, ...]:
    return (start, end, to_boolean(left_open), to_boolean(right_open))


def test_intervals_with_ends_equal_by_value() -> None:
    ends = [(p, q, lo, ro) for (p, i), (q, j) in product(FORMS, FORMS) if i <= j
            for lo, ro in product((False, True), repeat=2)]
    for p, q, lo, ro in ends:
        _agree(lambda: _call('interval', *_interval(p, q, lo, ro)), lambda: interval(p, q, lo, ro))
    rng = random.Random(3)
    for _ in range(25):
        s1, s2 = interval(*rng.choice(ends)), interval(*rng.choice(ends))
        _agree(lambda: _call('union', s1, s2), lambda: union(s1, s2))
        _agree(lambda: _call('intersection', s1, s2), lambda: intersection(s1, s2))
        _agree(lambda: _call('complement', s1, s2), lambda: complement(s1, s2))
        for point, _value in FORMS + [(Integer(1), 1), (Integer(10), 10)]:
            _agree(lambda: _call('contains', point, s1), lambda: s1.contains(point))


def test_bounds_and_measures() -> None:
    sets: list[Set] = [union(interval(0, 1), interval(5, r)), union(interval(r, 1), interval(5, 6)),
                       union(interval(0, 1), interval(5, r, True)), union(interval(0, r), interval(0, 3)), interval(0, r),
                       interval(r, s, True), interval(r, r + 1), interval(A5, B5)]
    ends: list[Expr] = [Integer(0), Integer(1), Integer(3), r, s]
    rng = random.Random(7)
    for _ in range(25):
        sets.append(union(*[interval(rng.choice(ends), rng.choice(ends), rng.random() < 0.5, rng.random() < 0.5)
                            for _ in range(rng.randint(2, 3))]))
    for s_ in sets:
        _agree(lambda: _call('inf', s_), lambda: s_.inf)
        _agree(lambda: _call('sup', s_), lambda: s_.sup)
        if isinstance(s_, Interval):
            closed = s_
            _agree(lambda: _call('measure', closed), lambda: closed.measure)
        _agree(lambda: _call('is_empty', s_), lambda: s_.is_empty)


def test_relations_of_the_sets_of_integers() -> None:
    for s_ in (Integers, Naturals, Naturals0, union(Integers, finite_set(half)), Intersection(Naturals, Interval(-3, 2)),
               complement(Integers, Naturals0)):
        _agree(lambda: _call('as_relational', s_, u), lambda: s_.as_relational(u))


def test_subsets_of_products() -> None:
    p = product_set(interval(r, s), finite_set(1))
    cases: list[tuple[Set, Set]] = [
        (p, point_set((1, 1))), (product_set(intersection(Naturals, interval(0, r)), finite_set(1)), point_set((5, 1))),
        (product_set(finite_set(1, 2), finite_set(3)), point_set((1, 3), (2, 3))),
        (product_set(finite_set(1, 2), finite_set(3)), point_set((1, 3)))]
    for s1, s2 in cases:
        _agree(lambda: _call('is_subset', s1, s2), lambda: s1.is_subset(s2))


# ---------------------------------------------------------------------------
# ranges of monotone functions

def _ranges(e: Expr, box: Box, openness: Openness) -> None:
    bx = Tuple(*[Tuple(k, lo, hi) for k, (lo, hi) in box.items()])
    opened = Tuple(*[Tuple(k, to_boolean(lo), to_boolean(hi)) for k, (lo, hi) in openness.items()])
    _agree(lambda: _call('intervals', Symbol('monotone_range'), e, bx, opened),
           lambda: _or_none(monotone_range(e, box, openness)))

    def signs() -> Basic:
        found = corner_signs(e, box, openness)
        return NONE if found is None else Tuple(*[Integer(k) for k in sorted(found)])
    _agree(lambda: _call('intervals', Symbol('corner_signs'), e, bx, opened), signs)


def test_products_of_intervals() -> None:
    ends = [(p, q) for p in range(-1, 2) for q in range(-1, 2) if p < q]
    for (p, q), (i, j) in product(ends, ends):
        box: Box = {u: (Integer(p), Integer(q)), v: (Integer(i), Integer(j))}
        for ul, ur, vl, vr in product([False, True], repeat=4):
            _ranges(u*v, box, {u: (ul, ur), v: (vl, vr)})
    _ranges(exp(-u)*v, {u: (Integer(0), oo), v: (Integer(1), Integer(2))}, {u: (False, True), v: (False, False)})


def test_functions_with_a_jump_or_a_pole() -> None:
    closed: Openness = {r: (False, False)}
    box: Box = {r: (Integer(-1), Integer(1))}
    for e in (acot(r), acot(r) - half, arg(r), atan(r), exp(r), r**3):
        _ranges(e, box, closed)
    _ranges(tan(r), {r: (Integer(1), Integer(2))}, closed)
    _ranges(tan(r), {r: (Integer(0), Integer(1))}, closed)
    _ranges(floor(r), {r: (Integer(0), Integer(2))}, closed)
    facts: list[Boolean] = [r >= -1, r <= 1, s >= 0, s <= R(1, 10)]

    def decided() -> Basic:
        found = decide_relational(Gt(acot(r) + s, 0), Facts(facts))
        return NONE if found is None else to_boolean(found)
    assert _agree(lambda: _call('analysis', Symbol('decide'), Gt(acot(r) + s, 0), Tuple(*facts)), decided) != 'True'
    on_box: list[Boolean] = [u >= 0, u <= 1, v >= 0, v < 1]

    def signs() -> Basic:
        found = signs_multivariate(u*v - 1, [u, v], Facts(on_box))
        return NONE if found is None else Tuple(*[Integer(k) for k in sorted(found)])
    _agree(lambda: _call('analysis', Symbol('signs_multivariate'), u*v - 1, Tuple(u, v), Tuple(*on_box)), signs)


# ---------------------------------------------------------------------------
# simplification of relations

def test_relations_with_an_infinite_coefficient() -> None:
    y = Symbol('y', real=True)
    extended = Symbol('t', extended_real=True)
    relations: list[Basic] = [Eq(oo*x, oo), Ne(oo*x, oo), Eq(oo*(x - 1), oo), Eq(-oo*x, -oo), Eq(oo*x, oo*y), Eq(oo*x, 1),
                              Ne(oo*x, 1), Eq(oo*x, extended), Eq(2*x, 4)]
    for e in relations:
        assert isinstance(e, Relational)
        _agree(lambda: _call('simplify_relational', e), lambda: simplify_relational(e, 1.7, False, False, True))
    k = Symbol('n', integer=True)
    formulas: list[Boolean] = [
        And(Gt(y, 1), Eq(oo*x, 1)), And(Gt(y, 1), Eq(oo*x + 1, 0)), And(Eq(x, 0), Gt(1/x, 1)),
        And(Eq(x, -1), Lt(sqrt(x), y)), And(Eq(x, 0), Gt(sin(1/x), y)), And(Gt(y, 1), Eq(sqrt(2)*k, 2))]
    for f in formulas:
        _agree(lambda: _call('simplify_boolean', f), lambda: simplify_boolean(f))
