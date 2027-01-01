"""The noon round, task ST, in the Rust port against the Python: the images
``a*k + b`` of the integers (the families) with numbers and with parameters,
the lattices, the polynomial images, the named sets and the condition sets with
parameters. The regression tests of the Python,
``sets/tests/test_noon_ST.py``, which check every answer against the definition
of the set, are run with the functions of the port, and the answers of the two
are compared on the pairs of a list of sets (the methods of the sets, which
those tests call on Python objects, are only compared here). The solvers' tests
which the round changed (``test_solveset_native``, ``test_solvers_round_SY``,
...) are run on the port by ``test_wave29_solve_agree.py``,
``test_solver_polys_matrices_agree.py`` and ``test_wave31_equations_agree.py``."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Union as TUnion

import pytest

from sympy_extras.core import Eq, I, Integer, Ne, Rational, Symbol, Tuple, mod, oo, pi, sqrt, sympify, zoo
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr
from sympy_extras.core.logic import Boolean, and_, to_boolean
from sympy_extras.functions import cos, exp, log, sin
from sympy_extras.sets import (Complexes, Contains, EmptySet, ImageSet, Integers, Naturals, Naturals0, ProductSet,
                               Rationals, Reals, Set, complement, condition_set, contains, finite_set, image_set,
                               intersection, interval, union)
from sympy_extras.sets.tests import test_noon_ST as known
from sympy_extras.solvers.solveset import solveset

from .conftest import load

rc = load('sympy_extras_rs.core')
k, m, n = Symbol('k'), Symbol('m'), Symbol('n')
a, b, x, y = Symbol('a'), Symbol('b'), Symbol('x'), Symbol('y')
p = Symbol('p', positive=True)

Answer = TUnion[Basic, bool, None]
Variables = TUnion[Symbol, Tuple, tuple[Symbol, ...]]


def _call(name: str, *args: Basic) -> Answer:
    found = rc.logic_call(name, list(args))
    assert found is None or isinstance(found, (Basic, bool))
    return found


def _set(found: Answer) -> Set:
    assert isinstance(found, Set), found
    return found


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python

def rust_image_set(variables: Variables, image: ExprLike, *base_sets: Set) -> Set:
    signature = Tuple(*variables) if isinstance(variables, tuple) else variables
    return _set(_call('image_set', signature, sympify(image), *base_sets))


def rust_contains(element: ExprLike, s: Set) -> Boolean:
    found = _call('contains', sympify(element), s)
    assert isinstance(found, Boolean), found
    return found


def rust_union(*sets: Set) -> Set:
    return _set(_call('union', *sets))


def rust_intersection(*sets: Set) -> Set:
    return _set(_call('intersection', *sets))


def rust_complement(first: Set, second: Set) -> Set:
    return _set(_call('complement', first, second))


def rust_finite_set(*elements: ExprLike) -> Set:
    return _set(_call('finite_set', *[sympify(e) for e in elements]))


def rust_interval(start: ExprLike, end: ExprLike, left_open: bool = False, right_open: bool = False) -> Set:
    return _set(_call('interval', sympify(start), sympify(end), to_boolean(left_open), to_boolean(right_open)))


def rust_condition_set(unknown: Basic, condition: Boolean, base: Set) -> Set:
    return _set(_call('condition_set', unknown, condition, base))


@pytest.mark.parametrize('name', [name for name in vars(known) if name.startswith('test_')])
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for function, port in (('image_set', rust_image_set), ('contains', rust_contains), ('union', rust_union),
                           ('intersection', rust_intersection), ('complement', rust_complement),
                           ('finite_set', rust_finite_set), ('interval', rust_interval),
                           ('condition_set', rust_condition_set)):
        monkeypatch.setattr(known, function, port)
    vars(known)[name]()


# ---------------------------------------------------------------------------
# the answers of the two compared

def _text(f: Callable[[], Answer]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    return re.sub(r'\b_([a-zA-Z]+)_?\d+\b', r'_\1', str(found))


def _agree(rust: Callable[[], Answer], python: Callable[[], Answer], what: object) -> None:
    assert _text(rust) == _text(python), what


def _family(step: ExprLike, offset: ExprLike, base: Set = Integers) -> Set:
    return image_set(k, as_expr(sympify(step))*k + as_expr(sympify(offset)), base)


FAMILIES: Final[list[Set]] = [
    _family(2, 0), _family(2, 1), _family(3, 1), _family(-4, 3), _family(Rational(3, 2), Rational(1, 4)),
    _family(2*pi, 0), _family(pi, pi/2), _family(2*pi*I, log(Integer(2))), _family(sqrt(2), 1), _family(1 + I, I),
    _family(a, 0), _family(2*a, a), _family(a, b), _family(pi/a, 0), _family(2*pi/a, pi/a), _family(p, 1),
    _family(2, 1, Naturals0), _family(a, 1, interval(0, 1)), image_set(k, k**2, Integers),
    image_set(k, k**3 - k, Naturals), image_set((m, n), m + n*I, Integers, Integers),
    image_set((m, n), 2*m + (1 + I)*n + 1, Integers, Integers), image_set((m, n), m + sqrt(2)*n, Integers, Integers)]

OTHERS: Final[list[Set]] = [
    EmptySet, Naturals, Naturals0, Integers, Rationals, Reals, Complexes, interval(0, oo), interval(-oo, 1),
    interval(-3, 7, True, False), interval(0, x), finite_set(0, 1, Rational(1, 2)), finite_set(x, 2),
    condition_set(x, x > a, Reals), condition_set(x, x < b, interval(0, 5)), condition_set(y, Ne(a, 0), Reals),
    condition_set(x, Eq(a, 0), Reals), condition_set(x, Contains(mod(x, 2*pi), interval(0, 1)), Reals),
    condition_set(Tuple(x, y), y < x, ProductSet(Reals, Reals))]

SETS: Final[list[Set]] = FAMILIES + OTHERS


@pytest.mark.parametrize('first', range(len(SETS)))
def test_operations(first: int) -> None:
    one = SETS[first]
    for other in SETS:
        _agree(lambda: _call('intersection', one, other), lambda: intersection(one, other), ('intersection', one, other))
        _agree(lambda: _call('union', one, other), lambda: union(one, other), ('union', one, other))
        _agree(lambda: _call('complement', one, other), lambda: complement(one, other), ('complement', one, other))
        _agree(lambda: _call('is_subset', one, other), lambda: one.is_subset(other), ('is_subset', one, other))


POINTS: Final[list[Expr]] = [
    Integer(0), Integer(1), Integer(4), Integer(-6), Rational(1, 2), pi, 3*pi/2, sqrt(2), 1 + 2*I, I,
    log(Integer(3))/log(Integer(2)), log(Integer(8))/log(Integer(2)), log(Integer(2)) + 4*pi*I, x, a, 2*a + b, 3*pi/a,
    oo, zoo]


@pytest.mark.parametrize('case', range(len(SETS)))
def test_properties(case: int) -> None:
    s = SETS[case]
    for point in POINTS:
        _agree(lambda: _call('contains', point, s), lambda: contains(point, s), (point, s))
    _agree(lambda: _call('is_empty', s), lambda: s.is_empty, s)
    _agree(lambda: _call('is_finite_set', s), lambda: s.is_finite_set, s)
    _agree(lambda: _call('as_relational', s, x), lambda: s.as_relational(x), s)


def test_unions_of_several_families() -> None:
    for parts in ([_family(3, j) for j in range(3)], [_family(2*pi, pi/4 + j*pi/2) for j in range(4)],
                  [_family(6, j) for j in (0, 2, 3, 4)], [_family(4, 0), _family(4, 2), _family(4, 3), Naturals],
                  [_family(a, j*a/3) for j in range(3)], [_family(2, 0), _family(-2, 5), finite_set(1, Rational(1, 2))]):
        _agree(lambda: _call('union', *parts), lambda: union(*parts), parts)


def test_lattices_reduced() -> None:
    images: list[tuple[tuple[Symbol, ...], Expr]] = [
        ((m, n), 2*m + 3*n), ((m, n), 6*m + 4*n + 1), ((m, n), 2*pi*m + 3*pi*n), ((m, n), a*m + 2*a*n + b),
        ((m, n), m*Rational(1, 2) + n*Rational(1, 3)), ((m, n), 3*m), ((k, m, n), k + I*m + 2*n), ((m, n), m*n),
        ((k, m, n), sqrt(2)*k + 2*sqrt(2)*m + n)]
    for variables, image in images:
        _agree(lambda: _call('image_set', Tuple(*variables), image, *[Integers for _ in variables]),
               lambda: image_set(variables, image, *[Integers for _ in variables]), image)


def test_polynomial_images_in_an_interval() -> None:
    for image, base in ((k**2 - 3*k, Integers), (k**2, Naturals), (k**3/2 - 1, Naturals0), (k**2 - 2000*k, Integers),
                        (k**2 + sqrt(2)*k, Integers)):
        s = image_set(k, image, base)
        for region in (interval(-2, 4), interval(0, 10, True, True), interval(sqrt(2), pi), interval(0, oo)):
            _agree(lambda: _call('intersection', s, region), lambda: intersection(s, region), (s, region))


RELATIONS: Final[list[tuple[Boolean, Set]]] = [
    (Eq(sin(x), 0), Reals), (Eq(sin(a*x), 0), Complexes), (Eq(sin(2*x)*cos(x), 0), Reals), (Eq(exp(2*x), 1), Complexes),
    (Eq(cos(x)**2, 1), Reals), (and_(Eq(sin(x), 0), Eq(cos(x), 1)), Reals)]


@pytest.mark.parametrize('case', range(len(RELATIONS)))
def test_solution_sets(case: int) -> None:
    # (the unions of the solvers join the residues: pi*n/a for the zeros of sin(a*x))
    relation, domain = RELATIONS[case]
    _agree(lambda: _call('transcendental', Symbol('solveset'), relation, x, domain),
           lambda: solveset(relation, x, domain), relation)


def test_substitutions() -> None:
    # a parameter put in the conditions of the operations
    c: Final[list[Optional[Set]]] = [
        intersection(_family(a, 0), _family(a, 1)), intersection(_family(2*a, 0), _family(2*a, a)),
        complement(_family(a, b), _family(3*a, b)), intersection(condition_set(x, x > a, Reals), interval(0, x))]
    for s in c:
        assert s is not None
        for value in (Integer(0), Integer(1), Rational(1, 3), Integer(-2), pi):
            _agree(lambda: _call('series', Symbol('subs'), s, a, value), lambda: s.subs(a, value), (s, value))


def test_images_of_empty_sets() -> None:
    empty = ImageSet(Tuple(m, n), m, Integers, EmptySet)
    _agree(lambda: _call('contains', Integer(3), empty), lambda: contains(Integer(3), empty), empty)
    _agree(lambda: _call('is_finite_set', empty), lambda: empty.is_finite_set, empty)
