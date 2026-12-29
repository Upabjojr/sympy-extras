"""The known bugs of batch 34 in the Rust port: ``solveset`` of a bare
expression, the membership of a point or of a set among the facts, the
variable of an image set given as a symbol, and the native finite sets
which ``from_sympy`` makes of SymPy's of several kinds. (The rest of the
batch, Python tuples and sets as arguments, is of Python only.) The results
are compared with those of the Python functions."""
from __future__ import annotations

import pytest
import sympy

from sympy_extras.assumptions.ask import ask
from sympy_extras.assumptions.facts import normalize, to_predicates
from sympy_extras.core import Eq, I, Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.functions import cos, exp, log, sin
from sympy_extras.interop import from_sympy
from sympy_extras.sets import (Complexes, Contains, ImageSet, Integers, Reals, Set, finite_set, image_set, interval,
                               product_set)
from sympy_extras.solvers.solveset import solveset

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
YES, NO = Symbol('yes'), Symbol('no')


def _same(got: Basic, wanted: Basic) -> None:
    assert got == wanted and str(got) == str(wanted), (got, wanted)


EXPRESSIONS: list[tuple[Expr, Set]] = [
    (x**2 - 1, Reals), (x**2 + 1, Complexes), (x**2 - 4, Integers), (x**2 - 1, interval(0, 5)), (x - cos(x), Reals),
    (a*x**2 + x - 1, Complexes), (log(x) - 1, Reals), (sin(I) - x, Complexes), (Integer(0), Reals),
    (Integer(0), Complexes), (Integer(1), Reals), (Rational(3, 2), Integers), (2*x, Reals), (a + 1, Reals)]


@pytest.mark.parametrize('f, domain', EXPRESSIONS, ids=str)
def test_solveset_of_a_bare_expression(f: Expr, domain: Set) -> None:
    for generic in (False, True):
        got = rc.logic_call('transcendental', [Symbol('solveset'), f, x, domain, YES if generic else NO])
        _same(got, solveset(f, x, domain, generic=generic))


def test_solveset_of_a_symbol() -> None:
    # a symbol is an expression, hence the equation symbol = 0, as in SymPy; Python's solveset takes it for a formula
    # (its Symbol is a Boolean too) and gives ConditionSet(x, x, Reals): the answers are compared with those of Eq
    for f in (x, a):
        _same(rc.logic_call('transcendental', [Symbol('solveset'), f, x, Reals, NO]), solveset(Eq(f, 0), x, Reals))


def test_solveset_of_a_periodic_expression() -> None:
    # (the dummy of the image is new at each call)
    got = rc.logic_call('transcendental', [Symbol('solveset'), exp(x) - 1, x, Complexes, NO])
    wanted = solveset(exp(x) - 1, x, Complexes)
    assert isinstance(got, ImageSet) and isinstance(wanted, ImageSet)
    assert got.base_sets == wanted.base_sets and isinstance(got.image, Expr) and isinstance(wanted.image, Expr)
    for k in (-1, 0, 2):
        _same(got.image.subs(got.variables[0], Integer(k)), wanted.image.subs(wanted.variables[0], Integer(k)))


def test_solveset_of_truth_values_and_of_a_set() -> None:
    for truth in (true, false):
        _same(rc.logic_call('transcendental', [Symbol('solveset'), truth, x, Reals, NO]), solveset(truth, x, Reals))
    with pytest.raises(TypeError):
        rc.logic_call('transcendental', [Symbol('solveset'), Reals, x, Reals, NO])


POINT = Contains(Tuple(x, 1), product_set(Reals, Reals))
MEMBERSHIPS: list[Boolean] = [POINT, POINT & (x > 0), POINT | (x > 1), ~POINT,
                              Contains(finite_set(1), finite_set(finite_set(1))),
                              Contains(Tuple(x, 2), finite_set((1, 2), (3, 4))), Contains(x, finite_set(1, 2)) & POINT]


@pytest.mark.parametrize('f', MEMBERSHIPS, ids=str)
def test_membership_of_a_point_is_an_atom(f: Boolean) -> None:
    _same(rc.logic_call('facts', [Symbol('normalize'), f]), normalize(f))
    wanted = to_predicates(f)
    got = rc.logic_call('facts', [Symbol('to_predicates'), f])
    _same(got, Tuple() if wanted is None else wanted)


def test_facts_beside_a_point_decide() -> None:
    assert ask(x > 0, POINT & (x > 1)) is True
    facts = rc.logic_call('facts', [Symbol('facts'), Tuple(POINT & (x > 0)), Tuple(), Tuple()])
    assert isinstance(facts, Tuple) and isinstance(facts.args[1], Tuple)
    assert POINT in facts.args[1].args and (x > 0) in facts.args[1].args


def test_image_set_of_a_symbol() -> None:
    for image, base in ((x**2, interval(0, 2)), (Tuple(x, 2*x), finite_set(1)), (x, Reals), (Integer(3), Integers)):
        _same(rc.logic_call('image_set', [x, image, base]), image_set(x, image, base))


def test_mixed_finite_sets_from_sympy() -> None:
    one, pair = sympy.Integer(1), sympy.Tuple(1, 2)
    sets = [from_sympy(s) for s in (sympy.FiniteSet(one, pair), sympy.FiniteSet(one, sympy.FiniteSet(3), pair),
                                   sympy.FiniteSet(sympy.Tuple(1, sympy.Tuple(2, 3)), sympy.Tuple(4, 5)))]
    elements: list[Expr | Tuple | Set] = [Integer(1), Integer(2), Tuple(1, 2), Tuple(4, 5), Tuple(1, Tuple(2, 3)),
                                          finite_set(3)]
    for s in sets:
        assert isinstance(s, Set)
        for e in elements:
            _same(rc.logic_call('contains', [e, s]), s.contains(e))
