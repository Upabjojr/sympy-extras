"""The sets of the Rust core against ``sympy_extras.sets.sets``: random
intervals (numeric, infinite and symbolic ends, open or closed), finite
sets, ``Reals``, ``EmptySet``, ``UniversalSet`` and their unions,
intersections and complements, compared by structure for the evaluating
functions, membership, subsets, emptiness, finiteness, infimum, supremum
and the condition of membership."""

from __future__ import annotations

import random
from typing import Any, Callable

import pytest

from ..conftest import load, stable_seed


def tree(e: Any) -> Any:
    """The structure: the class and the arguments, in order."""
    args = getattr(e, 'args', None)
    if not args:
        return repr(e)
    return (type(e).__name__, tuple(tree(a) for a in args))


def outcome(f: Callable[[], Any]) -> Any:
    try:
        return tree(f())
    except NotImplementedError:
        return 'SKIP'
    except Exception as exc:
        return 'ERROR ' + type(exc).__name__


def ends() -> list[Any]:
    from sympy_extras.core import Integer, Rational, Symbol, oo, pi, sqrt
    p, r = Symbol('p', positive=True), Symbol('r', real=True)
    return [Integer(0), Integer(1), Integer(-2), Integer(3), Rational(1, 2), sqrt(2), pi, -oo, oo, r, p, r + 1]


def elements() -> list[Any]:
    from sympy_extras.core import I, Integer, Rational, Symbol, sqrt
    return [Integer(0), Integer(1), Integer(-2), Integer(5), Rational(1, 2), sqrt(2), I, Symbol('x'),
            Symbol('r', real=True), Symbol('p', positive=True)]


def random_set(rng: random.Random, depth: int) -> Any:
    from sympy_extras.sets import sets as s
    choice = rng.random()
    if depth == 0 or choice < 0.55:
        kind = rng.random()
        if kind < 0.55:
            try:
                return s.interval(rng.choice(ends()), rng.choice(ends()), rng.random() < 0.4, rng.random() < 0.4)
            except ValueError:
                return s.Reals
        if kind < 0.85:
            return s.finite_set(*rng.sample(elements(), rng.randint(1, 3)))
        return rng.choice([s.Reals, s.EmptySet, s.UniversalSet])
    try:
        operation = rng.choice(['union', 'intersection', 'complement'])
        if operation == 'complement':
            return s.complement(random_set(rng, depth - 1), random_set(rng, depth - 1))
        return getattr(s, operation)(*[random_set(rng, depth - 1) for _ in range(rng.randint(2, 3))])
    except Exception:
        return s.Reals


@pytest.mark.parametrize("seed", range(40))
def test_sets(rust: Any, seed: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.sets import sets as s
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("sets", seed))
    x = Symbol('x', real=True)
    for _ in range(8):
        a, b, c = random_set(rng, 2), random_set(rng, 1), random_set(rng, 1)
        for name, args, expected in [
            ('union', [a, b, c], lambda: s.union(a, b, c)),
            ('intersection', [a, b], lambda: s.intersection(a, b)),
            ('complement', [a, b], lambda: s.complement(a, b)),
        ]:
            assert outcome(lambda: rc.logic_call(name, args)) == outcome(expected), (name, args)
        e = rng.choice(elements() + [x])
        assert outcome(lambda: rc.logic_call('contains', [e, a])) == outcome(lambda: s.contains(e, a)), (e, a)
        assert outcome(lambda: rc.logic_call('as_relational', [a, x])) == \
            outcome(lambda: a.as_relational(x)), a
        assert outcome(lambda: rc.logic_call('inf', [a])) == outcome(lambda: a.inf), a
        assert outcome(lambda: rc.logic_call('sup', [a])) == outcome(lambda: a.sup), a
        assert outcome(lambda: rc.logic_call('is_subset', [a, b])) == outcome(lambda: a.is_subset(b)), (a, b)
        assert outcome(lambda: rc.logic_call('is_empty', [a])) == outcome(lambda: a.is_empty), a
        assert outcome(lambda: rc.logic_call('is_finite_set', [a])) == outcome(lambda: a.is_finite_set), a


def test_singletons(rust: Any) -> None:
    from sympy_extras.core import oo
    from sympy_extras.sets import sets as s
    rc = load("sympy_extras_rs.core")
    for e in [s.Reals, s.EmptySet, s.UniversalSet, s.interval(0, 1, True), s.finite_set(1, 2)]:
        assert tree(rc.roundtrip(e)) == tree(e)
        assert repr(rc.roundtrip(e)) == repr(e)
    assert rc.logic_call('interval', [-oo, oo]) == s.Reals


def test_base_set_errors(rust: Any) -> None:
    """Set._contains and Set.as_relational, which the classes without a
    method of their own raise in the Python: SymPy's NotImplementedError in
    the Rust port too, not a not-ported one (which the agree tests skip)."""
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.sets.sets import FiniteSet, ProductSet, interval
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    p = ProductSet(interval(Integer(0), Integer(1)), FiniteSet(Integer(2)))
    with pytest.raises(NotImplementedError) as expected:
        p.as_relational(x)
    with pytest.raises(NotImplementedError) as got:
        rc.logic_call('as_relational', [p, x])
    assert 'not ported' not in str(got.value), got.value
    assert str(expected.value) in str(got.value), (expected.value, got.value)


def test_ends_compared_by_their_values() -> None:
    # 3d21dea4: Interval(LambertW(1), oo) & Interval.open(0, oo) was the second one
    from sympy_extras.core import Integer, Symbol, oo
    from sympy_extras.functions import LambertW, exp, log
    from sympy_extras.sets import sets as s
    rc = load("sympy_extras_rs.core")
    w, below = LambertW(1), log(Integer(3)) - exp(Integer(-1))
    a, b = Symbol('a', real=True), Symbol('b', real=True)
    for first, second in [(s.interval(w, oo), s.interval(0, oo, True, True)), (s.interval(-w, w), s.interval(0, 1)),
                          (s.interval(0, w), s.interval(w, 1)), (s.interval(0, below), s.interval(w, 1)),
                          (s.interval(a, oo), s.interval(b, oo))]:
        for args in ([first, second], [second, first]):
            assert outcome(lambda: rc.logic_call('intersection', args)) == outcome(lambda: s.intersection(*args)), args
