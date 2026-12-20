"""The domain rules of the solvers over the reals (``domain_rule``):
``'formula'`` (a point where a part of the formula is undefined is no
solution) and ``'branch'`` (each relation on its own domain)."""
from __future__ import annotations

import cmath
import math
import random
from fractions import Fraction
from typing import Callable, Optional, Union

from sympy.testing.pytest import raises

from sympy_extras._testing import untyped
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Ne, Rational, Symbol, pi, sqrt
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import (And, Boolean, BooleanFalse, BooleanTrue, Equivalent, Implies, Not, Or, Xor, false,
    true)
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import Integer, Number, oo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Relational, ne
from sympy_extras.functions import acos, asin, exp, log, sin, tan
from sympy_extras.functions.elementary.exponential import Exp, Log
from sympy_extras.functions.elementary.trigonometric import Acos, Asin, Atan, Cos, Sin, Tan
from sympy_extras.sets import Integers
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import (Complement, Contains, EmptySet, EmptySetClass, FiniteSet, Intersection, Interval,
    Reals, RealsClass, Set, Union as SetUnion, finite_set, interval, union)
from sympy_extras.solvers.domainrule import defined_where, pieces_by_domain_rule
from sympy_extras.solvers.transcendental import solve_transcendental

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')


def test_the_two_examples() -> None:
    # the 1/x example followed the branch rule and the sqrt example the formula rule: (-1, 1) and (1, oo)
    f = (1/x > 1) | (x**2 < 1)
    assert solve(f, x, domain=Reals) == union(interval(-1, 0, True, True), interval(0, 1, True, True))
    assert solve(f, x, domain=Reals, domain_rule='branch') == interval(-1, 1, True, True)
    g = (sqrt(x) > 1) | (x < 0)
    assert solve(g, x, domain=Reals) == interval(1, oo, True, True)
    assert solve(g, x, domain=Reals, domain_rule='branch') == union(interval(-oo, 0, True, True),
                                                                    interval(1, oo, True, True))
    # (an inequality makes the unknown real without a domain)
    assert solve(f, x) == solve(f, x, domain=Reals)
    assert solve(g, x, domain_rule='branch') == solve(g, x, domain=Reals, domain_rule='branch')


def test_the_sympy_face() -> None:
    import sympy
    from sympy_extras.assumptions.solve_sympy import solve as solve_sympy
    from sympy_extras.solvers.transcendental_sympy import solve_transcendental as transcendental_sympy
    X = sympy.Symbol('x')
    f = (1/X > 1) | (X**2 < 1)
    assert solve_sympy(f, X, domain=sympy.S.Reals) == sympy.Union(sympy.Interval.open(-1, 0),
                                                                  sympy.Interval.open(0, 1))
    assert solve_sympy(f, X, domain=sympy.S.Reals, domain_rule='branch') == sympy.Interval.open(-1, 1)
    g = (sympy.log(X) < 0) | (X < -1)
    assert transcendental_sympy(g, X) == sympy.Interval.open(0, 1)
    assert transcendental_sympy(g, X, domain_rule='branch') == sympy.Union(sympy.Interval.open(-sympy.oo, -1),
                                                                          sympy.Interval.open(0, 1))


def test_logarithm_and_roots() -> None:
    # (log(x) < 0) | (x < -1) followed the branch rule: (-oo, -1) U (0, 1)
    f = (log(x) < 0) | (x < -1)
    assert solve(f, x, domain=Reals) == interval(0, 1, True, True)
    assert solve(f, x, domain=Reals, domain_rule='branch') == union(interval(-oo, -1, True, True),
                                                                    interval(0, 1, True, True))
    # (sqrt(x) < 1) | (sqrt(-x) < 1) was (-1, 1): both roots are real at 0 only
    g = (sqrt(x) < 1) | (sqrt(-x) < 1)
    assert solve(g, x, domain=Reals) == finite_set(0)
    assert solve(g, x, domain=Reals, domain_rule='branch') == interval(-1, 1, True, True)
    h = Eq(x, -3) | (sqrt(x) > 1)
    assert solve(h, x, domain=Reals) == interval(1, oo, True, True)
    assert solve(h, x, domain=Reals, domain_rule='branch') == union(finite_set(-3), interval(1, oo, True, True))


def test_inverse_sine_and_tangent() -> None:
    f = (asin(x) > 1) | (x > 3)
    found = solve(f, x, domain=Reals)
    assert found == interval(sin(1), 1, True, False)
    assert found.contains(4) == False
    assert solve(f, x, domain=Reals, domain_rule='branch').contains(4) == True
    g = (tan(x) > 1) | (x < -1)
    region = interval(-2, 2)
    formula = solve(g, x, domain=region)
    branch = solve(g, x, domain=region, domain_rule='branch')
    # -pi/2 is a pole of the tangent: no solution with the formula rule, a solution of x < -1 with the other
    assert formula.contains(-pi/2) == False and branch.contains(-pi/2) == True
    assert formula.contains(Rational(-3, 2)) == True and formula.contains(1) == True
    assert union(formula, finite_set(-pi/2)) == branch


def test_negations_implications_and_exclusive_disjunctions() -> None:
    # the negation of a disjunction with a denominator cleared was true at the pole: {1}
    assert solve(~(Ne(x, 1) | (1/(x - 1) < -1)), x, domain=Reals) == EmptySet
    assert solve(Not(Ne(1/(x + 2), 1) | Eq(x, Rational(1, 2))), x, domain=Reals) == finite_set(-1)
    # the negation of an undefined relation is false where it is undefined, with either rule
    for rule in ('formula', 'branch'):
        assert solve(~(sqrt(x) > 1), x, domain=Reals, domain_rule=rule) == interval(0, 1)
        assert solve(Xor(sqrt(x) > 1, x < 2), x, domain=Reals, domain_rule=rule) == union(
            interval(0, 1), interval(2, oo, False, True))
        assert solve(Equivalent(1/x > 1, x > -1), x, domain=Reals, domain_rule=rule) == union(
            interval(-oo, -1, True, False), interval(0, 1, True, True))
    f = Implies(x > 0, log(x) < 0)
    assert solve(f, x, domain=Reals) == interval(0, 1, True, True)
    assert solve(f, x, domain=Reals, domain_rule='branch') == interval(-oo, 1, True, True)
    g = ~((x >= 0) & (sqrt(x) <= 1))
    assert solve(g, x, domain=Reals) == interval(1, oo, True, True)
    assert solve(g, x, domain=Reals, domain_rule='branch') == union(interval(-oo, 0, True, True),
                                                                    interval(1, oo, True, True))
    h = ((sqrt(x) > 1) | (x < 0)) & (x > -1)
    assert solve(h, x, domain=Reals) == interval(1, oo, True, True)
    assert solve(h, x, domain=Reals, domain_rule='branch') == union(interval(-1, 0, True, True),
                                                                    interval(1, oo, True, True))


def test_inequations_are_false_where_they_are_undefined() -> None:
    # Ne(asin(x), 0) & Eq(sqrt(x), 2) was {4}, where asin(4) is not real; Ne(asin(x), 0) was a ConditionSet
    for rule in ('formula', 'branch'):
        assert solve(Ne(asin(x), 0) & Eq(sqrt(x), 2), x, domain=Reals, domain_rule=rule) == EmptySet
        assert solve(Ne(asin(x), 0), x, domain=Reals, domain_rule=rule) == union(interval(-1, 0, False, True),
                                                                                interval(0, 1, True, False))
    # (a branch of a disjunction keeps the points where only the other alternative is defined)
    assert solve(Ne(asin(x), 0) | (x > 3), x, domain=Reals, domain_rule='branch') == union(
        interval(-1, 0, False, True), interval(0, 1, True, False), interval(3, oo, True, True))
    assert solve(Ne(asin(x), 0) | (x > 3), x, domain=Reals) == union(interval(-1, 0, False, True),
                                                                     interval(0, 1, True, False))


def test_parametric_relations() -> None:
    f = (sqrt(x - a) > 1) | (x < 0)
    formula = solve(f, x, domain=Reals)
    branch = solve(f, x, domain=Reals, domain_rule='branch')
    assert branch == union(interval(-oo, 0, True, True), interval(a + 1, oo, True, True))
    for value, inside, outside in [(-2, -1, -3), (3, 5, -1)]:
        at = formula.subs(a, value)
        assert isinstance(at, Set)
        assert at.contains(inside) == True and at.contains(outside) == False
    g = (log(x) > a) | (x < -1)
    assert solve(g, x, domain=Reals) == interval(exp(a), oo, True, True)
    # several unknowns: the root is real where x >= 0
    h = (sqrt(x) > y) | (y > 1)
    for point, expected in [((-1, 2), False), ((4, 1), True)]:
        assert _member_of_points(solve(h, [x, y], domain=Reals), point) == expected
    for point, expected in [((-1, 2), True), ((4, 1), True)]:
        assert _member_of_points(solve(h, [x, y], domain=Reals, domain_rule='branch'), point) == expected


def _member_of_points(found: Set, point: tuple[int, int]) -> bool:
    assert isinstance(found, SetUnion)
    for part in found.args:
        assert isinstance(part, ConditionSet)
        condition = part.args[1]
        assert isinstance(condition, Boolean)
        value = condition.subs({x: Integer(point[0]), y: Integer(point[1])})
        if isinstance(value, BooleanTrue):
            return True
    return False


def test_solve_transcendental() -> None:
    f = (log(x) < 0) | (x < -1)
    assert solve_transcendental(f, x) == interval(0, 1, True, True)
    assert solve_transcendental(f, x, domain_rule='branch') == union(interval(-oo, -1, True, True),
                                                                     interval(0, 1, True, True))
    g = (1/x > 1) | (x**2 < 1)
    assert solve_transcendental(g, x) == union(interval(-1, 0, True, True), interval(0, 1, True, True))
    assert solve_transcendental(g, x, domain_rule='branch') == interval(-1, 1, True, True)


def test_defined_where_and_pieces() -> None:
    assert defined_where(log(sqrt(x) - 1) + 1/x, {x}) == [Ne(x, 0), x >= 0, sqrt(x) - 1 > 0]
    assert set(defined_where(asin(2*x) + acos(x), {x})) == {2*x >= -1, 2*x <= 1, x >= -1, x <= 1}
    assert defined_where(x**Rational(1, 3), {x}) == [x >= 0]
    # (a symbol which may be complex gets no condition)
    assert defined_where(sqrt(x - a), {x}) == []
    assert pieces_by_domain_rule((x > 1) | (x < -1), 'formula', {x}) is None
    assert pieces_by_domain_rule((sqrt(x) > 1) | (sqrt(x) < Rational(1, 2)), 'formula', {x}) is None
    assert pieces_by_domain_rule((log(x) < 0) | (x < -1), None, {x}) is None
    raises(ValueError, lambda: untyped(solve)(x > 1, x, domain=Reals, domain_rule='mathematica'))


# ---------------------------------------------------------------------------
# a random audit: random Boolean combinations of 2 to 4 relations, solved
# under both rules and checked at many rational points against a direct
# evaluation of the formula, each relation evaluated on its own (in complex
# floating point: a relation is undefined where a part of it is not a finite
# real number)

_ATOMS: list[Boolean] = [x**2 < 1, x > 2, Eq(x, -3), Ne(x, 1), x >= 0, x <= Rational(-1, 2),
                         sqrt(x) > 1, sqrt(-x) < 1, sqrt(x + 2) >= 1, Eq(sqrt(x), 2), Ne(sqrt(x + 1), 1),
                         1/x > 1, 1/(x - 1) < -1, Ne(1/(x + 2), 1), Eq(1/x, -1),
                         log(x) < 0, log(x + 3) > 1, log(-x) >= 0, Ne(log(x - 1), 0),
                         asin(x) > Rational(1, 2), asin(x/2) < 0, x**Rational(1, 3) > Rational(1, 2)]


class _Undefined(Exception):
    pass


def _value(e: Basic, v: Fraction) -> complex:
    if e == x:
        return complex(v)
    if isinstance(e, Number) or (isinstance(e, Expr) and not e.free_symbols):
        assert isinstance(e, Expr)
        return complex(e.evalf())
    if isinstance(e, Add):
        return _checked(sum((_value(t, v) for t in e.args), 0j))
    if isinstance(e, Mul):
        product = 1 + 0j
        for t in e.args:
            product *= _value(t, v)
        return _checked(product)
    if isinstance(e, Pow):
        base, exponent = _value(e.base, v), _value(e.exp, v)
        if base == 0:
            if exponent.real < 0:
                raise _Undefined
            return 0j
        if exponent.imag == 0 and exponent.real == int(exponent.real):
            return _checked(base**int(exponent.real))
        return _checked(base**exponent)
    functions: list[tuple[type, Callable[[complex], complex]]] = [
        (Log, cmath.log), (Exp, cmath.exp), (Sin, cmath.sin), (Cos, cmath.cos), (Tan, cmath.tan),
        (Asin, cmath.asin), (Acos, cmath.acos), (Atan, cmath.atan)]
    for cls, function in functions:
        if isinstance(e, cls):
            argument = _value(e.args[0], v)
            if (cls is Log and argument == 0) or (cls is Tan and abs(cmath.cos(argument)) < 1e-14):
                raise _Undefined
            return _checked(function(argument))
    raise AssertionError('no evaluation of %s' % (e,))


def _checked(z: complex) -> complex:
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise _Undefined
    return z


def _real_everywhere(e: Basic, v: Fraction) -> None:
    if not isinstance(e, Expr) or not e.free_symbols:
        return
    z = _value(e, v)
    if abs(z.imag) > 1e-12*(1 + abs(z.real)):
        raise _Undefined
    for t in e.args:
        _real_everywhere(t, v)


#: True, False, None (undefined) or 'uncertain' (too close to call)
_Truth = Union[bool, None, str]


def _atom_truth(atom: Relational, v: Fraction) -> _Truth:
    try:
        _real_everywhere(atom.lhs, v)
        _real_everywhere(atom.rhs, v)
        d = _value(atom.lhs, v).real - _value(atom.rhs, v).real
    except _Undefined:
        return None
    if abs(d) < 1e-9:
        exact = atom.subs(x, Rational(v.numerator, v.denominator))
        if isinstance(exact, (BooleanTrue, BooleanFalse)):
            return bool(exact)
        return 'uncertain'
    return {'<': d < 0, '<=': d < 0, '>': d > 0, '>=': d > 0, '==': False, '!=': True}[atom.rel_op]


def _holds(f: Basic, positive: bool, truths: dict[Relational, _Truth], rule: str) -> bool:
    """The truth of ``f`` (of its negation for ``positive=False``): with
    the branch rule an undefined relation and its negation are false."""
    if isinstance(f, Relational):
        t = truths[f]
        if t is None:
            assert rule == 'branch'
            return False
        assert isinstance(t, bool)
        return t if positive else not t
    if isinstance(f, (BooleanTrue, BooleanFalse)):
        return bool(f) == positive
    args = list(f.args)
    if isinstance(f, Not):
        return _holds(args[0], not positive, truths, rule)
    if isinstance(f, And) == positive and isinstance(f, (And, Or)):
        return all(_holds(t, positive, truths, rule) for t in args)
    if isinstance(f, (And, Or)):
        return any(_holds(t, positive, truths, rule) for t in args)
    if isinstance(f, Implies):
        if positive:
            return _holds(args[0], False, truths, rule) or _holds(args[1], True, truths, rule)
        return _holds(args[0], True, truths, rule) and _holds(args[1], False, truths, rule)
    assert isinstance(f, (Xor, Equivalent)) and len(args) == 2
    same = (_holds(args[0], True, truths, rule) and _holds(args[1], True, truths, rule)) or (
        _holds(args[0], False, truths, rule) and _holds(args[1], False, truths, rule))
    different = (_holds(args[0], True, truths, rule) and _holds(args[1], False, truths, rule)) or (
        _holds(args[0], False, truths, rule) and _holds(args[1], True, truths, rule))
    return (different if positive else same) if isinstance(f, Xor) else (same if positive else different)


def _oracle(f: Boolean, v: Fraction, rule: str) -> Optional[bool]:
    """The truth of ``f`` at ``v`` under the rule; ``None`` too close to call."""
    truths = {atom: _atom_truth(atom, v) for atom in f.atoms(Relational) if isinstance(atom, Relational)}
    if any(t == 'uncertain' for t in truths.values()):
        return None
    if rule == 'formula' and any(t is None for t in truths.values()):
        return False
    return _holds(f, True, truths, rule)


def _sign(e: Basic, v: Fraction) -> Optional[int]:
    """The sign of ``e - v``: exact for a rational ``e``, ``None`` too close to call."""
    if isinstance(e, Rational):
        q = Fraction(int(e.p), int(e.q))
        return (q > v) - (q < v)
    assert isinstance(e, Expr)
    d = complex(e.evalf()).real - float(v)
    return None if abs(d) < 1e-9 else (1 if d > 0 else -1)


def _member(s: Basic, v: Fraction) -> Optional[bool]:
    if isinstance(s, EmptySetClass):
        return False
    if isinstance(s, RealsClass):
        return True
    if isinstance(s, (SetUnion, Intersection)):
        found = [_member(t, v) for t in s.args]
        if None in found:
            return None
        return any(found) if isinstance(s, SetUnion) else all(found)
    if isinstance(s, Complement):
        kept, removed = _member(s.args[0], v), _member(s.args[1], v)
        return None if kept is None or removed is None else kept and not removed
    if isinstance(s, FiniteSet):
        signs = [_sign(e, v) for e in s.args]
        return None if None in signs else 0 in signs
    if isinstance(s, Interval):
        low = -1 if s.start.is_infinite else _sign(s.start, v)
        high = 1 if s.end.is_infinite else _sign(s.end, v)
        if low is None or high is None:
            return None
        return (low < 0 or (low == 0 and not s.left_open)) and (high > 0 or (high == 0 and not s.right_open))
    if isinstance(s, ConditionSet):
        condition = s.args[1]
        assert isinstance(condition, Boolean)
        holds = _oracle(condition, v, 'formula')
        inside = _member(s.args[2], v)
        return None if holds is None or inside is None else holds and inside
    raise AssertionError('no membership in %s' % (s,))


def _random_formula(rng: random.Random) -> Boolean:
    atoms = rng.sample(_ATOMS, rng.choice([2, 3, 4]))

    def build(items: list[Boolean]) -> Boolean:
        if len(items) == 1:
            return ~items[0] if rng.random() < 0.2 else items[0]
        k = rng.randrange(1, len(items))
        left, right = build(items[:k]), build(items[k:])
        operation = rng.choice(['and', 'or', 'or', 'implies', 'xor', 'equivalent', 'nor', 'nand'])
        if operation == 'and':
            return left & right
        if operation == 'or':
            return left | right
        if operation == 'implies':
            return Implies(left, right)
        if operation == 'xor':
            return Xor(left, right)
        if operation == 'equivalent':
            return Equivalent(left, right)
        return Not(Or(left, right)) if operation == 'nor' else Not(And(left, right))
    return build(atoms)


_GRID = sorted({Fraction(k, 8) for k in range(-48, 49)} | {Fraction(k, 3) for k in range(-18, 19)}
               | {Fraction(k, 10) for k in range(-60, 61)})


def test_random_audit() -> None:
    rng = random.Random(26)
    for _ in range(25):
        f = _random_formula(rng)
        for rule in ('formula', 'branch'):
            found = solve(f, x, domain=Reals, domain_rule=rule)
            for v in _GRID:
                expected = _oracle(f, v, rule)
                got = _member(found, v)
                if expected is not None and got is not None:
                    assert got == expected, (rule, f, found, v)


def _contains(found: Set, v: Expr) -> bool:
    membership = found.contains(v)
    assert isinstance(membership, (BooleanTrue, BooleanFalse)), (found, v, membership)
    return isinstance(membership, BooleanTrue)


def test_functions_with_poles_of_their_own() -> None:
    from sympy_extras.functions import atan2, beta, digamma, gamma, loggamma, polygamma, zeta
    assert defined_where(gamma(x), {x}) == [(x > 0) | ~Contains(x, Integers)]
    assert defined_where(digamma(x) + polygamma(2, x), {x}) == [(x > 0) | ~Contains(x, Integers)]
    assert defined_where(loggamma(x), {x}) == [x > 0]
    assert defined_where(zeta(x), {x}) == [Ne(x, 1)]
    assert defined_where(atan2(x, x - 1), {x}) == [Ne(x, 0) | Ne(x - 1, 0)]
    # (1/gamma(x) is entire, 0 at the poles of gamma, as the core evaluates it)
    assert defined_where(1/gamma(x), {x}) == []
    # (beta(-1, 1) = -1 and beta(-2, 2) = 1/2 are finite, beta(-1, 2) and beta(0, 1) are not)
    b = defined_where(beta(x, Integer(1)), {x})
    assert all(c.subs(x, Integer(-1)) is true and c.subs(x, Integer(-2)) is true for c in b)
    assert any(c.subs(x, Integer(0)) is false for c in b)
    assert any(c.subs(x, Integer(-1)) is false for c in defined_where(beta(x, Integer(2)), {x}))
    # the bug: (gamma(x) > 0) | (x < -5) had x = -6, a pole of gamma, under the rule 'formula'
    found = solve((gamma(x) > 0) | (x < -5), x, domain=Reals)
    assert [_contains(found, v) for v in (Integer(-6), Rational(-11, 2), Rational(-3, 2), Rational(-1, 2), Integer(1))] \
        == [False, True, True, False, True]
    found = solve((gamma(x) > 0) | (x < -5), x, domain=Reals, domain_rule='branch')
    assert [_contains(found, v) for v in (Integer(-6), Rational(-11, 2), Rational(-1, 2))] == [True, True, False]
    # the bug: (zeta(x) > 2) | (x < 2) had x = 1, the pole of zeta
    found = solve((zeta(x) > 2) | (x < 2), x, domain=Reals)
    assert [_contains(found, v) for v in (Integer(1), Integer(0), Rational(3, 2))] == [False, True, True]
    assert _contains(solve((zeta(x) > 2) | (x < 2), x, domain=Reals, domain_rule='branch'), Integer(1))
    # the bug: loggamma(0) is oo in the core, and 0 was a solution of (loggamma(x) >= 0) | (sqrt(x) <= 1)
    found = solve((loggamma(x) >= 0) | (sqrt(x) <= 1), x, domain=Reals)
    assert [_contains(found, v) for v in (Integer(0), Rational(1, 2), Integer(-1))] == [False, True, False]


def test_piecewise_and_sums_have_conditions() -> None:
    from sympy_extras.concrete.expr_with_limits import sum_
    from sympy_extras.functions import Piecewise
    k = Symbol('k')
    p = Piecewise((sqrt(x), x > -1), (log(x + 3), x < -2))
    conditions = defined_where(p, {x})
    # (the root where its pair is the value, the logarithm where its own is, no pair for -2 <= x <= -1)
    for v, expected in ((Integer(4), True), (Rational(-1, 2), False), (Rational(-5, 2), True), (Integer(-4), False),
                        (Rational(-3, 2), False)):
        assert all(c.subs(x, v) is true for c in conditions) == expected, v
    assert set(defined_where(sum_(1/(x - k), (k, 1, 3)), {x})) == {ne(x - 1, 0), ne(x - 2, 0), ne(x - 3, 0)}
    assert defined_where(sum_(k/x, (k, 1, oo)), {x}) == [ne(x, 0)]


def test_complementary_relations_are_not_taken_for_true() -> None:
    from sympy_extras.functions import Piecewise
    # the bug: (log(x) <= 0) ^ (log(x) > 0) became True, and its solutions were all the reals
    for rule in ('formula', 'branch'):
        assert solve(Xor(log(x) <= 0, log(x) > 0), x, domain=Reals, domain_rule=rule) == interval(0, oo, True, True)
        # (Or, not |, which takes the pair for True when the formula is built)
        found = solve(Or(log(x) <= 0, log(x) > 0, x < -3), x, domain=Reals, domain_rule=rule)
        assert _contains(found, Integer(-4)) == (rule == 'branch')
        assert not _contains(found, Integer(-1)) and _contains(found, Integer(2))
    # the bug: a root inside a pair of a Piecewise was taken as a root of the whole formula, x = _y**2: the
    # solutions x <= -1 of Piecewise((sqrt(x), x > -1), (x, True)) < 1 were lost
    found = solve(Piecewise((sqrt(x), x > -1), (x, True)) < 1, x, domain=Reals)
    assert found == union(interval(-oo, -1), interval(0, 1, False, True))


def test_sums_in_relations_are_normalised() -> None:
    from sympy_extras.concrete.expr_with_limits import sum_
    k = Symbol('k')
    s = sum_(1/(x - k), (k, 1, 3))
    # the bug: the denominator x - k of the summand was cleared beside the relation without end (RecursionError)
    found = solve(Equivalent(Eq(x, -3), s > 0), x, domain=Reals)
    assert not _contains(found, Integer(-3)) and not _contains(found, Integer(1))
