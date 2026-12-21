"""The native satisfiable, tautology and find_instance on objects of the
core, checked against hand computations (the SymPy face is tested in
test_sat.py)."""
from __future__ import annotations

from sympy_extras.core import Eq, Expr, Integer, Ne, Q, Rational, Symbol, oo
from sympy_extras.core.logic import BooleanLike, BooleanTrue, Implies, and_, or_
from sympy_extras.functions import sin
from sympy_extras.sets import FiniteSet, Integers, Interval, Naturals, Reals, Union
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.quantifiers import Exists, ForAll
from sympy_extras.assumptions.sat import _compare, _floor, _integer_in, _without_real_solution, find_instance, \
    satisfiable, tautology

x, y, z, p, q = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('p'), Symbol('q')


def test_native_satisfiable() -> None:
    assert satisfiable(p & ~q) == {p: True, q: False}
    assert satisfiable(and_(p, ~p)) is False and satisfiable(True) is True and satisfiable(False) is False
    f = and_(x**2 + y**2 < 1, x + y > 1)
    m = satisfiable(f)
    assert isinstance(m, dict) and set(m) == {x, y}
    assert isinstance(f.subs(list((k, v) for k, v in m.items() if not isinstance(v, bool))), BooleanTrue)
    assert satisfiable(and_(x**2 + y**2 < 1, x + y > 2)) is False
    # the theory rejects the propositional model with p true
    assert satisfiable(and_(or_(p, x > 1), or_(~p, x < 0), x > 0)) == {p: False, x: Integer(2)}
    # an equation does not make its variables real
    assert satisfiable(Eq(x**2, -1)) is None and satisfiable(Eq(x**2, -1), domain=Reals) is False
    assert satisfiable(and_(Q.positive(x), Q.negative(x))) is False
    assert satisfiable(sin(x) > 0) is None
    models = satisfiable(or_(x > 0, x < 0), all_models=True)
    assert models is not None and {m[x] for m in models} == {Integer(-1), Integer(1)}


def test_native_satisfiable_integers() -> None:
    assert satisfiable(and_(x > 1, x < 3), domain=Integers) == {x: Integer(2)}
    assert satisfiable(Eq(x**2, 2), domain=Integers) is False
    # 2 < x**2 < 5: the integers -2 and 2, between roots of x**2 - 2 and x**2 - 5
    m = satisfiable(and_(x**2 > 2, x**2 < 5), domain=Integers)
    assert isinstance(m, dict) and m[x] in (Integer(-2), Integer(2))
    m = satisfiable(and_(Eq(x**2, y), y > 3, y < 5), and_(element(x, Integers), element(y, Reals)))
    assert isinstance(m, dict) and m[x] in (Integer(-2), Integer(2)) and m[y] == 4
    assert satisfiable(and_(Eq(x**2, y), y > 2, y < 3), and_(element(x, Integers), element(y, Reals))) is False


def test_native_quantified_and_tautology() -> None:
    assert satisfiable(ForAll(x, x**2 >= 0)) is True and satisfiable(ForAll(x, x**2 > 0)) is False
    assert satisfiable(and_(Exists(y, Eq(y**2, x)), x < 0)) is False
    assert tautology(p | ~p) is True and tautology(p | q) is False
    assert tautology(x**2 >= 0) is True and tautology(Ne(x**2, -1)) is None
    assert tautology(Implies(element(x, Naturals), x > 0)) is True


def test_native_find_instance() -> None:
    assert find_instance(and_(x**2 + y**2 < 1, x > y), [x, y]) == [{x: Integer(0), y: Rational(-1, 2)}]
    assert find_instance(Eq(x**2, 4), [x], count=5) == [{x: Integer(-2)}, {x: Integer(2)}]
    assert find_instance(Eq(x**2, 4), [x], Integers, count=5) == [{x: Integer(-2)}]
    assert find_instance(and_(x**2 > 5, x < 0), [x], Integers) == [{x: Integer(-3)}]
    assert find_instance(True, [x, y]) == [{x: Integer(0), y: Integer(0)}]
    assert find_instance(sin(x) > 0, [x]) is None
    for witness in find_instance(and_(Ne(x, 1), Ne(x, 2), x > 0, x < 3), [x], count=6) or []:
        value = witness[x]
        assert isinstance(value, Rational) and 0 < value < 3 and value not in (1, 2)


def test_native_integer_in() -> None:
    assert _integer_in(Interval(Rational(1, 3), Rational(2, 3))) is None
    assert _integer_in(Interval(-oo, 3, False, True)) == 2
    assert _integer_in(Interval(-oo, Rational(5, 2))) == 2
    assert _integer_in(Interval(Rational(3, 2), oo)) == 2
    assert _integer_in(Interval(2, 3, True, True)) is None
    assert _integer_in(Interval(-oo, oo)) == 0
    assert _integer_in(Union(FiniteSet(Rational(1, 2)), Interval(Rational(7, 2), 4))) == 4


def test_native_without_real_solution() -> None:
    # x, y, z are the roots of (t - 1)**3, all 1, so x > y has no solution
    system = and_(Eq(x**2 + y**2 + z**2, 3), Eq(x*y + y*z + z*x, 3), Eq(x*y*z, 1))
    assert _without_real_solution(and_(system, x - y > 0), [x, y, z])
    assert not _without_real_solution(and_(Eq(x**2 + y**2, -1), x > 0), [x, y])


def test_floor_and_compare_of_real_algebraic_numbers() -> None:
    from sympy_extras.core.mul import Mul
    from sympy_extras.polys.cad.indexedroot import IndexedRoot
    from sympy.testing.pytest import raises
    r2, r3 = IndexedRoot(x**2 - 2, x, 1), IndexedRoot(x**3 - 2, x, 0)
    # 3*sqrt(2) = 4.24..., -sqrt(2)*2**(1/3) = -1.78..., (2/7)*sqrt(2) = 0.40...
    assert _floor(3*r2) == 4 and _floor(-r2*r3) == -2 and _floor(Rational(2, 7)*r2) == 0
    assert _floor(Rational(-7, 2)) == -4 and _floor(Mul(Integer(2), Rational(1, 2))) == 1
    assert _compare(r2*r3, Integer(2)) == -1 and _compare(Integer(2), r2*r3) == 1
    assert _compare(2*r2, r2*r2*r2) == 0 and _compare(Rational(3, 2), r2) == 1
    assert _compare(-3*r2, Rational(-17, 4)) == 1      # -4.2426... > -4.25
    # not a real algebraic number of these forms
    raises(ValueError, lambda: _floor(sin(Integer(1))))
    raises(ValueError, lambda: _compare(IndexedRoot(x**2 + 1, x, 0), Integer(0)))


def _values(m: object, *symbols: Symbol) -> list[Expr]:
    """The values of a model at the symbols, checked to be expressions."""
    assert isinstance(m, dict)
    values = [m[s] for s in symbols]
    assert all(isinstance(v, Expr) for v in values)
    return [v for v in values if isinstance(v, Expr)]


def test_a_model_satisfies_the_predicates_and_the_assumptions() -> None:
    from sympy_extras.functions import atan, exp
    from sympy_extras.core import sqrt
    # the witness came from the polynomial literals alone: satisfiable(Q.even(x) & (x > 0)) was {x: 1} and
    # satisfiable(Q.even(y) & (y <= z), z > -2, domain=Integers) was {y: -3, z: 0}
    m = satisfiable(and_(Q.even(x), x > 0))
    assert m is None or _values(m, x) == [Integer(2)]
    vy, vz = _values(satisfiable(and_(Q.even(y), y <= z), z > -2, domain=Integers), y, z)
    assert vy.is_even and isinstance(and_(vy <= vz, vz > -2), BooleanTrue)
    [vx] = _values(satisfiable(and_((4 + x)**2 >= 4, Q.even(x)), domain=Reals), x)
    assert vx.is_even and isinstance((4 + vx)**2 >= 4, BooleanTrue)
    vx, vy = _values(satisfiable(and_(Q.even(x), Q.odd(y), x + y > 3, x < y)), x, y)
    assert vx.is_even and vy.is_odd and isinstance(and_(vx + vy > 3, vx < vy), BooleanTrue)
    m = satisfiable(and_(Q.even(x), x > 0, x < 2))
    assert m is None or m is False
    # consistent predicates of compound arguments do not make a model: the assumption atan(sin(z)) < -2 has no
    # solution, Q.positive(atan(z)) & Q.negative(z) neither; both were the model {}
    assert satisfiable(Q.nonnegative(atan(z)), atan(sin(z)) < -2, domain=Reals) is None
    assert satisfiable(and_(Q.positive(atan(z)), Q.negative(z))) is None
    # a model of the polynomial part must satisfy the assumptions it leaves out
    m = satisfiable(y**2 + z**2 < 10, sqrt(z) - exp(y) >= 5, domain=Integers)
    if m is not None:
        vy, vz = _values(m, y, z)
        assert isinstance(sqrt(vz) - exp(vy) >= 5, BooleanTrue)
    # a predicate of a variable the witness does not fix is left to the consistency of the predicates
    assert satisfiable(Q.even(x)) is True


def test_relations_without_variables_are_decided() -> None:
    # satisfiable(Eq(1, 1)) and satisfiable(1 < 2) raised PolynomialError, so did tautology(Eq(1, 2));
    # tautology(Eq(sqrt(2), 0)) was None (found by the audit of the two faces: SymPy evaluates these atoms)
    from sympy_extras.core import Lt, sqrt
    from sympy_extras.functions import sin as sin_
    one, two = Integer(1), Integer(2)
    assert satisfiable(Eq(one, one)) is True and tautology(Eq(one, one)) is True
    assert satisfiable(Lt(one, two)) is True and tautology(Lt(one, two)) is True
    assert satisfiable(Eq(one, two)) is False and tautology(Eq(one, two)) is False
    assert satisfiable(Eq(sqrt(two), 0)) is False and tautology(Eq(sqrt(two), 0)) is False
    assert satisfiable(and_(Lt(one, two), x > 0)) == {x: Integer(1)}
    assert satisfiable(or_(Eq(sin_(one), 0), Eq(x, 2))) == {x: Integer(2)}


def test_flags_of_the_symbols_are_assumptions() -> None:
    # the sign given to a symbol was ignored: satisfiable((a - 1)*(a + 2) < -2) gave {a: -1/2} for a positive
    # a, satisfiable(a < 0) gave {a: -1} (both faces)
    a = Symbol('a', positive=True)
    n = Symbol('n', integer=True, negative=True)
    assert satisfiable((a - 1)*(a + 2) < -2) is False
    assert tautology((a - 1)*(a + 2) >= -2) is True
    assert satisfiable(a < 0) is False and satisfiable(Eq(a, 0)) is False
    assert find_instance((a - 1)*(a + 2) < -2, [a]) == []
    m = satisfiable((a - 1)*(a + 2) < 0)
    assert isinstance(m, dict) and set(m) == {a}
    [va] = _values(m, a)
    assert 0 < va < 1
    m = satisfiable(Eq(n**2, 4))
    assert isinstance(m, dict) and _values(m, n) == [Integer(-2)]
    instances = find_instance(a**2 < 4, [a])
    assert instances is not None
    [instance] = instances
    assert set(instance) == {a} and 0 < instance[a] < 2
    # the global assumptions on the symbol are kept
    from sympy_extras.assumptions.context import assuming
    with assuming(a > 3):
        assert satisfiable(a < 2) is False
        m = satisfiable(a < 5)
        assert isinstance(m, dict) and 3 < _values(m, a)[0] < 5


def test_satisfiable_with_nothing_to_assign_is_true() -> None:
    # satisfiable(True) was {}, which is falsy: ``if satisfiable(f):`` took the branch of an unsatisfiable formula
    # (user decision 2026-12-21: a satisfiable formula counts as true; the native face returns True)
    formulas: list[BooleanLike] = [True, Eq(Integer(1), Integer(1)), or_(Q.even(x), ~Q.even(x)),
                                   and_(Q.prime(x), Q.even(x))]
    for formula in formulas:
        result = satisfiable(formula)
        assert result is True
        models = satisfiable(formula, all_models=True)
        assert models and all(model == {} for model in models)
    # formulas with variables keep their models; False and None are unchanged
    assert satisfiable(p & ~q) == {p: True, q: False}
    assert satisfiable(and_(p, ~p)) is False and satisfiable(False) is False
    assert satisfiable(Eq(x**2, -1)) is None
    # the callers test ``is False``: a tautology is still one
    assert tautology(Eq(Integer(1), Integer(1))) is True and tautology(p | ~p) is True
