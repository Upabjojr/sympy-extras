from __future__ import annotations

from sympy import (S, Q, Eq, Ne, And, Or, Not, Implies, Xor, ITE, Interval,
    FiniteSet, Union, Intersection, Complement, Contains, Symbol, Rational, sqrt, true, false)
from sympy.calculus.accumulationbounds import AccumBounds
from sympy.testing.pytest import raises

from sympy_extras._testing import untyped
from sympy.abc import x, y, z

from sympy_extras.assumptions.facts_sympy import element, Facts
from sympy_extras.assumptions.facts_sympy import (normalize, conjuncts, to_predicates,
    to_polynomial, predicates_consistent, _is_polynomial)


def test_element() -> None:
    assert element(x, S.Integers) == Contains(x, S.Integers)
    assert element(2, S.Integers) is true
    assert element(Rational(1, 2), S.Integers) is false
    assert element(x, Interval(0, 1)) == Contains(x, Interval(0, 1))
    raises(TypeError, lambda: untyped(element)(x, 3))


def test_normalize() -> None:
    assert normalize(True) is true
    assert normalize(False) is false
    assert normalize(x > 0) == (x > 0)
    assert normalize(element(x, S.Reals)) == Contains(x, S.Reals)
    assert normalize(element(x, S.Naturals)) == Contains(x, S.Naturals)
    assert normalize(element(x, Interval(0, 1))) == And(x >= 0, x <= 1)
    assert normalize(element(x, Interval.open(0, 1))) == And(x > 0, x < 1)
    assert normalize(element(x, Interval(0, S.Infinity))) == (x >= 0)
    assert normalize(element(x, FiniteSet(1, 2))) == Or(Eq(x, 1), Eq(x, 2))
    assert normalize(element(x, Union(FiniteSet(1), Interval.open(2, 3)))) == \
        Or(Eq(x, 1), And(x > 2, x < 3))
    assert normalize(element(x, Intersection(Interval(0, 2), Interval(1, 3), evaluate=False))) == \
        And(x >= 0, x <= 2, x >= 1, x <= 3)
    assert normalize(element(x, Complement(S.Reals, FiniteSet(0)))) == Or(x < 0, x > 0)
    assert normalize(element(x, Complement(S.Integers, FiniteSet(0)))) == \
        And(Contains(x, S.Integers), Ne(x, 0))
    assert normalize(element(x, S.EmptySet)) is false
    assert normalize(element(x, S.UniversalSet)) is true
    assert normalize(Not(element(x, S.Integers))) == Not(Contains(x, S.Integers))
    assert normalize(ITE(x > 0, y > 0, z > 0)) == Or(And(x > 0, y > 0), And(x <= 0, z > 0))
    assert normalize(Implies(x > 0, element(y, Interval(0, 1)))) == \
        Implies(x > 0, And(y >= 0, y <= 1))
    assert normalize(Q.positive(x)) == Q.positive(x)


def test_conjuncts() -> None:
    assert conjuncts(true) == []
    assert conjuncts(x > 0) == [x > 0]
    assert set(conjuncts(And(x > 0, y > 0))) == {x > 0, y > 0}
    assert conjuncts(Or(x > 0, y > 0)) == [Or(x > 0, y > 0)]


def test_to_predicates() -> None:
    assert to_predicates(x > 0) == Q.positive(x)
    assert to_predicates(x < 0) == Q.negative(x)
    assert to_predicates(x >= 0) == Q.nonnegative(x)
    assert to_predicates(x <= 0) == Q.nonpositive(x)
    assert to_predicates(Eq(x, 0)) == Q.zero(x)
    assert to_predicates(Ne(x, 0)) == Not(Q.zero(x))
    assert to_predicates(x > y) == Q.positive(x - y)
    assert to_predicates(2 < x) == Q.positive(x - 2)
    assert to_predicates(Contains(x, S.Integers)) == Q.integer(x)
    assert to_predicates(Contains(x, S.Naturals)) == And(Q.integer(x), Q.positive(x))
    assert to_predicates(Contains(x, S.Naturals0)) == And(Q.integer(x), Q.nonnegative(x))
    assert to_predicates(Contains(x, S.Rationals)) == Q.rational(x)
    assert to_predicates(Contains(x, S.Reals)) == Q.real(x)
    assert to_predicates(Contains(x, S.Complexes)) == Q.complex(x)
    assert to_predicates(Q.prime(x)) == Q.prime(x)
    assert to_predicates(Or(x > 0, Contains(y, S.Integers))) == Or(Q.positive(x), Q.integer(y))
    assert to_predicates(Not(Contains(x, S.Integers))) == Not(Q.integer(x))
    assert to_predicates(true) is true
    # atoms without an equivalent predicate
    assert to_predicates(Contains(x, S.Reals**2)) is None
    assert to_predicates(Or(x > 0, Symbol('p'))) is None


def test_to_polynomial() -> None:
    assert to_polynomial(x > 0, {x}) == (x > 0)
    assert to_polynomial(x > 0, set()) is None
    assert to_polynomial(x*y > 1, {x, y}) == (x*y > 1)
    assert to_polynomial(x*y > 1, {x}) is None
    assert to_polynomial(x/2 > Rational(1, 3), {x}) == (x/2 > Rational(1, 3))
    assert to_polynomial(x**Rational(1, 2) > 1, {x}) is None
    assert to_polynomial(Contains(x, S.Reals), {x}) is true
    assert to_polynomial(Contains(x, S.Integers), {x}) is None
    assert to_polynomial(Q.positive(x), {x}) == (x > 0)
    assert to_polynomial(Q.negative(x - y), {x, y}) == (x - y < 0)
    assert to_polynomial(Q.nonnegative(x), {x}) == (x >= 0)
    assert to_polynomial(Q.nonpositive(x), {x}) == (x <= 0)
    assert to_polynomial(Q.zero(x), {x}) == Eq(x, 0)
    assert to_polynomial(Q.nonzero(x), {x}) == Ne(x, 0)
    assert to_polynomial(Q.real(x), {x}) is true
    assert to_polynomial(Q.integer(x), {x}) is None
    assert to_polynomial(Q.positive(x), set()) is None
    assert to_polynomial(Or(x > 0, Q.negative(y)), {x, y}) == Or(x > 0, y < 0)
    assert to_polynomial(Xor(x > 0, y > 0), {x, y}) == Xor(x > 0, y > 0)
    assert to_polynomial(false, set()) is false


def test_predicates_consistent() -> None:
    assert predicates_consistent(Q.positive(x) & Q.integer(x)) is True
    assert predicates_consistent(Q.positive(x) & Q.negative(x)) is False
    assert predicates_consistent(Q.positive(x) & Q.zero(x)) is False
    assert predicates_consistent(Q.integer(x) & Not(Q.rational(x))) is False
    assert predicates_consistent(Q.positive(x) & Q.negative(y)) is True
    assert predicates_consistent(true) is True


def test_facts() -> None:
    f = Facts()
    assert f.formula is true and f.predicates is true and f.polynomial is true
    assert f.real == set() and f.integer == set()

    f = Facts(x > 0)
    assert f.formula == (x > 0)
    assert f.real == {x}
    assert f.polynomial == (x > 0)
    assert Q.positive(x) in f.predicates.args and Q.real(x) in f.predicates.args

    f = Facts([x > 2, element(y, S.Integers), z**3 > x*y])
    assert f.real == {x, y, z} and f.integer == {y}
    assert f.polynomial == And(x > 2, z**3 > x*y)
    assert Q.positive(x) in f.predicates.args
    assert Q.integer(y) in f.predicates.args
    assert f.is_polynomial(x*y*z > 1)
    assert not f.is_polynomial(x*Symbol('w') > 1)

    # sign consequences of comparisons with numbers
    for assumption, predicate in [(x > 3, Q.positive(x)), (x >= 3, Q.positive(x)),
                                  (x >= 0, Q.nonnegative(x)), (x < -1, Q.negative(x)),
                                  (x <= -1, Q.negative(x)), (x <= 0, Q.nonpositive(x)),
                                  (3 < x, Q.positive(x)), (Eq(x, 3), Q.positive(x)),
                                  (Eq(x, 3), Q.integer(x)), (Eq(x, -Rational(1, 2)), Q.rational(x)),
                                  (Eq(x, -Rational(1, 2)), Q.negative(x)), (Eq(x, 0), Q.zero(x)),
                                  (x >= -1, Q.real(x)), (x <= 1, Q.real(x))]:
        assert predicate in Facts(assumption).predicates.args, (assumption, predicate)
    assert Q.positive(x) not in Facts(x > -1).predicates.args
    assert Q.negative(x) not in Facts(x < 1).predicates.args

    # sets and domains
    f = Facts(element(x, Interval(0, 1)))
    assert f.real == {x} and f.polynomial == And(x >= 0, x <= 1)
    f = Facts(element(x, S.Naturals))
    assert f.real == {x} and f.integer == {x}
    f = Facts([x*y > 0], domain=S.Reals)
    assert f.real == {x, y}
    f = Facts([], domain=S.Integers, symbols=[x, y])
    assert f.real == {x, y} and f.integer == {x, y}
    f = Facts([], domain=S.Complexes, symbols=[x])
    assert f.real == set()
    raises(TypeError, lambda: untyped(Facts)([], domain=3, symbols=[x]))

    # symbols with old style assumptions are known
    p = Symbol('p', positive=True)
    n = Symbol('n', integer=True)
    f = Facts([p*n > 1])
    assert f.real == {p, n} and f.integer == {n}
    f = Facts([], symbols=[p, n])
    assert f.real == {p, n} and f.integer == {n}

    # predicates are known through sympy's ask
    f = Facts(Q.positive(x))
    assert f.real == {x} and f.polynomial == (x > 0)
    f = Facts(Q.prime(x))
    assert f.real == {x} and f.integer == {x}

    # conjuncts which cannot be translated are dropped from the parts
    f = Facts([x > 0, Or(y > 0, Symbol('p'))])
    assert f.real == {x}
    assert f.polynomial == (x > 0)
    assert f.predicates == And(Q.positive(x), Q.real(x))

    # contradictory assumptions
    raises(ValueError, lambda: Facts(false))
    raises(ValueError, lambda: Facts(And(x > 0, false)))
    raises(TypeError, lambda: Facts(x + 1))

    assert repr(Facts(x > 0)) == "Facts(x > 0)"
    g = Facts(x > 0).with_reals([x, y])
    assert g.real == {x, y}
    assert Facts(x > 0).with_reals([x]).real == {x}


def test_only_rational_constants_are_polynomial() -> None:
    # Poly turns an expression without free symbols which is not a number
    # into a generator of its own: AccumBounds(-1, 1) > 0 passed for a
    # polynomial relation and the CAD raised PolynomialError on it
    assert _is_polynomial(AccumBounds(-1, 1), {x}) is False
    assert to_polynomial(AccumBounds(-1, 1) > 0, {x}) is None
    assert _is_polynomial(sqrt(2), {x}) is False
    assert _is_polynomial(Rational(3, 4), {x}) is True
    assert _is_polynomial(x**2 - 1, {x}) is True


def test_real_variables_do_not_make_a_complex_expression_real() -> None:
    # the translation to polynomial relations took Contains(e, Reals) for
    # true whenever the variables of e were real: (a + I b)**2 with a, b
    # real is not real, and the argument condition of a Mellin kernel
    # with the complex scale (a + I b)**2 was rewritten as (a + I b)**2 > 0
    from sympy import I
    from sympy_extras.assumptions.ask_sympy import ask
    a, b = Symbol('a', positive=True), Symbol('b', positive=True)
    assert ask(Contains((a + I * b)**2, S.Reals)) is None
    assert ask(Contains(a + I * b, S.Reals)) is False
    assert ask(Contains(a * b - 3, S.Reals)) is True
    assert to_polynomial(Contains(x**2 + I, S.Reals), {x}) is None
    assert to_polynomial(Contains(x**2 + 1, S.Reals), {x}) is true


def test_native_facts() -> None:
    from sympy_extras.core import Q as CQ, Symbol as CSymbol, Rational as CRational, Eq as CEq, true as ctrue
    from sympy_extras.sets import Integers as CIntegers, Naturals as CNaturals, Reals as CReals, interval, finite_set
    from sympy_extras.assumptions import facts as nf
    from sympy_extras.sets.sets import Contains as CContains
    a, b, c, d = CSymbol('x'), CSymbol('y'), CSymbol('z'), CSymbol('a')
    assert nf.element(a, CIntegers) == CContains(a, CIntegers)
    assert nf.element(2, CIntegers) == ctrue and nf.element(CRational(1, 2), CIntegers) == False
    raises(TypeError, lambda: untyped(nf.element)(a, 3))
    assert nf.normalize(nf.element(a, interval(0, 1))) == ((a >= 0) & (a <= 1))
    assert nf.normalize(nf.element(a, finite_set(1, 2))) == (CEq(a, 1) | CEq(a, 2))
    assert str(nf.normalize(a/d > 1)) == 'a*(-a + x) > 0'
    assert nf.to_predicates(a > b) == CQ.positive(a - b)
    assert nf.to_predicates(nf.element(a, CNaturals)) == (CQ.integer(a) & CQ.positive(a))
    assert nf.to_polynomial(CQ.positive(a) & (a*b < 1) & nf.element(b, CReals), {a, b}) == ((a > 0) & (a*b < 1))
    assert nf.to_polynomial(a*b < 1, {a}) is None
    f = nf.Facts([a > 2, nf.element(b, CIntegers), c**3 > a*b])
    assert f.real == {a, b, c} and f.integer == {b}
    assert f.polynomial == ((a > 2) & (c**3 > a*b))
    assert CQ.positive(a) in f.predicates.args and CQ.integer(b) in f.predicates.args
    p, n = CSymbol('p', positive=True), CSymbol('n', integer=True)
    g = nf.Facts([p*n > 1])
    assert g.real == {p, n} and g.integer == {n}
    assert nf.Facts([], domain=CIntegers, symbols=[a]).integer == {a}
    assert nf.Facts(a > 0).with_reals([b]).real == {a, b}
    raises(ValueError, lambda: nf.Facts([a > 0, False]))
    # unported SymPy Booleans are wrapped as Booleans by interop and left
    # alone, and so are the memberships of a point in a product of sets
    # (native since known bugs, batch 34: they were wrapped too)
    from sympy import Nand, Tuple
    from sympy_extras.core.logic import Boolean as CBoolean
    from sympy_extras.interop import from_sympy, SymPyBooleanNode
    from sympy_extras.sets import Contains as CContains
    u = from_sympy(Nand(x > 0, y > 0, evaluate=False))
    assert isinstance(u, SymPyBooleanNode) and nf.to_predicates(u) is None and nf.normalize(u) == u
    w = from_sympy(Contains(Tuple(x, x), S.Reals**2, evaluate=False))
    assert isinstance(w, CContains) and nf.to_predicates(w) is None and nf.normalize(w) == w
    m = from_sympy(Contains(x, S.Reals**2))
    assert isinstance(m, CBoolean)
    assert nf.to_predicates(m) is None and nf.normalize(m) == m


def test_denominators_which_together_cancels_stay_nonzero() -> None:
    # Ne(2*x + 1, 0) & Eq(4*x**3 + 4*x**2 + 2*x, 0) before: together turned x/(2*x**2 + x) into
    # 1/(2*x + 1) and lost x != 0, so that solve gave x = 0, where the left-hand side is 0/0
    found = normalize(Eq(3 + (4*x**4 + 4*x**3 - 4*x**2 - 3*x)/(2*x**2 + x), 0))
    assert Ne(x, 0) in conjuncts(found)
    # 1 + (x**2 - x)/x is x where it is defined, and never 0 there
    assert normalize(Eq(1 + (x**2 - x)/x, 0)) is false
    assert Ne(x, 0) in conjuncts(normalize(1 + (x**2 - x)/x >= 0))
