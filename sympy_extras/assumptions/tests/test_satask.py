"""The native consistency of predicates with their known facts
(sympy_extras.assumptions.satask), checked against hand reasoning and
against SymPy's satask on random conjunctions (the oracle the module was
ported from)."""
from __future__ import annotations

import random

from sympy_extras.core import I, Integer, Q, Rational, Symbol, pi, sqrt
from sympy_extras.core.assume import Predicate
from sympy_extras.core.logic import Boolean, and_, not_, or_
from sympy_extras.functions import Abs
from sympy_extras.assumptions import satask
from sympy_extras.assumptions.refine import refine
from sympy_extras.assumptions.satask import predicates_consistent
from sympy_extras.core.cache import clear_cache
from sympy_extras.functions import acos, elliptic_f, elliptic_k

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')


def test_number_facts() -> None:
    assert predicates_consistent(and_(Q.positive(x), Q.integer(x)))
    assert not predicates_consistent(and_(Q.positive(x), Q.negative(x)))
    assert not predicates_consistent(and_(Q.even(x), Q.odd(x)))
    # an even prime is 2: not composite
    assert not predicates_consistent(and_(Q.even(x), Q.prime(x), Q.composite(x)))
    # even, positive and not prime: composite
    assert not predicates_consistent(and_(Q.even(x), Q.positive(x), not_(Q.prime(x)), not_(Q.composite(x))))
    assert not predicates_consistent(and_(Q.rational(x), Q.transcendental(x)))
    assert not predicates_consistent(and_(Q.real(x), not_(Q.rational(x)), not_(Q.irrational(x))))
    assert predicates_consistent(or_(Q.positive(x), Q.negative(x)))
    assert not predicates_consistent(and_(Q.nonzero(x), Q.zero(x)))
    assert not predicates_consistent(and_(Q.imaginary(x), Q.positive(x)))
    assert not predicates_consistent(and_(Q.infinite(x), Q.integer(x)))


def test_class_facts() -> None:
    # a sum of positive terms is positive, of negative terms negative
    assert not predicates_consistent(and_(Q.positive(x), Q.positive(y), Q.negative(x + y)))
    assert predicates_consistent(and_(Q.positive(x), Q.negative(y), Q.negative(x + y)))
    # a product is zero if and only if a factor is
    assert not predicates_consistent(and_(Q.zero(x*y), Q.nonzero(x), Q.nonzero(y)))
    assert not predicates_consistent(and_(Q.zero(x), Q.positive(x*y)))
    assert not predicates_consistent(and_(Q.integer(x), Q.integer(y), Q.even(x), Q.odd(x*y)))
    # a power of zero with a positive exponent is zero
    assert not predicates_consistent(and_(Q.zero(x**2), Q.positive(x)))
    assert not predicates_consistent(and_(Q.real(x), Q.negative(x**2)))
    assert not predicates_consistent(Q.negative(Abs(x)))
    assert not predicates_consistent(and_(Q.zero(Abs(x)), Q.nonzero(x)))
    # the numbers by their own assumptions
    assert not predicates_consistent(Q.negative(Integer(2)))
    assert not predicates_consistent(Q.rational(pi)) and not predicates_consistent(Q.real(I))
    assert predicates_consistent(and_(Q.positive(Rational(1, 2)), not_(Q.integer(Rational(1, 2)))))
    # a sum of an integer and a non-integer is not an integer
    assert not predicates_consistent(and_(Q.integer(x), Q.integer(x + Rational(1, 2))))


def test_relations_and_predicates_of_the_user() -> None:
    # relations are the binary predicates, opaque to the number facts
    assert predicates_consistent(and_(x > 1, Q.negative(x)))
    assert not predicates_consistent(and_(x > 1, ~(x > 1)))
    P = Predicate('mypred')
    assert predicates_consistent(and_(P(x), Q.positive(x)))
    assert not predicates_consistent(and_(P(x), not_(P(x))))


def test_agrees_with_sympy_satask() -> None:
    from sympy_extras.assumptions.ask_sympy import sympy_boolean
    from sympy_extras.assumptions.facts_sympy import predicates_consistent as sympy_consistent
    exprs = [x, y, z, x + y, x*y, x**2, x - 2, Integer(2), Integer(0), Rational(1, 2), pi, I, Abs(x), x*y*z,
             x + y + 1, y**3, 2*x, Integer(-3), sqrt(x), x**y]
    names = ['positive', 'negative', 'zero', 'real', 'integer', 'even', 'odd', 'rational', 'irrational', 'nonzero',
             'nonnegative', 'nonpositive', 'prime', 'composite', 'imaginary', 'complex', 'finite', 'infinite',
             'algebraic', 'transcendental', 'extended_real']
    rng = random.Random(5)
    inconsistent = 0
    for _ in range(150):
        literals: list[Boolean] = []
        for _ in range(rng.randint(1, 5)):
            literal: Boolean = Predicate._known(rng.choice(names))(rng.choice(exprs))
            if rng.random() < 0.3:
                literal = not_(literal)
            if rng.random() < 0.2:
                literal = or_(literal, Predicate._known(rng.choice(names))(rng.choice(exprs)))
            literals.append(literal)
        f = and_(*literals)
        native = predicates_consistent(f)
        assert native == sympy_consistent(sympy_boolean(f)), f
        inconsistent += not native
    assert inconsistent > 20


def test_a_zero_factor_in_the_facts_of_a_product() -> None:
    # sympy-extras#74 (3): SymPy's facts of Mul made a product with one
    # imaginary (irrational, non-rational) factor imaginary (irrational,
    # not an integer), forgetting that the other factors may be zero:
    # Q.zero(x*y) was inconsistent with ~Q.real(x) (x = I, y = 0)
    assert predicates_consistent(and_(Q.zero(x*y), not_(Q.real(x))))
    assert predicates_consistent(and_(Q.zero(x*y), Q.imaginary(x)))
    assert predicates_consistent(and_(Q.zero(x*y), Q.irrational(x)))
    assert predicates_consistent(and_(Q.integer(x*y), Q.zero(y), not_(Q.rational(x))))
    # with the other factors nonzero the facts hold as before
    assert not predicates_consistent(and_(Q.imaginary(x), Q.real(y), Q.nonzero(y), not_(Q.imaginary(x*y))))
    assert not predicates_consistent(and_(Q.irrational(x), Q.rational(y), Q.nonzero(y), not_(Q.irrational(x*y))))


def test_sympy_issue_31275_zero_power_and_abs_of_infinite_arguments() -> None:
    # V33: SymPy states Q.zero(x**y) equivalent to Q.zero(x) & Q.positive(y),
    # but 2**(-oo) and oo**(-1) are 0; V7: it states Q.nonnegative(Abs(x)),
    # but Abs(oo) is oo
    from sympy_extras.core import ask
    assert predicates_consistent(and_(Q.zero(x**y), not_(Q.zero(x))))
    assert not predicates_consistent(and_(Q.zero(x**y), not_(Q.zero(x)), Q.real(x), Q.real(y)))
    assert not predicates_consistent(and_(not_(Q.zero(x**y)), Q.zero(x), Q.positive(y)))
    assert ask(Q.zero(x), Q.zero(x**y)) is None
    assert ask(Q.zero(x), Q.zero(x**y) & Q.real(x) & Q.real(y)) is True
    assert ask(Q.zero(x**2), Q.zero(x)) is True
    assert predicates_consistent(not_(Q.nonnegative(Abs(x))))
    assert not predicates_consistent(not_(Q.extended_nonnegative(Abs(x))))
    assert not predicates_consistent(and_(Q.complex(x), not_(Q.nonnegative(Abs(x)))))


def test_consistency_is_computed_once_for_a_formula() -> None:
    # the bug: refine of a value with (-a)**(1/3) under a < 0 (a case of
    # Integral(1/sqrt(t**3 - a), (t, 1, oo))) asked for the consistency of
    # 302 formulas, 136 of them different, each with the class facts of the
    # same terms translated to clauses again, took 3.4 s and changed
    # nothing; the answers are kept for the formula, the clauses of the
    # class facts for the expression
    clear_cache()
    formula = and_(Q.positive(x), Q.positive(y), Q.negative(x + y))
    assert not satask._consistent.cache and not satask._class_fact_clauses.cache
    assert predicates_consistent(formula) is False
    assert len(satask._consistent.cache) == 1
    kept = dict(satask._class_fact_clauses.cache)
    assert kept
    assert predicates_consistent(formula) is False
    assert len(satask._consistent.cache) == 1 and satask._class_fact_clauses.cache == kept
    # (the kept answers are those of the computation)
    for other in (and_(Q.positive(x), Q.positive(y), Q.positive(x + y)), and_(Q.zero(x*y), not_(Q.zero(x))),
                  and_(Q.zero(x*y), not_(Q.zero(x)), not_(Q.zero(y)))):
        first = predicates_consistent(other)
        assert predicates_consistent(other) is first and satask._consistent.function(other) is first
    a = Symbol('a', real=True)
    r = (-a)**Rational(1, 3)
    value = -3**Rational(3, 4)*(elliptic_f(acos((-r + sqrt(3)*r - 1)/(r + sqrt(3)*r + 1)), sqrt(3)/4 + Rational(1, 2))
                                - 2*elliptic_k(sqrt(3)/4 + Rational(1, 2)))/(3*(-a)**Rational(1, 6))
    clear_cache()
    assert refine(value, [a < 0]) == value
    # (302 questions, each of them computed, before: the different ones are computed)
    assert 0 < len(satask._consistent.cache) < 200, len(satask._consistent.cache)
