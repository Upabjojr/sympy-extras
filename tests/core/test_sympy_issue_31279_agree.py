"""The bugs of sympy/sympy#31279 (``sympy/core``) in the Rust core against
``sympy_extras``: the calls of
``sympy_extras/core/tests/test_sympy_issue_31279.py`` for the parts which
the Rust core has, by the names of the items there; the ties of the orders,
the contradictory facts (9866109f) and the printed order of a union
(5f4743e4)."""
from __future__ import annotations

import itertools
import random
from typing import Callable, Optional

import pytest

from sympy_extras.assumptions.quantifiers import Exists, ForAll
from sympy_extras.assumptions.refine import simplify as simplify_under
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import (Expr, Float, Function, I, Integer, Mod, O, Pow, Q, Rational, S, Subs, Symbol, Tuple, Wild,
    ask, eq, ge, gt, le, lt, mod, ne, oo, ordered, pi, sqrt, sympify)
from sympy_extras.core.basic import Basic
from sympy_extras.core.limits import Limit
from sympy_extras.core.relational import Le, Lt
from sympy_extras.core.traversal import iterfreeargs
from sympy_extras.functions import atan2, cos, elliptic_f, exp, factorial, log, sin
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.integrals.integral import Integral
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.fancysets import ImageSet, Integers
from sympy_extras.sets.sets import Reals, finite_set, interval, union
from sympy_extras.simplify.simplify import posify

from ..conftest import load

rc = load("sympy_extras_rs.core")

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
f = Function('f')
n = Symbol('n', integer=True)
A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)


def called(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def op(family: str, name: str, *args: Basic) -> Basic:
    return called(family, Symbol(name), *args)


def truth(value: Basic) -> Optional[bool]:
    """``None`` for the empty tuple of the bridge."""
    return None if value == Tuple() else bool(value)


def node(value: Optional[bool]) -> Optional[bool]:
    return None if value is None else bool(value)


def same(got: Basic, wanted: Basic) -> bool:
    """Equal up to the names of the bound variables."""
    return got == wanted or got.dummy_eq(wanted)


def raised(call: Callable[[], object]) -> str:
    try:
        return str(call())
    except (ArithmeticError, TypeError, ValueError) as e:
        return '%s: %s' % (type(e).__name__, e)


# ---------------------------------------------------------------------------
# numbers and integer functions

def test_division_of_floats_is_rounded_once() -> None:
    # N11
    assert rc.div(S(9), Float(2.118883313569249)) == S(9)/Float(2.118883313569249)
    generator = random.Random(2)
    for _ in range(100):
        a, b, k = generator.uniform(-50, 50), generator.uniform(0.01, 5), generator.randint(-30, 30)
        assert float(rc.div(Float(a), Float(b))) == a/b and float(rc.div(Integer(k), Float(b))) == k/b
    for p, q in ((Float(1.5), oo), (oo, Float(1.5)), (Float('0.1', 40), Float('0.3', 15)), (Integer(0), Float(2.5))):
        assert rc.div(p, q) == p/q and rc.sstr(rc.div(p, q)) == str(p/q)


def test_integer_functions_refuse_a_zero_modulus_and_a_base_below_two() -> None:
    # N14
    from sympy_extras.core import mod_inverse, num_digits
    for a in (1, -1, 0, 3):
        assert raised(lambda: called('mod_inverse', Integer(a), Integer(0))) == raised(lambda: mod_inverse(a, 0))
    for base in (1, 0, -3):
        assert raised(lambda: called('num_digits', Integer(10), Integer(base))) == raised(lambda: num_digits(10, base))
    assert called('num_digits', Integer(1234), Integer(10)) == 4


# ---------------------------------------------------------------------------
# numerical values

def value(e: Expr, digits: int = 15) -> Basic:
    return called('evalf', e, Integer(digits), Tuple())


def close(a: Basic, b: Basic, digits: int) -> bool:
    assert isinstance(a, Expr) and isinstance(b, Expr)
    return abs(complex(a - b)) <= 10.0**(3 - digits)*abs(complex(b))


def test_parts_which_are_exactly_zero_do_not_choose_the_branch() -> None:
    # P4, P5
    zero = cos(1)**2 + sin(1)**2 - 1
    c = -I*I**(-1 + I)  # -exp(-pi/2)
    cases: list[Expr] = [Pow(-2 + I*zero, Rational(1, 3)), Pow(-2 + I*zero, S.Half), Log(-2 + I*zero), sqrt(c),
                         c**Rational(1, 3), log(c)]
    for e in cases:
        assert close(value(e), e.evalf(), 15), e
    assert '*I' not in str(value(c, 30))
    # a small part which is there does choose it
    for digits in (40, 400):
        for sign in (1, -1):
            e = sqrt(-1 + sign*I/Integer(10)**digits)
            assert close(value(e), e.evalf(), 15), e


def test_sums_with_cancelling_terms() -> None:
    # P1
    for q in (Integer(-100), Integer(-20), Rational(-81, 2)):
        for digits in (15, 40):
            e = Sum(q**n/factorial(n), (n, 0, oo))
            assert close(value(e, digits), exp(q).evalf(digits), 15), (q, digits)
    assert close(value(Sum((-20*pi)**n/factorial(n), (n, 0, oo))), exp(-20*pi).evalf(), 12)
    assert close(value(Sum(Integer(-40)**n/factorial(n), (n, 0, 300))), exp(-40).evalf(), 12)


def test_an_infinite_value_is_not_zero() -> None:
    # 893c99a1
    e = elliptic_f(2, 1)
    assert value(e) == e.evalf() == e
    # (dashu has no arithmetic with infinities: the function has no value in the Rust, and the number beside it
    # becomes a float)
    assert value(1 + e).has(type(e)) and value(2*e).has(type(e))


# ---------------------------------------------------------------------------
# methods of Expr

def test_equals_of_unevaluated_operations() -> None:
    # E2 (a sum to a symbolic bound was tried at a complex number and did not return)
    cases: list[tuple[Expr, Expr]] = [
        (Sum(x, (x, -2, 2)), Integer(0)), (y*Sum(x, (x, -2, 2)), Integer(0)), (Sum(x, (x, 0, 2)), Integer(0)),
        (Sum(x, (x, 0, 2)), Integer(3)), (Integral(sin(x), x, -1, 1), Integer(0)), (Sum(x, (x, 0, y)), Integer(0))]
    for a, b in cases:
        assert truth(op('simplify', 'equals', a, b)) is node(a.equals(b)), (a, b)


def test_is_constant_across_a_jump() -> None:
    # E3
    for e in (atan2(x, x), sin(x)**2 + cos(x)**2, log(2*x) - log(x), x + y):
        assert truth(op('expr_methods', 'is_constant', e, Tuple())) is node(e.is_constant()), e


def test_order_number_of_logarithms_and_series_with_them() -> None:
    # E5
    for e in (log(x)/x, 1/x, log(x), log(x)**2/x**2, x*log(x), 1/(x*log(x))):
        assert op('series', 'getn', O(e)) == O(e).getn(), e
    e = log(x)*sin(x)**2/x**4
    for given, order in ((e, 0), (e, 2), (exp(x)*log(x), 2)):
        assert op('series', 'series', given, x, Integer(0), Integer(order), Symbol('+')) == given.series(x, 0, order)


def test_finite_lseries_end() -> None:
    # E6
    for e in (sin(x)**2 + cos(x)**2, sqrt(x**2 + 2*x + 1), x + sin(x)*cos(x) - sin(2*x)/2, (1 + x)**2):
        wanted = Tuple(*itertools.islice(e.lseries(x), 6))
        assert op('series', 'lseries', e, x, Integer(0), Symbol('+'), Integer(6)) == wanted, e


def test_is_polynomial_of_a_function_is_false() -> None:
    # E10
    for e in (exp(x), 2*exp(x), exp(x) + 1, exp(y), sqrt(x), sqrt(exp(x)), 1/x, x**2 + y):
        for name, wanted in (('is_polynomial', e.is_polynomial(x)), ('is_rational_function', e.is_rational_function(x)),
                             ('is_algebraic_expr', e.is_algebraic_expr(x))):
            assert truth(op('expr_methods', name, e, Tuple(x))) is wanted, (name, e)


def test_extraction_of_noncommutative_factors() -> None:
    # E12
    cases: list[tuple[Expr, Expr]] = [
        (A*B, B), (B*A**2, A), (A*B, A), (A*B, A*B), (A**2*B, A), (2*A*B, Integer(2)), (x*A*B, x*A), (x*A*B, x)]
    for e, c in cases:
        wanted = e.extract_multiplicatively(c)
        assert op('expr_methods', 'extract_multiplicatively', e, c) == (Tuple() if wanted is None else wanted), (e, c)


# ---------------------------------------------------------------------------
# bound variables

def test_substitution_does_not_capture_bound_variables() -> None:
    # F7 and its siblings
    nested = Sum(x*y*z, (y, 1, x), (x, 1, z))
    cases: list[tuple[Basic, Expr, Expr]] = [
        (Integral(x*y, x, 0, 1), y, x), (Integral(x*y, x, 0, y), y, x), (Integral(x*y, x, 0, y), x, y),
        (Integral(x*y, x), y, x), (Sum(x*y, (x, 1, 3)), y, x), (Sum(x*y, (x, 1, y)), y, x + 1), (nested, z, x),
        (nested, z, y), (Limit(sin(x)/x + y, x, 0), y, x), (Limit(sin(x)/x + y, x, 0), x, Integer(3)),
        (ForAll(x, x > y), y, x + 1), (Exists(x, x > y), y, x + 1), (Exists(x, x > y), x, y),
        (ConditionSet(x, x > y, Reals), y, x), (ConditionSet(x, x > y, Reals), x, Integer(2)),
        (ImageSet(Tuple(x), x*y, Integers), y, x), (Subs(f(x).diff(x)*y, x, y), y, x),
        (Subs(f(x).diff(x)*y, x, y), y, x**2)]
    for e, old, new in cases:
        got = rc.subs(e, old, new)
        wanted = e.subs(old, new)
        assert same(got, wanted) and got.free_symbols == wanted.free_symbols, (e, old, new)


def test_subs_puts_in_its_points_at_once() -> None:
    # F4
    cases: list[Subs] = [Subs(x, (x, y), (y, z)), Subs(x + 2*y, (x, y), (y, x)), Subs(f(x).diff(x) + y, (x, y), (2, x)),
                         Subs(f(x, y), (x, y), (y + 1, x*y))]
    for s in cases:
        assert same(op('root_sum', 'doit', s), s.doit()), s
    s = Subs(f(x, y).diff(x, y), (x, y), (y, x))
    for old, new in ((x, Integer(2)), (y, z), (x, y), (y, x)):
        assert same(rc.subs(s, old, new), s.subs(old, new)), (old, new)


def test_leading_term_and_series_of_subs() -> None:
    # F6
    cases: list[Expr] = [Subs(sin(y), y, x), Subs(sin(y), y, 2*x), Subs(f(y).diff(y), y, 2*x),
                         Subs(f(x).diff(x), x, 2*x)]
    for e in cases:
        assert same(op('series', 'leading', e, Tuple(x)), e.as_leading_term(x)), e
    for e in cases[:3]:
        for order in (2, 4):
            got = op('series', 'series', e, x, Integer(0), Integer(order), Symbol('+'))
            assert same(got, e.series(x, 0, order)), (e, order)


def test_scopes_of_bound_variables() -> None:
    # B4
    bodies: list[Basic] = [
        Integral(x*y, x, 0, 1), Integral(x*y, x, 0, x), Sum(x, (x, 0, x)), Sum(x, (x, 0, 3)), Subs(x + y, x, x),
        Subs(x + y, x, 1), Integral(x, x), Sum(x*y, (y, 0, x), (x, 0, y)), Limit(sin(x)*y, x, 0),
        ConditionSet(x, x > y, Reals), ImageSet(Tuple(x), x*y, Integers), Exists(x, x > y)]
    for e in bodies:
        assert called('iterfreeargs', e) == Tuple(*iterfreeargs(e)), e


# ---------------------------------------------------------------------------
# orders of the arguments

def test_arguments_which_differ_are_not_tied() -> None:
    # B2, B5
    h = f(x)
    for g in (Function('f', real=True), Function('f', nargs=1), Function('f', nargs=(1, 2)),
              Function('f', real=True, nargs=1)):
        assert rc.add(h, g(x)) == rc.add(g(x), h) == h + g(x)
        assert rc.mul(h, g(x)) == rc.mul(g(x), h) == h*g(x)
        assert rc.compare(h, g(x)) == h.compare(g(x)) != 0
    wilds = [Wild('a'), Wild('a', exclude=[x]), Wild('a', exclude=[y]), Wild('a', exclude=[x, y])]
    for v, w in itertools.product(wilds, repeat=2):
        assert rc.compare(v, w) == v.compare(w), (v.exclude, w.exclude)
    # B9
    p = Symbol('x', positive=True)
    q = Symbol('x', real=True)
    for items in itertools.permutations([p, x, q, x + p, y]):
        assert op('expr_methods', 'ordered', Tuple(*items)) == Tuple(*ordered(items))
    rules: list[tuple[Basic, Basic]] = [(x, p), (p, Integer(1))]
    assert rc.subs(x + p, dict(rules)) == rc.subs(x + p, dict(reversed(rules))) == (x + p).subs(dict(rules))


def test_printed_order_of_sets() -> None:
    # 9866109f, 5f4743e4
    p = Symbol('x', positive=True)
    for elements in itertools.permutations([x, p, y, Integer(2)]):
        assert rc.sstr(finite_set(*elements)) == str(finite_set(*elements))
        assert called('finite_set', *elements) == finite_set(*elements)
    parts = [interval(0, 1), interval(3, x), finite_set(y), finite_set(p), ConditionSet(x, x > y, Reals)]
    for sets in itertools.permutations(parts, 3):
        wanted = union(*sets)
        got = called('union', *sets)
        assert got == wanted and rc.sstr(got) == str(wanted) == rc.sstr(wanted), sets


def test_substitution_for_infinity_reaches_minus_infinity() -> None:
    # A5
    cases: list[tuple[Expr, Expr]] = [(f(oo) - oo, oo), (f(-oo)*x, oo), (f(-oo) + 1, -oo)]
    for e, old in cases:
        assert rc.subs(e, old, y) == e.subs(old, y), e


# ---------------------------------------------------------------------------
# relations and assumptions

def test_relations_of_extended_reals() -> None:
    # R2, R3
    er, ep = Symbol('er', extended_real=True), Symbol('ep', extended_positive=True)
    infinite, r = Symbol('i', infinite=True), Symbol('r', real=True)
    g = Function('g', extended_real=True)
    pairs: list[tuple[Expr, Expr]] = [
        (er, er + 1), (er + 1, er), (ep, 2*ep), (er + ep, er), (ep + 1, ep), (-ep, ep), (3*ep + 1, 2*ep), (r, r + 1),
        (x, x + 1), (infinite, infinite + 1), (g(x), g(x) + 1), (er, ep), (ep, ep)]
    for a, b in pairs:
        for name, function in (('lt', lt), ('le', le), ('gt', gt), ('ge', ge), ('eq', eq), ('ne', ne)):
            assert raised(lambda: called(name, a, b)) == raised(lambda: function(a, b)), (name, a, b)
    for relation in (Le(ep + 1, ep), Lt(er, er + 1), Lt(r, r + 1), Le(2*ep + 2, ep)):
        assert called('assume_simplify', relation, Tuple(), Symbol('NONE')) == simplify_under(relation), relation


def test_mod_of_a_complex_number_is_not_known_real() -> None:
    # P15
    r = Symbol('r', real=True)
    for e in (Mod(I, 2), mod(z, 2), mod(r, 2), mod(r, -2), mod(n, 3), mod(r, x)):
        for name in ('real', 'nonnegative', 'nonpositive', 'integer', 'finite'):
            assert truth(called('is', e, Symbol(name))) is getattr(e, 'is_' + name), (e, name)


def test_the_other_direction_of_the_definitions() -> None:
    # R8
    symbols = [Symbol('a', real=True, irrational=False), Symbol('a', real=True, noninteger=False),
               Symbol('a', complex=True, transcendental=False), Symbol('a', complex=True, noninteger=False)]
    for s in symbols:
        for name in ('rational', 'integer', 'algebraic', 'irrational', 'real'):
            assert truth(called('is', s, Symbol(name))) is getattr(s, 'is_' + name), (s.assumptions0, name)


def test_contradictory_facts_of_a_dummy() -> None:
    # 9866109f: the dummies of the shared facts of the bounds, of posify and of a subject which is not asked about
    half = Symbol('h', noninteger=True)
    for total in (Sum(x, (x, 1, 3)), Sum(half, (half, 1, 3)), Sum(x**2, (x, 0, n))):
        assert called('sum_doit', total) == total.doit(), total
    infinite = Symbol('i', infinite=True)
    for e in (infinite + x, I*infinite, x*y):
        wanted, back = posify(e)
        got = op('powsimp', 'posify', e)
        assert rc.sstr(got.args[0]) == str(wanted) and len(got.args[1].args) == len(back), e
    for proposition, given in ((Q.positive(x), Q.positive(x) & Q.zero(y) & Q.nonzero(y)),
                               (Q.real(x), Q.integer(x) & Q.positive(infinite))):
        got_ask = raised(lambda: truth(called('ask', proposition, given)))
        assert got_ask == raised(lambda: ask(proposition, given)), (proposition, given)


@pytest.mark.parametrize('text', ['sin(x)', 'x*y', 'exp(x)*f(x)'])
def test_plain_substitutions_are_unchanged(text: str) -> None:
    e = sympify(text)
    for new in (y, x + 1, Integer(2)):
        assert rc.subs(e, x, new) == e.subs(x, new)
