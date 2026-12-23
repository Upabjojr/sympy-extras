"""The bugs of sympy/sympy#31279 (a sweep of SymPy's ``sympy/core``) which
the typed core shared, by the names of the items there."""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction

import mpmath
import pytest

from sympy_extras._testing import untyped
from sympy_extras.assumptions.quantifiers import Exists, ForAll
from sympy_extras.assumptions.refine import simplify as simplify_under
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import (AlgebraicNumber, Derivative, Dummy, E, Eq, Expr, Float, Function, I, Integer, Lambda, Mod,
    Ne, O, Pow, Rational, S, Subs, Symbol, Tuple, UnevaluatedExpr, Wild, add, as_expr, eq, ge, gt, igcdex, integer_log,
    integer_nthroot, le, lt, mod, mod_inverse, ne, num_digits, oo, ordered, pi, sqrt, true, vectorize)
from sympy_extras.core.basic import Basic
from sympy_extras.core.cache import cacheit
from sympy_extras.core.limits import Limit
from sympy_extras.core.relational import Le, Lt
from sympy_extras.core.traversal import iterfreeargs
from sympy_extras.core.numbers import mpf_to_fraction
from sympy_extras.functions import atan2, cos, elliptic_f, exp, hyper, log, sin
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.integrals.integral import Integral
from sympy_extras.series.sequences import SeqFormula
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.fancysets import ImageSet, Integers
from sympy_extras.sets.sets import Reals

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
f = Function('f')
A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)


def _value(e: Expr, digits: int = 15) -> mpmath.mpc:
    from sympy_extras.core.evalf import numeric_value
    found = numeric_value(e.evalf(digits), 4*digits)
    assert found is not None
    return found


# ---------------------------------------------------------------------------
# numbers and integer functions

def test_floor_division_of_floats_is_exact() -> None:
    # N1: Float(36)//Float(0.1) was 360, the floor of the rounded quotient, with the remainder of 359
    assert Float(36)//Float(0.1) == 359 and 36//Float(0.1) == 359 and Float(36)//0.1 == 359
    generator = random.Random(1)
    for _ in range(300):
        a, b = generator.uniform(-50, 50), generator.choice([-1, 1])*generator.uniform(0.01, 5)
        q = Float(a)//Float(b)
        assert isinstance(q, Integer) and q.p == math.floor(Fraction(a)/Fraction(b))
    assert Integer(7)//2 == 3 and Integer(-7)//2 == -4 and str(x//2) == 'floor(x/2)'


def test_division_of_floats_is_rounded_once() -> None:
    # N11: a/b was a*(1/b), rounded twice
    assert float(S(9)/Float(2.118883313569249)) == 9/2.118883313569249
    generator = random.Random(2)
    for _ in range(300):
        a, b, n = generator.uniform(-50, 50), generator.uniform(0.01, 5), generator.randint(-30, 30)
        assert float(Float(a)/Float(b)) == a/b and float(Integer(n)/Float(b)) == n/b


def test_integer_functions_refuse_what_is_no_integer() -> None:
    # N12: igcdex(2.5, 3) was (-1.0, 1.0, 0.5); N14: mod_inverse(1, 0) raised ZeroDivisionError
    for function in (igcdex, integer_nthroot, integer_log, num_digits, mod_inverse):
        with pytest.raises(TypeError):
            untyped(function)(2.5, 3)
    assert igcdex(10, 4) == (1, -2, 2) and mod_inverse(3, 5) == 2
    for a in (1, -1, 0, 3):
        with pytest.raises(ValueError):
            mod_inverse(a, 0)
    with pytest.raises(ValueError):
        num_digits(10, 1)


def test_equal_algebraic_numbers_are_equal_nodes() -> None:
    # N16: the coefficients were not reduced modulo the minimal polynomial, and the difference was -2 + 2
    a, b = AlgebraicNumber(sqrt(2), [1, 0, 0]), AlgebraicNumber(sqrt(2), [2])
    assert a == b and hash(a) == hash(b) and a - b == 0
    assert AlgebraicNumber(sqrt(2), [0, 1, 0]) == AlgebraicNumber(sqrt(2), [1, 0])
    c = AlgebraicNumber(sqrt(2) + sqrt(3), [1, 0, 3, 0, 1])
    assert len(c.args[1].args) <= 4
    assert (c.as_expr() - ((sqrt(2) + sqrt(3))**4 + 3*(sqrt(2) + sqrt(3))**2 + 1)).expand() == 0


# ---------------------------------------------------------------------------
# numerical values

def test_int_floor_ceil_of_numbers_near_an_integer() -> None:
    # E1: int(float(e)): int(3 - pi/10**20) was 3
    small = pi/10**20
    assert int(3 - small) == 2 and int(small - 3) == -2 and int(-3 - small) == -3 and int(sqrt(2)/10**16 - 5) == -4
    assert math.floor(-3 - small) == -4 and math.ceil(-3 - small) == -3 and math.trunc(3 - small) == 2
    assert int(pi*10**30) == 3141592653589793238462643383279
    assert int(cos(1)**2 + sin(1)**2) == 1 and int(Rational(-5, 2)) == -2 and int(Float(2.7)) == 2
    with pytest.raises(TypeError):
        int(I)
    with pytest.raises(TypeError):
        int(x)
    with pytest.raises(OverflowError):
        int(oo)
    with pytest.raises(ValueError):
        int(S.NaN)


def test_round_next_to_a_tie() -> None:
    # E4: 5/2 + pi/10**20 was rounded to 2, as the tie 5/2
    small = pi/10**20
    assert (Rational(5, 2) + small).round() == 3 and (Rational(5, 2) - small).round() == 2
    assert (Rational(-7, 2) + small).round() == -3 and Rational(5, 2).round() == 2
    assert (10**20 + Rational(1, 2) + Rational(1, 10**30)).round() == 10**20 + 1
    assert (cos(1)**2 + sin(1)**2 + Rational(3, 2)).round() == 2
    assert str(pi.round(3)) == '3.142' and str((pi + I*pi).round(2)) == '3.14 + 3.14*I'


def test_parts_which_are_exactly_zero_do_not_choose_the_branch() -> None:
    # P4, P5: the rounding error of an imaginary part which is 0 chose the side of the cut
    zero = cos(1)**2 + sin(1)**2 - 1
    cases: list[tuple[Expr, mpmath.mpc]] = [
        (Pow(-2 + I*zero, Rational(1, 3)), mpmath.root(-2, 3)),
        (Pow(-2 + I*zero, S.Half), mpmath.sqrt(-2)), (Log(-2 + I*zero), mpmath.log(-2))]
    c = -I*I**(-1 + I)  # -exp(-pi/2)
    value = -mpmath.exp(-mpmath.pi/2)
    cases += [(sqrt(c), mpmath.sqrt(value)), (c**Rational(1, 3), mpmath.root(value, 3)), (log(c), mpmath.log(value))]
    for e, wanted in cases:
        assert abs(_value(e) - wanted) < 1e-13, e
    assert '*I' not in str(c.evalf(30))
    # a small part which is there does choose it
    for digits in (40, 400):
        assert mpmath.im(_value(sqrt(-1 - I/Integer(10)**digits))) < 0
        assert mpmath.im(_value(sqrt(-1 + I/Integer(10)**digits))) > 0


def test_sums_with_cancelling_terms() -> None:
    # P1: Sum((-100)**n/n!) was -9.9e-44
    n = Symbol('n', integer=True)
    from sympy_extras.functions import factorial
    for q in (Integer(-100), Integer(-20), Rational(-81, 2)):
        for digits in (15, 40):
            got = _value(Sum(q**n/factorial(n), (n, 0, oo)), digits)
            with mpmath.workdps(digits + 10):
                wanted = mpmath.exp(mpmath.mpf(q.p)/q.q)
                assert abs(got/wanted - 1) < mpmath.mpf(10)**(3 - digits), (q, digits)
    got = _value(Sum((-20*pi)**n/factorial(n), (n, 0, oo)))
    assert abs(got/mpmath.exp(-20*mpmath.pi) - 1) < 1e-12
    got = _value(Sum(Integer(-40)**n/factorial(n), (n, 0, 300)))
    assert abs(got/mpmath.exp(-40) - 1) < 1e-12


# ---------------------------------------------------------------------------
# methods of Expr

def test_equals_of_unevaluated_operations() -> None:
    # E2: a sum which is 0 was said not to be, having no Add
    assert Sum(x, (x, -2, 2)).equals(0) is not False
    assert (y*Sum(x, (x, -2, 2))).equals(0) is not False
    assert Sum(x, (x, 0, 2)).equals(0) is False and Sum(x, (x, 0, 2)).equals(3) is True
    assert Integral(sin(x), x, -1, 1).equals(0) is not False
    # (a sum to a symbolic bound was tried at a complex number and did not return)
    assert Sum(x, (x, 0, y)).equals(0) is not True


def test_is_constant_across_a_jump() -> None:
    # E3: atan2(x, x), pi/4 or -3*pi/4, was constant by its derivative 0
    assert atan2(x, x).is_constant() is not True
    assert (sin(x)**2 + cos(x)**2).is_constant() is True and (log(2*x) - log(x)).is_constant() is not False


def test_order_number_of_logarithms_and_series_with_them() -> None:
    # E5: O(log(x)/x) was of order 1, O(log(x)) raised NotImplementedError
    assert [O(e).getn() for e in (log(x)/x, 1/x, log(x), log(x)**2/x**2, x*log(x), 1/(x*log(x)))] == [-1, -1, 0, -2, 1, -1]
    e = log(x)*sin(x)**2/x**4
    assert e.series(x, 0, 0).removeO() == log(x)/x**2
    assert e.series(x, 0, 2).removeO() == log(x)/x**2 - log(x)/3
    assert (exp(x)*log(x)).series(x, 0, 2).removeO() == log(x) + x*log(x)


def test_finite_lseries_end() -> None:
    # E6: the terms of a function which is a polynomial only by an identity did not end
    for e, terms in ((sin(x)**2 + cos(x)**2, [1]), (sqrt(x**2 + 2*x + 1), [1, x]),
                     (x + sin(x)*cos(x) - sin(2*x)/2, [x]), ((1 + x)**2, [1, 2*x, x**2])):
        assert list(itertools.islice(e.lseries(x), 6)) == terms


def test_unevaluated_expr_is_commutative() -> None:
    # E9: the commutativity of UnevaluatedExpr(x) was not known
    assert UnevaluatedExpr(x).is_commutative is True and UnevaluatedExpr(A).is_commutative is False


def test_is_polynomial_of_a_function_is_false() -> None:
    # E10: exp(x).is_polynomial(x) was None, that of 2*exp(x) False
    for e in (exp(x), 2*exp(x), exp(x) + 1):
        assert e.is_polynomial(x) is False and e.is_rational_function(x) is False and e.is_algebraic_expr(x) is False
    assert exp(y).is_polynomial(x) is True and sqrt(x).is_algebraic_expr(x) is True


def test_extraction_of_noncommutative_factors() -> None:
    # E12: (A*B).extract_multiplicatively(B) was A, and B*A is not A*B
    assert (A*B).extract_multiplicatively(B) is None and (B*A**2).extract_multiplicatively(A) is None
    for e, c in ((A*B, A), (A*B, A*B), (A**2*B, A), (2*A*B, 2), (x*A*B, x*A), (x*A*B, x)):
        rest = Expr.extract_multiplicatively(e, c)
        assert rest is not None and c*rest == e


# ---------------------------------------------------------------------------
# bound variables

def test_lambda_puts_in_its_arguments_at_once() -> None:
    # F7: the arguments were put in one after the other: 3*x
    assert Lambda((x, y), x + 2*y)(y, x) == y + 2*x
    assert Lambda((x, y), f(x, y))(y + 1, x*y) == f(y + 1, x*y)


def test_substitution_does_not_capture_bound_variables() -> None:
    # F7 and its siblings: Lambda(x, x*y).subs(y, x) was Lambda(x, x**2), the integral of x*y over x was that of x**2
    moved = Lambda(x, x*y).subs(y, x)
    assert isinstance(moved, Lambda) and moved(5) == 5*x
    assert Lambda(x, x*y).subs(x, y) == Lambda(x, x*y) and Lambda(x, x*y).subs(x, 3) == Lambda(x, x*y)
    assert Lambda(x, Integral(x*y, y, 0, 1))(y).doit() == y/2
    assert Lambda(x, Sum(x*y, (y, 1, 3)))(y).doit() == 6*y
    assert Integral(x*y, x, 0, 1).subs(y, x).doit() == x/2 and Integral(x*y, x, 0, y).subs(y, x).doit() == x**3/2
    assert Sum(x*y, (x, 1, 3)).subs(y, x).doit() == 6*x
    # a bound is outside of the scope of its variable, inside of that of the next limits
    nested = Sum(x*y*z, (y, 1, x), (x, 1, z))
    for new in (x, y):
        assert nested.subs(z, new).subs(new, 3).doit() == nested.subs(z, 3).doit()
    assert (Limit(sin(x)/x + y, x, 0).subs(y, x)).doit() == x + 1
    sequence = SeqFormula(x*y, (x, 0, oo)).subs(y, x)
    assert isinstance(sequence, SeqFormula) and sequence.coeff(3) == 3*x
    for quantified in (ForAll(x, x > y), Exists(x, x > y)):
        assert quantified.subs(y, x + 1).free_symbols == {x}
    assert ConditionSet(x, x > y, Reals).subs(y, x).free_symbols == {x}
    assert ImageSet(Tuple(x), x*y, Integers).subs(y, x).free_symbols == {x}


def test_subs_puts_in_its_points_at_once() -> None:
    # F4: the value was the one of the points put in one after the other, the derivative and the free symbols
    # those of the points put in at once
    s = Subs(x, (x, y), (y, z))
    assert s.doit() == y and s.diff(z) == 0 and s.free_symbols == {y, z}
    assert Subs(x + 2*y, (x, y), (y, x)).doit() == y + 2*x
    assert Subs(f(x).diff(x) + y, (x, y), (2, x)).doit().free_symbols == {x}
    from sympy_extras.interop import expr_from_sympy, to_sympy
    assert expr_from_sympy(to_sympy(s).doit()) == y


def test_leading_term_and_series_of_subs() -> None:
    # F6: the leading term was in the bound variable: y, sin(y)
    assert Subs(sin(y), y, x).as_leading_term(x) == x and Subs(sin(y), y, 2*x).as_leading_term(x) == 2*x
    assert Subs(f(y).diff(y), y, 2*x).as_leading_term(x) == Subs(f(y).diff(y), y, 0)
    assert Subs(sin(y), y, 2*x).series(x, 0, 4).removeO() == 2*x - 4*x**3/3
    second = as_expr(Subs(f(y).diff(y), y, 2*x).series(x, 0, 2).removeO())
    assert as_expr(second).coeff(x) == 2*Subs(f(y).diff(y, 2), y, 0)


def test_derivative_refuses_a_function_as_a_count() -> None:
    # F9: Derivative(e, x, f(x), x) was the derivative of order f(x) + 1
    with pytest.raises(TypeError):
        Derivative(f(x)**2, x, f(x), x)
    n = Symbol('n', integer=True)
    assert Derivative(f(x), x, n + 1) == Derivative(f(x), (x, n + 1))


def test_vectorize_without_positions() -> None:
    # F14: vectorize() did nothing
    @vectorize()
    def double(a: int, b: int = 0) -> int:
        return 2*a + b
    assert double([1, 2]) == [2, 4] and double([1, 2], [10, 20]) == [[12, 22], [14, 24]] and double(3) == 6


def test_scopes_of_bound_variables() -> None:
    # B4: a definite integral had no bound symbol, and the bounds of a sum were renamed with its variable
    assert Integral(x, x, 0, 1).dummy_eq(Integral(y, y, 0, 1)) and Integral(x, x, 0, x).dummy_eq(Integral(y, y, 0, x))
    assert Sum(x, (x, 0, x)).dummy_eq(Sum(y, (y, 0, x))) and not Sum(x, (x, 0, x)).dummy_eq(Sum(y, (y, 0, z)))
    assert Limit(sin(x), x, 0).dummy_eq(Limit(sin(y), y, 0))
    assert Sum(x, (x, 0, x)).as_dummy().free_symbols == {x}
    bodies: list[tuple[Basic, bool]] = [
        (Integral(x*y, x, 0, 1), False), (Integral(x*y, x, 0, x), True), (Sum(x, (x, 0, x)), True),
        (Sum(x, (x, 0, 3)), False), (Subs(x + y, x, x), True), (Subs(x + y, x, 1), False), (Integral(x, x), True)]
    for e, free in bodies:
        assert e.has_xfree({x}) is free and (x in iterfreeargs(e)) is free
    # the variables of nested nodes were confused: the integrals of x*y and of x**2
    inner, other = Integral(x*y, x, 0, 1), Integral(x*x, x, 0, 1)
    assert not Integral(inner, y, 0, 1).dummy_eq(Integral(other, y, 0, 1))
    assert Integral(inner, y, 0, 1).dummy_eq(Integral(Integral(x*z, x, 0, 1), z, 0, 1))


# ---------------------------------------------------------------------------
# orders of the arguments, caches

def test_arguments_which_differ_are_not_tied() -> None:
    # B2: f(x) + g(x) was not g(x) + f(x) for a g of the same name with an assumption; B5: the same for wilds
    for g in (Function('f', real=True), Function('f', nargs=1)):
        assert f(x) != g(x) and f(x) + g(x) == g(x) + f(x) and f(x)*g(x) == g(x)*f(x)
    wilds = [Wild('a'), Wild('a', exclude=[x]), Wild('a', exclude=[y]), Wild('a', properties=[lambda e: e.is_Integer]),
             Wild('a', properties=[lambda e: e.is_Symbol])]
    assert len({add(*p) for p in itertools.permutations(wilds)}) == 1
    assert Wild('a', exclude=[1]).accepts(Integer(1)) is False
    # B9: symbols of the same name were tied in sort_key, and the result depended on the order of the rules
    p = Symbol('x', positive=True)
    assert [s.is_positive for s in ordered([p, x])] == [s.is_positive for s in ordered([x, p])]
    rules: list[tuple[Basic, Basic]] = [(x, p), (p, Integer(1))]
    assert (x + p).subs(dict(rules)) == (x + p).subs(dict(reversed(rules)))


def test_cache_tells_equal_numbers_apart() -> None:
    # B7: 1, 1.0 and True had one entry, and floats which differ in their precision
    @cacheit
    def kind(value: object) -> str:
        return type(value).__name__
    assert [kind(v) for v in (1, 1.0, True)] == ['int', 'float', 'bool']

    @cacheit
    def digits(value: Float) -> int:
        return value._prec
    assert digits(Float('0.5', 15)) < digits(Float('0.5', 40))
    terms = [(Float('0.5', n)*x + x**2).as_leading_term(x).atoms(Float) for n in (15, 40)]
    assert [f._prec for found in terms for f in found if isinstance(f, Float)] == [53, 136]


def test_substitution_for_infinity_reaches_minus_infinity() -> None:
    # A5: (f(oo) - oo).subs(oo, y) was f(y) - oo
    assert (f(oo) - oo).subs(oo, y) == f(y) - y
    assert (f(-oo)*x).subs(oo, y) == f(-y)*x and (f(-oo) + 1).subs(-oo, y) == f(y) + 1


# ---------------------------------------------------------------------------
# relations and assumptions

def test_relations_of_extended_reals() -> None:
    # R2: er < er + 1 was True, and is False at oo; R3: the same for the equations
    er, ep = Symbol('er', extended_real=True), Symbol('ep', extended_positive=True)
    pairs: list[tuple[Expr, Expr]] = [(er, er + 1), (er + 1, er), (ep, 2*ep), (er + ep, er), (ep + 1, ep), (-ep, ep),
                                      (3*ep + 1, 2*ep)]
    for a, b in pairs:
        for function in (lt, le, gt, ge, eq, ne):
            got = function(a, b)
            if got.is_Boolean and not got.free_symbols:
                values: tuple[Expr, ...] = (oo, Integer(3), Rational(1, 2))
                for value in values:
                    at: dict[Basic, Expr] = {er: value, ep: value}
                    try:
                        there = function(a.subs(at), b.subs(at))
                    except TypeError:
                        continue
                    if not a.subs(at).has(S.NaN) and not b.subs(at).has(S.NaN):
                        assert there == got, (function, a, b, value)
    assert le(er, er + 1) == true and lt(-ep, ep) == true
    infinite = Symbol('i', infinite=True)
    assert isinstance(eq(infinite, infinite + 1), Eq) and isinstance(ne(er, er + 1), Ne)
    r = Symbol('r', real=True)
    assert lt(r, r + 1) == true and eq(r, r + 1) == False and eq(x, x + 1) == False  # noqa: E712
    assert simplify_under(Le(ep + 1, ep)) != False and simplify_under(Lt(er, er + 1)) != True  # noqa: E712


def test_mod_of_a_complex_number_is_not_known_real() -> None:
    # P15: Mod(I, 2) was real and nonnegative
    assert Mod(I, 2).is_real is not True and Mod(I, 2).is_nonnegative is not True and mod(z, 2).is_real is None
    r = Symbol('r', real=True)
    assert mod(r, 2).is_nonnegative is True and mod(r, -2).is_nonpositive is True


def test_the_other_direction_of_the_definitions() -> None:
    # R8: a real number which is not irrational was not known rational, ...
    assert Symbol('a', real=True, irrational=False).is_rational is True
    assert Symbol('a', real=True, noninteger=False).is_integer is True
    assert Symbol('a', complex=True, transcendental=False).is_algebraic is True
    assert Symbol('a', complex=True, noninteger=False).is_integer is None and oo.is_integer is False
    # (and a contradiction was accepted)
    for given in ({'real': True, 'irrational': False, 'rational': False}, {'positive': True, 'negative': True},
                  {'extended_real': True, 'noninteger': False, 'even': False, 'odd': False}):
        with pytest.raises(ValueError):
            Symbol('a', **given)
        with pytest.raises(ValueError):
            Dummy('a', **given)
    assert E.is_irrational is True


def test_an_infinite_value_is_not_zero() -> None:
    # evalf wrote 0.0 for a value which mpmath finds infinite (found with sympy/sympy#31281)
    for e in (elliptic_f(2, 1), hyper([Rational(1, 2), Integer(1)], [Rational(1, 3)], Integer(1))):
        assert e.evalf() == e
        assert (1 + e).evalf() != 1 and (2*e).evalf() != 0
    for x in (mpmath.inf, -mpmath.inf, mpmath.nan):
        with pytest.raises(OverflowError):
            mpf_to_fraction(x)
    assert mpf_to_fraction(mpmath.mpf(0)) == 0
