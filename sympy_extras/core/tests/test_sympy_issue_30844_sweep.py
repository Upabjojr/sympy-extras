"""A second sweep of sympy/sympy#30844 for the string printers (``sstr``,
``srepr`` and the ``str`` of the ring elements): the items which the
other tests of the core do not assert, each with the item it belongs to
and what SymPy prints.
"""
from __future__ import annotations

from fractions import Fraction

from sympy.testing.pytest import raises

from sympy_extras._testing import untyped
from sympy_extras.core import (And, Basic, Derivative, Eq, Float, Function, Integer, Lambda, Mod, Mul, Not, Or, Order,
    Pow, Rational, Subs, Symbol, srepr, sstr)
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.limits import Limit
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
from sympy_extras.polys.domains import GF, QQ, ZZ
from sympy_extras.polys.domains.fractionfield import FractionField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.rings import PolyRing
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import Complement, Contains, FiniteSet, Interval, Reals

x, y, z, n, t, p, q, r = (Symbol(name) for name in 'xyzntpqr')
f = Function('f')


# ---------------------------------------------------------------------
# StrPrinter

def test_float_of_a_low_precision() -> None:
    # sympy/sympy#30844: str(Float(0.1, precision=4)) -> '0.e-1' (no digit at all below 5 bits, which reads
    # back as zero)
    low = Float(0.1, precision=4)
    assert sstr(low) == '0.1'
    for value in (0.1, 0.25, 3.0, 100.0):
        for precision in (1, 2, 3, 4, 5, 8):
            text = sstr(Float(value, precision=precision))
            # the printed number has at least one significant digit: it is never zero, and it is the value
            # up to the rounding of the binary and of the one decimal digit
            assert float(text) != 0 and abs(float(text) - value) <= value / 2, (value, precision, text)


def test_precedence_of_the_items_listed_for_the_other_printers() -> None:
    # sympy/sympy#30844 lists these for the LaTeX and the pretty printers; the string printer must keep the
    # trees apart too
    # root cause 1: Mod(-x, y) and -Mod(x, y) both print "- x \bmod y"
    assert sstr(Mod(-x, y)) == 'Mod(-x, y)' and sstr(Mul(-1, Mod(x, y))) == '-Mod(x, y)'
    assert sstr(Mod(x, Mod(y, z))) != sstr(Mod(Mod(x, y), z))
    # root cause 4: \neg x > y
    assert sstr(Not(x > y)) == '~(x > y)' and sstr(Not(And(p, q))) == '~(p & q)'
    assert sstr(Not(Contains(x, Interval(0, 1)))) == '~Contains(x, Interval(0, 1))'
    assert sstr(And(Or(p, q), r)) == '(p | q) & r'
    # root cause 5: 2/3**x, -1/2**n + x, -2.5**n
    assert sstr(Pow(Rational(2, 3), x)) == '(2/3)**x' and sstr(Pow(Rational(-1, 2), n) + x) == '(-1/2)**n + x'
    assert sstr(Pow(Float(-2.5), n)) == '(-2.5)**n' and sstr(Pow(Integer(-2), x)) == '(-2)**x'
    # M(2, M(-y, z)) -> 2 - y z; Mul(x, -1, 2) -> x*-2
    assert sstr(Mul(2, Mul(-1, y, z))) == '2*(-y*z)' and sstr(Mul(x, Mul(Mul(-1, y), z))) == 'x*(-y)*z'
    assert sstr(Mul(x, -1, 2)) == 'x*(-1)*2' and sstr(Mul(x, Integer(-2))) == 'x*(-2)'
    # ConditionSet(x, Or(x > 1, x < 0), Reals) -> x in R and x > 1 or x < 0
    assert sstr(ConditionSet(x, Or(x > 1, x < 0), Reals)) == 'ConditionSet(x, (x > 1) | (x < 0), Reals)'
    # Complement(X, Complement(Y, Z)) prints like (X \ Y) \ Z
    X, Y, Z = Interval(0, 1), Interval(2, 3), FiniteSet(5)
    assert sstr(Complement(X, Complement(Y, Z))) != sstr(Complement(Complement(X, Y), Z))


def test_the_sides_of_a_relation_are_expressions() -> None:
    # sympy/sympy#30844, root cause 3: Eq(x, Eq(y, z)) prints "x = y = z", Eq(Eq(x, y), False)
    # "x = y = False", Eq(And(p, q), Or(p, q)) "p & q = p | q" in every printer. These trees do not exist here:
    # a relation, a connective or a truth value is refused as a side
    raises(TypeError, lambda: untyped(Eq)(x, Eq(y, z)))
    raises(TypeError, lambda: untyped(Eq)(Eq(x, y), False))
    raises(TypeError, lambda: untyped(Eq)(And(p, q), Or(p, q)))
    raises(TypeError, lambda: untyped(Eq)(Not(p), q))


# ---------------------------------------------------------------------
# srepr

def test_srepr_is_evaluable() -> None:
    # sympy/sympy#30844, "srepr, not evaluable": ExprCondPair (every Piecewise) and AccumulationBounds are
    # not names of the namespace of SymPy, so that eval(srepr(e)) raises NameError; here every head which
    # srepr prints is the name of a class or of a function of the package, and the tree is rebuilt
    from sympy_extras import core
    namespace: dict[str, object] = {name: vars(core)[name] for name in core.__all__}
    namespace.update({'Piecewise': Piecewise, 'ExprCondPair': ExprCondPair, 'AccumBounds': AccumBounds,
                      'Interval': Interval, 'Limit': Limit})
    trees: list[Basic] = [Piecewise((x, x > 0), (y, True)), AccumBounds(0, 1), Lambda(x, x**2), Interval(0, 1),
                          Subs(f(x), x, 1), Derivative(f(x), (x, 2)), Order(x), Float(1.5), Rational(1, 2),
                          Pow(Piecewise((x, x > 0), (y, True)), 2)]
    for e in trees:
        assert eval(srepr(e), dict(namespace)) == e, srepr(e)
    assert srepr(Piecewise((x, x > 0), (y, True))) == \
        "Piecewise(ExprCondPair(Symbol('x'), Gt(Symbol('x'), Integer(0))), ExprCondPair(Symbol('y'), True))"
    assert srepr(AccumBounds(0, 1)) == 'AccumBounds(Integer(0), Integer(1))'


# ---------------------------------------------------------------------
# the elements of the polynomial rings

def test_ring_elements_over_the_rationals() -> None:
    # sympy/sympy#30844: ring('x', QQ); qx - QQ(1, 2) -> "x - \mathtt{\text{-1/2}}" in LaTeX with the Python
    # ground types (the sign of the coefficient is not seen); the string of the element here
    R = PolyRing(QQ, ['x'])
    X = R.gens[0]
    assert str(X - R.term((0,), Fraction(1, 2))) == 'x - 1/2'
    assert str(R.term((2,), Fraction(-1, 2)) + X) == '-1/2*x**2 + x'
    # srepr: the coefficients over QQ come back as floats ([((1,), 1/2)]); the repr keeps them exact
    assert repr(R.term((1,), Fraction(1, 2))) == 'PolyElement({(1,): Fraction(1, 2)}, QQ[x])'


def test_ring_elements_over_a_finite_field_and_in_several_variables() -> None:
    # sympy/sympy#30844: the elements over GF print "3 mod 5*x**2"
    R5 = PolyRing(GF(5), ['x'])
    assert str(R5.term((2,), 3) + R5.term((0,), 4)) == '3*x**2 + 4'
    # the signs of the terms over ZZ
    R = PolyRing(ZZ, ['x', 'y'])
    a, b = R.gens
    assert str(a*b - a - R.one) == 'x*y - x - 1' and str(-a) == '-x' and str(-R.one) == '-1'
    assert str(R.zero) == '0' and str(a*a*b - b - b) == 'x**2*y - 2*y'


def test_ring_element_with_a_negative_fraction_as_constant_term() -> None:
    # sympy/sympy#30844: ring('v', ZZ.frac_field(t)); str(v + K.from_sympy((1 - t)/t)) -> "v - (-t + 1)/t",
    # which is v - (1 - t)/t: the sign is taken off a string which starts with a bracket
    K = FractionField(PolynomialRing(QQ, 't'))
    R = PolyRing(K, ['v'])
    text = str(R.gens[0] + R.term((0,), K.from_expr((1 - t)/t)))
    assert text == 'v + (1 - t)/t'
    # the value of the printed form is the value of the element
    values = {'v': 5.0, 't': 3.0}
    assert abs(eval(text, dict(values)) - (5.0 + (1.0 - 3.0)/3.0)) < 1e-12
