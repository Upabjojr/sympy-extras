"""Oracle tests of the accumulation bounds against SymPy."""
import sympy

from sympy_extras.interop import expr_from_sympy, to_sympy
from sympy_extras.core.symbol import Symbol

s = sympy
AB = s.AccumBounds
pi = s.pi
q = s.Symbol('q')
Q = Symbol('q')

BOUNDS = [AB(-1, 1), AB(0, pi), AB(pi/3, 2*pi/3), AB(0, s.oo), AB(-s.oo, s.oo), AB(1, 2), AB(-pi, pi/4),
          AB(pi/2, 3*pi/2), AB(2, 7), AB(-3, -1), AB(0, 1), AB(s.Rational(1, 2), 4)]
TEMPLATES = ['sin(q)', 'cos(q)', 'tan(q)', 'cot(q)', 'exp(q)', 'log(q)', 'atan(q)', 'q**2', 'q**3', '1/q', 'q**(-2)',
             'Abs(q)', 'sqrt(q)', '2**q', 'q + 4', '3*q', 'q - 1/2', '-q', 'frac(q)']


# an even negative power of bounds with zero inside: from the smaller endpoint value up; SymPy goes
# through 1/bounds, the whole line, and has (0, oo) (sympy/sympy#31275, V222)
TIGHTER = {('AccumBounds(-1, 1)', 'q**(-2)'): 'AccumBounds(1, oo)',
           ('AccumBounds(-pi, pi/4)', 'q**(-2)'): 'AccumBounds(pi**(-2), oo)'}


# SymPy keeps the node (and frac(q) of every bounds): the exact ranges, checked in test_ranges_of_functions
OURS = ('atan(q)', 'Abs(q)', 'frac(q)')


def test_functions_of_bounds_match_sympy() -> None:
    for b in BOUNDS:
        for text in TEMPLATES:
            if text in OURS:
                continue
            template = s.sympify(text)
            want = TIGHTER.get((str(b), text), str(template.subs(q, b)))
            got = str(to_sympy(expr_from_sympy(template).subs(Q, expr_from_sympy(b)), evaluate=False))
            assert got == want, (b, text)


def test_arithmetic_of_bounds_matches_sympy() -> None:
    for a in BOUNDS:
        for b in BOUNDS[:6]:
            for op in (lambda u, v: u + v, lambda u, v: u - v, lambda u, v: u * v, lambda u, v: u / v):
                try:
                    want = str(op(a, b))
                except Exception as error:
                    want = type(error).__name__
                try:
                    got = str(to_sympy(op(expr_from_sympy(a), expr_from_sympy(b)), evaluate=False))
                except Exception as error:
                    got = type(error).__name__
                assert got == want, (a, b)


def test_nan_in_a_sum_of_bounds() -> None:
    from sympy_extras.core.add import add
    from sympy_extras.core.numbers import Integer, nan
    from sympy_extras.functions import log
    b = expr_from_sympy(AB(-1, 1))
    # the sum recursed without end: nan was not absorbed in the
    # coefficient of the bounds (SymPy's Add.flatten returns nan at once)
    assert add(nan, b) == nan and add(nan, -b, Integer(1)) == nan
    assert str(to_sympy((log(Q) - Q + 1).subs(Q, expr_from_sympy(AB(-1, 1))))) == str(s.nan)


def test_evalf_of_a_function_of_bounds() -> None:
    from sympy_extras.core import oo
    from sympy_extras.core import pi as core_pi
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.functions import asin, atan
    b = AccumBounds(0, oo)
    # evalf recursed without end on a product -f(bounds), a number without a value (it was found on
    # -atan(AccumBounds(0, oo)), which has its value since; asin is not real on these bounds)
    e = -asin(b)
    assert str(e.evalf(30)) == '-asin(AccumBounds(0, oo))'
    # SymPy keeps AccumBounds(-atan(AccumBounds(0, oo)), oo)
    assert b - atan(b) == AccumBounds(-core_pi/2, oo)


def test_ranges_of_functions() -> None:
    # Abs(AccumBounds(-1, 1)) stayed a node (SymPy 1.14 too), so that the limit of Abs(sin(x)) at oo was
    # this node; checked on a grid of the bounds: the values lie in the range and reach its ends
    import mpmath
    from sympy_extras.core import Expr, Integer, Rational, oo
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.functions import (abs_, acos, acosh, acot, asin, asinh, atan, atanh, ceiling, cosh, coth, erf,
                                        erfc, floor, frac, max_, min_, sign, sinh, tanh)
    half = Rational(1, 2)
    pairs = [(Integer(-1), Integer(1)), (Integer(0), Integer(1)), (Integer(1), Integer(2)), (Integer(-2), Integer(-1)),
             (Integer(-1), Integer(0)), (Integer(-1), Integer(2)), (-half, half), (half, 5*half), (Integer(2), Integer(7)),
             (Rational(5, 4), Rational(7, 4))]
    checked = 0
    for f in (abs_, acos, acosh, acot, asin, asinh, atan, atanh, ceiling, cosh, coth, erf, erfc, floor, frac, sign,
              sinh, tanh, lambda b: max_(b, half), lambda b: min_(b, half)):
        for low, high in pairs:
            found = f(AccumBounds(low, high))
            if found.has(AccumBounds) and not isinstance(found, AccumBounds):
                continue  # (a jump at an end, or values which are not real)
            assert isinstance(found, Expr)
            least, most = found.args if isinstance(found, AccumBounds) else (found, found)
            values = [mpmath.mpf(str(f(low + (high - low)*Rational(i, 400)).evalf(20))) for i in range(1, 400)]
            ends = [mpmath.mpf('inf')*(1 if e == oo else -1) if e in (oo, -oo) else mpmath.mpf(str(e.evalf(20)))
                    for e in (least, most) if isinstance(e, Expr)]
            assert ends[0] - 1e-15 <= min(values) and max(values) <= ends[1] + 1e-15, (found, low, high)
            assert ends[0] == -mpmath.inf or min(values) - ends[0] < 0.15*(1 + abs(ends[0])), (found, low, high)
            assert ends[1] == mpmath.inf or ends[1] - max(values) < 0.15*(1 + abs(ends[1])), (found, low, high)
            checked += 1
    assert checked > 120
    # a jump at an end of the bounds: sin(x)**2 - 1/x accumulates on them and is negative at times
    for unknown in (sign(AccumBounds(0, 1)), floor(AccumBounds(-1, 1)), frac(AccumBounds(0, 1))):
        assert not isinstance(unknown, AccumBounds) and unknown.has(AccumBounds)
    assert atan(AccumBounds(-oo, oo)).args[1] == atan(oo)
    assert abs_(AccumBounds(-oo, 1)) == cosh(AccumBounds(0, oo)) - 1 == AccumBounds(0, oo)


def test_even_negative_power_of_bounds_with_zero_inside() -> None:
    # sympy/sympy#31275, V222: the values of a**(-2) on [-1, 3] without 0 are [1/9, oo)
    from sympy_extras.core.accumbounds import accum_bounds
    from sympy_extras.core.numbers import Integer, Rational, oo
    assert accum_bounds(-1, 3)**(-2) == accum_bounds(Rational(1, 9), oo)
    assert accum_bounds(-2, 1)**(-4) == accum_bounds(Rational(1, 16), oo)
    assert accum_bounds(-oo, 1)**(-2) == accum_bounds(Integer(0), oo)
    assert accum_bounds(0, 3)**(-2) == accum_bounds(Rational(1, 9), oo)
    # an odd power takes every value but those near zero: the whole line stays
    assert accum_bounds(-1, 2)**(-3) == accum_bounds(-oo, oo)


def test_negative_even_power_around_zero() -> None:
    # sympy/sympy#31275, V34: on [-1, 3] without 0 the infimum of x**(-2) is
    # 1/9, at x = 3; SymPy answers AccumBounds(0, oo)
    from sympy_extras.core import Integer, Rational, oo
    from sympy_extras.core.accumbounds import accum_bounds
    assert accum_bounds(-1, 3)**(-2) == accum_bounds(Rational(1, 9), oo)
    assert accum_bounds(-2, 3)**(-4) == accum_bounds(Rational(1, 81), oo)
    assert accum_bounds(-3, 1)**(-2) == accum_bounds(Rational(1, 9), oo)
    assert accum_bounds(0, 3)**(-2) == accum_bounds(Rational(1, 9), oo)
    assert accum_bounds(-oo, oo)**(-2) == accum_bounds(0, oo)
    assert accum_bounds(-1, 3)**(-3) == accum_bounds(-oo, oo)
    # the values on a grid lie in the bounds, and reach the lower one
    values = [Rational(k, 100)**(-2) for k in range(-100, 301) if k != 0]
    assert Rational(1, 9) in values and Integer(1) in values
    assert all((v - Rational(1, 9)).is_nonnegative is True for v in values)


def test_zoo_times_bounds_times_a_factor() -> None:
    # zoo*AccumBounds(-pi/2, pi/2)*sqrt(3) (zoo*atan(zoo)*sqrt(3), met by the
    # substitution of a = 0 in a case of an integral) raised RecursionError:
    # the product zoo*bounds was handed back to mul as the coefficient,
    # which opened it again without end
    from sympy_extras.core import Integer, mul, nan, oo, sqrt, zoo
    from sympy_extras.core import pi as core_pi
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.mul import Mul
    from sympy_extras.functions import atan
    quarter = AccumBounds(-core_pi/2, core_pi/2)
    assert atan(zoo) == quarter
    assert zoo*atan(zoo)*sqrt(3) == Mul(quarter, zoo)
    unit = AccumBounds(-1, 1)
    kept = Mul(unit, zoo)
    # the bounds hold 0, where zoo*0 is nan: the product stays (SymPy has
    # zoo for zoo*AccumBounds(-1, 1)*2 and the product for
    # sqrt(3)*zoo*AccumBounds(-1, 1))
    assert zoo*unit == kept and unit*zoo == kept
    assert zoo*unit*2 == kept
    assert zoo*unit*sqrt(3) == kept
    assert sqrt(3)*(zoo*unit) == kept
    assert sqrt(3)*zoo*unit == kept
    assert mul(zoo, unit, sqrt(3)) == kept
    assert mul(sqrt(3), unit, zoo) == kept
    assert mul(2, unit, zoo) == kept and mul(unit, zoo, -2) == kept
    assert zoo*unit*zoo == kept
    # every order of the factors with a symbol gives one product
    with_symbol = [mul(zoo, unit, Q), mul(unit, zoo, Q), mul(Q, unit, zoo), unit*zoo*Q, zoo*unit*Q, Q*zoo*unit,
                   mul(Q, unit, zoo, 2), Q*(zoo*unit), zoo*unit*Q*sqrt(3)]
    assert all(e == with_symbol[0] for e in with_symbol)
    assert with_symbol[0].has(unit) and with_symbol[0].has(zoo) and with_symbol[0].has(Q)
    assert with_symbol[0].subs(Q, 2) == kept
    assert with_symbol[0].subs(Q, 0) == nan
    # two bounds combine under zoo; 0 and nan decide
    assert zoo*unit*AccumBounds(2, 3) == Mul(AccumBounds(-3, 3), zoo)
    assert AccumBounds(2, 3)*(zoo*unit) == Mul(AccumBounds(-3, 3), zoo)
    assert zoo*unit*0 == nan and mul(0, unit, zoo) == nan
    assert nan*unit == nan and unit*nan == nan and mul(nan, unit, Q) == nan
    # the real infinities scale the bounds as before, in any order
    assert oo*AccumBounds(0, 1) == AccumBounds(0, oo)
    assert oo*AccumBounds(0, 1)*sqrt(2) == AccumBounds(0, oo)
    assert -oo*AccumBounds(0, 1)*sqrt(2) == AccumBounds(-oo, 0)
    assert mul(oo, AccumBounds(0, 1), sqrt(2)) == mul(AccumBounds(0, 1), sqrt(2), oo)
    assert mul(Q, AccumBounds(0, 1), oo) == mul(oo, Q, AccumBounds(0, 1)) == Mul(AccumBounds(0, oo), Q)
    assert mul(2, unit, Q, 3) == Mul(AccumBounds(-6, 6), Q)
    assert mul(0, unit, Q) == Integer(0)


def test_bounds_plus_zoo() -> None:
    # RecursionError, so that limit(sin(1/(x - 1/2)) - 1/floor(x + 1/3), x, 1/2) raised it (SymPy: the sum)
    from sympy_extras.core import Symbol, zoo
    from sympy_extras.core.accumbounds import AccumBounds
    y = Symbol('y')
    assert str(AccumBounds(-1, 1) + zoo) == 'AccumBounds(-1, 1) + zoo'
    assert str(AccumBounds(-1, 1) + zoo + y) in ('y + AccumBounds(-1, 1) + zoo', 'AccumBounds(-1, 1) + zoo + y')
    assert (zoo + AccumBounds(-1, 1) + 3).has(zoo)
