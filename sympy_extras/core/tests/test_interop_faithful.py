"""The conversion to SymPy keeps the nodes which the rules here keep: SymPy's
constructors evaluate some of them by rules which are wrong at their
arguments (found by a random audit of the two faces of the package,
native and SymPy, round 35)."""
from __future__ import annotations

import mpmath
import sympy

from sympy_extras.core import Basic, Expr, Function, Integer, Rational, Symbol, I, sympify
from sympy_extras.functions.special.polynomials import Legendre
from sympy_extras.interop import from_sympy, sympy_expr, to_sympy


def _round_trip(text: str) -> tuple[Basic, sympy.Basic]:
    e = sympify(text)
    s = to_sympy(e)
    assert from_sympy(s) == e, (text, s)
    return e, s


def _value(e: Basic, x: Symbol, at: Expr) -> complex:
    assert isinstance(e, Expr)
    return complex(sympy_expr(to_sympy(e.subs(x, at).evalf(30))))


def _number(e: Basic) -> complex:
    assert isinstance(e, Expr)
    return complex(sympy_expr(to_sympy(e.evalf(30))))


def test_orthogonal_polynomials_of_a_noninteger_degree_stay() -> None:
    x = Symbol('x')
    # SymPy evaluated these to 0, 1, 1 (wrong values: the mpmath values below)
    e, s = _round_trip('gegenbauer(-3/2, x, -6/5)')
    assert s != 0
    assert abs(_value(e, x, Rational(-15, 7) + I*Rational(20, 9))
               - complex(mpmath.gegenbauer(-1.5, mpmath.mpc(-15/7, 20/9), -1.2))) < 1e-9
    e, s = _round_trip('jacobi(1/2, 3, 0, x)')
    assert s != 1
    assert abs(_value(e, x, Integer(3)) - complex(mpmath.jacobi(0.5, 3, 0, 3))) < 1e-9
    e, s = _round_trip('assoc_laguerre(1/2, 1, -x)')
    assert s != 1
    assert abs(_value(e, x, Integer(2)) - complex(mpmath.laguerre(0.5, 1, -2))) < 1e-9
    # the reflection (-1)**n*f(n, x) of SymPy holds for an integer degree only
    e, s = _round_trip('chebyshevu(-I, -1/3)')
    assert abs(_number(e) - complex(mpmath.chebyu(-1j, -mpmath.mpf(1)/3))) < 1e-9
    for text in ['chebyshevt(n + 1/2, -x)', 'jacobi(n, a, b, -x)', 'gegenbauer(n, a, -x)']:
        _round_trip(text)
    # oo at infinity is wrong for the degree 0, zoo at -1 for the polynomials
    for text in ['legendre(n, oo)', 'chebyshevt(n, oo)', 'hermite(n, oo)', 'laguerre(n, oo)',
                 'gegenbauer(n, 2, -1)']:
        _round_trip(text)
    # SymPy's constructor raised TypeError: bad operand type for unary -: 'NoneType'
    _round_trip('chebyshevu(-1/2, x)')
    # the nodes which the rules here evaluate are still evaluated
    assert to_sympy(Legendre(Integer(2), x)) == sympy.Rational(3, 2)*sympy.Symbol('x')**2 - sympy.Rational(1, 2)


def test_spherical_harmonics_of_a_noninteger_order_stay() -> None:
    # SymPy reflected the order (I*exp(-I)*Ynm(1, 1/2, 1, 1)) and conjugated
    # Ynm by the rule of the integer orders
    e, s = _round_trip('Ynm(1, -1/2, 1, 1)')
    assert abs(_number(e) - complex(mpmath.spherharm(1, -0.5, 1, 1))) < 1e-9
    e, s = _round_trip('conjugate(Ynm(1, 1/2, 1, 1))')
    assert abs(_number(e) - complex(mpmath.conj(mpmath.spherharm(1, 0.5, 1, 1)))) < 1e-9


def test_binomial_of_a_negative_integer_stays() -> None:
    # SymPy's binomial(-2, y) is zoo, wrong at the integers y: binomial(-2, 1) = -2
    e, s = _round_trip('binomial(-2, y)')
    assert e.subs(Symbol('y'), Integer(1)) == -2
    assert s != sympy.zoo


def test_coeff_with_a_symbolic_index_converts() -> None:
    # SymPy's constructor raised ValueError: n is not an integer
    from sympy_extras.series.formal import Coeff
    e = Coeff.apply(Symbol('p', positive=True) + 1, Integer(2), Symbol('n', integer=True))
    assert isinstance(e, Coeff)
    assert from_sympy(to_sympy(e)) == e


def test_undefined_functions_keep_their_numbers_of_arguments() -> None:
    x, y = Symbol('x'), Symbol('y')
    f = Function('f', nargs=2)
    s = to_sympy(f(x, y))
    assert s.func.nargs == sympy.FiniteSet(2)
    assert from_sympy(s) == f(x, y)
    g = sympy.Function('g', nargs=(1, 3))
    back = from_sympy(g(sympy.Symbol('x')))
    assert back == Function('g', nargs=(1, 3))(x)
    assert from_sympy(sympy.Function('h')(sympy.Symbol('x'))) == Function('h')(x)


def test_undefined_functions_keep_their_assumptions() -> None:
    # SymPy keeps the consequences of the assumptions of a function: Function('g', real=True)(z) came back as
    # the application of Function('g', complex=True, extended_real=True, ..., real=True), another function
    z = Symbol('z', negative=True)
    for assumptions in [{'real': True}, {'positive': True}, {'nonzero': True}, {'integer': True, 'negative': True},
                        {'commutative': False}, {}]:
        e = Function('g', **assumptions)(z)
        back = from_sympy(to_sympy(e))
        assert back == e and hash(back) == hash(e), assumptions
    assert Function('g', real=True) == Function('g', real=True, finite=True)
    assert Function('g', real=True) != Function('g') and Function('g', real=True) != Function('g', positive=True)
