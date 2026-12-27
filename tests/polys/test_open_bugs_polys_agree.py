"""The fixes of the open bugs in ``polys``, ``matrices`` and ``printing`` in
the Rust port, against the Python on the inputs of its regression tests
(``polys/tests/test_poly_ex_domain.py``, ``test_open_bugs_c.py``,
``test_minpoly.py``, ``test_rootoftools.py``, ``test_sympy_issue_30517.py``,
``test_sympy_issue_31643.py``;
``matrices/tests/test_calculus.py``, ``test_statespace.py``,
``test_sympy_issue_31979.py``;
``printing/tests/test_fraction_field_elements.py``)."""
from __future__ import annotations

import re
import time
from fractions import Fraction
from itertools import product
from random import Random
from typing import Any, Callable, Optional, Sequence, Union

import mpmath
import pytest

from sympy_extras.core import E, Float, I, Integer, Rational, Symbol, Tuple, nan, oo, pi, sqrt, zoo
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Derivative, Lambda
from sympy_extras.functions import cos, cot, csc, exp, log, sec, sin, tan
from sympy_extras.functions.elementary.trigonometric import Cot, Csc, Sec
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.calculus import hessian
from sympy_extras.matrices.statespace import realization
from sympy_extras.polys.complexrootof import CRootOf
from sympy_extras.polys.domains.sparsefractionfield import SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import IntegerPolynomialRing, RationalPolynomialRing
from sympy_extras.polys.numberfields.cyclotomic import cyclotomic_minimal_polynomial
from sympy_extras.polys.numberfields.minpoly import minimal_polynomial
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.polyerrors import CoercionFailed
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, discriminant, factor_list, gcd, resultant
from sympy_extras.polys.rootoftools import RootSum
from sympy_extras.printing import latex, pretty
from sympy_extras.settings import settings

from ..conftest import load
from .test_poly_agree import check

rc = load("sympy_extras_rs.core")
x, y, z, a, b, t = (Symbol(name) for name in 'x y z a b t'.split())
s2 = sqrt(2)
# (irreducible: the port writes the root of a reducible polynomial with its irreducible factor)
r = CRootOf(z**5 - z + 1, 0)


def _text(f: Callable[[], object]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    return re.sub(r'\b_([a-zA-Z]+)\d*\b', r'_\1', str(found))


def _agree(rust: Callable[[], object], python: Callable[[], object]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _matrix(M: ExprMatrix) -> Tuple:
    return Tuple(Integer(M.rows), Integer(M.cols), Tuple(*M.entries))


def _polytools(name: str, args: Sequence[Expr], *gens: Expr) -> Any:
    return rc.polytools_call(name, list(args), list(gens))


def _value(e: Expr, prec: int = 80) -> mpmath.mpc:
    found = numeric_value(e, prec)
    assert found is not None, e
    return found


# ---------------------------------------------------------------------------
# Poly over EX and over domains with number generators

EX_PAIRS: list[tuple[Expr, Expr, list[Symbol]]] = [
    (y - r, y + 1, [y]),
    (y**2 - s2, y - s2, [y]),
    (y - pi, y + pi, [y]),
    (y*sin(1) + 1, y - 2, [y]),
    (y**3 - r*y + s2, s2*y - r, [y]),
    (y**2 - r**2, y - r, [y]),
    (y**4 - r*y**2 + s2*y - 1, y - s2, [y]),
    (y**2 - r, y - s2, [y]),
    ((y - s2)*(y + 1)*(y - r), (y - s2)*(y - 3)*(y - r), [y]),
    ((y - s2)**2*(y + 1), y - s2, [y]),
    (y**2 + r*y + s2, y, [y]),
    (s2*y**2 + y, s2*y + 1, [y]),
    (y*sin(x) + x, y + 1, [y]),
    (x*y - s2*x, y - s2, [x, y]),
    (x*y - s2*x, y**2 - 2, [x, y]),
    (x*y - pi*sqrt(3), x - s2, [x, y]),
    (y**2 - pi**2, y - pi, [y]),
    (y**2 - pi**2, pi*y - 1, [y]),
    (E*y**2 + pi*y, y + E, [y]),
    (pi*y**2 + x*y, y - x, [y]),
    (pi*y/2 + exp(x), y, [y]),
    (y/pi + 1, y - 1, [y]),
    (sin(1)*y**2 + y, y - sin(1), [y]),
    (y*x**2 + pi*x, pi*x + y, [x, y]),
    (y*sqrt(x) + 1, y - 1, [y]),
]


@pytest.mark.parametrize('i', range(len(EX_PAIRS)))
def test_poly_operations(i: int) -> None:
    e, other, gens = EX_PAIRS[i]
    assert not _text(lambda: Poly(e, *gens)).endswith('Failed')
    check(rc, e, other, gens)


def test_poly_domains() -> None:
    def rust(e: Expr, domain: str) -> str:
        return str(rc.logic_call('poly_over', [e, Tuple(y), Symbol(domain)]))
    for e in [y**2 + 1, y - s2, Integer(0)*y, y/2 + x, pi*y]:
        assert _agree(lambda: rust(e, 'EX'), lambda: Poly(e, y, domain='EX')).endswith("domain='EX')")
    # an element of EX is in no smaller domain
    _agree(lambda: rust(y - s2, 'QQ'), lambda: Poly(y - s2, y, domain='QQ'))
    # I is still not ported in the Poly of either
    for e in [y - I, y*s2*I + 1]:
        assert rc.poly_report(e, y, [y])['poly'] == 'ERROR CoercionFailed'
        with pytest.raises(CoercionFailed):
            Poly(e, y)


def test_functions_over_ex() -> None:
    assert _agree(lambda: _polytools('gcd', [y**2 - 2, y - s2], y), lambda: gcd(y**2 - 2, y - s2, y)) == 'y - sqrt(2)'
    _agree(lambda: _polytools('gcd', [y**2 - pi**2, y - pi], y), lambda: gcd(y**2 - pi**2, y - pi, y))
    _agree(lambda: _polytools('resultant', [y**2 - pi, y - x], y), lambda: resultant(y**2 - pi, y - x, y))
    _agree(lambda: _polytools('resultant', [y**2 - r, y - s2], y), lambda: resultant(y**2 - r, y - s2, y))
    _agree(lambda: _polytools('discriminant', [y**2 + r*y + s2], y), lambda: discriminant(y**2 + r*y + s2, y))

    def listed(found: Any) -> str:
        c, factors = found
        return '%s %s' % (c, ', '.join('(%s, %s)' % (g, k) for g, k in factors))
    for e in [y**2 - pi**2, (y - s2)**2*(y + 1), y**2 - s2]:
        _agree(lambda: listed(_polytools('factor_list', [e], y)), lambda: listed(factor_list(e, y)))


def test_roots_over_ex_and_number_generators() -> None:
    positive = Symbol('a', positive=True)
    cases = [y**4 - 2*s2*y**2 + 2, y**2 - s2*y + 1, y**3 - pi*y + 1, 2*y + 1 - exp(3), y**2 - pi, pi*y - 1,
             y**5 - pi*y + 1, y**3 - s2, 16*positive**Rational(3, 2)*y**4 - 4*positive*y**2 + sqrt(positive)]
    for e in cases:
        def shown(found: Any) -> str:
            return ', '.join(sorted('%s: %s' % (zero, k) for zero, k in found.items()))
        _agree(lambda: shown(rc.roots(e, [y])), lambda: shown(roots(e, y)))
    # the outer part of x**6 + 2*x**4 + 2*x**3 + x**2 + 2*x - 1 has an irrational root
    e = (x**3 + x + 1)**2 - 2
    assert sum(rc.roots(e.expand(), [x]).values()) == 6


def test_discriminants_of_low_degree() -> None:
    cases: list[tuple[Expr, list[Symbol]]] = [
        (a*x**2 + b*x + 3, [x]), (a*x**3 - b, [x]), (x**6 + a, [x]), (x**3 + a*x + y, [x, y]),
        (x**2/a + b*x + 1, [x]), (a*x + b, [x]), (x**5 + a*x + b, [x]), (a*x**4 + b*x**2 + 1, [x])]
    for e, gens in cases:
        check(rc, e, x + 1, gens)


def test_discriminant_of_a_large_cubic_is_fast() -> None:
    # sympy/sympy#30517: minutes by the subresultants
    rng, w = Random(0), Symbol('w')
    terms: dict[tuple[int, ...], Union[int, Fraction]] = {k: rng.randint(-100, 100) for k in product(range(4), repeat=4)}
    p = Poly.from_dict(terms, x, y, z, w).as_expr()
    start = time.perf_counter()
    D = _polytools('discriminant', [p], w)
    assert time.perf_counter() - start < 15*settings.time_scale
    for point in ((1, 2, -1), (-3, 0, 5), (2, -2, 7)):
        values = [(s, Integer(v)) for s, v in zip((x, y, z), point)]
        assert D.subs(values) == Poly(p.subs(values), w).discriminant()


# ---------------------------------------------------------------------------
# partial fractions

def test_apart_over_the_number_field() -> None:
    for e in [1/((y - s2)*(y + 1)), 1/(y**2 - 2*s2*y + 2), y/((y - pi)*(y + 1))]:
        _agree(lambda: _polytools('apart', [e], y), lambda: apart(e, y))


def _fraction_of_the_issue() -> Expr:
    c = [Float(s) for s in ('4.1609826642376610641e-28', '-3.7794523874503297816e-24', '5.6743825539523504126e-21',
                            '-3.3490280333667534845e-18', '1.0310151365350495889e-15', '-1.9038640942835345932e-13',
                            '2.2849515765300153532e-11', '-1.8710255961089454423e-9', '1.0753202054485226852e-7',
                            '-4.393280849251123483e-6', '0.00012734070715233181928', '-0.0025674439819028619519',
                            '0.034346984175671474437', '-0.27495604296300041325', '0.99999999999998168132')]
    d = [Float(s) for s in ('2.2710680218891296266e-14', '1.8921838854022448175e-13', '1.2922802705792779525e-11',
                            '2.2472030400428528176e-10', '4.836180087864828391e-9', '8.0163997982357503177e-8',
                            '1.1820291576355771705e-6', '0.000014908234724800242013', '0.00016019211440612189201',
                            '0.0014405527154587316474', '0.010574049161691155552', '0.060968185127283594515',
                            '0.25939094125018014036', '0.7250439570348866658', '1.0')]
    numerator: Expr = Integer(0)
    denominator: Expr = Integer(0)
    for j in range(15):
        numerator = numerator + c[j]*x**(14 - j)
        denominator = denominator + d[j]*x**(14 - j)
    return numerator/denominator


def test_apart_with_floats() -> None:
    # sympy/sympy#11795: the rational numbers which the floats store
    e = (Float('0.5')*x + 1)/(x**2 + Float('3.0')*x + Float('2.0'))
    assert _polytools('apart', [e], x) == Float('0.5')/(x + Float('1.0')) == apart(e, x)
    denominator = (x**2 + Float('0.5')*x + Float('3.0'))*(x - Float('0.75'))**2*(x**2 + Float('1.0'))
    g = (Float('0.25')*x**3 - Float('1.5')*x + Float('2.0'))/denominator.expand()
    for f in (g, _fraction_of_the_issue()):
        found, expected = _polytools('apart', [f], x), apart(f, x)
        assert found.has(Float) and len(found.args) == len(expected.args)
        for v in (Rational(3, 10), Rational(-5, 2), Rational(17, 10) + 2*I/5, Integer(11)):
            exact = _value(f.subs(x, v))
            assert abs(_value(found.subs(x, v)) - exact) < mpmath.mpf(10)**-12*abs(exact)


# ---------------------------------------------------------------------------
# minimal polynomials

def _cyclotomic(e: Expr) -> Optional[list[int]]:
    found = rc.logic_call('cyclotomic_minimal_polynomial', [e])
    return [int(c) for c in found.args] or None


def test_reciprocal_trigonometric_functions() -> None:
    for k, q in [(1, 7), (2, 5), (3, 8), (5, 12), (1, 3), (7, 9), (1, 2), (3, 2), (1, 1)]:
        for node in (Sec, Csc, Cot):
            e = node(Rational(k, q)*pi)
            _agree(lambda: _polytools('minimal_polynomial', [e], x), lambda: minimal_polynomial(e, x))
    _agree(lambda: _polytools('minimal_polynomial', [Sec(Integer(1))], x), lambda: minimal_polynomial(Sec(Integer(1)), x))


def test_sums_of_angles() -> None:
    # sympy/sympy#31643: minutes by composing resultants
    zeros = [1/cos(23*pi/66) + 4*sin(12*pi/66) - 4*sin(16*pi/66) + sqrt(3) - sqrt(11),
             tan(pi/66) - 4*sin(2*pi/66) + 4*sin(8*pi/66) + 4*sin(12*pi/66) - sqrt(11),
             tan(7*pi/66) + 4*sin(4*pi/66) - 4*sin(20*pi/66) + 4*sin(28*pi/66) - sqrt(3),
             tan(9*pi/70) - 4*sin(16*pi/70) + 4*sin(24*pi/70) - 4*sin(32*pi/70) + sqrt(7),
             sin(5*pi/84)/sin(20*pi/84) + 2*sin(5*pi/84) - 2*sin(15*pi/84) + 2*sin(31*pi/84) - s2]
    start = time.perf_counter()
    for e in zeros:
        assert _polytools('minimal_polynomial', [e], x) == x
    assert time.perf_counter() - start < 5*settings.time_scale
    control = tan(9*pi/70) - 4*sin(16*pi/70) + 4*sin(24*pi/70) + 4*sin(32*pi/70) + sqrt(7)
    assert _agree(lambda: _polytools('minimal_polynomial', [control], x), lambda: minimal_polynomial(control, x)) != 'x'


def test_cyclotomic_minimal_polynomials() -> None:
    cases: list[Expr] = [
        cos(pi/7) + sqrt(3), sec(2*pi/9) - cot(pi/9) + I, sin(pi/7)*cos(pi/7) + I,
        Rational(1, 3)*csc(pi/11) - tan(2*pi/11)**2, exp(2*I*pi/9) + sqrt(-3) + sqrt(Rational(2, 5)),
        (cos(pi/9) + s2)**-2]
    for e in cases:
        assert _cyclotomic(e) == cyclotomic_minimal_polynomial(e) is not None, e
    root = (cos(pi/7) + 1)**Rational(1, 3)
    for e in [cos(pi/5) + sqrt(3), root, s2 + sqrt(3), cos(pi/7) + log(2), cos(pi/1009) + 1]:
        assert _cyclotomic(e) is None and cyclotomic_minimal_polynomial(e) is None, e
    _agree(lambda: _polytools('minimal_polynomial', [root], x), lambda: minimal_polynomial(root, x))


# ---------------------------------------------------------------------------
# RootSum

def test_derivative_with_moving_roots() -> None:
    # sympy/sympy#31179: the roots of a polynomial depending on x move with it
    P = t**3 + x*t + 1
    for f, summand in [(P, t**4), (P, log(t)), (P, log(x - t)), ((t**2 + x)**2, t**4), (t**3 + t + 1, log(t*x))]:
        node = RootSum(f, Lambda(t, summand), t)
        _agree(lambda: rc.logic_call('root_sum', [Symbol('diff'), node, x]), lambda: node.diff(x))
    assert rc.logic_call('root_sum', [Symbol('diff'), RootSum(P, Lambda(t, t**4), t), x]) == 4*x
    double = RootSum((t**2 + x)**2, Lambda(t, t**4), t)
    assert isinstance(rc.logic_call('root_sum', [Symbol('diff'), double, x]), Derivative)


# ---------------------------------------------------------------------------
# matrices

def test_hessian_of_a_large_expression() -> None:
    f = log(exp(x*y + z) + exp(y - x*z) + 1) - x*y*z
    _agree(lambda: rc.logic_call('calculus', [Symbol('hessian'), f, Tuple(x, y, z), Tuple()]),
           lambda: _matrix(hessian(f, [x, y, z])))


def test_realization_with_a_zero_denominator() -> None:
    cases: list[Expr] = [(x + 1)/Float(0.0), (x + 1)/Integer(0), 1/Float(0.0), x/(x + zoo), nan*x, oo, 2*x/(x + 1)]
    for G in cases:
        _agree(lambda: rc.logic_call('floats', [Symbol('matfunctions'), Symbol('realization'), G, x]),
               lambda: Tuple(*[_matrix(M) for M in realization(G, x)]))


Order = Union[Expr, int, str, None]


def _norm(M: ExprMatrix, order: Order) -> Any:
    code: Basic
    if order is None:
        code = Tuple()
    elif isinstance(order, str):
        code = Tuple(Symbol(order))
    elif isinstance(order, int):
        code = Integer(order)
    else:
        code = order
    return rc.logic_call('matfunctions', [Symbol('norm'), _matrix(M), code])


def test_norms_and_condition_numbers() -> None:
    orders: list[Order] = [None, 1, 2, -2, 0, 3, -1, oo, -oo, 'fro', 'Vector', 'other']
    matrices = [ExprMatrix.from_rows([[1, 2, 3], [4, 5, 6], [7, 8, 10]]), ExprMatrix.column([3, -4]),
                ExprMatrix.from_rows([[1, 2], [2, 4]]),
                ExprMatrix.from_rows([[1, 0, 0], [0, 10, 0], [0, 0, Rational(1, 10)]]),
                ExprMatrix.from_rows([[1, I], [0, 1]]), ExprMatrix.from_rows([[a, 1], [0, 1]]),
                ExprMatrix.column([a, 2])]
    rng = Random(25122026)
    matrices.extend(ExprMatrix.from_rows([[rng.randint(-6, 6) for _ in range(3)] for _ in range(3)])
                    for _ in range(4))
    for M in matrices:
        for order in orders:
            _agree(lambda: _norm(M, order), lambda: M.norm(order))
        _agree(lambda: rc.logic_call('matfunctions', [Symbol('condition_number'), _matrix(M)]),
               lambda: M.condition_number())


# ---------------------------------------------------------------------------
# printing

def test_elements_of_rings_and_fraction_fields() -> None:
    K = SparseFractionField(RationalPolynomialRing(['x', 'y']))
    Z = SparseFractionField(IntegerPolynomialRing(['x', 'y']))
    u = K.from_expr(x/(y - 1))
    for value in (u, K.from_expr(x - Rational(1, 2)), K.ring.ring.from_expr(x - Rational(1, 2)), [u]):
        assert rc.latex(value) == latex(value)
        assert rc.pretty(value) == pretty(value)
    v = Z.from_expr((x + 1)/(x*y))
    assert rc.latex(v) == latex(v) == r'\frac{x + 1}{x y}'
    assert rc.pretty(u, {'use_unicode': False}) == '  x  \n-----\ny - 1'
