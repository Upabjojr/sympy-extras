"""The Risch algorithm of round 27 in the Rust port against the Python, on the
inputs of its regression tests (``integrals/risch/tests/test_risch_task1.py`` to
``test_risch_task6.py``, and the changed cases of ``test_risch.py``,
``test_rde.py`` and ``test_prde.py``): the hyperbolic functions and the arcs, the
special primes, the parametric logarithmic derivatives, the linear and Riccati
monomials, the cancellation cases and the radicals inside a tower."""
from __future__ import annotations

import re
from typing import Any, Callable, Optional, Sequence, Union

import pytest

from sympy_extras.core import Expr, Function, I, Integer, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import as_expr
from sympy_extras.core.function import Lambda, diff
from sympy_extras.core.logic import false, true
from sympy_extras.functions import (acos, acosh, acoth, acsc, acsch, asec, asech, asin, asinh, atan, atanh, cos, cosh,
                                    coth, csc, csch, exp, log, sec, sech, sin, sinh, tan, tanh)
from sympy_extras.integrals.risch import cancellation, logderivative, prde, rde, risch, specials
from sympy_extras.integrals.risch.algebraic import radicands
from sympy_extras.integrals.risch.hyperbolic import exp_to_hyperbolic, hyperbolic_exp_form
from sympy_extras.integrals.risch.polymatrix import FieldMatrix
from sympy_extras.integrals.risch.risch import DifferentialExtension, risch_integrate
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, z, a, b, t, t1, t2, th = (Symbol(name) for name in 'x y z a b t t1 t2 th'.split())
NONE = Symbol('NONE')

Like = Union[Expr, int]
Pair = tuple[TowerPoly, TowerPoly]


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        # (a ValueError with this message in the Rust)
        if type(error).__name__ == 'NonElementaryIntegralException' or str(error).startswith('NonElementaryIntegral'):
            return 'NonElementary'
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+)(_[a-z]+)?_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def E(e: Like) -> Expr:
    return Integer(e) if isinstance(e, int) else e


# ---------------------------------------------------------------------------
# risch_integrate

HYPERBOLIC: list[Expr] = [
    x*sinh(x), exp(x)*cosh(x), tanh(x), 1/cosh(x), coth(x)/2 + 1/(1 + cosh(x)), sinh(x)**2, tanh(x)**2, tanh(x)**3,
    sech(x)**2, x*cosh(x)**2, sinh(x)*cosh(2*x), x*cosh(2*x + 1), exp(sinh(x))*cosh(x), x/cosh(x)**2,
    log(cosh(x))*tanh(x), sinh(x)*cos(x), 1/sinh(x), csch(x)**2, sinh(x)**3, coth(x), sinh(a*x),
    x*tanh(x), tanh(x)/x, sinh(x)/x, exp(-x**2)*sinh(x), sinh(x**2), log(cosh(x)),
    atanh(x), x*atanh(x), acoth(x), x**2*atanh(x), atanh(x)/(1 - x**2), atanh(2*x + 1), atanh(1/x),
    log(x + 1) + atanh(x), atanh(x)**2, atanh(x)/x, atanh(exp(x)), atanh(x)*log(exp(2*atanh(x)))/(1 - x**2),
]

ARCS: list[Expr] = [
    asin(x), acos(x), asinh(x), x*asin(x), x*acos(x), asin(x)**2, asinh(x)**2, x**2*asin(x), acos(x)/sqrt(1 - x**2),
    asin(x)/sqrt(1 - x**2), asinh(x)/sqrt(x**2 + 1), exp(asinh(x)), asin(2*x + 1)/3, acos(-x), sqrt(1 - x**2)*asin(x),
    sqrt(4 - 4*x**2)*asin(x), x*asin(x)/sqrt(1 - x**2), asin(x) + acos(x), acos(-x)*asin(x),
    1/(sqrt(1 - x**2)*(asin(x)**2 + 1)), exp(asin(x))*asin(x), log(x)*asin(x), acosh(x), x*acosh(x), acosh(x)**2,
    acosh(x)/(sqrt(x - 1)*sqrt(x + 1)), sqrt(x - 1)*(x + 1)**Rational(3, 2)*acosh(x), asec(x), acsc(x), asin(1/x),
    acsch(x), asech(x), asin(x)/(1 - x**2)**Rational(3, 2),
    # not elementary
    asin(x)/x, exp(x)*asin(x), asin(x)*atan(x), asec(x)**2, log(x + 2)*asin(x),
    # refused: elliptic curves, two conics, other radicals
    asin(x**2), asin(x)*asinh(x), sqrt(x)*asin(x), acosh(x)/sqrt(x - 1), sqrt(x**2 - 1)*acosh(x),
    # a parameter
    asin(a*x), x*asin(a*x), asinh(a*x + b), acosh(a*x), asin(x/a),
]

PARAMETRIC: list[Expr] = [
    exp(x)*exp(y*log(x)), diff(x*exp(x)*exp(y*log(x)), x), diff(exp(x)*exp(y*log(x))*log(x)/(x + 1), x),
    exp(x)*exp(y*log(x + 1))*log(x), exp(x)*exp(1/(x + 1))*log(x), diff(x*exp(x + 1/(x + 1))*log(x), x),
    I*exp(x)*tan(x), diff(I*exp(x)*tan(x), x), diff(I*exp(x)*atan(x) + x*tan(x), x),
]

RADICALS: list[Expr] = [
    exp(x)*sqrt(exp(x) + 1), 1/sqrt(exp(x) + 1), exp(-x)*sqrt(1 + exp(x)), x*exp(x)*sqrt(exp(x) + 1),
    x*exp(x)/sqrt(exp(x) + 1), diff(x**2*sqrt(exp(x) + 1), x), diff(log(x)*sqrt(exp(x) + 1), x),
    diff(exp(x**2)*sqrt(exp(x) - 1), x), exp(x/2)*sqrt(exp(x) + 1), 2**x*sqrt(2**x + 1),
    log(x)/sqrt(x), exp(sqrt(x)), x*exp(sqrt(x))/sqrt(x), sqrt(x)*log(x + 1),
    x**Rational(1, 3)*exp(x**Rational(1, 3)), (x + 1)**Rational(2, 3)*log(x + 1),
    diff(x**2*(1 + x)**Rational(1, 3)*exp(x), x), diff(sqrt(x)*exp(sqrt(x) + x), x), diff(atan(sqrt(x)), x),
    diff(sqrt(x)*atan(x), x), diff(sqrt((x + 1)/(x - 1))*exp(x), x),
    sqrt(log(x))/x, 1/(x*sqrt(1 + log(x))), log(x)**Rational(1, 3)/x, diff(exp(x)*sqrt(log(x)), x),
    sqrt(atan(x))/(1 + x**2), diff(x*atan(x)**Rational(3, 2), x),
    sqrt(tan(x)), sqrt(tan(x))*(1 + tan(x)**2), diff(x*tan(x)**Rational(3, 2), x),
    diff(x*sqrt(exp(2*x) + 1), x), exp(x)*sqrt(1 - exp(2*x)), 1/(x*sqrt(log(x)**2 + 1)),
    exp(x)*sqrt(exp(2*x) + exp(x) + 1), diff(sqrt(x**2 - 1)*log(x), x),
    sqrt(1 + sqrt(x)), diff(log(1 + sqrt(x)), x), sqrt(x)*sqrt(x + 1), sqrt(exp(x))*sqrt(exp(x) + 1),
    x/sqrt(x**4 + 1), 1/(x*sqrt(x**2 + 1)), sqrt(1 - x**2), 1/sqrt(x**3 + 1), sqrt(x**3 + 1),
    exp(x)*sqrt(exp(3*x) + 1),
    # not elementary
    exp(x)/sqrt(x), sqrt(x)*exp(x/2), x**Rational(3, 2)*exp(x), sqrt(x)*sin(x), sqrt(x)*exp(I*x), x*sqrt(1 + exp(x)),
    sqrt(log(x)), sqrt(atan(x)), x**2*exp(2*x)/sqrt(exp(x) - 1), x*sqrt(tan(x)), sqrt(1 + x**2)*log(x),
    x*exp(x)*sqrt(exp(2*x) - 1),
    exp(a*x)*sqrt(exp(a*x) + 1), sqrt(a*x + 3)*log(x),
    # refused
    sqrt(x + exp(x)), log(x)/sqrt(x**3 + 1), tan(atan(x)/2), sqrt(x)*sqrt(exp(x) + 1),
]


@pytest.mark.parametrize('f', HYPERBOLIC + ARCS + PARAMETRIC + RADICALS, ids=str)
def test_risch_integrate(f: Expr) -> None:
    _agree(lambda: rc.logic_call('risch_integrate', [f, x]), lambda: risch_integrate(f, x))


@pytest.mark.parametrize('f, rewrite', [
    (sec(x), true), (csc(x), true), (sec(x)**2*sin(x), true), (1/cos(x), true),
    ((x + I)*tan(x), false), (1/(tan(x) - I), false), (x/((tan(x) - I)**2*(tan(x) + I)), false),
    (I*x/(tan(x)**2 + 1), false), (1/(x*(tan(x) - I)), false), (I/(x*(tan(x)**2 + 1)), false)], ids=str)
def test_risch_integrate_rewrite_complex(f: Expr, rewrite: Basic) -> None:
    options = [Symbol('log'), rewrite, Symbol('piecewise')]
    _agree(lambda: rc.logic_call('risch_integrate', [f, x, *options]),
           lambda: risch_integrate(f, x, rewrite_complex=rewrite == true))


def test_degenerate_parameters_only_with_conds() -> None:
    options = [Symbol('log'), NONE, Symbol('none')]
    text = _agree(lambda: rc.logic_call('risch_integrate', [asin(a*x), x, *options]),
                  lambda: risch_integrate(asin(a*x), x, conds='none'))
    assert 'Piecewise' not in text


# ---------------------------------------------------------------------------
# the functions without a tower

def _form(name: str, *args: Basic) -> Basic:
    found = rc.logic_call('risch_forms', [Symbol(name), *args])
    assert isinstance(found, Basic)
    return found


def test_hyperbolic_forms() -> None:
    for e in [sinh(2*x + 1), cosh(x), tanh(x/3), coth(x), sech(x), csch(x)]:
        _agree(lambda: _form('hyperbolic_exp_form', e), lambda: hyperbolic_exp_form(e))
    cases: list[tuple[Expr, bool]] = [
        ((x - 1)*exp(x)/2 + (x + 1)*exp(-x)/2, True), (log(exp(2*x) + 1) - x, True), (x + 2/(exp(2*x) + 1), True),
        (x/2 + exp(2*x)/4, True), (exp(x)/2 + exp(-x)/2 + 1 + log(exp(x) + 1), False)]
    for e, antiderivative in cases:
        _agree(lambda: _form('exp_to_hyperbolic', e, Tuple(x), x, true if antiderivative else false),
               lambda: exp_to_hyperbolic(e, [x], x, antiderivative))


def test_radicands_and_factors() -> None:
    for f in [sqrt(1 + sqrt(x))*exp(x), sqrt(2)*exp(x)]:
        _agree(lambda: _form('radicands', f, x), lambda: Tuple(*radicands(f, x)))

    def factors() -> Basic:
        c, found = logderivative.field_factors(x**2 + 2*I*x - 1)
        return Tuple(E(c), Tuple(*[Tuple(q, k) for q, k in found]))
    _agree(lambda: _form('field_factors', x**2 + 2*I*x - 1), factors)


@pytest.mark.parametrize('f', [tanh(x), sech(x), csch(x), x*sinh(x), x*atanh(x), asin(x), acos(x), asin(y)*x,
                               atanh(x)*log(exp(2*atanh(x)))/(1 - x**2)], ids=str)
def test_towers(f: Expr) -> None:
    def python() -> Basic:
        DE = DifferentialExtension(f, x)
        return Tuple(Tuple(*[d.as_expr() for d in DE.D]), Tuple(*[Symbol(e) for e in DE.exts if e is not None]),
                     Tuple(*[T(x) for T in DE.Tfuncs]), Tuple(*[Tuple(u, v) for u, v in DE.backsubs]),
                     Tuple(*DE.hyperbolic_args))
    _agree(lambda: _form('extension', f, x, NONE), python)


# ---------------------------------------------------------------------------
# towers given by hand

class Tower:
    """A tower over ``QQ(x)`` given by its derivations."""

    def __init__(self, D: Sequence[tuple[Symbol, Like]] = (), exts: Sequence[str] = (),
                 extargs: Sequence[Expr] = (), functions: Sequence[Expr] = ()) -> None:
        self.gens: list[Symbol] = [x] + [g for g, _ in D]
        self.derivations: list[Expr] = [Integer(1)] + [E(d) for _, d in D]
        self.exts = list(exts)
        self.extargs = list(extargs)
        self.functions = list(functions)

    @property
    def t(self) -> Symbol:
        return self.gens[-1]

    def python(self) -> DifferentialExtension:
        D = [TowerPoly.from_expr(d, g) for d, g in zip(self.derivations, self.gens)]
        options: dict[str, Any] = {}
        if self.exts:
            options.update(exts=list(self.exts), extargs=list(self.extargs))
        if self.functions:
            options.update(Tfuncs=[Lambda(x, f) for f in self.functions])
        return DifferentialExtension.manual(D, **options)

    def rust(self) -> Tuple:
        return Tuple(Tuple(*self.gens), Tuple(*self.derivations), Tuple(*[Symbol(e) for e in self.exts]),
                     Tuple(*self.extargs), Tuple(*self.functions))


BASE = Tower()
LOG = Tower([(t, 1/x)], ['log'], [x])
EXP = Tower([(t, t)])
TAN = Tower([(t, t**2 + 1)], ['tan'], [x], [tan(x)])


def _tuple(values: Sequence[Like]) -> Tuple:
    return Tuple(*[E(v) for v in values])


def _pairs(values: Sequence[tuple[Like, Like]]) -> Tuple:
    return Tuple(*[_tuple(v) for v in values])


def _polys(values: Sequence[TowerPoly]) -> Tuple:
    return Tuple(*[v.as_expr() for v in values])


def _fractions(values: Sequence[Pair]) -> Tuple:
    return Tuple(*[_polys(v) for v in values])


def _matrix(m: FieldMatrix) -> Tuple:
    rows, cols = m.shape
    return Tuple(Integer(rows), Integer(cols), Tuple(*[e.as_expr() for e in m.flat()]))


def _parametric(found: tuple[list[TowerPoly], FieldMatrix]) -> Tuple:
    return Tuple(_polys(found[0]), _matrix(found[1]))


def _truth(b: bool) -> Basic:
    return true if b else false


def _log_derivative(found: Optional[tuple[int, int, RationalFunction]]) -> Basic:
    if found is None:
        return NONE
    return Tuple(Integer(found[0]), Integer(found[1]), found[2].as_expr())


def _structure(found: Optional[Sequence[Any]]) -> Basic:
    """``(terms, u, ...)`` of the structure theorems."""
    if found is None:
        return NONE
    terms = Tuple(*[_tuple(pair) for pair in found[0]])
    return Tuple(terms, *[E(v) for v in found[1:]])


def _affine(space: Optional[logderivative.QAffine]) -> Basic:
    if space is None:
        return NONE

    def vector(v: Any) -> Tuple:
        return Tuple(*[Rational(q.numerator, q.denominator) for q in v])
    return Tuple(vector(space.point), Tuple(*[vector(v) for v in space.basis]))


def _check(tower: Tower, name: str, args: Sequence[Basic], python: Callable[[DifferentialExtension], Basic]) -> str:
    return _agree(lambda: rc.logic_call('risch_tower', [Symbol(name), tower.rust(), *args]),
                  lambda: python(tower.python()))


def _P(tower: Tower, e: Like) -> TowerPoly:
    return TowerPoly.from_expr(E(e), tower.t)


def _R(e: Like) -> RationalFunction:
    return RationalFunction.from_expr(E(e))


def test_get_case() -> None:
    for d in [t**2, t*(t + 1), (t**2 + 1)*t, x*t, -t/2, 2*t**2 + 2, x*(t**2 + 1), x*t + 1, 1/x, Integer(1)]:
        _check(Tower([(t, d)]), 'cases', [], lambda DE: Tuple(*[Symbol(c) for c in DE.cases]))


def test_laurent_series() -> None:
    cases: list[tuple[Like, Like, Like, Like, int]] = [
        (1/x, t, (t - 2)**2, t - 2, 2), (t**2 + 1, 3 - 4*t, (t - 2)**2, t - 2, 2),
        (1/x, x*t**2 + 1, (t - x)**2*(t + 1), t - x, 2), (t, 1, t**2*(t - 1), t, 2), (t, 1, t**2, t, 2),
        (t, x*t + 1, t**3*(t - x), t, 3), (t**2 + 1, t**3 + x, (t**2 + 1)**2*(t - 1), t**2 + 1, 2),
        (t**2 + 1, x*t, (t**2 + 1)**3, t**2 + 1, 3), (1, 1, (t**2 - 2)*(t - 1), t**2 - 2, 1),
        (1/x, t + x, (t**2 - x)**2, t**2 - x, 2), (t, 1, t - 1, 1, 1),
        # ValueError
        (t, 1, t**4, t**2, 2), (t, 1, t**3, t, 2)]
    for Dt, p, q, F, n in cases:
        tower = Tower([(t, Dt)])

        def python(DE: DifferentialExtension) -> Basic:
            da, dd, H = risch.laurent_series(_P(tower, p), _P(tower, q), _P(tower, F), n, DE)
            return Tuple(da.as_expr(), dd.as_expr(), _polys(H))
        _check(tower, 'laurent_series', [E(p), E(q), E(F), Integer(n)], python)


def test_recognize_derivative() -> None:
    cases: list[tuple[Like, Like, Like, str]] = [
        (1/x, 1, (t + x)**2, 'False'), (1/x, -1 - 1/x, (t + x)**2, 'True'), (1/x, 1, t + x, 'False'),
        (t, 1, (t - 1)**2, 'False'), (t, 1, t**2, 'True'), (t, 1, x*t, 'False'), (t, 1, x*t**3, 'False'),
        (t, 1, t*(t - 2), 'False'), (2*x*t, 1 - 2*x**2, t, 'True'), (2*x*t, 1, t, 'False'),
        (t**2 + 1, 1, (t**2 + 1)**2, 'True'), (t**2 + 1, t, (t**2 + 1)**2, 'True'),
        (t**2 + 1, t, x*(t**2 + 1), 'False'), ((t**2 + 1)/2, 2*t, x*(t**2 + 1), 'False'),
        (t**2 + 1, x, t - I, 'True'), (t**2 + 1, 1, x*(t - I), 'False'),
        (t + 1, 1, (t + 1)**2, 'True'), (t + 1/x, 1/x**2 - t - 1/x, (t + 1/x)**2, 'True'),
        (t + 1/x, 1, (t + 1/x)**2, 'False')]
    for Dt, p, q, expected in cases:
        tower = Tower([(t, Dt)])
        assert _check(tower, 'recognize_derivative', [E(p), E(q)], lambda DE: _truth(
            risch.recognize_derivative(_P(tower, p), _P(tower, q), DE))) == expected, (Dt, p, q)


def test_recognize_log_derivative() -> None:
    cases: list[tuple[Tower, Like, Like, str]] = [
        (BASE, x + 1, x, 'False'), (BASE, 1, x**2 + x, 'True'), (LOG, 1 + x*t, x*t, 'False'),
        (LOG, 1 + t, x*t, 'True'), (LOG, t, 1, 'False'), (TAN, 4*t + 1/x, 1, 'True'), (TAN, t, 1, 'False'),
        (TAN, 2*t + 1, 1, 'False'), (TAN, t**2, 1, 'False'), (TAN, t**2, t - x, 'True'), (EXP, t, 1, 'False'),
        (EXP, 1, 1, 'True')]
    for tower, p, q, expected in cases:
        assert _check(tower, 'recognize_log_derivative', [E(p), E(q)], lambda DE: _truth(
            risch.recognize_log_derivative(_P(tower, p), _P(tower, q), DE))) == expected, (p, q)


def test_hypertangent_with_sqrt_minus_one() -> None:
    for p in [(x + I)*t, I*t**3 + t]:
        def polynomial(DE: DifferentialExtension) -> Basic:
            return _polys(risch.integrate_hypertangent_polynomial(_P(TAN, p), DE))
        _check(TAN, 'hypertangent_polynomial', [p], polynomial)
    for p, q in [(E(x), (t - I)**2*(t + I)), (E(1), x*(t - I)), (E(x), E(t**2 + 1))]:
        def reduced(DE: DifferentialExtension) -> Basic:
            qa, qd, elementary = risch.integrate_hypertangent_reduced(_P(TAN, p), _P(TAN, q), DE)
            return Tuple(qa.as_expr(), qd.as_expr(), _truth(elementary))
        _check(TAN, 'hypertangent_reduced', [p, q], reduced)

    def whole(DE: DifferentialExtension) -> Basic:
        answer, rest, elementary = risch.integrate_hypertangent(_P(TAN, I*t**3 + t), _P(TAN, 1), DE)
        return Tuple(answer, rest, _truth(elementary))
    _check(TAN, 'hypertangent', [I*t**3 + t, Integer(1)], whole)


def test_residue_terms_with_constant_roots() -> None:
    cases: list[tuple[Expr, Expr]] = [(z - x, t - z), (z**2 - x**2, t*(z - x) + 1), (z - 1, t - z)]
    for s, S in cases:
        H = [(TowerPoly.from_expr(s, z), _P(LOG, S))]
        args: list[Basic] = [z, Tuple(Tuple(s, S))]
        found = {_check(LOG, 'residue_derivation', args, lambda DE: risch.residue_reduce_derivation(H, DE, z)),
                 _check(LOG, 'residue_derivation_element', args,
                        lambda DE: risch._residue_derivation_element(H, DE, z).as_expr())}
        assert ('ValueError' in found) == (s != z - 1)


def test_integral_in_a_manual_tower() -> None:
    g = -x/(x**2 + 1) + (2 + 1/(x**2 + 1))*t
    u = Function('u')
    tower = Tower([(t, t**2 + 1), (th, th*g)], functions=[tan(x), u(x)])
    fa, fd = (x**2 + 2)*th, x**2 + 1

    def python(DE: DifferentialExtension) -> Basic:
        DE.fa, DE.fd = _P(tower, fa), _P(tower, fd)
        f = (DE.fa.as_element()/DE.fd.as_element()).as_expr()
        return risch_integrate(f, x, extension=DE)
    assert 'Integral' not in _check(tower, 'integrate', [fa, fd], python)


# ---------------------------------------------------------------------------
# the parametric logarithmic derivative problem and the structure theorems

def test_parametric_log_deriv() -> None:
    cases: list[tuple[Tower, Like, Like, Like, Like]] = [
        (LOG, 1, x + 1, 1, 1), (LOG, 1, x**2 + 1, 1, 1), (LOG, sqrt(2), x + 1, 1, 1), (LOG, I, x + 1, 1, 1),
        (LOG, 5*x + 3, 6*x*(x + 1), 1, 1), (LOG, 2*x, 3*(x**2 + 1), 1, 1), (LOG, y*(x + 1) + x, x*(x + 1), y, x),
        (LOG, -y, x, 1, 1), (LOG, y, x + 1, 1, 1), (BASE, 2*x + 1, 2*x, 1, 1)]
    for tower, fa, fd, wa, wd in cases:
        args = [E(v) for v in (fa, fd, wa, wd)]
        p = [_P(tower, v) for v in (fa, fd, wa, wd)]
        _check(tower, 'parametric_log_deriv', args,
               lambda DE: _log_derivative(prde.parametric_log_deriv(p[0], p[1], p[2], p[3], DE)))
        _check(tower, 'parametric_log_deriv_complete', args,
               lambda DE: _log_derivative(logderivative.parametric_log_deriv_complete(p[0], p[1], p[2], p[3], DE)))
    p = [_P(LOG, v) for v in (1, x + 1, 1, 1)]
    assert _check(LOG, 'parametric_log_deriv_structure', [q.as_expr() for q in p], lambda DE: _log_derivative(
        prde.parametric_log_deriv_structure(p[0], p[1], p[2], p[3], DE))) == 'NONE'


def test_log_derivative_space() -> None:
    cases: list[tuple[Tower, Like, list[Like]]] = [
        (BASE, 3/(2*x), [1/x]), (BASE, -y/x, [1]), (LOG, 1/x + 2*y/x, [1/x, y/x]), (TAN, t - I, [t + I]),
        (TAN, t - I, [x]), (TAN, t - I + x, [I])]
    for tower, f, ws in cases:
        _check(tower, 'log_derivative_space', [E(f), _tuple(ws)], lambda DE: _affine(
            logderivative.log_derivative_space(_R(f), [_R(w) for w in ws], DE)))


def test_rational_constant_solutions() -> None:
    cases: list[tuple[list[Like], Like]] = [
        ([y, 1], 2), ([sqrt(2), 1], 1 + sqrt(2)), ([I], 1), ([pi, 1], 3*pi - 1), ([log(2), log(3)], log(6))]
    for row, rhs in cases:
        _check(BASE, 'rational_constant_solutions', [Tuple(_tuple(row)), _tuple([rhs]), Integer(len(row))],
               lambda DE: _affine(logderivative.rational_constant_solutions(
                   [[_R(v) for v in row]], [_R(rhs)], len(row), DE)))


def test_irreducible_factors() -> None:
    _check(TAN, 'irreducible_factors', [t**2 + 1, Tuple(I)], lambda DE: Tuple(*[
        Tuple(q.as_expr(), Integer(k)) for q, k in logderivative.irreducible_factors(_P(TAN, t**2 + 1), DE, [I])]))


def test_log_deriv_radical_in_field_of_tangents() -> None:
    cases: list[tuple[Like, Like]] = [(t - I, 1), (t + I, 1), (3*(t - I)/2, 1), (x*(t - I) + 1, x), (I*t, 1), (2*t, 1)]
    for p, q in cases:
        def python(DE: DifferentialExtension) -> Basic:
            found = prde.is_log_deriv_k_t_radical_in_field(_P(TAN, p), _P(TAN, q), DE)
            return NONE if found is None else Tuple(Integer(found[0]), found[1].as_expr())
        _check(TAN, 'is_log_deriv_k_t_radical_in_field', [E(p), E(q)], python)


def test_complex_structure_theorems() -> None:
    tan_log = Tower([(t1, 1 + t1**2), (t2, 1/(x + I))], ['tan', 'log'], [x, x + I])
    atan_log = Tower([(t1, 1/(1 + x**2)), (t2, 1/(x + I))], ['atan', 'log'], [x, x + I])
    log_tan = Tower([(t1, 1/x), (t2, 1 + t2**2)], ['log', 'tan'], [x, x])
    log_tan_i = Tower([(t1, 1/x), (t2, I*(1 + t2**2))], ['log', 'tan'], [x, I*x])
    exp_i = Tower([(t1, I*t1)], ['exp'], [I*x])
    log_i = Tower([(t1, 2*I/(1 + x**2))], ['log'], [(1 + I*x)/(1 - I*x)])
    functions: dict[str, Callable[[TowerPoly, TowerPoly, DifferentialExtension], Any]] = {
        'is_deriv_k': prde.is_deriv_k, 'is_deriv_k_atan': prde.is_deriv_k_atan,
        'is_log_deriv_k_t_radical': prde.is_log_deriv_k_t_radical,
        'is_log_deriv_k_t_radical_tan': prde.is_log_deriv_k_t_radical_tan}
    cases: list[tuple[Tower, str, Like, Like]] = [
        (tan_log, 'is_log_deriv_k_t_radical', 2*I*x, 1), (tan_log, 'is_log_deriv_k_t_radical', I*x, 1),
        (tan_log, 'is_log_deriv_k_t_radical_tan', 3*x, 1), (tan_log, 'is_log_deriv_k_t_radical_tan', x/2, 1),
        (tan_log, 'is_log_deriv_k_t_radical_tan', t1, 1), (atan_log, 'is_deriv_k_atan', x, 1),
        (atan_log, 'is_deriv_k_atan', 2*x, 1 - x**2), (atan_log, 'is_deriv_k_atan', x**2, 1),
        (atan_log, 'is_deriv_k', 1 + I*x, 1 - I*x), (atan_log, 'is_deriv_k', I*t1, 1),
        (log_tan, 'is_deriv_k', I*x, 1), (log_tan, 'is_log_deriv_k_t_radical', I*x, 1),
        (log_tan, 'is_deriv_k_atan', I*x, 1), (log_tan, 'is_log_deriv_k_t_radical_tan', I*x, 1),
        (log_tan_i, 'is_deriv_k', x, 1), (exp_i, 'is_deriv_k', t1, 1),
        (exp_i, 'is_log_deriv_k_t_radical_tan', x, 1), (log_i, 'is_deriv_k_atan', x, 1)]
    for tower, name, p, q in cases:
        _check(tower, name, [E(p), E(q)],
               lambda DE: _structure(functions[name](_P(tower, p), _P(tower, q), DE)))


# ---------------------------------------------------------------------------
# the special denominators and the degree bounds

RICCATI = Tower([(t, 1 - t**2)])
KOVACIC = Tower([(t, -t**2 + x**2 + 1)])


def test_special_primes() -> None:
    for Dt in [t + 1, t + x, t + 1/x, -t/x + 1/x**2]:
        def point(DE: DifferentialExtension) -> Basic:
            found = specials.linear_special_point(DE)
            return NONE if found is None else found.as_expr()
        tower = Tower([(t, Dt)])
        _check(tower, 'linear_special_point', [], point)
        _check(tower, 'degree_one_special_primes', [Tuple()],
               lambda DE: _polys([p.p for p in specials.degree_one_special_primes(DE)]))
    _check(TAN, 'degree_one_special_primes', [Tuple(I*t)],
           lambda DE: _polys([p.p for p in specials.degree_one_special_primes(DE, _P(TAN, I*t))]))
    for tower in [RICCATI, KOVACIC, Tower([(t, -(t - 1)**2/x)])]:
        _check(tower, 'riccati_special_primes', [],
               lambda DE: _polys([p.p for p in specials.riccati_special_primes(DE)]))


def _special_denom(tower: Tower, *args: Like) -> str:
    p = [_P(tower, v) for v in args]
    return _check(tower, 'special_denom', [E(v) for v in args],
                  lambda DE: _polys(rde.special_denom(p[0], p[1], p[2], p[3], p[4], DE)))


def test_special_denominators() -> None:
    _special_denom(TAN, 1, -x/(x**2 + 1) + (2 + 1/(x**2 + 1))*t, 1, x**2 + 2, x**2 + 1)
    # (Airy's Riccati monomial has no special polynomial, by Kovacic's conditions)
    assert _special_denom(Tower([(t, t**2 + x)]), 1, t, 1, 1, 1) == '(1, t, 1, 1)'
    # (nor has t**3 + x, by the residue theorem on the curve of an algebraic solution)
    assert _special_denom(Tower([(t, t**3 + x)]), 1, t, 1, 1, 1) == '(1, t, 1, 1)'
    # (nor t**3 + x*t + 1, refused before the round of 2026-12-31)
    assert _special_denom(Tower([(t, t**3 + x*t + 1)]), 1, t, 1, 1, 1) == '(1, t, 1, 1)'
    parametric: list[tuple[Tower, Like, Like]] = [(Tower([(t, t + 1)]), t**2, t - 1), (RICCATI, t**2 + t + 2, t + 1)]
    for tower, f, g in parametric:
        def python(DE: DifferentialExtension) -> Basic:
            A, B, G, h = prde.prde_special_denom(_P(tower, 1), _P(tower, f), _P(tower, 1),
                                                 [(_P(tower, g), _P(tower, 1))], DE)
            return Tuple(A.as_expr(), B.as_expr(), _fractions(G), h.as_expr())
        _check(tower, 'prde_special_denom', [Integer(1), E(f), Integer(1), _pairs([(g, 1)])], python)


def test_degree_bounds() -> None:
    log_exp = Tower([(t1, 1/x), (t, t)], ['log', 'exp'], [x, x])
    cases: list[tuple[Tower, Like, Like, Like, str]] = [
        (Tower([(t, -t/x + 1/x**2)]), t, 1, (x + 1/x)*t, '1'), (Tower([(t, t + 1)]), 1, t, t**3, '2'),
        (Tower([(t, t + 1/x)]), 1, t**2, t**5, '3'), (log_exp, t, -t/(x + 1), 1, '0')]
    for tower, p, q, c, expected in cases:
        assert _check(tower, 'bound_degree', [E(p), E(q), _tuple([c])], lambda DE: Integer(
            rde.bound_degree(_P(tower, p), _P(tower, q), _P(tower, c), DE))) == expected
    tower = Tower([(t, -t/x + 1/x**2)])
    _check(tower, 'linear_bound_degree', [t, Integer(1), Integer(1)], lambda DE: Integer(
        specials.linear_bound_degree(_P(tower, t), _P(tower, 1), 1, DE)))


# ---------------------------------------------------------------------------
# the Risch differential equations

def _rhs(tower: Tower, f: Like, solution: Expr) -> tuple[Expr, Expr]:
    """``g == Dy + f*y`` for ``y == solution``, as a fraction."""
    DE = tower.python()
    g = _R(solution)
    found = risch.derivation_element(g, DE) + _R(f)*g
    return found.numerator().as_expr(), found.denominator().as_expr()


SQUARE: Expr = t**2 + 1
EQUATIONS: list[tuple[Tower, Like, Expr]] = [
    (TAN, -x/(x**2 + 1) + (2 + 1/(x**2 + 1))*t, (x + t)/SQUARE), (TAN, x*t, x/(t - I)), (TAN, 2*t + x, (t + x)/(t - I)),
    (TAN, I - t, I*t + x), (TAN, 1 - 2*t, t**2*x + I*t + 1), (Tower([(t, t + 1/x)]), t, t**2 + x),
    (Tower([(t, t + 1)]), t**2, (t + x)/(t + 1)**2), (Tower([(t, t + 1)]), t**2 + 2*t, (x*t + 3)/(t + 1)),
    (RICCATI, t**3, x/(t - 1)), (RICCATI, x*t**2, (t + x)/((t - 1)*(t + 1)**2)), (RICCATI, t**2, 1/(t + 1)),
    (KOVACIC, t**3, x/(t - x))]


@pytest.mark.parametrize('k', range(len(EQUATIONS)))
def test_risch_differential_equations(k: int) -> None:
    tower, f, solution = EQUATIONS[k]
    fa, fd = _R(f).numerator().as_expr(), _R(f).denominator().as_expr()
    ga, gd = _rhs(tower, f, solution)
    text = _check(tower, 'risch_de', [fa, fd, ga, gd], lambda DE: _polys(
        rde.rischDE(_P(tower, fa), _P(tower, fd), _P(tower, ga), _P(tower, gd), DE)))
    assert text.startswith('(')


def test_risch_differential_equations_with_unexpected_poles() -> None:
    cases: list[tuple[Tower, Like, Like, Like, Like]] = [
        (Tower([(t, t + 1)]), t**2, 1, t - 1, 1), (Tower([(t, t + 1)]), 1, 1, t, 1),
        (Tower([(t, -t/x + 1/x**2)]), 1, t, x**2 + 1, x), (RICCATI, t**2 + t + 2, 1, t + 1, 1)]
    for tower, *args in cases:
        p = [_P(tower, v) for v in args]
        _check(tower, 'risch_de', [E(v) for v in args],
               lambda DE: _polys(rde.rischDE(p[0], p[1], p[2], p[3], DE)))


def test_parametric_equations() -> None:
    linear = Tower([(t, t + 1/x)])
    ga, gd = _rhs(linear, t, t + x)
    cases: list[tuple[Tower, Like, list[tuple[Like, Like]]]] = [
        (linear, t, [(t, 1), (ga, gd)]), (RICCATI, t**2 + t + 2, [(t + 1, 1)])]
    for tower, f, G in cases:
        def python(DE: DifferentialExtension) -> Basic:
            H, A = prde.param_rischDE(_P(tower, f), _P(tower, 1), [(_P(tower, u), _P(tower, v)) for u, v in G], DE)
            return Tuple(_fractions(H), _matrix(A))
        _check(tower, 'param_risch_de', [E(f), Integer(1), _pairs(G)], python)


def test_limited_integrate_reduce() -> None:
    linear = Tower([(t, t + 1/x)])
    fa, fd = _rhs(linear, 0, t**2)
    ra, rd = _rhs(RICCATI, 0, x/(t - 1))
    cases: list[tuple[Tower, Like, Like, Like]] = [
        (linear, fa + 3*t*fd, fd, t), (RICCATI, ra, rd, 1), (Tower([(t, t**2 + x)]), t, 1, 1),
        (Tower([(t, t**3 + x)]), t, 1, 1)]
    for tower, p, q, g in cases:
        def python(DE: DifferentialExtension) -> Basic:
            u, v, h, N, G, V = prde.limited_integrate_reduce(_P(tower, p), _P(tower, q),
                                                             [(_P(tower, g), _P(tower, 1))], DE)
            return Tuple(_polys([u, v, h]), Integer(N), _fractions([G]), _fractions(V))
        _check(tower, 'limited_integrate_reduce', [E(p), E(q), _pairs([(g, 1)])], python)


# ---------------------------------------------------------------------------
# the cancellation cases

def _polynomial_equation(tower: Tower, coefficient: Expr, solution: Like, n: int) -> None:
    """``Dq + b*q == c`` built from its solution, by ``solve_poly_rde`` and by
    ``param_poly_rischDE`` with two other right hand sides."""
    DE = tower.python()
    p, q = _P(tower, coefficient), _P(tower, solution)
    c = risch.derivation(q, DE) + p*q
    args: list[Basic] = [p.as_expr(), c.as_expr(), Integer(n)]
    _check(tower, 'solve_poly_rde', args, lambda DE: rde.solve_poly_rde(p, c, n, DE).as_expr())
    Q = [c, _P(tower, t**(n + 1)), _P(tower, x)]
    _check(tower, 'param_poly_risch_de', [Integer(1), p.as_expr(), _polys(Q), Integer(n)],
           lambda DE: _parametric(prde.param_poly_rischDE(_P(tower, 1), p, list(Q), n, DE)))


def test_cancellation_of_tangents_with_sqrt_minus_one() -> None:
    etas: list[Expr] = [Integer(1), I, x, I*x]
    for eta in etas:
        tower = Tower([(t, eta*(t**2 + 1))])
        for n, q, b0 in [(1, I*t + x, I), (2, t**2*x + I*t + 1, Integer(1)), (3, t**3 + I*x*t, I + x)]:
            _polynomial_equation(tower, as_expr(b0 - n*eta*t), q, n)
    _check(TAN, 'cancel_tan', [I, t**2, Integer(1)],
           lambda DE: rde.cancel_tan(_P(TAN, I), _P(TAN, t**2), 1, DE).as_expr())
    Q = [_P(TAN, e) for e in (t**2, t**3, 1)]
    for name, function in [('prde_cancel_tan', prde.prde_cancel_tan),
                           ('prde_cancel_tan_projected', cancellation.prde_cancel_tan_projected)]:
        for b0 in (E(I), E(x)):
            _check(TAN, name, [b0, _polys(Q), Integer(2)],
                   lambda DE: _parametric(function(_P(TAN, b0), list(Q), 2, DE)))
    _check(TAN, 'cancel_tan_projected', [x, 1 + x*t, Integer(1)], lambda DE:
           cancellation.cancel_tan_projected(_P(TAN, x), _P(TAN, 1 + x*t), 1, DE).as_expr())


def test_coefficients_above_the_degree_bound() -> None:
    for tower in (EXP, LOG):
        for Q in ([t**2], [2*t, t**2]):
            p = [_P(tower, q) for q in Q]
            _check(tower, 'prde_cancel_liouvillian', [Integer(1), _tuple(Q), Integer(1)],
                   lambda DE: _parametric(prde.prde_cancel_liouvillian(_P(tower, 1), list(p), 1, DE)))


def test_linear_cancellation() -> None:
    s = t + x + 1
    tower = Tower([(t, t + x)])
    first: list[tuple[Like, Expr, int]] = [(-3, s**3 + s, 3), (-3, x*s**3, 3), (2, t + x, 1), (-2, x*s**2 + 1/x, 2),
                                           (1, x*t**2, 2)]
    for c, q, n in first:
        _polynomial_equation(tower, E(c), q, n)
        _polynomial_equation(tower, E(c), q, n + 1)
    linear = Tower([(t, t + 1/x)])
    second: list[tuple[Like, Expr]] = [(-2, t**2), (-2, x*t**2), (1, t), (-1, t**3)]
    for c, q in second:
        _polynomial_equation(linear, E(c), q, 3)
    for n in (1, rde.OO):
        assert _check(linear, 'solve_poly_rde', [Integer(1), t, Integer(n)], lambda DE: rde.solve_poly_rde(
            _P(linear, 1), _P(linear, t), n, DE).as_expr()) == 'NonElementary'
    bounds: list[tuple[Tower, Like, Expr]] = [(tower, -3, -2*s), (linear, -2, 2*t/x)]
    for tw, c, q in bounds:
        _check(tw, 'linear_cancel_bound', [E(c), q],
               lambda DE: Integer(cancellation.linear_cancel_bound(_P(tw, c), _P(tw, q), DE)))


def test_nonlinear_cancellation() -> None:
    root3: Expr = Rational(1, 2)
    towers: list[tuple[Expr, Expr]] = [(t**2 - 1, Integer(1)), (x*(t**2 - 1), x), (t**2 + 2, Integer(1)),
                                       (t**2 - 2, Integer(1)), (x*(t**2 + t + 1), x)]
    for Dt, lam in towers:
        tower = Tower([(t, Dt)])
        for n, q, b0 in [(1, x*t + 1, E(x)), (2, t**2 + x*t + 1/x, E(1)), (3, t**3 - x, root3)]:
            _polynomial_equation(tower, as_expr(b0 - n*lam*t), q, n)
    tower = Tower([(t, t**2 - 1)])
    for alpha in (1, -1):
        c = 2*t*(t**2 - 1) - 2*t*t**2
        _check(tower, 'cancel_special', [-2*t, c, Integer(2), Integer(alpha)], lambda DE:
               cancellation.cancel_special(_P(tower, -2*t), _P(tower, c), 2, DE, _R(alpha)).as_expr())
        Q = [_P(tower, c), _P(tower, t**3)]
        _check(tower, 'prde_cancel_special', [-2*t, _polys(Q), Integer(2), Integer(alpha)], lambda DE: _parametric(
            cancellation.prde_cancel_special(_P(tower, -2*t), list(Q), 2, DE, _R(alpha))))


def test_special_points() -> None:
    cases: list[tuple[Expr, list[Like]]] = [
        (t**2 - 1, []), (t**2 + 2, []), (t**2 - 2, []), (t**2 - 2, [sqrt(2)*t]), (x*(t**2 + t + 1), []),
        (x*(t**2 + 1), []), (x*(t**2 + 1), [I]), ((t - 2)*(t**2 + 3)*x, []), (t**2 + x, []), (t**3 - 2, [])]
    for Dt, given in cases:
        tower = Tower([(t, Dt)])
        polys = [_P(tower, p) for p in given]

        def points(DE: DifferentialExtension) -> Basic:
            return Tuple(*[Tuple(alpha.as_expr(), NONE if g is None else g)
                           for alpha, g in cancellation.special_points(DE, *polys)])
        _check(tower, 'special_points', [_tuple(given)], points)
        _check(tower, 'constant_roots', [_tuple(given)],
               lambda DE: Tuple(*[alpha.as_expr() for alpha in cancellation.constant_roots(DE, *polys)]))


def test_monomials_without_constant_roots() -> None:
    # (by the linear differential equation of the coefficients)
    for Dt, expected in ((t**2 + x, 't**2*x/3 - 2*t/3 + x**2/3'), (t**3 - 2, '-1/2')):
        tower = Tower([(t, Dt)])
        p = _P(tower, -2*t**(1 if Dt.has(x) else 2))
        c = _P(tower, t**2)
        assert _check(tower, 'solve_poly_rde', [p.as_expr(), c.as_expr(), Integer(2)],
                      lambda DE: rde.solve_poly_rde(p, c, 2, DE).as_expr()) == expected
