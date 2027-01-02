"""The Risch towers, the radicals of several radicands and the error functions of
the integration round of 2026-12-31 (tasks RTE, RX and ERF) in the Rust port
against the Python, on the inputs of its regression tests
(``integrals/risch/tests/test_round32_RTE.py``, ``_RX.py`` and ``_ERF.py``) and of
the changed cases of the older ones."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Sequence, Union

import pytest

from sympy_extras.core import E, EulerGamma, Expr, I, Integer, Rational, Symbol, Tuple, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import diff, expand
from sympy_extras.core.logic import false, true
from sympy_extras.functions import atan, cos, erf, erfi, exp, fresnelc, fresnels, log, sin, sqrt, tan
from sympy_extras.integrals.risch import risch, specials
from sympy_extras.integrals.risch.error_functions import (_independent, _prepare, _square_completions,
                                                          erf_integral)
from sympy_extras.integrals.risch.mixed_exponential import (integrate_exponential_of_radical,
                                                            integrate_mixed_radicals,
                                                            mixed_exponential_antiderivative)
from sympy_extras.integrals.risch.risch import (DifferentialExtension, Extension, risch_integrate,
                                                risch_integrate_partial, risch_integrate_separate)
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
from sympy_extras.settings import configure

from .conftest import load

rc = load("sympy_extras_rs.core")
x, t, u, w, b = (Symbol(name) for name in 'x t u w b'.split())
a = Symbol('a', positive=True)
NONE: Final[Symbol] = Symbol('NONE')

Like = Union[Expr, int]
Integral = Optional[tuple[Expr, Expr]]


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _form(name: str, args: Sequence[Basic], python: Callable[[], Basic]) -> str:
    return _agree(lambda: rc.logic_call('risch_forms', [Symbol(name), *args]), python)


def _pair(found: Integral) -> Basic:
    return NONE if found is None else Tuple(*found)


def _truth(value: Optional[bool]) -> Basic:
    return NONE if value is None else true if value else false


def _integrate(f: Expr) -> str:
    return _agree(lambda: rc.logic_call('risch_integrate', [f, x]), lambda: risch_integrate(f, x))


# ---------------------------------------------------------------------------
# several radicands, exponentials of a radical (mixed_exponential.py)

X: Final[Expr] = exp(x)
Y: Final[Expr] = sqrt(x + X)
THIRD: Final[Expr] = Rational(1, 3)

RADICANDS: Final[list[tuple[Expr, bool]]] = [
    *[(diff(F, x), True) for F in (
        sqrt(X + x)*sqrt(X - x)*exp(-x), x*sqrt(X + x)*sqrt(X - x), sqrt(X + x)*(X - x)**THIRD,
        sqrt(x)*sqrt(x + X) + 2*sqrt(x), log(sqrt(X + x) + sqrt(X - x)), atan(sqrt(X + x)/sqrt(X - x)),
        log(sqrt(X + x) - 1) + sqrt(X - x))],
    *[(f, False) for f in (
        sqrt(X - x)*sqrt(X + x), sqrt(X + x) + sqrt(X - x), 1/(sqrt(X + x) + sqrt(X - x)),
        sqrt(X + x)/sqrt(X - x), sqrt(X + x)*(X - x)**THIRD, sqrt(x)*sqrt(x + X) + sqrt(x),
        sqrt(x + X)*sqrt(x + log(x)), sqrt(x)*sqrt(X + 1)*sqrt(x + log(x)))]]


@pytest.mark.parametrize('f, elementary', RADICANDS, ids=str)
def test_several_radicands(f: Expr, elementary: bool) -> None:
    _form('mixed_radicals', [f, x], lambda: _pair(integrate_mixed_radicals(f, x)))
    text = _integrate(f)
    assert not text.endswith('Error') and ('Integral' not in text) == elementary


def test_several_radicands_with_a_parameter() -> None:
    f = diff(sqrt(b*X + x)*sqrt(X - x), x)
    _form('mixed_radicals', [f, x], lambda: _pair(integrate_mixed_radicals(f, x)))


def test_dependent_radicals_are_refused() -> None:
    f = sqrt(X + x)*sqrt(x**2*X + x**3)
    assert _form('mixed_radicals', [f, x], lambda: _pair(integrate_mixed_radicals(f, x))) == 'NONE'
    assert _integrate(f) == 'NotImplementedError'
    assert _integrate(sqrt(x)*f) == 'NotImplementedError'


# (solutions whose leading terms cancel above t == 0 and t == oo)
Y2: Final[Expr] = sqrt(X + x**2/4)
W: Final[Expr] = sqrt(exp(2*x) + X)
Z: Final[Expr] = (X + x**3/27)**THIRD

EXPONENTIALS: Final[list[tuple[Expr, bool]]] = [
    *[(f, False) for f in (
        exp(Y), exp(Y)/Y, exp(Y) + exp(-Y), exp((x + X)**THIRD), exp(sqrt(1 + x*X)), exp(1/Y),
        exp(sqrt(1 + 1/(X + 1))), diff(exp(Y), x) + 1/Y)],
    *[(diff(F, x), True) for F in (
        exp(Y), x*exp(Y), Y*exp(Y), exp(2*Y)/(x + 1), X*exp(-Y), exp(1/Y), exp((x + X)**THIRD)*x,
        x*exp(sqrt(1 + x*X)), exp(x*sqrt(X + 1)), X*exp(sqrt(exp(2*x) + x)),
        exp(2*Y2)/(x*(Y2 - x/2)), exp(-2*Y2)/(x*(Y2 + x/2)), exp(3*Z)/(x**2*(Z - x/3)), (X - W)*exp(x*W/X),
        exp(4*Y2)/(x*(Y2 - x/2))**2, exp(2*Y2)*(1/(x*(Y2 - x/2)) + x))],
    ((1 + X)*exp(Y)/Y, True)]


ANOTHER_FORM: Final[Expr] = diff((X - W)*exp(x*W/X), x)


@pytest.mark.parametrize('f, elementary', EXPONENTIALS, ids=str)
def test_exponentials_of_a_radical(f: Expr, elementary: bool) -> None:
    text = _form('exponential_of_radical', [f, x], lambda: _pair(integrate_exponential_of_radical(f, x)))
    assert text != 'NONE' and ('Integral' not in text) == elementary
    if f == ANOTHER_FORM:
        # (the exponential of the tower is exp(x*W/X) in one language and exp(x + x*W/X) in the other: the same value)
        rust, python = rc.logic_call('risch_integrate', [f, x]), risch_integrate(f, x)
        for point in (Rational(1, 3), Rational(-7, 5)):
            u, v = (complex(e.subs(x, point).evalf(20)) for e in (rust, python))
            assert abs(u - v) < 1e-14
        return
    _integrate(f)


# (a parameter and a second radicand outside the exponent are decided since batch 40: test_wave33_integrals_agree.py)
@pytest.mark.parametrize('f', [exp(Y)/(1 + exp(Y)), exp(Y + sqrt(X - x)), exp(Y)*sqrt(2*x + 2*X)], ids=str)
def test_exponentials_of_a_radical_refused(f: Expr) -> None:
    assert _form('exponential_of_radical', [f, x],
                 lambda: _pair(integrate_exponential_of_radical(f, x))) == 'NONE'


def test_mixed_exponential_antiderivative() -> None:
    cases: list[tuple[Expr, bool]] = [(diff(x*sqrt(X + x)*sqrt(X - x), x), True), (diff(x*exp(Y), x), True),
                                      (exp(Y), False), (x*X, False)]
    for f, expected in cases:
        def python() -> Basic:
            found = mixed_exponential_antiderivative(f, x)
            return NONE if found is None else found
        assert (_form('mixed_exponential_antiderivative', [f, x], python) != 'NONE') == expected


# ---------------------------------------------------------------------------
# the levels of the tower, the Riccati and the other nonlinear monomials

def _e(e: Like) -> Expr:
    return Integer(e) if isinstance(e, int) else e


class Tower:
    """A tower over ``QQ(x)`` given by its derivations and its labels."""

    def __init__(self, levels: Sequence[tuple[Like, Symbol]], exts: Sequence[Optional[Extension]] = (),
                 extargs: Sequence[Optional[Expr]] = ()) -> None:
        self.gens: list[Symbol] = [x] + [g for _, g in levels]
        self.derivations: list[Expr] = [Integer(1)] + [_e(d) for d, _ in levels]
        self.exts: list[Optional[Extension]] = list(exts)
        self.extargs: list[Optional[Expr]] = list(extargs)

    def python(self) -> DifferentialExtension:
        polys = [TowerPoly.from_expr(d, g) for d, g in zip(self.derivations, self.gens)]
        if not self.exts:
            return DifferentialExtension.manual(polys)
        return DifferentialExtension.manual(polys, exts=list(self.exts), extargs=list(self.extargs))

    def rust(self) -> Tuple:
        return Tuple(Tuple(*self.gens), Tuple(*self.derivations),
                     Tuple(*[NONE if e is None else Symbol(e) for e in self.exts]),
                     Tuple(*[NONE if e is None else e for e in self.extargs]), Tuple())

    def check(self, name: str, args: Sequence[Basic], python: Callable[[DifferentialExtension], Basic]) -> str:
        return _agree(lambda: rc.logic_call('risch_tower', [Symbol(name), self.rust(), *args]),
                      lambda: python(self.python()))

    def separate(self, f: Like) -> str:
        fa, fd = risch.frac_in(RationalFunction.from_expr(_e(f)), self.gens[-1], cancel=True)

        def python(DE: DifferentialExtension) -> Basic:
            DE.fa, DE.fd = fa, fd
            return Tuple(*risch_integrate_separate((fa.as_element()/fd.as_element()).as_expr(), x, DE))
        return self.check('integrate_separate', [fa.as_expr(), fd.as_expr()], python)

    def primes(self) -> str:
        return self.check('degree_one_special_primes', [Tuple()], lambda DE: Tuple(
            *[prime.p.as_expr() for prime in specials.degree_one_special_primes(DE)]))

    def no_orbits(self) -> str:
        return self.check('no_algebraic_solution_orbits', [],
                          lambda DE: _truth(specials.no_algebraic_solution_orbits(DE)))

    def liouvillian(self, index: int) -> str:
        return self.check('is_liouvillian_level', [Integer(index)],
                          lambda DE: _truth(specials.is_liouvillian_level(DE, index)))


LINEAR: Final[list[tuple[Like, Symbol]]] = [(2*x*u, u), (-2*x*t + 1, t)]
AIRY: Final[Expr] = t**2 + x
ABOVE_ERF: Final[Tower] = Tower([(-2*x*u, u), (u, w), (AIRY, t)], ['exp', None, None], [-x**2, None, None])
KOVACIC: Final[Tower] = Tower([(u, u), (t**2 - x**2 - 1, t)])
CONJUGATES: Final[Tower] = Tower([(1/x, u), (t**2 + 2/x**2, t)])
ABEL: Final[Expr] = t**3 + x*t + 1

# (the tower, the integrand, whether the integral is elementary)
LEVELS: Final[list[tuple[Tower, Expr, bool]]] = [
    # u == exp(x**2) below a linear monomial which the integrand does not contain
    (Tower(LINEAR), u, True), (Tower(LINEAR, ['exp', None], [x**2, None]), u, True),
    (Tower(LINEAR), x*u + u, True), (Tower(LINEAR), x**2*u, True), (Tower(LINEAR), u/x, False),
    # an unlabeled primitive below Airy's monomial
    (ABOVE_ERF, u, True), (ABOVE_ERF, x*u + w, True), (ABOVE_ERF, t + u, False),
    # Riccati monomials over Liouvillian towers
    *[(Tower([(Du, u), (AIRY, t)]), f, elementary) for Du in (u, 1/x) for f, elementary in (
        (t, False), (t*u, False), (AIRY + 1/x, True), (2*t*AIRY + Du, True))],
    (KOVACIC, t, True), (KOVACIC, 1/(t + x), False), (CONJUGATES, t, True), (CONJUGATES, t*u, False),
    # Abel's equation
    *[(Tower([(ABEL, t)]), f, elementary) for f, elementary in (
        (t, False), (t**2, False), (x*t + 1/t, False), (t*ABEL + 1/x, True))]]


@pytest.mark.parametrize('case', range(len(LEVELS)))
def test_levels_of_the_tower(case: int) -> None:
    tower, f, elementary = LEVELS[case]
    text = tower.separate(f)
    assert text.startswith('(') and ('Integral' not in text) == elementary


def test_unlabeled_monomial_above_other_refused() -> None:
    assert Tower([(AIRY, t), (t, w)]).separate(t) == 'NotImplementedError'


def test_riccati_specials_over_liouvillian_towers() -> None:
    for Du in (u, 1/x):
        tower = Tower([(Du, u), (AIRY, t)])
        assert tower.liouvillian(1) == 'True' and tower.primes() == '()'
    assert KOVACIC.primes() == '(t + x,)'
    assert CONJUGATES.primes().count('sqrt(7)') >= 2
    # not Liouvillian below; coefficients outside C(x)
    tower = Tower([(AIRY, t), (u**2 + x, u)])
    assert tower.liouvillian(1) == 'False' and tower.primes() == 'NotImplementedError'
    assert Tower([(u, u), (t**2 + u, t)]).primes() == 'NotImplementedError'


def test_orbits_of_algebraic_solutions() -> None:
    for Dt in (ABEL, t**4 + x*t + 1, t**3 - 3*x*t + 1, t**3 + x**2*t + 1, t**5 + x*t**2 + 1):
        tower = Tower([(Dt, t)])
        assert tower.no_orbits() == 'True' and tower.primes() == '()'
    for Dt in (t**3 - x**3 + 1, t**3 - x**6 + 2*x, -t**3 + 2*x*t**2 - 1, t**3 + 1/x):
        tower = Tower([(Dt, t)])
        assert tower.no_orbits() == 'False' and tower.primes() == 'NotImplementedError'


# ---------------------------------------------------------------------------
# the elementary part of a nonelementary integral

PARTIAL: Final[list[tuple[Expr, Optional[tuple[Expr, Expr]]]]] = [
    (X*log(x) + X/x + exp(exp(x**2)), (X*log(x), exp(exp(x**2)))),
    (log(x) + exp(X)/x, (x*log(x) - x, exp(X)/x)),
    (exp(x**2) + 2*x*exp(x**2), (exp(x**2), exp(x**2))),
    (x*X + X/x, ((x - 1)*X, X/x)),
    (log(log(x)) + 1/log(x) + exp(exp(X)), (x*log(log(x)), exp(exp(X)))),
    (tan(x)**2 + x*tan(x), (tan(x) - x, x*tan(x))),
    (exp(x**2)*atan(x) + 1/(x**2 + 1), (atan(x), exp(x**2)*atan(x))),
    (X/(X + x) + x*X, (x + (x - 1)*X, -x/(x + X))),
    (log(x)**2/(x + 1) + log(x), (x*log(x) - x, log(x)**2/(x + 1))),
    ((2*log(x)**2 - log(x) - x**2)/(log(x)**3 - x**2*log(x)),
     (log(x + log(x))/2 - log(-x + log(x))/2, 1/log(x))),
    (x*X, None), (exp(x**2), None), (sin(x)/x + cos(x), None), (Y, None)]


@pytest.mark.parametrize('f, expected', PARTIAL, ids=str)
def test_risch_integrate_partial(f: Expr, expected: Optional[tuple[Expr, Expr]]) -> None:
    assert risch_integrate_partial(f, x) == expected
    _form('risch_integrate_partial', [f, x], lambda: _pair(risch_integrate_partial(f, x)))


# ---------------------------------------------------------------------------
# error functions

def _derivative(F: Expr) -> Expr:
    return expand(diff(F, x))


def _erf_decision(f: Expr) -> Tuple:
    found = erf_integral(f, x)
    return Tuple(NONE if found.antiderivative is None else found.antiderivative, _truth(found.verdict),
                 Symbol(found.reason))


S: Final[Expr] = fresnels(x)
C: Final[Expr] = fresnelc(x)

FOUND: Final[list[Expr]] = [
    erf(x)*erf(2*x), erf(x)*erfi(x), x**2*erf(x)**2,
    *[_derivative(G) for G in (
        (x**2 + 1)*erf(x)*erf(x + 1), x*erf(x)*erf(2*x) + erf(sqrt(5)*x), erf(x)*erf(x + 1)/(X + 1),
        x*erf(x + 1) + erf(sqrt(2)*x + Rational(1, 2)), erf(x)**2/(X + 1), erf(x)*log(X + 1))],
    # Fresnel integrals
    S**2, C**2, C*S, S, x*S, sin(pi*x**2/2)*S, cos(pi*x**2/2)*C, fresnelc(2*x),
    _derivative(x*C*S), _derivative(S/(x + 1)),
    # Knowles' case
    exp(-log(x)**2)/sqrt(x), exp(-log(2*x)**2), x**a*exp(-log(x)**2), exp(-log(x + 1)**2)/sqrt(x + 1),
    exp(-log(2*x + 1)**2), x**THIRD*erf(log(x)), x*erf(log(x)),
    *[_derivative(G) for G in (
        x*erf(log(x))/(x + 1), x**2*erf(log(x) + Rational(1, 2))/(x + 1), exp(-log(x)**2)/log(x),
        x*erf(log(x) + 1)*erf(log(x)), log(x + 1)*erf(log(x)), x**3*erf(sqrt(2)*log(x)) + x*exp(-log(x)**4))],
    # the square root of a polynomial
    (2*x + 1)*exp(-(x**2 + x)**2)]

PROVED_NONE: Final[list[Expr]] = [
    x*erf(x)*erf(2*x), erf(x)*erf(x + 1), x*erf(x)*erfi(x), exp(-x**2)*erf(x)/(X + 1), S/x, x*S**2,
    exp(-log(x)**2)/(x + 1), x*exp(-log(x)**2)/(x**2 + 1), exp(-log(x)**4), exp(-log(x)**2)/(x*log(x)),
    exp(-1/log(x))/x, exp(-log(x)**3)/x, erf(log(x))/(x + 1), exp(-2*log(x)**2)*erf(log(x))/x,
    exp(-log(x + 1)**2)/(x + 2), erf(log(x + 1))/x, sqrt(x)*exp(-log(x)**2)/(x + 1), exp(-x**4 + x),
    log(2)*erf(x)/x, E*erf(x)/x]

UNDECIDED: Final[list[Expr]] = [
    exp(-x**2)*erf(x)/(exp(-x**2) + 1), exp(-log(x)**2)*log(x + 1), EulerGamma*erf(x)/x]


@pytest.mark.parametrize('f, verdict', [(f, true) for f in FOUND] + [(f, false) for f in PROVED_NONE]
                         + [(f, NONE) for f in UNDECIDED], ids=str)
def test_error_functions(f: Expr, verdict: Basic) -> None:
    expected = _erf_decision(f)
    assert expected.args[1] == verdict
    _form('erf_integral', [f, x], lambda: expected)


def test_error_functions_without_schanuel() -> None:
    f = log(2)*erf(x)/x

    def python() -> Basic:
        with configure(assume_schanuel=False):
            return _erf_decision(f)
    text = _agree(lambda: rc.logic_call('without_schanuel', [Symbol('risch_forms'), Symbol('erf_integral'), f, x]),
                  python)
    assert text.startswith('(NONE, NONE, ')


def test_independent_error_functions() -> None:
    f = erf(x)*erf(2*x)*erf(x + 1)

    def python() -> Basic:
        prepared, _ = _prepare(f, x)
        return NONE if prepared is None else _truth(_independent(prepared))
    assert _form('independent_error_functions', [f, x], python) == 'True'


def test_square_completions() -> None:
    cases: list[tuple[Expr, str]] = [
        (-x**4 + x, '((), True)'), (3 - (x**2 + x)**2, '(((3, 1, x**2 + x),), True)'),
        (-2*a*x**2 - x**4, '(((a**2, 1, a + x**2),), True)')]
    for B, expected in cases:
        def python() -> Basic:
            found, complete = _square_completions(RationalFunction.from_expr(B), [x])
            return Tuple(Tuple(*[Tuple(*[e.as_expr() for e in square]) for square in found]), _truth(complete))
        assert _form('square_completions', [B, Tuple(x)], python) == expected
