"""The Risch algorithm of the integration round of 2026-12-30 (tasks C1 and K1)
in the Rust port against the Python, on the inputs of its regression tests
(``integrals/risch/tests/test_round30_C1.py``, ``test_round30_K1.py`` and the
changed cases of ``test_round29_R1.py``, ``test_risch_task4.py`` and
``test_risch_task6.py``): the powers with constant exponents, Schanuel's
conjecture, the hidden relations of the constants, and the special polynomials
of the Riccati and other nonlinear monomials."""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Callable, Optional, Sequence, Union

import pytest

from sympy_extras.core import Catalan, E, EulerGamma, GoldenRatio, I, Integer, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import false, true
from sympy_extras.functions import atan, exp, log, tan
from sympy_extras.integrals.risch import algebraic_solutions, constants, logderivative, rde, riccati, risch, specials
from sympy_extras.integrals.risch.prde import limited_integrate_reduce
from sympy_extras.integrals.risch.risch import DifferentialExtension, NonElementaryIntegral, risch_integrate
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
from sympy_extras.settings import configure

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y, t, u = (Symbol(name) for name in 'x y t u'.split())
NONE = Symbol('NONE')
h = exp(Rational(1, 2))

Like = Union[Expr, int]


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


def _e(e: Like) -> Expr:
    return Integer(e) if isinstance(e, int) else e


def _polys(values: Sequence[TowerPoly]) -> Tuple:
    return Tuple(*[v.as_expr() for v in values])


def _field(values: Sequence[RationalFunction]) -> Tuple:
    return Tuple(*[v.as_expr() for v in values])


def _truth(value: bool) -> Basic:
    return true if value else false


def _q(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _R(e: Like) -> RationalFunction:
    return RationalFunction.from_expr(_e(e))


class Tower:
    """A tower over ``QQ(x)`` given by its derivations, the monomials not
    labeled."""

    def __init__(self, *D: tuple[Symbol, Like]) -> None:
        self.gens: list[Symbol] = [x] + [g for g, _ in D]
        self.derivations: list[Expr] = [Integer(1)] + [_e(d) for _, d in D]

    @property
    def t(self) -> Symbol:
        return self.gens[-1]

    def python(self) -> DifferentialExtension:
        return DifferentialExtension.manual([TowerPoly.from_expr(d, g)
                                             for d, g in zip(self.derivations, self.gens)])

    def rust(self) -> Tuple:
        return Tuple(Tuple(*self.gens), Tuple(*self.derivations), Tuple(), Tuple(), Tuple())

    def poly(self, e: Like) -> TowerPoly:
        return TowerPoly.from_element_strict(_R(e), self.t)


def _over(Dt: Like) -> Tower:
    """``Q(x, t)`` with ``Dt``."""
    return Tower((t, Dt))


def _check(tower: Tower, name: str, args: Sequence[Basic], python: Callable[[DifferentialExtension], Basic]) -> str:
    return _agree(lambda: rc.logic_call('risch_tower', [Symbol(name), tower.rust(), *args]),
                  lambda: python(tower.python()))


def _form(name: str, args: Sequence[Basic], python: Callable[[], Basic]) -> str:
    return _agree(lambda: rc.logic_call('risch_forms', [Symbol(name), *args]), python)


def _separate(tower: Tower, f: Like) -> str:
    fa, fd = risch.frac_in(_R(f), tower.t, cancel=True)

    def python(DE: DifferentialExtension) -> Basic:
        DE.fa, DE.fd = fa, fd
        return Tuple(*risch.risch_integrate_separate((fa.as_element()/fd.as_element()).as_expr(), x, DE))
    return _check(tower, 'integrate_separate', [fa.as_expr(), fd.as_expr()], python)


def _integrate(f: Expr) -> str:
    return _agree(lambda: rc.logic_call('risch_integrate', [f, x]), lambda: risch_integrate(f, x))


# ---------------------------------------------------------------------------
# the special polynomials

QUADRATIC = t**2 - 1/(4*x) + Rational(3, 16)/x**2
Q = t**2 + t/(2*x) + (1 - 4*x)/(16*x**2)
SPECIALS: list[Expr] = [
    t**2 - x**2, t**2 + 2/x**2, QUADRATIC, t**2 - x**2 + 1, t**2 + x, x*t**2 + t + 1, t**3 + x, t**4 + x,
    t**3 + x**2, t**3 - x**3, t**3 + t - x, 2*t**3 + x, t**5 + x**2 + 1, t**3 - x**3 + 1, t**3 - 2,
    t**3 + x*t + 1, t**3 + 1/x]


def _primes_and_others(found: tuple[list[specials.SpecialPrime], list[TowerPoly]]) -> Basic:
    return Tuple(_polys([prime.p for prime in found[0]]), _polys(found[1]))


def _specials(DE: DifferentialExtension) -> Basic:
    found = riccati.riccati_specials(DE)
    return Tuple(_field(found.points), NONE if found.quadratic is None else found.quadratic.as_expr())


def _traces(DE: DifferentialExtension) -> Basic:
    found = algebraic_solutions.branch_traces(DE)
    if found is None:
        return NONE
    return Tuple(*[Tuple(_q(mu), Tuple(*[_q(c) for c in q]), _q(trace)) for mu, q, trace in found])


@pytest.mark.parametrize('Dt', SPECIALS, ids=str)
def test_special_polynomials(Dt: Expr) -> None:
    tower = _over(Dt)
    one, middle = tower.poly(1), tower.poly(t)
    _check(tower, 'degree_one_special_primes', [Tuple()],
           lambda DE: _polys([p.p for p in specials.degree_one_special_primes(DE)]))
    _check(tower, 'special_primes_and_others', [Tuple()],
           lambda DE: _primes_and_others(specials.special_primes_and_others(DE)))
    _check(tower, 'riccati_specials', [], _specials)
    _check(tower, 'branch_traces', [], _traces)
    _check(tower, 'no_algebraic_solutions', [],
           lambda DE: _truth(algebraic_solutions.no_algebraic_solutions(DE)))
    _check(tower, 'special_denom', [Integer(1), t, Integer(1), Integer(1), Integer(1)],
           lambda DE: _polys(rde.special_denom(one, middle, one, one, one, DE)))


def test_expected_special_polynomials() -> None:
    def primes(Dt: Expr) -> str:
        return _check(_over(Dt), 'degree_one_special_primes', [Tuple()],
                      lambda DE: _polys([p.p for p in specials.degree_one_special_primes(DE)]))
    assert primes(t**2 - x**2) == '()'
    assert primes(t**2 + 2/x**2).count('t') == 2 + primes(t**2 + 2/x**2).count('sqrt')
    assert primes(t**3 + x) == '()'
    # (none since round 32: specials.no_algebraic_solution_orbits)
    assert primes(t**3 + x*t + 1) == '()'
    assert primes(t**3 + 1/x) == 'NotImplementedError'
    assert _check(_over(t**3 + x), 'branch_traces', [], _traces) == \
        '((1/3, (1, 1), 2/9), (1/3, (1, -1, 1), 4/9))'


def test_unknown_specials_are_refused() -> None:
    for Dt in (t**3 + 1/x,):
        tower = _over(Dt)
        one, middle = tower.poly(1), tower.poly(t)
        assert _check(tower, 'special_denom', [Integer(1), t, Integer(1), Integer(1), Integer(1)],
                      lambda DE: _polys(rde.special_denom(one, middle, one, one, one, DE))) == 'NotImplementedError'

        def reduced(DE: DifferentialExtension) -> Basic:
            limited_integrate_reduce(middle, one, [(one, one)], DE)
            return NONE
        assert _check(tower, 'limited_integrate_reduce', [t, Integer(1), Tuple(Tuple(Integer(1), Integer(1)))],
                      reduced) == 'NotImplementedError'


def test_kovacic_solutions() -> None:
    first: list[tuple[Expr, str]] = [
        (x**2 - 1, '(-x,)'), (x**2 + 1, '(x,)'), (x**4 + 2*x, '(x**2,)'), (1/(x**2 + 1)**2, '(x/(x**2 + 1),)'),
        (x**2, '()'), (x, '()'), (2/x**2, 'NotImplementedError'), (y*x, 'NotImplementedError')]
    for r, expected in first:
        assert _form('rational_riccati_solutions', [r, x],
                     lambda: _field(riccati.rational_riccati_solutions(_R(r), x))) == expected
    second: list[tuple[Expr, str]] = [(1/(4*x) - Rational(3, 16)/x**2, '(1/(2*x),)'), (-2/x**2, '(1/x,)'), (x, '()')]
    for r, expected in second:
        assert _form('symmetric_square_solutions', [r, x],
                     lambda: _field(riccati.symmetric_square_solutions(_R(r), x))) == expected


def test_quadratic_cancellation_order() -> None:
    tower = _over(QUADRATIC)
    DE = tower.python()
    q = tower.poly(Q)
    s = risch.derivation(q, DE).exquo(q)
    cases: list[tuple[TowerPoly, str]] = [(s.mul_ground(_R(3)), '3'), (tower.poly(x*t), 'NONE')]
    for f, expected in cases:
        def order(DE: DifferentialExtension) -> Basic:
            found = riccati.quadratic_cancellation_order(f, q, DE)
            return NONE if found is None else Integer(found)
        assert _check(tower, 'quadratic_cancellation_order', [f.as_expr(), q.as_expr()], order) == expected


# ---------------------------------------------------------------------------
# the integration over the other monomials

PAIR = t**2 + t/x + 2/x**2
ONE_LEVEL: list[tuple[Expr, Expr, bool]] = [
    (t**2 - x**2, t, False), (t**2 - x**2, 1/(t - x), False), (t**2 - x**2, t**2, True),
    (t**2 + 2/x**2, t, True), (t**2 + 2/x**2, 1/PAIR, True), (t**2 + 2/x**2, t/PAIR, True),
    (t**2 + 2/x**2, 1/PAIR**2, True), (t**2 + 2/x**2, t**2, True), (t**2 + 2/x**2, x*t, False),
    (QUADRATIC, t, True), (QUADRATIC, 1/Q, True), (QUADRATIC, t/Q, True), (QUADRATIC, 1/Q**2, True),
    (QUADRATIC, (2*t + 1/(2*x))/Q, True), (QUADRATIC, t**2, True), (QUADRATIC, x*t, False),
    (t**3 + x, t, False), (t**3 + x, t**2, False), (t**3 + x, 1/t, False), (t**3 + x, t**3, True),
    (t**3 + x, 3*t**2*(t**3 + x)/(t**3 + 1), True),
    (t/x + 1, 2*t/x**2, True), (t/x + 1, 2*t/x**2 + 1/t, True)]


@pytest.mark.parametrize('Dt, f, elementary', ONE_LEVEL, ids=str)
def test_integrals_over_one_monomial(Dt: Expr, f: Expr, elementary: bool) -> None:
    text = _separate(_over(Dt), f)
    assert text.startswith('(') and ('Integral' not in text) == elementary


EXPONENTIAL = 2*x*u
TWO_LEVELS: list[tuple[Tower, Expr, bool]] = [
    # the Risch differential equations over Q(x, t), u == exp(Integral(t))
    (Tower((t, QUADRATIC), (u, t*u)), (2*t**2 - 1/(4*x) + Rational(3, 16)/x**2)*u, True),
    (Tower((t, QUADRATIC), (u, t*u)), u, False),
    (Tower((t, t**3 + x), (u, t*u)), (t**3 + x + t**2)*u, True),
    (Tower((t, t**3 + x), (u, t*u)), u*(t**2 - t**3 - x)/t**2, True),
    (Tower((t, t**3 + x), (u, t*u)), u, False),
    # the free directions over Q(x, u), u == exp(x**2)
    *[(Tower((u, EXPONENTIAL), (t, u*(1 - t**2))), f, True) for f in (u*t + u, u*t - u, u*t, u*t + 2*u)],
    *[(Tower((u, EXPONENTIAL), (t, u*t + u)), f, True) for f in (u*t, u*t + x*u, u*t + 2*x*u)],
    *[(Tower((u, EXPONENTIAL), (t, -2*x*t + 1)), f, True)
      for f in (-2*x*t + 1 + u, t*u, -2*x*t + 1 + 2*u, 2*x*u*t + u*t)]]


@pytest.mark.parametrize('case', range(len(TWO_LEVELS)))
def test_integrals_over_two_monomials(case: int) -> None:
    tower, f, elementary = TWO_LEVELS[case]
    text = _separate(tower, f)
    assert text.startswith('(') and ('Integral' not in text) == elementary


def test_quadratic_special_denominator() -> None:
    dq = risch.derivation(_over(QUADRATIC).poly(Q), _over(QUADRATIC).python()).as_expr()
    text = _separate(Tower((t, QUADRATIC), (u, t*u)), u*(t*Q - dq)/Q**2)
    assert text.startswith('(') and 'Integral' not in text


# ---------------------------------------------------------------------------
# powers with a constant exponent

POWERS: list[Expr] = [
    x**pi, x**log(2), x**y, x**sqrt(2), x**sqrt(2)*log(x), x**pi*log(x)**2, x**(1 + I), (x + 1)**pi*x, x**pi/x,
    x**pi/((x**pi + 1)*x), log(x)**pi/x, exp(x)**pi, (x**2)**pi, (1/x)**pi, x**pi*(2*x)**pi, (x**2)**y*x,
    x**(log(4)/log(2)), log(x**y)]


@pytest.mark.parametrize('f', POWERS, ids=str)
def test_constant_exponents(f: Expr) -> None:
    text = _integrate(f)
    assert not text.endswith('Error') and 'Integral' not in text


def test_constant_exponents_answers() -> None:
    assert _integrate(x**(log(4)/log(2))) == 'x**3/3'
    assert 'Integral' in _integrate(x**pi*exp(x))


# ---------------------------------------------------------------------------
# Schanuel's conjecture

DECIDED: list[Expr] = [
    exp(pi*x) + exp(E*x), exp(x*log(2)**2) + exp(x*log(3)), pi**x + E**x, exp(pi*x)/(exp(pi*x) + exp(E*x)),
    exp(x*pi**2) + exp(x*E), exp((E + pi)*x)/(exp(E*x) + 1), exp(pi*x) + exp(E*x)/x]
BEYOND: list[Expr] = [
    exp(EulerGamma*x) + exp(x), exp(Catalan*x) + exp(x), x**EulerGamma, x**EulerGamma*log(x),
    exp(x*(pi + EulerGamma)) + exp(x), x**EulerGamma*exp(x)]


@pytest.mark.parametrize('f', DECIDED, ids=str)
def test_integrals_under_schanuel(f: Expr) -> None:
    assert not _integrate(f).endswith('Error')


@pytest.mark.parametrize('f', DECIDED + BEYOND, ids=str)
def test_refused_without_schanuel(f: Expr) -> None:
    def python() -> Basic:
        with configure(assume_schanuel=False):
            return risch_integrate(f, x)
    _agree(lambda: rc.logic_call('without_schanuel', [Symbol('risch_integrate'), f, x]), python)


@pytest.mark.parametrize('f', BEYOND, ids=str)
def test_integrals_with_euler_and_catalan_constants(f: Expr) -> None:
    _integrate(f)

    def python() -> Basic:
        with configure(assume_gamma_catalan=True):
            return risch_integrate(f, x)
    text = _agree(lambda: rc.logic_call('assume_gamma_catalan', [Symbol('risch_integrate'), f, x]), python)
    assert not text.endswith('Error')


def test_check_under_schanuel() -> None:
    rest = NonElementaryIntegral(exp(E*x)/x, x)
    cases: list[tuple[Expr, bool, Expr, Expr, str]] = [
        (exp(pi*x), False, exp(pi*x), Integer(0), 'True'),
        (exp(pi*x) + exp(E*x), True, exp(pi*x)/pi + exp(E*x)/E, Integer(0), 'True'),
        (exp(pi*x) + exp(E*x)/x, True, exp(pi*x)/pi, rest, 'True'),
        (exp(pi*x), True, exp(pi*x), Integer(0), 'NotImplementedError'),
        (exp(pi*x) + exp(E*x)/x, True, exp(pi*x), rest, 'NotImplementedError')]
    for f, used, elementary, nonelementary, expected in cases:
        def python() -> Basic:
            constants.check_under_schanuel(f, x, -1 if used else constants.schanuel_uses, elementary, nonelementary)
            return true
        assert _form('check_under_schanuel', [f, x, _truth(used), elementary, nonelementary], python) == expected


Monomial = Sequence[tuple[Expr, int]]


def test_independence_obstacle() -> None:
    one: Monomial = ()
    e1, p1, l2, l3 = [(E, 1)], [(pi, 1)], [(log(2), 2)], [(log(3), 1)]
    g, g2 = [(EulerGamma, 1)], [(EulerGamma, 2)]
    # (without the conjecture, by default, with the assumption on the two constants)
    cases: list[tuple[list[Monomial], str, str, str]] = [
        ([one, e1, p1], 'True', 'False', 'False'), ([l2, l3], 'True', 'False', 'False'),
        ([one, g], 'True', 'True', 'False'),
        ([one, g, g2, [(EulerGamma, 1), (pi, 1)]], 'True', 'True', 'False'),
        ([one, [(log(pi), 1)], p1, e1], 'True', 'False', 'False'),
        ([one, [(2**sqrt(2), 1)], [(log(2), 1)]], 'True', 'True', 'True')]
    for monomials, proved, default, assumed in cases:
        given = Tuple(*[Tuple(*[Tuple(b, Integer(k)) for b, k in m]) for m in monomials])

        def python(schanuel: bool = True, gamma_catalan: bool = False) -> Basic:
            with configure(assume_schanuel=schanuel, assume_gamma_catalan=gamma_catalan):
                return _truth(constants.independence_obstacle([frozenset(m) for m in monomials]) is not None)
        name = Symbol('independence_obstacle')
        assert _form('independence_obstacle', [given], lambda: python()) == default
        assert _agree(lambda: rc.logic_call('without_schanuel', [Symbol('risch_forms'), name, given]),
                      lambda: python(schanuel=False)) == proved
        assert _agree(lambda: rc.logic_call('assume_gamma_catalan', [Symbol('risch_forms'), name, given]),
                      lambda: python(gamma_catalan=True)) == assumed


# ---------------------------------------------------------------------------
# the hidden relations of the constants

def test_normal_forms() -> None:
    cases: list[tuple[list[Expr], str]] = [
        ([log(2*pi), log(-pi)], '(log(2) + log(pi), log(pi) + I*pi)'), ([GoldenRatio], '(1/2 + sqrt(5)/2,)')]
    for given, expected in cases:
        text = _form('normalize_constants', [Tuple(*given), Tuple(x)],
                     lambda: _field(constants.normalize_constants([_R(e) for e in given], [x])))
        assert text == expected


HIDDEN: list[Expr] = [
    exp(x)/((exp(x) - h)*(exp(2*x) - E)), 1/((exp(x) - h)*(exp(2*x) - E)), 1/((exp(x) - E)*(exp(x/2) - h)),
    1/(x*(log(x) - log(4))*(log(x) - 2*log(2))), log(4)/(x*(log(x) - log(4))*(log(x) - 2*log(2))),
    1/(x*(log(x) - log(2))*(log(x)**2 - log(4)**2)), 4**x/(2**x*log(4) - 2*log(2)),
    1/(x*(log(4*x) - 2*log(2))*log(x)), log(x)/x + 1/(x*(log(4*x) - 2*log(2))*log(x)),
    exp(x)/((exp(x + Rational(1, 2)) - E)*(exp(x) - h)), 1/((exp(x + Rational(1, 2)) - E)*(exp(2*x) - E)),
    GoldenRatio/((x - GoldenRatio)*(x - (1 + sqrt(5))/2)),
    1/((x - GoldenRatio)*(x - (1 + sqrt(5))/2)*(x - 1))]


@pytest.mark.parametrize('f', HIDDEN, ids=str)
def test_hidden_relations_of_the_integrand(f: Expr) -> None:
    text = _integrate(f)
    assert not text.endswith('Error') and 'nan' not in text and 'exp_atom' not in text and 'Integral' not in text


def _relations(exprs: Sequence[Expr], tower: Sequence[Symbol] = ()) -> str:
    def python() -> Basic:
        rule = constants.constant_relations(exprs, tower=tower)
        return Tuple(*sorted((Tuple(g, value) for g, value in rule.items()), key=str))
    return _form('constant_relations', [Tuple(*exprs), Tuple(), Tuple(*tower)], python)


def test_constant_relations() -> None:
    assert _relations([1/(x*(log(x) - log(4))*(log(x) - 2*log(2)))]) == '((log(4), 2*log(2)),)'
    assert _relations([exp(x)/(exp(x) - E)]) == '()'
    assert _relations([log(5) + log(6)]) == '()'
    assert _relations([log(2) + log(3) + log(6)]) == '((log(6), log(2) + log(3)),)'
    assert 'exp_atom**2' in _relations([E + exp(Rational(3, 2))])
    assert _relations([GoldenRatio + sqrt(5)*x]) == '((GoldenRatio, 1/2 + sqrt(5)/2),)'
    assert _relations([1/(x*(log(4*x) - 2*log(2))*log(x))], [x]) == \
        '((log(4), 2*log(2)), (log(4*x), log(x) + 2*log(2)))'


def test_exponential_atoms_cross_the_bridge() -> None:
    atom = constants.ExponentialAtom(Rational(1, 2))
    # the atoms of an earlier pass are kept where they are basis elements
    assert rc.logic_call('risch_forms', [Symbol('constant_relations'), Tuple(atom + E), Tuple(), Tuple()]) == \
        Tuple(Tuple(E, atom**2))
    assert rc.logic_call('risch_forms', [Symbol('constant_value'), atom**2 + x]) == E + x
    # an atom made in Rust
    rule = rc.logic_call('risch_forms', [Symbol('constant_relations'), Tuple(E + exp(Rational(3, 2))), Tuple(),
                                         Tuple()])
    made = [s for s in rule.free_symbols if isinstance(s, constants.ExponentialAtom)]
    assert len(made) == 1 and made[0].exponent == Rational(1, 2)


def test_hidden_relations_in_field() -> None:
    tower = _over(t)
    f = sqrt(2)*t/(t - h) - sqrt(2)*t/(t + h)
    w = 2*sqrt(2)*h*t/(t**2 - E)

    def space(DE: DifferentialExtension) -> Basic:
        found: Optional[logderivative.QAffine] = logderivative.log_derivative_space(_R(f), [_R(w)], DE)
        if found is None:
            return NONE
        return Tuple(Tuple(*[_q(c) for c in found.point]),
                     Tuple(*[Tuple(*[_q(c) for c in v]) for v in found.basis]))
    assert _check(tower, 'log_derivative_space', [f, Tuple(w)], space) == '((1,), ())'

    def normal(DE: DifferentialExtension) -> Basic:
        nf, ws, copy = logderivative.normal_tower(_R(h), [_R(t**2 - E)], DE)
        return Tuple(nf.as_expr(), _field(ws), _polys(copy.D))
    _check(tower, 'normal_tower', [h, Tuple(t**2 - E)], normal)


def test_half_of_an_arctangent() -> None:
    # (x/(1 + sqrt(1 + x**2)): integrated on the curve of the radical)
    assert not _integrate(tan(atan(x)/2)).endswith('Error')
