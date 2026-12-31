"""The Risch algorithm of the integration round of 2026-12-29 (tasks R1 and R2)
in the Rust port against the Python, on the inputs of its regression tests
(``integrals/risch/tests/test_round29_R1.py``, ``test_round29_R2.py`` and the
changed cases of ``test_prde.py`` and ``test_risch_task1.py`` to
``test_risch_task5.py``): the monomials of the other kinds, the constants, the
towers with monomials which are not labeled, and the tangents through the
exponentials of the tower."""
from __future__ import annotations

import re
from typing import Any, Callable, Optional, Sequence, Union

import pytest

from sympy_extras.core import E, EulerGamma, Expr, I, Integer, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import Lambda
from sympy_extras.core.logic import false, true
from sympy_extras.functions import acos, airyai, airyaiprime, asin, atan, exp, log, tan, tanh
from sympy_extras.integrals.risch import (cancellation, constants, logderivative, nonlinear, parametric, prde, ratsols,
                                          rde, risch, specials)
from sympy_extras.integrals.risch.polymatrix import FieldMatrix
from sympy_extras.integrals.risch.risch import DifferentialExtension, Extension, risch_integrate
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y, a, b, t, u, t1, t2, t3 = (Symbol(name) for name in 'x y a b t u t1 t2 t3'.split())
NONE = Symbol('NONE')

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
        # (a ValueError with this message in the Rust)
        if type(error).__name__ == 'NonElementaryIntegralException' or str(error).startswith('NonElementaryIntegral'):
            return 'NonElementary'
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+)(_[a-z]+)?_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _e(e: Like) -> Expr:
    return Integer(e) if isinstance(e, int) else e


def _tuple(values: Sequence[Like]) -> Tuple:
    return Tuple(*[_e(v) for v in values])


def _polys(values: Sequence[TowerPoly]) -> Tuple:
    return Tuple(*[v.as_expr() for v in values])


def _field(values: Sequence[RationalFunction]) -> Tuple:
    return Tuple(*[v.as_expr() for v in values])


def _truth(value: bool) -> Basic:
    return true if value else false


def _parametric(found: tuple[list[TowerPoly], FieldMatrix]) -> Tuple:
    rows, cols = found[1].shape
    entries = Tuple(*[e.as_expr() for e in found[1].flat()])
    return Tuple(_polys(found[0]), Tuple(Integer(rows), Integer(cols), entries))


def _R(e: Like) -> RationalFunction:
    return RationalFunction.from_expr(_e(e))


class Tower:
    """A tower over ``QQ(x)`` given by its derivations; ``None`` for a type or
    an argument which is not given."""

    def __init__(self, D: Sequence[tuple[Symbol, Like]] = (), exts: Sequence[Optional[Extension]] = (),
                 extargs: Sequence[Optional[Expr]] = (), functions: Sequence[Expr] = ()) -> None:
        self.gens: list[Symbol] = [x] + [g for g, _ in D]
        self.derivations: list[Expr] = [Integer(1)] + [_e(d) for _, d in D]
        self.exts = list(exts)
        self.extargs = list(extargs)
        self.functions = list(functions)

    @property
    def t(self) -> Symbol:
        return self.gens[-1]

    def python(self) -> DifferentialExtension:
        D = [TowerPoly.from_expr(d, g) for d, g in zip(self.derivations, self.gens)]
        return DifferentialExtension.manual(D, exts=self.exts or None, extargs=self.extargs or None,
                                            Tfuncs=[Lambda(x, f) for f in self.functions] or None)

    def rust(self) -> Tuple:
        exts = [NONE if e is None else Symbol(e) for e in self.exts]
        extargs = [NONE if e is None else e for e in self.extargs]
        return Tuple(Tuple(*self.gens), Tuple(*self.derivations), Tuple(*exts), Tuple(*extargs),
                     Tuple(*self.functions))

    def poly(self, e: Like) -> TowerPoly:
        return TowerPoly.from_element_strict(_R(e), self.t)

    def fraction(self, e: Like) -> tuple[TowerPoly, TowerPoly]:
        return risch.frac_in(_R(e), self.t, cancel=True)


BASE = Tower()


def _over(Dt: Like) -> Tower:
    """``Q(x, t)`` with ``Dt``."""
    return Tower([(t, Dt)])


def _check(tower: Tower, name: str, args: Sequence[Basic], python: Callable[[DifferentialExtension], Basic]) -> str:
    return _agree(lambda: rc.logic_call('risch_tower', [Symbol(name), tower.rust(), *args]),
                  lambda: python(tower.python()))


def _form(name: str, args: Sequence[Basic], python: Callable[[], Basic]) -> str:
    return _agree(lambda: rc.logic_call('risch_forms', [Symbol(name), *args]), python)


# ---------------------------------------------------------------------------
# the special polynomials of the nonlinear monomials

def _primes_and_others(found: Optional[tuple[list[specials.SpecialPrime], list[TowerPoly]]]) -> Basic:
    if found is None:
        return NONE
    return Tuple(_polys([prime.p for prime in found[0]]), _polys(found[1]))


NONLINEAR: list[Expr] = [
    t**2 + x, x - t**2, t**2 + 1/x, t**2 - x**2, t**2 + 2/x**2, 1 - t**2, x**2 + 1 - t**2, t**2 - 2,
    2*x*(t**3 - 2)*(t - 1), (t - 1)*(t - 2)*(t + 3), t**3 - 2*t, (t**3 - t)/x, t**3 - 2, t**3 + x,
    t**2 - a**2, t**2 - a, (t - a)*(t - b)*(t + 1), t**3 - a, x*(t**2 - a)]


@pytest.mark.parametrize('Dt', NONLINEAR, ids=str)
def test_special_polynomials(Dt: Expr) -> None:
    tower = _over(Dt)
    _check(tower, 'constant_coefficient_specials', [],
           lambda DE: _primes_and_others(specials.constant_coefficient_specials(DE)))
    _check(tower, 'degree_one_special_primes', [Tuple()],
           lambda DE: _polys([p.p for p in specials.degree_one_special_primes(DE)]))
    _check(tower, 'special_primes_and_others', [Tuple()],
           lambda DE: _primes_and_others(specials.special_primes_and_others(DE)))


def test_kovacic_conditions() -> None:
    for Dt in (t**2 + x, x - t**2, t**2 + 1/x, x*t**2 + t + 1):
        _check(_over(Dt), 'riccati_normal_form', [], lambda DE: specials.riccati_normal_form(DE).as_expr())
    expected: list[tuple[Expr, str]] = [(-x, 'True'), (x, 'True'), (-1/x, 'True'), (x**2 + 1, 'False'),
                                        (x**2, 'False'), (-2/x**2, 'False')]
    for r, excluded in expected:
        assert _form('kovacic_excludes_degree_two', [r, x],
                     lambda: _truth(specials.kovacic_excludes_degree_two(_R(r), x))) == excluded


def test_special_denominators() -> None:
    for Dt in (t**2 + x, x - t**2, t**2 + 1/x, t**3 + x, t**3 - 2):
        tower = _over(Dt)
        one, middle = tower.poly(1), tower.poly(t)
        _check(tower, 'special_denom', _tuple([1, t, 1, 1, 1]).args,
               lambda DE: _polys(rde.special_denom(one, middle, one, one, one, DE)))
    for Dt, f in ((t**3 - 2, 3*t**2), (t**3 - 2, 6*t**2), (t**3 - 2, 3*t**2 + x), (t**2 - a, 2*t)):
        tower = _over(Dt)

        def order(DE: DifferentialExtension) -> Basic:
            found = specials.other_cancellation_order(tower.poly(f), tower.poly(Dt), DE)
            return NONE if found is None else Integer(found)
        _check(tower, 'other_cancellation_order', [f, Dt], order)


# ---------------------------------------------------------------------------
# rational solutions of linear differential equations

def test_rational_solutions() -> None:
    cases: list[tuple[list[Like], list[Like]]] = [
        ([x, 0, -1], [x]), ([2*x, x**2 + 1], []), ([2, 4*x, x**2], [x, 1]), ([0, 1], [1/x]), ([0, 1], [x, 1/x**2])]
    for ops, rhs in cases:
        def python() -> Basic:
            found = ratsols.rational_solutions([([_R(v) for v in ops], [_R(v) for v in rhs])], len(rhs), x)
            return Tuple(*[Tuple(_field(c), s.as_expr()) for c, s in found])
        _form('rational_solutions', [Tuple(Tuple(_tuple(ops), _tuple(rhs))), Integer(len(rhs)), x], python)
    _form('apply_operator', [_tuple([2, 4*x, x**2]), x**3 + 1/x, x],
          lambda: ratsols.apply_operator([_R(2), _R(4*x), _R(x**2)], _R(x**3 + 1/x), x).as_expr())


# ---------------------------------------------------------------------------
# the cancellation cases

def _polynomial_equation(tower: Tower, coefficient: Like, solution: Like, n: int, others: Sequence[Like] = ()) -> None:
    """``Dq + b*q == c`` built from its solution, by ``solve_poly_rde`` and by
    ``param_poly_rischDE`` with other right hand sides."""
    DE = tower.python()
    p, q = tower.poly(coefficient), tower.poly(solution)
    c = risch.derivation(q, DE) + p*q
    _check(tower, 'solve_poly_rde', [p.as_expr(), c.as_expr(), Integer(n)],
           lambda DE: rde.solve_poly_rde(p, c, n, DE).as_expr())
    Q = [c] + [tower.poly(e) for e in others]
    _check(tower, 'param_poly_risch_de', [Integer(1), p.as_expr(), _polys(Q), Integer(n)],
           lambda DE: _parametric(prde.param_poly_rischDE(tower.poly(1), p, list(Q), n, DE)))


def test_cancellation_by_linear_ode() -> None:
    airy = _over(x - t**2)
    assert _check(airy, 'solve_poly_rde', [t, x, Integer(1)],
                  lambda DE: rde.solve_poly_rde(airy.poly(t), airy.poly(x), 1, DE).as_expr()) == 't'
    riccati = _over(t**2 + x)
    assert _check(riccati, 'solve_poly_rde', [x - t, t, Integer(1)], lambda DE: rde.solve_poly_rde(
        riccati.poly(x - t), riccati.poly(t), 1, DE).as_expr()) == 'NonElementary'
    cubic = _over(t**3 - 2)
    solutions: list[tuple[int, Expr]] = [(1, t*x + 1), (2, t**2*x + 1), (3, t**3 + t*x)]
    for n, q in solutions:
        _polynomial_equation(cubic, -3*n*t**2 + 1, q, n)
    for Dt in (x - t**2, t**3 + x):
        tower = _over(Dt)
        degree = tower.poly(Dt).degree()
        lam = tower.poly(Dt).LC().as_expr()
        _polynomial_equation(tower, -2*lam*t**(degree - 1) + 1, t**2 + x*t, 2, [t, x**2*t])
    for Dt in (t**2 + x, t**3 - 2):
        tower = _over(Dt)
        _polynomial_equation(tower, -2*t**(tower.poly(Dt).degree() - 1), t**2, 2)
    _polynomial_equation(_over(t**2 - a), -2*t + x, t**2 + x*t + a, 2)
    # over Q(x, exp(x)): refused
    _polynomial_equation(Tower([(u, u), (t, t**2 + u)]), -2*t, t**2 + u*t, 2)


def test_cancellation_functions() -> None:
    for Dt in (x - t**2, t**2 + x, t**3 - 2, 1 - t**2):
        tower = _over(Dt)
        degree = tower.poly(Dt).degree()
        p = tower.poly(-2*tower.poly(Dt).LC().as_expr()*t**(degree - 1) + 1)
        q = tower.poly(t**2 + x*t)
        c = risch.derivation(q, tower.python()) + p*q
        Q = [c, tower.poly(t)]
        functions = [('prde_cancel_nonlinear', cancellation.prde_cancel_nonlinear)]
        for name, function in functions:
            _check(tower, name, [p.as_expr(), _polys(Q), Integer(2)],
                   lambda DE: _parametric(function(p, list(Q), 2, DE)))
        _check(tower, 'prde_cancel_ode', [p.as_expr(), _polys(Q), Integer(2)],
               lambda DE: _parametric(cancellation.prde_cancel_ode(p, list(Q), 2, DE)))
        _check(tower, 'cancel_nonlinear', [p.as_expr(), c.as_expr(), Integer(2)],
               lambda DE: cancellation.cancel_nonlinear(p, c, 2, DE).as_expr())


def test_projection_at_a_nonconstant_special_point() -> None:
    tower = _over(-t**2 + x**2 + 1)
    p, q = tower.poly(2*t), tower.poly(t**2 + x*t)
    c = risch.derivation(q, tower.python()) + p*q
    _check(tower, 'prde_cancel_special', [2*t, _polys([c]), Integer(2), x],
           lambda DE: _parametric(cancellation.prde_cancel_special(p, [c], 2, DE, _R(x))))


def test_degree_zero_in_the_field_below() -> None:
    cases: list[tuple[Expr, Like, str]] = [(t**3 - 2, 1, 'x'), (t**2 + 1, x, 'x**2/2'),
                                           (t**2 + 1, 1/x, 'NonElementary')]
    for Dt, c, expected in cases:
        tower = _over(Dt)
        assert _check(tower, 'solve_poly_rde', _tuple([0, c, 0]).args, lambda DE: rde.solve_poly_rde(
            tower.poly(0), tower.poly(c), 0, DE).as_expr()) == expected


def test_risch_equations_with_higher_special_denominators() -> None:
    cases: list[tuple[Expr, Expr, Expr]] = [
        (t**3 - 2, 3*t**2, (x + t)/(t**3 - 2)), (t**3 - 2, 6*t**2, x/(t**3 - 2)**2),
        (t**3 - 2, 3*t**2 + x, (t + 1)/(t**3 - 2)), (x*(t**3 - 2), 3*x*t**2 + 1/x, 1/(t**3 - 2)),
        (t**2 - a, 2*t, x/(t**2 - a))]
    for Dt, f, q in cases:
        tower = _over(Dt)
        g = risch.derivation_element(_R(q), tower.python()) + _R(f)*_R(q)
        fa, fd = tower.fraction(f)
        ga, gd = risch.frac_in(g, t, cancel=True)
        text = _check(tower, 'risch_de', _polys([fa, fd, ga, gd]).args,
                      lambda DE: _polys(rde.rischDE(fa, fd, ga, gd, DE)))
        assert text.startswith('(')


# ---------------------------------------------------------------------------
# the integration over the other monomials

def _separate(tower: Tower, f: Like, name: str = 'integrate_separate') -> str:
    fa, fd = tower.fraction(f)

    def python(DE: DifferentialExtension) -> Basic:
        DE.fa, DE.fd = fa, fd
        integrand = (fa.as_element()/fd.as_element()).as_expr()
        if name == 'integrate_unlabeled':
            return Tuple(*parametric.integrate_unlabeled(integrand, DE))
        return Tuple(*risch.risch_integrate_separate(integrand, x, DE))
    return _check(tower, name, _polys([fa, fd]).args, python)


ELEMENTARY: list[tuple[Expr, Expr]] = [
    (1 - t**2, t), (1 - t**2, 1/(t - 1)), (1 - t**2, 1/(t - 1)**2), (1 - t**2, t**3 + t),
    (t**2 - 2, t), (-t**2 + x**2 + 1, t), (-t**2 + x**2 + 1, (t + x)/(t - x) + t), (t**2 + 1/x, t**2 + 1/x),
    (t**2, t), (t**3 - 2, t), (t**3 - 2, 3*t**2*(t**3 - 2) + x), (t**3 - 2, t**2 + 2*t + 1/x),
    (t**3 - 2, 1/(t**3 - 2)), (t**3 - 2, x/(t**3 - 2)), (t**2 - a, 1/(t**2 - a)), (t**2 - a, x/(t**2 - a)),
    (t**3 - 2, x/(t**3 - 2)**2 + (t**2 - 2*x)/(t**3 - 2)), (t**2 - a, t), (t**2 - a, t**3), (t**2 - a, 1/(t - 1)),
    (t**2 - a**2, 1/(t - a)**2), (t**2 - a**2, t), ((t - a)*(t - b)*(t + 1), t), (t**3 - a, t),
    (t + x, t), (t + x, 1/(t + x + 1)), (t + x, t**2 + x*t), (t + x, t + 1/(t + x + 1)**2), (t/x + 1, t),
    (t/x + 1, t**2), (t + 1/x, t)]

NOT_ELEMENTARY: list[tuple[Expr, Expr]] = [
    (-t**2 + x**2 + 1, 1/(t - x)**2), (x - t**2, x*t + 1), (x - t**2, x - t**2 + 2*t), (x - t**2, 1/(t + x)),
    (2*x*(t - 1)*(t**3 - 2), 1/(t - 1)), (t + 1/x, t**2), (t**3 - 2, x*t), (t**3 - 2, 1/(x*(t**3 - 2))),
    (x*(t**3 - 2), 1/(t**3 - 2)), (x*(t**2 - a), t), (t + x, 1/(x*(t + x + 1))), (t + 1/x, x*t + 1/(t + 1))]


@pytest.mark.parametrize('Dt, f', ELEMENTARY, ids=str)
def test_elementary_over_other_monomials(Dt: Expr, f: Expr) -> None:
    text = _separate(_over(Dt), f)
    assert text.startswith('(') and 'Integral' not in text


@pytest.mark.parametrize('Dt, f', NOT_ELEMENTARY, ids=str)
def test_not_elementary_over_other_monomials(Dt: Expr, f: Expr) -> None:
    assert 'Integral' in _separate(_over(Dt), f)


def test_unknown_special_polynomials_are_refused() -> None:
    # (t**3 + x, the example before round 30, is decided: algebraic_solutions.py;
    # t**3 + x*t + 1 since round 32: specials.no_algebraic_solution_orbits)
    assert _separate(_over(t**3 + 1/x), t) == 'NotImplementedError'


def test_integrate_other_monomial() -> None:
    cases: list[tuple[Expr, Expr]] = [(x - t**2, x - t**2 + 2*t), (1 - t**2, t), (t + x, t**2), (t**3 - 2, t)]
    for Dt, f in cases:
        tower = _over(Dt)

        def python(DE: DifferentialExtension) -> Basic:
            answer, rest, elementary = nonlinear.integrate_other_monomial(tower.poly(f), tower.poly(1), DE)
            return Tuple(answer, rest, _truth(elementary))
        _check(tower, 'integrate_other_monomial', [f, Integer(1)], python)


def test_integrate_airy_and_exponentials() -> None:
    airy = Tower([(t, x - t**2), (u, t*u)], functions=[airyaiprime(x)/airyai(x), airyai(x)])
    for f in (x*u, t*u, x**2*u):
        assert 'Integral' not in _separate(airy, f)
    assert 'Integral' in _separate(airy, u)
    assert 'Integral' not in _separate(Tower([(t, 1 - t**2)], functions=[tanh(x)]), t)
    for Dt in (t**3 - 2, t**2 - a):
        tower = Tower([(t, Dt), (u, u)])
        for g in ((x + t)/Dt, x/Dt**2, t/Dt + x):
            total = _R(g) + risch.derivation_element(_R(g), _over(Dt).python())
            text = _separate(tower, (total*_R(u)).as_expr())
            assert text.startswith('(') and 'Integral' not in text


def test_recognize_derivative() -> None:
    cases: list[tuple[Like, Like, Like, str]] = [
        (1 - t**2, 1, (t - 1)**2, 'True'), (1 - t**2, 1, x*(t - 1), 'False'),
        (t**3 - 2, -2*t**3 - 3*x*t**2 - 1, t**3 - 2, 'True'), (t**3 - 2, 1, x*(t**3 - 2), 'False'),
        (t + 1, 1, (t + 1)**2, 'True'), (t + 1, 1, x*(t + 1), 'False'), (t**3 + x, 1, t, 'False')]
    for Dt, p, q, expected in cases:
        tower = _over(Dt)
        assert _check(tower, 'recognize_derivative', [_e(p), _e(q)], lambda DE: _truth(
            risch.recognize_derivative(tower.poly(p), tower.poly(q), DE))) == expected, (Dt, p, q)


# ---------------------------------------------------------------------------
# the constants

def test_normalize_constants() -> None:
    half = Rational(1, 2)
    cases: list[tuple[list[Like], list[Expr]]] = [
        ([log(4), log(6)], []), ([log(Rational(9, 4))], []), ([E, exp(half)], []), ([exp(sqrt(2) + 1), E], []),
        ([exp(2*y + 1), exp(y)], []), ([log(4)*t + x, log(2)], [x, t]), ([exp(Rational(3, 2)), exp(half)], [x])]
    for values, tower in cases:
        _form('normalize_constants', [_tuple(values), Tuple(*tower)],
              lambda: _field(constants.normalize_constants([_R(v) for v in values], tower)))


Monomial = list[tuple[Expr, int]]


def test_independence_theorems() -> None:
    one: Monomial = []
    L2: Monomial = [(log(2), 1)]
    L3: Monomial = [(log(3), 1)]
    PI: Monomial = [(pi, 1)]
    EE: Monomial = [(E, 1)]
    ES: Monomial = [(exp(sqrt(2)), 1)]
    cases: list[tuple[list[Monomial], bool]] = [
        ([one, L2, L3, PI], False), ([PI + L2, PI + L3, PI], False), ([one, L2, [(log(2), 2)]], False),
        ([L2, [(pi, 2)]], False), ([one, EE, ES, EE + ES], False), ([L2 + EE, L2 + ES], False), ([one, EE, PI], False),
        ([one, [(2**sqrt(2), 1)]], False), ([one, [(exp(pi), 1)]], False), ([one, [(exp(I*pi/3), 1)]], True),
        ([one, [(EulerGamma, 1)]], True)]
    for monomials, obstacle in cases:
        given = Tuple(*[Tuple(*[Tuple(g, Integer(k)) for g, k in m]) for m in monomials])
        assert _form('independence_obstacle', [given], lambda: _truth(
            constants.independence_obstacle([frozenset(m) for m in monomials]) is not None)) == str(obstacle)
    functions: list[tuple[list[Expr], bool]] = [([exp(y), log(y)], False), ([log(y), log(2*y)], True)]
    for gens, obstacle in functions:
        assert _form('generic_obstacle', [Tuple(*gens)],
                     lambda: _truth(constants.generic_obstacle(gens) is not None)) == str(obstacle)


def _rationals(values: Sequence[Any]) -> Tuple:
    return Tuple(*[Rational(q.numerator, q.denominator) for q in values])


def _any_order(equations: Basic) -> Basic:
    return Tuple(*sorted(equations.args, key=str))


def test_rational_equations() -> None:
    # a set of equations: Python lists them in the order of a dict of the terms of
    # a polynomial, Rust in the order of its sorted terms
    cases: list[tuple[list[Like], Like]] = [
        ([log(2)], log(3)), ([log(2)], log(8)), ([1], log(2)/(log(2) + I*pi)), ([pi, E], pi + 1), ([EulerGamma], 1)]
    for row, rhs in cases:
        def python() -> Basic:
            found = constants.rational_equations([_R(v) for v in row], _R(rhs))
            return _any_order(Tuple(*[Tuple(_rationals(v), _rationals([q])[0]) for v, q in found]))

        def rust() -> Basic:
            return _any_order(rc.logic_call('risch_forms', [Symbol('rational_equations'), _tuple(row), _e(rhs)]))
        _agree(rust, python)


def test_rational_constant_solutions() -> None:
    cases: list[tuple[list[Like], Like]] = [
        ([x*log(2), x*log(3)], x*log(12)), ([exp(Rational(1, 2))], E), ([log(2), log(3)], log(6)), ([pi, E], pi + 1)]
    for row, rhs in cases:
        def python(DE: DifferentialExtension) -> Basic:
            found = logderivative.rational_constant_solutions([[_R(v) for v in row]], [_R(rhs)], len(row), DE)
            if found is None:
                return NONE
            return Tuple(_rationals(found.point), Tuple(*[_rationals(v) for v in found.basis]))
        _check(BASE, 'rational_constant_solutions', [Tuple(_tuple(row)), _tuple([rhs]), Integer(len(row))], python)


def test_field_factors_over_qq() -> None:
    for e in (2*x**2 - 2, x**2 + pi**2):
        def python() -> Basic:
            c, found = logderivative.field_factors(e)
            return Tuple(_e(c), Tuple(*[Tuple(q, k) for q, k in found]))
        _form('field_factors', [e], python)


# ---------------------------------------------------------------------------
# the structure theorems

Structure = Callable[[TowerPoly, TowerPoly, DifferentialExtension], Optional[Sequence[Any]]]
STRUCTURE: dict[str, Structure] = {
    'is_deriv_k': prde.is_deriv_k, 'is_deriv_k_atan': prde.is_deriv_k_atan,
    'is_log_deriv_k_t_radical': prde.is_log_deriv_k_t_radical,
    'is_log_deriv_k_t_radical_tan': prde.is_log_deriv_k_t_radical_tan}


def _structure(tower: Tower, name: str, p: Like, q: Like = 1) -> str:
    def python(DE: DifferentialExtension) -> Basic:
        found = STRUCTURE[name](tower.poly(p), tower.poly(q), DE)
        if found is None:
            return NONE
        return Tuple(Tuple(*[_tuple(pair) for pair in found[0]]), *[_e(v) for v in found[1:]])
    return _check(tower, name, [_e(p), _e(q)], python)


def test_structure_theorems_with_dependent_constants() -> None:
    tower = Tower([(t, log(2)*t)], ['exp'], [x*log(2)])
    for e in (x*log(4), x*log(6), x*log(Rational(1, 8)) + 3):
        _structure(tower, 'is_log_deriv_k_t_radical', e)
    _structure(Tower([(t, 1/x)], ['log'], [x]), 'is_deriv_k', x**2)


def test_structure_theorems_unlabeled() -> None:
    erf_tower = Tower([(t1, -2*x*t1), (t2, t1), (t3, t3)], ['exp', None, 'exp'], [-x**2, None, x])
    exponential = Tower([(t1, 2*x*t1), (t2, t1*t2)], ['exp', None], [x**2, None])
    no_arguments = Tower([(t1, 1/x), (t2, t2)], ['log', 'exp'])
    square = Tower([(t1, 2/x)])
    arctangent = Tower([(t1, 1/(x**2 + 1))])
    partial = Tower([(t1, 1/x), (t2, t2)], ['log'], [x])
    partial_atan = Tower([(t1, 1/x), (t2, 1/(x**2 + 1))], ['log'], [x])
    imaginary = Tower([(t1, I*t1)], ['exp'], [I*x])
    cases: list[tuple[Tower, str, Like, Like]] = [
        (erf_tower, 'is_deriv_k', t1*t3, 1), (erf_tower, 'is_deriv_k', t2, 1),
        (erf_tower, 'is_log_deriv_k_t_radical', t2, 1), (erf_tower, 'is_log_deriv_k_t_radical', x**2 + x, 1),
        (exponential, 'is_deriv_k', t2, 1), (exponential, 'is_log_deriv_k_t_radical', x**2, 1),
        (no_arguments, 'is_deriv_k', x**2*t2**3, 1), (no_arguments, 'is_log_deriv_k_t_radical', x + 2*t1, 1),
        (square, 'is_deriv_k', x, 1), (square, 'is_log_deriv_k_t_radical', t1, 4),
        (imaginary, 'is_log_deriv_k_t_radical_tan', x, 1)]
    for name in STRUCTURE:
        cases += [(partial, name, t2, 1), (partial_atan, name, t2, 1), (arctangent, name, t1, 1)]
    for tower, name, p, q in cases:
        _structure(tower, name, p, q)


def test_tangents_through_exponentials() -> None:
    imaginary = Tower([(t1, I*t1)], ['exp'], [I*x])
    real = Tower([(t1, t1)], ['exp'], [x])
    tangent = Tower([(t1, 1 + t1**2)], ['tan'], [x])
    cases: list[tuple[Tower, Like]] = [(imaginary, x), (real, -I*x/2), (tangent, 3*x), (tangent, x/2), (tangent, x**2)]
    for tower, e in cases:
        def terms(DE: DifferentialExtension) -> Basic:
            found = prde.tangent_terms(tower.poly(e), tower.poly(1), DE)
            if found is None:
                return NONE
            return Tuple(Tuple(*[Tuple(value, _rationals([r])[0]) for value, r in found[0]]), _e(found[1]))
        _check(tower, 'tangent_terms', [_e(e), Integer(1)], terms)
    for f in (I*x, 2*I*x, I*x/3):
        _check(tangent, 'exp_radical_tangents', [f, Integer(1)], lambda DE: Tuple(*[
            _tuple(pair) for pair in prde.exp_radical_tangents(tangent.poly(f), tangent.poly(1), DE)]))


# ---------------------------------------------------------------------------
# the towers with monomials which are not labeled

ERF = Tower([(t1, -2*x*t1), (t2, t1)], ['exp', None], [-x**2, None])
EI = Tower([(t1, t1), (t2, t1/x)], ['exp', None], [x, None])
LI = Tower([(t1, 1/x), (t2, 1/t1)], ['log', None], [x, None])
SI = Tower([(t1, (1 + t1**2)/2), (t2, 2*t1/(x*(1 + t1**2)))], ['tan', None], [x/2, None])
TAN = Tower([(t1, t1), (t2, t1/x*(1 + t2**2))], ['exp', None], [x, None])
EXP = Tower([(t1, 2*x*t1), (t2, t1*t2)], ['exp', None], [x**2, None])


def test_elementary_space() -> None:
    gauss = Tower([(t, -2*x*t)], ['exp'], [-x**2])
    logarithm = Tower([(t, 1/x)], ['log'], [x])
    tangent = Tower([(t, 1 + t**2)], ['tan'], [x])
    cases: list[tuple[Tower, Expr, list[Like]]] = [
        (gauss, x**2*t, [t]), (gauss, t/x, [t]), (gauss, x*t, [2*x*t]), (gauss, x**2*t + t/x, [t, t/x]),
        (logarithm, 1/t, [1]), (logarithm, t/x**2, [1/x**2]), (logarithm, 1/t + 1/(x*t), [1/t, 1/t**2]),
        (tangent, x*t, [t, x*t]), (tangent, x/(t**2 + 1), [1/(t**2 + 1)]), (tangent, x*t, [t]),
        (tangent, I*t, [t]), (_over(t**2 + x), t, [1]), (ERF, x*t2, [t1])]
    for tower, f, G in cases:
        def python(DE: DifferentialExtension) -> Basic:
            found = parametric.elementary_space(_R(f), [_R(g) for g in G], DE)
            return NONE if found is None else Tuple(_field(found.point), Tuple(*[_field(v) for v in found.basis]))
        _check(tower, 'elementary_space', [f, _tuple(G)], python)
    for tower in (ERF, gauss, _over(t)):
        _check(tower, 'has_unlabeled_monomials', [], lambda DE: _truth(parametric.has_unlabeled_monomials(DE)))


UNLABELED: list[tuple[Tower, Expr, bool]] = [
    (ERF, x*t2, True), (ERF, x**2*t1, True), (ERF, t1, True), (ERF, x**3*t2, True), (ERF, t2, True),
    (ERF, t1*t2, True), (ERF, t1/x, False), (ERF, t2/x**2, False), (ERF, t2**2, False),
    (EI, t1/x, True), (EI, t1/x**2, True), (EI, t2, True), (EI, t1**2/x, False),
    (LI, 1/t1, True), (LI, 1/t1**2, True), (LI, t2/x, True), (LI, t2, False),
    (SI, 2*t1/(x*(1 + t1**2)), True), (SI, t2, True), (SI, t2*x, True),
    (SI, 2*t1/(x*(1 + t1**2)) + (1 - t1**2)/(1 + t1**2), True), (SI, 2*t1/(x**2*(1 + t1**2)), False),
    (SI, (1 - t1**2)/(x*(1 + t1**2)), False), (TAN, t1/x, True), (TAN, t1/x*t2**2, True),
    (EXP, t1 + 1, True), (EXP, t1*t2, True), (EXP, x*t1**2, True), (EXP, t1/x, False)]


@pytest.mark.parametrize('k', range(len(UNLABELED)))
def test_unlabeled_monomials(k: int) -> None:
    tower, f, elementary = UNLABELED[k]
    text = _separate(tower, f, 'integrate_unlabeled')
    assert text.startswith('(') and ('Integral' not in text) == elementary
    assert _separate(tower, f) == text


# ---------------------------------------------------------------------------
# risch_integrate

CONSTANTS: list[Expr] = [
    2**x + 3**x, exp(x*log(2))/(exp(x*log(2)) + exp(x*log(3))), exp(x*log(2)) + exp(I*pi*x),
    exp(pi*x) + exp(x*log(2)), exp(x/log(2)) + exp(x/log(3)), exp(E*x) + exp(exp(Rational(1, 2))*x),
    exp(2**sqrt(2)*x) + exp(x), exp(x*exp(y)) + exp(x),
    # by Schanuel's conjecture, and refused
    exp(pi*x) + exp(E*x), exp(EulerGamma*x) + exp(x), asin(x**2)*acos(x**2), tan(atan(x)/2)]


@pytest.mark.parametrize('f', CONSTANTS, ids=str)
def test_risch_integrate_with_constants(f: Expr) -> None:
    _agree(lambda: rc.logic_call('risch_integrate', [f, x]), lambda: risch_integrate(f, x))


@pytest.mark.parametrize('f', [tan(x)*exp(I*x), exp(I*x)*tan(x)**2, tan(x) + exp(I*x), tan(x)*exp(I*x/2),
                               tan(2*x)*exp(I*x), tan(x)*exp(2*I*x), tan(x/2) + exp(I*x)], ids=str)
def test_risch_integrate_tangents_and_exponentials(f: Expr) -> None:
    for first in ('log', 'exp'):
        options = [Symbol(first), false, Symbol('piecewise')]
        text = _agree(lambda: rc.logic_call('risch_integrate', [f, x, *options]),
                      lambda: risch_integrate(f, x, rewrite_complex=False, handle_first=first))
        assert first == 'log' or 'Integral' not in text
