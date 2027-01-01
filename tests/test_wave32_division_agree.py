"""The noon round (task PM, division of polynomials with parameters) in the
Rust port: the Python regression tests, which check the answers by the
identities and against SymPy, run with the functions of the port in the place
of the Python ones, and the answers of the two compared on the same inputs
(the methods of ``Poly``, whose objects stay on their side of the bridge, as
strings)."""
from __future__ import annotations

from fractions import Fraction
import random
from typing import Callable, Final, Iterator, Optional, Sequence, Union

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, false, pi, sqrt, sympify, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike
from sympy_extras.core.logic import Boolean
from sympy_extras.polys import polyerrors
from sympy_extras.polys import polytools as pt
from sympy_extras.polys.polytools import Poly, PolyLike
from sympy_extras.polys.tests import test_noon_PM as noon

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x, y, a, b = Symbol('x'), Symbol('y'), Symbol('a'), Symbol('b')
R = Rational

Pair = tuple[Expr, Expr]
Reduction = tuple[list[Expr], Expr]


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python ones

def _call(op: str, *args: Basic) -> Basic:
    """The answer of the port, its exceptions of ``polyerrors`` raised as the
    Python classes of the same names."""
    try:
        found = rc.logic_call('division', [Symbol(op), *args])
    except Exception as e:
        kind = vars(polyerrors).get(type(e).__name__)
        if isinstance(kind, type) and issubclass(kind, polyerrors.BasePolynomialError):
            raise kind(str(e)) from e
        raise
    assert isinstance(found, Basic)
    return found


def _expr(e: Basic) -> Expr:
    assert isinstance(e, Expr)
    return e


def _condition(e: Basic) -> Boolean:
    assert isinstance(e, Boolean)
    return e


def _name(text: Optional[str]) -> Symbol:
    return NONE if text is None else Symbol(text)


def _flag(value: Optional[bool]) -> Basic:
    return NONE if value is None else true if value else false


def _given(f: PolyLike) -> Basic:
    if isinstance(f, Poly):
        # (the domain ZZ[pi] is not read by its name, in the Python either: only the one which the expression has)
        domain = NONE if Poly(f.as_expr(), *f.gens).domain == f.domain else Symbol(f.domain)
        return Tuple(f.as_expr(), Tuple(*f.gens), true if f.is_algebraic else domain)
    return sympify(f)


def _gens(gens: Sequence[ExprLike]) -> Tuple:
    return Tuple(*(sympify(g) for g in gens))


def _pair(found: Basic) -> Pair:
    return _expr(found.args[0]), _expr(found.args[1])


def _reduction(found: Basic) -> Reduction:
    return [_expr(q) for q in found.args[0].args], _expr(found.args[1])


def _div(f: PolyLike, g: PolyLike, *gens: ExprLike, domain: Optional[str] = None, auto: Optional[bool] = None,
         cases: bool = False) -> Union[Pair, list[tuple[Boolean, Pair]]]:
    found = _call('div_cases' if cases else 'div', _given(f), _given(g), _gens(gens), _name(domain), _flag(auto))
    if cases:
        return [(_condition(case.args[0]), _pair(case.args[1])) for case in found.args]
    return _pair(found)


def _division_cases(f: PolyLike, g: PolyLike, *gens: ExprLike) -> Union[Pair, list[tuple[Boolean, Pair]]]:
    return _div(f, g, *gens, cases=True)


def _quo(f: PolyLike, g: PolyLike, *gens: ExprLike) -> Expr:
    return _expr(_call('quo', _given(f), _given(g), _gens(gens), NONE, NONE))


def _rem(f: PolyLike, g: PolyLike, *gens: ExprLike) -> Expr:
    return _expr(_call('rem', _given(f), _given(g), _gens(gens), NONE, NONE))


def _exquo(f: PolyLike, g: PolyLike, *gens: ExprLike) -> Expr:
    return _expr(_call('exquo', _given(f), _given(g), _gens(gens), NONE))


def _pdiv(f: PolyLike, g: PolyLike, *gens: ExprLike) -> Pair:
    return _pair(_call('pdiv', _given(f), _given(g), _gens(gens), NONE))


def _reduced(f: PolyLike, G: Sequence[PolyLike], *gens: ExprLike, order: str = 'lex', domain: Optional[str] = None,
             auto: Optional[bool] = None, cases: bool = False) -> Union[Reduction, list[tuple[Boolean, Reduction]]]:
    found = _call('reduced_cases' if cases else 'reduced', _given(f), Tuple(*(_given(g) for g in G)), _gens(gens),
                  Symbol(order), _name(domain), _flag(auto))
    if cases:
        return [(_condition(case.args[0]), _reduction(case.args[1])) for case in found.args]
    return _reduction(found)


def _reduction_cases(f: PolyLike, G: Sequence[PolyLike], *gens: ExprLike, order: str = 'lex'
                     ) -> Union[Reduction, list[tuple[Boolean, Reduction]]]:
    return _reduced(f, G, *gens, order=order, cases=True)


class PortBasis:
    """A Gröbner basis of the port: the arguments of the call which computes
    it (the methods compute it again) and the answer shown."""

    def __init__(self, source: Sequence[Basic], order: str, shown: Basic) -> None:
        self._source: Final[tuple[Basic, ...]] = tuple(source)
        self._text: Final[str] = str(shown.args[0])
        self.order: Final[str] = order
        self.domain: Final[str] = str(shown.args[1])
        self.exprs: Final[list[Expr]] = [_expr(e) for e in shown.args[2].args]
        self.polys: Final[list[Basic]] = list(shown.args[3].args)
        self.is_zero_dimensional: Final[bool] = shown.args[4] == true

    def __str__(self) -> str:
        return self._text

    def __len__(self) -> int:
        return len(self.exprs)

    def __iter__(self) -> Iterator[Expr]:
        return iter(self.exprs)

    def __getitem__(self, i: int) -> Expr:
        return self.exprs[i]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PortBasis):
            return self._text == other._text
        if isinstance(other, list):
            return _call('groebner_equals', *self._source, Tuple(*other)) == true
        return NotImplemented

    def reduce(self, f: PolyLike) -> Reduction:
        return _reduction(_call('groebner_reduce', *self._source, _given(f)))

    def contains(self, f: PolyLike) -> bool:
        return _call('groebner_contains', *self._source, _given(f)) == true

    def fglm(self, order: str) -> PortBasis:
        return PortBasis((), order, _call('groebner_fglm', *self._source, Symbol(order)))


def _groebner(F: Sequence[PolyLike], *gens: ExprLike, order: str = 'lex', domain: Optional[str] = None,
              method: Optional[str] = None, cases: bool = False
              ) -> Union[PortBasis, list[tuple[Boolean, PortBasis]]]:
    source = (Tuple(*(_given(f) for f in F)), _gens(gens), Symbol(order), _name(domain), _name(method))
    found = _call('groebner_cases' if cases else 'groebner', *source)
    if cases:
        return [(_condition(case.args[0]), PortBasis((), order, case.args[1])) for case in found.args]
    return PortBasis(source, order, found)


def _groebner_cases(F: Sequence[PolyLike], *gens: ExprLike, order: str = 'lex'
                    ) -> Union[PortBasis, list[tuple[Boolean, PortBasis]]]:
    return _groebner(F, *gens, order=order, cases=True)


# ---------------------------------------------------------------------------
# the regression tests of the Python

PORT: Final[dict[str, Callable[..., object]]] = {
    'div': _div, 'quo': _quo, 'rem': _rem, 'exquo': _exquo, 'pdiv': _pdiv, 'reduced': _reduced, 'groebner': _groebner,
    'prem': lambda f, g, *gens: _call('prem', _given(f), _given(g), _gens(gens), NONE),
    'pquo': lambda f, g, *gens: _call('pquo', _given(f), _given(g), _gens(gens), NONE),
    'pexquo': lambda f, g, *gens: _call('pexquo', _given(f), _given(g), _gens(gens), NONE),
    'division_cases': _division_cases, 'reduction_cases': _reduction_cases, 'groebner_cases': _groebner_cases,
    'GroebnerBasis': PortBasis}

#: the tests of the functions (those of the methods of ``Poly`` are compared below)
KNOWN: Final[list[str]] = [
    'test_pexquo_and_the_functions', 'test_div_quo_rem_exquo_functions', 'test_reduced_with_parameters',
    'test_reduced_in_a_ring', 'test_groebner_over_polynomial_rings_is_fraction_free', 'test_groebner_over_fields',
    'test_groebner_basis_methods', 'test_random_division_reduction_groebner_against_sympy',
    'test_division_cases_where_the_leading_coefficient_vanishes', 'test_reduction_and_groebner_cases',
    'test_random_cases_at_the_points', 'test_cases_refuse_coefficients_which_are_not_rational_in_the_parameters']


@pytest.mark.parametrize('name', KNOWN)
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for function, port in PORT.items():
        assert function in vars(noon)
        monkeypatch.setattr(noon, function, port)
    vars(noon)[name]()


# ---------------------------------------------------------------------------
# the methods of Poly

def _outcome(compute: Callable[[], str]) -> str:
    """The answer, or the name and the message of the exception."""
    try:
        return compute()
    except (polyerrors.BasePolynomialError, ArithmeticError, NotImplementedError, ValueError) as e:
        assert 'not ported' not in str(e), str(e)
        return '%s: %s' % (type(e).__name__, e)


def _shown(answer: Union[Poly, tuple[Poly, Poly]]) -> str:
    return ' | '.join(str(p) for p in (answer if isinstance(answer, tuple) else (answer,)))


def _port_shown(found: Basic) -> str:
    return ' | '.join(str(p) for p in found.args) if isinstance(found, Tuple) else str(found)


POLYS: Final[list[tuple[Poly, Poly]]] = [
    (Poly(x**2*y + a*x + y, x, y), Poly(a*x + y, x, y)),
    (Poly(x**2*y**2 + a*x + y, x, y), Poly(a*x*y + 1, x, y)),
    (Poly(x**2/a + y, x, y), Poly(x*y + 1/a, x, y)),
    (Poly(x**2*y/a + b*y, x, y), Poly((a + b)*x + y/b, x, y)),
    (Poly(x**2*y/2 + a*x + y, x, y), Poly(a*x/3 + y, x, y)),
    (Poly(x**2 + 1, x), Poly(2*x - 4, x)),
    (Poly(x + a, x), Poly(x**2, x)),
    (Poly(x + 1/a, x), Poly(x**2, x)),
    (Poly(0, x), Poly(x + 1/a, x)),
    (Poly(x**2 + sqrt(2), x, y), Poly(sqrt(3)*x + y, x, y)),
    (Poly(x**2 + sqrt(2), x, extension=True), Poly(sqrt(2)*x + 1, x, extension=True)),
    (Poly(x**2 + pi, x), Poly(pi*x + 1, x)),
    (Poly(x**2 - 1, x), Poly(x + 1, x)),
    (Poly(x**2 + 1, x), Poly(x + 1, x)),
    (Poly(x, x), Poly(0, x)),
    # the division in a ring (auto=False)
    (Poly(a*x**2*y + 3*a*x, x, y), Poly(2*a*x + 1, x, y)),
    (Poly(2*a*x**2 + 3*x, x), Poly(a*x + 1, x)),
    (Poly(6*x**2 + 4*x + 1, x), Poly(2*x + 1, x)),
    (Poly(7, x), Poly(2, x)),
    (Poly(-7, x), Poly(2, x)),
    (Poly(a*x**2/2 + x/3, x), Poly(a*x/5 + 1, x))]


@pytest.mark.parametrize('f, g', POLYS, ids=str)
@pytest.mark.parametrize('op', ['pdiv', 'prem', 'pquo', 'pexquo', 'div', 'quo', 'rem', 'ring div', 'ring quo', 'ring rem'])
def test_methods(op: str, f: Poly, g: Poly) -> None:
    methods: dict[str, Callable[[], Union[Poly, tuple[Poly, Poly]]]] = {
        'pdiv': lambda: f.pdiv(g), 'prem': lambda: f.prem(g), 'pquo': lambda: f.pquo(g), 'pexquo': lambda: f.pexquo(g),
        'div': lambda: f.div(g), 'quo': lambda: f.quo(g), 'rem': lambda: f.rem(g),
        'ring div': lambda: f.div(g, auto=False), 'ring quo': lambda: f.quo(g, auto=False),
        'ring rem': lambda: f.rem(g, auto=False)}
    name = 'poly_' + op.split()[-1]
    expected = _outcome(lambda: _shown(methods[op]()))
    assert _outcome(lambda: _port_shown(_call(name, _given(f), _given(g), _flag(not op.startswith('ring'))))) == expected


# ---------------------------------------------------------------------------
# the same inputs

def _random(rng: random.Random, coefficients: Sequence[Expr], terms: int, degree: int) -> Expr:
    e: Expr = Integer(0)
    for _ in range(rng.randint(1, terms)):
        e += rng.choice(coefficients)*rng.randint(1, 4)*x**rng.randint(0, degree)*y**rng.randint(0, degree)
    return e


@pytest.mark.parametrize('seed', range(8))
def test_random_cases(seed: int) -> None:
    rng = random.Random(3200 + seed)
    coefficients: list[Expr] = [Integer(1), R(-1, 2), a, a - 1, a**2 - 4, a + b, 1/(a + 2)]
    F, G, H = _random(rng, coefficients, 3, 2), _random(rng, coefficients, 2, 2), _random(rng, coefficients, 2, 1)
    order = rng.choice(['lex', 'grlex', 'grevlex'])
    assert _outcome(lambda: str(_div(F, G, x, y, cases=True))) == _outcome(lambda: str(pt.div(F, G, x, y, cases=True)))
    assert _outcome(lambda: str(_reduced(F, [G, H], x, y, order=order, cases=True))) == \
        _outcome(lambda: str(pt.reduced(F, [G, H], x, y, order=order, cases=True)))

    def bases(found: object) -> str:
        assert isinstance(found, list)
        return '; '.join('%s: %s' % case for case in found)
    assert _outcome(lambda: bases(_groebner([G, H], x, y, order=order, cases=True))) == \
        _outcome(lambda: bases(pt.groebner([G, H], x, y, order=order, cases=True)))


def test_options_and_errors() -> None:
    F: list[PolyLike] = [x**2 + a*y, x*y - 1]
    for method in ('f4', 'buchberger'):
        assert str(_groebner(F, x, y, method=method)) == str(pt.groebner(F, x, y, method=method))
        assert str(_groebner(F, method=method)) == str(pt.groebner(F, method=method))
    for domain in ('QQ', 'QQ(a)', 'ZZ(a)', 'QQ[a]', 'EX'):
        assert _outcome(lambda: str(_groebner(F, x, y, domain=domain))) == \
            _outcome(lambda: str(pt.groebner(F, x, y, domain=domain)))
        assert _outcome(lambda: str(_div(F[0], F[1], x, y, domain=domain))) == \
            _outcome(lambda: str(pt.div(F[0], F[1], x, y, domain=domain)))
        assert _outcome(lambda: str(_reduced(F[0], F[1:], x, y, domain=domain))) == \
            _outcome(lambda: str(pt.reduced(F[0], F[1:], x, y, domain=domain)))
    assert _outcome(lambda: str(_groebner([]))) == _outcome(lambda: str(pt.groebner([])))
    assert _outcome(lambda: str(_groebner(F, x, y, method='no'))) == \
        _outcome(lambda: str(pt.groebner(F, x, y, method='no')))
    assert _outcome(lambda: str(_groebner(F, x, y, order='no'))) == \
        _outcome(lambda: str(pt.groebner(F, x, y, order='no')))
    assert _outcome(lambda: str(_reduced(x, [a*x], x, auto=False, cases=True))) == \
        _outcome(lambda: str(pt.reduced(x, [a*x], x, auto=False, cases=True)))


def test_resultant_over_a_field_without_growth() -> None:
    # the remainders over a field instead of the pseudo-remainders (the same value)
    from sympy_extras.polys.domains import QQ
    from sympy_extras.polys.euclidtools import dup_resultant
    rust = load("sympy_extras_rs.polys.euclidtools")
    domains = load("sympy_extras_rs.polys.domains")
    rng = random.Random(3)
    for m, n in ((0, 3), (1, 1), (2, 3), (3, 2), (5, 3), (3, 5), (12, 11)):
        u, v = ([Fraction(rng.randint(1, 9), rng.randint(1, 5))]
                + [Fraction(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(k)] for k in (m, n))
        assert rust.dup_resultant(u, v, domains.QQ) == dup_resultant(u, v, QQ)
    common = [Fraction(1), Fraction(2)]
    assert rust.dup_resultant(common, common, domains.QQ) == dup_resultant(common, common, QQ) == 0
