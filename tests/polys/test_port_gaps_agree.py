"""What the Rust port of ``polys`` refused as not ported, against the
Python: the ``predicate`` of ``roots``, ``Poly`` over a named domain, the
coordinates and numerical solutions of a rational univariate
representation, the numerical solutions of a regular chain and its
regular gcds, Gröbner bases by the modular algorithm, and the value of an
indexed root over irrational coefficients."""
from __future__ import annotations

from typing import Callable, Sequence

import pytest

from sympy_extras.core import Expr, Integer, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.logic import false, true
from sympy_extras.polys.cad.indexedroot import indexed_root
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.modulargroebner import groebner
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly
from sympy_extras.polys.polyutils import dict_from_expr
from sympy_extras.polys.regularchains.regularchain import RegularChain, regular_gcd
from sympy_extras.polys.rings import PolyRing, lex
from sympy_extras.polys.rur import rur
from sympy_extras.settings import configure

from ..conftest import load
from ..core.test_bridge_agree import close
from ..numeric_agreement import assert_close

rc = load("sympy_extras_rs.core")

x, y, z, t, a = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('t'), Symbol('a')


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        assert 'not ported' not in str(e), str(e)
        return 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


FACTS: dict[str, Callable[[Expr], bool]] = {
    'real': lambda r: r.is_real is True, 'positive': lambda r: r.is_positive is True,
    'integer': lambda r: r.is_integer is True, 'imaginary': lambda r: r.is_imaginary is True}


@pytest.mark.parametrize('name', sorted(FACTS))
@pytest.mark.parametrize('f', [x**4 - 1, x**3 - 2, (x - 1)**2*(x + 2)*(x**2 - 3), x**5 - x, x**2 + a])
def test_roots_with_a_predicate(f: Expr, name: str) -> None:
    def python() -> object:
        found = roots(f, x, predicate=FACTS[name])
        assert isinstance(found, dict)
        return {str(r): m for r, m in found.items()}

    def rust() -> object:
        return {str(p.args[0]): int(str(p.args[1])) for p in rc.logic_call('roots_predicate', [f, x, Symbol(name)]).args}
    assert outcome(rust) == outcome(python)


OVER: list[tuple[Expr, Sequence[Expr], str]] = [
    (x**2/2 + 1, [x], 'QQ'), (x**2 + 1, [x], 'QQ'), (x**2/2 + 1, [x], 'ZZ'), (a*x + 1, [x], 'ZZ[a]'),
    (a*x/2 + 1, [x], 'QQ[a]'), (x + a, [x], 'ZZ(a)'), (x/a + 1, [x], 'ZZ[a]'), (x + 1, [x], 'nonsense'),
    (x*y + 2, [x, y], 'QQ'), (a*x + y, [x, y], 'QQ(a)'), (a*x, [x], 'ZZ')]


@pytest.mark.parametrize('i', range(len(OVER)))
def test_poly_over_a_named_domain(i: int) -> None:
    f, gens, domain = OVER[i]
    assert outcome(lambda: rc.logic_call('poly_over', [f, Tuple(*gens), Symbol(domain)])) == \
        outcome(lambda: Poly(f, *gens, domain=domain))


RUR: list[tuple[list[Expr], list[Symbol], Expr]] = [
    ([x**2 - 2, y - x - 1], [x, y], sqrt(2)), ([x**2 - 2, y - x**3], [x, y], -sqrt(2)),
    ([x**2 + y**2 - 5, x*y - 2], [x, y], Integer(1)), ([x**3 - x - 1, y - x**2], [x, y], Integer(0)),
    ([x**2 + 1, y - x], [x, y], Integer(3))]


@pytest.mark.parametrize('i', range(len(RUR)))
def test_rur_coordinates(i: int) -> None:
    polys, gens, root = RUR[i]
    assert outcome(lambda: rc.logic_call('rur_points', [Tuple(*polys), Tuple(*gens), t, root, Symbol('coordinates')])) \
        == outcome(lambda: Tuple(*rur(polys, *gens, t=t).coordinates(root)))


@pytest.mark.parametrize('digits', [6, 15, 40])
@pytest.mark.parametrize('i', range(len(RUR)))
def test_rur_numerical_solutions(i: int, digits: int) -> None:
    polys, gens, _ = RUR[i]

    def python() -> Basic:
        found = rur(polys, *gens, t=t).numerical_solutions(digits)
        return Tuple(*[Tuple(*[p[g] for g in gens]) for p in found])
    assert_close(lambda: rc.logic_call('rur_points', [Tuple(*polys), Tuple(*gens), t, Integer(digits),
                                                      Symbol('numerical')]), python, 10.0**(2 - min(digits, 15)))


CHAINS: list[tuple[list[Expr], list[Symbol]]] = [
    ([x**2 - 2, y**2 - x], [y, x]), ([x**3 - x - 1, x*y - 1], [y, x]), ([x**2 + 1, y**2 - x*y + 1, z - y], [z, y, x]),
    # with a free variable: refused
    ([y**2 - x], [y, x]),
    # large coefficients need more digits than the default
    ([x**2 - 10**30, y**2 - x - 1], [y, x])]


@pytest.mark.parametrize('i', range(len(CHAINS)))
def test_chain_numerical_solutions(i: int) -> None:
    polys, gens = CHAINS[i]

    def values(points: Sequence[dict[Symbol, Expr]]) -> Basic:
        return Tuple(*[Tuple(*[Tuple(s, p[s]) for s in sorted(p, key=str)]) for p in points])

    def rust() -> Basic:
        found = rc.logic_call('chain_numerical', [Tuple(*polys), Tuple(*gens), Integer(15)])
        return Tuple(*[Tuple(*sorted(p.args, key=lambda item: str(item.args[0]))) for p in found.args])
    assert_close(rust, lambda: values(RegularChain(polys, *gens).numerical_solutions(15)))


GCDS: list[tuple[Expr, Expr, Symbol, list[Expr], list[Symbol]]] = [
    (y**2 - x**2, y - x, y, [x**2 - 2], [y, x]), (y**2 - 1, y**2 - x*y, y, [x**2 - 1], [y, x]),
    (y**2 - 1, y - x, y, [x**3 - x], [y, x]), (y**2 - 3, y - x, y, [x**2 - 2], [y, x])]


@pytest.mark.parametrize('i', range(len(GCDS)))
def test_regular_gcd(i: int) -> None:
    p, q, v, polys, gens = GCDS[i]
    assert outcome(lambda: rc.logic_call('chain_regular_gcd', [p, q, v, Tuple(*polys), Tuple(*gens)])) == \
        outcome(lambda: Tuple(*[Tuple(g, Tuple(*part.polys)) for g, part in
                                regular_gcd(p, q, v, RegularChain(polys, *gens))]))


SYSTEMS: list[tuple[list[Expr], list[Symbol]]] = [
    ([x + y + z, x*y + y*z + z*x, x*y*z - 1], [x, y, z]),
    ([x**2/2 + y**2 - 1, x*y - Rational(1, 3)], [x, y]), ([x**2*y - 1, x*y**2 - x], [x, y]), ([x, Integer(1)], [x])]


@pytest.mark.parametrize('modular', [True, False])
@pytest.mark.parametrize('i', range(len(SYSTEMS)))
def test_groebner_without_direct_time(i: int, modular: bool) -> None:
    """``groebner_direct_time=0`` goes to the modular algorithm at once,
    which ``Ideal`` of the port never called."""
    polys, gens = SYSTEMS[i]
    names = [str(g) for g in gens]

    def python() -> object:
        ring = PolyRing(QQ, names, lex)
        with configure(modular_groebner=modular, groebner_direct_time=0.0):
            basis = groebner([ring.from_dict(dict_from_expr(p, names, QQ)) for p in polys], ring)
        return Tuple(*[Symbol(str(g)) for g in basis])
    assert outcome(lambda: rc.logic_call('groebner_settings', [Tuple(*polys), Tuple(*gens), true if modular else false,
                                                               Symbol('0.0')])) == outcome(python)


@pytest.mark.parametrize('prec', [53, 120])
@pytest.mark.parametrize('f, square', [(t**3 - a*t - 1, 2), (a*t**2 - 5, 3), (t**5 - t - a, 2)])
def test_indexed_root_over_irrational_coefficients(f: Expr, square: int, prec: int) -> None:
    """The value of the root at ``a = sqrt(square)``, which was ``None``."""
    at = sqrt(square)
    got, expected = rc.subs(rc.indexed_root(f, t, 0), a, at), indexed_root(f, t, 0).subs(a, at)
    assert close(rc.numeric_value(got, prec), numeric_value(expected, prec), prec)
