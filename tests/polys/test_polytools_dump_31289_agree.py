"""The corrections of ``Poly`` after the bug dump sympy/sympy#31289 on both
implementations: the sign of ``lcm``, the domain of ``exquo``, powers as
generators, the refused local orders and cyclotomic indices."""

from __future__ import annotations

from typing import Any, Callable

import pytest

from ..conftest import load


def mod(impl: str, name: str) -> Any:
    return load(impl + ".polys." + name)


def outcome(call: Callable[[], Any]) -> str:
    try:
        return str(call())
    except Exception as exc:
        return 'ERROR ' + type(exc).__name__


def _call(name: str, args: list[Any], gens: list[Any]) -> Any:
    return load("sympy_extras_rs.core").polytools_call(name, args, gens)


def test_lcm_has_a_positive_leading_coefficient(rust: Any) -> None:
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.polys.polytools import lcm
    x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
    assert _call('lcm', [-x - y, x], []) == x**2 + x*y
    for f, g, gens in ((-x - y, x, []), (x, -x - y, []), (-x - y, -x, [x, y]), (-a*x - y, x, [x, y]),
                       (-2*x - 4*y, 6*x, []), (-x, Integer(4)*x, [x]), (-a*x - a, x, [x])):
        assert outcome(lambda: _call('lcm', [f, g], gens)) == outcome(lambda: lcm(f, g, *gens)), (f, g, gens)


def test_lcm_of_the_rings(impl: str) -> None:
    s = mod(impl, "domains.sparsepolynomialring")
    for R, pad in ((s.IntegerPolynomialRing(['x', 'y']), ()),
                   (s.IteratedPolynomialRing(s.IntegerPolynomialRing(['a']), ['x', 'y']), (0,))):
        f, g = R.ring.from_dict({(1, 0) + pad: -1, (0, 1) + pad: -1}), R.ring.from_dict({(1, 0) + pad: 1})
        assert dict(R.lcm(f, g).terms) == {(2, 0) + pad: 1, (1, 1) + pad: 1}


def test_exquo_has_the_domain_of_its_coefficients(rust: Any) -> None:
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.polys.polytools import Poly
    x, y = Symbol('x'), Symbol('y')
    two = Integer(2)
    assert 'QQ' in str(_call('exquo', [x, two], [x]))
    for f, g, gens in ((x, two, [x]), (2*x*y, two, [x, y]), (x**2 - 1, 2*x + 2, [x]), (x*y, two, [x]),
                       (x**2 + 1, x, [x])):
        assert (outcome(lambda: _call('exquo', [f, g], gens))
                == outcome(lambda: repr(Poly(f, *gens).exquo(Poly(g, *gens))))), (f, g, gens)


def test_a_power_as_generator(rust: Any) -> None:
    from sympy_extras.core import Rational, Symbol, sqrt
    from sympy_extras.functions import exp
    from sympy_extras.polys.polytools import Poly, cancel
    rc = load("sympy_extras_rs.core")
    x, y = Symbol('x'), Symbol('y')
    third = x**Rational(1, 3)
    for e, gens in ((x**4 + 3*x**2 + 1, [x**2]), (x**4, [x**2]), (x**2*y + x**2, [x**2]), (x + sqrt(x), [sqrt(x)]),
                    (exp(2*x) + 1, [exp(x)]), (x**3 + x**2, [x**2]), (x**2 + 1/x, [x**2]), (x**2 + 1, [x**2, x]),
                    (x + 1, [sqrt(x), third]), (x**-4 + x**-2, [x**-2]), (y**6*x**2, [y**3, x**2])):
        got = rc.poly_report(e, e, gens)
        try:
            f = Poly(e, *gens)
        except Exception as exc:
            assert got['poly'] == 'ERROR ' + type(exc).__name__, (e, gens)
            continue
        assert got['poly'] == repr(f), (e, gens)
        assert got['degrees'] == [f.degree(g) for g in gens], (e, gens)
        assert got['as_expr'] == str(f.as_expr()), (e, gens)
    assert _call('cancel', [(x**4 - 1)/(x**2 - 1)], [x**2]) == x**2 + 1
    # x**3 + x is no polynomial in x**2: cancelled in x
    assert _call('cancel', [(x**3 + x)/(x**2 + 1)], [x**2]) == x
    for e, gens in (((x**4 - y**2)/(x**2 - y), [x**2]), ((x - 1)/(sqrt(x) - 1), [sqrt(x)]),
                    ((x**3 - x)/(x - 1), [x**2])):
        assert outcome(lambda: _call('cancel', [e], gens)) == outcome(lambda: cancel(e, *gens)), (e, gens)


def test_orders_with_a_variable_below_one_are_refused(impl: str) -> None:
    # (an order given by a function, as the 'ilex' of the Python test, does not exist in Rust: the only order there
    # which is not a well-order is a block order of fewer variables than the ring has)
    d, r = mod(impl, "domains"), mod(impl, "rings")
    block = r.BlockOrder([(r.lex, 1)])
    with pytest.raises(ValueError):
        r.PolyRing(d.QQ, ['x', 'y'], block)
    assert r.PolyRing(d.QQ, ['x'], block).ngens == 1
    assert r.PolyRing(d.QQ, ['x', 'y'], r.BlockOrder([(r.lex, 1), (r.grevlex, 1)])).ngens == 2
    assert r.PolyRing(d.QQ, ['x', 'y'], r.WeightOrder((0, 1))).ngens == 2


def test_cyclotomic_index(impl: str) -> None:
    f = mod(impl, "factortools")
    name = "dup_zz_cyclotomic_poly"
    for n in (0, -1):
        with pytest.raises(ValueError):
            getattr(f, name)(n)
    assert getattr(f, name)(1) == [1, -1] and getattr(f, name)(6) == [1, -1, 1]
