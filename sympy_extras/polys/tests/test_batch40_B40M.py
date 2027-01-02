"""Regression tests of batch 40, task B40M: the full partial fraction
decomposition (``apart(full=True)``, with ``cases=True`` too) with
radicals of a parameter (``sqrt(a)``, ``a**(1/3)``) and with several
numbers which are not algebraic (``pi`` and ``E``), refused before; the
cases at the real values where a radical of the parameter makes a
denominator vanish (``sqrt(a) = 2``, and ``sqrt(a) = I`` at ``a = -1``);
the refusal of cases=True for radicals of a parameter beside other
parameters (the case at ``b = sqrt(a)`` was missing).

Each answer is compared with the fraction at 50 digits, each sum
``RootSum`` summed over the roots of its polynomial which mpmath finds,
at real parameters of both signs and at a complex one."""
from __future__ import annotations

from typing import Optional

import mpmath
import pytest

from sympy_extras.core import E, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core._precision import working_digits
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.core.numbers import Float
from sympy_extras.core.relational import Eq
from sympy_extras.functions import log
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.rootoftools import RootSum, polynomial_coefficients

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
_BITS = 200


def _number(v: mpmath.mpc) -> Expr:
    return Float(mpmath.nstr(v.real, 70), 70) + I*Float(mpmath.nstr(v.imag, 70), 70)


def _value(e: Expr, at: dict[Basic, Basic]) -> Optional[mpmath.mpc]:
    """The value of ``e`` at ``at``, each ``RootSum`` the sum of its
    function over the roots of its polynomial which mpmath finds."""
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(RootSum):
        assert isinstance(node, RootSum)
        coefficients = [numeric_value(c, _BITS) for c in polynomial_coefficients(node.expr.xreplace(at), node.variable)]
        known = [c for c in coefficients if c is not None]
        if len(known) != len(coefficients):
            return None
        while known and abs(known[0]) < mpmath.mpf(10)**-60:
            known = known[1:]
        with working_digits(60):
            roots = mpmath.polyroots(known, maxsteps=500, extraprec=400) if len(known) > 1 else []
        body = node.fun.expr.xreplace(at)
        total: Expr = Integer(0)
        for r in roots:
            term = body.xreplace({node.fun.variables[0]: _number(r)})
            assert isinstance(term, Expr)
            total = total + term
        rule[node] = total
    replaced = e.xreplace(rule).xreplace(at)
    assert isinstance(replaced, Expr)
    return numeric_value(replaced, _BITS)


_PARAMETERS: list[Expr] = [Rational(1, 3), Rational(7, 5), Integer(-2), Rational(-3, 4), Rational(1, 3) + I/2]
_POINTS: list[Expr] = [Rational(-17, 5), Rational(3, 11) + I*Rational(7, 5)]


def _agrees(f: Expr, found: Expr, parameters: list[Expr]) -> bool:
    for value in parameters:
        for v in _POINTS:
            at: dict[Basic, Basic] = {a: value, x: v}
            want, got = numeric_value(f.xreplace(at), _BITS), _value(found, at)
            if want is None or got is None or abs(want - got) > mpmath.mpf(10)**-40 * max(1, abs(want)):
                return False
    return True


def _check_cases(f: Expr, found: Expr) -> None:
    """Each case of ``found`` at its value of ``a``, and the generic one
    at the values of ``_PARAMETERS``."""
    if not isinstance(found, Piecewise):
        assert _agrees(f, found, _PARAMETERS), f
        return
    for branch in found.args:
        value, condition = branch.args
        assert isinstance(value, Expr) and isinstance(condition, Boolean)
        if isinstance(condition, Eq):
            assert condition.lhs == a
            point = condition.rhs
            assert isinstance(point, Expr)
            g = (f.as_numer_denom()[0].xreplace({a: point})/f.as_numer_denom()[1].xreplace({a: point}))
            for v in _POINTS:
                want = numeric_value(g.xreplace({x: v}), _BITS)
                got = _value(value, {x: v})
                assert want is not None and got is not None and abs(want - got) < mpmath.mpf(10)**-40, (f, condition)
        else:
            assert _agrees(f, value, [p for p in _PARAMETERS]), (f, condition)


def test_full_decomposition_with_radicals_of_a_parameter() -> None:
    # refused before: "the coefficients ... are not rational functions of the parameters"
    for f in (1/((x**2 - sqrt(a))*(x - 1)), 1/(x**2 + sqrt(a)*x + 1), 1/((x - sqrt(a))*(x**2 + 1)),
              x/((x - sqrt(a))**2*(x + 1)), 1/((x - a**Rational(1, 3))*(x - 2)), 1/((x - a**Rational(3, 2))*(x - 1)),
              1/(x**2 + sqrt(a))):
        _check_cases(f, apart(f, x, full=True))
        _check_cases(f, apart(f, x, full=True, cases=True))


def test_cases_where_a_radical_of_the_parameter_is_a_root() -> None:
    # the generic decomposition divides by sqrt(a) - 2, a**(1/3) - 2, sqrt(a) - I (zero at a = -1)
    found = apart(1/(x**2 + sqrt(a)*x + 1), x, full=True, cases=True)
    assert isinstance(found, Piecewise) and found.args[0].args == ((x + 1)**-2, Eq(a, 4))
    found = apart(1/((x - a**Rational(1, 3))*(x - 2)), x, full=True, cases=True)
    assert isinstance(found, Piecewise) and found.args[0].args == ((x - 2)**-2, Eq(a, 8))
    found = apart(1/((x - sqrt(a))*(x - I)), x, full=True, cases=True)
    assert isinstance(found, Piecewise) and found.args[0].args == ((x - I)**-2, Eq(a, -1))
    _check_cases(1/((x - sqrt(a))*(x - I)), found)
    found = apart(1/((x - sqrt(a))*(x - pi)), x, full=True, cases=True)
    assert isinstance(found, Piecewise) and found.args[0].args == ((x - pi)**-2, Eq(a, pi**2))


def test_full_decomposition_with_pi_and_e() -> None:
    # refused before: two numbers whose independence is not known (Schanuel's conjecture is assumed by default)
    for f in (1/((x - pi)*(x - E)), 1/((x**2 + E)*(x**2 + pi)), 1/((x - pi)*(x - E)*(x - log(Integer(2))))):
        found = apart(f, x, full=True)
        want, got = numeric_value(f.xreplace({x: Rational(3, 7)}), _BITS), _value(found, {x: Rational(3, 7)})
        assert want is not None and got is not None and abs(want - got) < mpmath.mpf(10)**-40, f
    assert apart(1/((x - pi)*(x - E)), x, full=True).xreplace({x: Integer(0)}) != 0
    f = 1/((x - pi*a)*(x - E))
    found = apart(f, x, full=True, cases=True)
    assert isinstance(found, Piecewise) and found.args[0].args == ((x - E)**-2, Eq(a, E/pi))
    _check_cases(f, found)


def test_radicals_beside_other_parameters_are_refused() -> None:
    # the generic decomposition of 1/((x - sqrt(a))*(x - b)) was returned with no case at b = sqrt(a)
    with pytest.raises(NotImplementedError, match='radicals of parameters'):
        apart(1/((x - sqrt(a))*(x - b)), x, cases=True)
    # two logarithms: their independence is not assumed
    with pytest.raises(NotImplementedError):
        apart(1/((x - log(Integer(2)))*(x - log(Integer(3)))), x, full=True)
