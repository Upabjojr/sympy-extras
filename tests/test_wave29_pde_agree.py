"""The solvers round, area ``pde``, in the Rust port against the Python, on the
inputs of the regression tests ``solvers/tests/test_solvers_round_PDE.py`` and
``test_charpit_native.py``: first order equations by characteristics and their
Cauchy problems (:mod:`sympy_extras.solvers.pde_first_order`), constant
coefficients (:mod:`~sympy_extras.solvers.pde_constant`), classification and
canonical forms (:mod:`~sympy_extras.solvers.pde_second_order`), separation of
variables (:mod:`~sympy_extras.solvers.pde_separation`), Charpit's general method
and the front end ``pdsolve``."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import pytest

from sympy_extras.core import Eq, Function, Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.functions import cos, exp, sin
from sympy_extras.simplify.simplify import simplify
from sympy_extras.solvers.charpit import check_complete_integral, complete_integral
from sympy_extras.solvers.pde import check_pde_solution, pdsolve
from sympy_extras.solvers.pde_common import check_implicit, isolated_root
from sympy_extras.solvers.pde_constant import (exponential_solutions, linear_factors, particular_solution,
                                               pdsolve_constant)
from sympy_extras.solvers.pde_first_order import (cauchy_problem, first_integrals, pdsolve_first_order,
                                                  polynomial_first_integrals, quasilinear_equation,
                                                  some_first_integrals)
from sympy_extras.solvers.pde_second_order import canonical_form, classify_pde, pdsolve_second_order
from sympy_extras.solvers.pde_separation import product_solutions, separate_variables

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y, z, t, r, th = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('t'), Symbol('r'), Symbol('theta')
c = Symbol('c', positive=True)
k, s = Symbol('k'), Symbol('s')
u = Function('u')(x, y)
w = Function('u')(x, t)
v3 = Function('u')(x, y, z)
polar = Function('u')(r, th)
v4 = Function('v')(x, y, z, t)
ux, uy = u.diff(x), u.diff(y)
wx, wt = w.diff(x), w.diff(t)
NONE, YES, NO = Symbol('NONE'), Symbol('yes'), Symbol('no')

#: an equation and its unknown
Case = tuple[Expr, AppliedUndef]


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call('systems', [Symbol(name), *args])
    assert isinstance(found, Basic)
    return found


def _solutions(found: Basic) -> list[Eq]:
    result: list[Eq] = []
    for solution in found.args:
        assert isinstance(solution, Eq), found
        result.append(solution)
    return result


def _same(found: Basic, expected: Basic) -> bool:
    """The same answer, or one which differs by its form only: the steps
    which choose a form (``simplify``, ``factor_terms``) have a time limit,
    so that an expression is then compared by its value."""
    if str(found) == str(expected):
        return True
    return isinstance(found, Expr) and isinstance(expected, Expr) and simplify(found - expected) == 0


def _functions(e: Basic, f: AppliedUndef) -> set[str]:
    return {str(g.function) for g in e.atoms(AppliedUndef) if isinstance(g, AppliedUndef) and g.function != f.function}


def _agree(found: Basic, expected: Sequence[Eq], equation: Expr, f: AppliedUndef) -> None:
    """The same solutions. Another form of an explicit general solution (the
    arbitrary function of another multiple of an invariant: no difference
    which ``simplify`` takes to zero) must have the same arbitrary functions
    and solve the equation by the Python check."""
    solutions = _solutions(found)
    assert len(solutions) == len(expected), (found, expected)
    for one, other in zip(solutions, expected):
        if _same(one.lhs, other.lhs) and _same(one.rhs, other.rhs):
            continue
        assert one.lhs == other.lhs == f, (one, other)
        assert _functions(one.rhs, f) == _functions(other.rhs, f) != set(), (one, other)
        assert check_pde_solution(equation, f, one.rhs), (one, other)


def _conditions(ics: dict[Expr, Expr]) -> Tuple:
    return Tuple(*[Tuple(key, value) for key, value in ics.items()])


def _optional(value: Optional[Basic]) -> Basic:
    return NONE if value is None else value


def _raises(f: Callable[[], object], error: type[Exception]) -> None:
    with pytest.raises(error):
        f()


# ---------------------------------------------------------------------------
# first order equations

FIRST_ORDER: list[Case] = [
    (ux + uy - x*y, u), (x*ux + y*uy - x**2 - y**2, u), (ux + uy - exp(x + y), u), (x*ux - y*uy - x*y, u),
    ((1 + x**2)*ux + uy, u), (exp(x)*ux + uy, u), (wt + c*wx, w), (ux + x*uy - y*u, u), (3*ux + 4*uy + 2*u, u),
    (y*ux - x*uy, u), (x*ux + y*uy - u, u),
    (v3.diff(x) + v3.diff(y) + v3.diff(z), v3), (x*v3.diff(x) + y*v3.diff(y) + z*v3.diff(z), v3),
    (x*v3.diff(x) + y*v3.diff(y) + z*v3.diff(z) - 3*v3, v3),
    (x*ux + y*uy - u**2, u), (ux + uy - u**2, u), (x*ux + y*uy - u*(1 + u), u),
    (u*ux + uy, u), ((y - u)*ux + (u - x)*uy - (x - y), u), (wt + w*wx, w)]


@pytest.mark.parametrize('case', range(len(FIRST_ORDER)))
def test_first_order(case: int) -> None:
    equation, f = FIRST_ORDER[case]
    _agree(_call('pdsolve_first_order', equation, f), pdsolve_first_order(equation, f), equation, f)


@pytest.mark.parametrize('case', range(len(FIRST_ORDER)))
def test_quasilinear_equation(case: int) -> None:
    equation, f = FIRST_ORDER[case]
    expected = quasilinear_equation(equation, f)
    found = _call('quasilinear_equation', equation, f)
    assert expected is not None and len(found.args) == 2
    assert str(found.args[0]) == repr(expected)
    assert (found.args[1] == true) is expected.linear


def test_no_quasilinear_equation() -> None:
    assert quasilinear_equation(ux**2 + uy, u) is None
    assert _call('quasilinear_equation', ux**2 + uy, u) == NONE


def test_check_implicit() -> None:
    F = Function('F')
    for relation in (u - F(x - u*y), u - F(x + u*y)):
        expected = check_implicit(u*ux + uy, u, relation)
        assert (_call('check_implicit', u*ux + uy, u, relation) == true) is expected


def test_first_integrals() -> None:
    U = Symbol('U')
    lagrange: tuple[list[Expr], list[Symbol]] = ([y - U, U - x, x - y], [x, y, U])
    fields: list[tuple[list[Expr], list[Symbol]]] = [
        lagrange, ([y, -x], [x, y]), ([x, y, z], [x, y, z]), ([x, -y, Integer(1)], [x, y, z])]
    for field, variables in fields:
        arguments = (Tuple(*field), Tuple(*variables))
        expected = first_integrals(field, variables)
        assert expected is not None
        assert _same(_call('first_integrals', *arguments), Tuple(*expected))
        some = some_first_integrals(field, variables)
        assert _same(_call('some_first_integrals', *arguments, Integer(0)), Tuple(*some))
        polynomials = polynomial_first_integrals(field, variables)
        assert _same(_call('pde_polynomial_first_integrals', *arguments, Integer(2)), Tuple(*polynomials))


CAUCHY: list[tuple[Expr, AppliedUndef, dict[Expr, Expr]]] = [
    (ux + uy, u, {u.subs(y, 0): sin(x)}), (wt + 2*wx, w, {w.subs(t, 0): exp(-x**2)}),
    (x*ux + y*uy - 2*u, u, {u.subs(y, 1): x}), (wt + w*wx, w, {w.subs(t, 0): x}),
    (ux + uy - u, u, {u.subs(y, 0): cos(x)}), (ux + 2*x*uy, u, {u.subs(x, 0): y**2}),
    (ux + uy, u, {Function('u')(s, -s): s}),
    # an odd function on y = 0 of an equation whose solutions are functions of x**2 + y**2: none
    (y*ux - x*uy, u, {u.subs(y, 0): x}), (y*ux - x*uy, u, {u.subs(y, 0): x**2})]


@pytest.mark.parametrize('case', range(len(CAUCHY)))
def test_cauchy_problem(case: int) -> None:
    equation, f, ics = CAUCHY[case]
    expected = cauchy_problem(equation, f, ics)
    found = _solutions(_call('cauchy_problem', equation, f, _conditions(ics)))
    assert len(found) == len(expected), (found, expected)
    for one, other in zip(found, expected):
        assert one.lhs == other.lhs and _same(one.rhs, other.rhs), (one, other)


def test_cauchy_problem_errors() -> None:
    cases: list[dict[Expr, Expr]] = [{}, {Function('v')(x, 0): x}, {u.subs({x: 0, y: 0}): x}]
    for ics in cases:
        _raises(lambda: cauchy_problem(ux + uy, u, ics), ValueError)
        _raises(lambda: _call('cauchy_problem', ux + uy, u, _conditions(ics)), ValueError)


# ---------------------------------------------------------------------------
# constant coefficients

CONSTANT: list[Case] = [
    (wt.diff(t) - c**2*wx.diff(x), w), (u.diff(x, 2) - u.diff(y, 2), u), (u.diff(x, y), u),
    (u.diff(x, 2) + 2*u.diff(x, y) - 3*u.diff(y, 2), u), (u.diff(x, 2) - 2*u.diff(x, y) + u.diff(y, 2), u),
    (u.diff(x, 2) + u.diff(y, 2), u), (u.diff(x, y) + ux, u), (u.diff(x, y) + 2*ux + 3*uy + 6*u, u),
    (w.diff(t, 2) - w.diff(x, 2) - 1, w), (u.diff(x, 2) - u.diff(y, 2) - ux + uy, u), (u.diff(x, y) - x*y, u),
    (w.diff(t, 2) - 4*w.diff(x, 2) - sin(x), w), (u.diff(x, 4) + 2*u.diff(x, 2, y, 2) + u.diff(y, 4), u),
    (u.diff(x, 3) - 3*u.diff(x, 2, y) + 3*u.diff(x, y, 2) - u.diff(y, 3), u), (u.diff(x, 3) - u.diff(y, 3), u),
    # no product of first order factors
    (wt - w.diff(x, 2), w)]


@pytest.mark.parametrize('case', range(len(CONSTANT)))
def test_constant_coefficients(case: int) -> None:
    equation, f = CONSTANT[case]
    _agree(_call('pdsolve_constant', equation, f), pdsolve_constant(equation, f), equation, f)


def test_linear_factors() -> None:
    p, q = Symbol('p'), Symbol('q')
    for operator in (p**2 - c**2*q**2, p**2 + q**2, q - p**2, (p + q + 1)**2*(p - 2*q)):
        factors = linear_factors(operator, [p, q])
        expected = None if factors is None else Tuple(
            *[Tuple(Tuple(*g.a), g.c, Integer(g.multiplicity)) for g in factors])
        assert str(_call('linear_factors', operator, Tuple(p, q))) == str(_optional(expected))


def test_exponential_solutions() -> None:
    for equation in (wt - w.diff(x, 2), w.diff(t, 2) - w.diff(x, 2) + w):
        expected = exponential_solutions(equation, w)
        assert expected
        assert str(_call('exponential_solutions', equation, w)) == str(Tuple(*expected))
    for refused in (wt - w.diff(x, 2) - 1, wt - x*wx):
        _raises(lambda: exponential_solutions(refused, w), ValueError)
        _raises(lambda: _call('exponential_solutions', refused, w), ValueError)


def test_particular_solutions() -> None:
    # (the second and the third resonant)
    for equation in (w.diff(t, 2) - 4*w.diff(x, 2) - sin(x), wt - w.diff(x, 2) - exp(x + t),
                     w.diff(t, 2) - w.diff(x, 2) - x*exp(x)*cos(t), wt - wx - 1/(1 + x**2)):
        expected = _optional(particular_solution(equation, w))
        assert _same(_call('pde_particular_solution', equation, w), expected)


# ---------------------------------------------------------------------------
# second order equations

CLASSIFIED: list[Case] = [
    (u.diff(x, 2) + x*u.diff(y, 2), u), (y**2*u.diff(x, 2) - x**2*u.diff(y, 2), u),
    (u.diff(x, 2) + 4*u.diff(x, y) + 4*u.diff(y, 2), u), (wt - w.diff(x, 2), w),
    (u.diff(x, 2) + u.diff(x, y) + u.diff(y, 2), u), (u.diff(x, 2) - u.diff(y, 2), u),
    (v4.diff(t, 2) - v4.diff(x, 2) - v4.diff(y, 2) - v4.diff(z, 2), v4),
    (v4.diff(x, 2) + v4.diff(y, 2) + v4.diff(z, 2) + v4.diff(t, 2), v4),
    (v4.diff(x, 2) + v4.diff(y, 2) - v4.diff(z, 2) - v4.diff(t, 2), v4),
    (v4.diff(x, 2) + v4.diff(y, 2) + v4.diff(z, 2) - v4.diff(t), v4)]


@pytest.mark.parametrize('case', range(len(CLASSIFIED)))
def test_classification(case: int) -> None:
    equation, f = CLASSIFIED[case]
    expected = classify_pde(equation, f)
    discriminant, regions, kind = _call('classify_pde', equation, f).args
    assert _same(discriminant, _optional(expected.discriminant))
    shown: list[Tuple] = []
    for name, condition in expected.regions:
        assert isinstance(condition, Boolean)
        shown.append(Tuple(Symbol(name), condition))
    assert regions == Tuple(*shown)
    found_kind = expected.kind()
    assert kind == (NONE if found_kind is None else Symbol(found_kind))


CANONICAL: list[tuple[Expr, Optional[str]]] = [
    (u.diff(x, 2) - 2*u.diff(x, y) - 3*u.diff(y, 2) + uy, None), (x**2*u.diff(x, 2) - y**2*u.diff(y, 2), None),
    (u.diff(x, 2) + 2*u.diff(x, y) + 5*u.diff(y, 2) + ux, None),
    (x**2*u.diff(x, 2) + 2*x*y*u.diff(x, y) + y**2*u.diff(y, 2), None),
    (y*u.diff(x, 2) + u.diff(y, 2), 'hyperbolic'), (u.diff(x, 2) - u.diff(y, 2) + u**2, None)]


@pytest.mark.parametrize('case', range(len(CANONICAL)))
def test_canonical_form(case: int) -> None:
    equation, kind = CANONICAL[case]
    expected = canonical_form(equation, u, kind)
    found = _call('canonical_form', equation, u, NONE if kind is None else Symbol(kind)).args
    assert str(found[0]) == expected.kind
    assert _same(found[1], expected.xi) and _same(found[2], expected.eta)
    assert _same(found[3], expected.equation)
    assert found[4] == (true if expected.inverted else false)


def test_canonical_form_errors() -> None:
    # hyperbolic and elliptic in two regions: the kind must be given; an equation of order one
    for equation in (y*u.diff(x, 2) + u.diff(y, 2), ux + uy):
        _raises(lambda: canonical_form(equation, u), ValueError)
        _raises(lambda: _call('canonical_form', equation, u, NONE), ValueError)


SECOND_ORDER: list[Expr] = [
    x**2*u.diff(x, 2) - y**2*u.diff(y, 2), x**2*u.diff(x, 2) + 2*x*y*u.diff(x, y) + y**2*u.diff(y, 2),
    u.diff(x, y) + y*ux, u.diff(x, 2) - x**2*u.diff(y, 2) - ux/x]


@pytest.mark.parametrize('case', range(len(SECOND_ORDER)))
def test_second_order(case: int) -> None:
    equation = SECOND_ORDER[case]
    _agree(_call('pdsolve_second_order', equation, u), pdsolve_second_order(equation, u), equation, u)


# ---------------------------------------------------------------------------
# separation of variables

LAPLACE_POLAR = polar.diff(r, 2) + polar.diff(r)/r + polar.diff(th, 2)/r**2
SEPARATED: list[tuple[Expr, AppliedUndef, str]] = [
    (wt - k*w.diff(x, 2), w, 'product'), (LAPLACE_POLAR, polar, 'product'),
    (v3.diff(x, 2) + v3.diff(y, 2) + v3.diff(z, 2), v3, 'product'), (u.diff(x, y) + u, u, 'product'),
    (wx**2 + wt, w, 'sum'), (wx**2 + w, w, 'sum')]


@pytest.mark.parametrize('case', range(len(SEPARATED)))
def test_separate_variables(case: int) -> None:
    equation, f, kind = SEPARATED[case]
    expected = separate_variables(equation, f, kind)
    shown = NONE if expected is None else Tuple(
        expected.ansatz, Tuple(*expected.functions), Tuple(*expected.constants), Tuple(*expected.equations))
    assert str(_call('separate_variables', equation, f, Symbol(kind))) == str(shown)


def test_separate_variables_unknown_kind() -> None:
    _raises(lambda: separate_variables(wt - wx, w, 'quotient'), ValueError)
    _raises(lambda: _call('separate_variables', wt - wx, w, Symbol('quotient')), ValueError)


PRODUCTS: list[Case] = [
    (wt - k*w.diff(x, 2), w), (w.diff(t, 2) - c**2*w.diff(x, 2), w), (wt - w.diff(x, 2) - w, w),
    (LAPLACE_POLAR, polar), (u.diff(x, y) + u, u)]


@pytest.mark.parametrize('case', range(len(PRODUCTS)))
def test_product_solutions(case: int) -> None:
    equation, f = PRODUCTS[case]
    expected = product_solutions(equation, f)
    found = _solutions(_call('product_solutions', equation, f))
    assert len(found) == len(expected), (found, expected)
    for one, other in zip(found, expected):
        assert one.lhs == other.lhs and _same(one.rhs, other.rhs), (one, other)


# ---------------------------------------------------------------------------
# Charpit's method, the front end, the helpers

CHARPIT: list[Expr] = [ux*uy - x*y, x*y*ux + ux*uy + uy*y - y*u, x*ux**2 + y*uy**2 - u, ux**2 + uy**2 - u**2,
                       ux**2 + uy**2 - u, ux*uy - u]


@pytest.mark.parametrize('case', range(len(CHARPIT)))
def test_complete_integral(case: int) -> None:
    equation = CHARPIT[case]
    expected = complete_integral(equation, u)
    found = _call('complete_integral', equation, u)
    assert isinstance(expected, Eq) and isinstance(found, Eq), (found, expected)
    assert found.lhs == expected.lhs == u
    if not _same(found.rhs, expected.rhs):
        # (the first integrals come in an order which depends on time limits, and a complete integral is not
        # unique: another one must be proved by the Python check and have both constants)
        assert {Symbol('a'), Symbol('b')} <= found.rhs.free_symbols
        assert check_complete_integral(equation, u, found), (found, expected)


def test_common_factors_taken_out_of_the_complete_integral() -> None:
    found = _call('complete_integral', ux**2 + uy**2 - u, u)
    assert isinstance(found, Eq)
    assert str(found.rhs) == '(a*y + b + x)**2/(4*(a**2 + 1))'


FRONT_END: list[Case] = [
    (wt + c*wx, w), (ux*uy - u, u), (u.diff(x, 2) - u.diff(y, 2), u), (x**2*u.diff(x, 2) - y**2*u.diff(y, 2), u),
    (wt - w.diff(x, 2), w), (ux + uy + u.subs(y, 0), u)]


@pytest.mark.parametrize('case', range(len(FRONT_END)))
def test_pdsolve(case: int) -> None:
    equation, f = FRONT_END[case]
    _agree(_call('pdsolve', equation, f), pdsolve(equation, f), equation, f)


def test_pdsolve_with_conditions() -> None:
    ics: dict[Expr, Expr] = {w.subs(t, 0): sin(x)}
    (expected,) = pdsolve(wt + c*wx, w, ics=ics)
    (found,) = _solutions(_call('pdsolve', wt + c*wx, w, _conditions(ics)))
    assert found.lhs == expected.lhs and _same(found.rhs, expected.rhs)
    # data for a nonlinear equation and for one of order two are refused
    for equation in (wt + wx**2, wt - w.diff(x, 2)):
        _raises(lambda: pdsolve(equation, w, ics=ics), NotImplementedError)
        _raises(lambda: _call('pdsolve', equation, w, _conditions(ics)), NotImplementedError)


def test_isolated_root() -> None:
    cases: list[tuple[Expr, Symbol, bool]] = [
        (x + 4*(-y)**Rational(3, 2)/3 - s, y, False), (y**2 + y - s, y, False), (s**2 - x, s, True),
        (s**3 - x, s, True), (s**Rational(1, 3) - x, s, True), (2*exp(3*s) - x, s, True)]
    for e, v, injective in cases:
        expected = _optional(isolated_root(e, v, injective=injective))
        assert str(_call('isolated_root', e, v, YES if injective else NO)) == str(expected)
