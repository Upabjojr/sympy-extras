"""The Rust port of the fixes of the known bugs (issues 75 and 77 of
sympy-extras, the lists reported to SymPy): the Python regression tests,
which check the answers by substitution or numerically, with the functions
of the port in the place of the Python ones, and the port against the
Python on the inputs of the tests which use methods."""
from __future__ import annotations

import importlib
import random
import re
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.summations import summation
from sympy_extras.core import (Eq, Expr, Function, I, Integer, Rational, Symbol, Tuple, cbrt, diff, oo, order, root,
                               sqrt, srepr)
from sympy_extras.core.expr import to_expr
from sympy_extras.functions import (betainc, binomial, cos, cosh, cot, exp, jacobi, log, sin, tan, tanh)
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.meijerint import meijerint_inversion
from sympy_extras.matrices import ExprMatrix
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.polytools import Poly, factor
from sympy_extras.polys.rings import PolyRing
from sympy_extras.printing.latex import latex
from sympy_extras.printing.pretty import pretty
from sympy_extras.sets import Complexes, Integers, Reals
from sympy_extras.solvers.dsolve import dsolve
from sympy_extras.solvers.solveset import solveset

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x, y, z, a, b, c, n, N, k, t = (Symbol(name) for name in 'x y z a b c n N k t'.split())


def _or_none(found: Any) -> Any:
    return None if str(found) == 'NONE' else found


def _items(given: Any) -> list[Any]:
    if given is None:
        return []
    return list(given) if isinstance(given, (list, tuple)) else [given]


def _text(f: Callable[[], Any]) -> str:
    """The result as text, the numbers of the dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+)(_indefinite)?_?\d+\b', r'\1', str(found))


def _matrix(m: ExprMatrix) -> Tuple:
    return Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))


def _read(found: Any) -> ExprMatrix:
    return ExprMatrix(int(found.args[0]), int(found.args[1]), list(found.args[2].args))


# ---------------------------------------------------------------------------
# the functions of the port

def _definite(f: Any, limits: Any, assumptions: Any = None) -> Any:
    v, lower, upper = limits
    return rc.logic_call('definite', [Symbol('integral'), to_expr(f), v, to_expr(lower), to_expr(upper),
                                      Tuple(*_items(assumptions)), Tuple()])


def _indefinite(f: Any, v: Any) -> Any:
    return rc.logic_call('indefinite', [Symbol('integral'), f, v, Symbol('True')])


def _mellin(f: Any, v: Any, s: Any) -> Any:
    found = _or_none(rc.logic_call('mellin', [Symbol('transform'), f, v, s]))
    return None if found is None else SimpleNamespace(transform=found.args[0], strip=(found.args[1], found.args[2]),
                                                      condition=found.args[3])


def _inversion(f: Any, v: Any, u: Any) -> Any:
    found = _or_none(rc.logic_call('meijerint', [Symbol('inversion'), f, v, u]))
    return None if found is None else tuple(found.args)


def _risch(f: Any, v: Any) -> Any:
    return rc.logic_call('risch_integrate', [f, v])


def _apart(f: Any, v: Any, full: bool = False) -> Any:
    return rc.polytools_call('apart_full' if full else 'apart', [f], [v])


def _solveset(relation: Any, v: Any, domain: Any) -> Any:
    return rc.logic_call('transcendental', [Symbol('solveset'), relation, v, domain])


def _residue(e: Any, v: Any, at: Any) -> Any:
    return rc.logic_call('series', [Symbol('residue'), e, v, to_expr(at)])


def _dsolve(equation: Any, f: Any) -> list[Any]:
    return list(rc.logic_call('first_order', [Symbol('dsolve'), equation, f]).args)


def _solve(statements: Any, unknowns: Any = None, assumptions: Any = None, domain: Any = None) -> Any:
    return rc.logic_call('assume_solve', [
        Tuple(*_items(statements)), NONE if unknowns is None else Tuple(*_items(unknowns)), Tuple(*_items(assumptions)),
        NONE if domain is None else domain, Symbol('False'), Symbol('formula')])


def _solve_system(equations: Any, unknowns: Any) -> Any:
    found = _or_none(rc.logic_call('solve', [Symbol('system'), Tuple(*equations), Tuple(*unknowns)]))
    return None if found is None else [{u: v for u, v in s.args} for s in found.args]


def _factor(e: Any, extension: Any) -> Any:
    return rc.polytools_call('factor_ext', [e, Tuple(*extension)], [])


def _is_hermitian(m: ExprMatrix) -> bool:
    return str(rc.logic_call('decompositions', [Symbol('is_hermitian'), _matrix(m)])) == 'True'


def _ldl(m: ExprMatrix) -> Any:
    found = rc.logic_call('decompositions', [Symbol('ldl'), _matrix(m)])
    return _read(found.args[0]), _read(found.args[1])


def _inertia(m: ExprMatrix) -> tuple[int, ...]:
    return tuple(int(v) for v in rc.logic_call('decompositions', [Symbol('inertia'), _matrix(m)]).args)


def _order(e: Any, *at: Any) -> Any:
    return rc.logic_call('series', [Symbol('order'), to_expr(e), Tuple(*[Tuple(v, to_expr(p)) for v, p in at])])


def _summation(f: Any, limits: Any) -> Any:
    return rc.logic_call('summation', [to_expr(f), Tuple(*[to_expr(v) for v in limits])])


_INTEGRALS: dict[str, Any] = {'definite_integral': _definite, 'indefinite_integral': _indefinite, 'mellin_transform': _mellin,
                              'risch_integrate': _risch, 'apart': _apart, 'meijerint_inversion': _inversion,
                              'latex': rc.latex, 'pretty': rc.pretty}
_SOLVING: dict[str, Any] = {'solveset': _solveset, 'residue': _residue, 'dsolve': _dsolve}
_SYSTEMS: dict[str, Any] = {'solve': _solve, 'solve_system': _solve_system, 'factor': _factor}
_CORE: dict[str, Any] = {'is_hermitian': _is_hermitian, 'ldl': _ldl, 'inertia': _inertia, 'order': _order,
                         'indefinite_integral': _indefinite}


def _all(module: str, functions: dict[str, Any], names: str) -> list[tuple[str, str, dict[str, Any]]]:
    return [(module, 'test_' + name, functions) for name in names.split()]


CASES = (
    _all('integrals.tests.test_known_bugs_31275', _INTEGRALS,
         'trigonometric_over_linear finite_sum_term_by_term mellin_transform_of_pieces '
         'segments_which_end_on_a_branch_cut')
    + _all('integrals.tests.test_known_bugs_integrals', _INTEGRALS,
           'two_poles_which_coincide double_pole_in_the_range sign_of_a_divergence_over_a_reversed_range '
           'arctangent_of_a_reciprocal risch_with_powers_of_numbers apart_with_parameters_and_algebraic_numbers')
    + _all('integrals.tests.test_meijerint_inversion', _INTEGRALS, 'rational_functions_of_the_square_root')
    + _all('solvers.tests.test_known_bugs_solving', _SOLVING,
           'two_exponentials power_of_a_number_with_an_exponential_exponent real_equations_with_logarithms '
           'equations_without_solutions equations_in_the_cosine residue_at_a_pole_of_symbolic_order '
           'homogeneous_equation_with_a_square_root')
    + _all('solvers.tests.test_known_bugs_systems', _SYSTEMS,
           'integer_points_of_an_ellipse system_of_exponential_binomials factors_over_a_field_of_a_high_degree')
    + _all('core.tests.test_known_bugs_77', _CORE,
           'hermitian_with_hidden_zeros order_of_an_unbounded_oscillation antiderivatives_for_negative_x')
    + _all('solvers.tests.test_sympy_issue_31275_sweep_v216_v311', _SOLVING, 'wester_n15_n16_by_cases'))


@pytest.mark.parametrize('module, name, functions', CASES, ids=[name for _, name, _ in CASES])
def test_known(module: str, name: str, functions: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.' + module)
    for place, function in functions.items():
        if hasattr(known, place):
            monkeypatch.setattr(known, place, function)
    getattr(known, name)()


# ---------------------------------------------------------------------------
# the same answers as the Python

_two, _three = Integer(2), Integer(3)
_SETS: list[tuple[Any, Any, Any]] = [
    (Eq(Integer(5)**x - Integer(7)**x, 0), x, Complexes), (Eq(a**x - b**x, 0), x, Complexes),
    (Eq(x**z*y**z - 2, 0), z, Complexes), (Eq(_two**exp(x) + 2, 0), x, Complexes),
    (Eq(_two**exp(x) - a, 0), x, Complexes), (Eq(3*exp(2*x + 1) + 2*Integer(5)**(x - I), 0), x, Complexes),
    (Eq(log(x - 3) + log(x + 3), 0), x, Reals), (Eq(log(x - 1) - log(x + 1), 1), x, Reals),
    (Eq(log(exp(2*x) + 1) + log(1 - tanh(x)), log(_two)), x, Reals),
    (Eq(root(x + 1, 3) + root(x**2 - 2, 5) + 1, 0), x, Reals), (Eq(_three**cos(x), cos(x)**3), x, Reals),
    (Eq(_two**sin(x), sin(x) + 1), x, Reals), (abs(a*x + b) < 3, x, Reals), (a*x**2 <= 1, x, Reals),
    (abs(sin(t)*x) <= 2, x, Reals), (1 - x**2*(1 - cos(t)) > 0, x, Reals)]


@pytest.mark.parametrize('i', range(len(_SETS)))
def test_solution_sets(i: int) -> None:
    assert _text(lambda: _solveset(*_SETS[i])) == _text(lambda: solveset(*_SETS[i])), _SETS[i]


def test_integrals() -> None:
    # (atan(1/(x - c)) is checked by its values above: under load Python's time limit leaves one of its cases open)
    for f in (cos(2*x)/(3*x + 2), sin(x)*cos(3*x)/(2*x - 5), cosh(x)/(x + 4), sqrt(1/x)*log(x), x**a*log(x) + log(1/x)/x,
              Sum(sin(n*x), (n, 1, N)), 3*Sum(cos(n*x), (n, 0, N))):
        assert _text(lambda: _indefinite(f, x)) == _text(lambda: indefinite_integral(f, x)), f
    for f, limits, assumptions in ((x**(-2), (x, a, b), None), (-3/(2*x - c)**4, (x, 0, 1), None), (x**(-2), (x, a, b), a < 0),
                                   (exp(x)/x**2, (x, 0, b), None), (x**(-3), (x, 0, b), None),
                                   (1/((x - a)*(x - b)), (x, 0, 1), None),
                                   (log(z)/z**2, (z, -I, Integer(-1)), None)):
        assert _text(lambda: _definite(f, limits, assumptions)) == \
            _text(lambda: definite_integral(f, limits, assumptions)), (f, limits)
    p, q = Symbol('p', positive=True), Symbol('q', positive=True)
    for f in (1/(x + sqrt(x)), sqrt(x)/((x - p)*(x - q)), 1/(x + sqrt(x) + 1), (a - b)*sqrt(x)/(sqrt(x) + sqrt(p))/(x - q)):
        assert _text(lambda: _inversion(f, x, t)) == _text(lambda: meijerint_inversion(f, x, t)), f


def test_partial_fractions() -> None:
    for f in (1/((x**2 + a)*(x - I)), (x**4 + b)/((x + a)**2*(x - I)), 1/(a*x**2 + a*I*x)):
        assert _text(lambda: _apart(f, x)) == _text(lambda: apart(f, x)), f
    f = (x + I*a)/((x**2 + a)*(x - I))
    assert _text(lambda: _apart(f, x, True)) == _text(lambda: apart(f, x, full=True))


def test_dixon_sum() -> None:
    term = (-1)**k*binomial(a + b, a + k)*binomial(b + c, b + k)*binomial(c + a, c + k)
    for f in (term, 3*term, term*(-1)**k):
        assert _text(lambda: _summation(f, (k, -oo, oo))) == _text(lambda: summation(f, (k, -oo, oo))), f


def test_systems_and_differential_equations() -> None:
    f = Function('y')
    e = a*sqrt(x**2 + f(x)**2) + x*f(x).diff(x) - f(x)
    assert _text(lambda: _dsolve(e, f(x))) == _text(lambda: dsolve(e, f(x)))
    for g in (x**2 + y**2 + 3*x - 5, x**2/2 + y**2/3 - 5, x**2 + x*y - 3, x**2 + y**2 + 1):
        assert _text(lambda: _solve(Eq(g, 0), [x, y], domain=Integers)) == \
            _text(lambda: solve(Eq(g, 0), [x, y], domain=Integers)), g
    field = [sqrt(_two), I, cbrt(_two)]
    assert _factor(x**2 - 2, field) == factor(x**2 - 2, extension=field)


def test_derivatives() -> None:
    f, h = Function('f'), Function('h')
    j = Symbol('j', integer=True, positive=True)
    cases: list[tuple[Expr, tuple[Any, ...]]] = [
        (f(z, y), (y, z)), (f(z, y), (z, y)), (f(x, y), (y, x, y)), (f(x, y), ((y, n), x)), (f(x, y), (x, (y, n))),
        (a*h(x), (h(x),)), (h(x)**3, (h(x), 2)), (h(x)**3, ((h(x), 2),)), (h(x).diff(x)**2/2 - cos(h(x)), (h(x),)),
        (x*h(x) + h(y), (h(x), x)), (f(h(x)), (h(x),)), (Integral(h(x)**2, x, 0, 1), (h(x),)), (x**3, ((x, j),)),
        (x**3, ((x, 0),)), (x**3, ((x, -1),)), (x**3, ((x, Rational(1, 2)),)), (x**3, ((x, sqrt(_two)),))]
    for e, spec in cases:
        assert _text(lambda: rc.diff(e, *spec)) == _text(lambda: diff(e, *spec)), (e, spec)


def test_substitution_in_an_indefinite_integral() -> None:
    h = Function('h')
    for e, old, new in ((Integral(cos(x + y), x), y, x), (Integral(h(y)*x, x), h(y), x), (Integral(cos(x + y), x), y, a),
                        (Integral(exp(x**x + y), x), y, x)):
        assert _text(lambda: rc.subs(e, old, new)) == _text(lambda: e.subs(old, new)), e


def test_orders() -> None:
    for e in (1/sin(x), tan(x), x/sin(x), cot(x), 1/(1 + sin(x)), sin(x), 1/(2 + sin(x)), exp(sin(x)), x*cos(x)):
        assert _text(lambda: _order(e, (x, oo))) == _text(lambda: order(e, (x, oo))), e


def test_printers() -> None:
    f = Poly(x**2 - Rational(1, 2), x)
    g = PolyRing(QQ, ['x']).from_expr(f.as_expr())
    assert rc.latex(g) == latex(g) and rc.pretty(g) == pretty(g)
    for e in (f, Poly(a*x**2 + y, x), Function('f', nargs=2)(x, y), Function('f', nargs=(1, 2), real=True)(x)):
        assert rc.core_extra_call('srepr', e) == srepr(e)
    from sympy_extras.core import Float
    for p in (jacobi(n, Float(1.5), Float(2.5), x), betainc(a, y, Float(0.25), Float(0.5))):
        assert rc.latex(p, {'decimal_separator': 'comma'}) == latex(p, decimal_separator='comma')


def test_division_in_several_variables() -> None:
    pairs: list[tuple[Expr, Expr]] = [
        (x**2*y + a*x*y + 1, x*y + a), (a*x**2 + y, a*x + 1), (x**2 + y, 2*x + a), (x**2*y, a*x*y + x),
        (x**3*y**2/a + b*x, x*y - a*b), (x**2 + y**2, 2*x + y), (x**2*y + x*y**2 + y**2, x*y - 1), (x*y, Integer(0))]
    rng = random.Random(7)
    for _ in range(25):
        f, g = (sum((Integer(rng.randint(-5, 5) or 1)*x**rng.randint(0, 3)*y**rng.randint(0, 3) for _ in range(m)), Integer(0))
                for m in (5, 2))
        pairs.append((f, g))
    for f, g in pairs:
        expected = _text(lambda: ' '.join(map(str, Poly(f, x, y).div(Poly(g, x, y)))))
        assert re.sub('ERROR ', '', rc.poly_report(f, g, [x, y])['div']) == expected, (f, g)


def _eigenvalues(m: ExprMatrix) -> Any:
    return {v: int(j) for v, j in rc.logic_call('eigen', [Symbol('eigenvalues'), _matrix(m)]).args}


def test_eigenvalues_with_functions() -> None:
    s = sin(x)
    f, g = Function('f')(x), Function('g')(x)
    rows: list[list[list[Any]]] = [[[s**2, 0], [0, 1 - cos(x)**2]], [[s**2, 1], [0, 1 - cos(x)**2]], [[f, g], [g, f]],
                                   [[exp(x), x], [0, x]], [[s, 1], [0, sin(2*x)]]]
    for r in rows:
        m = ExprMatrix.from_rows(r)
        python: Optional[Any] = None
        try:
            python = m.eigenvals()
        except NotImplementedError:
            with pytest.raises(NotImplementedError):
                _eigenvalues(m)
            continue
        assert _eigenvalues(m) == python, m
    found = rc.logic_call('eigen', [Symbol('jordan_form'), _matrix(ExprMatrix.from_rows(rows[1]))])
    assert (_read(found.args[0]), _read(found.args[1])) == ExprMatrix.from_rows(rows[1]).jordan_form()
