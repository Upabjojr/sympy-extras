"""The fixes of sympy/sympy#32061 (polynomials) and sympy/sympy#32063
(inequalities, domains of definition) in the Rust port: the Python
regression tests with the functions of the port in the place of the Python
ones, and the two compared on the same inputs."""
from __future__ import annotations

import random
from fractions import Fraction
from types import ModuleType
from typing import Any, Callable

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.assumptions.tests import test_sympy_issue_32063 as solve_tests
from sympy_extras.core import Eq, Expr, Integer, Ne, Rational, Symbol, Tuple, oo, pi, sqrt, true, false
from sympy_extras.core.expr import to_expr
from sympy_extras.core.function import expand
from sympy_extras.functions import Abs, asin, log, tan
from sympy_extras.integrals.tests import test_sympy_issue_32063 as integral_tests
from sympy_extras.polys import complexrootof, polytools, rootisolation
from sympy_extras.polys.cad.qe import quantifier_elimination
from sympy_extras.polys.tests import test_polys_dump_32061 as poly_tests
from sympy_extras.sets import Reals
from sympy_extras.solvers.domainrule import lost_conditions, pieces_by_domain_rule
from sympy_extras.solvers.inequalities import solve_inequality
from sympy_extras.solvers.solveset import solveset
from sympy_extras.solvers.tests import test_sympy_issue_32063 as solver_tests
from sympy_extras.solvers.transcendental import solve_transcendental

from .conftest import load
from .test_known_bugs_agree import _definite
from .test_ported_regressions_agree import _pieces, _solve, _solve_inequality, _solve_transcendental

rc = load("sympy_extras_rs.core")
x, y, z, n = (Symbol(name) for name in 'xyzn')


def _lost(relation: Any, real: Any) -> Any:
    return list(rc.logic_call('domainrule', [Symbol('lost_conditions'), relation, Tuple(*real)]).args)


def _solveset(relation: Any, v: Any, domain: Any) -> Any:
    return rc.logic_call('transcendental', [Symbol('solveset'), relation, v, domain])


def _polytools(name: str) -> Callable[..., Any]:
    def call(*args: Any) -> Any:
        first, gens = args[0], list(args[1:])
        items = [to_expr(e) for e in first] if isinstance(first, (list, tuple)) else [to_expr(first)]
        if name == 'gcd':
            items, gens = [to_expr(first), to_expr(args[1])], list(args[2:])
        return rc.polytools_call(name, items, gens)
    return call


def _factors_product(name: str) -> Callable[..., Any]:
    """``sqf`` and ``factor`` of the Python tests, by the list of the port."""
    def call(e: Any) -> Any:
        c, factors = rc.polytools_call(name, [e], [])
        return poly_tests._product(c, factors)
    return call


def _rootof(f: Any, index: int, v: Any = None, radicals: bool = True) -> Any:
    return rc.logic_call('rootof', [f, Integer(index), Integer(0) if v is None else v, true if radicals else false])


def _all_roots(f: Any, v: Any = None, radicals: bool = True) -> Any:
    return list(rc.logic_call('all_roots', [f, Integer(0) if v is None else v, true if radicals else false]).args)


def _text(f: Callable[[], Any]) -> str:
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    return str(list(found)) if isinstance(found, (list, tuple)) else str(found)


#: the tests of a module, with the functions of the port which they call
KNOWN: list[tuple[ModuleType, dict[str, Any]]] = [
    (solve_tests, {'solve': _solve}),
    (solver_tests, {'solve_inequality': _solve_inequality, 'lost_conditions': _lost,
                    'pieces_by_domain_rule': _pieces, 'solveset': _solveset,
                    'solve_transcendental': _solve_transcendental}),
    (integral_tests, {'definite_integral': _definite}),
    (poly_tests, {'sqf_list': _polytools('sqf_list'), 'factor_list': _polytools('factor_list'),
                  'sqf': _factors_product('sqf_list'), 'gcd': _polytools('gcd'), 'gcd_list': _polytools('gcd_list'),
                  'lcm_list': _polytools('lcm_list'), 'cancel': _polytools('cancel'), 'rootof': _rootof,
                  'all_roots': _all_roots}),
]
#: a Poly among the statements (the statements of the port are expressions), the numbers of a Python function only
NOT_COMPARED: set[str] = {'test_IA10_polynomial_beside_a_relation'}
CASES: list[tuple[ModuleType, dict[str, Any], str]] = [
    (module, functions, name) for module, functions in KNOWN for name in sorted(dir(module))
    if name.startswith('test_') and name not in NOT_COMPARED]


@pytest.mark.parametrize('case', range(len(CASES)), ids=[name[5:] for _, _, name in CASES])
def test_known(case: int, monkeypatch: pytest.MonkeyPatch) -> None:
    module, functions, name = CASES[case]
    for key, function in functions.items():
        monkeypatch.setattr(module, key, function)
    getattr(module, name)()


# ---------------------------------------------------------------------------
# polynomials

def test_square_free_decompositions() -> None:
    k = Symbol('k', integer=True)
    cases: list[Expr] = [
        (x**2 - 1)*(x - 1), (x**2 - 1)**2*(x - 1)**2, (x**2 - 1)*(x**2 - x), (x**2 - y**2)*(x - y)*(y + 1),
        (1 - x)*(x**2 - 1), sqrt(x - 1)*sqrt(x - 2), x**n*(x + 1)**n, x**k*(x + 1)**k, sqrt(x)*sqrt(y),
        (2*x - 2)*(3*x - 3)**2, (x/2 - y)*(x - 2*y), (x - 1)**-2*(x**2 - 1), 3*(x + 1)**k*(x + 1), x*(x*y)**2*(x*y*z)**3]
    for e in cases:
        assert _text(lambda: rc.polytools_call('sqf_list', [e], [])) == _text(lambda: polytools.sqf_list(e)), e


def _report(e: Expr, gens: list[Symbol]) -> str:
    c, factors = polytools.Poly(e, *gens).sqf_list()
    return ' '.join([str(c)] + ['(%s, %d)' % (g, k) for g, k in factors])


def test_square_free_decompositions_with_parameters() -> None:
    rng = random.Random(32061)
    cases: list[Expr] = [expand((x + 1)*(x - y)**2/2), expand((2*x + 3*y)*(x - y)**2*(5*x - y**2 + 1)**3/7),
                         expand((3 - 3*y)*(x + y)**2/7), expand((x + 1)*(x - y)**2)]
    for _ in range(25):
        def linear() -> Expr:
            return Rational(rng.randint(1, 4), rng.randint(1, 3))*x + rng.randint(-3, 3)*y + rng.randint(-3, 3)
        cases.append(expand(Rational(rng.randint(1, 5), rng.randint(1, 5))*linear()*linear()**2*linear()))
    for e in cases:
        assert rc.poly_report(e, e, [x])['sqf_list'] == _report(e, [x]), e
    for e in [expand((x + y)*(x - y*z)**2)/3, expand((z*x + y)**2*(x - z))/5]:
        assert rc.poly_report(e, e, [x, y])['sqf_list'] == _report(e, [x, y]), e


def test_wang_with_common_images() -> None:
    # (the primes above the Mignotte bound modulo which the images have a common root)
    rng = random.Random(6)
    cases = [(131, -2, 2), (196, -3, 3), (578, -2, 3), (573, 3, 3), (1348, -3, 3)] \
        + [(rng.randint(100, 1500), rng.randint(-3, 3), rng.randint(2, 5)) for _ in range(30)]
    for c, g, k in cases:
        f = expand((x - c)*(x**2 + g*x + k + y**2))
        assert _text(lambda: rc.polytools_call('factor_list', [f], [])) == _text(lambda: polytools.factor_list(f)), f


def test_gcds() -> None:
    h = 5000*x + 5001*y + 1
    g = expand(h*(x + 1))
    for a, b in ((-h, g), (g, -h), (h, -g), (-g, -h), (-5000*x - 5001, expand((5000*x + 5001)*(x + 1)))):
        assert _polytools('gcd')(a, b) == polytools.gcd(a, b), (a, b)
    lists: list[list[Any]] = [[-2], [-x], [Rational(-1, 2)], [], [2 - 2*x], [-x/2], [x, -x**2], [-x - y]]
    for name in ('gcd_list', 'lcm_list'):
        for items in lists:
            assert _polytools(name)(items) == getattr(polytools, name)(items), (name, items)


def test_real_roots_in_an_interval() -> None:
    port = load('sympy_extras_rs.polys.rootisolation')
    polynomials = [[1, -2], [1, -5, 6], [1, 0, -2], [1, -6, 11, -6]]
    points = [None] + [Fraction(p, 2) for p in range(-3, 9)]
    for coefficients in polynomials:
        f = [Fraction(c) for c in coefficients]
        for a in points:
            for b in points:
                assert port.dup_count_real_roots(f, a, b) == rootisolation.dup_count_real_roots(f, a, b), (f, a, b)


def test_roots_of_composite_polynomials() -> None:
    quartic = x**4 - 32*x**2 + 1280
    for f in [expand(quartic*(x**5 - x - 21)), (x**2 + 1)*(x**2 + 4), expand((x**4 - 4*x**2 + 16)*(x**3 - 8*x - 16)),
              expand((4*x**5 - 2*x + 1)*(x - 3)), expand((x**5 - 32*x - 32)*(x**2 - 12)), quartic]:
        for radicals in (True, False):
            assert _text(lambda: _all_roots(f, radicals=radicals)) \
                == _text(lambda: complexrootof.all_roots(f, radicals=radicals)), (f, radicals)


# ---------------------------------------------------------------------------
# relations and their domains

RELATIONS: list[Any] = [
    1/x < 1 + 1/x, 2/x + 1 > 2/x, sqrt(x) + x > sqrt(x) - 1, log(x) < log(x) + 1, asin(x) >= asin(x), tan(x) < oo,
    tan(x) > -oo, log(x) < oo, sqrt(x) > -oo, 1/x < oo, Eq(1/x, oo), Ne(1/x, oo), oo > log(x), -oo < sqrt(x), log(x) > oo,
    1/x > 1, log(x) < 2*log(x), x**2 < 1, 1/(x - pi) > 1/(x - pi) - 1, 1/(x**2 - 1) <= 1/(x**2 - 1) + 3,
    Ne(1/(x - 1) + 2, 1/(x - 1)), Eq(sqrt(x) + x, sqrt(x) + 2), Eq(1/x + x, 1/x - 1), x*(1/x + 1) > 0, x*(1/x + 1) >= y,
    x*(y/x - 1) < 0, Eq(x*(2/x - 1), y), x/y**2 > 1, x < x*(2/x - 1), Abs(x)/x >= 1, log(x) + 1/x > log(x) - 1]


@pytest.mark.parametrize('case', range(len(RELATIONS)), ids=[str(e) for e in RELATIONS])
def test_relations(case: int) -> None:
    relation = RELATIONS[case]
    assert _lost(relation, [x]) == lost_conditions(relation, {x})
    assert _text(lambda: _solve_inequality(relation, x)) == _text(lambda: solve_inequality(relation, x))
    assert _text(lambda: _solveset(relation, x, Reals)) == _text(lambda: solveset(relation, x, Reals))
    if relation.free_symbols == {x}:
        assert _text(lambda: _solve(relation, x)) == _text(lambda: solve(relation, x))
        assert _text(lambda: _solve_transcendental(relation, x)) == _text(lambda: solve_transcendental(relation, x))
    for formula in (relation, relation | (x > 5), relation & (x < 3), ~relation | (x < -5)):
        for rule in ('formula', 'branch'):
            assert _text(lambda: _pieces(formula, rule, [x])) \
                == _text(lambda: pieces_by_domain_rule(formula, rule, {x})), (formula, rule)


def test_coefficients_of_known_sign() -> None:
    for assumption in ('positive', 'negative', 'extended_positive', 'extended_negative', 'nonnegative', 'nonzero', 'real'):
        p = Symbol('p', **{assumption: True})
        for relation in (p*x > 1, -p*x >= 1, x/p < 2, x/p**2 > 1, Eq(p*x, 1), Ne(p*x, 1), x*(p/x - 1) < 0):
            assert _text(lambda: _solve_inequality(relation, x)) == _text(lambda: solve_inequality(relation, x)), relation


def test_cad_reads_the_sides_as_written() -> None:
    for formula in (1/x < 1 + 1/x, x*(1/x + 1) > 0, x**2 + 1 > x, (x + 1)**2 > x*(x + 2), sqrt(x)**4 > 1,
                    (x > 0) & (1/x > 1/x - 1)):
        assert _text(lambda: rc.qe_call('quantifier_elimination', formula, [], None, None, True)) \
            == _text(lambda: quantifier_elimination(formula, [])), formula
