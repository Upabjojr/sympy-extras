"""Wave 29 in the Rust port against the Python: the cases of polynomial
systems with parameters over the complex numbers (``parametric_cases``,
solvers round, task PC), the cases and the counts of real parameters
(``cylindrical_cases``, ``cylindrical_counts``,
``real_solution_classification``, task PR) and the parametric optima
written with them. The inputs are those of ``test_solvers_round_PC.py``,
``test_solvers_round_PR.py``, ``test_parametric_native.py`` and of the
docstrings; the Python tests themselves, which check the cases at values of
the parameters, are run with the functions of the port too."""
from __future__ import annotations

import inspect
import random
from types import ModuleType
from typing import Callable, Final, Iterable, Optional, Sequence, Union

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanLike, false, to_boolean
from sympy_extras.core.relational import Eq
from sympy_extras.calculus.optimization import maximize_parametric, minimize_parametric
from sympy_extras.polys.cad import cylindrical as cy
from sympy_extras.polys.cad.indexedroot import IndexedRoot, indexed_root
from sympy_extras.polys.cad.qe import QuantifierSpec
from sympy_extras.polys.cad.tests import test_solvers_round_PR as known_real
from sympy_extras.sets.sets import Set
from sympy_extras.solvers.parametric import ParametricCase, parametric_cases
from sympy_extras.solvers.rootclassification import real_solution_classification
from sympy_extras.solvers.tests import test_parametric_native as known_native
from sympy_extras.solvers.tests import test_solvers_round_PC as known_complex

from .conftest import load, stable_seed

rc = load("sympy_extras_rs.core")
a, b, c, d, e, f, p, q, s, t, x, y, z = [Symbol(name) for name in 'abcdefpqstxyz']
NONE: Final[Symbol] = Symbol('NONE')

Cases = list[tuple[Boolean, Set]]
Counts = list[tuple[Boolean, Optional[int]]]


# ---------------------------------------------------------------------------
# the functions of the port, with the signatures of the Python

def _exprs(node: Basic) -> list[Expr]:
    found: list[Expr] = []
    for argument in node.args:
        assert isinstance(argument, Expr)
        found.append(argument)
    return found


def _parametric_cases(equations: Iterable[Expr], unknowns: Sequence[Symbol],
                      parameters: Optional[Sequence[Symbol]] = None, inequations: Iterable[Expr] = (),
                      radicals: bool = True) -> list[ParametricCase]:
    found: Basic = rc.logic_call('parametric_cases', [
        Tuple(*equations), Tuple(*unknowns), false if parameters is None else Tuple(*parameters),
        Tuple(*inequations), Integer(int(radicals))])
    cases: list[ParametricCase] = []
    for case in found.args:
        condition, solutions, chain, systems = case.args
        assert isinstance(condition, Boolean)
        cases.append(ParametricCase(condition, solutions if isinstance(solutions, Set) else None, _exprs(chain),
                                    [_exprs(system) for system in systems.args]))
    return cases


def _with_own_variables(solutions: Set) -> Set:
    """The set with the bound variable of each root object the dummy of the
    Python of that name, for the comparisons of the tests."""
    rule: dict[Basic, Basic] = {}
    for root in solutions.atoms(IndexedRoot):
        polynomial, variable, index = root.args
        assert isinstance(polynomial, Expr) and isinstance(variable, Symbol) and isinstance(index, Integer)
        rule[root] = indexed_root(polynomial, variable, index.p)
    changed = solutions.xreplace(rule)
    assert isinstance(changed, Set)
    return changed


def _cylindrical_cases(formula: BooleanLike, parameters: Sequence[Symbol], unknowns: Sequence[Symbol],
                       method: Optional[str] = None, partial: bool = True, quantifiers: QuantifierSpec = (),
                       radicals: bool = False) -> Cases:
    found: Cases = rc.cylindrical_call('cylindrical_cases', to_boolean(formula), list(parameters), list(quantifiers),
                                       list(unknowns), method, partial, radicals)
    return [(condition, _with_own_variables(solutions)) for condition, solutions in found]


def _cylindrical_counts(formula: BooleanLike, parameters: Sequence[Symbol], unknowns: Sequence[Symbol],
                        method: Optional[str] = None, partial: bool = True,
                        quantifiers: QuantifierSpec = ()) -> Counts:
    found: Counts = rc.cylindrical_call('cylindrical_counts', to_boolean(formula), list(parameters),
                                        list(quantifiers), list(unknowns), method, partial)
    return found


def _real_solution_classification(system: Sequence[Union[Boolean, Expr]], unknowns: Sequence[Symbol],
                                  parameters: Optional[Sequence[Symbol]] = None) -> Counts:
    extra = [] if parameters is None else [Tuple(*parameters)]
    found: Basic = rc.logic_call('eigen', [Symbol('real_solution_classification'), Tuple(*system), Tuple(*unknowns),
                                           *extra])
    counts: Counts = []
    for pair in found.args:
        condition, count = pair.args
        assert isinstance(condition, Boolean)
        counts.append((condition, count.p if isinstance(count, Integer) else None))
    return counts


def _shown(cases: Sequence[ParametricCase]) -> list[tuple[str, str, str, str]]:
    return [(str(case), str(case.equations), str(case.systems), str(case.as_formula())) for case in cases]


def _outcome(call: Callable[[], object]) -> str:
    """The result as text, or the name of the exception; what is missing in
    the port is no answer."""
    try:
        return str(call())
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__


# ---------------------------------------------------------------------------
# the Python regression tests with the functions of the port

def _tests(module: ModuleType) -> list[tuple[ModuleType, str]]:
    return [(module, name) for name, value in vars(module).items()
            if name.startswith('test_') and inspect.isfunction(value) and value.__module__ == module.__name__]


KNOWN: list[tuple[ModuleType, str]] = _tests(known_complex) + _tests(known_native) + _tests(known_real)


@pytest.mark.parametrize('module, name', KNOWN, ids=[name for _, name in KNOWN])
def test_known(module: ModuleType, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if module is known_real:
        monkeypatch.setattr(module, 'cylindrical_cases', _cylindrical_cases)
        monkeypatch.setattr(module, 'cylindrical_counts', _cylindrical_counts)
        monkeypatch.setattr(module, 'real_solution_classification', _real_solution_classification)
    else:
        monkeypatch.setattr(module, 'parametric_cases', _parametric_cases)
    vars(module)[name]()


# ---------------------------------------------------------------------------
# the systems over the complex numbers

SYSTEMS: list[tuple[list[Expr], list[Symbol], list[Expr]]] = [
    ([a*x - b], [x], []),
    ([a*x - b], [x], [b]),
    ([a*x - b], [x], [x]),
    ([a*x**2 + b*x + c], [x], []),
    ([(a**2 - 1)*x - (a - 1)], [x], []),
    ([x*(x - a)], [x], []),
    ([x**2 - a], [x], [x - 1]),
    ([a*x + y - 1, x + a*y - 1], [x, y], []),
    ([x**2 - a, x*y - b], [x, y], []),
    ([a*x*y - 1, x - b*y], [x, y], []),
    ([x*y - a], [x, y], []),
    ([s - (y + 1)*x, s - (x + 1)*y], [x, y], []),
    ([a*x + y + z - 1, x + a*y + z - 1, x + y + a*z - 1], [x, y, z], []),
    ([x**2 + y**2 + z**2 - 1, x + y + z - a], [x, y, z], []),
    ([x**2 + y**2 - a, x - y - b], [x, y], []),
    ([a*x + b*y + c*z - d], [x, y, z], []),
    ([a*x + b*y - c, d*x + e*y - f], [x, y], []),
    ([x**2 + a*x + b, x**2 + c*x + d], [x], []),
    ([-3*a*x*y - 6*x*y + 1, a*x*y - 2*a*x + a*y - x*y - x - y], [x, y], []),
    ([-x*y - 3*y - 2, 2*a*x**2 - x**2 - x*y], [x, y], []),
    ([x**3 + p*x + q], [x], []),
    ([x**3 - a], [x], []),
    ([a*x**3 + b*x**2 + x - 1], [x], []),
    ([x**4 + p*x + q], [x], []),
    ([x**4 + a*x**2 + b], [x], []),
    ([x**4 + x**3 + a*x + b], [x], []),
    ([x**5 + a*x + 1], [x], []),
    ([a*x**3 + x - 1, a**2 - a], [x], []),
    ([x**5 - x - a, a - 1], [x], [])]


@pytest.mark.parametrize('index', range(len(SYSTEMS)))
def test_systems_with_parameters(index: int) -> None:
    equations, unknowns, inequations = SYSTEMS[index]
    for radicals in (True, False):
        assert _outcome(lambda: _shown(_parametric_cases(equations, unknowns, None, inequations, radicals))) == \
            _outcome(lambda: _shown(parametric_cases(equations, unknowns, None, inequations, radicals))), equations


def test_given_parameters() -> None:
    # the order of the parameters is that of the Gröbner bases of their equations; a symbol which is not given is
    # a parameter after them
    for parameters in ([a, b], [b, a], [b], [b, x], [c, a]):
        assert _shown(_parametric_cases([a*x - b, x**2 - a], [x], parameters)) == \
            _shown(parametric_cases([a*x - b, x**2 - a], [x], parameters)), parameters


# ---------------------------------------------------------------------------
# real parameters

FORMULAS: list[tuple[BooleanLike, list[Symbol], list[Symbol]]] = [
    (Eq(x**2, a), [a], [x]),
    (x**2 <= a, [a], [x]),
    (x**2 < a, [a], [x]),
    (Eq(a*x, 1), [a], [x]),
    (Eq(a*x**2 + b*x + c, 0), [a, b, c], [x]),
    (Eq(a*x**2 + x + 1, 0), [a], [x]),
    (Eq(x**2 + y**2, 1) & Eq(y, a*x + b), [a, b], [x, y]),
    (Eq(x**3 + a*x + 1, 0), [a], [x]),
    (Eq(x**3 - 3*x, a), [a], [x]),
    (Eq(x**3 + p*x + q, 0), [p, q], [x]),
    (Eq((a**2 - 1)*x, a - 1), [a], [x]),
    (Eq((x**2 - a)*(x - b), 0), [a, b], [x]),
    ((x**2 + y**2 <= 1) & (y >= a*x), [a], [x, y]),
    (x**2 + y**2 <= a, [a], [x, y]),
    (x**2 + y**2 < a, [a], [x, y]),
    (Eq(x, y) & Eq(x**2 + y**2, a), [a], [x, y]),
    (Eq(x**3, a), [a], [x]),
    (Eq(x**4, a), [a], [x]),
    (Eq(x**4 + a, 0), [a], [x]),
    (Eq(x**4 + a*x**2 + 1, 0), [a], [x]),
    (Eq(x**6 + a*x**3 + 1, 0), [a], [x]),
    (Eq(x**4 - a*x**2 + b, 0), [a, b], [x]),
    (Eq(a*x**6 - b, 0), [a, b], [x]),
    (((Eq(a, 1) | Eq(a, 5)) & Eq((x - a)*(x + a - 6), 0)) | (Eq(a, 3) & (x > 0) & (x < 2)), [a], [x]),
    (Eq(x**2, 2), [], [x]),
    ((x**2 < 2) & (y > x), [], [x, y]),
    (x**2 < 0, [], [x])]


@pytest.mark.parametrize('index', range(len(FORMULAS)))
def test_cases_and_counts_of_real_parameters(index: int) -> None:
    formula, parameters, unknowns = FORMULAS[index]
    for radicals in (False, True):
        assert _outcome(lambda: _cylindrical_cases(formula, parameters, unknowns, radicals=radicals)) == \
            _outcome(lambda: cy.cylindrical_cases(formula, parameters, unknowns, radicals=radicals)), formula
    assert _outcome(lambda: _cylindrical_counts(formula, parameters, unknowns)) == \
        _outcome(lambda: cy.cylindrical_counts(formula, parameters, unknowns)), formula


def test_full_decompositions() -> None:
    # (without a lifting the stacks are all built)
    for formula, parameters, unknowns in FORMULAS[:6] + FORMULAS[15:20]:
        assert _outcome(lambda: _cylindrical_cases(formula, parameters, unknowns, partial=False)) == \
            _outcome(lambda: cy.cylindrical_cases(formula, parameters, unknowns, partial=False)), formula


def test_quantified_cases() -> None:
    quantifiers: list[tuple[str, Symbol]] = [('exists', y)]
    formula = Eq(y**2 + a*y, t)
    assert str(_cylindrical_cases(formula, [a], [t], quantifiers=quantifiers)) == \
        str(cy.cylindrical_cases(formula, [a], [t], quantifiers=quantifiers)) == '[(True, Interval(-a**2/4, oo))]'
    assert str(_cylindrical_counts(formula, [a], [t], quantifiers=quantifiers)) == \
        str(cy.cylindrical_counts(formula, [a], [t], quantifiers=quantifiers))


def test_errors() -> None:
    for parameters, unknowns in (([a], []), ([a], [y]), ([x], [a, x])):
        formula = Eq(x**2, a)
        assert _outcome(lambda: _cylindrical_cases(formula, parameters, unknowns)) == \
            _outcome(lambda: cy.cylindrical_cases(formula, parameters, unknowns)), (parameters, unknowns)


def test_descriptions_with_radicals() -> None:
    formulas: list[BooleanLike] = [x**3 <= y, x**4 + y*x**2 + 1 < 0, (y**3 - 3*y + x > 0) & (x > 1),
                                   (x**2 + y**2)*((x - 3)**2 + y**2 - 1) <= 0, x**4 - y*x**2 <= 0]
    for formula in formulas:
        for radicals in (False, True):
            found: Basic = rc.cylindrical_call('cylindrical_formula', formula, [y, x], [], [], None, True, radicals)
            assert str(found) == str(cy.cylindrical_formula(formula, [y, x], radicals=radicals)), formula
            found = rc.cylindrical_call('cylindrical_set', formula, [y, x], [], [], None, True, radicals)
            assert str(found) == str(cy.cylindrical_set(formula, [y, x], radicals=radicals)), formula


@pytest.mark.parametrize('seed', range(25))
def test_random_cases(seed: int) -> None:
    rng = random.Random(stable_seed('wave29-parametric', seed))
    coefficient: Callable[[], Expr] = lambda: rng.choice([a, b, a + 1, a*b, a - b, Integer(1), Integer(-2), Integer(0)])
    degree = rng.randint(1, 3)
    polynomial: Expr = x**degree*rng.choice([a, Integer(1), a - 1])
    for k in range(degree):
        polynomial = polynomial + coefficient()*x**k
    formula = Eq(polynomial, 0) if rng.random() < 0.7 else polynomial <= 0
    assert _outcome(lambda: _cylindrical_cases(formula, [a, b], [x], radicals=True)) == \
        _outcome(lambda: cy.cylindrical_cases(formula, [a, b], [x], radicals=True)), formula
    assert _outcome(lambda: _cylindrical_counts(formula, [a, b], [x])) == \
        _outcome(lambda: cy.cylindrical_counts(formula, [a, b], [x])), formula


def test_classification_of_the_real_solutions() -> None:
    systems: list[tuple[list[Union[Boolean, Expr]], list[Symbol]]] = [
        ([x**2 + y**2 - 1, y - a*x - b], [x, y]), ([x**3 - a*x + 1, x > 0], [x]),
        ([y - x**2 - a, x - y**2 - a], [x, y]), ([x**2 + y**2 - a], [x, y]), ([x**4 + a*x**2 + b], [x])]
    for system, unknowns in systems:
        assert str(_real_solution_classification(system, unknowns)) == \
            str(real_solution_classification(system, unknowns)), system
    assert str(_real_solution_classification([x**2 - a*b], [x], [b, a])) == \
        str(real_solution_classification([x**2 - a*b], [x], [b, a]))


def test_parametric_optima() -> None:
    # the cases of one formula are joined: a <= 1 became a < 1 with the value of a >= 1 at a = 1
    region = (x >= 0) & (x <= 1)
    for name, optimum, function, condition in (
            ('minimize_parametric', minimize_parametric, a*x - x**2, region),
            ('maximize_parametric', maximize_parametric, a*x, region),
            ('minimize_parametric', minimize_parametric, x, Eq(x**2, a)),
            ('minimize_parametric', minimize_parametric, Rational(1, 2)*x**2 - a*x, region)):
        found: Basic = rc.logic_call('calculus', [Symbol(name), function, condition, NONE, Tuple(a)])
        assert [str(tuple(case.args)) for case in found.args] == \
            [str(tuple(case)) for case in optimum(function, condition, parameters=[a])], function
