"""The solvers round (tasks TE and SY with their hooks), sympy/sympy#32176
(groups A and B) and sympy/sympy#32181 (group B) in the Rust port: the Python
regression tests, which check the answers by substitution and numerically,
run with the functions of the port in the place of the Python ones, and the
answers of the two compared on the same inputs."""
from __future__ import annotations

import re
from types import ModuleType
from typing import Callable, Final, Optional, Sequence, Union

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.assumptions.tests import test_solve_native as solve_native
from sympy_extras.assumptions.tests import test_sympy_issue_32176_a as front_a
from sympy_extras.assumptions.tests import test_sympy_issue_32176_b as front_b
from sympy_extras.core import E, Eq, Float, I, Integer, Rational, Symbol, Tuple, false, pi, sqrt, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import (acos, asinh, atan, cos, cosh, cot, exp, log, piecewise, sec, sin, sinh, tan, tanh)
from sympy_extras.polys.rationalsolve import solveset_rational
from sympy_extras.polys.tests import test_rationalsolve as rational
from sympy_extras.sets import Complexes, Integers, Reals, Set
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.solvers.isolation import isolate_real_roots
from sympy_extras.solvers.linsolve import numeric_linear_solution, solve_linear_unique
from sympy_extras.solvers.solvers import (Solution, contained_family, poles_as_zeros, solve_equation,
                                          solve_system)
from sympy_extras.solvers.solveset import solveset
from sympy_extras.solvers.tests import test_conditional_roots as conditional
from sympy_extras.solvers.tests import test_solvers_round_hooks as hooks
from sympy_extras.solvers.tests import test_solvers_round_SY as systems
from sympy_extras.solvers.tests import test_solvers_round_TE as transcendental
from sympy_extras.solvers.tests import test_sympy_issue_31286 as inverses
from sympy_extras.solvers.tests import test_sympy_issue_32176_a as coefficients
from sympy_extras.solvers.tests import test_sympy_issue_32176_b as families
from sympy_extras.solvers.tests import test_sympy_issue_32181_b as pieces
from sympy_extras.solvers.tests import test_transcendental_native as native
from sympy_extras.solvers.transcendental import (_family_without, merged_families, solve_complex_exponential,
                                                 solve_transcendental)

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
a, b = Symbol('a'), Symbol('b')
r, p = Symbol('r', real=True), Symbol('p', positive=True)
k = Symbol('k', integer=True)

Statements = Union[Basic, Sequence[Basic]]
IntegerCase = tuple[dict[Basic, Basic], dict[Basic, Basic]]


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python ones

def _call(group: str, *args: Basic) -> Basic:
    if any(a.has(Float) for a in args):
        found = rc.logic_call('with_floats', [Symbol(group), *args])
    else:
        found = rc.logic_call(group, list(args))
    assert isinstance(found, Basic)
    return found


def _optional(group: str, *args: Basic) -> Optional[Basic]:
    found = _call(group, *args)
    return None if found == NONE else found


def _flag(value: bool) -> Boolean:
    return true if value else false


def _items(given: Optional[Statements]) -> Tuple:
    if given is None:
        return Tuple()
    return Tuple(given) if isinstance(given, Basic) else Tuple(*given)


def _solve(statements: Statements, unknowns: Optional[Statements] = None, assumptions: Optional[Statements] = None,
           domain: Optional[Set] = None, cases: bool = False) -> Basic:
    return _call('assume_solve', _items(statements), NONE if unknowns is None else _items(unknowns),
                 _items(assumptions), NONE if domain is None else domain, _flag(cases), Symbol('formula'))


def _solveset(relation: Basic, unknown: Symbol, domain: Set) -> Basic:
    return _call('transcendental', Symbol('solveset'), relation, unknown, domain)


def _solve_transcendental(formula: Basic, unknown: Symbol) -> Optional[Basic]:
    return _optional('transcendental', Symbol('solve'), formula, unknown, true, Symbol('formula'))


def _solve_complex_exponential(f: Expr, unknown: Symbol) -> Optional[Basic]:
    return _optional('transcendental', Symbol('complex_exponential'), f, unknown)


def _merged_families(s: Set) -> Basic:
    return _call('transcendental', Symbol('merged_families'), s)


def _port_family_without(found: Set, removed: Set) -> Optional[Basic]:
    return _optional('transcendental', Symbol('family_without'), found, removed)


def _isolate_real_roots(f: Expr, unknown: Symbol, domain: Set = Reals) -> Optional[list[Basic]]:
    found = _optional('isolation', Symbol('isolate'), f, unknown, domain, Integer(4))
    return None if found is None else list(found.args)


def _solve_equation(f: Expr, unknown: Symbol, cases: bool = True, lead_cases: bool = True,
                    every_branch: bool = False) -> Optional[list[Basic]]:
    if every_branch:
        assert lead_cases
        found = _optional('solve', Symbol('every_branch'), f, unknown, _flag(cases))
    else:
        assert cases or lead_cases
        op = ('equation' if lead_cases else 'generic') if cases else 'candidates'
        found = _optional('solve', Symbol(op), f, unknown)
    return None if found is None else list(found.args)


def _solve_system(equations: Sequence[Expr], unknowns: Sequence[Symbol],
                  principal: bool = False) -> Optional[list[dict[Basic, Basic]]]:
    found = _optional('solve', Symbol('system'), Tuple(*equations), Tuple(*unknowns), _flag(principal))
    return None if found is None else [_pairs(s) for s in found.args]


def _pairs(given: Basic) -> dict[Basic, Basic]:
    return {pair.args[0]: pair.args[1] for pair in given.args}


def _contained_family(point: Sequence[Expr], family: Sequence[Expr], unknowns: Sequence[Symbol]) -> bool:
    return _call('solve', Symbol('contained_family'), Tuple(*point), Tuple(*family), Tuple(*unknowns)) == true


def _integer_lattice(slope: Expr, offset: Expr) -> Optional[list[tuple[int, int]]]:
    found = _optional('solve', Symbol('integer_lattice'), slope, offset)
    if found is None:
        return None
    return [(int(str(step)), int(str(start))) for step, start in (q.args for q in found.args)]


def _integer_solutions(equations: Sequence[Expr], parameters: dict[Symbol, Set]) -> Optional[list[IntegerCase]]:
    given = Tuple(*[Tuple(s, base) for s, base in parameters.items()])
    found = _optional('solve', Symbol('integer_solutions'), Tuple(*equations), given)
    return None if found is None else [(_pairs(case.args[0]), _pairs(case.args[1])) for case in found.args]


def _solveset_rational(f: Expr, unknown: Symbol) -> Optional[tuple[list[Expr], list[Expr]]]:
    found: Optional[tuple[list[Expr], list[Expr]]] = rc.polytools_call('solveset_rational', [f], [unknown])
    return found


def _solve_linear_unique(equations: Sequence[Expr], unknowns: Sequence[Symbol]) -> Optional[list[Expr]]:
    found: Optional[list[Expr]] = rc.solve_linear_unique(list(equations), list(unknowns))
    return found


def _numeric_linear_solution(equations: Sequence[Expr]) -> Optional[dict[Symbol, Expr]]:
    found: Optional[dict[Symbol, Expr]] = rc.numeric_linear_solution(list(equations))
    return found


# ---------------------------------------------------------------------------
# the regression tests of the Python

PORT: Final[dict[str, Callable[..., object]]] = {
    'solve': _solve, 'solveset': _solveset, 'solve_transcendental': _solve_transcendental,
    'solve_complex_exponential': _solve_complex_exponential, 'merged_families': _merged_families,
    '_family_without': _port_family_without, 'isolate_real_roots': _isolate_real_roots,
    'solve_equation': _solve_equation, 'solve_system': _solve_system, 'contained_family': _contained_family,
    '_integer_lattice': _integer_lattice, '_integer_solutions': _integer_solutions,
    'solveset_rational': _solveset_rational, 'solve_linear_unique': _solve_linear_unique,
    'numeric_linear_solution': _numeric_linear_solution}


def _tests(module: ModuleType, *names: str) -> list[tuple[ModuleType, str]]:
    """The tests of the module with these names, all those without
    parameters when none is given."""
    chosen = names or tuple(name for name in vars(module) if name.startswith('test_') and name != 'test_SN14_returns')
    return [(module, name) for name in chosen]


KNOWN: Final[list[tuple[ModuleType, str]]] = [
    *_tests(transcendental), *_tests(systems),
    *_tests(hooks, 'test_relations_the_usual_methods_leave_unsolved', 'test_integer_points_are_listed',
            'test_complex_trigonometric_and_lambert_equations'),
    *_tests(coefficients), *_tests(families), *_tests(pieces), *_tests(front_a), *_tests(front_b), *_tests(rational),
    *_tests(conditional, 'test_roots_which_positive_parameters_refute', 'test_solveset_lists_no_conditional_root'),
    *_tests(solve_native, 'test_systems_by_factors_and_substitution'),
    *_tests(native, 'test_negative_bases_are_not_exponentials')]


@pytest.mark.parametrize('module, name', KNOWN, ids=[f"{m.__name__.rsplit('.', 1)[1]}-{name}" for m, name in KNOWN])
def test_known(module: ModuleType, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for function, port in PORT.items():
        if function in vars(module):
            monkeypatch.setattr(module, function, port)
    vars(module)[name]()


def test_known_with_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(front_b, 'solve', _solve)
    front_b.test_SN14_returns([x*y - 1, x**2 + y**2 - z])
    monkeypatch.setattr(inverses, 'solve', _solve)
    inverses.test_value_of_a_root_of_an_inverse_function(asinh(exp(1/inverses.x)) - Rational(1, 10),
                                                         '-0.43460895756305426479000864033')


# ---------------------------------------------------------------------------
# the answers of the two compared

def _text(f: Callable[[], object]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _points(found: Set) -> list[str]:
    """The members of the families for small parameters (the other symbols at
    fixed numbers), in a fixed order: which of ``2*_n*pi + s`` and
    ``-2*_n*pi + s`` the Python writes depends on the hash seed."""
    at: dict[Basic, Basic] = {s: Rational(2 * i + 3, 7)
                              for i, s in enumerate(sorted(found.free_symbols, key=lambda s: s.name))}
    points: set[str] = set()
    for family in found.atoms(ImageSet):
        assert isinstance(family, ImageSet)
        for n in range(-6, 7):
            rule: dict[Basic, Basic] = dict(at)
            rule.update({v: Integer(n) for v in family.variables})
            member = family.image.xreplace(rule)
            values = member.args if isinstance(member, Tuple) else (member,)
            numbers = [complex(as_expr(v).evalf(20)) for v in values]
            if abs(numbers[0].real) < 15:
                points.add(' '.join(f'{z.real:.9f} {z.imag:.9f}' for z in numbers).replace('-0.000000000', '0.000000000'))
    return sorted(points)


def _same(rust: Callable[[], object], python: Callable[[], object]) -> bool:
    """The same text, or as many families with the same members."""
    if _text(rust) == _text(python):
        return True
    found, wanted = rust(), python()
    return (isinstance(found, Set) and isinstance(wanted, Set) and type(found) is type(wanted)
            and len(found.args) == len(wanted.args) and bool(found.atoms(ImageSet))
            and len(found.atoms(ImageSet)) == len(wanted.atoms(ImageSet)) and _points(found) == _points(wanted))


#: zero, without being written 0
HIDDEN: Final[Expr] = as_expr((1 + I)**2 - 2*I)
CIRCLE: Final[Expr] = as_expr(sin(Integer(1))**2 + cos(Integer(1))**2 - 1)

REAL: Final[list[Boolean]] = [
    Eq(sin(x), 0), Eq(sin(x) + cos(x), 1), Eq(3*sin(x) + 4*cos(x), 5), Eq(sin(x) + 2*cos(x), a), Eq(sin(x)**2, p),
    Eq(sin(p*x), 1), Eq(cos(a*x + b), 0), Eq(exp(a*x), 2), Eq(2**x + 3**x, 5), Eq(2**x*3**(x + 1), 7),
    Eq(4**x - 2**x, 2), Eq(exp(x) + exp(2*x) + 1, 0), Eq(x*exp(x), a), Eq(x**2*exp(x), Rational(1, 10)),
    Eq(x**2, 2**x), Eq(x**x, 2), Eq(log(x) + x, 3), Eq(x*log(x), 1), Eq(acos(x), 1), Eq(atan(x) + 1, 0),
    Eq(asinh(exp(1/x)), Rational(1, 10)), Eq(cosh(x), r), Eq(sinh(x), r), Eq(tanh(x), r), Eq((-2)**x, 4),
    Eq((-1)**x, 1), Eq(sin(x)*cos(x)/sin(x), 0), Eq(cos(x)*cot(x), 0), Eq(sin(x) - sin(x), 0), Eq(tan(x), 1),
    Eq(2**sin(x), 1), Eq(log(sin(x)), 0), Eq(sin(x)/x, 0), sin(x) > Rational(1, 2), exp(x) > 3*x, Eq(sin(x), sin(1))]


@pytest.mark.parametrize('case', range(len(REAL)))
def test_real_solutions(case: int) -> None:
    relation = REAL[case]
    assert _text(lambda: _solve_transcendental(relation, x)) == _text(lambda: solve_transcendental(relation, x))


COMPLEX: Final[list[Expr]] = [
    sin(x) + cos(x) - 1, cos(x) - cos(2*x), sin(x) - 2, sinh(x) + cosh(x) - 2, exp(x) + exp(-x) - 3, tan(x) - I,
    tan(x) - 1, cos(x)**2 - Rational(1, 4), sin(x)*sin(3*x), 1/cos(x) - 2, exp(2*x) - exp(x), sin(a*x) - 1,
    sin(x) + x, tanh(x) - 2, exp(I*x) + 1]


@pytest.mark.parametrize('case', range(len(COMPLEX)))
def test_complex_solutions_of_exponential_equations(case: int) -> None:
    f = COMPLEX[case]
    assert _same(lambda: _solve_complex_exponential(f, x), lambda: solve_complex_exponential(f, x))


def test_families() -> None:
    def family(step: Expr, start: Expr) -> ImageSet:
        return ImageSet(Tuple(k), step*k + start, Integers)

    zero = Integer(0)
    lists: list[list[ImageSet]] = [
        [family(2*pi, zero), family(2*pi, pi)], [family(2*pi, pi/2), family(2*pi, 3*pi/2)],
        [family(pi, zero), family(2*pi, zero)], [family(2*pi, pi*Rational(j, 2)) for j in range(4)],
        [family(2*pi, zero), family(pi, pi/2)], [family(Integer(1), zero), family(pi, zero)]]
    for members in lists:
        joined: Set = members[0]
        for other in members[1:]:
            joined = joined.union(other)
        assert _text(lambda: _merged_families(joined)) == _text(lambda: merged_families(joined)), joined
    removed: list[tuple[ImageSet, ImageSet]] = [
        (family(2*pi, zero), family(pi, zero)), (family(pi/2, zero), family(pi, zero)),
        (family(pi, zero), family(Integer(1), zero)), (family(2*pi, Integer(1)), family(pi, zero)),
        (family(pi/3, zero), family(pi/2, zero))]
    for found, poles in removed:
        assert _text(lambda: _port_family_without(found, poles)) == _text(lambda: _family_without(found, poles)), found


EQUATIONS: Final[list[Expr]] = [
    sqrt(x) + sqrt(x + 1) - 3, sqrt(x) + sqrt(x - 1) + sqrt(x + 2) - 4, x**Rational(1, 3) + 1,
    x**Rational(1, 3) + x**Rational(1, 2) - 2, sqrt(x) + a, sqrt(x + a) - sqrt(x) - 1, sqrt(x) - p,
    CIRCLE*x - 1, HIDDEN*x - 1, HIDDEN*x**2 + x - 1, CIRCLE*x, (x**2 - 2)*(exp(x) - 1), 1/tan(x), x/sin(x),
    piecewise((x - 1, x < 2), (x - 3, true)), piecewise((x**2 - 4, x > 0), (x + 1, true)), x**x - 1]


@pytest.mark.parametrize('case', range(len(EQUATIONS)))
def test_equations(case: int) -> None:
    f = EQUATIONS[case]
    for cases, every_branch in ((True, False), (False, False), (True, True), (False, True)):
        assert (_text(lambda: _solve_equation(f, x, cases, every_branch=every_branch))
                == _text(lambda: solve_equation(f, x, cases, every_branch=every_branch))), (cases, every_branch)
    assert _text(lambda: _solveset_rational(f, x)) == _text(lambda: solveset_rational(f, x))


def _solutions(found: Union[list[Solution], list[dict[Basic, Basic]], None]) -> Optional[list[list[tuple[str, str]]]]:
    """(the order of the unknowns in a solution is not compared)"""
    return None if found is None else [sorted((str(u), str(v)) for u, v in s.items()) for s in found]


SYSTEMS: Final[list[list[Expr]]] = [
    [sqrt(x) + sqrt(y) - 3, sqrt(x) - sqrt(y) - 1], [sqrt(x) + y - 1, sqrt(y) + x - 1], [x*y, x*(x - 1)],
    [(x - 1)*y, (x - 1)*(y - 1)], [x**2 - 1, y - cot(pi*x)], [sin(x), y - x], [CIRCLE*x + y - 1, x - y],
    [HIDDEN*x - 1, y], [x**2 + y**2 - 1, x - y], [exp(x) - y, y**2 - 1], [x + y - a, x - y - b],
    [x**3 - y, y**3 - x], [sqrt(x) + 1, y - x], [-x/tan(x*y), y - 1], [x - x, y - 1], [x + y - 1, x + y - 2]]


@pytest.mark.parametrize('case', range(len(SYSTEMS)))
def test_systems(case: int) -> None:
    equations = SYSTEMS[case]
    for principal in (False, True):
        assert (_text(lambda: _solutions(_solve_system(equations, [x, y], principal)))
                == _text(lambda: _solutions(solve_system(equations, [x, y], principal)))), principal
    for domain in (None, Reals):
        assert _same(lambda: _solve(equations, [x, y], domain=domain),
                     lambda: solve(equations, [x, y], domain=domain)), domain
    assert _text(lambda: _solve_linear_unique(equations, [x, y])) == _text(lambda: solve_linear_unique(equations, [x, y]))


#: equations left in the integer parameters of the families (sympy/sympy#32176 SN3, SN4, SN7), identities (SN8)
FRONT: Final[list[list[Union[Expr, Boolean]]]] = [
    [sin(x), cos(x/2) - 1, y - x], [sin(x), sin(y), x - y], [sin(x), y*(x - 2*pi)], [exp(x) - 1, y*x - 1],
    [cos(x), tan(y) - 1, x + y - pi/2], [x**2 - y**2, x*y - z, sin(z)], [exp(x) + exp(y) - E - 1, x + y - 1],
    [sin(x) - y, cos(x) - y], [Integer(0)], [true], [false], [x - 1, Eq(x, x)], [y*(x - exp(y) - 1), x + y - 1],
    [(x - 1)*y, (x - 1)*z], [x**2 + y**2 + z**2 - 3, x + y + z - 3, x*y + y*z + z*x - 3]]


@pytest.mark.parametrize('case', range(len(FRONT)))
def test_systems_of_the_front_end(case: int) -> None:
    statements = FRONT[case]
    assert _same(lambda: _solve(statements, [x, y, z]), lambda: solve(statements, [x, y, z]))


def test_poles_as_zeros() -> None:
    expressions: list[Expr] = [1/tan(x), 1/tan(x)**2, 1/sec(x), -a/tan(a*x), x/(1 + tan(x)), 1/tan(a), y/cot(x*y), exp(x)/x]
    for e in expressions:
        found = _text(lambda: _call('solve', Symbol('poles_as_zeros'), e, Tuple(x, y)))
        assert found == _text(lambda: poles_as_zeros(e, [x, y])), e


def test_contained_families() -> None:
    one, zero = Integer(1), Integer(0)
    pairs: list[tuple[list[Expr], list[Expr]]] = [
        ([one, zero, z], [one, y, z]), ([one, y, z], [one, zero, z]), ([x, y, z], [x, y, z]), ([zero, zero, z], [x, x, z]),
        ([one, as_expr(CIRCLE), z], [one, zero, z]), ([z**2, z, z], [x, sqrt(x), z]), ([2*z, y, z], [x, y, x/2])]
    for point, family in pairs:
        assert _contained_family(point, family, [x, y, z]) is contained_family(point, family, [x, y, z]), (point, family)


def test_isolated_roots() -> None:
    for f in (exp(x) + x, 2**x - x**2, x*exp(-x) - Rational(1, 3), exp(3*x) - 5*x - 2, exp(x) + exp(-2*x) - 4):
        assert _text(lambda: _isolate_real_roots(f, x, Reals)) == _text(lambda: isolate_real_roots(f, x, Reals)), f


def test_numeric_linear_systems() -> None:
    u, v = Symbol('u'), Symbol('v')
    for equations in ([CIRCLE*u - 1], [CIRCLE*u + v - 1, u - v], [HIDDEN*u, v - 2], [u + v - 1, u - v]):
        assert (_text(lambda: _numeric_linear_solution(equations))
                == _text(lambda: numeric_linear_solution(equations))), equations


def test_solveset_over_the_complex_numbers() -> None:
    relations: list[Boolean] = [Eq(CIRCLE*x, 1), Eq(HIDDEN*x, 0), Eq(sin(x)*cot(x), 0), Eq(sec(x)*cos(x), 0), Eq(log(x), a)]
    for relation in relations:
        assert _same(lambda: _solveset(relation, x, Complexes), lambda: solveset(relation, x, Complexes)), relation
