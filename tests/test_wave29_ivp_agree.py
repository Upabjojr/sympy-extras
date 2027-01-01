"""The initial value problems, the matrices of floats and the
simplifications of the fixes of sympy/sympy#32180, #32185 and #32190 in
the Rust port: the Python regression tests (``test_solvers_round_IVP.py``,
``test_sympy_issue_32190_A.py``, ``test_sympy_issue_32185_a.py``,
``test_sympy_issue_32180_A.py``/``_b.py``/``_c.py`` and the new tests of
``test_linalg.py``, ``test_decompositions.py`` and
``test_domainmatrix.py``) run with the functions of the port, and the
answers of the two compared."""
from __future__ import annotations

import re
from fractions import Fraction
from types import ModuleType
from typing import Callable, Final, Mapping, Optional, Sequence, Union

import pytest

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import Derivative, Eq, Float, Function, I, Integer, Rational, Symbol, Tuple, false, oo, pi, sqrt, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, Subs
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.core.order import O
from sympy_extras.functions import DiracDelta, Heaviside, cos, cosh, exp, log, piecewise, sin, sinh, tan
from sympy_extras.functions.elementary.tests import test_sympy_issue_32180_A as exponentials
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices import decompositions, functions as matrix_functions, linalg
from sympy_extras.matrices.decompositions import LUDecomposition
from sympy_extras.matrices.domainmatrix import DomainMatrix
from sympy_extras.matrices.linalg import LinearSolution
from sympy_extras.matrices.tests import test_decompositions, test_linalg, test_sympy_issue_32190_A
from sympy_extras.polys.domains import GF, QQ, ZZ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.simplify import fu as fu_rules, powsimp as powers, radsimp as radicals, simplify as simplification
from sympy_extras.simplify import sqrtdenest as denesting, trigsimp as trigonometry
from sympy_extras.simplify.tests import (test_sympy_issue_32180_A, test_sympy_issue_32180_b,
                                         test_sympy_issue_32180_c)
from sympy_extras.solvers import ivp, laplace_ode, ode, ode_systems
from sympy_extras.solvers.tests import test_solvers_round_IVP

from .conftest import load
from .numeric_agreement import assert_close

rc = load("sympy_extras_rs.core")

Ics = Mapping[Basic, ExprLike]
Values = Union[Basic, ExprLike]
NONE: Final[Symbol] = Symbol('NONE')


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _op(group: str, name: str, *args: Basic) -> Basic:
    return _call(group, Symbol(name), *args)


def _expr(found: Basic) -> Expr:
    assert isinstance(found, Expr), found
    return found


def _node(e: Values) -> Basic:
    return e if isinstance(e, Basic) else to_expr(e)


def _boolean(b: bool) -> Basic:
    return true if b else false


def _equation(found: Basic) -> Eq:
    assert isinstance(found, Eq), found
    return found


def _integer(found: Basic) -> int:
    assert isinstance(found, Integer), found
    return found.p


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of those of Python

def _flag(b: bool) -> Symbol:
    return Symbol('yes' if b else 'no')


def _pairs(ics: Optional[Ics]) -> Basic:
    return NONE if ics is None else Tuple(*[Tuple(key, to_expr(value)) for key, value in ics.items()])


def _solve_ode(equation: Basic, y: AppliedUndef, ics: Optional[Ics] = None) -> list[Eq]:
    found = _op('first_order', 'solve_ode', equation, y, Integer(2), _flag(True), _flag(True), _pairs(ics), _flag(True))
    return [_equation(s) for s in found.args]


def _apply_conditions(solutions: Sequence[Eq], equation: Basic, y: AppliedUndef, ics: Ics,
                      timeout: Optional[float] = None, cases: bool = True) -> list[Eq]:
    found = _op('first_order', 'apply_conditions', Tuple(*solutions), equation, y, _pairs(ics), _flag(cases))
    return [_equation(s) for s in found.args]


def _dsolve_laplace(equation: Basic, f: AppliedUndef, ics: Optional[Ics] = None) -> Optional[Eq]:
    found = _op('first_order', 'dsolve_laplace', equation, f, _pairs({} if ics is None else ics))
    return None if found == NONE else _equation(found)


def _solve_ode_system(equations: Sequence[Basic], functions: Optional[Sequence[AppliedUndef]] = None,
                      ics: Optional[Ics] = None) -> list[list[Eq]]:
    found = _op('ode_systems', 'solve_ode_system', Tuple(*equations), NONE if functions is None else Tuple(*functions),
                _flag(True), _pairs(ics))
    return [[_equation(s) for s in family.args] for family in found.args]


def _simplify(e: Values, rational: Optional[bool] = False, inverse: bool = False, doit: bool = True) -> Basic:
    shown = NONE if rational is None else Symbol(str(rational))
    return _op('simplify', 'simplify', _node(e), Rational(17, 10), _boolean(inverse), _boolean(doit), shown)


def _nsimplify(e: Values, rational: Optional[bool] = None) -> Basic:
    options: list[Basic] = [] if rational is None else [_boolean(rational)]
    return _op('simplify', 'nsimplify', _node(e), Tuple(), Integer(0), false, *options)


def _logcombine(e: Values, force: bool = False) -> Basic:
    return _op('powsimp', 'logcombine', _node(e), _boolean(force))


def _powdenest(e: Values, force: bool = False) -> Basic:
    return _op('powsimp', 'powdenest', _node(e), _boolean(force), false)


def _powsimp(e: Values) -> Basic:
    return _op('powsimp', 'powsimp', _node(e), false, Symbol('all'), false)


def _sqrtdenest(e: Values) -> Basic:
    return _op('radsimp', 'sqrtdenest', _node(e), Integer(3))


def _radsimp(e: Values) -> Basic:
    return _op('radsimp', 'radsimp', _node(e), true, Integer(4))


def _collected(name: str, e: Values, syms: Union[Expr, Sequence[Expr]], exact: Optional[bool], distribute: bool) -> Basic:
    patterns = [syms] if isinstance(syms, Expr) else list(syms)
    return _op('collect', name, _node(e), Tuple(*patterns), Symbol('None') if exact is None else _boolean(exact),
               _boolean(distribute))


def _collect(e: Values, syms: Union[Expr, Sequence[Expr]], exact: Optional[bool] = False,
             distribute_order_term: bool = True) -> Basic:
    return _collected('collect', e, syms, exact, distribute_order_term)


def _collect_dict(e: Values, syms: Union[Expr, Sequence[Expr]], exact: Optional[bool] = False,
                  distribute_order_term: bool = True) -> dict[Expr, Expr]:
    found = _collected('collect_dict', e, syms, exact, distribute_order_term)
    return {_expr(pair.args[0]): _expr(pair.args[1]) for pair in found.args}


def _trigsimp(e: Values, method: str = 'matching') -> Basic:
    return _op('trigsimp', 'trigsimp', _node(e), Symbol(method))


def _futrig(e: Values) -> Basic:
    return _op('trigsimp', 'futrig', _node(e), true)


def _exptrigsimp(e: Values) -> Basic:
    return _op('trigsimp', 'exptrigsimp', _node(e))


def _rule(name: str) -> Callable[[Values], Basic]:
    return lambda e: _op('fu', name, _node(e))


SIMPLIFIERS: Final[dict[str, Callable[..., object]]] = {
    'simplify': _simplify, 'nsimplify': _nsimplify, 'logcombine': _logcombine, 'powdenest': _powdenest,
    'powsimp': _powsimp, 'sqrtdenest': _sqrtdenest, 'radsimp': _radsimp, 'collect': _collect,
    'collect_dict': _collect_dict, 'trigsimp': _trigsimp, 'futrig': _futrig, 'exptrigsimp': _exptrigsimp,
    **{name: _rule(name) for name in ('fu', 'TR2i', 'TR8', 'TR9', 'TR10i', 'TR14', 'TRmorrie')}}


def _encoded(M: ExprMatrix) -> Basic:
    return Tuple(Integer(M.rows), Integer(M.cols), Tuple(*M.entries))


def _decoded(found: Basic) -> ExprMatrix:
    rows, cols, entries = found.args
    return ExprMatrix(_integer(rows), _integer(cols), [_expr(e) for e in entries.args])


def _matrices(family: str, name: str, *args: Union[ExprMatrix, Values]) -> Basic:
    """A function of matrices, whose entries may be floats."""
    encoded = [_encoded(a) if isinstance(a, ExprMatrix) else _node(a) for a in args]
    return _op('floats', family, Symbol(name), *encoded)


def _pair(found: Basic) -> tuple[ExprMatrix, ExprMatrix]:
    first, second = found.args
    return _decoded(first), _decoded(second)


def _rref(M: ExprMatrix) -> tuple[ExprMatrix, tuple[int, ...]]:
    reduced, pivots = _matrices('linalg', 'rref', M).args
    return _decoded(reduced), tuple(_integer(k) for k in pivots.args)


def _linear_solve(A: ExprMatrix, B: ExprMatrix) -> Optional[LinearSolution]:
    found = _matrices('linalg', 'linear_solve', A, B)
    if len(found.args) != 2:
        return None
    particular, kernel = found.args
    return LinearSolution(_decoded(particular), [_decoded(v) for v in kernel.args])


def _lu(M: ExprMatrix) -> LUDecomposition:
    lower, upper, permutation, rank = _matrices('decompositions', 'lu', M).args
    return LUDecomposition(_decoded(lower), _decoded(upper), [_integer(k) for k in permutation.args], _integer(rank))


def _inertia(M: ExprMatrix) -> tuple[int, int, int]:
    p, q, z = _matrices('decompositions', 'inertia', M).args
    return _integer(p), _integer(q), _integer(z)


def _eigenvalues(M: ExprMatrix) -> dict[Expr, int]:
    return {_expr(p.args[0]): _integer(p.args[1]) for p in _matrices('eigen', 'eigenvalues', M).args}


def _eigenvectors(M: ExprMatrix) -> list[tuple[Expr, int, list[ExprMatrix]]]:
    return [(_expr(p.args[0]), _integer(p.args[1]), [_decoded(v) for v in p.args[2].args])
            for p in _matrices('eigen', 'eigenvectors', M).args]


def _diagonalize(M: ExprMatrix) -> Optional[tuple[ExprMatrix, ExprMatrix]]:
    found = _matrices('eigen', 'diagonalize', M)
    return None if found == NONE else _pair(found)


MATRICES: Final[dict[str, Callable[..., object]]] = {
    'det': lambda M: _matrices('linalg', 'det', M),
    'rank': lambda M: _integer(_matrices('linalg', 'rank', M)),
    'rref': _rref,
    'nullspace': lambda M: [_decoded(v) for v in _matrices('linalg', 'nullspace', M).args],
    'inverse': lambda M: _decoded(_matrices('linalg', 'inverse', M)),
    'pseudoinverse': lambda M: _decoded(_matrices('linalg', 'pseudoinverse', M)),
    'linear_solve': _linear_solve,
    'lu': _lu,
    'inertia': _inertia,
    'eigenvalues': _eigenvalues,
    'eigenvectors': _eigenvectors,
    'jordan_form': lambda M: _pair(_matrices('eigen', 'jordan_form', M)),
    'diagonalize': _diagonalize,
    'is_diagonalizable': lambda M: str(_matrices('eigen', 'is_diagonalizable', M)).lower() == 'true',
    'matrix_exp': lambda M, t=1: _decoded(_matrices('matfunctions', 'matrix_exp', M, t)),
    'matrix_power': lambda M, n: _decoded(_matrices('matfunctions', 'matrix_power', M, n)),
    'matrix_function': lambda M, f, x: _decoded(_matrices('matfunctions', 'matrix_function', M, f, x)),
    'float_guard_digits': lambda M: _integer(_matrices('matfunctions', 'float_guard_digits', M)),
}


# ---------------------------------------------------------------------------
# the Python regression tests, run with the functions of the port

def _tests(module: ModuleType, without: Sequence[str] = ()) -> list[tuple[ModuleType, str]]:
    return [(module, name) for name in vars(module)
            if name.startswith('test_') and callable(getattr(module, name)) and name not in without]


#: (the tests without a function of this file, and those of the arguments which are no expressions)
CASES: Final[list[tuple[ModuleType, str]]] = (
    _tests(test_solvers_round_IVP) + _tests(test_sympy_issue_32190_A)
    + _tests(test_sympy_issue_32180_A, ['test_oracle_sees_noncommuting_matrices', 'test_ST12_unconverted_arguments'])
    + _tests(test_sympy_issue_32180_b, ['test_hypersimp_of_a_piecewise_which_folds'])
    + _tests(test_sympy_issue_32180_c) + _tests(exponentials)
    + [(test_linalg, name) for name in ('test_pivots_are_certified', 'test_singular_matrix_with_cube_roots',
                                        'test_pivot_zero_by_a_relation_is_named', 'test_pivot_proved_zero_by_a_relation')]
    + [(test_decompositions, 'test_lu_of_floats_pivots_by_modulus')])


@pytest.mark.parametrize('case', range(len(CASES)),
                         ids=[module.__name__.rsplit('.', 1)[1][5:] + '-' + name[5:] for module, name in CASES])
def test_known(case: int, monkeypatch: pytest.MonkeyPatch) -> None:
    module, name = CASES[case]
    for key, function in {**SIMPLIFIERS, **MATRICES, 'solve_ode': _solve_ode}.items():
        if hasattr(module, key):
            monkeypatch.setattr(module, key, function)
    if module is test_solvers_round_IVP:
        # (imported in the tests)
        monkeypatch.setattr(ivp, 'apply_conditions', _apply_conditions)
        monkeypatch.setattr(laplace_ode, 'dsolve_laplace', _dsolve_laplace)
        monkeypatch.setattr(ode_systems, 'solve_ode_system', _solve_ode_system)
    test: Callable[[], None] = getattr(module, name)
    test()


# ---------------------------------------------------------------------------
# the answers compared with those of Python

def _text(f: Callable[[], object]) -> str:
    """The printed answer without the numbers of the dummies, or the class
    of the exception; a gap of the port fails."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except (ArithmeticError, TypeError, ValueError) as error:
        return type(error).__name__
    return re.sub(r'\b_([a-zA-Z]+)(_\d+)?\b', r'_\1', str(found))


x, y, z, a, b, k, c, t = (Symbol(name) for name in 'x y z a b k c t'.split())
p, q, r = Symbol('p', positive=True), Symbol('q', positive=True), Symbol('r', real=True)
A, B, C = Symbol('A', commutative=False), Symbol('B', commutative=False), Symbol('C', commutative=False)
n, m = Symbol('n', integer=True), Symbol('m', integer=True)
f = Function('y')
u = f(x)


def _d(order: int, point: ExprLike) -> Expr:
    """The key of the condition on a derivative of ``y`` at ``point``."""
    return u.diff(x, order).subs(x, point)


PROBLEMS: Final[list[tuple[Expr, dict[Basic, ExprLike]]]] = [
    (u.diff(x) - u**2 + 1, {f(0): 0}), (u.diff(x) - x/u, {f(0): c}), (u.diff(x) - u**3, {f(0): r}),
    (u.diff(x) - u**2, {f(0): c}), (u*u.diff(x) - x, {f(0): 0}), (u.diff(x) - 3*u**Rational(2, 3), {f(0): 0}),
    (x*u.diff(x) - k*u, {f(0): 0}), (x*u.diff(x) - k*u, {_d(1, 0): 1}),
    (x**2*u.diff(x, 2) + x*u.diff(x) - k**2*u, {f(0): 0}), (x**2*u.diff(x, 2) + x*u.diff(x) - k**2*u, {f(0): 1}),
    (u.diff(x, 2) - k**2*u, {f(0): 1, f(oo): 0}), (u.diff(x, 2) + u, {f(0): 0, u.diff(x).subs(x, k): 1}),
    (u.diff(x, 2) + u, {_d(1, 0): 0, u.diff(x).subs(x, k): 0}), (u.diff(x, 2) + a*u, {f(0): 0, f(pi): 0}),
    (u.diff(x, 2) + u.diff(x)**2, {f(0): 0, f(1): log(2)}),
]


@pytest.mark.parametrize('case', range(len(PROBLEMS)))
def test_initial_value_problems(case: int) -> None:
    equation, ics = PROBLEMS[case]
    assert _text(lambda: _solve_ode(equation, u, ics)) == _text(lambda: ode.solve_ode(equation, u, ics=ics))


def test_laplace_transform_of_odes() -> None:
    w = Function('w')(t)
    at_zero: dict[Basic, ExprLike] = {w.subs(t, 0): 0}
    at_rest: dict[Basic, ExprLike] = {w.subs(t, 0): 0, w.diff(t).subs(t, 0): 0}
    problems: list[tuple[Expr, dict[Basic, ExprLike]]] = [
        (w.diff(t) + w - DiracDelta(t - 1).diff(t), at_zero), (w.diff(t) + w - DiracDelta(t - 1), at_zero),
        (w.diff(t, 2) + a**2*w - Heaviside(t - 1), at_rest), (w.diff(t) + a*w - Heaviside(t - 2), at_zero),
    ]
    for equation, ics in problems:
        assert _text(lambda: _dsolve_laplace(equation, w, ics)) == \
            _text(lambda: laplace_ode.dsolve_laplace(equation, w, ics)), equation


SIMPLIFIED: Final[list[tuple[str, Callable[[Expr], Basic], list[Expr]]]] = [
    ('simplify', simplification.simplify, [
        sin(A)*cos(B) + cos(A)*sin(B), (cos(A) + 1)*B*(cos(A) - 1), exp(-A)*B, (exp(sqrt(2))*x**2)**y, log(p)/log(q),
        x*Sum(n, (n, 1, m)) + x*Sum(n**2, (n, 1, m)), Sum(B*n, (n, 1, m))*A + x, A*Derivative(x**2, x) + B,
        x*Subs(x**2 + x, x, 2), piecewise((Derivative(x**2, x), x > 0), (0, True))]),
    ('logcombine', simplification.logcombine, [zoo*log(p), log(p) - log(q), 2*log(p) - 2*log(q)]),
    ('nsimplify', simplification.nsimplify, [
        oo*I, 1 + oo*I, oo + I, nan, Float('1.00000000000000000001', 30), Float('0.33333333333333333333', 30)*x,
        Float('1.41421356237309504880168872420969807856967', 40), Float('0.33333', 5), Float(1.0000000001),
        Float(0.5) + oo*I]),
    ('powdenest', powers.powdenest, [(exp(sqrt(2))*x**2)**y, (exp(sqrt(3))*2**x)**y, (p**2)**y, sqrt(p**I)]),
    ('powsimp', powers.powsimp, [(exp(sqrt(2))*x**2)**y, z*(exp(sqrt(2))*x**2)**y, x**a*x**b]),
    ('sqrtdenest', denesting.sqrtdenest, [
        sqrt(3 + 2*sqrt(-1 - sqrt(2))*sqrt(1 - sqrt(2))), sqrt(5 + 2*sqrt(1 - sqrt(7))*sqrt(-1 - sqrt(7))),
        sqrt(p + I*sqrt(4 - p**2)), sqrt(7 - 1/sqrt(-3*sqrt(2) - 3)), sqrt(r - sqrt(r**2 - 4)),
        sqrt(z + sqrt(z**2 - 4)), sqrt(q + sqrt(q**2 - 4)), sqrt(5 + 2*sqrt(6)), sqrt(-5 - 2*sqrt(6)),
        sqrt(-((1 + sqrt(2) + sqrt(1 + sqrt(2)))**2).expand())]),
    ('radsimp', radicals.radsimp, [1/(1 + sqrt(2) + sqrt(3) + sqrt(5) + I), exp(-A)*B, 1/sqrt(r - sqrt(r**2 - 4))]),
    ('trigsimp', trigonometry.trigsimp, [
        sin(A)*cos(B) + cos(A)*sin(B), sin(A)*cos(x) + cos(A)*sin(x), sin(x)*A*B*A/cos(x), B*cos(A)*B, sin(A)*cos(A)*B,
        sin(x)**2*A*B + cos(x)**2*A*B, (B + cosh(B - A)**2)*sin(B)**2, sinh(A + B)**2*cos(A)]),
    ('exptrigsimp', trigonometry.exptrigsimp, [sin(x)*A*B*A/cos(x), exp(-A)*B, exp(x) + exp(-x)]),
    ('fu', fu_rules.fu, [sin(x)*A*B*A/cos(x), sin(A + B)**2 + cos(A + B)**2, sin(A)*cos(A)*B]),
    ('TR2i', fu_rules.TR2i, [sin(x)*A*B*A/cos(x), sin(x)**2/cos(x)**2]),
    ('TR8', fu_rules.TR8, [cos(A)*cos(B), cos(A)*cos(2*A), cos(x)*cos(y)]),
    ('TR9', fu_rules.TR9, [sin(A) + sin(B), sin(x) + sin(y)]),
    ('TR10i', fu_rules.TR10i, [sin(A)*cos(B) + cos(A)*sin(B), sin(A)*cos(x) + cos(A)*sin(x)]),
    ('TR14', fu_rules.TR14, [(cos(A) + 1)*B*(cos(A) - 1), (cos(x) + 1)*(cos(x) - 1)]),
    ('TRmorrie', fu_rules.TRmorrie, [cos(A)*B*cos(2*A), cos(A)*cos(2*A)*cos(4*A), cos(x)*cos(2*x)]),
]


@pytest.mark.parametrize('case', range(len(SIMPLIFIED)), ids=[name for name, _, _ in SIMPLIFIED])
def test_simplifications(case: int) -> None:
    name, python, expressions = SIMPLIFIED[case]
    port = SIMPLIFIERS[name]
    for e in expressions:
        assert _text(lambda: port(e)) == _text(lambda: python(e)), e


def test_simplifications_without_doit() -> None:
    s = Subs(x**2 + x, x, 2)
    d = Derivative(x**2, x)
    for e in (A*d + B, x*d + 1, d, exp(d), A*s + 1, x*s, x*Derivative(sin(x)**2 + cos(x)**2, x) + x,
              piecewise((d, x > 0), (0, True)), Sum(n*d, (n, 1, m)), Sum(f(n)*B + C, (n, 1, m))*A + x,
              C*Sum(B*n, (n, 1, m))*A + C*Sum(B*n**2, (n, 1, m))*A + x):
        assert _text(lambda: _simplify(e, doit=False)) == _text(lambda: simplification.simplify(e, doit=False)), e


def test_forced_powers() -> None:
    for e in (sqrt(p**I), sqrt(x**I), sqrt(exp(I*x)), ((x**y)**I)**z, (x**y)**z, sqrt(x**2), sqrt(sin(x)**2)):
        assert _text(lambda: _powdenest(e, True)) == _text(lambda: powers.powdenest(e, True)), e


COLLECTED: Final[list[tuple[Expr, Expr]]] = [
    (1 + a*x**2 + b*x**2 + O(x**4), x**2), (1 + x + O(x**2), x**2), (a*x*y + b*x*y + O(x**2*y**2), x*y),
    (a/x + b/x + O(x**2), 1/x), (a*sqrt(x) + b*sqrt(x) + O(x**2), sqrt(x)), (a*x**2 + b*x**2 + O(x**3), x**2),
    (a*sin(x) + b*sin(x) + O(x**2), sin(x)), (a*x + b*x + O(x**2), -x), (a*x + b*x + O(x**2), x), (O(y**2), x),
    (O(x**2), y), (y + O(y**2), x), (x + x*y + O(y**2), x),
]


@pytest.mark.parametrize('case', range(len(COLLECTED)))
def test_collected_order_terms(case: int) -> None:
    e, pattern = COLLECTED[case]
    for distribute in (True, False):
        assert _text(lambda: _collect(e, pattern, False, distribute)) == \
            _text(lambda: radicals.collect(e, pattern, distribute_order_term=distribute))
        assert _text(lambda: _collect_dict(e, pattern, False, distribute)) == \
            _text(lambda: radicals.collect_dict(e, pattern, distribute_order_term=distribute))


def test_denominators_of_exponentials() -> None:
    for e in (exp(-A), exp(-A)*B, exp(-x), exp(-x)*A, (B + exp(-A))*B, x*exp(-A)/y):
        numerator, denominator = rc.as_numer_denom(e)
        assert (numerator, denominator) == e.as_numer_denom(), e
        assert rc.core_extra_call('normal', e) == e.normal(), e


# ---------------------------------------------------------------------------
# matrices

def _floats(rows: Sequence[Sequence[float]]) -> ExprMatrix:
    return ExprMatrix.from_rows([[Float(v) for v in row] for row in rows])


def test_lu_of_floats() -> None:
    for M in (_floats([[1.2, 0.9, 0.3], [0.4, 0.3, 0.9], [0.1, 0.2, 0.3]]), _floats([[1e-20, 1.0], [1.0, 1.0]]),
              _floats([[1.2, 0.9], [0.4, 0.3]]).applyfunc(lambda e: (1 + I)*e), ExprMatrix.from_rows([[1, 1], [4, 5]]),
              _floats([[0.0, 2.0, 1.0], [1e-3, 1.0, 5.0], [-3.0, 0.5, 0.25], [0.5, 4.0, 1.0]])):
        got, expected = _lu(M), decompositions.lu(M)
        assert got.permutation == expected.permutation and got.rank == expected.rank
        assert_close(lambda: Tuple(_encoded(got.L), _encoded(got.U)), lambda: Tuple(_encoded(expected.L), _encoded(expected.U)))


def test_guard_digits() -> None:
    s = Symbol('s')
    for M in (_floats([[2.0, 1.0, 0.0], [0.0, 2.0000001, 1.0], [0.0, 0.0, 1.9999999]]), _floats([[1.0, 1.0], [-1e-12, 1.0]]),
              ExprMatrix.from_rows([[2, 1], [0, 2 + Rational(1, 10**8)]]), ExprMatrix.from_rows([[1, 2], [2, 1]]),
              ExprMatrix.from_rows([[1, s], [2, 1]])):
        assert _text(lambda: _matrices('matfunctions', 'float_guard_digits', M)) == \
            _text(lambda: matrix_functions.float_guard_digits(M))


def test_matrices_with_a_relation_between_their_entries() -> None:
    one = sin(t)**2 + cos(t)**2
    zero = one - 1
    root = Integer(-2)**Rational(1, 3)
    for M in (ExprMatrix.from_rows([[1, 1], [1, one]]), ExprMatrix.from_rows([[one, 1], [1, 1]]),
              ExprMatrix.from_rows([[zero, 1], [1, 1], [0, 1]]), ExprMatrix.from_rows([[zero, zero]]),
              ExprMatrix.from_rows([[1, 2, 3], [one, 2, 4], [0, 0, 1]]),
              ExprMatrix.from_rows([[sin(t), cos(t)], [-cos(t), sin(t) - 1/sin(t)]]),
              ExprMatrix.from_rows([[1, root], [root**2, -2]])):
        assert _text(lambda: _matrices('linalg', 'rank', M)) == _text(lambda: linalg.rank(M)), M
        assert _text(lambda: _rref(M)) == _text(lambda: linalg.rref(M)), M
        assert _text(lambda: [_decoded(v) for v in _matrices('linalg', 'nullspace', M).args]) == \
            _text(lambda: linalg.nullspace(M)), M
        if M.rows == M.cols:
            assert _text(lambda: _decoded(_matrices('linalg', 'inverse', M))) == _text(lambda: linalg.inverse(M)), M


# ---------------------------------------------------------------------------
# domains

Number = Union[int, Fraction]


def _rows(rows: Sequence[Sequence[Number]]) -> Basic:
    return Tuple(*[Tuple(*[to_expr(v) for v in row]) for row in rows])


def _domain_matrix(domain: str, name: str, rows: Sequence[Sequence[Number]], *args: Basic) -> Basic:
    return _call('domain_matrix', Symbol(domain), Symbol(name), _rows(rows), *args)


def test_domain_matrices() -> None:
    M, half = [[1, 2], [3, 4]], [[Fraction(1, 3)], [Fraction(1, 2)]]
    integers = DomainMatrix(M, ZZ)
    # the domains of the two matrices must be the same (of two kinds, they have two types in the port)
    for name in ('add', 'sub', 'mul', 'hstack', 'solve_den'):
        with pytest.raises(ValueError, match=r'matrices over GF\(7\) and GF\(5\)'):
            _domain_matrix('GF(7)', name, M, _rows(M), Symbol('GF(5)'))
    seven = DomainMatrix(M, GF(7))
    assert _domain_matrix('GF(7)', 'mul', M, _rows(M)) == _rows((seven*seven).rows)
    assert _domain_matrix('GF(7)', 'sub', M, _rows(M)) == _rows((seven - seven).rows)
    assert _domain_matrix('ZZ', 'hstack', M, _rows([[5], [6]])) == _rows(integers.hstack(DomainMatrix([[5], [6]], ZZ)).rows)
    # the explicit conversions
    rational, modular = integers.convert_to(QQ), integers.convert_to(GF(7))
    assert _domain_matrix('ZZ', 'convert_to', M, Symbol('QQ')) == Tuple(Symbol(repr(rational)), _rows(rational.rows))
    assert _domain_matrix('ZZ', 'convert_to', M, Symbol('GF(7)')) == Tuple(Symbol(repr(modular)), _rows(modular.rows))
    with pytest.raises(ValueError):
        _domain_matrix('QQ', 'convert_to', half, Symbol('ZZ'))
    solution = rational.solve_den(DomainMatrix(half, QQ))
    assert solution is not None
    assert _domain_matrix('QQ', 'solve_den', rational.rows, _rows(half)) == Tuple(_rows(solution[0].rows), to_expr(solution[1]))
    residues = modular.solve_den(DomainMatrix([[1], [2]], GF(7)))
    assert residues is not None
    assert _domain_matrix('GF(7)', 'solve_den', M, _rows([[1], [2]])) == \
        Tuple(_rows(residues[0].rows), to_expr(residues[1]))
    with pytest.raises(ValueError, match='not square'):
        _domain_matrix('ZZ', 'inv_den', [[1, 0], [0, 1], [0, 0]])


def _convert(k1: AlgebraicField, v: Sequence[Fraction], k0: AlgebraicField) -> list[Fraction]:
    def numbers(w: Sequence[Fraction]) -> Basic:
        return Tuple(*[to_expr(e) for e in w])
    found = _call('algebraic_convert', numbers(k1.minpoly), k1.alpha_expr, numbers(k0.minpoly), k0.alpha_expr, numbers(v))
    out: list[Fraction] = []
    for e in found.args:
        assert isinstance(e, Rational)
        out.append(Fraction(e.p, e.q))
    return out


def test_conversions_between_number_fields() -> None:
    F = Fraction
    fields = [AlgebraicField([F(1), F(0), F(-2)], t), AlgebraicField([F(1), F(0), F(-3)], t),
              AlgebraicField([F(1), F(0), F(0), F(0), F(-2)], t), AlgebraicField([F(1), F(0), F(-2)], t**2),
              AlgebraicField([F(1), F(0), F(-2)], sqrt(2)), AlgebraicField([F(1), F(0), F(-2)], -sqrt(2)),
              AlgebraicField([F(1), F(0), F(-3)], sqrt(3))]
    elements: list[list[Fraction]] = [[], [F(5, 3)], [F(1), F(0)], [F(3), F(1)]]
    for k1 in fields:
        for k0 in fields:
            for v in elements:
                assert _text(lambda: _convert(k1, v, k0)) == _text(lambda: k1.convert(v, k0)), (k1, v, k0)
    assert _convert(fields[2], [F(3), F(1)], fields[3]) == [F(3), F(0), F(1)]
    assert _convert(fields[4], [F(1), F(3)], fields[5]) == [F(-1), F(3)]


def test_relations_are_simplified() -> None:
    for e in (Eq(exp(x) + exp(-x), 1), Tuple(cosh(x)**2 - sinh(x)**2, 1), Eq(sin(x)**2 + cos(x)**2, x)):
        assert _trigsimp(e) == trigonometry.trigsimp(e) and _exptrigsimp(e) == trigonometry.exptrigsimp(e), e
        assert _futrig(e) == trigonometry.futrig(e), e
    assert _exptrigsimp(Eq(tan(x), exp(x) + exp(-x))) == trigonometry.exptrigsimp(Eq(tan(x), exp(x) + exp(-x)))
