"""The noon round in the Rust port against the Python: polynomials whose
coefficients are ``CRootOf`` numbers (task PR: the number field of the root,
exact zeros over ``EX``, the roots of such polynomials) and the full partial
fraction decomposition with parameters and algebraic numbers together, with
the cases of the isolated values of the parameters (task PA). The regression
tests of the Python, ``polys/tests/test_noon_PR.py`` and ``test_noon_PA.py``,
which check the answers numerically against mpmath's roots, are run with the
functions of the port, and the answers are compared with those of the
Python. The arithmetic of ``_TowerField`` is a unit test of the crate."""
from __future__ import annotations

from typing import Callable, Final, Optional, Sequence, Union

import pytest

from sympy_extras.core import E, I, Integer, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import false, true
from sympy_extras.functions import exp, log
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.polys import complexrootof, partfrac
from sympy_extras.polys.complexrootof import ComplexRootOf
from sympy_extras.polys.numberfieldpolys import algebraic_atoms, extension_atoms
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel, degree, factor, gcd
from sympy_extras.polys.tests import test_noon_PA as known_fractions
from sympy_extras.polys.tests import test_noon_PR as known_roots

from .conftest import load

rc = load('sympy_extras_rs.core')
x, y, a, b = Symbol('x'), Symbol('y'), Symbol('a'), Symbol('b')
#: the real root of y**3 - y - 1, a complex one, and a root of degree 4
r: Final = ComplexRootOf(y**3 - y - 1, 0)
c: Final = ComplexRootOf(y**3 - y - 1, 1)
q: Final = ComplexRootOf(y**4 + y + 1, 2)
#: r**3 - r - 1, which is 0
HIDDEN: Final[Expr] = r**3 - r - 1

Extension = Union[None, bool, Expr, list[Expr]]


def _call(name: str, *args: Basic) -> Basic:
    """A function of ``logic_call`` of the port."""
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _polytools(name: str, args: Sequence[Basic], gens: Sequence[Basic] = ()) -> Basic:
    found = rc.polytools_call(name, list(args), list(gens))
    assert isinstance(found, Basic)
    return found


def _extension(extension: Extension) -> Basic:
    if extension is None or extension is False:
        return false
    if extension is True:
        return true
    return Tuple(*extension) if isinstance(extension, list) else Tuple(extension)


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python

def rust_all_roots(f: Expr, v: Symbol, radicals: bool = True) -> list[Expr]:
    return [as_expr(z) for z in _call('all_roots', f, v, true if radicals else false).args]


def rust_real_roots(f: Expr, v: Symbol, radicals: bool = True) -> list[Expr]:
    return [as_expr(z) for z in _call('real_roots', f, v, true if radicals else false).args]


def rust_root_count(f: Expr, v: Symbol) -> tuple[int, int]:
    real, every = _call('root_count', f, v).args
    assert isinstance(real, Integer) and isinstance(every, Integer)
    return real.p, every.p


def rust_rootof(f: Expr, k: int, v: Optional[Symbol] = None, radicals: bool = True) -> Expr:
    return as_expr(_call('rootof', f, Integer(k), Integer(0) if v is None else v, true if radicals else false))


def rust_roots(f: Expr, *gens: Expr) -> dict[Expr, int]:
    found = rc.roots(f, list(gens))
    assert isinstance(found, dict)
    return found


def rust_factor(f: Expr, *gens: Expr, extension: Extension = None) -> Expr:
    return as_expr(_polytools('factor_ext', [f, _extension(extension)], gens))


def rust_gcd(f: Expr, g: Expr, *gens: Expr, extension: Extension = None) -> Expr:
    return as_expr(_polytools('gcd_ext', [f, g, _extension(extension)], gens))


def rust_cancel(f: Expr, *gens: Expr, extension: Extension = None) -> Expr:
    return as_expr(_polytools('cancel_ext', [f, _extension(extension)], gens))


def rust_expand(e: Expr, complex: bool = False) -> Expr:
    found = rc.expand(e, complex=complex)
    assert isinstance(found, Expr)
    return found


def rust_apart(f: Expr, v: Symbol, full: bool = False, cases: bool = False) -> Expr:
    if cases:
        return as_expr(_polytools('apart_cases', [f, true if full else false], [v]))
    return as_expr(_polytools('apart_full' if full else 'apart', [f], [v]))


# ---------------------------------------------------------------------------
# the regression tests of the Python with the functions of the port

@pytest.mark.parametrize('name', [
    'test_roots_with_crootof_coefficients', 'test_roots_hidden_zero_leading_coefficient',
    'test_all_roots_of_algebraic_coefficients_as_sympy', 'test_roots_of_algebraic_coefficients_numerically'])
def test_known_roots(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    functions: dict[str, Callable[..., object]] = {
        'all_roots': rust_all_roots, 'real_roots': rust_real_roots, 'root_count': rust_root_count,
        'rootof': rust_rootof, 'roots': rust_roots, 'expand': rust_expand}
    for key, function in functions.items():
        assert hasattr(known_roots, key)
        monkeypatch.setattr(known_roots, key, function)
    vars(known_roots)[name]()


@pytest.mark.parametrize('name', [
    'test_full_decomposition_with_parameters_and_algebraic_numbers', 'test_one_sum_for_each_irreducible_factor',
    'test_cases_of_isolated_parameter_values', 'test_cases_where_a_sum_loses_roots',
    'test_full_decomposition_with_a_transcendental_coefficient',
    'test_decomposition_with_algebraic_numbers_in_the_numerator_only',
    'test_no_cancellation_over_EX_and_inverses_by_elimination'])
def test_known_fractions(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert hasattr(known_fractions, 'apart')
    monkeypatch.setattr(known_fractions, 'apart', rust_apart)
    vars(known_fractions)[name]()


# ---------------------------------------------------------------------------
# the roots

ROOTS: Final[list[Expr]] = [
    x**2 - r, x**2 - c, x**3 - r, x - r, expand((x - r)**2), r*x**2 - 1, x**4 - r*x - c, x**2 + 1 - I*r, x**2 - q,
    c*x**2 + x + ComplexRootOf(y**3 - y - 1, 2), x**3 - sqrt(2)*r, x**2 - 4*r, 7*x**2 - r, x**2 - I, x**2 - sqrt(2),
    expand((x**2 - r)**2*(x - 1)), HIDDEN*x**2 + x - 1, (r**3 - r)*x**2 - 2, x**2 - sqrt(2)*x + I]


@pytest.mark.parametrize('f', ROOTS, ids=str)
def test_roots_agree(f: Expr) -> None:
    for radicals in (True, False):
        assert rust_all_roots(f, x, radicals) == complexrootof.all_roots(f, x, radicals)
        assert rust_real_roots(f, x, radicals) == complexrootof.real_roots(f, x, radicals)
    count = complexrootof.root_count(f, x)
    assert rust_root_count(f, x) == count
    for k in range(-count[1], count[1]):
        assert rust_rootof(f, k, x, False) == complexrootof.rootof(f, k, x, radicals=False)
    with pytest.raises(IndexError):
        rust_rootof(f, count[1], x)


def test_node_with_algebraic_coefficients() -> None:
    for f in ROOTS:
        for k in range(complexrootof.root_count(f, x)[1]):
            node = ComplexRootOf(f, k)
            assert _call('complex_root_of', f, Integer(k)) == node
            ground, n, rational = _call('crootof_data', node).args
            assert ground.args == node.ground_coefficients and n == Integer(node.degree)
            assert (rational == true) is node.has_rational_coefficients
            g, index = node.address()
            assert _call('crootof_address', node) == Tuple(Tuple(*map(Integer, g)), Integer(index))
    # the variable is bound, the index is not; a number is equal to the root exactly
    s = ComplexRootOf(x**2 - r, 1)
    for other, same in ((ComplexRootOf(y**2 - r, 1), True), (ComplexRootOf(x**2 - r, 0), False)):
        assert (rust_expand(s - other) == 0) is same is (expand(s - other) == 0)


def test_refused_coefficients() -> None:
    for f in (x**2 - pi, x**2 - a*x + r, x**2 - E*r):
        with pytest.raises(NotImplementedError) as python:
            complexrootof.rootof(f, 0, x)
        with pytest.raises(NotImplementedError) as rust:
            rust_rootof(f, 0, x)
        assert str(rust.value) == str(python.value)
    with pytest.raises(NotImplementedError):
        _call('complex_root_of', x**2 - pi, Integer(0))


def test_roots_over_the_field_of_a_root() -> None:
    for f in (x**2 - r**2, x**3 - r, HIDDEN*x**2 + x - 1, HIDDEN*x**3 + x**2 - 1, x**2 - r):
        assert rust_roots(f, x) == roots(f, x)


# ---------------------------------------------------------------------------
# the number fields of the roots and the zeros of EX

def test_atoms() -> None:
    for e in (x**2 - r*sqrt(Integer(2)), r*c + I, x + r**2, (1 + r)*x):
        assert list(_polytools('algebraic_atoms', [e]).args) == algebraic_atoms(e)
    for extension in ([r], [r**2 + 1], [r, sqrt(Integer(2))], [c*I]):
        assert list(_polytools('extension_atoms', extension).args) == extension_atoms(extension)


def test_extension_with_crootof() -> None:
    f = x**3 - x - 1
    quadratic = x**2 + r*x + r**2 - 1
    assert rust_factor(f, extension=r) == factor(f, extension=r) == (x - r)*quadratic
    assert rust_factor(x**2 - r**2, extension=True) == factor(x**2 - r**2, extension=True) == (x - r)*(x + r)
    assert rust_gcd(f, x - r, extension=True) == gcd(f, x - r, extension=True) == x - r
    assert rust_gcd(f, x - c, x) == gcd(f, x - c, x) == x - c
    assert rust_cancel(f/(x - r), extension=True) == cancel(f/(x - r), extension=True) == quadratic
    # two atoms: the powers of the root are reduced below its degree
    fields: list[Expr] = [r, sqrt(Integer(2))]
    assert rust_factor(f, extension=fields) == factor(f, extension=fields) == (x - r)*quadratic
    text = _polytools('poly_mul', [x**2 - r, Integer(1), Tuple(x), Tuple(x), Tuple(r)])
    assert str(text) == str(Poly(x**2 - r, x, extension=r))


def test_hidden_zeros_over_EX() -> None:
    f = x**3 - x - 1
    for root in (r, c):
        text = str(_polytools('poly_gcd', [f, x - root, Tuple(x), Tuple(x), false]))
        assert text == str(Poly(f, x).gcd(Poly(x - root, x)))
        # the remainder of the division is zero
        assert str(_polytools('exquo', [f, x - root], [x])) == str(Poly(f, x).exquo(Poly(x - root, x)))
    for e in (HIDDEN + x, HIDDEN*x**2 + x):
        assert rc.polytools_call('degree', [e], [x]) == degree(e, x) == 1


# ---------------------------------------------------------------------------
# the partial fractions

def _terms(e: Expr) -> list[str]:
    """The terms as text, sorted: the order in which two ``RootSum`` are
    printed is that of the numbers of their dummies."""
    return sorted(str(t) for t in Add.make_args(e))


FULL: Final[list[Expr]] = [
    1/((x**2 + a)**2*(x - I)), 1/(x**2 + I*a)**2, 1/(x**2 - 2*a*x + I)**2, (x + I*a)/((x**2 + a)*(x**3 + x + I)),
    1/((x - I)*(a*x + 1)*(x**2 + a)**2), (a*x**3 + I)/(x**2 + 2**Rational(1, 3)*a)**2, 1/(x**2 + pi),
    1/(x**2 + exp(a) + exp(2*a)), 1/((x - I)*(x**2 + pi*a)), 1/(x**2 + E)**2, 1/(x**2 + log(a))**2]


@pytest.mark.parametrize('f', FULL, ids=str)
def test_full_agrees(f: Expr) -> None:
    assert _terms(rust_apart(f, x, full=True)) == _terms(partfrac.apart(f, x, full=True))


def test_numerators_agree() -> None:
    for f in ((3*a*x/2 + 2*x**2 - I/2)/x**6, (a*x + sqrt(2))/(x**2 + 1)**3, (a*x**2 + I)/((x - 1)**2*(x + 2)),
              (a/2 - 2*2**Rational(1, 3)*x)/((x - a)*(x - 2))):
        assert _terms(rust_apart(f, x)) == _terms(partfrac.apart(f, x))


def test_refused_fractions() -> None:
    # (1/(x**2 + sqrt(a)) and 1/((x**2 + E)*(x**2 + pi)) are decomposed since batch 40: test_wave33_matrices_agree)
    for f in (1/(x**2 + log(a) + sqrt(a)), 1/((x**2 + log(Integer(2)))*(x**2 + log(Integer(3))))):
        with pytest.raises(NotImplementedError) as python:
            partfrac.apart(f, x, full=True)
        with pytest.raises(NotImplementedError) as rust:
            rust_apart(f, x, full=True)
        assert str(rust.value) == str(python.value)


@pytest.mark.parametrize('f, full', [
    (1/((x - a)*(x - 1)), False), (1/(x**2 + a), True), (1/((x - a)*(x - b)), False), (1/(a*x**2 + I), True),
    ((x + a)/((x - 1)**2*(x - a)), False), (1/((a*x + 1)*(x + 1)), True), (1/((x - 1)*(x + 2)), False),
    (1/((x - I*a)*(x + 1)), False)], ids=str)
def test_cases_agree(f: Expr, full: bool) -> None:
    found, expected = rust_apart(f, x, full, cases=True), partfrac.apart(f, x, full=full, cases=True)
    assert isinstance(found, Piecewise) is isinstance(expected, Piecewise)
    if not (isinstance(found, Piecewise) and isinstance(expected, Piecewise)):
        assert _terms(found) == _terms(expected)
        return
    assert [pair.args[1] for pair in found.args] == [pair.args[1] for pair in expected.args]
    for ours, theirs in zip(found.args, expected.args):
        assert _terms(as_expr(ours.args[0])) == _terms(as_expr(theirs.args[0]))
