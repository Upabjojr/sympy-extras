"""The Diophantine equations and the quadratic forms in the Rust port,
against the Python on the inputs of its regression tests
(``ntheory/tests/test_quadratic_forms.py``,
``ntheory/tests/test_residue_ntheory.py``,
``solvers/tests/test_diophantine.py``,
``solvers/tests/test_diophantine_quadratic.py``,
``solvers/tests/test_diophantine_curves.py``,
``solvers/tests/test_thue_native.py``)."""
from __future__ import annotations

import random
from fractions import Fraction
from typing import Callable, Optional, Sequence, Union

import pytest

from sympy_extras.core import Eq, Expr, Integer, Rational, Symbol, Tuple, expand
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import to_expr
from sympy_extras.ntheory import divisors, is_square, sqrt_mod, sqrt_mod_all
from sympy_extras.ntheory import quadratic_forms as qf
from sympy_extras.solvers import diophantine_curves as dc
from sympy_extras.solvers import diophantine_quadratic as dq
from sympy_extras.solvers.diophantine import (DiophantineEquation, classify_diop, cornacchia, diop_bf_DN, diop_DN,
                                               diop_general_pythagorean, diop_general_sum_of_even_powers,
                                               diop_general_sum_of_squares, diop_linear, diop_quadratic, diop_solve,
                                               diop_ternary_quadratic, diophantine, find_DN, partition, permute_signs,
                                               power_representation, prime_as_sum_of_two_squares, signed_permutations,
                                               square_factor, sum_of_four_squares, sum_of_squares,
                                               sum_of_three_squares, transformation_to_DN)
from sympy_extras.solvers.thue_equation import ThueEquation

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, z, w, t = (Symbol(name, integer=True) for name in 'xyzwt')
NONE = Symbol('NONE')

#: what the functions take and return: compared after :func:`_plain`
Value = Union[Basic, int, Fraction, None, Sequence['Value'], set['Value'], dict[Expr, 'Value']]


def _argument(v: object) -> Basic:
    if v is None:
        return NONE
    if isinstance(v, Basic):
        return v
    if isinstance(v, int):
        return Integer(int(v))
    if isinstance(v, Fraction):
        return Rational(v.numerator, v.denominator)
    if isinstance(v, (list, tuple)):
        return Tuple(*[_argument(e) for e in v])
    raise TypeError(type(v).__name__)


def _plain(v: object) -> object:
    """A result without the types which differ between the two: ``Tuple``,
    lists and tuples are tuples, sets are frozen."""
    if v is None or v == NONE:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, Integer):
        return v.p
    if isinstance(v, Rational):
        return Fraction(v.p, v.q)
    if isinstance(v, Fraction) and v.denominator == 1:
        return v.numerator
    if isinstance(v, Tuple):
        return tuple(_plain(e) for e in v.args)
    if isinstance(v, qf.BinaryQuadraticForm):
        return (v.a, v.b, v.c)
    if isinstance(v, (list, tuple)):
        return tuple(_plain(e) for e in v)
    if isinstance(v, (set, frozenset)):
        return frozenset(_plain(e) for e in v)
    if isinstance(v, dict):
        return tuple((_plain(a), _plain(b)) for a, b in v.items())
    return v


def _outcome(f: Callable[[], object]) -> object:
    """The result, or the name of the exception."""
    try:
        return _plain(f())
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__


def _agree(python: Callable[[], object], name: str, *args: object) -> object:
    """The result of Python, equal to that of the Rust function ``name``."""
    expected = _outcome(python)
    found = _outcome(lambda: rc.logic_call('diophantine', [Symbol(name), *[_argument(a) for a in args]]))
    if isinstance(expected, frozenset) and isinstance(found, tuple):
        assert len(set(found)) == len(found)
        found = frozenset(found)
    assert found == expected, (name, args)
    return expected


# ---------------------------------------------------------------------------
# ntheory

def test_square_roots_modulo_n() -> None:
    for n in range(1, 60):
        for a in range(-3, n + 3):
            _agree(lambda: sqrt_mod_all(a, n), 'sqrt_mod_all', a, n)
    rng = random.Random(3)
    for n in [rng.randrange(2, 10**9) for _ in range(40)] + [2**20*3**5, 5**7*7**3, 2**3*3**2*5**2*7**2, 10007**2]:
        for a in [rng.randrange(n) for _ in range(3)] + [0, 1, 4, n - 1]:
            _agree(lambda: sqrt_mod_all(a, n), 'sqrt_mod_all', a, n)
            _agree(lambda: sqrt_mod(a, n), 'sqrt_mod', a, n)
    assert _agree(lambda: sqrt_mod(3, 7), 'sqrt_mod', 3, 7) is None
    assert _agree(lambda: sqrt_mod_all(2, -7), 'sqrt_mod_all', 2, -7) == (3, 4)
    _agree(lambda: sqrt_mod_all(2, 0), 'sqrt_mod_all', 2, 0)


def test_divisors_and_squares() -> None:
    for n in list(range(1, 200)) + [2**10*3**4*7, 720720, -36, 0]:
        _agree(lambda: divisors(n), 'divisors', n)
    for n in list(range(-5, 50)) + [10**40, 10**40 + 1]:
        _agree(lambda: is_square(n), 'is_square', n)


FORMS = [(1, 0, 1), (1, 1, 1), (2, 1, 3), (3, 2, 5), (6, 6, 6), (-2, 1, -3), (4, 4, 5), (3, 3, 3), (5, 4, 5),
         (-7, -23, -19), (29, 41, 17), (1, 0, -2), (3, 5, -7), (1, 1, -1), (2, 0, -5), (-4, 2, 3), (6, 0, -3), (4, 2, -3),
         (1, 0, -3), (-1, 0, 3), (17, -45, 20), (1, 0, -1), (2, 5, 2), (0, 3, 0), (0, 1, 4), (1, 2, 1)]


@pytest.mark.parametrize('index', range(len(FORMS)))
def test_binary_quadratic_forms(index: int) -> None:
    coefficients = FORMS[index]
    f = qf.BinaryQuadraticForm(*coefficients)
    _agree(f.is_reduced, 'form_is_reduced', coefficients)
    _agree(f.reduction, 'form_reduction', coefficients)
    _agree(f.cycle, 'form_cycle', coefficients)
    _agree(f.automorphs, 'form_automorphs', coefficients)
    _agree(f.fundamental_automorph, 'form_fundamental_automorph', coefficients)
    for other in FORMS:
        g = qf.BinaryQuadraticForm(*other)
        _agree(lambda: f.equivalence(g), 'form_equivalence', coefficients, other)
    for m in ((2, 1, 1, 1), (3, 5, 1, 2), (0, -1, 1, 4)):
        h = f.transform(m)
        _agree(lambda: h.equivalence(f), 'form_equivalence', (h.a, h.b, h.c), coefficients)

    def representations(n: int) -> object:
        found = f.representations(n)
        return (found.points, found.automorph)
    for n in [-60, -6, -3, -1, 0, 1, 2, 3, 7, 12, 25, 35, 60, 1105, 4900]:
        _agree(lambda: representations(n), 'form_representations', coefficients, n)
        if n:
            # for n = 0 the orbit of (0, 0) by the automorph never leaves the box
            _agree(lambda: f.representations(n).within(200), 'form_representations_within', coefficients, n, 200)


def test_class_numbers() -> None:
    for D in list(range(-200, 200)) + [229, 316, 4*229, -163, 4*61, 409]:
        _agree(lambda: qf.reduced_forms(D), 'reduced_forms', D)
        _agree(lambda: qf.reduced_forms(D, primitive=False), 'reduced_forms', D, 0)
        _agree(lambda: qf.class_number(D), 'class_number', D)
        _agree(lambda: qf.class_number(D, narrow=True), 'class_number', D, 1)
        _agree(lambda: qf.fundamental_pell4(D), 'fundamental_pell4', D, 1)
        _agree(lambda: qf.fundamental_pell4(D, norm=-1), 'fundamental_pell4', D, -1)
    assert qf.class_number(-71) == 7 and qf.class_number(4*82) == 4
    for n in range(-2, 120):
        _agree(lambda: qf.hurwitz_class_number(n), 'hurwitz_class_number', n)


def test_symbols_and_sums_of_squares() -> None:
    for a in range(-20, 21):
        for n in range(-12, 13):
            _agree(lambda: qf.kronecker_symbol(a, n), 'kronecker_symbol', a, n)
    for d in range(-1, 9):
        for n in range(-1, 40):
            _agree(lambda: qf.squares_r(d, n), 'squares_r', d, n)
    rng = random.Random(3)
    for _ in range(150):
        a, b = (rng.choice([-1, 1])*rng.randint(1, 60) for _ in range(2))
        for p in [0, 2, 3, 5, 7]:
            _agree(lambda: qf.hilbert_symbol(a, b, p), 'hilbert_symbol', a, b, p)
            _agree(lambda: qf.is_local_square(a, p), 'is_local_square', a, p)
    _agree(lambda: qf.hilbert_symbol(0, 1, 2), 'hilbert_symbol', 0, 1, 2)


def test_isotropy() -> None:
    rng = random.Random(4)
    for _ in range(150):
        a = [rng.choice([-1, 1])*rng.randint(1, 40) for _ in range(rng.randint(1, 5))]
        _agree(lambda: qf.anisotropic_place(a), 'anisotropic_place', a)
        _agree(lambda: qf.is_isotropic(a), 'is_isotropic', a)
        for p in (0, 2, 3, 5):
            _agree(lambda: qf.is_locally_isotropic(a, p), 'is_locally_isotropic', a, p)
    half = Fraction(1, 2)
    G = [[Fraction(0), half, half], [half, Fraction(0), half], [half, half, Fraction(0)]]
    identity = [[Fraction(int(i == j)) for j in range(3)] for i in range(3)]
    for gram in (G, identity):
        _agree(lambda: qf.rational_diagonalization(gram), 'rational_diagonalization', gram)
        _agree(lambda: qf.form_anisotropic_place(gram), 'form_anisotropic_place', gram)
        for m in (Fraction(7), Fraction(7, 4), Fraction(6), Fraction(0)):
            _agree(lambda: qf.represents_rationally(gram, m), 'represents_rationally', gram, m)


def test_pell_fundamental_solutions() -> None:
    for D in [2, 3, 5, 6, 7, 8, 10, 13, 22, 29, 31, 46, 61, 94, 109, 151, 4, 0, -2]:
        for N in range(-30, 31):
            _agree(lambda: qf.pell_fundamental_solutions(D, N), 'pell_fundamental_solutions', D, N)
    # the period of sqrt(10**10 + 19) is long
    D = 10**10 + 19
    for N in [-3*7*11*13, 1, 5*13*17*29*37, 10**12 + 39]:
        _agree(lambda: qf.pell_fundamental_solutions(D, N), 'pell_fundamental_solutions', D, N)
    assert _agree(lambda: qf.pell_fundamental_solutions(8, -28), 'pell_fundamental_solutions', 8, -28) == \
        ((-2, 2), (2, 2))


# ---------------------------------------------------------------------------
# solvers/diophantine.py

CLASSIFIED: list[Expr] = [
    4*x + 6*y - 4, x**2 - 4, x**2 + 3*x*y - y + 1, x**2 + y**2 - z**2 + x, x**2 + 2*y**2 - 3*z**2, x**2 + x*y - z**2,
    x**2 + y**2 + z**2 + w**2 + x - 3, x*y + z*w, x**2 + y**2 + z**2 + w**2 - 7, 4*x**2 + y**2 + z**2 - w**2,
    x**3 - 2*y**3 - 1, x**4 + y**4 + z**4 - 17, x**4 - x*y**3 + 2*y**4 - 1, x + 3*y - 4*z + 5, x**3*y + x + 2,
    x/2 + y, Integer(3)]


def test_classification() -> None:
    for eq in CLASSIFIED:
        expected = _outcome(lambda: classify_diop(eq))
        found = _outcome(lambda: rc.logic_call('diophantine', [Symbol('classify_diop'), eq]))
        if isinstance(expected, tuple):
            symbols, coefficients, kind = expected
            assert isinstance(found, tuple) and isinstance(coefficients, tuple) and isinstance(found[1], tuple)
            assert found[0] == symbols and set(found[1]) == set(coefficients) and str(found[2]) == kind, eq
        else:
            assert found == expected, eq


def _equations() -> list[Expr]:
    p, q = Symbol('p', positive=True, integer=True), Symbol('q', positive=True, integer=True)
    t0 = Symbol('t_0', integer=True)
    binary = [(0, 1, 0, 2, -3, 1), (0, 2, 0, 4, 6, 12), (1, -2, 1, -1, 0, 0), (4, -4, 1, 2, -1, -6), (1, 0, -1, 0, 0, -3),
              (1, -3, 2, -1, 0, 5), (2, -1, -1, 3, 3, 0), (1, 0, -4, 1, -2, 0), (1, 0, 1, 0, 0, -25),
              (3, 2, 5, -4, 1, -30), (1, 0, -2, 0, 0, -1), (1, -4, 1, 0, 0, -1), (1, 0, -3, 2, 0, -2),
              (3, 0, -5, 0, 0, -7), (1, -1, -1, 0, 1, -1)]
    result = [to_expr(a*x**2 + b*x*y + c*y**2 + d*x + e*y + f) for a, b, c, d, e, f in binary]
    return result + [
        # linear equations
        3*x + 5*y - 7, 2*x + 4*y - 3, x + 10*y + 100*z - 321, 4*x + 3*y - 4*z + 5, 6*x + 10*y + 15*z - 1,
        9*x - 12*y + 21*z + 6*w - 3, 7*x - 7, 12*x - 18*y - 30, x/2 + y/3 - 1, 3*x + 2*y - 6, 2*t0 + 3*y - 5,
        # one unknown, denominators, assumptions
        x**3 - 6*x**2 + 11*x - 6, 2*x**2 - 3*x - 2, (x**2 - 1)/(x - 1), p**2 + q**2 - 25,
        # binary quadratics with finitely many solutions
        x**2 - 3*x*y + 2*y**2 - x + 5, x**2 - y**2 - 3, x*y - 6, 2*x**2 + 3*y**2 - 35,
        # cones, also the degenerate and the large anisotropic ones
        x**2 + y**2 - z**2, 2*x**2 + y**2 - 2*z**2, x**2 + x*y - 3*z**2 + y*z, x**2 - 5*y**2 + 4*z**2 - x*z,
        x**2 + y**2 - 3*z**2, (x + y)**2 - 2*z**2, 1000003*x**2 + 1000117*y**2 - 3*z**2,
        x**2 + 4*y**2 + 9*z**2 - w**2, 4*x**2 + y**2 + z**2 - w**2,
        # sums of powers
        x**2 + y**2 + z**2 - 14, x**2 + y**2 + z**2 + w**2 - 30, x**4 + y**4 - 16, x**4 + y**4 + z**4 - 17,
        x**2 + y**2 + x - 6, x**2 - x*y + y**2 - 7,
        # binary forms
        x**3 - 2*y**3 - 1, x**3 + y**3 - 9, x**3 - y**3 - 7, x**3 + x*y**2 - 10, x**4 - 2*y**4 - 14,
        x**4 - 5*x**2*y**2 + 4*y**4 - 4, (x - y)**3 - 8, x**3 - 3*x*y**2 - y**3 - 1,
        (x - y)*(x**2 + y**2 - 2*z**2)]


EQUATIONS = _equations()


@pytest.mark.parametrize('index', range(len(EQUATIONS)))
def test_diophantine(index: int) -> None:
    eq = EQUATIONS[index]
    _agree(lambda: diophantine(eq), 'diophantine', eq)
    _agree(lambda: diop_solve(eq), 'diop_solve', eq)


def test_options_of_diophantine() -> None:
    eq: Expr
    for eq in [x**2 + y**2 + z**2 - 14, x**4 + y**4 - 16, x**2 + y**2 + x - 6, x**2 - x*y + y**2 - 7]:
        _agree(lambda: diophantine(eq, permute=True), 'diophantine', eq, None, None, 1)
    eq = x + 10*y + 100*z - 321
    _agree(lambda: diophantine(eq, syms=(y, z, x)), 'diophantine', eq, None, (y, z, x))
    eq = x**2 - 2*y - 7
    _agree(lambda: diophantine(eq, syms=(y, x)), 'diophantine', eq, None, (y, x))
    k = Symbol('k', integer=True)
    eq = 3*x + 5*y - 7
    _agree(lambda: diophantine(eq, k), 'diophantine', eq, k)
    relation = Eq(x**2 + y**2, 25)
    if isinstance(relation, Eq):
        _agree(lambda: diophantine(relation), 'diophantine', relation)


def test_linear_and_quadratic_solvers() -> None:
    for eq in [2*x + 4*y - 3, 2*x - 3*y - 5, x**2 - 1]:
        _agree(lambda: diop_linear(eq), 'diop_linear', eq)
    for eq in [x*y + 2*x - 3*y + 1, 3*x**2 + 2*x*y + 5*y**2 - 30, x**2 - 2*y**2 - 1, x + y]:
        _agree(lambda: diop_quadratic(eq), 'diop_quadratic', eq)
    for eq in [x**2 - 3*x*y - y**2 - 2*y + 1, 5*x**2 + x*y - 5*y**2 - 5*y - 4, 3*x**2 - 5*y**2 - 7 + 2*x]:
        _agree(lambda: transformation_to_DN(eq), 'transformation_to_DN', eq)
        _agree(lambda: find_DN(eq), 'find_DN', eq)
    for eq in [x**2 + 3*y**2 - z**2, x**2 + y**2 - 3*z**2, x*y + y*z + z*x, x**2 - y]:
        _agree(lambda: diop_ternary_quadratic(eq), 'diop_ternary_quadratic', eq)
    a, b, c, d = (Symbol(name, integer=True) for name in 'abcd')
    for eq in [a**2 + b**2 + c**2 - d**2, 9*a**2 + b**2 + 4*c**2 - d**2, a**2 + b**2 - 3*c**2]:
        _agree(lambda: diop_general_pythagorean(eq), 'diop_general_pythagorean', eq)
    eq = x**2 + y**2 + z**2 + w**2 - 30
    limit: Optional[int]
    for limit in (1, 2, None):
        _agree(lambda: diop_general_sum_of_squares(eq, limit), 'diop_general_sum_of_squares', eq, limit)
        powers = x**4 + y**4 + z**4 - 17
        _agree(lambda: diop_general_sum_of_even_powers(powers, limit), 'diop_general_sum_of_even_powers', powers, limit)


@pytest.mark.parametrize('D', [-7, -1, 0, 1, 2, 3, 4, 5, 6, 7, 13, 29, 61, 109, 986])
def test_pell(D: int) -> None:
    for N in [-12, -4, -3, -1, 0, 1, 2, 4, 5, 9, 20, 25, 100]:
        _agree(lambda: diop_DN(D, N), 'diop_DN', D, N)
        if D in (2, 5, 13):
            _agree(lambda: diop_bf_DN(D, N), 'diop_bf_DN', D, N)


def test_sums_of_powers() -> None:
    for a, b, m in [(2, 3, 35), (1, 1, 25), (1, 2, 129), (3, 5, 2389), (1, 7, 2**10 + 1), (1, 1, 1)]:
        _agree(lambda: cornacchia(a, b, m), 'cornacchia', a, b, m)
    for n in (24, -36, 1, 720):
        _agree(lambda: square_factor(n), 'square_factor', n)
    for p in [2, 3, 5, 13, 21, 1000000009, 2**61 - 1, 1009]:
        _agree(lambda: prime_as_sum_of_two_squares(p), 'prime_as_sum_of_two_squares', p)
    for n in list(range(150)) + [44542, 9634, 10**12 + 39]:
        _agree(lambda: sum_of_three_squares(n), 'sum_of_three_squares', n)
        _agree(lambda: sum_of_four_squares(n), 'sum_of_four_squares', n)
    for n, k, zeros in [(25, 2, True), (25, 2, False), (50, 3, True), (100, 4, False), (0, 2, True), (7, 3, True)]:
        _agree(lambda: list(sum_of_squares(n, k, zeros)), 'sum_of_squares', n, k, int(zeros))
    parts: Optional[int]
    for n, parts, zeros in [(5, 3, False), (5, None, False), (6, 4, True), (0, 2, True), (8, 1, False)]:
        _agree(lambda: list(partition(n, parts, zeros)), 'partition', n, parts, int(zeros))
    for n, e, k, zeros in [(1729, 3, 2, False), (-1729, 3, 2, False), (8, 3, 2, True), (16, 4, 3, True),
                           (3215, 2, 4, False), (5, 2, 1, False), (-5, 2, 2, False)]:
        _agree(lambda: list(power_representation(n, e, k, zeros)), 'power_representation', n, e, k, int(zeros))
    for values in [(0, 1, 2), (0, 1), (1, 2, 3), (1, 1)]:
        _agree(lambda: list(permute_signs(values)), 'permute_signs', values)
        _agree(lambda: list(signed_permutations(values)), 'signed_permutations', values)


# ---------------------------------------------------------------------------
# solvers/diophantine_quadratic.py

QUADRICS: list[Expr] = [
    x**2 + y**2 + z**2 + x - 7, x*y + y*z + z*x - 1, 2*x**2 - 3*y**2 + 5*z**2 + x*y - 7,
    2*x**2 + 3*y**2 + 5*z**2 + x*y - y*z + 4*x - 3*z - 40, -x**2 - y**2 - z**2 - x*y + 2*z + 11,
    x**2 + y**2 + z**2 + w**2 + x*y - 10, w**2 + x**2 + x + y**2 + z**2 - 3, x**2 + y**2 + z**2 + x*y + 1,
    x**2 + y**2 + z**2 + x*y + y*z + x*z + w**2 + w,
    # one unknown appears only linearly
    x**2 + y**2 + z - 7, x**2 + y**2 + 2*z - 7, x**2 + 3*y**2 + 5*z - 1, x*y + 2*z + 1,
    x**2 - x*y + 3*x + 6*z - 4*y + 2, x**2 + y**2 - z**2 + 2*w + 1, x**2 - 2*y**2 + 3*z + 6*w - 5,
    x**2 + 2*x*y + y**2 + 3*z - 5,
    # fewer unknowns
    (x + w)**2 + y**2 + z**2 - 14, (x + y)**2 + z**2 - 25, (x + 2*y)**2 - 2*z**2 - 7,
    (x - y)**2 + 3*(x - y)*z - z**2 + 1,
    # cones with a rational vertex
    x**2 - x + y**2 - z**2 + z, expand((x - 1)**2 + (y + 2)**2 - 2*(z - 3)**2), 4*x**2 + 4*x + 1 - 4*y**2 - 4*z**2,
    expand((x - 1)**2 + (y - 2)**2 - 3*(z + 1)**2),
    # no solutions
    x**2 + y**2 - 3*z**2 - 3, x**2 - 4*y**2 - 4*z**2 - 2, x**3 + y**3 + z**3 - 4,
    x**4 + y**4 + z**4 + w**4 + 16*x*y*z*w - 118]


@pytest.mark.parametrize('index', range(len(QUADRICS)))
def test_quadrics(index: int) -> None:
    eq = QUADRICS[index]
    _agree(lambda: diophantine(eq), 'diophantine', eq)
    _agree(lambda: dq.local_obstruction(eq), 'local_obstruction', eq)
    if len(eq.free_symbols) == 3:
        _agree(lambda: dq.integer_points(eq, 5), 'integer_points', eq, None, 5)
        _agree(lambda: dq.quadratic_point(eq), 'quadratic_point', eq)


def test_random_quadrics() -> None:
    rng = random.Random(13)
    for _ in range(30):
        c = [rng.randint(-3, 3) for _ in range(10)]
        eq = to_expr(c[0]*x**2 + c[1]*y**2 + c[2]*z**2 + c[3]*x*y + c[4]*x*z + c[5]*y*z + c[6]*x + c[7]*y + c[8]*z
                     + c[9])
        equation = DiophantineEquation(eq, [x, y, z])
        if equation.total_degree != 2 or len(eq.free_symbols) < 3:
            continue
        _agree(lambda: dq.solve_quadratic(equation, t), 'solve_quadratic', eq, (x, y, z), t)
        _agree(lambda: dq.local_obstruction(equation), 'local_obstruction', eq, (x, y, z))
        _agree(lambda: dq.integer_points(equation, 4), 'integer_points', eq, (x, y, z), 4)


def test_rational_parametrization() -> None:
    cases: list[tuple[Expr, tuple[int, ...]]] = [
        (x*y + y*z + z*x - 1, (1, 1, 0)), (2*x**2 - 3*y**2 + 5*z**2 + x*y - 7, (1, 0, 1)),
        (x**2 + y**2 - z**2 - w**2 - 1, (0, 1, 0, 0)), (x*y + y*z + z*x - 1, (1, 1, 1))]
    for eq, point in cases:
        _agree(lambda: dq.rational_parametrization(eq, point), 'rational_parametrization', eq, None, point)


# ---------------------------------------------------------------------------
# solvers/diophantine_curves.py and the Thue equations

@pytest.mark.parametrize('k', [k for k in range(-16, 25)] + [-26, -100, 100, -72, 216, -432, 90])
def test_mordell(k: int) -> None:
    _agree(lambda: dc.mordell(k), 'mordell', k)


@pytest.mark.parametrize('k', [110, 197, 236])
def test_mordell_large_units(k: int) -> None:
    _agree(lambda: dc.mordell(k), 'mordell', k)


def test_cubic_forms() -> None:
    for D in (-23, -31, -44, -108, 49, 81, 148, 229, -108*17, 108*7, 0):
        _agree(lambda: dc.reduced_cubic_forms(D), 'reduced_cubic_forms', D)
        _agree(lambda: dc.reduced_cubic_forms(D, classical=True), 'reduced_cubic_forms', D, 1)
    for form in ((1, 0, -3, 2), (1, 0, 0, 2), (1, 0, -6, 6), (-5, -3, -6, 2)):
        _agree(lambda: dc.cubic_discriminant(form), 'cubic_discriminant', form)
        _agree(lambda: dc.cubic_hessian(form), 'cubic_hessian', form)


def test_walked_thue_equation() -> None:
    for form, m in (((1, 0, 0, -2), 1), ((1, 0, 0, -2), 3), ((3, 2, -3, 2), -4), ((1, -1, 0, -1), 1)):
        expected = _agree(lambda: ThueEquation(list(form), m).solve(), 'thue_coefficients', form, m)
        assert _plain(rc.logic_call('diophantine', [Symbol('walked_thue'), _argument(form), Integer(m)])) == expected


CURVES: list[Expr] = [
    y**2 - x**3 - 1, y**2 - x**3 + 2, y**2 - x**4 - x - 1, y**3 - x**2 - 2*x,
    # cubics which reduce to Mordell's equation, one which does not, cusps
    2*y**2 - (x + 1)**3 - 54, y**2 + 6*x*y + y - x**3 - 24*x - 5, 3*y**2 - 4*(x - 2)**3 - 15,
    expand((x + 1)**2 - 4*y**3 - 6*y**2 - 3*y - 8), y**2 - x**3 - x - 1, y**2 - x**3, 4*y**2 - (x - 3)**3,
    # Runge's method, the sign of the right-hand side
    y**2 - x**4 - 3*x**3 - x - 7, y**2 - 4*x**4 - 4*x**3 - 9*x**2 - 1, y**2 - x**6 - 2*x - 2, y**3 - x**3 - x - 1,
    y**4 - 16*x**4 - x**2 - 15, 2*(y + 1)**3 - 2*x**3 - 4*x + 6, y**2 + x**4 - 30*x - 7, y**2 - 2*x**4 - 1,
    y**2 - x**5 - 1,
    # the lines of Runge's method
    x**3 - y**3 + x + 1, x**2*y - y**3 + x + 1, x**3 + y**3 - 3*x*y - 1 + x, x*y*(x + y) - 7*x + 2,
    x**3 - x*y**2 + y + 5, x*(x**2 + x*y + 2*y**2) + 5*y**2 - 3*x + 11,
    # bounded curves
    x**4 + y**4 + x - 10, x**4 + x**2*y**2 + y**4 + x + y - 100, x**4 + 3*y**4 - 7*x*y**2 + 2*x - 60,
    2*x**6 + y**6 - 9*x**3 + y - 1000,
    # shifted forms
    (x + 1)**3 - 2*(y - 2)**3 - 1, expand((2*x + 1)**3 - 2*(2*y - 1)**3 - 1),
    expand((x - 3)**3 + (x - 3)*(y + 1)**2 + (y + 1)**3 - 11), expand((x - 1)**3 - 2*(y + 1)**3)**2 - 2]


@pytest.mark.parametrize('index', range(len(CURVES)))
def test_curves(index: int) -> None:
    eq = CURVES[index]
    _agree(lambda: dc.diop_curve(eq), 'diop_curve', eq)
    _agree(lambda: diophantine(eq), 'diophantine', eq)


def test_superelliptic() -> None:
    cases: list[tuple[Expr, int]] = [(x**4 + x + 1, 2), (x**3 + x + 1, 3), (2*x**4 + 1, 2), (x**4 + 2*x**2 + 1, 2),
                                     (-x**4 + 30*x + 7, 2), (x**2/2 + 1, 2)]
    for f, m in cases:
        _agree(lambda: dc.superelliptic(f, x, m), 'superelliptic', f, x, m)
