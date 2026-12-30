"""Integration round 30, area ``trager``, in the Rust: the superelliptic
curves ``y**n = P`` (``test_round30_TS.py``: the L-polynomials by the
characters, the orders of divisor classes modulo primes, the sums over the
roots of the residues, the parameters with a linear factor), the
factorisation of large norms (``test_round30_SF.py``: van Hoeij's knapsack
with logarithmic derivatives), the branches of a curve below a scaled one
(``polys/puiseux.py``) and the rewriting asked for by name
(``test_rewriting.py``), against the Python on the same inputs."""
from __future__ import annotations

import random
import re
from fractions import Fraction
from typing import Callable, Optional

import pytest

from sympy_extras._timeout import time_limit
from sympy_extras.core import Integer, Rational, Symbol, Tuple, false, oo, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.parsing import parse
from sympy_extras.core.relational import Gt
from sympy_extras.functions import log
from sympy_extras.integrals import superelliptic, trager
from sympy_extras.integrals.indefinite import verified_antiderivative
from sympy_extras.integrals.tests import test_round30_TS as known
from sympy_extras.ntheory.primetest import isprime
from sympy_extras.polys import factortools
from sympy_extras.polys.densearith import dup_mul
from sympy_extras.polys.densebasic import dup_degree
from sympy_extras.polys.densetools import dup_compose, dup_primitive
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.integerring import ZZ
from sympy_extras.polys.lattice import lll_reduction
from sympy_extras.polys.polyclasses import DensePoly
from sympy_extras.polys.puiseux import puiseux_expansions
from sympy_extras.polys.rootoftools import RootSum
from sympy_extras.polys.sqfreetools import dup_sqf_p
from sympy_extras.polys.tests import test_round30_SF as norms
from sympy_extras.polys.tests.test_factor import _swinnerton_dyer
from sympy_extras.settings import settings

from .conftest import load

rc = load("sympy_extras_rs.core")
rs_factor = load("sympy_extras_rs.polys.factortools")
rs_field = load("sympy_extras_rs.polys.domains.algebraicfield")
rs_domains = load("sympy_extras_rs.polys.domains")
rs_lattice = load("sympy_extras_rs.polys.lattice")
rs_puiseux = load("sympy_extras_rs.polys.puiseux")

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
R = Rational


def printed(value: object) -> str:
    """The answer as a string, the numbers of the dummies left out."""
    s = 'None' if str(value) == 'NONE' else str(value)
    return re.sub(r'\b_?([a-zA-Z]+)_?\d+\b', r'\1', s)


def rust_antiderivative(f: Expr, x: Symbol, rootsum: Optional[bool] = None) -> Optional[Expr]:
    """``trager_antiderivative`` of the port."""
    arguments: list[object] = [Symbol('antiderivative'), f, x]
    if rootsum is not None:
        arguments.append(true if rootsum else false)
    found: object = rc.logic_call('trager', arguments)
    if str(found) == 'NONE':
        return None
    assert isinstance(found, Expr)
    return found


def rust_verdict(f: Expr, x: Symbol) -> Optional[bool]:
    """``is_nonelementary_algebraic`` of the port."""
    found = str(rc.logic_call('trager', [Symbol('nonelementary'), f, x]))
    return {'True': True, 'False': False, 'NONE': None}[found]


# ---------------------------------------------------------------------------
# the antiderivatives and the verdicts: the Python tests with the functions of the port (every
# antiderivative is checked by differentiation there)

VERDICTS: list[Callable[[], None]] = [
    known.test_quartic_root_over_a_quartic_is_not_elementary,
    known.test_fifth_roots_of_quartics_and_quintics,
    known.test_cubic_root_example_of_round_29_is_decided,
    known.test_elementary_integrals_on_the_fermat_quartic_still_integrate,
    known.test_cubic_norms_give_sums_over_the_roots,
    known.test_residue_fields_of_degree_above_twelve,
    known.test_sums_over_the_roots_with_residues_at_infinity,
    known.test_sums_over_the_roots_refused_in_the_explicit_form,
    known.test_parametric_residues_with_roots_of_a_linear_factor,
]


@pytest.mark.parametrize('test', VERDICTS, ids=[f.__name__[5:] for f in VERDICTS])
def test_known(test: Callable[[], None], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known, 'trager_antiderivative', rust_antiderivative)
    monkeypatch.setattr(known, 'is_nonelementary_algebraic', rust_verdict)
    test()


#: integrands whose antiderivatives are printed the same
SAME_FORM: list[Expr] = [
    known._sum_of_logarithms(x**2 + 1, 3, [1, 0, -1, -1]),
    known._sum_of_logarithms(x**2 + 1, 3, [1, 0, -10, 0, 31, 0, -30]),
    known._sum_of_logarithms(x**3 + 1, 4, [1, 0, -1, -1]),
    known._sum_of_logarithms(x**3 + 2, 3, [1, 0, -1, -1]) + diff(log((x**3 + 2)**R(1, 3) - x), x),
    1/(x*(x**3 + a + 1)**R(1, 3)), 1/(x*(x**4 + 2*a - 1)**R(1, 4)),
    1/(x*(x**3 + 2*a + 3)**R(1, 3)) + 1/(x*(x**3 + 2*a + 3)**R(2, 3)),
]


@pytest.mark.parametrize('k', range(len(SAME_FORM)))
def test_form_of_the_antiderivatives(k: int) -> None:
    f = SAME_FORM[k]
    expected = trager.trager_antiderivative(f, x)
    assert expected is not None
    assert printed(rust_antiderivative(f, x)) == printed(expected)


def test_classes_of_residues_of_a_nested_root() -> None:
    # test_round30_PR.py: an explicit logarithm and one sum over the roots
    # of a quartic (by the general curve, integrals/curves.py)
    f = parse('sqrt(1 - sqrt(x))/(x**2 - 1)')
    assert isinstance(f, Expr)
    F = rust_antiderivative(f, x)
    assert F is not None
    sums = [s for s in F.atoms(RootSum) if isinstance(s, RootSum)]
    assert len(sums) == 1 and sums[0].degree == 4


# ---------------------------------------------------------------------------
# the curves modulo primes

def _curve(name: str, *arguments: object) -> object:
    found: object = rc.logic_call('superelliptic', [Symbol(name), *arguments])
    return found


def _rationals(values: list[Fraction]) -> Tuple:
    return Tuple(*[Rational(c.numerator, c.denominator) for c in values])


def _integers(values: list[int]) -> Tuple:
    return Tuple(*[Integer(c) for c in values])


CURVES: list[tuple[list[int], int]] = [
    ([1, 0, 0, 0, 1], 4), ([1, 0, 0, 1], 3), ([1, 0, 1, 1], 3), ([2, 1, 0, 3, 1], 3), ([1, 0, 0, 1], 6),
    ([1, 1, 0, 0, 1], 4), ([1, 2, 0, 1], 5), ([3, 0, 1, 0, 0, 2], 4), ([1, 0, 0, 0, 0, 0, 1], 3)]


def test_l_polynomials_by_the_characters() -> None:
    checked = 0
    for coefficients, n in CURVES:
        P = [Fraction(c) for c in coefficients]
        g = superelliptic.genus(n, len(P) - 1)
        for p in range(n + 1, 200, n):
            if not isprime(p) or superelliptic.good_reduction(P, n, p) is None:
                continue
            countable = superelliptic.is_countable(P, n, p)
            curve = [_rationals(P), Integer(n), Integer(p)]
            assert _curve('is_countable', *curve) == (true if countable else false)
            assert str(_curve('counted_degree', Integer(n), Integer(len(P) - 1), Integer(p))) == str(
                superelliptic.counted_degree(n, len(P) - 1, p))
            if not countable:
                continue
            L = superelliptic.character_l_polynomial(P, n, p)
            assert printed(_curve('character_l_polynomial', *curve)) == (
                'None' if L is None else str(_integers(L))), (P, n, p)
            assert _curve('l_polynomial', *curve) == _integers(superelliptic.l_polynomial(P, n, p))
            if p**g <= superelliptic.FIELD_SIZE_LIMIT // 100:
                assert _curve('l_polynomial_by_counts', *curve) == _integers(
                    superelliptic._l_polynomial_by_counts(P, n, p))
            checked += 1
    assert checked >= 25


def test_l_polynomials_beyond_the_counts() -> None:
    P = [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(1)]
    assert _curve('is_countable', _rationals(P), Integer(4), Integer(59)) == false
    for p in (149, 157, 173):
        L = superelliptic.character_l_polynomial(P, 4, p)
        assert L is not None
        assert _curve('character_l_polynomial', _rationals(P), Integer(4), Integer(p)) == _integers(L)


def test_a_prime_which_is_not_one_modulo_n() -> None:
    P = _rationals([Fraction(1), Fraction(0), Fraction(0), Fraction(1)])
    with pytest.raises(ValueError):
        _curve('character_l_polynomial', P, Integer(3), Integer(5))


def test_torsion_bounds_of_larger_genus() -> None:
    for coefficients, n in (([1, 0, 0, 0, 1], 4), ([1, 0, 0, 0, 1], 5), ([1, 0, 0, 0, 0, 2], 5)):
        P = [Fraction(c) for c in coefficients]
        assert printed(_curve('torsion_bound', _rationals(P), Integer(n))) == str(superelliptic.torsion_bound(P, n))


def test_orders_of_divisor_classes() -> None:
    # Khuri-Makdisi's arithmetic, and the least multiple with a function by
    # the linear algebra
    generator = random.Random(24)
    small = 0
    for P, n, p, trials in (([1, 0, 0, 1], 3, 61, 4), ([1, 0, 0, 2], 3, 61, 3), ([1, 0, 1, 1], 3, 67, 3),
                            ([1, 0, 0, 0, 1], 4, 113, 2), ([1, 0, 0, 1], 6, 73, 1), ([1, 0, 0, 1], 4, 109, 2)):
        fibers = known._full_fibers(P, n, p)
        for _ in range(trials):
            chosen = generator.sample(fibers, 2)
            places = known._places(P, n, p, chosen)
            modular = known._modular(P, n, p, places)
            assert modular.jacobian is not None
            c = [Fraction(0)] * len(places)
            for _ in range(2):
                i, j = generator.sample(range(len(places)), 2)
                c[i] += 1
                c[j] -= 1
            order = trager._modular_order(modular, c, [], 1, modular.jacobian, n, x)
            assert order is not None
            least = next((m for m in range(1, 13) if trager._function_with_divisor_n(
                places, c, [], [], m, modular.P, n, x) is not None), None)
            small += least is not None
            found = _curve('order_above_abscissae', _rationals([Fraction(v) for v in P]), Integer(n), Integer(p),
                           _integers(chosen), _rationals(c))
            assert str(found) == '(%s, %s)' % (order, 'NONE' if least is None else least), (P, n, p, chosen, c)
    assert small >= 1


def test_norm_polynomials() -> None:
    generator = random.Random(3)
    z = Symbol('z')
    checked = 0
    for _ in range(40):
        def number(low: int, high: int) -> Fraction:
            return Fraction(generator.randint(low, high), generator.randint(1, 4))
        D = DensePoly([number(1, 5)] + [number(-5, 5) for _ in range(generator.randint(1, 6))], QQ, x)
        A = DensePoly([number(-5, 5) for _ in range(generator.randint(1, 9))], QQ, x)
        B = DensePoly([number(1, 5)] + [number(-5, 5) for _ in range(generator.randint(0, 8))], QQ, x)
        if not D.is_squarefree or D.gcd(B).degree > 0:
            continue
        found = _curve('norm_polynomial', _rationals(D.rep), _rationals(A.rep), _rationals(B.rep))
        assert found == _rationals(trager._norm_polynomial(D, A, B, z).rep), (D, A, B)
        checked += 1
    assert checked >= 20


Bases = dict[Symbol, tuple[int, int]]


@pytest.mark.parametrize('text, names, fixed', [
    ('a**3*(a + 1)**2', 'a', None), ('a*(a + 1)', 'a', None), ('a**2', 'a', (1, 1)), ('2 - a', 'a', None),
    ('a + b', 'ab', None), ('(2*a - 1)**4*b/(5*b**6)', 'ab', None), ('(a + 1)**3*a', 'a', None),
    ('(a + 1)**3*a', 'a', (1, 1)), ('(a**2 + 1)**3*(3*a + 2)', 'a', None), ('(a**2 + 1)*a', 'a', None)])
def test_root_parts_with_linear_factors(text: str, names: str, fixed: Optional[tuple[int, int]]) -> None:
    value = parse(text)
    assert isinstance(value, Expr)
    parameters = [Symbol(name) for name in names]
    bases: Optional[Bases] = None if fixed is None else {parameters[0]: fixed}
    arguments: list[object] = [value, Integer(3), Tuple(*parameters)]
    if fixed is not None:
        arguments.append(Tuple(_integers(list(fixed)), *[Tuple() for _ in parameters[1:]]))
    found = _curve('root_parts', *arguments)
    expected = trager._root_parts(value, 3, parameters, bases)
    if expected is None:
        assert printed(found) == 'None'
        return
    c, exponents, g, chosen = expected
    assert found == Tuple(c, _integers([exponents.get(p, 0) for p in parameters]), g,
                          Tuple(*[_integers(list(chosen[p])) if p in chosen else Tuple() for p in parameters]))


# ---------------------------------------------------------------------------
# the factorisation of large norms

def test_norm_of_degree_144() -> None:
    K = AlgebraicField(norms._MINPOLY, Symbol('theta'))
    rs = rs_field.AlgebraicField(K.minpoly, K.alpha_expr)
    with time_limit(60 * settings.time_scale, native=True):
        s, _, norm = rs_factor.dup_ext_sqf_norm(norms._RESIDUES, rs)
        assert (s, dup_degree(norm)) == (2, 144)
        lc, factors = rs_factor.dup_qq_factor(norm, rs_domains.QQ)
    assert [dup_degree(g) for g, _ in factors] == [24, 24, 24, 24, 48]
    assert (lc, factors) == factortools.dup_qq_factor(norm, QQ)


def test_large_leading_coefficients() -> None:
    s4, s3 = _swinnerton_dyer(4), _swinnerton_dyer(3)
    parts = [dup_primitive(dup_compose(s, line, ZZ), ZZ)[1]
             for s, line in ((s4, [2**40 + 15, -7]), (s3, [3**25, 2**30 + 1]), (s4, [5**17, 11]))]
    f = norms._product(parts)
    with time_limit(30 * settings.time_scale, native=True):
        assert rs_factor.dup_zz_van_hoeij(f) == sorted(parts, key=lambda g: (len(g), g))


def test_swinnerton_dyer_products() -> None:
    s6 = _swinnerton_dyer(6)
    shifted = dup_compose(s6, [1, 1], ZZ)
    with time_limit(60 * settings.time_scale, native=True):
        assert rs_factor.dup_zz_van_hoeij(_swinnerton_dyer(7)) == [_swinnerton_dyer(7)]
        assert rs_factor.dup_zz_van_hoeij(dup_mul(s6, shifted, ZZ)) == sorted([s6, shifted], key=lambda g: (len(g), g))


def test_pieces_of_the_knapsack() -> None:
    # the prime, the bounds, the lifted factors, their logarithmic
    # derivatives and the recombination
    rng = random.Random(30)
    forced = 0
    for trial in range(60):
        f, _ = norms._random_product(rng, trial % 4)
        if dup_degree(f) < 2:
            continue
        assert rs_factor.dup_zz_factor(f, rs_domains.ZZ) == factortools.dup_zz_factor(f, ZZ)
        assert rs_factor.cld_bounds(f) == factortools._cld_bounds(f)
        if not f[-1] or not dup_sqf_p(f, ZZ):
            continue
        p, modular = factortools._good_prime(f)
        assert rs_factor.good_prime(f) == (p, modular)
        if len(modular) < 2:
            continue
        target = 2 * factortools.dup_zz_mignotte_bound(f, ZZ) + 1
        lifted, m = factortools.dup_zz_hensel_lift(p, f, modular, target)
        assert rs_factor.dup_zz_hensel_lift(p, f, modular, target) == (lifted, m)
        assert rs_factor.logarithmic_derivatives(f, lifted, m) == factortools._logarithmic_derivatives(f, lifted, m)
        assert sorted(rs_factor.knapsack_recombination(f, p, modular)) == sorted(
            factortools._knapsack_recombination(f, p, modular))
        forced += 1
    assert forced >= 30


@pytest.mark.parametrize('basis', [[[1, 1, 0], [0, 0, 1]], [[1, 1, 2], [0, 0, 1]], [[1, 0, 2], [0, 1, 1]],
                                   [[1, 1, 1, 1]]])
def test_column_partitions(basis: list[list[int]]) -> None:
    assert rs_factor.column_partition(basis) == factortools._column_partition(basis)


def test_modular_divisions() -> None:
    rng = random.Random(3)
    for _ in range(200):
        M = rng.choice([7**8, 13**16, 2**61 - 1])
        h = [rng.choice([1, 1, 1, -1])] + [rng.randint(-M, M) for _ in range(rng.randint(0, 6))]
        f = [rng.randint(1, M * M)] + [rng.randint(-M * M, M * M) for _ in range(rng.randint(0, 19))]
        assert rs_factor.div_trunc(f, h, M) == factortools._div_trunc(f, h, M), (f, h, M)


def test_square_free_test_of_the_norms() -> None:
    rng = random.Random(5)
    for _ in range(100):
        f = [Fraction(rng.randint(1, 20), rng.randint(1, 9))] + [
            Fraction(rng.randint(-20, 20), rng.randint(1, 9)) for _ in range(rng.randint(0, 7))]
        if rng.random() < 0.5:
            g = [Fraction(rng.randint(1, 5), rng.randint(1, 4)), Fraction(rng.randint(-5, 5))]
            f = dup_mul(dup_mul(f, g, QQ), g, QQ)
        assert rs_factor.qq_sqf_p(f) == factortools._qq_sqf_p(f)
    assert not rs_factor.qq_sqf_p([])


def test_lll_reduction_of_knapsack_lattices() -> None:
    rng = random.Random(17)
    for _ in range(40):
        n = rng.randint(2, 12)
        bits = rng.choice([8, 40, 120])
        rows = [[1 if i == j else 0 for j in range(n)] + [rng.randint(-2**bits, 2**bits)] for i in range(n)]
        rows.append([0] * n + [2**bits])
        assert rs_lattice.lll(rows) == lll_reduction(rows).basis
    assert rs_lattice.lll([[2, 4], [1, 2], [3, 7]]) == lll_reduction([[2, 4], [1, 2], [3, 7]]).basis


# ---------------------------------------------------------------------------
# the branches of a curve, the rewriting by name

def test_branches_below_a_scaled_branch() -> None:
    # the bug: the branch of y = sqrt(x + 1) + x**(1/4) at infinity with
    # sqrt(x + 1) ~ -sqrt(x) came out as the other one (the scale of the
    # deeper branch left out of s**p)
    F = parse('x**4 - 4*x**3*y**2 + 2*x**3 + 6*x**2*y**4 - 24*x**2*y**2 + 3*x**2 - 4*x*y**6 + 10*x*y**4 '
              '- 24*x*y**2 + 2*x + y**8 - 4*y**6 + 6*y**4 - 4*y**2 + 1')
    assert isinstance(F, Expr)
    orders: list[Optional[int]] = [None, 3]
    points: list[Expr] = [oo, Integer(0), Integer(-1)]
    for point in points:
        branches = puiseux_expansions(F, x, y, point, order=5)
        expected = []
        for branch in branches:
            values = [branch.evaluate_expr(y, order) for order in orders]
            expected.append([(s.terms, s.order) for s in values])
        assert rs_puiseux.evaluate_along_branches(F, x, y, point, 5, y, orders) == expected, point


def test_rewriting_asked_for_by_name() -> None:
    # test_rewriting.py: (z**r)**(1/r) is z for z > 0
    z = Symbol('z')
    f = parse('exp(c*(z**r)**(1/r))**v')
    assert isinstance(f, Expr)
    positive = Gt(z, Integer(0))
    assert isinstance(positive, Basic)
    expected = verified_antiderivative(f, z, [positive], methods=['rewriting'])
    assert expected is not None and expected[1] == 'rewriting'
    found = rc.logic_call('indefinite', [Symbol('verified'), f, z, Tuple(positive), Symbol('rewriting')])
    assert found == Tuple(expected[0], Symbol('rewriting'))
