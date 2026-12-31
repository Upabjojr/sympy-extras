"""Regression tests of the solvers round, task DC: Diophantine curves and
systems (``thue_equation``, ``diophantine_curves``, ``diophantine_systems``).

Every answer is checked by substitution and against a brute force search
in a box: the points of the box are exactly those of the answer (the
families evaluated on a range of their parameters)."""
from __future__ import annotations

from fractions import Fraction
from itertools import product

from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.polytools import Poly
from sympy_extras.solvers.diophantine import diophantine
from sympy_extras.solvers.thue_equation import thue

x, y = Symbol('x', integer=True), Symbol('y', integer=True)


def _terms(e: Expr, unknowns: list[Symbol]) -> list[tuple[tuple[int, ...], int]]:
    result: list[tuple[tuple[int, ...], int]] = []
    for m, c in Poly(e, *unknowns).terms():
        assert isinstance(c, Integer)
        result.append((tuple(m), c.p))
    return result


def _value(terms: list[tuple[tuple[int, ...], int]], point: tuple[int, ...]) -> int:
    total = 0
    for m, c in terms:
        v = c
        for a, k in zip(point, m):
            v *= a**k
        total += v
    return total


def _family_points(values: tuple[Expr, ...], span: int) -> set[tuple[int, ...]]:
    """The integer points of a family polynomial in its parameters, for the
    parameters in ``[-span, span]``."""
    parameters = sorted(set().union(*[v.free_symbols for v in values]), key=str)
    if not parameters:
        point: list[int] = []
        for v in values:
            assert isinstance(v, Integer), values
            point.append(v.p)
        return {tuple(point)}
    polynomials: list[list[tuple[tuple[int, ...], Fraction]]] = []
    for v in values:
        terms: list[tuple[tuple[int, ...], Fraction]] = []
        for m, coefficient in Poly(v, *parameters).terms():
            assert isinstance(coefficient, Rational)
            terms.append((tuple(m), Fraction(coefficient.p, coefficient.q)))
        polynomials.append(terms)
    found: set[tuple[int, ...]] = set()
    for at in product(range(-span, span + 1), repeat=len(parameters)):
        coordinates: list[int] = []
        for terms in polynomials:
            total = Fraction(0)
            for m, fraction in terms:
                term = fraction
                for a, k in zip(at, m):
                    term *= a**k
                total += term
            assert total.denominator == 1, (values, at)
            coordinates.append(int(total))
        found.add(tuple(coordinates))
    return found


def _check_curve(e: Expr, solutions: set[tuple[Expr, ...]], box: int, span: int) -> None:
    """Every solution is one (identically, for a family), and the points
    of the box ``|x|, |y| <= box`` are those of the solutions."""
    terms = _terms(e, [x, y])
    generated: set[tuple[int, ...]] = set()
    for s in solutions:
        assert expand(e.subs({x: s[0], y: s[1]})) == 0, s
        generated |= _family_points(s, span)
    brute = {(u, v) for u in range(-box, box + 1) for v in range(-box, box + 1) if _value(terms, (u, v)) == 0}
    assert {p for p in generated if max(abs(p[0]), abs(p[1])) <= box} == brute


# ---------------------------------------------------------------------------
# Thue equations whose linear forms are degenerate (Galois fields)

def test_thue_cyclic_cubic_with_a_ramified_right_hand_side() -> None:
    # was NotImplementedError ("the reduction of the exponent bound stopped at 1633827017121005313"): in the
    # cyclic field of x**3 - 3*x - 1 the element of norm 3 has associated conjugates, so that delta0 is a
    # multiple of a delta of the linear form and de Weger's inhomogeneous lemma cannot reduce
    found = thue(x**3 - 3*x*y**2 - y**3, 3, x, y)
    assert found == [(-1, -1), (-1, 2), (2, -1)]
    terms = _terms(x**3 - 3*x*y**2 - y**3 - 3, [x, y])
    assert {(u, v) for u in range(-60, 61) for v in range(-60, 61) if _value(terms, (u, v)) == 0} == set(found)


def test_thue_simplest_cubic_with_many_solutions() -> None:
    # solved before as well (not a regression test): Thomas's simplest cubic F_4 = 37 in the cyclic field of
    # conductor 37, a check that the elimination of the relations of a Galois field loses no solution
    F = x**3 - 3*x**2*y - 6*x*y**2 - y**3
    found = thue(F, 37, x, y)
    assert found == [(-92, 75), (-22, -5), (-5, 27), (-2, 3), (-1, -2), (3, -1), (17, -92), (27, -22), (75, 17)]
    assert all(expand(F.subs({x: Integer(u), y: Integer(v)})) == 37 for u, v in found)


def test_thue_quintic_with_a_repeated_root_modulo_five() -> None:
    # hung: x**5 - 2 = (x - 2)**5 modulo 5, and the search for p-th powers among the units factored it as if it
    # were square-free, whose equal-degree splitting never ends on a repeated factor
    from sympy_extras._timeout import attempt
    from sympy_extras.solvers.thue_equation import _roots_mod
    assert attempt(lambda: _roots_mod([1, 0, 0, 0, 0, -2], 5), 10, native=True) == []
    assert attempt(lambda: _roots_mod([1, 0, -3, 2], 5), 10, native=True) == [3]
    found = thue(x**5 - 2*y**5, 1, x, y)
    assert found == [(-1, -1), (1, 0)]
    assert {(u, v) for u in range(-80, 81) for v in range(-80, 81) if u**5 - 2*v**5 == 1} == set(found)


def test_thue_biquadratic_field() -> None:
    # was NotImplementedError ("stopped at 181723732383949077281243137"): in Q(sqrt(2), sqrt(3)) the logarithms
    # of the units in the linear form are dependent (delta3 = delta1 - delta2); one unknown is eliminated
    found = thue(x**4 - 10*x**2*y**2 + y**4, 1, x, y)
    assert found == [(-1, 0), (0, -1), (0, 1), (1, 0)]
    terms = _terms(x**4 - 10*x**2*y**2 + y**4 - 1, [x, y])
    assert {(u, v) for u in range(-40, 41) for v in range(-40, 41) if _value(terms, (u, v)) == 0} == set(found)


# ---------------------------------------------------------------------------
# curves of genus zero

def test_nodal_cubic_has_a_family() -> None:
    # was NotImplementedError: y**2 = x**2*(x + 1) is a nodal cubic, x + 1 = n**2
    e = y**2 - x**3 - x**2
    found = diophantine(e)
    assert len(found) == 1
    _check_curve(e, found, 60, 12)


def test_singular_cubics_with_an_isolated_point() -> None:
    # were NotImplementedError: y**2 = (x - 1)**2*(x + 1) has the family x = n**2 - 1 and the point (1, 0) apart;
    # y**2 = x**2*(x - 2) the acnode (0, 0)
    for e in (y**2 - (x - 1)**2*(x + 1), y**2 - x**3 + 2*x**2, y**2 - (x + 1)**2*(x + 4), x**2 - y**2*(y - 1)):
        found = diophantine(e)
        assert sum(1 for s in found if s[0].free_symbols) == 1
        _check_curve(e, found, 60, 12)


def test_points_of_a_family_are_not_listed_twice() -> None:
    # the double point (0, 0) of y**2 = x**3 + x**2 lies on the family (n = 1): it is not listed apart
    found = diophantine(y**2 - x**3 - x**2)
    assert all(s[0].free_symbols for s in found)


def test_curves_linear_in_one_unknown() -> None:
    # were NotImplementedError: (x**2 - 1)*y = x and (y**2 + 1)*x = -y; x**2 - 1 divides x only where it
    # divides the resultant
    for e in (x**2*y - x - y, x*y**2 + x + y, (x**2 + 3)*y - x**3 - 5, (x**3 - 2)*y - x**2 - 7):
        _check_curve(e, diophantine(e), 40, 0)
    # a constant coefficient: the family x = 3*t, y = 9*t**3 + t
    e = 3*y - x**3 - x
    found = diophantine(e)
    assert len(found) == 1
    _check_curve(e, found, 40, 15)


def test_curve_quadratic_in_one_unknown_with_a_polynomial_leading_coefficient() -> None:
    # was NotImplementedError: x**2*y**2 = x**2 + y**2, that is (x**2 - 1)*(y**2 - 1) = 1
    e = x**2*y**2 - x**2 - y**2
    found = diophantine(e)
    assert found == {(Integer(0), Integer(0))}
    _check_curve(e, found, 40, 0)


# ---------------------------------------------------------------------------
# elliptic curves with a rational point of order 2

def test_elliptic_curves_with_a_rational_point_of_order_two() -> None:
    # were NotImplementedError (y**2 = x**3 + p*x + q with p != 0): the descent over the rationals by the
    # factor x - e of the cubic, then Runge's method or the sign on w**2 = delta*s**4 + ... for each delta
    assert diophantine(y**2 - x**3 + x) == {(Integer(-1), Integer(0)), (Integer(0), Integer(0)),
                                           (Integer(1), Integer(0))}
    for e in (y**2 - x**3 + x, y**2 - x*(x + 1)*(x + 2), x**2 - y**3 - y, y**2 - x**3 + 2*x - 1, y**2 - x**3 - x):
        found = diophantine(e)
        assert all(not s[0].free_symbols for s in found)
        _check_curve(e, found, 60, 0)


def test_even_quartic_with_a_nonsquare_leading_coefficient() -> None:
    # was NotImplementedError: y**2 = (x - 2)*(x**2 + 7) has delta = 11, w**2 = 11*s**4 + 4*s**2 + 1, solved by
    # the classes of X**2 - 11*Y**2 = -28, a ternary form and quartic Thue equations; (13, 44) is beyond the box
    from sympy_extras.solvers.diophantine_curves import _even_quartic_points
    assert _even_quartic_points(11, 4, 1) == [(-1, -4), (-1, 4), (0, -1), (0, 1), (1, -4), (1, 4)]
    e = y**2 - (x - 2)*(x**2 + 7)
    found = diophantine(e)
    assert found == {(Integer(2), Integer(0)), (Integer(3), Integer(-4)), (Integer(3), Integer(4)),
                     (Integer(13), Integer(-44)), (Integer(13), Integer(44))}
    _check_curve(e, found, 40, 0)


def test_mordell_with_units_beyond_logarithm_240() -> None:
    # were NotImplementedError ("no unit of Z[alpha] with a logarithm up to 240"): the walk along the units
    # stopped at 240 for a float overflow of the Thue solver which was removed since; units of logarithm 309
    # (k = 278) and 396 (k = 1000)
    from math import isqrt
    from sympy_extras.solvers.diophantine_curves import mordell
    for k, expected in ((278, []), (1000, [(-10, 0), (-6, -28), (-6, 28), (65, -525), (65, 525)])):
        assert mordell(k) == expected
        brute = [(u, v) for u in range(-10, 200001) if u**3 + k >= 0 and isqrt(u**3 + k)**2 == u**3 + k
                 for v in sorted({isqrt(u**3 + k), -isqrt(u**3 + k)})]
        assert sorted(brute) == expected


# ---------------------------------------------------------------------------
# systems

def test_systems_do_not_list_a_point_of_a_family() -> None:
    # (0, 0, 0) was listed beside the family (t, t, t) which contains it (t = 0); every solution in one family
    from sympy_extras.solvers.diophantine_systems import diophantine_system
    z, w = Symbol('z', integer=True), Symbol('w', integer=True)
    for system, unknowns in (([x**2 + y**2 - 2*z**2, x + y - 2*z], [x, y, z]), ([x*y - z**2, x + y - 2*z], [x, y, z]),
                             ([x**2 + y**2 + z**2 - w**2, x + y + z - w], [x, y, z, w])):
        families = diophantine_system(system, unknowns)
        assert all(f.parameters for f in families), families
        terms = [_terms(e, unknowns) for e in system]
        generated: set[tuple[int, ...]] = set()
        for f in families:
            generated |= _family_points(f.values, 3 if len(f.parameters) > 1 else 6)
        assert all(_value(t, p) == 0 for t in terms for p in generated)
        box = 3
        brute = {p for p in product(range(-box, box + 1), repeat=len(unknowns)) if all(_value(t, p) == 0 for t in terms)}
        assert brute <= generated
