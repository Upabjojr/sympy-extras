"""Regression tests of the gaps round, task DT: Thue equations and
Mordell curves (``thue_equation``).

Every answer is checked by substitution and against a search over a box
``|y| <= B`` (for each ``y`` the integers next to the real roots of
``F(X, y) - m``, computed by mpmath), independent of the solver."""
from __future__ import annotations

import time
from itertools import product

import mpmath

from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Integer
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.polytools import Poly
from sympy_extras.settings import settings
from sympy_extras.solvers.thue_equation import (ThueEquation, _associates, _coordinates_in, _grid_points,
                                                _ideals_of_index, _lattice, _Order, _reduced_points, at_precision,
                                                elements_of_norm, thue, units_of_order)

x, y = Symbol('x'), Symbol('y')


def _coefficients(F: Expr) -> list[int]:
    n = Poly(F, x, y).total_degree()
    values = {(m[0], m[1]): c for m, c in Poly(F, x, y).terms()}
    result: list[int] = []
    for i in range(n + 1):
        c = values.get((n - i, i), Integer(0))
        assert isinstance(c, Integer)
        result.append(c.p)
    return result


def _value(coefficients: list[int], u: int, v: int) -> int:
    n = len(coefficients) - 1
    return sum(c*u**(n - i)*v**i for i, c in enumerate(coefficients))


def _search(F: Expr, m: int, B: int) -> list[tuple[int, int]]:
    """The solutions with ``|y| <= B``: for each ``y`` the integers
    within 2 of the real parts of the roots of ``F(X, y) - m`` with an
    imaginary part below 1 (an integer root is one of them)."""
    coefficients = _coefficients(F)
    n = len(coefficients) - 1
    found: set[tuple[int, int]] = set()
    for v in range(-B, B + 1):
        polynomial = [c*v**i for i, c in enumerate(coefficients)]
        polynomial[-1] -= m
        for root in mpmath.polyroots(polynomial, maxsteps=200, extraprec=200):
            if abs(mpmath.im(root)) < 1:
                centre = int(mpmath.nint(mpmath.re(root)))
                for u in range(centre - 2, centre + 3):
                    if _value(coefficients, u, v) == m:
                        found.add((u, v))
    assert n >= 3
    return sorted(found)


def _check(F: Expr, m: int, found: list[tuple[int, int]], B: int) -> None:
    coefficients = _coefficients(F)
    assert all(_value(coefficients, u, v) == m for u, v in found)
    assert [(u, v) for u, v in found if abs(v) <= B] == _search(F, m, B)


def test_thue_sextic_with_a_unit_right_hand_side() -> None:
    # was NotImplementedError after 80-220 s: the elements of norm -1 of Z[2**(1/6)] (the units) were
    # enumerated in the boxes of the fundamental domain, more than two million lattice points
    start = time.perf_counter()
    found = thue(x**6 - 2*y**6, -1, x, y)
    assert found == [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    assert thue(x**6 - 2*y**6, 1, x, y) == [(-1, 0), (1, 0)]
    assert time.perf_counter() - start < 60*settings.time_scale
    _check(x**6 - 2*y**6, -1, found, 100)
    units, _ = units_of_order([1, 0, 0, 0, 0, 0, -2])
    assert elements_of_norm([1, 0, 0, 0, 0, 0, -2], -1, units) == [(1, 0, 0, 0, 0, 0)]


def test_thue_quintic_whose_reduction_stopped_above_200() -> None:
    # was NotImplementedError ("the reduction of the exponent bound stopped at 223"): the exponent vectors
    # below the bound were enumerated in the whole box, (2B + 1)**r of them; only those near the line of
    # the logarithms of |y| are candidates
    F = x**5 - x**4*y + y**5
    found = thue(F, 4, x, y)
    assert found == []
    _check(F, 4, found, 150)


def test_thue_right_hand_sides_with_many_lattice_points() -> None:
    # were NotImplementedError ("more than 450299 lattice points", "more than 2000000 lattice points"): the
    # elements of norm 13 and 6000 were enumerated among all the elements of the order; now in the ideals of
    # that index, one generator each
    F = x**5 - x**4*y + y**5
    found = thue(F, 13, x, y)
    assert found == []
    _check(F, 13, found, 150)
    G = x**3 - 2*y**3
    found = thue(G, 6000, x, y)
    assert found == [(8, -14), (20, 10)]
    _check(G, 6000, found, 300)


def test_thue_equations_of_rank_two_and_three_are_fast() -> None:
    # x**5 - x**4*y + y**5 = 1 took 230 s (the box of the exponents, each power of a unit through its inverse
    # by rational Gaussian elimination), the cyclic quartic = 4 more than 240 s
    start = time.perf_counter()
    F = x**5 - x**4*y + y**5
    found = thue(F, 1, x, y)
    assert found == [(0, 1), (1, -1), (1, 0), (1, 1)]
    G = x**4 - x**3*y - 6*x**2*y**2 + x*y**3 + y**4
    found_G = thue(G, 4, x, y)
    assert found_G == [(-3, -1), (-1, 3), (1, -3), (3, 1)]
    assert time.perf_counter() - start < 60*settings.time_scale
    _check(F, 1, found, 150)
    _check(G, 4, found_G, 300)


def _ideals_by_search(g: list[int], N: int) -> list[list[list[int]]]:
    """The ideals of index ``N`` of ``Z[alpha]``: every basis in Hermite
    normal form of determinant ``N`` tested for the stability under the
    multiplication by ``alpha``."""
    n = len(g) - 1
    with at_precision(30):
        order = _Order(g)
    alpha = tuple([0, 1] + [0]*(n - 2))
    found: list[list[list[int]]] = []
    for diagonal in product(range(1, N + 1), repeat=n):
        total = 1
        for d in diagonal:
            total *= d
        if total != N:
            continue
        slots = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for values in product(*[range(diagonal[j]) for _, j in slots]):
            rows = [[diagonal[i] if i == j else 0 for j in range(n)] for i in range(n)]
            for (i, j), value in zip(slots, values):
                rows[i][j] = value
            if all(_coordinates_in(rows, order.multiply(tuple(row), alpha)) is not None for row in rows):
                found.append(rows)
    return sorted(found)


def test_ideals_of_a_given_index() -> None:
    # Z[2**(1/3)] (maximal), Z[2*2**(1/3)] (index 4 in the maximal order) and a cubic order of index 2
    for g in ([1, 0, 0, -2], [1, 0, 0, -16], [1, 1, -8, -16]):
        with at_precision(30):
            order = _Order(g)
        for N in range(1, 17):
            ideals = _ideals_of_index(order, N)
            assert ideals is not None and sorted(ideals) == _ideals_by_search(g, N), (g, N)


def test_elements_of_a_norm_are_generators_of_ideals() -> None:
    # 1000 = 2**3 5**3 in Z[2**(1/3)]: 2 = (2**(1/3))**3 and 5 = p q with N(p) = 5, N(q) = 25, the ideals
    # (2) p**3 and (2) p q of index 1000, both principal
    units, _ = units_of_order([1, 0, 0, -2])
    with at_precision(30):
        order = _Order([1, 0, 0, -2])
    representatives = elements_of_norm([1, 0, 0, -2], 1000, units)
    assert len(representatives) == 2
    assert all(abs(order.norm(beta)) == 1000 for beta in representatives)
    ideals = _ideals_of_index(order, 1000)
    assert ideals is not None and len(ideals) == 2
    equation = ThueEquation([1, 0, 0, -2], 1000)
    assert equation.solve() == [(-10, -10), (10, 0)]


def test_elements_of_a_norm_whose_balanced_associates_have_the_other_sign() -> None:
    # Z[alpha], alpha**4 - 5*alpha**3 - 2*alpha**2 - 2*alpha + 4 = 0 (two real places), has a unit of norm -1;
    # the ideal (4, alpha) is principal, but its generators in the boxes of the fundamental domain all have
    # the norm +4: the class of norm -4 was missed (one class found instead of two, those of (4, alpha) and of
    # 1 - alpha); the elements of norm +-4 are kept and the sign corrected by the unit
    g = [1, -5, -2, -2, 4]
    units, _ = units_of_order(g)
    with at_precision(30):
        order = _Order(g)
    representatives = elements_of_norm(g, -4, units)
    assert len(representatives) == 2
    assert all(order.norm(beta) == -4 for beta in representatives)
    assert not _associates(order, representatives[0], representatives[1])
    n = 4
    ideals = sorted(_lattice([order.multiply(beta, tuple(1 if i == j else 0 for j in range(n))) for i in range(n)],
                             4, n) for beta in representatives)
    assert ideals == [[[1, 0, 0, 3], [0, 1, 0, 3], [0, 0, 1, 3], [0, 0, 0, 4]],
                      [[4, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]]
    F = x**4 - 5*x**3*y - 2*x**2*y**2 - 2*x*y**3 + 4*y**4
    found = thue(F, -4, x, y)
    assert found == [(-1, -1), (1, 1)]
    _check(F, -4, found, 200)


def test_grid_of_the_boxes_covers_every_balanced_vector() -> None:
    # l = (-0.1, -0.1, 0.2) in a totally real cubic field with the limits (1, 1, 0.25): the point
    # floor(l) = (-1, -1) has last = 2 > 0.25 + 1 and was dropped (its elements reach l_last = last - 2)
    assert (-1, -1) in _grid_points([1, 1, 1], [1.0, 1.0, 0.25])
    # every vector of a box has its point, for real and complex places
    for weights, limits in (([1, 1, 1], [1.5, 0.7, 2.2]), ([1, 1, 1, 1, 1], [1.2, 0.6, 1.9, 0.8, 0.3]),
                            ([1, 2], [2.5, 1.3]), ([1, 1, 2], [0.9, 1.7, 0.4]), ([1, 2, 2], [1.1, 0.5, 0.8])):
        points = set(_grid_points(weights, limits))
        steps = 7
        free = len(weights) - 1
        for fractions in product(range(-steps, steps + 1), repeat=free):
            logs = [limit*k/steps for limit, k in zip(limits, fractions)]
            last = -sum(w*v for w, v in zip(weights, logs))/weights[-1]
            if abs(last) <= limits[-1]:
                assert tuple(int(mpmath.floor(v)) for v in logs) in points, (weights, limits, logs)


def test_thue_cubic_with_a_right_hand_side_of_100000() -> None:
    # was NotImplementedError (the enumeration of the elements of norm 10**5 in Z[2**(1/3)])
    found = thue(x**3 - 2*y**3, 10**5, x, y)
    assert found == []
    _check(x**3 - 2*y**3, 10**5, found, 300)


def test_units_of_an_order_with_a_large_second_unit() -> None:
    # Z[alpha], alpha**4 - alpha**3 - 4*alpha**2 - 192 = 0 (the order of -4*x**4 - x**3*y + x**2*y**2 + 3*y**4):
    # the second unit has coordinates of 10**26; the search swept the whole box [-64, 64]**2 of the
    # logarithms (16641 points), now the strip reduced modulo the first unit
    g = [1, -1, -4, 0, -192]
    with at_precision(60):
        order = _Order(g)
        box = _grid_points([1, 1, 2], [64.0, 64.0, 64.0])
        strip = _reduced_points(order, box, [(205, -55, 19, -4)])
        assert len(box) == 16641 and len(strip) < len(box)//5
        units, torsion = units_of_order(g)
        assert len(units) == 2 and sorted(torsion) == [(-1, 0, 0, 0), (1, 0, 0, 0)]
        assert all(abs(order.norm(u)) == 1 for u in units)
    # the same group as the one found by the sweep of the box (regulator 784.12162901...)
    reference = [(205, -55, 19, -4), (19085366576678831130348973, -31927749308680570266747,
                                      -1207901013722263070193208, 44155491461091457591039)]
    with at_precision(200):
        order = _Order(g, 200)
        rows = []
        for u in (units, reference):
            logs = mpmath.matrix([[mpmath.log(abs(order.conjugates(w)[i])) for i in order.real_indices]
                                  for w in u])
            rows.append(abs(mpmath.det(logs)))
        assert abs(rows[0] - rows[1]) < mpmath.mpf(10)**-100


def test_reduced_points_keep_the_fundamental_parallelepiped() -> None:
    # every logarithmic vector sum t_k v_k with |t_k| <= 1/2 has its floor among the points (a class whose
    # balanced elements were dropped would be lost)
    for g in ([1, 0, -3, -1], [1, -1, -4, 0, -192], [1, 0, -4, 0, 1]):
        with at_precision(60):
            order = _Order(g)
            units, _ = units_of_order(g)
            free = order.r1 + order.r2 - 1
            indices = (list(order.real_indices) + [i for i, _ in order.pairs])[:free]
            vectors = [[mpmath.log(abs(order.conjugates(u)[i])) for i in indices] for u in units]
            weights = [1]*order.r1 + [2]*order.r2
            limits = [sum(abs(mpmath.log(abs(order.conjugates(u)[i]))) for u in units)/2 + 1
                      for i in list(order.real_indices) + [i for i, _ in order.pairs]]
            points = set(_reduced_points(order, _grid_points(weights, [float(v) for v in limits]), units))
            steps = 6
            for t in product(range(-steps, steps + 1), repeat=len(units)):
                logs = [sum(mpmath.mpf(k)/(2*steps)*v[i] for k, v in zip(t, vectors)) for i in range(free)]
                assert tuple(int(mpmath.floor(v)) for v in logs) in points, (g, t)


def test_conjugates_of_large_units_keep_their_digits() -> None:
    # the conjugates sum_j c_j alpha**j of a unit with coordinates of 10**26 lose about 50 digits to
    # cancellation: at the 60 digits of the order their logarithms were right to 1e-8 only, too little for
    # the tube of the exponents and for the lattices of the reduction; the precision now covers it
    equation = ThueEquation([-4, -1, 1, 0, 3], 3)
    assert equation.solve() == [(0, -1), (0, 1)]
    order = equation.order
    with at_precision(order.precision):
        approximate = [mpmath.log(abs(c)) for u in equation.units for c in order.conjugates(u)]
    with at_precision(400):
        exact = _Order(equation.g, 400)
        accurate = [mpmath.log(abs(c)) for u in equation.units for c in exact.conjugates(u)]
        assert max(abs(a - b) for a, b in zip(sorted(approximate), sorted(accurate))) < mpmath.mpf(10)**-40
