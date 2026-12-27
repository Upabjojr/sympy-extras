"""Systems of linear recurrences and linear recurrences in two indices
(task RC): every solution is compared with the values computed by running
the recurrences, independently of the solver."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

from sympy_extras.core import Eq, Function, Integer, Symbol, expand
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.functions import KroneckerDelta, Piecewise, binomial, factorial, harmonic
from sympy_extras.polys.polytools import cancel
from sympy_extras.solvers.recurrence_systems import rsolve_bivariate, rsolve_linear_system
from sympy_extras.solvers.rsolve import rsolve, rsolve_system
from sympy.testing.pytest import raises

n, k, a = Symbol('n'), Symbol('k'), Symbol('a')
C0, C1, C2 = Symbol('C0'), Symbol('C1'), Symbol('C2')
x, y, z = Function('x'), Function('y'), Function('z')
A = Function('a')

#: one step of a system: the values at n + 1 from those at n
Step = Callable[[int, list[Expr]], list[Expr]]
#: a value of a two-index table from the values before it
Cell = Callable[[int, int, dict[tuple[int, int], Expr]], Expr]


def value(e: Expr, m: int, point: Optional[dict[Symbol, Expr]] = None) -> Expr:
    """``e`` at ``n = m`` (and at the point of the parameters), its finite
    sums evaluated."""
    rule: dict[Symbol, Expr] = {n: Integer(m)}
    rule.update(point or {})
    return cancel(expand(to_expr(to_expr(e.subs(rule)).doit())))


def run(step: Step, start: Sequence[Expr], count: int) -> list[list[Expr]]:
    values = [list(start)]
    for m in range(count - 1):
        values.append([cancel(expand(v)) for v in step(m, values[-1])])
    return values


def assert_runs(solution: Optional[dict[AppliedUndef, Expr]], functions: Sequence[AppliedUndef],
                values: list[list[Expr]], point: Optional[dict[Symbol, Expr]] = None) -> None:
    assert solution is not None
    for m, row in enumerate(values):
        for f, v in zip(functions, row):
            assert cancel(expand(value(solution[f], m, point) - v)) == 0, (f, m, value(solution[f], m, point), v)


def table(cell: Cell, size: int) -> dict[tuple[int, int], Expr]:
    values: dict[tuple[int, int], Expr] = {}
    for i in range(size):
        for j in range(size):
            values[(i, j)] = cell(i, j, values)
    return values


def assert_table(solution: Optional[Expr], values: dict[tuple[int, int], Expr]) -> None:
    assert solution is not None
    for (i, j), v in values.items():
        at = cancel(expand(to_expr(to_expr(solution.subs({n: Integer(i), k: Integer(j)})).doit())))
        assert at == v, ((i, j), at, v)


# ---------------------------------------------------------------------------
# systems with coefficients depending on n

def test_polynomial_coefficients() -> None:
    # (before: rsolve_system returned None for coefficients depending on n)
    equations = [Eq(x(n + 1), (n + 1)*x(n) + y(n)), Eq(y(n + 1), (n + 1)*y(n))]
    solution = rsolve_system(equations, [x(n), y(n)], {x(0): 0, y(0): 1})
    assert solution == {x(n): factorial(n)*harmonic(n), y(n): factorial(n)}
    assert_runs(solution, [x(n), y(n)],
                run(lambda m, v: [(m + 1)*v[0] + v[1], (m + 1)*v[1]], [Integer(0), Integer(1)], 8))


def test_coupled_polynomial_coefficients() -> None:
    # x(n + 2) = (n + 1)*(n + 2)*x(n): the solutions n! and (-1)**n*n!
    equations = [Eq(x(n + 1), y(n)), Eq(y(n + 1), (n + 1)*(n + 2)*x(n))]
    general = rsolve_linear_system(equations, [x(n), y(n)])
    assert_runs(general, [x(n), y(n)], run(lambda m, v: [v[1], (m + 1)*(m + 2)*v[0]], [C0, C1], 8))


def test_hypergeometric_right_hand_side() -> None:
    equations = [Eq(x(n + 1), (n + 1)*x(n) + y(n) + 2**n), Eq(y(n + 1), 2*y(n) + 1)]
    solution = rsolve_linear_system(equations, [x(n), y(n)], {x(0): 1, y(0): 0})
    assert_runs(solution, [x(n), y(n)],
                run(lambda m, v: [(m + 1)*v[0] + v[1] + 2**m, 2*v[1] + 1], [Integer(1), Integer(0)], 8))
    # a rational coefficient, a pole at n = -1 only
    general = rsolve_linear_system([Eq(x(n + 1), x(n)/(n + 1) + y(n)), Eq(y(n + 1), y(n)/(n + 1))], [x(n), y(n)])
    assert_runs(general, [x(n), y(n)], run(lambda m, v: [v[0]/(m + 1) + v[1], v[1]/(m + 1)], [C0, C1], 7))


def test_block_triangular_system() -> None:
    # y alone first; x(n + 1) = (n + 1)*x(n) + 2*(n + 1)*y(n) then has a
    # right-hand side with a sum, solved as a first order recurrence (the
    # scalar recurrence of order 2 of x is not solved by rsolve_linear)
    equations = [Eq(x(n + 1), (n + 1)*x(n) + (2*n + 2)*y(n)), Eq(y(n + 1), (n + 1)*y(n) + 1)]
    solution = rsolve_linear_system(equations, [x(n), y(n)], {x(0): 1, y(0): 1})
    assert solution is not None and list(solution) == [x(n), y(n)]
    assert_runs(solution, [x(n), y(n)],
                run(lambda m, v: [(m + 1)*v[0] + (2*m + 2)*v[1], (m + 1)*v[1] + 1], [Integer(1), Integer(1)], 8))
    equations = [Eq(x(n + 1), n + (n + 1)*x(n) + (2*n + 2)*y(n)), Eq(y(n + 1), (n + 1)*y(n) + 1)]
    general = rsolve_linear_system(equations, [x(n), y(n)])
    assert_runs(general, [x(n), y(n)], run(lambda m, v: [m + (m + 1)*v[0] + (2*m + 2)*v[1], (m + 1)*v[1] + 1], [C0, C1], 7))


def test_higher_order_system() -> None:
    equations = [Eq(x(n + 2), x(n + 1) + x(n) + y(n)), Eq(y(n + 1), 2*y(n))]
    solution = rsolve_linear_system(equations, [x(n), y(n)], {x(0): 0, x(1): 1, y(0): 1})
    xs: list[Expr] = [Integer(0), Integer(1)]
    ys: list[Expr] = [Integer(1)]
    for m in range(8):
        xs.append(xs[m + 1] + xs[m] + ys[m])
        ys.append(2*ys[m])
    assert_runs(solution, [x(n), y(n)], [[xs[m], ys[m]] for m in range(8)])


def test_singular_leading_matrix() -> None:
    # x(n + 1) + y(n + 1) given twice: 2*x(n) = y(n) at every n >= 0, so
    # that y(0) is not free (before: None)
    equations = [Eq(x(n + 1) + y(n + 1), x(n)), Eq(2*x(n + 1) + 2*y(n + 1), y(n))]
    general = rsolve_system(equations, [x(n), y(n)])
    assert general is not None
    assert general[x(n)].free_symbols == general[y(n)].free_symbols == {C0, n}
    assert_runs(general, [x(n), y(n)], run(lambda m, v: [v[0]/3, v[1]/3], [C0, 2*C0], 6))
    assert_runs(rsolve_system(equations, [x(n), y(n)], {x(0): 1, y(0): 2}), [x(n), y(n)],
                run(lambda m, v: [v[0]/3, v[1]/3], [Integer(1), Integer(2)], 6))
    raises(ValueError, lambda: rsolve_system(equations, [x(n), y(n)], {x(0): 1, y(0): 1}))
    # the combination x(n) - y(n) = 1 holds at n = 0 too: y(0) = x(0) - 1
    equations = [Eq(x(n + 1) + y(n + 1), 2*x(n)), Eq(x(n + 1) + y(n + 1), x(n) + y(n) + 1)]
    found = rsolve_linear_system(equations, [x(n), y(n)])
    assert found is not None and found[y(n)].free_symbols == {C0, n}
    for m in range(6):
        xs = [value(found[x(n)], i) for i in (m, m + 1)]
        ys = [value(found[y(n)], i) for i in (m, m + 1)]
        assert cancel(xs[1] + ys[1] - 2*xs[0]) == 0
        assert cancel(xs[1] + ys[1] - xs[0] - ys[0] - 1) == 0
    assert value(found[x(n)], 0) == C0 and value(found[y(n)], 0) == C0 - 1


def test_initial_values_at_any_index() -> None:
    solution = rsolve_linear_system([Eq(x(n + 1), x(n) + y(n)), Eq(y(n + 1), y(n))], [x(n), y(n)], {x(3): 5, y(0): 1})
    assert solution == {x(n): n + 2, y(n): Integer(1)}
    # the value of a function without shifts fixes y(0)
    solution = rsolve_system([Eq(y(n + 1), z(n)), Eq(z(n), 2*y(n) + 2**n)], [y(n), z(n)], {z(0): 3})
    assert_runs(solution, [y(n), z(n)], run(lambda m, v: [v[1], 2*v[1] + 2**(m + 1)], [Integer(1), Integer(3)], 6))
    raises(ValueError, lambda: rsolve_linear_system([Eq(x(n + 1), x(n))], [x(n)], {x(-1): 1}))


def test_structure_changes_with_a_parameter() -> None:
    # the leading matrix is singular at a = 0, where x(n) = -y(n)
    equations = [Eq(a*x(n + 1), x(n) + y(n)), Eq(y(n + 1), y(n))]
    solution = rsolve_linear_system(equations, [x(n), y(n)], {y(0): 1})
    assert solution is not None
    xa = solution[x(n)]
    assert isinstance(xa, Piecewise) and xa.args[0].cond == Eq(a, 0)
    assert_runs(solution, [x(n), y(n)], [[Integer(-1), Integer(1)]]*5, {a: Integer(0)})
    assert_runs(solution, [x(n), y(n)], run(lambda m, v: [(v[0] + v[1])/3, v[1]], [C0, Integer(1)], 6),
                {a: Integer(3)})
    # det = a**2 - 1: cases a = 1 and a = -1, where x(0) and y(0) are tied
    equations = [Eq(a*x(n + 1) + y(n + 1), x(n)), Eq(x(n + 1) + a*y(n + 1), y(n))]
    solution = rsolve_linear_system(equations, [x(n), y(n)])
    assert_runs(solution, [x(n), y(n)], run(lambda m, v: [v[0]/2, v[1]/2], [C0, C0], 5), {a: Integer(1)})
    assert_runs(solution, [x(n), y(n)], run(lambda m, v: [-v[0]/2, -v[1]/2], [C0, -C0], 5), {a: Integer(-1)})
    assert_runs(solution, [x(n), y(n)],
                run(lambda m, v: [(2*v[0] - v[1])/3, (2*v[1] - v[0])/3], [C0, C1], 5), {a: Integer(2)})


def test_jordan_structure_cases() -> None:
    # the eigenvalues a and 1 meet at a = 1, a Jordan block
    solution = rsolve_linear_system([Eq(x(n + 1), a*x(n) + y(n)), Eq(y(n + 1), y(n))], [x(n), y(n)])
    assert solution is not None
    assert_runs(solution, [x(n), y(n)], run(lambda m, v: [v[0] + v[1], v[1]], [C0, C1], 6), {a: Integer(1)})
    assert_runs(solution, [x(n), y(n)], run(lambda m, v: [2*v[0] + v[1], v[1]], [C0, C1], 6), {a: Integer(2)})
    # a nilpotent matrix at a = 0
    solution = rsolve_linear_system([Eq(x(n + 1), y(n)), Eq(y(n + 1), -a*x(n))], [x(n), y(n)])
    assert_runs(solution, [x(n), y(n)], run(lambda m, v: [v[1], Integer(0)], [C0, C1], 5), {a: Integer(0)})
    assert_runs(solution, [x(n), y(n)], run(lambda m, v: [v[1], -4*v[0]], [C0, C1], 5), {a: Integer(4)})


def test_systems_not_solved() -> None:
    # the leading coefficient vanishes at n = 0: not handled
    assert rsolve_linear_system([Eq(n*x(n + 1), x(n) + y(n)), Eq(y(n + 1), y(n))], [x(n), y(n)]) is None
    # a free function
    assert rsolve_linear_system([Eq(x(n + 1) + y(n + 1), x(n) + y(n)), Eq(2*x(n + 1) + 2*y(n + 1), 2*x(n) + 2*y(n))],
                                [x(n), y(n)]) is None
    # nonlinear
    assert rsolve_linear_system([Eq(x(n + 1), x(n)*y(n)), Eq(y(n + 1), y(n))], [x(n), y(n)]) is None


# ---------------------------------------------------------------------------
# two indices

def test_pascal() -> None:
    def pascal(i: int, j: int, t: dict[tuple[int, int], Expr]) -> Expr:
        if i == 0:
            return Integer(int(j == 0))
        if j == 0:
            return Integer(1)
        return t[(i - 1, j - 1)] + t[(i - 1, j)]
    found = rsolve_bivariate(Eq(A(n + 1, k + 1), A(n, k) + A(n, k + 1)), A(n, k),
                             {A(n, 0): 1, A(0, k): KroneckerDelta(k, 0)})
    assert found == binomial(n, k)
    assert_table(found, table(pascal, 8))
    # the same through rsolve, the row given with a Piecewise
    boundary: dict[AppliedUndef, Expr] = {A(n, 0): Integer(1), A(0, k): Piecewise((1, Eq(k, 0)), (0, True))}
    assert rsolve(Eq(A(n, k), A(n - 1, k - 1) + A(n - 1, k)), A(n, k), boundary) == binomial(n, k)


def test_delannoy() -> None:
    def delannoy(i: int, j: int, t: dict[tuple[int, int], Expr]) -> Expr:
        if i == 0 or j == 0:
            return Integer(1)
        return t[(i - 1, j)] + t[(i, j - 1)] + t[(i - 1, j - 1)]
    found = rsolve_bivariate(Eq(A(n, k), A(n - 1, k) + A(n, k - 1) + A(n - 1, k - 1)), A(n, k), {A(n, 0): 1, A(0, k): 1})
    assert_table(found, table(delannoy, 8))
    assert found is not None
    # the central Delannoy numbers (OEIS A001850)
    assert [value(found.subs(k, n), m) for m in range(6)] == [1, 3, 13, 63, 321, 1683]


def test_lattice_paths_and_right_hand_side() -> None:
    def paths(i: int, j: int, t: dict[tuple[int, int], Expr]) -> Expr:
        return Integer(1) if i == 0 or j == 0 else t[(i - 1, j)] + t[(i, j - 1)]
    found = rsolve_bivariate(Eq(A(n + 1, k + 1), A(n, k + 1) + A(n + 1, k)), A(n, k), {A(n, 0): 1, A(0, k): 1})
    assert found == binomial(k + n, k)
    assert_table(found, table(paths, 8))

    def inhomogeneous(i: int, j: int, t: dict[tuple[int, int], Expr]) -> Expr:
        return Integer(1) if i == 0 or j == 0 else t[(i - 1, j - 1)] + t[(i - 1, j)] + 2**(i - 1)
    found = rsolve_bivariate(Eq(A(n + 1, k + 1), A(n, k) + A(n, k + 1) + 2**n), A(n, k), {A(n, 0): 1, A(0, k): 1})
    assert_table(found, table(inhomogeneous, 8))


def test_boundary_exceptions() -> None:
    # a column with exceptions at n = 0 and n = 2: rows computed up to
    # there, cases Eq(n, m)
    def cell(i: int, j: int, t: dict[tuple[int, int], Expr]) -> Expr:
        if i == 0:
            return Integer(1)
        if j == 0:
            return Integer(5) if i == 2 else Integer(0)
        return t[(i - 1, j - 1)] + t[(i, j - 1)]
    found = rsolve_bivariate(Eq(A(n + 1, k + 1), A(n, k) + A(n + 1, k)), A(n, k),
                             {A(n, 0): KroneckerDelta(n, 0) + 5*KroneckerDelta(n, 2), A(0, k): 1})
    assert_table(found, table(cell, 8))
    # a single value a(0, 0) overrides the row
    found = rsolve_bivariate(Eq(A(n + 1, k + 1), A(n, k) + A(n, k + 1)), A(n, k), {A(n, 0): 1, A(0, k): 0, A(0, 0): 1})
    assert found == binomial(n, k)


def test_second_order_in_one_index() -> None:
    # r = 2: the characteristic polynomial (z - 1)*(z - 1 - y) splits
    def cell(i: int, j: int, t: dict[tuple[int, int], Expr]) -> Expr:
        if i < 2:
            return Integer(1) if i == 0 else Integer(j + 2)
        if j == 0:
            return Integer(i + 1)
        return 2*t[(i - 1, j)] + t[(i - 1, j - 1)] - t[(i - 2, j)] - t[(i - 2, j - 1)]
    found = rsolve_bivariate(Eq(A(n + 2, k + 1), 2*A(n + 1, k + 1) + A(n + 1, k) - A(n, k + 1) - A(n, k)), A(n, k),
                             {A(0, k): 1, A(1, k): k + 2, A(n, 0): n + 1})
    assert_table(found, table(cell, 8))


def test_bivariate_errors_and_limits() -> None:
    pascal = Eq(A(n + 1, k + 1), A(n, k) + A(n, k + 1))
    raises(ValueError, lambda: rsolve_bivariate(pascal, A(n, k), {A(n, 0): 1}))
    raises(ValueError, lambda: rsolve_bivariate(pascal, A(n, k), {A(n, 0): 1, A(0, k): 2}))
    raises(ValueError, lambda: rsolve(pascal, A(n, k), [1, 2]))
    # coefficients with a parameter: no cases, not solved
    assert rsolve_bivariate(Eq(A(n + 1, k + 1), a*A(n, k) + A(n, k + 1)), A(n, k), {A(n, 0): 1, A(0, k): 1}) is None
    # no corner: a(n + 1, k) and a(n, k + 1)
    assert rsolve_bivariate(Eq(A(n + 1, k), A(n, k + 1)), A(n, k), {A(n, 0): 1, A(0, k): 1}) is None
