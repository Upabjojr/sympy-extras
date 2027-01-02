r"""Systems of linear recurrences, and linear recurrences in two indices.

Systems
=======

:func:`rsolve_linear_system` solves a square system of linear recurrences
in the functions `y_1(n), \ldots, y_k(n)`, each equation a linear
combination of shifts `y_j(n + s)` with coefficients rational in `n` (and
in parameters) and a right-hand side which is a sum of hypergeometric
terms in `n`. The steps:

1. **The state.** Each function has a highest shift `t_j` over the
   equations; the state is the vector `X(n)` of the lower shifts
   `y_j(n + s)`, `s < t_j`, and the equations are written `L(n) T(n) +
   S(n) X(n) = b(n)` on the vector `T(n)` of the highest shifts.
2. **The shuffle.** When the leading matrix `L` is singular, a vector
   `v` of its left kernel combines the equations into one without
   highest shifts, `c(n) X(n) = h(n)`; it replaces an equation `e` with
   `v_e(n) \ne 0` at every `n \ge 0` after being shifted to `c(n + 1)
   X(n + 1) = h(n + 1)`, and `c(0) X(0) = h(0)` constrains the initial
   state (the system is equivalent: `v_e` vanishes at no index). It is
   Luenberger's shuffle algorithm for descriptor systems [3]_ on the
   equations of the recurrences (Abramov's EG-eliminations [1]_ are its
   fraction-free form). A combination without any term leaves a function
   free (or the system inconsistent): ``None``.
3. **The explicit system** `X(n + 1) = A(n) X(n) + F(n)` and the initial
   state: the constraints of the shuffle and the initial values (given at
   any index: the value of `y_j(m)` is an affine function of `X(0)`,
   found by running the system) are solved for `X(0)`; the free
   coordinates (the last ones are eliminated first, so that the first
   values stay free) are the constants, ``C_i`` for the coordinate ``i``
   of the state (``C0, C1, ...`` when no value is determined).
4. **Uncoupling** by a cyclic vector for each component [1]_ [2]_: the
   rows `r_0 = e_c`, `r_{i + 1}(n) = r_i(n + 1) A(n)` (and `s_{i + 1}(n) =
   r_i(n + 1) F(n) + s_i(n + 1)`) give `x_c(n + i) = r_i(n) X(n) +
   s_i(n)`; the first `r_K` in the span of the previous ones, `r_K =
   \sum \lambda_i r_i`, gives the scalar recurrence `x_c(n + K) - \sum
   \lambda_i(n) x_c(n + i) = s_K(n) - \sum \lambda_i(n) s_i(n)` of the
   least order for that component, its denominators cleared. It is
   solved by :func:`~sympy_extras.solvers.recurr.rsolve_linear` from the
   values of the component computed by running the system (as many as
   the order, and the values after the nonnegative integer zeros of its
   leading coefficient, which the scalar recurrence does not determine),
   so that the constants of the components agree. The functions are
   first grouped by the strongly connected components of the graph of
   `A` (block triangular form): the components of a block are tried first
   on the block alone, the components of the earlier blocks entering its
   right-hand side (a lower order); when :func:`rsolve_linear` does not
   take that right-hand side (a sum) and the order is 1, the solution is
   written `H(n) (x(0) - \sum_{i < n} rhs(i)/(p_0(i) H(i)))` with `H` the
   solution of the homogeneous equation; failing that, the cyclic vector
   of the whole system is used. A component whose scalar recurrence is
   not solved gives ``None``.
5. **The check**: the solution is substituted into the equations at the
   first indices and compared with the initial values (exactly);
   ``None`` if it fails.

**Parameters.** Where the parameters make the leading matrix singular,
the pivot of a shuffle vanish or the constraints of the initial state
degenerate (zeros of minors free of `n`), the structure of the system
changes: at each such isolated value the system is solved again, a case
``Eq(a, value)`` of every component, before the generic solution (whose
components carry the cases of :func:`rsolve_linear`, where characteristic
roots of a component meet: the Jordan structure changes). The candidate
values are those of :func:`~sympy_extras._special_values.special_points`
of these minors; when the system at one of them is not solved, the
answer is ``None`` (the generic one may be wrong there).

**Limitations.** A leading matrix singular at a nonnegative integer `n`
(``n*y(n + 1) = ...``) or coefficients with a pole there give ``None``:
the values there are not determined by the closed form of the scalar
recurrences, and are not computed separately.

Recurrences in two indices
==========================

:func:`rsolve_bivariate` solves a linear recurrence with constant
coefficients in two indices, `\sum c_{ij} a(n + i, k + j) = f(n, k)` for
`n, k \ge 0`, whose highest shifts `(r, s)` in both indices are those of
one term (the *corner*, `c_{rs} \ne 0`): `a(n, k)` is determined for `n
\ge r`, `k \ge s` by the boundary values, the rows `a(i, k)`, `i < r`,
and the columns `a(n, j)`, `j < s`, given as closed forms (polynomials
times exponentials, with finitely many exceptions written with
``Piecewise((v, Eq(k, m)), ...)`` or ``KroneckerDelta``). The generating
functions of the rows `R_n(y) = \sum_k a(n, k) y^k` satisfy the linear
recurrence in `n` with coefficients in `\mathbb{Q}[y]`

.. math:: \sum_i p_i(y) R_{n + i}(y) = y^s F_n(y) + \sum_{i, j} c_{ij}
          y^{s - j} \sum_{l < j} a(n + i, l)\, y^l,
          \qquad p_i(y) = \sum_j c_{ij} y^{s - j},

(multiply the recurrence by `y^{k + s}` and sum over `k \ge 0`), solved
by :func:`rsolve_linear` with `y` as a parameter from the generating
functions of the boundary rows; its solution, a sum of terms `c(y)\, n^d
\rho(y)^n`, gives the bivariate generating function `\sum_n R_n(y)
x^n`, a rational function. The coefficient of `y^k` is extracted term by
term: `c(y)` and `\rho(y)` are factored into `y^e` and powers of linear
factors `1 - \beta y` (a numerator which does not split is expanded into
monomials), and

.. math:: [y^m] \prod_{l=1}^L (1 - \beta_l y)^{E_l} = \sum_{j_1 + \cdots
          + j_L = m} \prod_l \binom{E_l}{j_l} (-\beta_l)^{j_l},

a nested finite sum (``binomial(E, j)`` the generalised binomial
coefficient, zero for negative `j`, and `\binom{-m}{j}(-\beta)^j =
\binom{m + j - 1}{j}\beta^j` written so for the exponents negative at
every `n \ge 0`). When the characteristic polynomial in `n` does not
split over `\mathbb{Q}(y)`, the roles of `n` and `k` are exchanged (the
columns); otherwise, or when a factor of `\rho` or of the denominator of
`c` is not linear over `\mathbb{Q}`, the answer is ``None``. The result
is checked against the values computed from the recurrence and the
boundary on a square of indices.

A recurrence such as that of the Narayana numbers, which are no solution
of a recurrence with constant coefficients on the quarter plane (their
generating function is algebraic of degree two, not rational), is out of
reach of this method.

The module is written on the core and imports no SymPy.

References
==========

.. [1] S. A. Abramov, E. V. Zima, A universal program to uncouple linear
   systems, Proceedings of CMCP'96, Moscow (1996) 16–26; S. A. Abramov,
   EG-eliminations, Journal of Difference Equations and Applications 5
   (1999) 393–433.
.. [2] M. A. Barkatou, An algorithm for computing a companion block
   diagonal form for a system of linear differential equations, AAECC 4
   (1993) 185–195 (cyclic vectors).
.. [3] D. G. Luenberger, Time-invariant descriptor systems, Automatica 14
   (1978) 473–480 (the shuffle algorithm).
.. [4] R. P. Stanley, Enumerative Combinatorics, Volume 1, Cambridge
   University Press (1997), chapter 4 (rational generating functions);
   H. S. Wilf, generatingfunctionology, 2nd edition, Academic Press
   (1994), sections 1.5–1.6 (two-index recurrences, Delannoy numbers).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Optional, Sequence, Union

from sympy_extras._numeric import proved_zero
from sympy_extras._timeout import attempt
from sympy_extras._special_values import Point, complex_point, point_condition, special_points, undefined_at
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, Function, diff, expand
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, nan, zoo
from sympy_extras.core.power import Pow, pow as power
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import Factorial, RisingFactorial, binomial
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.tensor_functions import KroneckerDelta, KroneckerDeltaNode
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.matrices.linalg import det, elimination_pivots, inverse, linear_solve, nullspace, rref
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel, factor_list
from sympy_extras.polys.rationaltools import together
from sympy_extras.settings import settings
from sympy_extras.simplify.radsimp import denom, numer
from sympy_extras.solvers.recurr import rsolve_linear

__all__ = ['rsolve_linear_system', 'rsolve_bivariate']

ZERO: Final[Expr] = Integer(0)
ONE: Final[Expr] = Integer(1)

#: an equation, ``lhs - rhs`` or an ``Eq``
Equation = Union[Expr, Eq]
#: the initial values of a system, ``{y(0): ..., z(3): ...}``
SystemInit = Mapping[AppliedUndef, ExprLike]
#: a shift of a function of the system: ``(index of the function, shift)``
Key = tuple[int, int]

#: the most values of the parameters at which the structure of a system
#: changes which get cases (more give ``None``)
_MAX_STRUCTURAL_POINTS: Final[int] = 6
#: the number of indices after the initial ones at which a solution is
#: checked by substitution
_CHECKED: Final[int] = 5


class _Equation:
    """``sum coefficients[(j, s)]*y_j(n + s) = rhs``."""

    __slots__ = ('coefficients', 'rhs')

    def __init__(self, coefficients: dict[Key, Expr], rhs: Expr) -> None:
        self.coefficients: Final[dict[Key, Expr]] = coefficients
        self.rhs: Final[Expr] = rhs

    def coefficient(self, key: Key) -> Expr:
        return self.coefficients.get(key, ZERO)

    def substituted(self, old: Basic, new: Basic) -> _Equation:
        return _Equation({key: _normal(to_expr(c.subs(old, new))) for key, c in self.coefficients.items()},
                         expand(to_expr(self.rhs.subs(old, new))))


# ---------------------------------------------------------------------------
# helpers

def _difference(equation: Equation) -> Expr:
    return add(equation.lhs, mul(Integer(-1), equation.rhs)) if isinstance(equation, Eq) else equation


def _normal(e: Expr) -> Expr:
    """``e`` expanded and cancelled."""
    expanded = expand(e)
    try:
        return cancel(expanded)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return expanded


def _vanishes(e: Expr) -> bool:
    """Whether ``e`` is exactly zero: a rational function of its symbols
    (and radicals) which cancels, or a number proved zero."""
    normal = _normal(e)
    if normal == ZERO:
        return True
    if normal.free_symbols:
        return False
    return proved_zero(normal)


def _evaluated(expr: Expr) -> Expr:
    """``expr`` with its sums and products with integer limits written out
    and its factorials evaluated."""
    if not expr.has(Sum, Product):
        return expr.doit() if expr.has(RisingFactorial, Factorial) else expr
    if isinstance(expr, (Sum, Product)):
        function = expr.function
        for index, lo, hi in expr.limits:
            if not (isinstance(lo, Integer) and isinstance(hi, Integer)):
                return expr.doit()
            if hi.p < lo.p - 1:
                # Karr's convention: the sum from lo to hi < lo - 1 is minus
                # the sum from hi + 1 to lo - 1
                values = [_evaluated(to_expr(function.subs(index, Integer(i)))) for i in range(hi.p + 1, lo.p)]
                if isinstance(expr, Sum):
                    function = mul(Integer(-1), add(*values))
                else:
                    function = power(mul(*values), -1)
                continue
            values = [_evaluated(to_expr(function.subs(index, Integer(i)))) for i in range(lo.p, hi.p + 1)]
            function = add(*values) if isinstance(expr, Sum) else mul(*values)
        return function
    if not expr.args:
        return expr
    rebuilt = expr.func(*[_evaluated(a) if isinstance(a, Expr) else a for a in expr.args])
    if not isinstance(rebuilt, Expr):
        raise TypeError('%s is not an expression' % (rebuilt,))
    return rebuilt.doit()


def _value(expr: Expr, n: Symbol, at: int) -> Expr:
    """``expr`` at ``n = at``, its finite sums written out."""
    return _evaluated(to_expr(expr.subs(n, Integer(at))))


def _generic(expr: Expr) -> Optional[Expr]:
    """The generic branch of ``expr``: the branches of a ``Piecewise``
    whose conditions are equations of the parameters are skipped (the
    conditions on the index are decided once it is substituted);
    ``None`` without a default branch."""
    if not isinstance(expr, Piecewise):
        return expr
    for pair in expr.args:
        if pair.cond == true:
            return _generic(pair.expr)
    return None


def _index_case(condition: Boolean, n: Symbol) -> Optional[int]:
    """``m`` for the condition ``Eq(n, m)``."""
    if not isinstance(condition, Eq):
        return None
    for left, right in ((condition.lhs, condition.rhs), (condition.rhs, condition.lhs)):
        if left == n and isinstance(right, Integer):
            return right.p
    return None


def _tidy_cases(expr: Expr, n: Symbol) -> Expr:
    """``expr`` without the cases just before its default branch which it
    covers: the same expression, or ``Eq(n, m)`` with the value of the
    default branch at ``m`` (a first value which the closed form gives)."""
    if not isinstance(expr, Piecewise) or expr.args[-1].cond != true:
        return expr
    pairs = [(pair.expr, pair.cond) for pair in expr.args]
    default = pairs[-1][0]
    while len(pairs) > 1:
        value, condition = pairs[-2]
        m = _index_case(condition, n)
        if value == default:
            pairs.pop(-2)
            continue
        if m is not None and m >= 0:
            at = _value(default, n, m)
            if not at.has(nan, zoo) and _vanishes(add(at, mul(Integer(-1), value))):
                pairs.pop(-2)
                continue
        break
    return default if len(pairs) == 1 else Piecewise(*pairs)


def _index(y: AppliedUndef) -> Symbol:
    argument = y.args[0] if len(y.args) == 1 else None
    if not isinstance(argument, Symbol):
        raise ValueError("%s is not a function of one symbol" % (y,))
    return argument


def _applied(f: AppliedUndef, point: Expr) -> AppliedUndef:
    value = f.func(point)
    if not isinstance(value, AppliedUndef):
        raise TypeError('%s is not an undefined function' % (f.func,))
    return value


def _fresh(name: str, n: Symbol) -> AppliedUndef:
    value = Function(name)(n)
    if not isinstance(value, AppliedUndef):
        raise TypeError(name)
    return value


def _factors(p: Expr) -> list[Expr]:
    """The irreducible factors of the numerator of ``p`` (``[p]`` when it
    is not factored)."""
    top = numer(together(p))
    if not top.free_symbols:
        return []
    try:
        _, factors = factor_list(top)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return [top]
    return [f for f, _ in factors]


def _integer_zeros(p: Expr, n: Symbol) -> Optional[list[int]]:
    """The nonnegative integer zeros in ``n`` of the numerator of ``p``
    which do not depend on the parameters; ``None`` when it is not
    factored."""
    zeros: list[int] = []
    for f in _factors(p):
        if not f.has(n) or f.free_symbols != {n}:
            continue
        try:
            poly = Poly(f, n)
        except BasePolynomialError:
            return None
        if poly.degree() != 1:
            continue
        c1, c0 = poly.all_coeffs()
        root = cancel(mul(Integer(-1), c0, power(c1, -1)))
        if isinstance(root, Integer) and root.p >= 0:
            zeros.append(root.p)
    return sorted(set(zeros))


def _shifted(e: Expr, n: Symbol, by: int) -> Expr:
    return to_expr(e.subs(n, add(n, Integer(by)))) if by else e


# ---------------------------------------------------------------------------
# the parsing of a system

def _parse_equation(equation: Equation, functions: Sequence[AppliedUndef], n: Symbol) -> Optional[_Equation]:
    """The coefficients of an equation, its least shift moved to ``n`` when
    it is negative; ``None`` when it is not linear in the functions, or
    its coefficients are not rational in ``n``."""
    expr = _difference(equation)
    heads = [f.func for f in functions]
    applications: list[tuple[AppliedUndef, Key]] = []
    for t in expr.atoms(AppliedUndef):
        if not isinstance(t, AppliedUndef) or t.func not in heads:
            continue
        j = heads.index(t.func)
        point = t.args[0] if len(t.args) == 1 else None
        offset = expand(add(point, mul(Integer(-1), n))) if isinstance(point, Expr) else None
        if not isinstance(offset, Integer):
            raise ValueError("%s is not a shift of %s by an integer" % (t, functions[j]))
        applications.append((t, (j, offset.p)))
    if not applications:
        return None
    least = min(s for _, (_, s) in applications)
    if least < 0:
        expr = _shifted(expr, n, -least)
        applications = [(_applied(functions[j], add(n, Integer(s - least))), (j, s - least))
                        for _, (j, s) in applications]
    dummies: dict[Key, Dummy] = {}
    rule: dict[Basic, Basic] = {}
    for application, key in applications:
        if key not in dummies:
            dummies[key] = Dummy('y%d_%d' % key)
        rule[application] = dummies[key]
    replaced = expand(to_expr(expr.xreplace(rule)))
    keys_of: dict[Expr, Key] = {d: key for key, d in dummies.items()}
    symbols = list(dummies.values())
    coefficients: dict[Key, Expr] = {}
    rhs: Expr = ZERO
    for term in Add.make_args(replaced):
        coefficient, dependent = term.as_independent(*symbols)
        if dependent == ONE:
            rhs = add(rhs, mul(Integer(-1), coefficient))
        elif dependent in keys_of:
            key = keys_of[dependent]
            coefficients[key] = add(coefficients.get(key, ZERO), coefficient)
        else:
            return None
    result: dict[Key, Expr] = {}
    for key, c in coefficients.items():
        normal = _normal(c)
        if normal.has(*symbols) or not normal.is_rational_function(n):
            return None
        if normal != ZERO:
            result[key] = normal
    if not result:
        return None
    return _Equation(result, expand(rhs))


# ---------------------------------------------------------------------------
# systems

class _Generic:
    """The generic solution of a system: the components (with the dummies
    of the free values), the minors whose zeros in the parameters change
    the structure of the system, and the dummies."""

    __slots__ = ('components', 'candidates', 'constants')

    def __init__(self, components: dict[AppliedUndef, Expr], candidates: list[Expr],
                 constants: list[tuple[int, Dummy]]) -> None:
        self.components: Final[dict[AppliedUndef, Expr]] = components
        self.candidates: Final[list[Expr]] = candidates
        self.constants: Final[list[tuple[int, Dummy]]] = constants


def _parameter_factors(p: Expr, n: Symbol) -> list[Expr]:
    """The factors of the numerator of ``p`` which depend on parameters
    but not on ``n``."""
    return [f for f in _factors(p) if not f.has(n) and f.free_symbols]


def _combination(equations: Sequence[_Equation], v: Sequence[Expr]) -> _Equation:
    coefficients: dict[Key, Expr] = {}
    for e, w in zip(equations, v):
        if w == ZERO:
            continue
        for key, c in e.coefficients.items():
            coefficients[key] = add(coefficients.get(key, ZERO), mul(w, c))
    rhs = add(*[mul(w, e.rhs) for e, w in zip(equations, v)])
    normal = {key: _normal(c) for key, c in coefficients.items()}
    return _Equation({key: c for key, c in normal.items() if c != ZERO}, expand(rhs))


def _shuffle(equations: list[_Equation], top: list[int], n: Symbol
             ) -> Optional[tuple[list[_Equation], list[_Equation], list[Expr]]]:
    """The equations with an invertible leading matrix, the constraints at
    ``n = 0`` found on the way (equations in the lower shifts) and the
    pivots of the shuffle which depend on the parameters; ``None`` when a
    combination of the equations has no term left, or no equation can be
    replaced at every index."""
    k = len(top)
    current = list(equations)
    constraints: list[_Equation] = []
    pivots: list[Expr] = []
    state_size = sum(top)
    for _ in range(state_size + k + 1):
        lead = ExprMatrix.from_rows([[e.coefficient((j, top[j])) for j in range(k)] for e in current])
        if det(lead) != ZERO:
            return current, constraints, pivots
        kernel = nullspace(lead.transpose())
        if not kernel:
            return None
        column = [kernel[0][i, 0] for i in range(k)]
        common = denom(together(add(*[mul(c, Dummy('v%d' % i)) for i, c in enumerate(column)])))
        v = [_normal(mul(c, common)) for c in column]
        combined = _combination(current, v)
        if any(key[1] == top[key[0]] for key in combined.coefficients):
            raise RuntimeError('the leading terms did not cancel')  # pragma: no cover
        if not combined.coefficients:
            # a function is free (or the equations are inconsistent)
            return None
        chosen: Optional[int] = None
        for i, w in enumerate(v):
            if w == ZERO:
                continue
            if not w.has(n):
                chosen = i
                if not w.free_symbols:
                    break
        if chosen is None:
            for i, w in enumerate(v):
                zeros = _integer_zeros(w, n) if w != ZERO else None
                if zeros == [] and not (set(_factors(w)) - {f for f in _factors(w) if f.free_symbols == {n}}):
                    chosen = i
                    break
        if chosen is None:
            return None
        pivots.extend(_parameter_factors(v[chosen], n))
        constraints.append(combined.substituted(n, ZERO))
        coefficients = {(j, s + 1): _shifted(c, n, 1) for (j, s), c in combined.coefficients.items()}
        current[chosen] = _Equation(coefficients, _shifted(combined.rhs, n, 1))
    return None


def _run(A: ExprMatrix, F: Sequence[Expr], X0: Sequence[Expr], n: Symbol, count: int) -> list[list[Expr]]:
    """``X(0), ..., X(count - 1)`` of ``X(n + 1) = A(n) X(n) + F(n)``."""
    X = [_normal(x) for x in X0]
    runs = [X]
    size = len(X)
    for m in range(count - 1):
        At = [[_normal(to_expr(A[r, c].subs(n, Integer(m)))) for c in range(size)] for r in range(size)]
        Ft = [_value(f, n, m) for f in F]
        X = [_normal(add(*[mul(At[r][c], X[c]) for c in range(size)], Ft[r])) for r in range(size)]
        runs.append(X)
    return runs


def _scalar_recurrence(A: ExprMatrix, F: Sequence[Expr], c: int, n: Symbol) -> Optional[tuple[list[Expr], Expr]]:
    """``([p_0, ..., p_K], rhs)`` with ``sum p_i(n) x_c(n + i) = rhs(n)``
    for the component ``c`` of the solutions of ``X(n + 1) = A(n) X(n) +
    F(n)``: the cyclic vector ``e_c`` (see the module docstring), the
    coefficients polynomials in ``n``."""
    size = A.rows
    rows: list[list[Expr]] = [[ONE if i == c else ZERO for i in range(size)]]
    extra: list[Expr] = [ZERO]
    weights: Optional[list[Expr]] = None
    while weights is None:
        t = len(rows) - 1
        if t > 0:
            basis = ExprMatrix(size, t, [rows[i][r] for r in range(size) for i in range(t)])
            found = linear_solve(basis, ExprMatrix.column(rows[t]))
            if found is not None:
                weights = [found.particular[i, 0] for i in range(t)]
                break
        if t == size:
            return None
        ahead = [_shifted(e, n, 1) for e in rows[t]]
        rows.append([_normal(add(*[mul(ahead[i], A[i, col]) for i in range(size)])) for col in range(size)])
        extra.append(expand(add(*[mul(ahead[i], F[i]) for i in range(size)], _shifted(extra[t], n, 1))))
    order = len(rows) - 1
    coefficients: list[Expr] = [mul(Integer(-1), w) for w in weights] + [ONE]
    right = add(extra[order], *[mul(Integer(-1), w, e) for w, e in zip(weights, extra)])
    common = denom(together(add(*[mul(p, Dummy('p%d' % i)) for i, p in enumerate(coefficients)])))
    return [_normal(mul(p, common)) for p in coefficients], expand(mul(right, common))


def _blocks(A: ExprMatrix, state: Sequence[Key], dynamic: Sequence[int]) -> list[list[int]]:
    """The functions ``dynamic`` grouped by the strongly connected
    components of the graph of ``X(n + 1) = A(n) X(n) + F(n)`` (``j``
    depends on ``i`` when a row of ``j`` has an entry in a column of
    ``i``), the blocks ordered so that each depends on earlier ones only:
    the block triangular form of the system."""
    depends: dict[int, set[int]] = {j: set() for j in dynamic}
    for p, (j, _) in enumerate(state):
        for q, (i, _) in enumerate(state):
            if i != j and A[p, q] != ZERO:
                depends[j].add(i)
    reach: dict[int, set[int]] = {j: set(depends[j]) for j in dynamic}
    changed = True
    while changed:
        changed = False
        for j in dynamic:
            wider = set(reach[j]).union(*[reach[i] for i in reach[j]])
            if wider != reach[j]:
                reach[j] = wider
                changed = True
    blocks: list[list[int]] = []
    solved: set[int] = set()
    while len(solved) < len(dynamic):
        for j in dynamic:
            if j in solved:
                continue
            block = [i for i in dynamic if i == j or (i in reach[j] and j in reach[i])]
            if all(d in solved or d in block for i in block for d in depends[i]):
                blocks.append(block)
                solved.update(block)
                break
    return blocks


def _component(A: ExprMatrix, F: Sequence[Expr], c: int, position: int, whole: ExprMatrix, forcing: Sequence[Expr],
               X0: Sequence[Expr], n: Symbol, z: AppliedUndef) -> Optional[Expr]:
    """The closed form of the coordinate ``c`` of ``X(n + 1) = A(n) X(n) +
    F(n)`` (a subsystem of ``X(n + 1) = whole(n) X(n) + forcing(n)``, of
    which it is the coordinate ``position``, the initial state ``X0``):
    the scalar recurrence of the cyclic vector solved by ``rsolve_linear``
    from the values of the whole system, ``None`` when it fails."""
    scalar = _scalar_recurrence(A, F, c, n)
    if scalar is None:
        return None
    coefficients, right = scalar
    order = len(coefficients) - 1
    lead_zeros = _integer_zeros(coefficients[-1], n)
    if lead_zeros is None:
        return None
    count = order + (max(lead_zeros) + 1 if lead_zeros else 0)
    run = _run(whole, forcing, X0, n, count)
    operator = add(*[mul(p, _applied(z, add(n, Integer(i)))) for i, p in enumerate(coefficients) if p != ZERO])
    start: dict[AppliedUndef, Union[Expr, int]] = {_applied(z, Integer(m)): run[m][position] for m in range(count)}
    scalar_equation = add(operator, mul(Integer(-1), right))
    found = attempt(lambda: rsolve_linear(scalar_equation, z, start), settings.timeout, native=True)
    if found is None and order == 1 and right.has(Sum) and count == 1:
        found = _first_order(coefficients[0], coefficients[1], right, start[_applied(z, ZERO)], n, z)
    return found


def _first_order(p0: Expr, p1: Expr, right: Expr, initial: Union[Expr, int], n: Symbol, z: AppliedUndef) -> Optional[Expr]:
    """The solution of ``p1(n) x(n + 1) + p0(n) x(n) = right(n)``, ``x(0) =
    initial``, as ``H(n) (x(0) - Sum(right(i)/(p0(i) H(i)), (i, 0, n -
    1)))`` with ``H(n + 1) = -p0(n)/p1(n) H(n)``, ``H(0) = 1``: for a
    right-hand side with sums (a component of an earlier block), which
    ``rsolve_linear`` does not take; ``None`` when ``p0`` or ``p1`` vanish
    at an index ``n >= 0``."""
    for p in (p0, p1):
        zeros = _integer_zeros(p, n)
        if zeros is None or zeros:
            return None
    homogeneous = add(mul(p1, _applied(z, add(n, ONE))), mul(p0, z))
    start: dict[AppliedUndef, Union[Expr, int]] = {_applied(z, ZERO): ONE}
    H = attempt(lambda: rsolve_linear(homogeneous, z, start), settings.timeout, native=True)
    if H is None:
        return None
    taken = right.free_symbols | H.free_symbols
    i = next(Symbol(name) for name in ('i', 'j', 'l', 'm', '_i') if Symbol(name) not in taken)
    # p1(i) H(i + 1) = -p0(i) H(i): cancel then sees the factor H(i) of
    # the components of the earlier blocks
    inverse_term = power(mul(Integer(-1), p0.xreplace({n: i}), H.xreplace({n: i})), Integer(-1))
    # the terms grouped by their factors free of i (the sums of earlier
    # blocks, the constants), each coefficient cancelled
    sums = sorted(right.atoms(Sum), key=str)
    hidden: dict[Basic, Basic] = {e: Dummy('s') for e in sums}
    shown: dict[Basic, Basic] = {d: e.xreplace({n: i}) for e, d in hidden.items()}
    numerator = expand(to_expr(right.xreplace(hidden)).xreplace({n: i}))
    groups: dict[Expr, list[Expr]] = {}
    for t in (list(numerator.args) if isinstance(numerator, Add) else [numerator]):
        factors = list(t.args) if isinstance(t, Mul) else [t]
        key = mul(*[f for f in factors if i not in f.free_symbols and not f.is_Number])
        rest = mul(*[f for f in factors if i in f.free_symbols or f.is_Number])
        groups.setdefault(key, []).append(rest)
    term = to_expr(add(*[mul(key, _normal(mul(add(*rest), inverse_term))) for key, rest in groups.items()]).xreplace(shown))
    return mul(H, add(to_expr(initial), Sum(term, (i, ZERO, add(n, Integer(-1))))))


def _solve_generic(equations: list[_Equation], functions: Sequence[AppliedUndef], n: Symbol,
                   values: dict[tuple[int, int], Expr]) -> Optional[_Generic]:
    """The generic solution of the parsed system with the initial values
    ``{(j, m): y_j(m)}``; ``ValueError`` when they are inconsistent."""
    k = len(functions)
    top = [max([s for e in equations for (j, s) in e.coefficients if j == i] + [-1]) for i in range(k)]
    if min(top) < 0:
        return None
    candidates: list[Expr] = []
    # the coefficients must be defined at every n >= 0
    for e in equations:
        for c in e.coefficients.values():
            zeros = _integer_zeros(denom(together(c)), n)
            if zeros is None or zeros:
                return None
    shuffled = _shuffle(equations, top, n)
    if shuffled is None:
        return None
    current, constraints, pivots = shuffled
    candidates.extend(pivots)
    state: list[Key] = [(j, s) for j in range(k) for s in range(top[j])]
    size = len(state)
    lead = ExprMatrix.from_rows([[e.coefficient((j, top[j])) for j in range(k)] for e in current])
    determinant = det(lead)
    zeros = _integer_zeros(determinant, n)
    if zeros is None or zeros:
        # the highest shifts are not determined at some index
        return None
    candidates.extend(_parameter_factors(determinant, n))
    inverted = inverse(lead)
    # the highest shifts: T(n) = P(n) X(n) + g(n)
    P: list[list[Expr]] = []
    g: list[Expr] = []
    for j in range(k):
        P.append([_normal(add(*[mul(Integer(-1), inverted[j, e], current[e].coefficient(key)) for e in range(k)]))
                  for key in state])
        g.append(expand(add(*[mul(inverted[j, e], current[e].rhs) for e in range(k)])))
    rows_A: list[list[Expr]] = []
    F: list[Expr] = []
    for j, s in state:
        if s + 1 < top[j]:
            following = state.index((j, s + 1))
            rows_A.append([ONE if c == following else ZERO for c in range(size)])
            F.append(ZERO)
        else:
            rows_A.append(P[j])
            F.append(g[j])
    A = ExprMatrix(size, size, [e for row in rows_A for e in row]) if size else ExprMatrix(0, 0, [])
    # the initial state: X(0) = u, constrained
    u: list[Dummy] = [Dummy('u%d' % i) for i in range(size)]
    last = max([m for (_, m) in values] + [0])
    runs = _run(A, F, u, n, last + 2) if size else [[] for _ in range(last + 2)]

    def value_of(j: int, m: int) -> Expr:
        if top[j] == 0:
            return expand(add(*[mul(_value(P[j][c], n, m), runs[m][c]) for c in range(size)], _value(g[j], n, m)))
        if m < top[j]:
            return u[state.index((j, m))]
        return runs[m - top[j] + 1][state.index((j, top[j] - 1))]

    equations_u: list[list[Expr]] = []
    right_u: list[Expr] = []
    for constraint in constraints:
        equations_u.append([constraint.coefficient(key) for key in state])
        right_u.append(constraint.rhs)
    for (j, m), v in sorted(values.items()):
        if m < 0:
            raise ValueError('an initial value at a negative index: %s' % (_applied(functions[j], Integer(m)),))
        affine = value_of(j, m)
        zeros_u: dict[Basic, Basic] = {x: ZERO for x in u}
        constant = to_expr(affine.xreplace(zeros_u))
        equations_u.append([_normal(diff(affine, x)) for x in u])
        right_u.append(expand(add(v, mul(Integer(-1), constant))))
    # the free values by their position in the state
    constants: list[tuple[int, Dummy]] = []
    X0: list[Expr] = list(u)
    if equations_u and size:
        # the last coordinates are eliminated first: the first values stay free
        reversed_rows = [list(reversed(row)) for row in equations_u]
        C = ExprMatrix.from_rows(reversed_rows)
        solved = linear_solve(C, ExprMatrix.column(right_u))
        if solved is None:
            raise ValueError('the initial values are inconsistent with the system')
        found_pivots = elimination_pivots(C)
        for p in found_pivots or []:
            candidates.extend(_parameter_factors(p, n))
        _, pivot_columns = rref(C)
        free_columns = [c for c in range(size) if c not in pivot_columns]
        if len(free_columns) != len(solved.nullspace):
            return None
        combination: list[Expr] = [solved.particular[size - 1 - i, 0] for i in range(size)]
        for column, vector in zip(free_columns, solved.nullspace):
            d = Dummy('c%d' % (size - 1 - column))
            constants.append((size - 1 - column, d))
            combination = [add(x, mul(d, vector[size - 1 - i, 0])) for i, x in enumerate(combination)]
        X0 = [_normal(x) for x in combination]
    elif equations_u:
        if any(not _vanishes(r) for r in right_u):
            raise ValueError('the initial values are inconsistent with the system')
    else:
        constants = [(i, d) for i, d in enumerate(u)]
    components: dict[AppliedUndef, Expr] = {}
    z = _fresh('_x', n)
    dynamic = [j for j in range(k) if top[j]]
    for block in _blocks(A, state, dynamic):
        for j in block:
            position = state.index((j, 0))
            component: Optional[Expr] = None
            if len(block) < len(dynamic):
                # the earlier blocks are known: a smaller recurrence
                inside = [row for row, (i, _) in enumerate(state) if i in block]
                known: list[Expr] = []
                for row in inside:
                    terms = [F[row]] + [mul(A[row, col], _shifted(components[functions[i]], n, t))
                                        for col, (i, t) in enumerate(state) if i not in block and A[row, col] != ZERO]
                    known.append(add(*terms))
                sub = ExprMatrix(len(inside), len(inside), [A[row, col] for row in inside for col in inside])
                component = _component(sub, known, inside.index(position), position, A, F, X0, n, z)
            if component is None:
                component = _component(A, F, position, position, A, F, X0, n, z)
            if component is None:
                return None
            components[functions[j]] = component
    for j in range(k):
        if top[j]:
            continue
        value = g[j]
        for position, (i, s) in enumerate(state):
            if P[j][position] != ZERO:
                value = add(value, mul(P[j][position], _shifted(components[functions[i]], n, s)))
        components[functions[j]] = value
    ordered = {f: components[f] for f in functions}
    return _Generic(ordered, candidates, constants)


def _checked(problems: Sequence[Expr], functions: Sequence[AppliedUndef], n: Symbol,
             solution: Mapping[AppliedUndef, Expr], values: Mapping[tuple[int, int], Expr], last: int) -> bool:
    """Whether the generic branches of the ``solution`` (the cases of the
    index decided at each index) satisfy the equations at ``n = 0, ...,
    last`` and have the initial ``values``."""
    heads = [f.func for f in functions]
    known: dict[tuple[int, int], Expr] = {}

    def at(j: int, m: int) -> Optional[Expr]:
        if (j, m) not in known:
            branch = _generic(to_expr(solution[functions[j]].subs(n, Integer(m))))
            if branch is None:
                return None
            known[(j, m)] = _evaluated(branch)
        return known[(j, m)]

    for problem in problems:
        applications = [t for t in problem.atoms(AppliedUndef) if isinstance(t, AppliedUndef) and t.func in heads]
        shifts = []
        for t in applications:
            offset = expand(add(to_expr(t.args[0]), mul(Integer(-1), n)))
            shifts.append(offset.p if isinstance(offset, Integer) else 0)
        least = min(shifts + [0])
        for m in range(-least, last - least + 1):
            rule: dict[Basic, Basic] = {}
            for t in applications:
                point = to_expr(t.args[0].subs(n, Integer(m)))
                if not isinstance(point, Integer):
                    return False
                value = at(heads.index(t.func), point.p)
                if value is None:
                    return False
                rule[t] = value
            evaluated = _evaluated(to_expr(to_expr(problem.xreplace(rule)).subs(n, Integer(m))))
            if not _vanishes(evaluated):
                return False
    for (j, m), v in values.items():
        value = at(j, m)
        if value is None or not _vanishes(add(value, mul(Integer(-1), v))):
            return False
    return True


def _solve_system(problems: list[Expr], functions: Sequence[AppliedUndef], n: Symbol,
                  values: dict[tuple[int, int], Expr]) -> Optional[dict[AppliedUndef, Expr]]:
    """The solution of the system with its cases at the values of the
    parameters at which its structure changes (see the module
    docstring), the free value of the coordinate ``i`` of the state named
    ``C_i``."""
    parsed: list[_Equation] = []
    for problem in problems:
        equation = _parse_equation(problem, functions, n)
        if equation is None:
            return None
        parsed.append(equation)
    generic = _solve_generic(parsed, functions, n, values)
    if generic is None:
        return None
    renaming: dict[Basic, Basic] = {}
    for i, d in generic.constants:
        renaming[d] = Symbol('C%d' % i)
    components = {f: to_expr(e.xreplace(renaming)) for f, e in generic.components.items()}
    last = max([m for (_, m) in values] + [0]) + _CHECKED
    if not _checked(problems, functions, n, components, values, last):
        return None
    parameters = sorted({s for e in problems + list(values.values()) for s in e.free_symbols
                         if isinstance(s, Symbol) and not isinstance(s, Dummy) and s != n}, key=lambda s: s.name)
    candidates = [c for c in generic.candidates if set(parameters) & c.free_symbols]
    if not parameters or not candidates:
        return {f: _tidy_cases(e, n) for f, e in components.items()}
    points: list[Point] = []
    for c in candidates:
        for point in special_points(power(c, -1), parameters):
            if point not in points:
                points.append(point)
    # (the complex points of settings.complex_special_values: after the real ones, within the limit, and one whose
    # system is not solved is left out rather than losing the solution)
    complex_points = [point for point in points if complex_point(point)]
    points = [point for point in points if point not in complex_points]
    if len(points) > _MAX_STRUCTURAL_POINTS:
        return None
    points += complex_points[:_MAX_STRUCTURAL_POINTS - len(points)]
    cases: dict[AppliedUndef, list[tuple[Expr, Boolean]]] = {f: [] for f in functions}
    for point in points:
        if any(undefined_at(p, point) for p in problems) or any(undefined_at(v, point) for v in values.values()):
            continue
        rule: dict[Basic, Basic] = {p: v for p, v in point.items()}
        at_point = _solve_system([to_expr(p.xreplace(rule)) for p in problems], functions, n,
                                 {key: to_expr(v.xreplace(rule)) for key, v in values.items()})
        if at_point is None:
            if point in complex_points:
                continue
            return None
        condition = point_condition(point)
        for f in functions:
            value = at_point[f]
            if isinstance(value, Piecewise):
                for pair in value.args:
                    cases[f].append((pair.expr, condition if pair.cond == true else and_(condition, pair.cond)))
            else:
                cases[f].append((value, condition))
    if not any(cases.values()):
        return {f: _tidy_cases(e, n) for f, e in components.items()}
    result: dict[AppliedUndef, Expr] = {}
    for f in functions:
        tail = components[f]
        pairs = list(cases[f]) + ([(pair.expr, pair.cond) for pair in tail.args] if isinstance(tail, Piecewise)
                                  else [(tail, true)])
        result[f] = _tidy_cases(Piecewise(*pairs), n)
    return result


def rsolve_linear_system(equations: Sequence[Equation], functions: Sequence[AppliedUndef],
                         init: Optional[SystemInit] = None) -> Optional[dict[AppliedUndef, Expr]]:
    """The solution of a system of linear recurrences with coefficients
    rational in the index ``n`` (as many equations as functions): a
    dictionary ``{y_j(n): solution}``, with the free values ``C0, C1,
    ...`` (the values ``y_j(0), ..., y_j(t_j - 1)`` below the highest
    shift ``t_j`` of each function, in the order of the functions, which
    no constraint of the system and no initial value determines); cases
    for the values of the parameters at which the structure of the system
    changes. ``init`` gives values ``{y_j(m): v}`` at any indices ``m >=
    0``. ``None`` when the system is not of this form, a function is free,
    or a component is not solved (see the module docstring);
    ``ValueError`` when the initial values are inconsistent.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.recurrence_systems import rsolve_linear_system
    >>> n = Symbol('n')
    >>> x, y = Function('x'), Function('y')

    Coefficients depending on ``n``:

    >>> s = rsolve_linear_system([Eq(x(n + 1), (n + 1)*x(n) + y(n)), Eq(y(n + 1), (n + 1)*y(n))], [x(n), y(n)],
    ...                          {x(0): 0, y(0): 1})
    >>> s[x(n)], s[y(n)]
    (factorial(n)*harmonic(n), factorial(n))

    A singular leading matrix: ``x(n + 1) + y(n + 1)`` is given twice, so
    that ``y(n) = 2*x(n)`` at every ``n`` (``y(0)`` is not free):

    >>> s = rsolve_linear_system([Eq(x(n + 1) + y(n + 1), x(n)), Eq(2*x(n + 1) + 2*y(n + 1), y(n))], [x(n), y(n)])
    >>> s[x(n)], s[y(n)]
    (3**(1 - n)*C0/3, 2*C0/3**n)

    A parameter which makes the leading matrix singular at ``a = 0``:

    >>> a = Symbol('a')
    >>> rsolve_linear_system([Eq(a*x(n + 1), x(n) + y(n)), Eq(y(n + 1), y(n))], [x(n), y(n)], {y(0): 1})[x(n)]
    Piecewise((-1, Eq(a, 0)), (n + C0, Eq(a, 1)), ((a*C0 - C0 - 1)*(1/a)**n/(a - 1) + 1/(a - 1), True))
    """
    if len(equations) != len(functions) or not functions:
        return None
    n = _index(functions[0])
    if any(_index(f) != n for f in functions):
        raise ValueError('the functions must have the same index')
    heads = [f.func for f in functions]
    values: dict[tuple[int, int], Expr] = {}
    for key, v in (init or {}).items():
        point = key.args[0] if isinstance(key, AppliedUndef) and len(key.args) == 1 else None
        if not isinstance(key, AppliedUndef) or key.func not in heads or not isinstance(point, Integer):
            raise ValueError('%s is not a value of a function of the system at an integer' % (key,))
        value = to_expr(v)
        if value.has(n):
            raise ValueError('the initial value of %s depends on %s: %s' % (key, n, value))
        values[(heads.index(key.func), point.p)] = value
    problems = [_difference(e) for e in equations]
    return _solve_system(problems, functions, n, values)


# ---------------------------------------------------------------------------
# recurrences in two indices

#: the terms of a recurrence in two indices: ``{(i, j): c_ij}``
Terms = dict[tuple[int, int], Expr]
#: the size of the square of indices on which a solution is checked
_BOX: Final[int] = 7


class _Sequence:
    """A boundary sequence: a closed form in ``index`` and the values at
    finitely many indices which differ from it."""

    __slots__ = ('smooth', 'index', 'exceptions')

    def __init__(self, smooth: Expr, index: Symbol, exceptions: dict[int, Expr]) -> None:
        self.smooth: Final[Expr] = smooth
        self.index: Final[Symbol] = index
        self.exceptions: Final[dict[int, Expr]] = exceptions

    def at(self, m: int) -> Expr:
        if m in self.exceptions:
            return self.exceptions[m]
        return _evaluated(to_expr(self.smooth.subs(self.index, Integer(m))))

    def renamed(self, index: Symbol) -> _Sequence:
        return _Sequence(to_expr(self.smooth.xreplace({self.index: index})), index, dict(self.exceptions))


def _delta_point(factor: Expr, index: Symbol) -> Optional[int]:
    """``m`` for ``KroneckerDelta(index, m)`` (either order)."""
    if not isinstance(factor, KroneckerDeltaNode):
        return None
    i, j = factor.args
    difference = expand(add(to_expr(i), mul(Integer(-1), to_expr(j))))
    for sign in (1, -1):
        rest = expand(add(mul(Integer(sign), difference), mul(Integer(-1), index)))
        if isinstance(rest, Integer):
            return -rest.p
    return None


def _boundary_sequence(expr: Expr, index: Symbol) -> Optional[_Sequence]:
    """The sequence of a boundary value: a closed form with ``Piecewise``
    cases ``Eq(index, m)`` and ``KroneckerDelta(index, m)`` terms."""
    exceptions: dict[int, Expr] = {}
    smooth = expr
    if isinstance(expr, Piecewise):
        smooth_found: Optional[Expr] = None
        for pair in expr.args:
            if pair.cond == true:
                smooth_found = pair.expr
                break
            m = _index_case(pair.cond, index)
            if m is None:
                return None
            if m >= 0 and m not in exceptions:
                exceptions[m] = pair.expr
        if smooth_found is None:
            return None
        smooth = smooth_found
    if smooth.has(KroneckerDeltaNode):
        extra: dict[int, Expr] = {}
        rest: list[Expr] = []
        for term in Add.make_args(expand(smooth)):
            deltas = [f for f in Mul.make_args(term) if isinstance(f, KroneckerDeltaNode)]
            if not deltas:
                rest.append(term)
                continue
            m = _delta_point(deltas[0], index) if len(deltas) == 1 else None
            if m is None:
                return None
            if m < 0:
                continue
            unit: dict[Basic, Basic] = {deltas[0]: ONE}
            value = to_expr(to_expr(term.xreplace(unit)).subs(index, Integer(m)))
            extra[m] = add(extra.get(m, ZERO), value)
        smooth = add(*rest)
        base = _Sequence(smooth, index, {})
        for m, v in extra.items():
            if m not in exceptions:
                exceptions[m] = add(base.at(m), v)
    if smooth.has(Piecewise, KroneckerDeltaNode):
        return None
    return _Sequence(smooth, index, exceptions)


def _split_powers(term: Expr) -> list[Expr]:
    """The factors of a product, a power whose exponent is a sum split
    into powers of the terms."""
    factors: list[Expr] = []
    for f in Mul.make_args(term):
        if isinstance(f, Pow) and isinstance(f.exp, Add):
            factors.extend(power(f.base, e) for e in Add.make_args(f.exp))
        else:
            factors.append(f)
    return factors


def _quasi_polynomial_gf(expr: Expr, index: Symbol, y: Symbol) -> Optional[Expr]:
    """``sum(expr*y**index, (index, 0, oo))`` for a sum of terms ``c *
    index**d * beta**index`` (rational ``beta``), a rational function of
    ``y``; ``None`` for another expression."""
    total: Expr = ZERO
    for term in Add.make_args(expand(expr)):
        degree = 0
        ratio: Expr = ONE
        constant: Expr = ONE
        for f in _split_powers(term):
            if not f.has(index):
                constant = mul(constant, f)
            elif f == index:
                degree += 1
            elif isinstance(f, Pow) and f.base == index and isinstance(f.exp, Integer) and f.exp.p > 0:
                degree += f.exp.p
            elif isinstance(f, Pow) and not f.base.has(index):
                exponent = expand(f.exp)
                slope = _normal(diff(exponent, index))
                offset = _normal(to_expr(exponent.subs(index, ZERO)))
                if not isinstance(slope, Integer) or _normal(add(exponent, mul(Integer(-1), slope, index),
                                                              mul(Integer(-1), offset))) != ZERO:
                    return None
                ratio = mul(ratio, power(f.base, slope))
                constant = mul(constant, power(f.base, offset))
            else:
                return None
        if ratio.free_symbols or constant.has(index):
            return None
        gf = power(add(ONE, mul(Integer(-1), ratio, y)), -1)
        for _ in range(degree):
            gf = cancel(mul(y, diff(gf, y)))
        total = add(total, mul(constant, gf))
    return cancel(together(total))


def _sequence_gf(sequence: _Sequence, y: Symbol) -> Optional[Expr]:
    smooth = _quasi_polynomial_gf(sequence.smooth, sequence.index, y)
    if smooth is None:
        return None
    corrections = [mul(add(v, mul(Integer(-1), _Sequence(sequence.smooth, sequence.index, {}).at(m))),
                       power(y, Integer(m))) for m, v in sequence.exceptions.items()]
    return cancel(together(add(smooth, *corrections)))


def _separated(f: Expr, n: Symbol, k: Symbol) -> Optional[list[tuple[Expr, Expr]]]:
    """``f(n, k)`` as a sum of products ``g(n)*h(k)``."""
    if f == ZERO:
        return []
    pairs: list[tuple[Expr, Expr]] = []
    for term in Add.make_args(expand(f)):
        g: Expr = ONE
        h: Expr = ONE
        for factor in _split_powers(term):
            if factor.has(n) and factor.has(k):
                return None
            if factor.has(k):
                h = mul(h, factor)
            else:
                g = mul(g, factor)
        pairs.append((g, h))
    return pairs


class _Factored:
    """A term ``outer * constant * y**shift * polynomial(y) * prod (1 -
    beta*y)**exponent`` of a generating function in ``y``."""

    __slots__ = ('outer', 'constant', 'shift', 'polynomial', 'factors')

    def __init__(self) -> None:
        self.outer: Expr = ONE
        self.constant: Expr = ONE
        self.shift: Expr = ZERO
        self.polynomial: Expr = ONE
        self.factors: dict[Expr, Expr] = {}

    def add_factor(self, beta: Expr, exponent: Expr) -> None:
        self.factors[beta] = expand(add(self.factors.get(beta, ZERO), exponent))


def _linear_factors(p: Expr, y: Symbol, exponent: Expr, into: _Factored, numerator: bool) -> bool:
    """Puts the polynomial ``p(y)**exponent`` into ``into``: its linear
    factors ``a*y + b`` as ``b**e * (1 - beta*y)**e`` (``y**e`` for ``b =
    0``); a numerator with a constant nonnegative exponent is kept as a
    polynomial. ``False`` when a factor is not linear."""
    if numerator and isinstance(exponent, Integer) and exponent.p >= 0:
        into.polynomial = expand(mul(into.polynomial, power(p, exponent)))
        return True
    try:
        content, factors = factor_list(p, y)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return False
    into.constant = mul(into.constant, power(content, exponent))
    for f, multiplicity in factors:
        try:
            poly = Poly(f, y)
        except BasePolynomialError:
            return False
        if poly.degree() != 1:
            return False
        a1, b0 = poly.all_coeffs()
        e = expand(mul(multiplicity, exponent))
        if b0 == ZERO:
            into.constant = mul(into.constant, power(a1, e))
            into.shift = expand(add(into.shift, e))
        else:
            into.constant = mul(into.constant, power(b0, e))
            into.add_factor(cancel(mul(Integer(-1), a1, power(b0, -1))), e)
    return True


def _factored_term(term: Expr, y: Symbol, n: Symbol) -> Optional[_Factored]:
    """The factored form of a term ``c(y) * n**d * rho(y)**(e*n + f)`` of
    a generating function; ``None`` for another term."""
    result = _Factored()
    rational: Expr = ONE
    for factor in Mul.make_args(term):
        if not factor.has(y):
            result.outer = mul(result.outer, factor)
        elif isinstance(factor, Pow) and factor.exp.has(n):
            exponent = expand(factor.exp)
            slope = diff(exponent, n)
            if not isinstance(slope, Integer) or diff(slope, n) != ZERO:
                return None
            offset = expand(to_expr(exponent.subs(n, ZERO)))
            if not isinstance(offset, Integer) or factor.base.has(n):
                return None
            base = cancel(together(factor.base))
            if not base.is_rational_function(y) or base.free_symbols - {y}:
                return None
            for part, sign in ((numer(base), 1), (denom(base), -1)):
                if part.has(y):
                    if not _linear_factors(part, y, mul(Integer(sign), exponent), result, False):
                        return None
                else:
                    result.constant = mul(result.constant, power(part, mul(Integer(sign), exponent)))
        elif factor.has(n):
            return None
        else:
            rational = mul(rational, factor)
    rational = cancel(together(rational))
    if not rational.is_rational_function(y) or rational.free_symbols - {y}:
        return None
    top, bottom = numer(rational), denom(rational)
    if not _linear_factors(top, y, ONE, result, True):
        return None
    if bottom.has(y):
        if not _linear_factors(bottom, y, Integer(-1), result, False):
            return None
    else:
        result.constant = mul(result.constant, power(bottom, -1))
    result.factors = {beta: e for beta, e in result.factors.items() if e != ZERO}
    return result


def _factor_coefficient(beta: Expr, exponent: Expr, i: Expr, n: Symbol, nonnegative: bool) -> Expr:
    """``[y**i] (1 - beta*y)**exponent`` for an exponent ``e*n + f``: the
    generalised binomial coefficient, zero for a negative ``i``, written
    ``binomial(m + i - 1, i) * beta**i`` for ``exponent = -m`` negative at
    every ``n >= 0``; for a constant ``-m`` and an index ``i`` known to be
    nonnegative (``nonnegative``), the polynomial ``binomial(i + m - 1, m
    - 1) * beta**i``."""
    slope = diff(exponent, n)
    offset = to_expr(exponent.subs(n, ZERO))
    if isinstance(slope, Integer) and isinstance(offset, Integer) and slope.p <= 0 and offset.p <= -1:
        m = mul(Integer(-1), exponent)
        if nonnegative and slope.p == 0:
            return mul(binomial(add(i, Integer(-offset.p - 1)), Integer(-offset.p - 1)), power(beta, i))
        return mul(binomial(add(m, i, Integer(-1)), i), power(beta, i))
    return mul(binomial(exponent, i), power(mul(Integer(-1), beta), i))


def _product_coefficient(factors: list[tuple[Expr, Expr]], m: Expr, n: Symbol, k: Symbol, depth: int,
                         nonnegative: bool) -> Expr:
    """``[y**m] prod (1 - beta*y)**exponent``: nested finite sums. The
    outermost factor of a sum whose upper limit ``m`` may be negative has
    the generalised binomial coefficient, zero at the negative indices, so
    that the sum (from 0 to ``m < 0`` in Karr's convention) is zero; the
    indices of the inner factors are then nonnegative wherever the outer
    one is nonzero."""
    if not factors:
        rest = expand(add(m, mul(Integer(-1), k)))
        if isinstance(rest, Integer):
            # m = k + c: 1 at k = -c only (k >= 0)
            return ZERO if rest.p > 0 else KroneckerDelta(k, Integer(-rest.p))
        return KroneckerDelta(m, ZERO)
    (beta, exponent), others = factors[0], factors[1:]
    if not others:
        return _factor_coefficient(beta, exponent, m, n, nonnegative)
    j = Symbol('j%d' % depth if depth else 'j')
    inner = _product_coefficient(others, add(m, mul(Integer(-1), j)), n, k, depth + 1, True)
    return Sum(mul(_factor_coefficient(beta, exponent, j, n, nonnegative), inner), (j, ZERO, m))


def _coefficient(gf: Expr, y: Symbol, n: Symbol, k: Symbol) -> Optional[Expr]:
    """``[y**k] gf``, ``k >= 0``, for a generating function ``gf`` in
    ``y`` whose terms are of the form of :func:`_factored_term`."""
    if isinstance(gf, Piecewise):
        pairs: list[tuple[Expr, Boolean]] = []
        for pair in gf.args:
            value = _coefficient(pair.expr, y, n, k)
            if value is None:
                return None
            pairs.append((value, pair.cond))
        return Piecewise(*pairs)
    if gf.has(Sum, Product):
        return None
    total: list[Expr] = []
    for term in Add.make_args(expand(gf)):
        factored = _factored_term(term, y, n)
        if factored is None:
            return None
        factors = sorted(factored.factors.items(), key=lambda item: (-int(item[1].has(n)), str(item[0])))
        poly = Poly(factored.polynomial, y)
        for (d,), c in poly.terms():
            # m = k - shift - d >= 0 for every k, n >= 0 when the shift
            # (e*n + f) plus d is never positive
            lowest = add(factored.shift, Integer(d))
            slope, offset = diff(lowest, n), to_expr(lowest.subs(n, ZERO))
            nonnegative = isinstance(slope, Integer) and isinstance(offset, Integer) and slope.p <= 0 and offset.p <= 0
            shift = expand(add(k, mul(Integer(-1), lowest)))
            total.append(mul(factored.outer, factored.constant, c,
                             _product_coefficient(factors, shift, n, k, 0, nonnegative)))
    return add(*total)


def _strip_cases(expr: Expr, y: Symbol) -> Expr:
    """``expr`` without the branches whose conditions are on ``y`` (the
    special values of the formal variable)."""
    if not isinstance(expr, Piecewise):
        return expr
    pairs = [(_strip_cases(pair.expr, y), pair.cond) for pair in expr.args if not pair.cond.has(y)]
    if len(pairs) == 1 and pairs[0][1] == true:
        return pairs[0][0]
    return Piecewise(*pairs)


def _quarter_plane(terms: Terms, f: Expr, n: Symbol, k: Symbol, rows: dict[int, _Sequence],
                   columns: dict[int, _Sequence]) -> Optional[Expr]:
    """``a(n, k)`` by the generating functions of the rows (see the module
    docstring); ``None`` when a step fails. The exceptions of the
    columns make the right-hand side of the recurrence of the rows differ
    at finitely many ``n``: the rows up to the last of them are computed
    by the recurrence, a case ``Eq(n, m)`` each, and the closed form holds
    after."""
    r = max(i for i, _ in terms)
    s = max(j for _, j in terms)
    y = Dummy('y')
    p = [add(*[mul(c, power(y, Integer(s - j))) for (i0, j), c in terms.items() if i0 == i]) for i in range(r + 1)]
    separated = _separated(f, n, k)
    if separated is None:
        return None
    right: list[Expr] = []
    for g, h in separated:
        gf = _quasi_polynomial_gf(h, k, y)
        if gf is None:
            return None
        right.append(mul(g, gf, power(y, Integer(s))))
    impulses: dict[int, Expr] = {}
    for (i, j), c in terms.items():
        for l in range(j):
            column = columns[l]
            smooth = to_expr(column.smooth.xreplace({column.index: n}))
            right.append(mul(c, power(y, Integer(s - j + l)), _shifted(smooth, n, i)))
            for m, v in column.exceptions.items():
                difference = add(v, mul(Integer(-1), _Sequence(column.smooth, column.index, {}).at(m)))
                if m - i >= 0 and not _vanishes(difference):
                    jump = mul(c, power(y, Integer(s - j + l)), difference)
                    impulses[m - i] = add(impulses.get(m - i, ZERO), jump)
    rhs = expand(add(*right))
    first = max(impulses) + 1 if impulses else 0
    explicit: list[Expr] = []
    for i in range(r):
        gf = _sequence_gf(rows[i], y)
        if gf is None:
            return None
        explicit.append(gf)
    lead = p[r]
    for m in range(first):
        known = add(_value(rhs, n, m), impulses.get(m, ZERO), *[mul(Integer(-1), p[i], explicit[m + i]) for i in range(r)])
        explicit.append(cancel(together(mul(known, power(lead, -1)))))
    if r == 0:
        later = cancel(together(mul(_shifted(rhs, n, first), power(p[0], -1))))
    else:
        R = _fresh('_R', n)
        start: dict[AppliedUndef, Union[Expr, int]] = {_applied(R, Integer(i)): explicit[first + i] for i in range(r)}
        operator = add(*[mul(pi, _applied(R, add(n, Integer(i)))) for i, pi in enumerate(p) if pi != ZERO])
        rows_equation = add(operator, mul(Integer(-1), _shifted(rhs, n, first)))
        found = attempt(lambda: rsolve_linear(rows_equation, R, start), settings.timeout, native=True)
        if found is None:
            return None
        later = _strip_cases(found, y)
    tail = _coefficient(later, y, n, k)
    if tail is None:
        return None
    if not first:
        return tail
    pairs: list[tuple[Expr, Boolean]] = []
    for m in range(first):
        value = _coefficient(explicit[m], y, n, k)
        if value is None:
            return None
        pairs.append((value, Eq(n, Integer(m))))
    moved = _shifted(tail, n, -first)
    if isinstance(moved, Piecewise):
        pairs.extend((pair.expr, pair.cond) for pair in moved.args)
    else:
        pairs.append((moved, true))
    return Piecewise(*pairs)


def _table(terms: Terms, f: Expr, n: Symbol, k: Symbol, rows: dict[int, _Sequence], columns: dict[int, _Sequence],
           size: int) -> dict[tuple[int, int], Expr]:
    """The values ``a(i, j)``, ``i, j < size``, from the recurrence and
    the boundary."""
    r = max(i for i, _ in terms)
    s = max(j for _, j in terms)
    corner = terms[(r, s)]
    table: dict[tuple[int, int], Expr] = {}
    for i in range(size):
        for j in range(size):
            if i < r:
                table[(i, j)] = rows[i].at(j)
            elif j < s:
                table[(i, j)] = columns[j].at(i)
            else:
                at = {n: Integer(i - r), k: Integer(j - s)}
                rest = add(*[mul(c, table[(i - r + di, j - s + dj)]) for (di, dj), c in terms.items()
                             if (di, dj) != (r, s)])
                table[(i, j)] = _normal(mul(add(_evaluated(to_expr(f.subs(at))), mul(Integer(-1), rest)),
                                            power(corner, -1)))
    return table


def _matches(solution: Expr, table: Mapping[tuple[int, int], Expr], n: Symbol, k: Symbol) -> bool:
    for (i, j), v in table.items():
        at = _evaluated(to_expr(solution.subs({n: Integer(i), k: Integer(j)})))
        if not _vanishes(add(at, mul(Integer(-1), v))):
            return False
    return True


def _two_index(a: AppliedUndef) -> tuple[Symbol, Symbol]:
    if len(a.args) != 2 or not all(isinstance(s, Symbol) for s in a.args) or a.args[0] == a.args[1]:
        raise ValueError("%s is not a function of two distinct symbols" % (a,))
    n, k = a.args
    if not isinstance(n, Symbol) or not isinstance(k, Symbol):
        raise ValueError("%s is not a function of two distinct symbols" % (a,))
    return n, k


def rsolve_bivariate(equation: Equation, a: AppliedUndef, boundary: Mapping[AppliedUndef, ExprLike]) -> Optional[Expr]:
    """The solution ``a(n, k)``, ``n, k >= 0``, of a linear recurrence
    with constant (rational) coefficients in two indices, ``sum c_ij*a(n +
    i, k + j) = f(n, k)``, whose highest shifts ``(r, s)`` in both indices
    are those of one term; the recurrence holds for ``n, k >= 0`` (a
    negative least shift moves the index up, as in
    :func:`~sympy_extras.solvers.recurr.rsolve_linear`), and the
    ``boundary`` gives the rows ``a(i, k)``, ``i < r``, and the columns
    ``a(n, j)``, ``j < s``, as closed forms (``KroneckerDelta`` or
    ``Piecewise`` cases ``Eq(k, m)`` for finitely many exceptions), or
    single values ``a(i, j)``. The right-hand side ``f`` is a sum of
    products of a closed form in ``n`` and one in ``k``. Bivariate
    generating functions and coefficient extraction (see the module
    docstring): finite sums of binomial coefficients. ``None`` when the
    method does not apply; ``ValueError`` when a boundary value is missing
    or the rows and the columns disagree.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.functions import KroneckerDelta
    >>> from sympy_extras.solvers.recurrence_systems import rsolve_bivariate
    >>> n, k = Symbol('n'), Symbol('k')
    >>> a = Function('a')

    Pascal's triangle:

    >>> rsolve_bivariate(Eq(a(n + 1, k + 1), a(n, k) + a(n, k + 1)), a(n, k), {a(n, 0): 1, a(0, k): KroneckerDelta(k, 0)})
    binomial(n, k)

    The Delannoy numbers:

    >>> D = rsolve_bivariate(Eq(a(n, k), a(n - 1, k) + a(n, k - 1) + a(n - 1, k - 1)), a(n, k), {a(n, 0): 1, a(0, k): 1})
    >>> D
    Sum(binomial(n, j)*binomial(-j + k + n, -j + k), (j, 0, k))
    >>> [D.subs({n: 3, k: m}).doit() for m in range(5)]
    [1, 7, 25, 63, 129]
    """
    n, k = _two_index(a)
    expr = _difference(equation)
    applications: list[tuple[AppliedUndef, tuple[int, int]]] = []
    for t in expr.atoms(AppliedUndef):
        if not isinstance(t, AppliedUndef) or t.func != a.func:
            continue
        if len(t.args) != 2:
            raise ValueError("%s is not a value of %s" % (t, a))
        di = expand(add(to_expr(t.args[0]), mul(Integer(-1), n)))
        dj = expand(add(to_expr(t.args[1]), mul(Integer(-1), k)))
        if not isinstance(di, Integer) or not isinstance(dj, Integer):
            raise ValueError("%s is not a shift of %s by integers" % (t, a))
        applications.append((t, (di.p, dj.p)))
    if not applications:
        raise ValueError("no %s in the equation" % (a,))
    least_i = min(min(i for _, (i, _) in applications), 0)
    least_j = min(min(j for _, (_, j) in applications), 0)
    expr = to_expr(expr.subs({n: add(n, Integer(-least_i)), k: add(k, Integer(-least_j))}))
    dummies: dict[tuple[int, int], Dummy] = {}
    rule: dict[Basic, Basic] = {}
    for t, (i, j) in applications:
        key = (i - least_i, j - least_j)
        if key not in dummies:
            dummies[key] = Dummy('a%d_%d' % key)
        rule[to_expr(t.subs({n: add(n, Integer(-least_i)), k: add(k, Integer(-least_j))}))] = dummies[key]
    replaced = expand(to_expr(expr.xreplace(rule)))
    keys_of: dict[Expr, tuple[int, int]] = {d: key for key, d in dummies.items()}
    terms: Terms = {}
    f: Expr = ZERO
    for term in Add.make_args(replaced):
        coefficient, dependent = term.as_independent(*dummies.values())
        if dependent == ONE:
            f = add(f, mul(Integer(-1), coefficient))
        elif dependent in keys_of:
            key = keys_of[dependent]
            terms[key] = add(terms.get(key, ZERO), coefficient)
        else:
            return None
    terms = {key: _normal(c) for key, c in terms.items() if _normal(c) != ZERO}
    if not terms or any(c.free_symbols for c in terms.values()) or f.free_symbols - {n, k}:
        # coefficients with parameters or a right-hand side with other
        # symbols: not handled (no cases of the parameters)
        return None
    r = max(i for i, _ in terms)
    s = max(j for _, j in terms)
    if (r, s) not in terms:
        return None
    rows: dict[int, _Sequence] = {}
    columns: dict[int, _Sequence] = {}
    points: dict[tuple[int, int], Expr] = {}
    for given, value in boundary.items():
        if not isinstance(given, AppliedUndef) or given.func != a.func or len(given.args) != 2:
            raise ValueError("%s is not a value of %s" % (given, a))
        first, second = given.args
        v = to_expr(value)
        if isinstance(first, Integer) and isinstance(second, Integer):
            points[(first.p, second.p)] = v
        elif isinstance(first, Integer) and isinstance(second, Symbol):
            sequence = _boundary_sequence(to_expr(v.xreplace({second: k})), k)
            if sequence is None:
                return None
            rows[first.p] = sequence
        elif isinstance(second, Integer) and isinstance(first, Symbol):
            sequence = _boundary_sequence(to_expr(v.xreplace({first: n})), n)
            if sequence is None:
                return None
            columns[second.p] = sequence
        else:
            raise ValueError("%s is not a boundary value of %s" % (given, a))
    for i in range(r):
        if i not in rows:
            raise ValueError("the row a(%d, k) is not given" % i)
    for j in range(s):
        if j not in columns:
            raise ValueError("the column a(n, %d) is not given" % j)
    for (i, j), v in points.items():
        if i >= r and j >= s:
            raise ValueError("a(%d, %d) is not a boundary value" % (i, j))
        if i < r:
            rows[i].exceptions[j] = v
        if j < s:
            columns[j].exceptions[i] = v
    if any(f.free_symbols for c in list(rows.values()) + list(columns.values()) for f in [c.smooth]
           if f.free_symbols - {c.index}):
        return None
    for i in range(r):
        for j in range(s):
            if not _vanishes(add(rows[i].at(j), mul(Integer(-1), columns[j].at(i)))):
                raise ValueError("the boundary values of a(%d, %d) disagree" % (i, j))
    table = _table(terms, f, n, k, rows, columns, _BOX)
    solution = _quarter_plane(terms, f, n, k, rows, columns)
    if solution is not None and _matches(solution, table, n, k):
        return solution
    # the columns: a(n, k) = b(k, n)
    swap: dict[Basic, Basic] = {n: k, k: n}
    transposed = {(j, i): c for (i, j), c in terms.items()}
    solution = _quarter_plane(transposed, to_expr(f.xreplace(swap)), n, k,
                              {j: c.renamed(k) for j, c in columns.items()}, {i: c.renamed(n) for i, c in rows.items()})
    if solution is None:
        return None
    solution = to_expr(solution.xreplace(swap))
    return solution if _matches(solution, table, n, k) else None
