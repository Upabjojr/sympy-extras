r"""Linear recurrences whose coefficients are rational functions of `c^n`,
or of `n` and `c^n` together.

A recurrence

.. math:: p_d(n, c^n)\, y(n + d) + \cdots + p_0(n, c^n)\, y(n) = f(n),

with `p_i` rational functions of `n` and of `Q = c^n` (``c`` free of `n`:
a symbol, a number or an expression in the parameters) is solved here.
With `y(n) = Y(n, Q)` the shift `n \to n + 1` acts on the rational
functions of `n` and `Q` as `\sigma: (n, Q) \to (n + 1, cQ)`: when ``c``
is neither `0` nor a root of unity (the base is *regular*), `K(n, Q)` is
a `\Pi\Sigma`-field in Karr's sense [Karr]_ (`K` the rational functions
of the parameters), `Q` a `\Pi`-monomial (`\sigma Q = cQ`) and `n` a
`\Sigma`-monomial (`\sigma n = n + 1`); an equation whose coefficients are
free of `n` (the *pure* case) is a linear `q`-difference equation for `q
= c`.

The algorithms
==============

The exact tools (no search bound): the *q-logarithm*, the integer `m`
with `v = c^m` (an approximation at a sample point of the parameters gives
`m`, and `v - c^m` is then proved zero), and the *orbits*: two irreducible
polynomials `f, g` of `K[n, Q]` (not `Q`) with `g = \lambda\, \sigma^h f`,
whose shift `h` is read off two coefficients (a q-logarithm of a quotient
of two coefficients of the highest power of `n`, or the second highest
power of `n`, linear in `h`) and checked.

* **Rational solutions** (:func:`rsolve_q_rational`, used by
  :func:`q_polynomial_solutions`), `y = P(n, Q)/(Q^\mu U(n, Q))`:

  1. `U` is Abramov's universal denominator [Abramov]_ over `K[n, Q]`:
     with `A = \sigma^{-d} p_d` and `B = p_0` (the powers of `Q` removed),
     the dispersion set `H = \{h \ge 0 : \gcd(A, \sigma^h B) \ne 1\}` is
     read off the orbits of their irreducible factors (exactly), and `g =
     \gcd(A, \sigma^h B)` for `h` in `H` from the largest gives `U
     \leftarrow U \prod_{i=0}^{h} \sigma^{-i} g`, `A \leftarrow A/g`, `B
     \leftarrow B/\sigma^{-h} g`. The argument of Abramov holds in the
     factorial ring `K[n, Q]` because the orbits of its irreducible
     polynomials other than `Q` are infinite (`n` is a
     `\Sigma`-monomial, the base no root of unity);
  2. with `P` written `\sum_\mu P_\mu(n) Q^\mu` and the equation
     `\sum_i b_i \sigma^i P = F` for `P`, the lowest power `\mu` of `Q` in
     `P` makes the lowest terms `\sum_i \beta_i(n) c^{i\mu} P_\mu(n + i)`
     vanish, `\beta_i` the coefficients of the lowest power of `Q` in the
     `b_i`: a polynomial `P_\mu` exists only when `c^\mu` is a root of
     `\sum_i \mathrm{lc}_n(\beta_i) X^i` (the terms of the highest degree
     in `n`), a root in `K`: the linear factors of that polynomial, whose
     roots give `\mu` by the q-logarithm, or the right-hand side gives it;
     the highest power likewise. In the pure case these are the indicial
     equations of Abramov's `q`-analogue [Abramov]_;
  3. the degree in `n`: the highest powers of `n` in the equation,
     `M(P_E) = \sum_i \mathrm{lc}_n(b_i) \sigma^i P_E` (the `b_i` of the
     highest degree `D` in `n`), vanish unless the right-hand side has
     degree `D + E` in `n`; when `M` has no nonzero solution in the
     Laurent polynomials of step 2, `E \le \deg_n F - D` (Karr, Schneider
     [Schneider]_). Otherwise, in the pure case, `E \le \deg_n F + d`
     (Karr [Karr]_); in the mixed case the same number is a search bound
     only (Schneider's bound for this case is not implemented): a solution
     of a higher degree is not found;
  4. the coefficients solve a linear system over `K`: a particular
     solution and a basis of the solutions of the homogeneous equation.

* **q-hypergeometric solutions** (:func:`rsolve_q_hypergeometric`, pure
  case), the algorithm qHyper of Abramov, Paule and Petkovšek [APP]_: a
  solution with `y(n + 1)/y(n) = r(Q)` has `r = Z Q^k A(Q) C(cQ)/(B(Q)
  C(Q))`, `A, B, C` monic with nonzero constant terms, `A` dividing the
  trailing coefficient and `B(c^{d-1} Q)` the leading one (both without
  their powers of `Q`), `-\mathrm{ord}_Q p_d \le k \le \mathrm{ord}_Q
  p_0`; with `P_i = c^{k i(i-1)/2} Q^{ki} p_i \prod_{j<i} A(c^j Q)
  \prod_{i \le j < d} B(c^j Q)` the equation is `\sum_i Z^i P_i(Q) C(c^i
  Q) = 0`: `Z` is a root of the polynomial of the lowest coefficients of
  the `P_i`, `Z c^{\deg C}` one of the polynomial of their leading
  coefficients (which bounds `\deg C` by a q-logarithm), and `C` solves a
  linear system. The monic divisors are those of the irreducible factors
  over `K`, and the roots `Z` those found in radicals: a solution whose
  `A` or `B` splits a factor irreducible over `K` (a root of an
  irreducible factor of degree three or more not in radicals) is not
  found. The solutions are grouped into a basis of their span (their
  values at `d` consecutive indices after the integer zeros of the
  leading coefficient).

* **d'Alembertian solutions** (:func:`rsolve_q_dalembertian`), the
  `q`-analogue of Abramov and Petkovšek [AP]_: a solution `h` with a
  rational ratio `r = \sigma h/h` (q-hypergeometric in the pure case,
  rational, or a product in the first order case) gives `L = L' \circ
  (\Delta) \circ h^{-1}`: with `y = h z`, `w = \Delta z`, the equation
  becomes `\sum_{j<d} q_j w(n + j) = f/h` with `q_j = \sum_{i>j} p_i
  \prod_{l<i} \sigma^l r`, of order `d - 1`, solved recursively; then `y
  = h \sum_{k<n} w(k)`. The right-hand side of the reduced equations is
  any expression (the sums stay unevaluated when no closed form is
  found), so that an inhomogeneous equation whose operator factors into
  first order factors is solved whatever its right-hand side. In the
  mixed case the first order right factors are those of the rational
  solutions only (the `\Pi\Sigma`-hypergeometric solutions of order two
  and more are not searched).

* **First order**: `y(n) = h(n) (C + \sum_{k=s}^{n-1} f(k)/(p_1(k)
  h(k + 1)))` with `h(n) = \prod_{j=s}^{n-1} r(j)`, `r = -p_0/p_1`, `s`
  after the integer zeros of `p_0` and `p_1`: the irreducible factors of
  `r` grouped by orbits, each orbit written as the product of one of its
  members (``RisingFactorial`` for a linear polynomial in `n`,
  ``QPochhammer`` for a linear one in `Q`, ``Product`` otherwise) and a
  rational function (the telescoped quotients), the powers of `Q` as
  `c^{k n(n-1)/2}`. Any base works here, `(-1)^n` too.

:func:`q_generic_solution` is the solver of
:func:`~sympy_extras.solvers.recurr.rsolve_linear` for these equations
(the base read off the coefficients; the right-hand side is any
expression, ``c**(n*(n + 1)/2)`` too): the rational solutions first
(closed forms), then in the pure case the q-hypergeometric ones, and the
d'Alembertian ones when these do not span the solutions, every solution
checked by iterating the equation exactly at six indices (the powers
``c**(k - m)`` with a symbolic ``m`` written with a new symbol for
``c**m``, so that the check stays a computation with rational
functions);
the parameters at which the leading coefficient vanishes at one of the
indices ``0, ..., d`` (``n + c**n`` at ``n = 1`` for ``c = -1``) are
candidates of the cases of the isolated values (in the mixed case such
values form an infinite family, ``c**m = -m``: those of the later indices
get no case, and the general formula, with a zero factor in a
denominator there, is undefined at them, see ``docs/conventions.md``).

The module is written on the core and imports no SymPy.

References
==========

.. [Abramov] S. A. Abramov, Rational solutions of linear difference and
   q-difference equations with polynomial coefficients, ISSAC 1995,
   285–289.
.. [APP] S. A. Abramov, P. Paule, M. Petkovšek, q-Hypergeometric solutions
   of q-difference equations, Discrete Mathematics 180 (1998) 3–22.
.. [AP] S. A. Abramov, M. Petkovšek, D'Alembertian solutions of linear
   differential and difference equations, ISSAC '94, 169–174.
.. [Karr] M. Karr, Summation in finite terms, J. ACM 28 (1981) 305-350.
.. [Schneider] C. Schneider, Degree bounds to find polynomial solutions of
   parameterized linear difference equations in ΠΣ-fields, Applicable
   Algebra in Engineering, Communication and Computing 16 (2005) 1–32.
"""
from __future__ import annotations

import itertools
from typing import Final, Optional, Sequence

import mpmath

from sympy_extras._timeout import attempt
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.qhyper import QPochhammer
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import RisingFactorial
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel, factor_list, gcd
from sympy_extras.settings import settings
from sympy_extras.simplify.powsimp import powsimp
from sympy_extras.solvers.recurr import _MAX_HEAD, _general_from, _is_zero, _normal, _value

__all__ = ['QForm', 'q_form', 'q_polynomial_solutions', 'q_integer_zeros', 'q_normalized',
           'rsolve_q_rational', 'rsolve_q_hypergeometric', 'rsolve_q_dalembertian', 'q_generic_solution']

ZERO: Final = Integer(0)
ONE: Final = Integer(1)

#: numbers for the names of the dummies (the typed polynomials identify their symbols by name)
_COUNTER: Final = itertools.count()

#: the most pairs of divisors (with the powers of Q) tried by qHyper for one operator
_MAX_PAIRS: Final[int] = 400

#: the names of the indices of the sums and the products, in order
_INDEX_NAMES: Final = ('k', 'j', 'i', 'l', 'm')

#: the sample values of the symbols at which a q-logarithm is approximated
_SAMPLES: Final = (Rational(13, 7), Rational(17, 11), Rational(19, 5), Rational(23, 13), Rational(29, 17),
                   Rational(31, 19), Rational(37, 23), Rational(41, 29), Rational(43, 31), Rational(47, 37))


class QForm:
    """A recurrence ``sum coefficients[i] y(n + i) = rhs`` with ``c**(j*n +
    k)`` written ``Q**j*c**k``: ``coefficients`` rational in ``Q`` (free of
    ``n``), ``rhs`` polynomial in ``n`` and rational in ``Q``."""

    def __init__(self, base: Expr, q: Dummy, coefficients: list[Expr], rhs: Expr) -> None:
        self.base = base
        self.q = q
        self.coefficients = coefficients
        self.rhs = rhs


def _linear_exponent(e: Expr, n: Symbol) -> Optional[tuple[int, Expr]]:
    """``(j, k)`` with ``e = j*n + k``, ``j != 0`` an integer and ``k`` free
    of ``n``."""
    slope = expand(e).diff(n)
    rest = expand(e - slope*n)
    if isinstance(slope, Integer) and slope != 0 and n not in rest.free_symbols:
        return slope.p, rest
    return None


def _written(exprs: Sequence[Expr], n: Symbol) -> Optional[tuple[Expr, Dummy, list[Expr]]]:
    """``(c, Q, exprs)`` with the powers ``c**(j*n + k)`` of the one base
    ``c`` (free of ``n``) written ``Q**j*c**k``; ``None`` when there is no
    such power, or there are several bases, or a power of ``n`` of another
    form."""
    base: Optional[Expr] = None
    for e in exprs:
        for node in e.atoms(Pow):
            if not isinstance(node, Pow) or n not in node.exp.free_symbols:
                continue
            if n in node.base.free_symbols or _linear_exponent(node.exp, n) is None:
                return None
            if base is not None and node.base != base:
                return None
            base = node.base
    if base is None or base == ZERO:
        return None
    q = Dummy('Q_q%d' % next(_COUNTER))
    return base, q, [_rewritten(e, n, base, q) for e in exprs]


def _rewritten(e: Expr, n: Symbol, base: Expr, q: Dummy) -> Expr:
    """``e`` with its powers ``base**(j*n + k)`` written ``q**j*base**k``
    (the other powers as they are)."""
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(Pow):
        if isinstance(node, Pow) and node.base == base and n in node.exp.free_symbols:
            found = _linear_exponent(node.exp, n)
            if found is not None:
                rule[node] = q**found[0]*base**found[1]
    return to_expr(e.xreplace(rule)) if rule else e


def q_form(coefficients: Sequence[ExprLike], rhs: ExprLike, n: Symbol, mixed: bool = False) -> Optional[QForm]:
    """The recurrence as a :class:`QForm` when its coefficients contain
    powers ``c**(j*n + k)`` of one base ``c`` free of ``n`` (``j`` an
    integer, ``k`` free of ``n``) and no other ``n`` once they are written
    ``Q**j*c**k``, and its right-hand side is polynomial in ``n`` and
    rational in ``Q``; ``None`` otherwise (and for the bases ``0``, ``1``
    and ``-1``). With ``mixed``, the coefficients may be rational in ``n``
    too (an expression to rewrite, not a recurrence to solve)."""
    exprs = [to_expr(e) for e in coefficients] + [to_expr(rhs)]
    found = _written(exprs, n)
    if found is None:
        return None
    base, q, rewritten = found
    if base in (ONE, Integer(-1)):
        return None
    written = [cancel(e) for e in rewritten[:-1]]
    right = cancel(rewritten[-1])
    if any((n in c.free_symbols and not mixed) or c.is_rational_function(q) is not True for c in written):
        return None
    numerator, denominator = right.as_numer_denom()
    if n in denominator.free_symbols or not numerator.is_polynomial(n) or right.is_rational_function(q) is not True:
        return None
    return QForm(base, q, written, right)


# ---------------------------------------------------------------------------
# the field K(n, Q) and its shift

class _Context:
    """The index ``n``, the dummy ``q`` standing for ``c**n``, the base
    ``c``, whether the base is regular (no root of unity, not ``0``), and
    the names of the indices taken."""

    def __init__(self, n: Symbol, q: Dummy, c: Expr, avoid: set[Symbol]) -> None:
        self.n: Final[Symbol] = n
        self.q: Final[Dummy] = q
        self.c: Final[Expr] = c
        self.regular: Final[bool] = _regular(c)
        self.taken: set[str] = {s.name for s in avoid}

    def index(self) -> Symbol:
        """A new index for a sum or a product."""
        names = list(_INDEX_NAMES) + ['%s%d' % (name, i) for i in range(1, 100) for name in _INDEX_NAMES]
        for name in names:
            if name not in self.taken:
                self.taken.add(name)
                return Symbol(name, integer=True)
        raise ValueError('no index left')

    def sigma(self, e: Expr, h: int) -> Expr:
        """``e(n + h, c**h*Q)``."""
        if h == 0:
            return e
        return to_expr(e.subs({self.n: self.n + h, self.q: self.c**h*self.q}))

    def at_index(self, e: Expr, k: Expr) -> Expr:
        """``e`` (in ``n`` and ``Q``) at the index ``k``: ``n = k``, ``Q =
        c**k``."""
        # Q first would let the substitution of n reach the exponent of
        # c**k when k contains n: n first, then Q
        return to_expr(to_expr(e.subs(self.n, k)).subs(self.q, self.c**k))

    def in_n(self, e: Expr) -> Expr:
        """``e`` with ``Q`` written ``c**n``."""
        return to_expr(e.subs(self.q, self.c**self.n))


def _regular(c: Expr) -> bool:
    """Whether ``c`` is not ``0`` and no root of unity: a number of
    modulus other than 1, or an expression in symbols."""
    if c.free_symbols:
        return True
    value = numeric_value(c, 64)
    return value is not None and bool(abs(abs(value) - 1) > mpmath.mpf(10)**-12) and bool(abs(value) > 0)


def _sample(e: Expr, symbols: Sequence[Symbol], offset: int) -> Optional[mpmath.mpc]:
    rule: dict[Basic, Basic] = {s: _SAMPLES[(i + offset) % len(_SAMPLES)] for i, s in enumerate(symbols)}
    return numeric_value(to_expr(e.subs(rule)), 160)


def _q_log(value: Expr, c: Expr) -> Optional[int]:
    """The integer ``m`` with ``value == c**m`` exactly, ``None`` when there
    is none (``c`` regular): ``m`` from the moduli at a sample point of
    the symbols, then ``value - c**m`` proved zero."""
    v = _normal(value)
    if v == ONE:
        return 0
    if v == ZERO:
        return None
    symbols = sorted(v.free_symbols | c.free_symbols, key=lambda s: s.name)
    plain = [s for s in symbols if isinstance(s, Symbol)]
    for offset in (0, 3):
        cv, vv = _sample(c, plain, offset), _sample(v, plain, offset)
        if cv is None or vv is None:
            continue
        ac, av = abs(cv), abs(vv)
        if not ac or not av or abs(ac - 1) < mpmath.mpf(10)**-20:
            continue
        estimate = mpmath.log(av)/mpmath.log(ac)
        m = int(mpmath.nint(estimate))
        if abs(estimate - m) > mpmath.mpf(10)**-8:
            # far from an integer: no exact check needed (they are slow on
            # symbolic exponents)
            return None
        return m if _zero(v - c**m) else None
    return None


def _generic_powers(e: Expr, symbols: Optional[dict[tuple[Expr, Expr], Dummy]] = None) -> Expr:
    """``e`` with each power ``b**(k + s)``, ``k`` an integer and ``s`` a
    nonnumerical part of the exponent, written ``b**k*T**j`` with a new
    symbol ``T`` for ``b**s0``, ``s = j*s0``: the products ``c*c**(1 -
    m)``, which the core writes ``c**(2 - m)``, become polynomials in ``c``
    and ``T``, which ``cancel`` reduces. A rational function of the bases
    and of such powers vanishes exactly when the rewritten one does, the
    powers ``b**s0`` being algebraically independent of the rest for
    symbolic exponents (when they are not, a nonzero result is no proof:
    the callers treat it as "not shown zero"). ``symbols`` shares the new
    symbols between calls."""
    if symbols is None:
        symbols = {}
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(Pow):
        if not isinstance(node, Pow) or not node.exp.free_symbols:
            continue
        constant, rest = node.exp.as_coeff_Add()
        if not isinstance(constant, Integer):
            constant, rest = Integer(0), node.exp
        j, primitive = rest.as_coeff_Mul()
        if not isinstance(j, Integer):
            j, primitive = Integer(1), rest
        key = (node.base, primitive)
        if key not in symbols:
            symbols[key] = Dummy('T')
        rule[node] = node.base**constant*symbols[key]**j
    return to_expr(e.xreplace(rule)) if rule else e


def _zero(e: Expr) -> bool:
    """Whether ``e`` is zero (:func:`_is_zero` on the powers with symbolic
    exponents made generic)."""
    return _vanishes(_generic_powers(e))


def _plain(e: Expr) -> bool:
    """Whether ``e`` is built from rational numbers and symbols by sums,
    products and integer powers: a rational function over ``QQ``, whose
    normal form by ``cancel`` is ``0`` exactly when it is zero."""
    if isinstance(e, (Rational, Symbol)):
        return True
    if isinstance(e, Pow):
        return isinstance(e.exp, Integer) and _plain(e.base)
    if isinstance(e, (Add, Mul)):
        return all(isinstance(arg, Expr) and _plain(arg) for arg in e.args)
    return False


def _vanishes(e: Expr) -> bool:
    """:func:`_is_zero`, without its simplification when the normal form
    is a nonzero rational function over ``QQ`` (pivots in the linear
    systems)."""
    if e == ZERO:
        return True
    normal = _normal(e)
    if normal == ZERO:
        return True
    if _plain(normal):
        return False
    return _is_zero(normal)


def _q_row_reduce(rows: list[list[Expr]]) -> tuple[list[list[Expr]], list[int]]:
    """The reduced row echelon form of a matrix of expressions and its
    pivot columns, the pivots decided by :func:`_vanishes` (as
    ``recurr._row_reduce``)."""
    matrix = [[_normal(e) for e in row] for row in rows]
    pivots: list[int] = []
    columns = len(matrix[0]) if matrix else 0
    r = 0
    for col in range(columns):
        if r == len(matrix):
            break
        p = next((i for i in range(r, len(matrix)) if not _vanishes(matrix[i][col])), None)
        if p is None:
            continue
        matrix[r], matrix[p] = matrix[p], matrix[r]
        pivot = matrix[r][col]
        matrix[r] = [ONE if j == col else _normal(e/pivot) for j, e in enumerate(matrix[r])]
        for i in range(len(matrix)):
            if i != r and not _vanishes(matrix[i][col]):
                factor = matrix[i][col]
                matrix[i] = [ZERO if j == col else _normal(e - factor*matrix[r][j]) for j, e in enumerate(matrix[i])]
        pivots.append(col)
        r += 1
    return matrix, pivots


def _verified(coefficients: Sequence[Expr], n: Symbol, solution: Expr, rhs: Expr, start: int, count: int = 6) -> bool:
    """Whether ``solution`` satisfies ``sum coefficients[i] y(n + i) = rhs``
    at ``n = start, ..., start + count - 1``, exactly (each value brought
    to one fraction first, the powers with symbolic exponents generic)."""
    symbols: dict[tuple[Expr, Expr], Dummy] = {}
    values: dict[int, Expr] = {}

    def normal(e: Expr) -> Expr:
        generic = _generic_powers(e, symbols)
        try:
            return cancel(generic)
        except (BasePolynomialError, ValueError, TypeError):
            return generic

    def value(at: int) -> Expr:
        if at not in values:
            values[at] = normal(_value(solution, n, at))
        return values[at]

    for at in range(start, start + count):
        total = add(*[normal(_value(c, n, at))*value(at + i) for i, c in enumerate(coefficients)]) \
            - normal(_value(rhs, n, at))
        if total.is_finite is False or not (normal(total) == ZERO or _vanishes(total)):
            return False
    return True


def _terms(e: Expr, n: Symbol, q: Dummy) -> Optional[dict[tuple[int, int], Expr]]:
    """The coefficients of ``e``, a polynomial in ``n`` and ``q``, by
    exponents ``(i, j)`` of ``n**i*q**j``; ``None`` otherwise."""
    if e == ZERO:
        return {}
    found: dict[tuple[int, int], Expr] = {}
    try:
        p = Poly(e, n, q)
    except (BasePolynomialError, ValueError, TypeError):
        # coefficients in a domain the polynomials do not have (sqrt(7)*I:
        # "the domain ZZ_I ... is not ported yet"): the terms one by one
        return _terms_of_sum(e, n, q)
    for monomial, coefficient in p.terms():
        if coefficient != ZERO:
            found[(monomial[0], monomial[1])] = coefficient
    return found


def _terms_of_sum(e: Expr, n: Symbol, q: Dummy) -> Optional[dict[tuple[int, int], Expr]]:
    """:func:`_terms` read off the terms of the expanded ``e``."""
    found: dict[tuple[int, int], Expr] = {}
    expanded = expand(e)
    for term in Add.make_args(expanded):
        coefficient, monomial = term.as_independent(n, q, as_Add=False)
        exponents = [0, 0]
        for b, power in monomial.as_powers_dict().items():
            if b == ONE:
                continue
            if b not in (n, q) or not isinstance(power, Integer) or power.p < 0:
                return None
            exponents[0 if b == n else 1] += power.p
        key = (exponents[0], exponents[1])
        found[key] = found.get(key, ZERO) + coefficient
    return {key: value for key, value in found.items() if not _vanishes(value)}


def _coefficients(e: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The coefficients of ``e``, a polynomial in ``x``, from the constant
    term; ``None`` otherwise."""
    if e == ZERO:
        return []
    if x not in e.free_symbols:
        return [e]
    try:
        p = Poly(e, x)
    except (BasePolynomialError, ValueError, TypeError):
        # a domain the polynomials do not have (as in _terms): term by term
        found: dict[int, Expr] = {}
        expanded = expand(e)
        for term in Add.make_args(expanded):
            coefficient, monomial = term.as_independent(x, as_Add=False)
            power = monomial.as_powers_dict().get(x, ZERO) if monomial != ONE else ZERO
            if monomial not in (ONE, x**power) or not isinstance(power, Integer) or power.p < 0:
                return None
            found[power.p] = found.get(power.p, ZERO) + coefficient
        top = max([i for i, v in found.items() if not _vanishes(v)], default=-1)
        return [found.get(i, ZERO) if not _vanishes(found.get(i, ZERO)) else ZERO for i in range(top + 1)]
    return p.all_coeffs()[::-1]


def _order(e: Expr, x: Symbol) -> int:
    """The valuation in ``x`` of a nonzero polynomial."""
    found = _coefficients(e, x)
    if not found:
        raise ValueError('%s is not a nonzero polynomial in %s' % (e, x))
    return next(i for i, v in enumerate(found) if v != ZERO)


def _degree(e: Expr, x: Symbol) -> int:
    found = _coefficients(e, x)
    if found is None:
        raise ValueError('%s is not a polynomial in %s' % (e, x))
    return len(found) - 1


def _factors(e: Expr, ctx: _Context) -> tuple[Expr, list[tuple[Expr, int]]]:
    """The factor of ``e`` (a polynomial in ``n`` and ``q``) free of them,
    and its irreducible factors in them with their multiplicities: the
    powers of ``n`` and ``q`` dividing it and its content first (so that
    they are found when the factorisation of the rest fails, over ``I``
    or radicals: the rest is then one factor)."""
    terms = _terms(e, ctx.n, ctx.q)
    if not terms:
        return e, []
    low_n = min(i for i, _ in terms)
    low_q = min(j for _, j in terms)
    top = max(terms)
    content = terms[top]
    pieces: list[tuple[Expr, int]] = []
    if low_n:
        pieces.append((ctx.n, low_n))
    if low_q:
        pieces.append((ctx.q, low_q))
    rest = expand(add(*[v/content*ctx.n**(i - low_n)*ctx.q**(j - low_q) for (i, j), v in terms.items()]))
    if not rest.has(ctx.n, ctx.q):
        return cancel(content*rest), pieces
    rest_numerator, rest_denominator = cancel(rest).as_numer_denom()
    constant = cancel(content/rest_denominator)
    try:
        found_constant, found = factor_list(expand(rest_numerator))
    except (BasePolynomialError, ValueError, TypeError):
        return constant, pieces + [(rest_numerator, 1)]
    constant = constant*found_constant
    for f, m in found:
        multiplicity = m.p if isinstance(m, Integer) else 1
        if ctx.n in f.free_symbols or ctx.q in f.free_symbols:
            pieces.append((f, multiplicity))
        else:
            constant = constant*f**multiplicity
    return constant, pieces


def _orbit_shift(r: Expr, f: Expr, ctx: _Context) -> Optional[tuple[int, Expr]]:
    """``(h, lam)`` with ``f = lam*sigma**h(r)``, ``lam`` free of ``n``
    and ``q``, for irreducible ``r`` and ``f`` other than ``q``; ``None``
    when they are in different orbits (or the base is not regular)."""
    if not ctx.regular:
        quotient = cancel(f/r)
        return (0, quotient) if not quotient.has(ctx.n, ctx.q) else None
    tr, tf = _terms(r, ctx.n, ctx.q), _terms(f, ctx.n, ctx.q)
    if not tr or not tf:
        return None
    e = max(i for i, _ in tr)
    if e != max(i for i, _ in tf):
        return None
    top_r = {j: v for (i, j), v in tr.items() if i == e}
    top_f = {j: v for (i, j), v in tf.items() if i == e}
    if set(top_r) != set(top_f):
        return None
    h: int
    if len(top_r) >= 2:
        j1, j2 = max(top_r), min(top_r)
        m = _q_log(cancel(top_f[j1]*top_r[j2]/(top_f[j2]*top_r[j1])), ctx.c)
        if m is None or m % (j1 - j2):
            return None
        h = m//(j1 - j2)
    else:
        if e == 0:
            return None
        (b, lead_r), = top_r.items()
        lead_f = top_f[b]
        shift = cancel((tf.get((e - 1, b), ZERO)/lead_f - tr.get((e - 1, b), ZERO)/lead_r)/e)
        if not isinstance(shift, Integer):
            return None
        h = shift.p
    quotient = cancel(f/ctx.sigma(r, h))
    if quotient.has(ctx.n, ctx.q) or quotient == ZERO:
        return None
    return h, quotient


def _integer_zeros(e: Expr, ctx: _Context, limit: int = _MAX_HEAD) -> list[int]:
    """The integers ``m >= 0`` with ``e(m, c**m) = 0`` for every value of
    the parameters, ``e`` a polynomial in ``n`` and ``q``: the integer
    roots of its factors in ``n`` alone, the q-logarithms of the roots in
    ``K`` of its factors in ``q`` alone, and for a factor in both, the
    indices up to the bound beyond which its terms in different powers of
    ``q`` have no power of ``c`` in common when ``c`` is a symbol (up to
    ``limit`` otherwise). For a base which is not regular, the indices
    below ``limit``."""
    if not (e.has(ctx.n) or e.has(ctx.q)):
        return []
    if not ctx.regular:
        return [m for m in range(limit) if _zero(ctx.at_index(e, Integer(m)))]
    _, pieces = _factors(e, ctx)
    zeros: set[int] = set()
    for f, _ in pieces:
        if f == ctx.q:
            continue
        in_n, in_q = ctx.n in f.free_symbols, ctx.q in f.free_symbols
        if in_n and not in_q:
            cs = _coefficients(f, ctx.n)
            if cs is not None and len(cs) == 2:
                root = cancel(-cs[0]/cs[1])
                if isinstance(root, Integer) and root.p >= 0:
                    zeros.add(root.p)
        elif in_q and not in_n:
            cs = _coefficients(f, ctx.q)
            if cs is not None and len(cs) == 2:
                m = _q_log(cancel(-cs[0]/cs[1]), ctx.c)
                if m is not None and m >= 0:
                    zeros.add(m)
        else:
            bound = _mixed_bound(f, ctx)
            top = limit if bound is None else bound + 1
            zeros.update(m for m in range(top) if _zero(ctx.at_index(f, Integer(m))))
    return sorted(zeros)


def _mixed_bound(f: Expr, ctx: _Context) -> Optional[int]:
    """For a factor in both ``n`` and ``q`` and a symbol ``c``: the index
    beyond which the terms of ``f(m, c**m)`` in different powers of ``q``
    have no power of ``c`` in common, so that ``f(m, c**m) = 0`` would make
    each vanish, a common root of the coefficients of the powers of ``q``,
    which an irreducible ``f`` does not have."""
    c = ctx.c
    if not isinstance(c, Symbol):
        return None
    by_power = _coefficients(f, ctx.q)
    if by_power is None:
        return None
    spans: dict[int, tuple[int, int]] = {}
    for j, g in enumerate(by_power):
        if g == ZERO:
            continue
        in_c = _coefficients(expand(g), c)
        if in_c is None:
            return None
        nonzero = [i for i, v in enumerate(in_c) if v != ZERO]
        spans[j] = (min(nonzero), max(nonzero))
    bound = 0
    for j, (_, hi) in spans.items():
        for k, (lo, _) in spans.items():
            if k > j:
                bound = max(bound, (hi - lo)//(k - j) + 1)
    return bound


# ---------------------------------------------------------------------------
# products of a ratio

class _Orbit:
    """The factors of a ratio in one orbit: ``(h, lam, e)`` for each
    factor ``lam*sigma**h(representative)`` with its exponent ``e``."""

    def __init__(self, representative: Expr) -> None:
        self.representative: Final[Expr] = representative
        self.members: list[tuple[int, Expr, int]] = []


def _product(ratio: Expr, ctx: _Context, start: int) -> Expr:
    """``prod_{j=start}^{n-1} ratio(j, c**j)`` (``ratio`` rational in ``n``
    and ``q``): the factors of an orbit written with one of them and the
    quotients of the others telescoped, a linear factor in ``n`` alone as a
    ``RisingFactorial``, a linear one in ``q`` alone as a ``QPochhammer``,
    another as a ``Product``, the powers of ``q`` as ``c**(k*n*(n -
    1)/2)``. The ratio must have no pole and no zero at the integers from
    ``start`` on (for every value of the parameters)."""
    n, q, c = ctx.n, ctx.q, ctx.c
    numerator, denominator = cancel(ratio).as_numer_denom()
    top, top_factors = _factors(numerator, ctx)
    bottom, bottom_factors = _factors(denominator, ctx)
    constant = cancel(top/bottom)
    q_power = 0
    orbits: list[_Orbit] = []
    for f, e in [(f, m) for f, m in top_factors] + [(f, -m) for f, m in bottom_factors]:
        if f == q:
            q_power += e
            continue
        for orbit in orbits:
            found = _orbit_shift(orbit.representative, f, ctx)
            if found is not None:
                orbit.members.append((found[0], found[1], e))
                break
        else:
            orbit = _Orbit(f)
            orbit.members.append((0, ONE, e))
            orbits.append(orbit)
    length = n - start
    factors: list[Expr] = []
    if q_power:
        factors.append(c**(q_power*length*(n + start - 1)/2))
    for orbit in orbits:
        r = orbit.representative
        total = 0
        for h, lam, e in orbit.members:
            total += e
            constant = constant*lam**e
            if h > 0:
                factors.append((mul(*[ctx.at_index(r, n + i) for i in range(h)])
                                / mul(*[ctx.at_index(r, Integer(start + i)) for i in range(h)]))**e)
            elif h < 0:
                factors.append((mul(*[ctx.at_index(r, Integer(start + h + i)) for i in range(-h)])
                                / mul(*[ctx.at_index(r, n + h + i) for i in range(-h)]))**e)
        if total:
            base, written = _basic_product(r, ctx, start)
            constant = constant*base**total
            factors.append(written**total)
    constant = cancel(constant)
    if isinstance(constant, Pow) and isinstance(constant.exp, Integer):
        # c**(30*n), not (c**30)**n
        factors.insert(0, constant.base**(constant.exp*length))
    elif constant != ONE:
        factors.insert(0, constant**length)
    return mul(*factors)


def _basic_product(r: Expr, ctx: _Context, start: int) -> tuple[Expr, Expr]:
    """``(b, p)`` with ``prod_{j=start}^{n-1} r(j, c**j) = b**(n - start)*p``
    for an irreducible ``r``."""
    n, q, c = ctx.n, ctx.q, ctx.c
    length = n - start
    in_n, in_q = n in r.free_symbols, q in r.free_symbols
    if in_n and not in_q:
        cs = _coefficients(r, n)
        if cs is not None and len(cs) == 2:
            return cs[1], RisingFactorial(cancel(start + cs[0]/cs[1]), length)
    if in_q and not in_n:
        cs = _coefficients(r, q)
        if cs is not None and len(cs) == 2:
            return cs[0], QPochhammer(cancel(-cs[1]*c**start/cs[0]), c, length)
    k = ctx.index()
    return ONE, Product(ctx.at_index(r, k), (k, Integer(start), n - 1))


# ---------------------------------------------------------------------------
# operators

def _cleared(exprs: Sequence[Expr], ctx: _Context) -> Optional[list[Expr]]:
    """The rational functions of ``n`` and ``q`` times their common
    denominator: polynomials; ``None`` when one is not rational in
    them."""
    cancelled = [cancel(e) for e in exprs]
    common: Expr = ONE
    for e in cancelled:
        den = e.as_numer_denom()[1]
        common = cancel(common*den/gcd(common, den))
    polys = [cancel(e*common) for e in cancelled]
    for p in polys:
        if _terms(p, ctx.n, ctx.q) is None:
            return None
    return polys


def _start_after(exprs: Sequence[Expr], ctx: _Context) -> int:
    """The index after the integer zeros of the numerators and the
    denominators of the ``exprs``."""
    start = 0
    for e in exprs:
        num, den = cancel(e).as_numer_denom()
        for part in (num, den):
            zeros = _integer_zeros(part, ctx)
            if zeros:
                start = max(start, zeros[-1] + 1)
    return start


# ---------------------------------------------------------------------------
# rational solutions

def _universal_denominator(a: list[Expr], ctx: _Context) -> list[tuple[Expr, int]]:
    """Abramov's universal denominator over ``K[n, q]`` (the module
    documentation, step 1) as its blocks ``(g, h)``: it is the product of
    ``sigma**(-i)(g)`` over the blocks and ``i = 0, ..., h``."""
    d = len(a) - 1
    A = _without_q(ctx.sigma(a[d], -d), ctx)
    B = _without_q(a[0], ctx)
    _, factors_a = _factors(A, ctx)
    _, factors_b = _factors(B, ctx)
    dispersions: set[int] = set()
    for f, _ in factors_a:
        for g, _ in factors_b:
            if f == ctx.q or g == ctx.q:
                continue
            found = _orbit_shift(g, f, ctx)
            if found is not None and found[0] >= 0:
                dispersions.add(found[0])
    blocks: list[tuple[Expr, int]] = []
    for h in sorted(dispersions, reverse=True):
        g = gcd(A, ctx.sigma(B, h))
        if not g.has(ctx.n, ctx.q):
            continue
        A = cancel(A/g)
        B = cancel(B/ctx.sigma(g, -h))
        blocks.append((g, h))
    return blocks


def _without_q(e: Expr, ctx: _Context) -> Expr:
    """``e`` divided by the largest power of ``q`` dividing it."""
    terms = _terms(e, ctx.n, ctx.q)
    if not terms:
        return e
    low = min(j for _, j in terms)
    return cancel(e/ctx.q**low) if low else e


def _indicial_exponents(polys: list[Expr], ctx: _Context) -> list[int]:
    """The integers ``mu`` with ``c**mu`` a root of ``sum_i polys[i]*X**i``
    (a root in ``K``: from its linear factors)."""
    X = Dummy('X')
    poly = add(*[p*X**i for i, p in enumerate(polys)])
    if poly == ZERO:
        return []
    try:
        _, found = factor_list(expand(poly))
    except (BasePolynomialError, ValueError, TypeError):
        return []
    exponents: set[int] = set()
    for f, _ in found:
        cs = _coefficients(f, X)
        if cs is not None and len(cs) == 2 and cs[0] != ZERO:
            m = _q_log(cancel(-cs[0]/cs[1]), ctx.c)
            if m is not None:
                exponents.add(m)
    return sorted(exponents)


def _extreme_part(b: list[Expr], ctx: _Context, lowest: bool) -> tuple[int, list[Expr]]:
    """The lowest (highest) power ``v`` of ``q`` in the ``b_i`` and the
    leading coefficients in ``n`` of the coefficients of ``q**v`` of those
    of the highest degree in ``n`` (zero for the others)."""
    terms = [_terms(p, ctx.n, ctx.q) or {} for p in b]
    powers = [j for t in terms for _, j in t]
    v = min(powers) if lowest else max(powers)
    degrees = [max([i for (i, j) in t if j == v], default=-1) for t in terms]
    top = max(degrees)
    return v, [t.get((top, v), ZERO) if degree == top else ZERO for t, degree in zip(terms, degrees)]


def _laurent_kernel(m: list[Expr], lo: int, hi: int, ctx: _Context) -> int:
    """The dimension of the solutions of ``sum_i m[i](q)*P(c**i*q) = 0``
    among the Laurent polynomials with powers of ``q`` in ``[lo, hi]``."""
    if hi < lo:
        return 0
    rows: dict[int, dict[int, Expr]] = {}
    for column, mu in enumerate(range(lo, hi + 1)):
        image = expand(add(*[p*ctx.c**(i*mu) for i, p in enumerate(m)]))
        cs = _coefficients(image, ctx.q) or []
        for j, v in enumerate(cs):
            if v != ZERO:
                # the image of q**mu is image*q**mu
                rows.setdefault(j + mu, {})[column] = v
    width = hi - lo + 1
    matrix = [[row.get(col, ZERO) for col in range(width)] for row in rows.values()]
    if not matrix:
        return width
    return width - len(_q_row_reduce(matrix)[1])


def _rational_solutions(a: list[Expr], f: Optional[Expr], ctx: _Context
                        ) -> Optional[tuple[Optional[Expr], list[Expr], int, bool]]:
    """``(particular, basis, start, proven)``: the solutions of ``sum
    a[i]*y(n + i) = f`` (``a`` polynomials in ``n`` and ``q``, ``f``
    rational in them or ``None`` for the homogeneous equation) rational in
    ``n`` and ``q``, written in them, which satisfy it from ``start`` on;
    ``particular`` is ``None`` when ``f`` is given and there is none.
    ``proven`` tells whether the degree bound in ``n`` is proven (module
    documentation, step 3). ``None`` when the base is not regular."""
    if not ctx.regular:
        return None
    n, q, c = ctx.n, ctx.q, ctx.c
    d = len(a) - 1
    blocks = _universal_denominator(a, ctx)
    # U = prod sigma**(-i)(g), i = 0..h, over the blocks; sigma**j(U) for
    # j = 0..d divides W = prod sigma**(-i)(g), i = -d..h, and
    # W/sigma**j(U) is the product over i = -d..-j-1 and h-j+1..h
    U_factors = [ctx.sigma(g, -i) for g, h in blocks for i in range(h + 1)]
    W_factors = [ctx.sigma(g, -i) for g, h in blocks for i in range(-d, h + 1)]
    W = mul(*W_factors)
    b = [expand(a[j]*mul(*[ctx.sigma(g, -i) for g, h in blocks
                           for i in list(range(-d, -j)) + list(range(h - j + 1, h + 1))]))
         for j in range(d + 1)]
    if f is not None and f == ZERO:
        f = None
    # the right-hand side F = top/(q**t*g): the equation multiplied by g
    # when g depends on n or q, F written as a Laurent polynomial in q
    F = ZERO if f is None else cancel(f*W)
    top, bottom = F.as_numer_denom()
    q_low = _order(bottom, q) if q in bottom.free_symbols else 0
    rest = cancel(bottom/q**q_low)
    multiplier: Expr = ONE
    if rest.has(n, q):
        b = [cancel(p*rest) for p in b]
        multiplier = rest
    else:
        top = cancel(top/rest)
    F_terms = _terms(top, n, q)
    if F_terms is None:
        return None
    # the powers of q
    v0, low_lead = _extreme_part(b, ctx, True)
    v1, high_lead = _extreme_part(b, ctx, False)
    lows = _indicial_exponents(low_lead, ctx)
    highs = _indicial_exponents(high_lead, ctx)
    if F_terms:
        lows.append(min(j for _, j in F_terms) - q_low - v0)
        highs.append(max(j for _, j in F_terms) - q_low - v1)
    if not lows or not highs:
        return (None if f is not None else ZERO), [], 0, True
    lo, hi = min(lows), max(highs)
    # the degree in n
    degrees_n = [max([i for (i, _) in (_terms(p, n, q) or {})], default=-1) for p in b]
    D = max(degrees_n)
    m_part = [to_expr(Poly(p, n).all_coeffs()[0]) if degree == D else ZERO for p, degree in zip(b, degrees_n)] \
        if D > 0 else list(b)
    rhs_degree = max([i for (i, _) in F_terms], default=-1)
    proven = True
    if _laurent_kernel(m_part, lo, hi, ctx) == 0:
        E = rhs_degree - D
    else:
        E = max(rhs_degree - D, 0) + d
        proven = D == 0
    if hi < lo or E < 0:
        return (None if f is not None else ZERO), [], 0, proven
    monomials = [(e, mu) for e in range(E + 1) for mu in range(lo, hi + 1)]
    columns = len(monomials)
    rows: dict[tuple[int, int], dict[int, Expr]] = {}
    for column, (e, mu) in enumerate(monomials):
        image = expand(add(*[p*(n + i)**e*c**(i*mu) for i, p in enumerate(b)])*q**(mu - lo))
        for key, v in (_terms(image, n, q) or {}).items():
            rows.setdefault(key, {})[column] = v
    constant_terms: dict[tuple[int, int], Expr] = {}
    for (i, j), v in F_terms.items():
        key = (i, j - q_low - lo)
        if key[1] < 0:
            return None
        constant_terms[key] = v
        rows.setdefault(key, {})
    keys = list(rows)
    matrix = [[rows[key].get(col, ZERO) for col in range(columns)] + [constant_terms.get(key, ZERO)] for key in keys]
    reduced, pivots = _q_row_reduce(matrix) if matrix else ([], [])
    # the factors of U and W have their last integer zero (at most) in
    # sigma**(-h)(g): the zeros of g moved up by h
    start = max([_start_after([multiplier], ctx)] + [_start_after([ctx.sigma(g, -h)], ctx) for g, h in blocks])

    def written(vector: dict[int, Expr], monic: bool = False) -> Expr:
        P = expand(add(*[vector.get(i, ZERO)*n**e*q**mu for i, (e, mu) in enumerate(monomials)]))
        terms = _terms(P, n, q)
        if monic and terms:
            # the basis elements with the leading coefficient 1 (2**n + 1,
            # not (2**n + 1)/2)
            P = expand(P/terms[max(terms)])
        return _over(P, U_factors)

    particular: Optional[Expr] = None
    if columns not in pivots:
        particular = written({column: reduced[at][columns] for at, column in enumerate(pivots)})
    free = [col for col in range(columns) if col not in pivots]
    basis: list[Expr] = []
    for col in free:
        vector: dict[int, Expr] = {col: ONE}
        for at, column in enumerate(pivots):
            vector[column] = -reduced[at][col]
        basis.append(written(vector, True))
    return particular, basis, start, proven


def _over(P: Expr, factors: list[Expr]) -> Expr:
    """``P`` over the product of the ``factors``, those which divide ``P``
    cancelled: the denominator stays a product."""
    numerator = P
    kept: list[Expr] = []
    for g in factors:
        quotient = cancel(numerator/g)
        if quotient.has(*g.free_symbols) and quotient.as_numer_denom()[1].free_symbols & g.free_symbols:
            kept.append(g)
        else:
            numerator = quotient
    return numerator/mul(*kept)


def rsolve_q_rational(coefficients: Sequence[ExprLike], n: Symbol, rhs: ExprLike = 0
                      ) -> Optional[tuple[Optional[Expr], list[Expr]]]:
    """The solutions of ``sum coefficients[i]*y(n + i) = rhs`` which are
    rational functions of ``n`` and ``c**n``, the coefficients rational in
    ``n`` and in the powers ``c**(j*n + k)`` of one base ``c`` (no root of
    unity), the right-hand side too: ``(particular, basis)``, a particular
    solution (``None`` when there is none) and a basis of the rational
    solutions of the homogeneous equation; ``None`` when the equation is
    not of this form. Complete in the pure case (coefficients free of
    ``n``) and in the mixed case when the degree bound in ``n`` is proven
    (see the module documentation); the solutions satisfy the equation
    from the index after the integer zeros of their denominators on.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.qrecurr import rsolve_q_rational
    >>> n, c = Symbol('n'), Symbol('c')
    >>> rsolve_q_rational([-(n + c**n), n + 1 + c**(n + 1)], n)      # (n + 1 + c**(n+1))*y(n+1) = (n + c**n)*y(n)
    (0, [1/(c**n + n)])
    >>> rsolve_q_rational([-c, 1], n, c**n)                         # y(n+1) = c*y(n) + c**n
    (c**n*n/c, [c**n])
    """
    exprs = [to_expr(e) for e in coefficients]
    right = to_expr(rhs)
    found = _written(exprs + [right], n)
    if found is None:
        return None
    base, q, written = found
    ctx = _Context(n, q, base, set())
    polys = _cleared(written[:-1], ctx)
    if polys is None or not ctx.regular or len(polys) < 2 or polys[0] == ZERO or polys[-1] == ZERO:
        return None
    f = cancel(written[-1]*polys[0]/written[0])
    if _terms(f.as_numer_denom()[0], n, q) is None or _terms(f.as_numer_denom()[1], n, q) is None:
        return None
    solved = _rational_solutions(polys, f, ctx)
    if solved is None:
        return None
    particular, basis, _, _ = solved
    return (None if particular is None else ctx.in_n(particular)), [ctx.in_n(b) for b in basis]


def q_polynomial_solutions(form: QForm, n: Symbol) -> Optional[tuple[Expr, list[Expr]]]:
    """``(particular, basis)``: a solution of the recurrence and a basis of
    the solutions of its homogeneous part, polynomials in ``n`` with
    coefficients rational in ``Q`` (module documentation), written with
    ``c**n``; ``None`` when the equation has no such particular solution.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.qrecurr import q_form, q_polynomial_solutions
    >>> n, c = Symbol('n'), Symbol('c')
    >>> form = q_form([-c**n, 1], 1, n)        # y(n + 1) = c**n*y(n) + 1
    >>> form is not None
    True
    >>> q_polynomial_solutions(form, n) is None
    True
    >>> form = q_form([-c, 1], c**n, n)        # y(n + 1) = c*y(n) + c**n
    >>> q_polynomial_solutions(form, n)
    (c**n*n/c, [c**n])
    """
    ctx = _Context(n, form.q, form.base, set())
    if not ctx.regular:
        return None
    polys = _cleared(list(form.coefficients), ctx)
    if polys is None:
        return None
    nonzero = [i for i, p in enumerate(form.coefficients) if p != ZERO]
    if not nonzero:
        return None
    common = cancel(polys[nonzero[0]]/form.coefficients[nonzero[0]])
    while polys and polys[-1] == ZERO:
        polys.pop()
    if len(polys) < 2 or polys[0] == ZERO:
        return None
    solved = _rational_solutions(polys, cancel(form.rhs*common), ctx)
    if solved is None:
        return None
    particular, basis, _, _ = solved
    if particular is None:
        return None
    back: dict[Basic, Basic] = {form.q: form.base**n}
    return to_expr(particular.xreplace(back)), [to_expr(b.xreplace(back)) for b in basis]


# ---------------------------------------------------------------------------
# q-hypergeometric solutions (qHyper)

def _monic_factors(e: Expr, ctx: _Context) -> list[tuple[Expr, int]]:
    """The irreducible factors of ``e`` (a polynomial in ``q`` over ``K``)
    other than ``q``, monic in ``q``, with their multiplicities."""
    _, pieces = _factors(e, ctx)
    found: list[tuple[Expr, int]] = []
    for f, m in pieces:
        if f == ctx.q:
            continue
        cs = _coefficients(f, ctx.q)
        if cs is None:
            continue
        found.append((cancel(f/cs[-1]), m))
    return found


def _roots_of(poly: Expr, X: Dummy) -> tuple[list[tuple[Expr, int]], bool]:
    """The nonzero roots of a polynomial in ``X`` over ``K`` with the
    degree of their minimal polynomial over ``K``, and whether all of
    them were found (in radicals)."""
    try:
        _, found = factor_list(expand(poly))
    except (BasePolynomialError, ValueError, TypeError):
        return [], False
    result: list[tuple[Expr, int]] = []
    complete = True
    for f, _ in found:
        cs = _coefficients(f, X)
        if cs is None or len(cs) < 2:
            continue
        if len(cs) == 2:
            if cs[0] != ZERO:
                result.append((cancel(-cs[0]/cs[1]), 1))
            continue
        try:
            listed = roots(Poly(f, X))
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            complete = False
            continue
        if not isinstance(listed, dict) or sum(listed.values()) < len(cs) - 1:
            complete = False
        for root in listed:
            if isinstance(root, Expr) and root != ZERO:
                result.append((root, len(cs) - 1))
    return result, complete


class _HyperTerm:
    """A first order right factor: the ratio ``y(n + 1)/y(n)`` (rational in
    ``n`` and ``q``) and the index from which the solution is a product of
    it."""

    def __init__(self, ratio: Expr, start: int) -> None:
        self.ratio: Final[Expr] = ratio
        self.start: Final[int] = start


def _q_hyper(a: list[Expr], ctx: _Context) -> tuple[list[_HyperTerm], bool]:
    """The q-hypergeometric solutions of ``sum a[i](q)*y(n + i) = 0``
    (qHyper, module documentation): a basis of their span, and whether
    the search was complete."""
    q, c = ctx.q, ctx.c
    d = len(a) - 1
    v0, vd = _order(a[0], q), _order(a[d], q)
    trailing = cancel(a[0]/q**v0)
    leading = cancel(ctx.sigma(cancel(a[d]/q**vd), 1 - d))
    factors0 = _monic_factors(trailing, ctx)
    factorsd = _monic_factors(leading, ctx)
    counts = [m + 1 for _, m in factors0] + [m + 1 for _, m in factorsd]
    total = (v0 + vd + 1)*mul(*[Integer(k) for k in counts])
    complete = isinstance(total, Integer) and total.p <= _MAX_PAIRS
    X = Dummy('X')
    candidates: list[_HyperTerm] = []
    choices0 = list(itertools.product(*[range(m + 1) for _, m in factors0]))
    choicesd = list(itertools.product(*[range(m + 1) for _, m in factorsd]))
    tried = 0
    for k in range(-vd, v0 + 1):
        for e0 in choices0:
            A = mul(*[f**e for (f, _), e in zip(factors0, e0)])
            for ed in choicesd:
                tried += 1
                if tried > _MAX_PAIRS:
                    break
                B = mul(*[f**e for (f, _), e in zip(factorsd, ed)])
                if A != ONE and B != ONE and gcd(A, B).has(q):
                    continue
                low = min(0, k*d)
                P = [expand(c**(k*i*(i - 1)//2)*q**(k*i - low)*a[i]
                            * mul(*[ctx.sigma(A, j) for j in range(i)])
                            * mul(*[ctx.sigma(B, j) for j in range(i, d)])) for i in range(d + 1)]
                candidates.extend(_q_hyper_pair(P, A, B, k, X, ctx))
    if tried > _MAX_PAIRS:
        complete = False
    return _independent_terms(a, candidates, ctx), complete


def _q_hyper_pair(P: list[Expr], A: Expr, B: Expr, k: int, X: Dummy, ctx: _Context) -> list[_HyperTerm]:
    """The solutions of qHyper for one choice of ``A``, ``B`` and ``k``."""
    q, c = ctx.q, ctx.c
    nonzero = [i for i, p in enumerate(P) if p != ZERO]
    orders = {i: _order(P[i], q) for i in nonzero}
    degrees = {i: _degree(P[i], q) for i in nonzero}
    v = min(orders.values())
    low = add(*[(_coefficients(P[i], q) or [ZERO])[v]*X**i for i in nonzero if orders[i] == v])
    D = max(degrees.values())
    high = add(*[(_coefficients(P[i], q) or [ZERO])[D]*X**i for i in nonzero if degrees[i] == D])
    found: list[_HyperTerm] = []
    for Z, degree in _roots_of(low, X)[0]:
        exponents: list[int] = []
        for rho, rho_degree in _roots_of(high, X)[0]:
            if rho_degree != degree:
                continue
            m = _q_log(cancel(rho/Z), c)
            if m is not None and m >= 0:
                exponents.append(m)
        if not exponents:
            continue
        M = max(exponents)
        gammas = [Dummy('g%d' % i) for i in range(M + 1)]
        C = add(*[g*q**i for i, g in enumerate(gammas)])
        total = expand(add(*[Z**i*p*ctx.sigma(C, i) for i, p in enumerate(P)]))
        rows: dict[int, list[Expr]] = {}
        for j, g in enumerate(gammas):
            for power, value in enumerate(_coefficients(expand(total.diff(g)), q) or []):
                if value != ZERO:
                    rows.setdefault(power, [ZERO]*(M + 1))[j] = value
        matrix = list(rows.values())
        reduced, pivots = _q_row_reduce(matrix) if matrix else ([], [])
        for free in [col for col in range(M + 1) if col not in pivots]:
            vector: dict[int, Expr] = {free: ONE}
            for at, column in enumerate(pivots):
                vector[column] = -reduced[at][free]
            Cv = add(*[vector.get(i, ZERO)*q**i for i in range(M + 1)])
            ratio = cancel(Z*q**k*A*ctx.sigma(Cv, 1)/(B*Cv))
            found.append(_HyperTerm(ratio, _start_after([ratio], ctx)))
    return found


def _independent_terms(a: list[Expr], terms: list[_HyperTerm], ctx: _Context) -> list[_HyperTerm]:
    """A subset of the ``terms`` whose solutions are linearly independent
    and span those of all: their values at ``d`` consecutive indices after
    their starts and the integer zeros of the leading coefficient (which
    determine a solution from there on)."""
    if not terms:
        return []
    d = len(a) - 1
    zeros = _integer_zeros(a[d], ctx)
    at = max([t.start for t in terms] + [zeros[-1] + 1 if zeros else 0])
    chosen: list[_HyperTerm] = []
    rows: list[list[Expr]] = []
    symbols: dict[tuple[Expr, Expr], Dummy] = {}
    for t in terms:
        expr = _product(t.ratio, ctx, t.start)
        row = [_normal(_generic_powers(_value(expr, ctx.n, at + i), symbols)) for i in range(d)]
        if all(_vanishes(v) for v in row):
            continue
        if len(_q_row_reduce(rows + [row])[1]) > len(rows):
            rows.append(row)
            chosen.append(t)
    return chosen


def _right_factors(a: list[Expr], ctx: _Context) -> list[_HyperTerm]:
    """First order right factors of the operator: for the first order the
    ratio itself, otherwise the q-hypergeometric solutions (pure case) or
    the rational ones (mixed case)."""
    d = len(a) - 1
    if d == 1:
        ratio = cancel(-a[0]/a[1])
        return [_HyperTerm(ratio, _start_after([ratio], ctx))]
    if not ctx.regular:
        return []
    if all(ctx.n not in p.free_symbols for p in a):
        return _q_hyper(a, ctx)[0]
    solved = _rational_solutions(a, None, ctx)
    if solved is None:
        return []
    _, basis, start, _ = solved
    terms: list[_HyperTerm] = []
    for b in basis:
        ratio = cancel(ctx.sigma(b, 1)/b)
        terms.append(_HyperTerm(ratio, max(start, _start_after([ratio], ctx))))
    return terms


# ---------------------------------------------------------------------------
# d'Alembertian solutions

#: a solution with the index from which it satisfies the equation
_Solution = tuple[Expr, int]


def _reduced(a: list[Expr], ratio: Expr, ctx: _Context) -> tuple[list[Expr], Expr]:
    """The coefficients (polynomials) of the operator of order ``d - 1``
    for ``w = Delta(y/h)``, ``h`` a solution with the ratio, and the
    denominator they were multiplied by."""
    d = len(a) - 1
    R: list[Expr] = [ONE]
    for i in range(1, d + 1):
        R.append(cancel(R[-1]*ctx.sigma(ratio, i - 1)))
    reduced = [cancel(add(*[a[i]*R[i] for i in range(j + 1, d + 1)])) for j in range(d)]
    common: Expr = ONE
    for e in reduced:
        den = e.as_numer_denom()[1]
        common = cancel(common*den/gcd(common, den))
    return [cancel(e*common) for e in reduced], common


def _dalembertian(a: list[Expr], rhs: Optional[Expr], ctx: _Context, factors: Optional[list[_HyperTerm]] = None
                  ) -> tuple[Optional[_Solution], list[_Solution]]:
    """A particular solution of ``sum a[i]*y(n + i) = rhs`` (``rhs`` an
    expression in ``n``; ``None`` for none asked or none found) and the
    d'Alembertian solutions of the homogeneous equation found by the
    reductions of order (module documentation), the first right factor
    among ``factors`` when they are given."""
    n = ctx.n
    d = len(a) - 1
    if d == 0:
        if rhs is None:
            return None, []
        return (rhs/ctx.in_n(a[0]), _start_after([a[0]], ctx)), []
    if factors is None:
        factors = _right_factors(a, ctx)
    if not factors:
        return None, []
    term = factors[0]
    h = _product(term.ratio, ctx, term.start)
    homogeneous: list[_Solution] = [(h, term.start)]
    if d == 1:
        # y = h(n)*Sum(rhs(k)/(a1(k)*h(k + 1)), (k, s, n - 1))
        if rhs is None:
            return None, homogeneous
        k = ctx.index()
        summand = _combined_powers(to_expr(rhs.subs(n, k))/(ctx.at_index(a[1], k)*to_expr(h.subs(n, k + 1))))
        return (h*Sum(summand, (k, Integer(term.start), n - 1)), term.start), homogeneous
    reduced, common = _reduced(a, term.ratio, ctx)
    start = max(term.start, _start_after([common, reduced[0], reduced[-1]], ctx))
    g = None if rhs is None else ctx.in_n(common)*rhs/h
    inner_particular, inner = _dalembertian(reduced, g, ctx)
    for w, s in inner:
        k = ctx.index()
        lower = max(start, s)
        homogeneous.append((h*Sum(to_expr(w.subs(n, k)), (k, Integer(lower), n - 1)), lower))
    particular: Optional[_Solution] = None
    if inner_particular is not None:
        w, s = inner_particular
        k = ctx.index()
        lower = max(start, s)
        particular = (h*Sum(to_expr(w.subs(n, k)), (k, Integer(lower), n - 1)), lower)
    return particular, homogeneous


def _combined_powers(e: Expr) -> Expr:
    """``e`` with the powers of one base combined and their exponents
    expanded: ``c**(k**2/2 + k/2)/c**(k*(k + 1)/2)`` is ``1``."""
    combined = powsimp(e)
    rule: dict[Basic, Basic] = {}
    for node in combined.atoms(Pow):
        if isinstance(node, Pow) and node.exp.free_symbols:
            exponent = expand(node.exp)
            if exponent != node.exp:
                rule[node] = node.base**exponent
    return to_expr(combined.xreplace(rule)) if rule else combined


def _closed_sums(expr: Expr) -> Expr:
    """``expr`` with the innermost sums which the summation writes without
    sums or products in closed form (the generic branch of a ``Piecewise``
    in the parameters), within the time limit of the settings."""
    sums = [s for s in expr.atoms(Sum) if isinstance(s, Sum) and not s.function.has(Sum)]
    rule: dict[Basic, Basic] = {}
    for s in sorted(sums, key=str):
        inner = Sum(_combined_powers(s.function), *s.limits)
        try:
            found = attempt(lambda: inner.doit(), settings.timeout, native=True)
        except KeyError:
            # the summation fails on some summands (a match without the
            # base: Sum(c**(k**2/2 + k/2)/c**(k*(k + 1)/2), (k, 0, n - 1))):
            # the sum stays
            found = None
        if found is None:
            continue
        if isinstance(found, Piecewise) and found.args[-1].cond == true \
                and all(not pair.cond.has(*[lim[0] for lim in inner.limits]) for pair in found.args):
            found = found.args[-1].expr
        if found.has(Sum, Product, Piecewise):
            continue
        rule[s] = found
    return to_expr(expr.xreplace(rule)) if rule else expr


def _q_dalembertian(a: list[Expr], ctx: _Context) -> list[_Solution]:
    _, homogeneous = _dalembertian(a, None, ctx)
    return [(_closed_sums(e), s) for e, s in homogeneous]


def _operator(coefficients: Sequence[ExprLike], n: Symbol) -> Optional[tuple[list[Expr], _Context]]:
    exprs = [to_expr(e) for e in coefficients]
    found = _written(exprs, n)
    if found is None:
        return None
    base, q, written = found
    avoid = {s for e in exprs for s in e.free_symbols if isinstance(s, Symbol)} | {n}
    ctx = _Context(n, q, base, avoid)
    polys = _cleared(written, ctx)
    if polys is None:
        return None
    while polys and polys[-1] == ZERO:
        polys.pop()
    if len(polys) < 2 or polys[0] == ZERO:
        return None
    return polys, ctx


def rsolve_q_hypergeometric(coefficients: Sequence[ExprLike], n: Symbol) -> list[Expr]:
    """A basis of the span of the q-hypergeometric solutions of ``sum
    coefficients[i]*y(n + i) = 0``, the coefficients rational in the
    powers ``c**(j*n + k)`` of one base (qHyper, see the module
    documentation); each solution satisfies the equation from the index
    after the integer zeros of the numerator and the denominator of its
    ratio. ``ValueError`` for other coefficients.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.qrecurr import rsolve_q_hypergeometric
    >>> n, c = Symbol('n'), Symbol('c')
    >>> rsolve_q_hypergeometric([-(1 - c**(n + 1)), 1], n)    # the q-factorial
    [QPochhammer(c, c, n)]
    >>> sorted(rsolve_q_hypergeometric([c**(2*n + 2), -c*(c + 1)*c**n, 1], n), key=str)
    [c**(n*(n - 1)/2), c**n*c**(n*(n - 1)/2)]
    """
    found = _operator(coefficients, n)
    if found is None or any(n in p.free_symbols for p in found[0]) or not found[1].regular:
        raise ValueError('the coefficients must be rational in the powers c**(j*n + k) of one base')
    a, ctx = found
    terms = _right_factors(a, ctx) if len(a) == 2 else _q_hyper(a, ctx)[0]
    return [_product(t.ratio, ctx, t.start) for t in terms]


def rsolve_q_dalembertian(coefficients: Sequence[ExprLike], n: Symbol) -> list[Expr]:
    """The d'Alembertian solutions of ``sum coefficients[i]*y(n + i) =
    0``, nested indefinite sums of products, the coefficients rational in
    ``n`` and in the powers ``c**(j*n + k)`` of one base (module
    documentation; in the mixed case, those reached through rational
    solutions); ``ValueError`` for other coefficients.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.qrecurr import rsolve_q_dalembertian
    >>> n, c = Symbol('n'), Symbol('c')
    >>> rsolve_q_dalembertian([c**n, -(1 + c**n), 1], n)   # y(n+2) - y(n+1) = c**n*(y(n+1) - y(n))
    [1, Sum(c**(k*(k - 1)/2), (k, 0, n - 1))]
    """
    found = _operator(coefficients, n)
    if found is None:
        raise ValueError('the coefficients must be rational in n and the powers c**(j*n + k) of one base')
    a, ctx = found
    return [e for e, _ in _q_dalembertian(a, ctx)]


# ---------------------------------------------------------------------------
# the solver of rsolve_linear

def q_generic_solution(coefficients: list[Expr], rhs: Expr, n: Symbol, points: Optional[dict[int, Expr]]
                       ) -> Optional[tuple[Expr, int, list[Symbol], list[Expr]]]:
    """The general solution of ``sum coefficients[i]*y(n + i) = rhs`` for
    :func:`~sympy_extras.solvers.recurr.rsolve_linear` (its
    ``_generic_solution``): the coefficients rational in ``n`` and in the
    powers ``c**(j*n + k)`` of one base, the right-hand side any
    expression; the rational solutions when they span the solutions (and
    give a particular one), the d'Alembertian ones otherwise, all checked
    by substitution. Returns the solution, the index from which it is the
    closed form, its constants and the expressions whose zeros are special
    values of the parameters (among them the leading coefficient at the
    indices ``0, ..., d``); ``None`` when the solutions found do not span
    the solutions."""
    exprs = [to_expr(e) for e in coefficients]
    found = _written(exprs, n)
    if found is None:
        return None
    base, q, written = found
    avoid = {s for e in exprs + [rhs] for s in e.free_symbols if isinstance(s, Symbol)} | {n}
    ctx = _Context(n, q, base, avoid)
    polys = _cleared(written, ctx)
    if polys is None:
        return None
    order = len(polys) - 1
    if order < 1 or polys[0] == ZERO or polys[-1] == ZERO:
        return None
    common = cancel(polys[0]/written[0])
    rhs_q = cancel(_rewritten(rhs, n, base, q)*common) if rhs != ZERO else ZERO
    rational_rhs = rhs_q == ZERO or (_terms(rhs_q.as_numer_denom()[0], n, q) is not None
                                     and _terms(rhs_q.as_numer_denom()[1], n, q) is not None)
    homogeneous: list[_Solution] = []
    particular: Optional[_Solution] = (ZERO, 0) if rhs == ZERO else None
    rational = _rational_solutions(polys, rhs_q if rational_rhs and rhs != ZERO else None, ctx)
    factors: Optional[list[_HyperTerm]] = None
    if rational is not None:
        part, basis, start, _ = rational
        homogeneous = [(ctx.in_n(b), start) for b in basis]
        if rhs != ZERO and part is not None and rational_rhs:
            particular = (ctx.in_n(part), start)
        if basis and order > 1:
            factors = [_HyperTerm(cancel(ctx.sigma(b, 1)/b), max(start, _start_after([b], ctx))) for b in basis]
    if len(homogeneous) < order and order > 1 and ctx.regular and all(n not in p.free_symbols for p in polys):
        # the q-hypergeometric solutions (qHyper)
        terms = _q_hyper(polys, ctx)[0]
        if len(terms) == order:
            homogeneous = [(_product(t.ratio, ctx, t.start), t.start) for t in terms]
        factors = terms or factors
    if len(homogeneous) < order or particular is None:
        wanted = None if particular is not None else rhs*ctx.in_n(common)
        inner_particular, inner = _dalembertian(polys, wanted, ctx, factors)
        if len(homogeneous) < order:
            homogeneous = [(_closed_sums(e), s) for e, s in inner]
        if particular is None and inner_particular is not None:
            particular = (_closed_sums(inner_particular[0]), inner_particular[1])
    if len(homogeneous) != order or particular is None:
        return None
    valid = max([s for _, s in homogeneous] + [particular[1]])
    if not all(_verified(exprs, n, h, ZERO, valid) for h, _ in homogeneous) \
            or not _verified(exprs, n, particular[0], rhs, valid):
        return None
    constants = [Symbol('C%d' % i) for i in range(order)]
    general = particular[0] + add(*[c*h for c, (h, _) in zip(constants, homogeneous)])
    result = _general_from(exprs, rhs, n, points, general, constants, valid, order)
    if result is None:
        return None
    value = result[0]
    if isinstance(value, Piecewise):
        value = Piecewise(*[(_tidy(pair.expr, n), pair.cond) for pair in value.args])
    else:
        value = _tidy(value, n)
    parameters = {s for e in exprs for s in e.free_symbols} - {n}
    leading = [_normal(_value(exprs[-1], n, m)) for m in range(order + 1)]
    extra = [e for e in leading if e.free_symbols & parameters and e not in result[3]]
    return value, result[1], result[2], list(result[3]) + extra


def _tidy(e: Expr, n: Symbol) -> Expr:
    """A rational function of ``n`` and ``c**n`` as one factored fraction
    in ``c**n``; other expressions as they are."""
    if e.has(Sum, Product, QPochhammer, RisingFactorial):
        return e
    return q_normalized(e, n)


def q_normalized(e: Expr, n: Symbol) -> Expr:
    """``e``, a rational function of ``n`` and of the powers ``c**(j*n +
    k)`` of one base, as one factored fraction in ``c**n`` (``e`` as it is
    otherwise)."""
    from sympy_extras.polys.polytools import factor
    form = q_form([e], Integer(0), n, mixed=True)
    if form is None:
        return e
    back: dict[Basic, Basic] = {form.q: form.base**n}
    try:
        return to_expr(factor(form.coefficients[0]).xreplace(back))
    except (BasePolynomialError, ValueError, TypeError):
        return e


def q_integer_zeros(e: Expr, n: Symbol, limit: int) -> Optional[list[int]]:
    """The integers ``0 <= m < limit`` at which ``e``, a rational function
    of ``n`` and of powers ``c**(j*n + k)`` of one base (any base, ``-1``
    too), has a zero of its numerator for every value of the parameters;
    ``None`` when ``e`` is not of that form."""
    if n not in e.free_symbols:
        return []
    found = _written([e], n)
    if found is None:
        return None
    base, q, (written,) = found
    ctx = _Context(n, q, base, set())
    numerator = cancel(written).as_numer_denom()[0]
    if _terms(numerator, n, q) is None:
        return None
    return [m for m in _integer_zeros(numerator, ctx, limit) if m < limit]


def together_denominator(e: Expr) -> Expr:
    """The denominator of ``e`` written as one fraction."""
    return cancel(e).as_numer_denom()[1]

