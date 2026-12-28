"""The closed forms of sums written with factorials and binomials (not in
SymPy).

The hypergeometric method of summation gives its values as quotients of
gamma functions (Gauss's theorem and its relatives): the sum of
``binomial(n, k)**2`` from 0 to ``n`` comes out as ``gamma(2*n +
1)/gamma(n + 1)**2``. :func:`combinatorial_form` writes such a value with
factorials and binomials where their arguments are integers,
``binomial(2*n, n)``, without changing it anywhere.

In each product of the expression (the terms of a sum, the branches of a
``Piecewise`` one by one; not inside the arguments of other functions):

- ``gamma(u)`` with ``u - 1`` a nonnegative integer is ``factorial(u -
  1)``;
- ``gamma(m + 1/2)`` with ``m`` an integer of known sign is
  ``factorial(2*m)*sqrt(pi)/(4**m*factorial(m))`` for ``m >= 0`` and
  ``(-4)**j*factorial(j)*sqrt(pi)/factorial(2*j)`` for ``m = -j <= 0``
  (the duplication formula at the half-integers, DLMF 5.5.5, 5.5.6);
- ``binomial(a, b)`` with ``a``, ``b`` and ``a - b`` nonnegative integers
  is ``factorial(a)/(factorial(b)*factorial(a - b))``;
- ``RisingFactorial(x, j)``, ``j`` a nonnegative integer, is ``(x + j -
  1)!/(x - 1)!`` for an integer ``x >= 1``, ``(-1)**j*(-x)!/(-x - j)!``
  for an integer ``x <= 1 - j`` (all its factors at most 0) and
  ``gamma(x + j)/gamma(x)`` by the rule above for a half-integer ``x``
  (the rising factorials of the Chu–Vandermonde identity);
- the factorials are then gathered into binomials: ``A!/(B!*C!)`` with
  ``A = B + C`` is ``binomial(A, B)``, a factorial ``(C + j)!`` of the
  denominator first written ``C!*(C + 1)*...*(C + j)`` where ``C`` is
  needed (``j`` an integer, ``|j| <= 3``).

The rewritten product is kept when it has no more gamma functions,
factorials, binomials and rising factorials (counted once per argument)
than the product with only the first rule applied; otherwise that one is
kept (``gamma(n + 1/2)`` alone stays, ``gamma(n + 1/2)/(sqrt(pi)*gamma(n +
1))`` is ``binomial(2*n, n)/4**n``).

Not SymPy's: SymPy leaves the gamma functions; its ``combsimp`` gives the
same forms where they are defined, but cancels the poles too (``gamma(n)/
gamma(n)`` is 1 for every ``n``), which can make a closed form defined
where it is not the sum.

**Why the values do not change.** Every factorial written or combined has
an argument known to be a nonnegative integer, from the assumptions of
its symbols: it is a finite nonzero number, the identities above hold
exactly, and no pole is removed or added (a ``gamma`` whose argument may
be a nonpositive integer stays, so that the cases of the isolated values
of the parameters are found as before). Within a branch of a
``Piecewise`` its condition adds facts: a conjunct ``L >= c`` (or ``L >
c``, ``L <= c``, ``L < c``) with ``L`` linear in symbols which are
integers, integer coefficients, is used by writing a symbol ``s`` of ``L``
with coefficient ``1`` or ``-1`` as the solution of ``L = c + d``, ``d`` a
new nonnegative integer, and ``d`` as ``L - c`` afterwards: in the branch
of the sum of ``binomial(n, k)**2`` for an integer ``n`` whose condition
is ``n >= 0`` the value is ``binomial(2*n, n)``.

Examples
========

>>> from sympy_extras.core import Rational, Symbol, sqrt, pi
>>> from sympy_extras.functions import gamma, factorial
>>> from sympy_extras.concrete.presentation import combinatorial_form
>>> n = Symbol('n', integer=True, nonnegative=True)
>>> m = Symbol('m', integer=True, nonnegative=True)
>>> combinatorial_form(gamma(2*n + 1)/gamma(n + 1)**2)
binomial(2*n, n)
>>> combinatorial_form(gamma(m + n + 1)/(gamma(m + 1)*gamma(n + 1)))
binomial(m + n, n)
>>> combinatorial_form(gamma(n + Rational(1, 2))/(sqrt(pi)*gamma(n + 1)))
binomial(2*n, n)/4**n

A ``gamma`` whose argument may be a pole stays:

>>> j = Symbol('j', integer=True)
>>> combinatorial_form(gamma(2*j + 1)/gamma(j + 1)**2)
gamma(2*j + 1)/gamma(j + 1)**2
"""

from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import And, Boolean
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational, pi
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Ge, Gt, Le, Lt
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['combinatorial_form']

ONE = Integer(1)
HALF = Rational(1, 2)

#: the largest shift ``j`` of a factorial ``(C + j)!`` written as ``C!``
#: times a polynomial to complete a binomial
_SHIFT = 3


def combinatorial_form(e: Expr) -> Expr:
    """``e`` with its quotients of gamma functions at integers written with
    factorials and binomials, without changing its value (see the module
    docstring for the rules and why they are exact).

    Parameters
    ==========

    e : Expr
        a closed form, a ``Piecewise`` whose branches are rewritten each
        under the facts of its condition.

    Returns
    =======

    Expr
        ``e`` rewritten, or ``e`` itself when nothing is to be done.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import gamma, factorial
    >>> from sympy_extras.concrete.presentation import combinatorial_form
    >>> n = Symbol('n', integer=True, positive=True)
    >>> combinatorial_form(n**2*gamma(2*n)/gamma(n + 1)**2)
    n*binomial(2*n - 1, n - 1)
    >>> combinatorial_form(gamma(3*n + 1)*factorial(n)/(gamma(2*n + 1)*gamma(n + 1)**2))
    binomial(3*n, n)
    """
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    if isinstance(e, Piecewise):
        return piecewise(*[(_under_condition(pair.expr, pair.cond), pair.cond) for pair in e.args])
    return _present(e)


def _present(e: Expr) -> Expr:
    """The rules in the products of ``e``: its terms, its factors."""
    from sympy_extras.functions.elementary.piecewise import Piecewise
    if isinstance(e, Piecewise):
        return combinatorial_form(e)
    if isinstance(e, Add):
        return add(*[_present(term) for term in e.args])
    if isinstance(e, (Mul, Pow)) or _is_combinatorial(e):
        return _product(e)
    return e


def _is_combinatorial(e: Expr) -> bool:
    from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, RisingFactorial
    from sympy_extras.functions.special.gamma_functions import Gamma
    return isinstance(e, (Gamma, Factorial, Binomial, RisingFactorial))


def _cost(e: Expr) -> int:
    """The number of different gamma functions, factorials and binomials
    in the product ``e``."""
    return len({base for base, _ in (factor.as_base_exp() for factor in Mul.make_args(e)) if _is_combinatorial(base)})


def _known_nonnegative(e: Expr) -> bool:
    """Whether ``e`` is known to be a nonnegative integer: by its facts, or
    as an integer plus a combination with positive integer coefficients of
    symbols which are nonnegative (or positive) integers (``m + n - 1``
    for positive ``n`` and nonnegative ``m``)."""
    if e.is_integer is not True:
        return False
    if e.is_nonnegative is True:
        return True
    low: Expr = Integer(0)
    for term in Add.make_args(e.expand()):
        if isinstance(term, Integer):
            low = low + term
            continue
        coefficient, rest = term.as_coeff_Mul()
        if not isinstance(coefficient, Integer) or coefficient.p <= 0 or not isinstance(rest, Symbol) \
                or rest.is_integer is not True:
            return False
        if rest.is_positive is True:
            low = low + coefficient
        elif rest.is_nonnegative is not True:
            return False
    return isinstance(low, Integer) and low.p >= 0


def _as_factorials(base: Expr) -> Optional[tuple[Expr, Expr, dict[Expr, int]]]:
    """``base`` (a gamma function, a factorial or a binomial) as ``(-1)**s``
    times a factor free of them times a product of factorials of
    nonnegative integers: ``(factor, s, {argument: exponent})``; ``None``
    when no rule applies. The sign is apart: ``(-1)**s`` is its own inverse
    for an integer ``s``, and ``(-1)**j*4**j`` would be ``(-4)**j``, which
    does not cancel with ``4**j``."""
    from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, RisingFactorial
    from sympy_extras.functions.special.gamma_functions import Gamma
    zero = Integer(0)
    if isinstance(base, Factorial):
        u = as_expr(base.args[0]).expand()
        return (ONE, zero, {u: 1}) if _known_nonnegative(u) else None
    if isinstance(base, Gamma):
        u = as_expr(base.args[0])
        v = (u - 1).expand()
        if _known_nonnegative(v):
            return ONE, zero, {v: 1}
        m = (u - HALF).expand()
        if m.is_integer is not True:
            return None
        if _known_nonnegative(m):
            # gamma(m + 1/2) = (2*m)!*sqrt(pi)/(4**m*m!)
            return sqrt(pi)/Integer(4)**m, zero, _counted([((2*m).expand(), 1), (m, -1)])
        j = (-m).expand()
        if _known_nonnegative(j):
            # gamma(1/2 - j) = (-1)**j*4**j*j!*sqrt(pi)/(2*j)!
            return Integer(4)**j*sqrt(pi), j, _counted([(j, 1), ((2*j).expand(), -1)])
        return None
    if isinstance(base, RisingFactorial):
        return _rising_as_factorials(as_expr(base.args[0]).expand(), as_expr(base.args[1]).expand())
    if isinstance(base, Binomial):
        a, b = (as_expr(x).expand() for x in base.args)
        c = (a - b).expand()
        if _known_nonnegative(a) and _known_nonnegative(b) and _known_nonnegative(c):
            return ONE, zero, _counted([(a, 1), (b, -1), (c, -1)])
    return None


def _rising_as_factorials(x: Expr, j: Expr) -> Optional[tuple[Expr, Expr, dict[Expr, int]]]:
    """``RisingFactorial(x, j)``, ``j`` a nonnegative integer, by
    :func:`_as_factorials`: ``(x + j - 1)!/(x - 1)!`` for ``x >= 1``,
    ``(-1)**j*(-x)!/(-x - j)!`` when every factor is at most 0 (``x + j <=
    1``: ``rf(-n, n) = (-1)**n*n!``), ``gamma(x + j)/gamma(x)`` for a
    half-integer ``x``."""
    from sympy_extras.functions.special.gamma_functions import Gamma
    if not _known_nonnegative(j) or x.is_integer is None:
        return None
    if x.is_integer is True:
        if _known_nonnegative((x - 1).expand()):
            return ONE, Integer(0), _counted([((x + j - 1).expand(), 1), ((x - 1).expand(), -1)])
        if _known_nonnegative((1 - x - j).expand()):
            return ONE, j, _counted([((-x).expand(), 1), ((-x - j).expand(), -1)])
        return None
    top, bottom = _as_factorials(Gamma((x + j).expand())), _as_factorials(Gamma(x))
    if top is None or bottom is None:
        return None
    atoms = dict(top[2])
    for u, k in bottom[2].items():
        atoms[u] = atoms.get(u, 0) - k
    return top[0]/bottom[0], (top[1] + bottom[1]).expand(), atoms


def _counted(pairs: list[tuple[Expr, int]]) -> dict[Expr, int]:
    found: dict[Expr, int] = {}
    for u, k in pairs:
        found[u] = found.get(u, 0) + k
    return found


def _plain(e: Expr) -> Expr:
    """The product ``e`` with only ``gamma(u) = factorial(u - 1)`` applied."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.special.gamma_functions import Gamma
    factors: list[Expr] = []
    for factor in Mul.make_args(e):
        base, exponent = factor.as_base_exp()
        if isinstance(base, Gamma):
            v = (as_expr(base.args[0]) - 1).expand()
            if _known_nonnegative(v):
                factors.append(factorial(v)**exponent)
                continue
        factors.append(factor)
    return mul(*factors)


def _product(e: Expr) -> Expr:
    """The rules in the product ``e``."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.piecewise import Piecewise
    inner: list[Expr] = []
    for factor in Mul.make_args(e):
        base, exponent = factor.as_base_exp()
        inner.append(_present(base)**exponent if isinstance(base, (Add, Piecewise)) else factor)
    e = mul(*inner)
    others: list[Expr] = []
    atoms: dict[Expr, int] = {}
    sign: Expr = Integer(0)
    for factor in Mul.make_args(e):
        base, exponent = factor.as_base_exp()
        converted = _as_factorials(base) if isinstance(exponent, Integer) else None
        if converted is None or not isinstance(exponent, Integer):
            others.append(factor)
            continue
        coefficient, power, found = converted
        others.append(coefficient**exponent)
        sign = sign + power*abs(exponent.p)
        for u, k in found.items():
            atoms[u] = atoms.get(u, 0) + k*exponent.p
    others.append(Integer(-1)**sign)
    plain = _plain(e)
    if not atoms:
        return plain
    binomials = _binomials(atoms, others)
    _quotients(atoms, others)
    rewritten = mul(*others, *[factorial(u)**k for u, k in sorted(atoms.items(), key=lambda p: default_sort_key(p[0]))
                              if k != 0], *binomials)
    return rewritten if _cost(rewritten) <= _cost(plain) else plain


def _binomials(atoms: dict[Expr, int], others: list[Expr]) -> list[Expr]:
    """The binomials gathered from the factorials ``atoms`` (arguments to
    exponents, changed in place), the polynomial factors of the shifts
    appended to ``others``: ``A!/(B!*C!)`` is ``binomial(A, B)`` and
    ``B!*C!/A!`` is ``1/binomial(A, B)``."""
    from sympy_extras.functions.combinatorial.factorials import binomial
    found: list[Expr] = []
    while True:
        best: Optional[tuple[tuple[int, int], int, Expr, Expr, Expr, Expr, int]] = None
        ordered = sorted(atoms, key=default_sort_key)
        rank = 0
        for sign in (1, -1):
            tops = [u for u in ordered if sign*atoms[u] > 0]
            bottoms = [u for u in ordered if sign*atoms[u] < 0]
            for A in tops:
                for B in bottoms:
                    rank += 1
                    C = (A - B).expand()
                    for D in bottoms:
                        if D == B and sign*atoms[B] > -2:
                            continue
                        shift = (D - C).expand()
                        if not isinstance(shift, Integer) or abs(shift.p) > _SHIFT:
                            continue
                        # (C! must be finite: C is D, or a nonnegative integer whose factorial divides or is divided
                        # by D!)
                        if shift.p != 0 and not _known_nonnegative(C):
                            continue
                        score = (abs(shift.p), rank)
                        if best is None or score < best[0]:
                            best = (score, sign, A, B, C, D, shift.p)
        if best is None:
            return found
        _, sign, A, B, C, D, j = best
        atoms[A] -= sign
        atoms[B] += sign
        atoms[D] += sign
        if j > 0:
            # D! = C!*(C + 1)*...*(C + j), D! to the power -sign
            others.append(mul(*[C + t for t in range(1, j + 1)])**(-sign))
        elif j < 0:
            # D! = C!/((D + 1)*...*C)
            others.append(mul(*[D + t for t in range(1, -j + 1)])**sign)
        found.append(binomial(A, _second(B, C))**sign)


def _quotients(atoms: dict[Expr, int], others: list[Expr]) -> None:
    """The quotients ``(u + j)!/u!`` of the factorials ``atoms`` left
    (``j`` a positive integer, at most :data:`_SHIFT`) as the polynomials
    ``(u + 1)*...*(u + j)``, appended to ``others``: ``factorial(n)**2/
    factorial(n - 1)**2`` is ``n**2``."""
    while True:
        best: Optional[tuple[int, Expr, Expr]] = None
        ordered = sorted(atoms, key=default_sort_key)
        for top in ordered:
            for bottom in ordered:
                if atoms[top] == 0 or atoms[bottom] == 0 or (atoms[top] > 0) == (atoms[bottom] > 0):
                    continue
                shift = (top - bottom).expand()
                if isinstance(shift, Integer) and 0 < shift.p <= _SHIFT and (best is None or shift.p < best[0]):
                    best = shift.p, top, bottom
        if best is None:
            return
        j, top, bottom = best
        # top = bottom + j, both nonnegative: top!/bottom! = (bottom + 1)*...*(bottom + j), to the power of the
        # exponent of top
        power = min(abs(atoms[top]), abs(atoms[bottom]))
        sign = 1 if atoms[top] > 0 else -1
        atoms[top] -= sign*power
        atoms[bottom] += sign*power
        others.append(mul(*[bottom + t for t in range(1, j + 1)])**(sign*power))


def _second(B: Expr, C: Expr) -> Expr:
    """The lower argument of ``binomial(B + C, .)``: the smaller of ``B``
    and ``C`` where their difference has a known sign, else the later one
    in the canonical order (``binomial(m + n, n)``)."""
    difference = (C - B).expand()
    if difference.is_nonnegative is True or _known_nonnegative(difference):
        return B
    if difference.is_nonpositive is True or _known_nonnegative((-difference).expand()):
        return C
    return max(B, C, key=default_sort_key)


def _bound(relation: Boolean) -> Optional[tuple[Expr, Integer]]:
    """``(L, c)`` with ``relation`` equivalent to ``L >= c`` for ``L`` a
    linear form with integer coefficients in symbols which are integers
    and ``c`` an integer; ``None`` for other conditions."""
    from sympy_extras.functions.elementary.integers import ceiling, floor
    if isinstance(relation, (Ge, Gt)):
        difference, strict = (relation.lhs - relation.rhs).expand(), isinstance(relation, Gt)
    elif isinstance(relation, (Le, Lt)):
        difference, strict = (relation.rhs - relation.lhs).expand(), isinstance(relation, Lt)
    else:
        return None
    constant: Expr = Integer(0)
    linear: list[Expr] = []
    for term in Add.make_args(difference):
        if isinstance(term, Rational):
            constant = constant + term
            continue
        coefficient, rest = term.as_coeff_Mul()
        if not isinstance(coefficient, Integer) or not isinstance(rest, Symbol) or rest.is_integer is not True:
            return None
        linear.append(term)
    if not linear or not isinstance(constant, Rational):
        return None
    # L + constant >= 0 (> 0): L >= ceiling(-constant) (L >= floor(-constant) + 1)
    c = floor(-constant) + 1 if strict else ceiling(-constant)
    if not isinstance(c, Integer):
        return None
    return add(*linear), c


def _under_condition(e: Expr, condition: Boolean) -> Expr:
    """``e`` rewritten where ``condition`` holds: each bound ``L >= c`` of
    the condition with a symbol ``s`` of coefficient ``1`` or ``-1`` in
    ``L`` is a new nonnegative integer ``d = L - c`` with ``s`` solved for,
    and ``d`` is ``L - c`` again in the result."""
    conjuncts = list(condition.args) if isinstance(condition, And) else [condition]
    forward: dict[Basic, Basic] = {}
    backward: list[tuple[Dummy, Expr]] = []
    created: set[Basic] = set()
    for conjunct in conjuncts:
        if not isinstance(conjunct, Boolean):
            continue
        bound = _bound(conjunct)
        if bound is None:
            continue
        form, c = bound
        current = as_expr(form._xreplace_evaluated(forward)).expand()
        chosen: Optional[tuple[Symbol, Expr]] = None
        for term in sorted(Add.make_args(current), key=default_sort_key):
            unit, rest = term.as_coeff_Mul()
            if isinstance(rest, Symbol) and (not isinstance(rest, Dummy) or rest in created) and unit in (ONE, -ONE):
                chosen = rest, unit
                break
        if chosen is None:
            continue
        s, coefficient = chosen
        d = Dummy('d', integer=True, nonnegative=True)
        created.add(d)
        # current = coefficient*s + others = c + d
        value = ((c + d - (current - coefficient*s))/coefficient).expand()
        forward = {key: as_expr(as_expr(old)._xreplace_evaluated({s: value})) for key, old in forward.items()}
        forward[s] = value
        backward.append((d, (form - c).expand()))
    if not forward:
        return _present(e)
    rewritten = _present(as_expr(e._xreplace_evaluated(forward)))
    # (the new symbols in the reverse order: a later one was written in the earlier ones)
    for d, value in reversed(backward):
        rewritten = as_expr(rewritten._xreplace_evaluated({d: value}))
    return rewritten
