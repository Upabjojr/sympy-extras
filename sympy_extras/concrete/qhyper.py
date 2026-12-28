"""q-hypergeometric summation: the q-analogues of Gosper's and
Zeilberger's algorithms.

A term `t(k)` is *q-hypergeometric* when `t(k+1)/t(k)` is a rational
function `R(Q)` of `Q = q^k` (with `q` and the other parameters in the
coefficient field); `q^{k(k-1)/2}`, `q^{ak}` and the q-Pochhammer symbols
`(a; q)_k = \\prod_{i=0}^{k-1} (1 - a q^i)` (:class:`QPochhammer`) are the
building blocks, and the q-binomial coefficients are quotients of them.

**q-Gosper** (Koornwinder; Paule and Riese): the ratio is written in the
normal form `R(Q) = (a(Q)/b(Q)) \\cdot c(qQ)/c(Q)` with `\\gcd(a(Q), b(q^j Q))
= 1` for every integer `j \\ge 0`; the indefinite sum `z` with `z(k+1) -
z(k) = t(k)` exists as a q-hypergeometric term exactly when the q-Gosper
equation `a(Q) f(qQ) - b(Q/q) f(Q) = c(Q)` has a Laurent polynomial
solution `f`, and then `z = b(Q/q) f(Q) t(k)/c(Q)`; the degree bounds of
`f` (highest and lowest powers of `Q`) come from the leading and
trailing coefficients, where cancellations happen when the ratio of the
leading coefficients is a power of `q`.

**q-Zeilberger**: for `t(n, k)` q-hypergeometric in both variables, the
parametrised q-Gosper equation for `\\sum_j a_j(q^n) t(n+j, k)` gives a
q-recurrence `\\sum_j a_j(q^n) S(n+j) = 0` for the definite sum and its
certificate, the q-analogue of :mod:`sympy_extras.concrete.zeilberger`.

SymPy has neither q-Pochhammer symbols nor any q-summation algorithm.

The module works on the expressions of the core (:mod:`sympy_extras.core`:
the native polynomials, cancellation, factorisation and ``powsimp``, the
null space of :mod:`~sympy_extras.concrete.zeilberger`) and takes and
returns them; it imports no SymPy. :class:`QPochhammer` is the node, which
never evaluates, and :func:`qpochhammer` the function, which does. Only
the isolated values of the parameters go through SymPy, at the call
(:func:`~sympy_extras.concrete.karr._with_special_values`).
:mod:`~sympy_extras.concrete.qhyper_sympy` is its face on SymPy
expressions.

References
==========

.. [Koornwinder] T. H. Koornwinder, On Zeilberger's algorithm and its
   q-analogue, Journal of Computational and Applied Mathematics 48 (1993).
.. [PauleRiese] P. Paule, A. Riese, A Mathematica q-analogue of
   Zeilberger's algorithm based on an algebraically motivated approach to
   q-hypergeometric telescoping, Fields Institute Communications 14 (1997).
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

import mpmath

from sympy_extras.core.add import add
from sympy_extras.core._precision import working_precision
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction, Function, diff, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel, factor, factor_list, gcd, lcm_list
from sympy_extras.simplify.powsimp import powsimp

from .gosper import _cleared, _solve_linear, _UPoly
from .karr import SumPoint, _with_special_values, karr_term, summation
from .zeilberger import _nullspace

__all__ = ['QPochhammer', 'qpochhammer', 'qbinomial', 'q_ratio', 'normal_in', 'qgosper_term',
           'qgosper_sum', 'qzeilberger', 'QTelescoper']

ZERO: Final[Integer] = Integer(0)
ONE: Final[Integer] = Integer(1)


class QPochhammer(DefinedFunction):
    """The q-Pochhammer symbol ``(a; q)_k = prod_{i=0}^{k-1} (1 - a q**i)``,
    unevaluated (:func:`qpochhammer` evaluates it for an integer ``k`` and
    for ``a = 0``).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qhyper import QPochhammer, qpochhammer
    >>> a, q, k = symbols('a q k')
    >>> QPochhammer(a, q, 2), qpochhammer(a, q, 2)
    (QPochhammer(a, q, 2), (1 - a)*(-a*q + 1))
    >>> qpochhammer(a, q, k), qpochhammer(0, q, k), qpochhammer(a, q, -1)
    (QPochhammer(a, q, k), 1, 1/(-a/q + 1))

    ``k = oo`` is the infinite product ``(a; q)_oo``, which converges for
    ``|q| < 1``; numerically the symbol is the product for an integer
    ``k``, and ``(a; q)_oo/(a q**k; q)_oo`` for another ``k`` and ``|q| <
    1`` (no value for ``|q| >= 1``):

    >>> from sympy_extras.core import Rational, oo
    >>> QPochhammer(Rational(1, 2), Rational(1, 3), oo).evalf(15)
    0.382663196679033
    """

    function_name = 'QPochhammer'
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        from sympy_extras.core.evalf import numeric_value
        a_, q_, k_ = (_expr(e) for e in self.args)
        a, q = numeric_value(a_, prec), numeric_value(q_, prec)
        if a is None or q is None:
            return None
        with working_precision(prec):
            if isinstance(k_, Infinity):
                return mpmath.mpc(mpmath.qp(a, q)) if abs(q) < 1 else None
            k = numeric_value(k_, prec)
            if k is None:
                return None
            if mpmath.im(k) == 0 and mpmath.re(k) == mpmath.floor(mpmath.re(k)) and abs(k) < 10**4:
                m = int(mpmath.re(k))
                if m >= 0:
                    return mpmath.mpc(mpmath.fprod([1 - a*q**i for i in range(m)]))
                denominator = mpmath.fprod([1 - a*q**(-i) for i in range(1, -m + 1)])
                return None if denominator == 0 else mpmath.mpc(1/denominator)
            if abs(q) >= 1:
                return None
            denominator = mpmath.qp(a*q**k, q)
            return None if denominator == 0 else mpmath.mpc(mpmath.qp(a, q)/denominator)

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        a, q, k = args
        if isinstance(k, Integer) and k.p >= 0:
            return mul(*[1 - a*q**i for i in range(k.p)])
        if a == ZERO:
            return ONE
        if isinstance(k, Integer):
            # (a; q)_{-m} = 1/prod_{i=1}^{m} (1 - a q**(-i))
            return 1/mul(*[1 - a*q**(-i) for i in range(1, -k.p + 1)])
        return None


def qpochhammer(a: ExprLike, q: ExprLike, k: ExprLike) -> Expr:
    """``(a; q)_k``, evaluated (see :class:`QPochhammer`)."""
    return QPochhammer.apply(a, q, k)


def qbinomial(n: ExprLike, k: ExprLike, q: ExprLike) -> Expr:
    """The q-binomial coefficient ``(q; q)_n / ((q; q)_k (q; q)_{n-k})``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.polys.polytools import factor
    >>> from sympy_extras.concrete.qhyper import qbinomial
    >>> q = Symbol('q')
    >>> factor(qbinomial(4, 2, q))
    (q**2 + 1)*(q**2 + q + 1)
    """
    n_, k_, q_ = to_expr(n), to_expr(k), to_expr(q)
    return cancel(qpochhammer(q_, q_, n_)/(qpochhammer(q_, q_, k_)*qpochhammer(q_, q_, n_ - k_)))


def _evaluated(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the keys of ``rule`` replaced, the rebuilt nodes
    evaluated (SymPy's ``xreplace``)."""
    return _expr(e._xreplace_evaluated(rule))


def _expr(b: Basic) -> Expr:
    """``b``, which must be an expression."""
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, not %s" % (b,))
    return b


def _rule(point: SumPoint) -> dict[Basic, Basic]:
    return {s: v for s, v in point.items()}


def _symbols(e: Expr) -> list[QPochhammer]:
    """The q-Pochhammer symbols of ``e``, in a fixed order."""
    found = [s for s in e.atoms(QPochhammer) if isinstance(s, QPochhammer)]
    return sorted(found, key=lambda s: s.sort_key())


def _arguments(symbol: QPochhammer) -> tuple[Expr, Expr, Expr]:
    a, q, m = symbol.args
    return _expr(a), _expr(q), _expr(m)


def _step(symbol: QPochhammer, a: Expr, q: Expr, m: Expr, c: int) -> Expr:
    """``(a; q)_{m+c}`` through ``(a; q)_m``."""
    if c >= 0:
        return symbol*mul(*[1 - a*q**(m + i) for i in range(c)])
    return symbol/mul(*[1 - a*q**(m - i) for i in range(1, -c + 1)])


def _q_exponent(e: Expr, q: Expr) -> Optional[int]:
    """``j`` with ``e == q**j`` for an integer ``j``, the powers of ``q``
    combined first (``q**(-n - 1)/q**(-n)`` is ``q**(-1)``), or ``None``.
    ``q`` is a symbol or an integer power of one."""
    base, scale = q, 1
    if isinstance(q, Pow) and isinstance(q.exp, Integer) and isinstance(q.base, Symbol):
        base, scale = _expr(q.base), q.exp.p
    if not isinstance(base, Symbol):
        return None
    combined = cancel(powsimp(e))
    if combined == ONE:
        return 0
    numerator, denominator = combined.as_numer_denom()
    power = _monomial_exponent(numerator, base)
    lower = _monomial_exponent(denominator, base)
    if power is None or lower is None or (power - lower) % scale:
        return None
    return (power - lower)//scale


def _monomial_exponent(e: Expr, q: Symbol) -> Optional[int]:
    """``j`` with ``e == q**j``, ``j`` a nonnegative integer, or ``None``."""
    if e == ONE:
        return 0
    if e == q:
        return 1
    if isinstance(e, Pow) and e.base == q and isinstance(e.exp, Integer) and e.exp.p > 0:
        return e.exp.p
    return None


def _shifted_symbol(base: QPochhammer, j: int, s: int) -> Expr:
    """``(a q**j; q)_{m + s}`` through the symbol ``base = (a; q)_m``:
    ``(a q**j; q)_{m+s} = (a; q)_{m+s+j}/(a; q)_j``."""
    a, q, m = _arguments(base)
    return _step(base, a, q, m, s + j)/qpochhammer(a, q, j)


def _shift_qpochhammer(e: Expr, k: Symbol) -> Expr:
    """``e`` with ``k`` replaced by ``k + 1``, the q-Pochhammer symbols
    with arguments linear in ``k`` rewritten through
    ``(a; q)_{m+1} = (a; q)_m (1 - a q**m)`` (with ``m`` at the original
    ``k``), and those whose first argument is multiplied by an integer
    power ``q**j`` through ``(a q**j; q)_m = (a; q)_{m+j}/(a; q)_j``."""
    opaque: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    for symbol in _symbols(e):
        a, q, m = _arguments(symbol)
        step = m.subs(k, k + 1) - m
        if not isinstance(step, Integer):
            raise ValueError("%s is not linear in %s with an integer coefficient" % (symbol, k))
        j = 0
        if a.has(k):
            found = _q_exponent(_expr(a.subs(k, k + 1))/a, q)
            if found is None:
                raise ValueError("the first argument of %s is not shifted by a power of %s" % (symbol, q))
            j = found
        d = Dummy('P')
        opaque[symbol] = d
        back[d] = _shifted_symbol(symbol, j, step.p)
    shifted = _expr(_evaluated(e, opaque).subs(k, k + 1))
    return _evaluated(shifted, back)


class _Powers:
    """The powers ``q**(c_1 v_1 + ... + c_r v_r + d)`` of ``q`` (integer
    ``c_i``, a number ``d``) written ``V_1**c_1 ... V_r**c_r q**d``, with a
    symbol ``V_i`` for ``q**v_i``: the given ones for the variables (``Q``
    for ``q**k``, ``N`` for ``q**n``), new ones for the other symbols met
    (the parameters), so that the powers of ``q`` become polynomial
    generators which cancel (``q**(-n - 1)/q**(-n)`` was not cancelled, and
    ``q**n*q**(n - 1)`` was not ``q**(2*n - 1)``: the q-Zeilberger
    algorithm found no recurrence for the sum of ``qbinomial(n, k, q)**2*
    q**(k**2)``).

    With ``normal`` (for a normal form, not for the ratios, where a symbol
    for ``q**(k*(k - 1)/2)`` or ``x**k`` would hide the index) the powers of
    every base are written so, and a square ``s**2`` in an exponent with a
    symbol ``T`` for ``B**(s*(s - 1)/2)``: ``q**(n*(n + 1)/2)`` is ``T*V``,
    ``x**(n + 1)`` is ``x*V`` (the core keeps ``x*x**n`` as ``x**(n +
    1)``)."""

    def __init__(self, q: Symbol, variables: Sequence[tuple[Symbol, Dummy]], normal: bool = False) -> None:
        self.q: Final[Symbol] = q
        self.symbols: Final[dict[Symbol, Dummy]] = dict(variables)
        #: the variables (integers: the index of the sum, the variable of the recurrence)
        self.variables: Final[list[Symbol]] = [v for v, _ in variables]
        self.normal: Final[bool] = normal
        #: the symbols of the powers of the other bases, and of the
        #: triangular powers ``B**(s*(s - 1)/2)``, by base and symbol
        self.others: Final[dict[tuple[Expr, Symbol], Dummy]] = {}
        self.triangular: Final[dict[tuple[Expr, Symbol], Dummy]] = {}

    def rational(self, e: Expr) -> Expr:
        """``e`` with the powers of the same base combined and the powers
        of ``q`` written with the symbols."""
        q, normal = self.q, self.normal

        def is_power(p: Basic) -> bool:
            if not isinstance(p, Pow) or not p.exp.free_symbols:
                return False
            return p.base == q or (normal and not p.base.free_symbols & p.exp.free_symbols)

        def split(p: Basic) -> Basic:
            return self._split(_expr(p))

        # the powers with their whole exponents (q**(n*(n + 1)/2) split into
        # q**(n**2/2)*q**(n/2) has no integer exponents); no product
        # multiplied out (which made the cancellation slow); the bases not
        # joined (c**n/b**n as (c/b)**n would be a third power)
        return _expr(powsimp(e, combine='exp').replace(is_power, split))

    def _symbol(self, base: Expr, s: Symbol, triangular: bool) -> Dummy:
        if base == self.q and not triangular:
            if s not in self.symbols:
                self.symbols[s] = Dummy('q_' + s.name)
            return self.symbols[s]
        table = self.triangular if triangular else self.others
        if (base, s) not in table:
            table[base, s] = Dummy(('T_' if triangular else 'V_') + s.name)
        return table[base, s]

    def _split(self, e: Expr) -> Expr:
        if not isinstance(e, Pow):
            return e
        base = _expr(e.base)
        exponent = expand(e.exp)
        symbols = sorted(exponent.free_symbols, key=lambda s: s.sort_key())
        if not all(isinstance(s, Symbol) for s in symbols):
            return e
        try:
            poly = Poly(exponent, *symbols)
        except BasePolynomialError:
            return e
        linear: dict[int, Expr] = {}
        quadratic: dict[int, Expr] = {}
        constant: Expr = ZERO
        for monomial, coefficient in poly.terms():
            powers = [(i, d) for i, d in enumerate(monomial) if d]
            if not powers:
                constant = coefficient
                continue
            if len(powers) > 1:
                return e
            i, d = powers[0]
            if d == 1:
                linear[i] = coefficient
            elif d == 2 and self.normal:
                quadratic[i] = coefficient
            else:
                return e
        factors: list[Expr] = []
        for i, s in enumerate(symbols):
            assert isinstance(s, Symbol)
            # c2 s**2 + c1 s = 2 c2 s(s - 1)/2 + (c1 + c2) s
            square = 2*quadratic.get(i, ZERO)
            line = linear.get(i, ZERO) + quadratic.get(i, ZERO)
            if not isinstance(square, Integer) or not isinstance(line, Integer):
                return e
            if square != ZERO:
                factors.append(self._symbol(base, s, True)**square.p)
            if line != ZERO:
                factors.append(self._symbol(base, s, False)**line.p)
        return mul(*factors)*base**constant

    def back(self, e: Expr, keep: Sequence[Dummy] = ()) -> Expr:
        """``e`` with the symbols but ``keep`` written as the powers of
        ``q`` again."""
        rule: dict[Basic, Basic] = {V: self.q**s for s, V in self.symbols.items() if V not in keep}
        for (base, s), V in self.others.items():
            rule[V] = base**s
        for (base, s), T in self.triangular.items():
            rule[T] = base**(s*(s - 1)/2)
        return _evaluated(e, rule)


def _integer_valued(e: Expr, variables: Sequence[Symbol]) -> bool:
    """Whether ``e`` is an integer at the integer values of the
    ``variables``: a polynomial in them with integer coefficients, or an
    integer by its assumptions."""
    if e.is_integer is True:
        return True
    try:
        poly = Poly(e, *variables)
    except BasePolynomialError:
        return False
    return all(isinstance(c, Integer) for c in poly.coeffs())


def _expanded_powers(e: Expr, variables: Sequence[Symbol]) -> Expr:
    """``e`` with each power ``B**E`` whose exponent depends on the
    ``variables`` and is an integer at their integer values written as the
    product of the powers of the factors of ``B``, a power ``c**d`` among
    them as ``c**(d*E)`` (both hold for an integer ``E``): ``(c*q**n/b)**k``
    as ``c**k*q**(n*k)*b**(-k)``, whose quotients by the same power at
    ``k + 1`` combine (the sum of ``(c*q**n/b)**k`` times q-Pochhammer
    symbols was not q-hypergeometric, ``(c*q**n/b)**(k + 1)`` and
    ``(b/(c*q**n))**k`` having different bases)."""

    def is_power(p: Basic) -> bool:
        return isinstance(p, Pow) and isinstance(p.base, (Mul, Pow)) and any(p.exp.has(v) for v in variables) \
            and _integer_valued(p.exp, variables)

    def split(p: Basic) -> Basic:
        if not isinstance(p, Pow):
            return p
        factors: list[Expr] = []
        for f in Mul.make_args(p.base):
            if isinstance(f, Pow):
                factors.append(_expr(f.base)**(f.exp*p.exp))
            else:
                factors.append(f**p.exp)
        return mul(*factors)

    return _expr(e.replace(is_power, split))


def _k_ratio(t: Expr, k: Symbol, powers: _Powers) -> Optional[Expr]:
    """``t(k+1)/t(k)`` as a rational function of the symbol of ``q**k`` in
    ``powers``, or ``None``."""
    t = _expanded_powers(t, powers.variables)
    try:
        shifted = _shift_qpochhammer(t, k)
    except ValueError:
        return None
    opaque: dict[Basic, Basic] = {s: Dummy('P') for s in _symbols(t)}
    quotient = _evaluated(shifted/t, opaque)
    return _rational_in(quotient, k, powers, opaque)


def _rational_in(e: Expr, k: Symbol, powers: _Powers, opaque: dict[Basic, Basic]) -> Optional[Expr]:
    """``e`` as a rational function of the symbol ``Q`` of ``q**k``, or
    ``None`` when it is not one (``k`` or the symbols ``opaque`` stands for
    left)."""
    Q = powers.symbols[k]
    rational = cancel(powers.rational(e))
    if rational.atoms(Dummy) & set(opaque.values()):
        return None
    if rational.has(k) or rational.is_rational_function(Q) is not True:
        return None
    return rational


def q_ratio(term: ExprLike, k: Symbol, q: Symbol) -> Optional[tuple[Expr, Symbol]]:
    """``t(k+1)/t(k)`` as a rational function of ``Q = q**k`` and the
    symbol ``Q``, or ``None`` when the term is not q-hypergeometric.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qhyper import q_ratio, qpochhammer
    >>> q, k, a = symbols('q k a')
    >>> ratio, Q = q_ratio(qpochhammer(a, q, k)*q**k, k, q)
    >>> ratio
    -_Q*a*q + q
    """
    Q = Dummy('Q')
    powers = _Powers(q, [(k, Q)])
    rational = _k_ratio(to_expr(term), k, powers)
    if rational is None:
        return None
    return powers.back(rational, [Q]), Q


def normal_in(e: ExprLike, k: Symbol, q: Symbol) -> Expr:
    """``e`` as a factored rational function of ``q**k`` (the powers
    ``q**(c k + d)`` combined and split into ``(q**k)**c q**d`` first).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qhyper import normal_in
    >>> q, n, x = symbols('q n x')
    >>> normal_in((q*q**n*x + q*q**n - q**(n + 1) - q**(n + 1)*x)/(q*q**n - 1), n, q)
    0
    """
    powers = _Powers(q, [(k, Dummy('Q'))])
    rational = cancel(powers.rational(to_expr(e)))
    return powers.back(factor(rational))


def _q_power(e: Expr, q: Symbol, bound: int = 30) -> Optional[int]:
    """``n`` with ``e == q**n`` for an integer ``n`` in ``[-bound, bound]``,
    or ``None``."""
    found = _q_exponent(e, q)
    return found if found is not None and abs(found) <= bound else None


def _scaled(p: _UPoly, s: Expr) -> _UPoly:
    """``p(s Q)``."""
    return _UPoly([c*s**i for i, c in enumerate(p.c)])


def _gcd(f: _UPoly, g: _UPoly, Q: Symbol) -> _UPoly:
    """The monic gcd of two polynomials in ``Q`` over the rational
    functions of the parameters: the gcd of their numerators as
    polynomials in all the symbols (the factors free of ``Q`` are units),
    Euclid's algorithm where that fails."""
    try:
        common = gcd(cancel(f.as_expr(Q)).as_numer_denom()[0], cancel(g.as_expr(Q)).as_numer_denom()[0])
        return _UPoly.of(common, Q).monic()
    except (ValueError, TypeError, NotImplementedError, BasePolynomialError):
        return f.gcd(g)


def _q_shifts(a: _UPoly, b: _UPoly, q: Symbol, Q: Symbol, bound: int) -> Optional[list[int]]:
    """The ``j`` in ``[0, bound]`` at which ``a(Q)`` and ``b(q**j Q)`` have
    a common factor: those at which ``r(q**j Q)`` is a multiple of ``p(Q)``
    for irreducible factors ``p`` of ``a`` and ``r`` of ``b`` of one degree
    ``d`` (``q**((d - i)*j)`` from the coefficients of ``Q**i`` and
    ``Q**d``); ``None`` when they cannot be factored. The gcds of ``a`` and
    ``b(q**j Q)`` for every ``j`` took half the time of the q-Pfaff-Saalschütz
    sum (known bugs, batch 30).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qhyper import _UPoly, _q_shifts
    >>> Q, q, c = symbols('Q q c')
    >>> _q_shifts(_UPoly.of((Q - c)*(Q - 1), Q), _UPoly.of((Q - c*q**3)*(Q - q**2), Q), q, Q, 20)
    [2, 3]
    """
    try:
        parts = [[f for f, _ in factor_list(_cleared(p, Q))[1] if f.has(Q)] for p in (a, b)]
        factors = [[_UPoly.of(f, Q) for f in fs] for fs in parts]
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return None
    found: set[int] = set()
    for p in factors[0]:
        d = p.degree()
        for r in factors[1]:
            if r.degree() != d or d < 1:
                continue
            i = next((t for t in range(d) if p.c[t] != ZERO), None)
            if i is None:
                # (p is Q**d: so is r, at every j; the first j takes it out)
                if all(c == ZERO for c in r.c[:d]):
                    found.add(0)
                continue
            power = _q_exponent(cancel(r.c[i]*p.c[d]/(r.c[d]*p.c[i])), q)
            if power is None or power % (d - i) or not 0 <= power//(d - i) <= bound:
                continue
            j = power//(d - i)
            if all(cancel(r.c[t]*p.c[d] - p.c[t]*r.c[d]*q**((d - t)*j)) == ZERO for t in range(d + 1)):
                found.add(j)
    return sorted(found)


def _normal_form(num: _UPoly, den: _UPoly, q: Symbol, Q: Symbol, bound: int = 20) -> tuple[_UPoly, _UPoly, _UPoly]:
    """``a, b, c`` with ``num/den == (a/b) c(qQ)/c(Q)`` and
    ``gcd(a(Q), b(q**j Q)) = 1`` for ``0 <= j <= bound``: the gcds are
    taken at the ``j`` of :func:`_q_shifts` (every ``j`` when the
    polynomials cannot be factored)."""
    a, b, c = num, den, _UPoly([ONE])
    shifts = _q_shifts(a, b, q, Q, bound)
    for j in (range(0, bound + 1) if shifts is None else shifts):
        while True:
            g = _gcd(a, _scaled(b, q**j), Q)
            if g.degree() == 0:
                break
            a = a.quo(g)
            b = b.quo(_scaled(g, q**(-j)))
            for i in range(1, j + 1):
                c = c*_scaled(g, q**(-i))
    return a, b, c


def _valuation(p: _UPoly) -> int:
    return next(i for i, c in enumerate(p.c) if c != ZERO)


def _trailing(p: _UPoly) -> Expr:
    return p.c[_valuation(p)]


def _degree_bounds(a: _UPoly, b_shift: _UPoly, degree_c: int, valuation_c: int, q: Symbol) -> Optional[tuple[int, int]]:
    """The lowest and highest powers of ``Q`` in a Laurent polynomial
    solution ``f`` of ``a(Q) f(qQ) - b(Q/q) f(Q) = c(Q)``."""
    da, db = a.degree(), b_shift.degree()
    highs: list[int] = [degree_c - max(da, db)]
    if da == db:
        power = _q_power(b_shift.lc()/a.lc(), q)
        if power is not None:
            highs.append(power)
    va, vb = _valuation(a), _valuation(b_shift)
    lows: list[int] = [valuation_c - min(va, vb)]
    if va == vb:
        power = _q_power(_trailing(b_shift)/_trailing(a), q)
        if power is not None:
            lows.append(power)
    high, low = max(highs), min(lows)
    if high < low:
        return None
    return low, high


class QTelescoper:
    """The output of the q-Zeilberger algorithm: the coefficients
    ``a_j(q**n)`` of the recurrence and the certificate ``R`` with
    ``sum_j a_j t(n+j, k) = G(k+1) - G(k)``, ``G = R t(n, k)``."""

    def __init__(self, term: Expr, n: Symbol, k: Symbol, q: Symbol, coefficients: list[Expr], certificate: Expr) -> None:
        self.term: Final[Expr] = term
        self.n: Final[Symbol] = n
        self.k: Final[Symbol] = k
        self.q: Final[Symbol] = q
        self.coefficients: Final[list[Expr]] = coefficients
        self.certificate: Final[Expr] = certificate

    @property
    def order(self) -> int:
        return len(self.coefficients) - 1

    def recurrence(self, name: str = 'S') -> Expr:
        """The recurrence ``sum_j a_j S(n + j)``, as an expression in the
        function ``S(n)``."""
        f = Function(name)
        return add(*[a*f(self.n + j) for j, a in enumerate(self.coefficients)])

    def __repr__(self) -> str:
        return "QTelescoper(%s, %s)" % (self.coefficients, self.certificate)


def _solve_qgosper(ratio: Expr, Q: Symbol, q: Symbol, P: Expr, unknowns: list[Dummy]
                   ) -> Optional[tuple[Expr, dict[Basic, Basic]]]:
    """Solve the parametrised q-Gosper equation for the term whose ratio
    is ``ratio * P(qQ)/P(Q)``: returns the rational certificate
    ``b(Q/q) f(Q)/(c(Q) P(Q))`` and the values of the unknowns."""
    num, den = cancel(ratio).as_numer_denom()
    try:
        num_poly, den_poly = _UPoly.of(num, Q), _UPoly.of(den, Q)
        P_poly = _UPoly.of(P, Q)
    except ValueError:
        return None
    a, b, c = _normal_form(num_poly, den_poly, q, Q)
    b_shift = _scaled(b, 1/q)
    C = c*P_poly
    bounds = _degree_bounds(a, b_shift, C.degree(), _valuation(C), q)
    if bounds is None:
        return None
    low, high = bounds
    f_coefficients: list[Dummy] = [Dummy('f%d' % i) for i in range(low, high + 1)]
    f = add(*[coefficient*Q**i for i, coefficient in zip(range(low, high + 1), f_coefficients)])
    equation = expand(a.as_expr(Q)*f.subs(Q, q*Q) - b_shift.as_expr(Q)*f - C.as_expr(Q))
    # clear the negative powers
    equation = expand(equation*Q**max(0, -low))
    try:
        rows = _UPoly.of(equation, Q).c
    except ValueError:
        return None
    if unknowns:
        variables: list[Dummy] = [*f_coefficients, *unknowns]
        matrix = [[cancel(diff(row, u)) for u in variables] for row in rows]
        for vector in _nullspace(matrix, len(variables)):
            values = [cancel(v) for v in vector]
            if all(v == ZERO for v in values[len(f_coefficients):]):
                continue
            f_value = _evaluated(f, {u: v for u, v in zip(f_coefficients, values)})
            assignment: dict[Basic, Basic] = {u: v for u, v in zip(unknowns, values[len(f_coefficients):])}
            P_value = _evaluated(P, assignment)
            certificate = cancel(b_shift.as_expr(Q)*f_value/(c.as_expr(Q)*P_value))
            return certificate, assignment
        return None
    # the inhomogeneous system for the coefficients of f alone
    equations = [row for row in rows if row != ZERO]
    if not equations:
        return None
    solution = _solve_linear(equations, f_coefficients)
    if solution is None:
        return None
    # the free coefficients (a solution of the homogeneous equation) are 0,
    # in the values of the others too (where SymPy's solve left them)
    free: dict[Basic, Basic] = {u: ZERO for u in f_coefficients if u not in solution}
    values_: dict[Basic, Basic] = {u: _evaluated(solution.get(u, ZERO), free) for u in f_coefficients}
    f_value = _evaluated(f, values_)
    certificate = cancel(b_shift.as_expr(Q)*f_value/(c.as_expr(Q)*P))
    return certificate, {}


def qgosper_term(term: ExprLike, k: Symbol, q: Symbol, special_values: bool = True) -> Optional[Expr]:
    """``z(k)`` with ``z(k+1) - z(k) = term``, a q-hypergeometric term, or
    ``None`` when there is none.

    With ``special_values`` (the default) the isolated values of the
    parameters (``q`` among them) at which ``z`` is undefined get cases
    of their own, the antidifference computed again there, by Karr's
    algorithm (:func:`~sympy_extras.concrete.karr.karr_term`) at a value
    of ``q``; the cases without a closed form are left out.

    Examples
    ========

    >>> import sympy_extras.interop  # the cases of the parameters go through SymPy
    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qhyper import qgosper_term
    >>> q, k = symbols('q k')
    >>> qgosper_term(q**k, k, q)
    Piecewise((k, Eq(q, 1)), (q**k/(q - 1), True))
    >>> qgosper_term(q**k, k, q, special_values=False)
    q**k/(q - 1)
    """
    t = to_expr(term)
    Q = Dummy('Q')
    powers = _Powers(q, [(k, Q)])
    ratio = _k_ratio(t, k, powers)
    if ratio is None:
        raise ValueError("%s is not q-hypergeometric in %s" % (t, k))
    solved = _solve_qgosper(ratio, Q, q, ONE, [])
    if solved is None:
        return None
    certificate, _ = solved
    z = powers.back(certificate)*t
    # SymPy's is_rational_function(q**k) holds for every expression but nan and zoo
    if not isinstance(z, (NaN, ComplexInfinity)):
        z = factor(z)
    if not special_values:
        return z

    def at_point(point: SumPoint) -> Optional[Expr]:
        at_term = _evaluated(t, _rule(point))
        if q in point:
            return karr_term(at_term, k)
        return qgosper_term(at_term, k, q)

    return _with_special_values(z, t, [k], [], at_point, keep_unevaluated=False)


def qgosper_sum(term: ExprLike, limits: Sequence[ExprLike], q: Symbol,
                special_values: bool = True) -> Optional[Expr]:
    """``sum_{k=lo}^{hi} term`` in closed form by the q-Gosper algorithm,
    or ``None``.

    With ``special_values`` (the default) the isolated values of the
    parameters of the term (``q`` among them) at which the closed form
    is undefined get cases of their own, the sum computed again there,
    by :func:`~sympy_extras.concrete.karr.summation` at a value of ``q``
    (``q = 1``, where the q-analogue becomes an ordinary sum); the cases
    without a closed form are left out.

    Examples
    ========

    >>> import sympy_extras.interop  # the cases of the parameters go through SymPy
    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.polytools import factor
    >>> from sympy_extras.concrete.qhyper import qgosper_sum
    >>> q, k, n = symbols('q k n')
    >>> factor(qgosper_sum(q**k, (k, 0, n), q, special_values=False))
    (q**(n + 1) - 1)/(q - 1)
    >>> qgosper_sum(q**(2*k), (k, 0, n), q)
    Piecewise((n + 1, Eq(q, -1) | Eq(q, 1)), (q**(2*n + 2)/((q - 1)*(q + 1)) - 1/((q - 1)*(q + 1)), True))
    """
    if len(limits) != 3:
        raise ValueError("the limits of a sum are (k, lo, hi), not %s" % (limits,))
    k_, lo_, hi_ = limits
    k = k_ if isinstance(k_, Symbol) else Symbol(str(k_))
    lo, hi = to_expr(lo_), to_expr(hi_)
    t = to_expr(term)
    z = qgosper_term(t, k, q, special_values=False)
    if z is None:
        return None
    value = _expr(z.subs(k, hi + 1)) - _expr(z.subs(k, lo))
    if value.has(NaN, ComplexInfinity):
        # an antidifference undefined at a limit (the bug: nan was
        # returned as the sum of qbinomial(k, 2, q)*q**k from k = 0, the
        # symbol (q; q)_{k - 2} infinite at k = 0)
        return None
    if not special_values:
        return value

    def at_point(point: SumPoint) -> Optional[Expr]:
        at_term = _evaluated(t, _rule(point))
        if q in point:
            return summation(at_term, (k, lo, hi))
        return qgosper_sum(at_term, (k, lo, hi), q)

    return _with_special_values(value, t, [k], [lo, hi], at_point, keep_unevaluated=False)


def qzeilberger(term: ExprLike, n: Symbol, k: Symbol, q: Symbol, max_order: int = 3) -> Optional[QTelescoper]:
    """The q-Zeilberger algorithm: a q-recurrence in ``n`` for
    ``sum_k term`` with its certificate, of order at most ``max_order``.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qhyper import qzeilberger, qbinomial
    >>> q, k, n, x = symbols('q k n x')
    >>> Z = qzeilberger(qbinomial(n, k, q)*q**(k*(k - 1)/2)*x**k, n, k, q)   # the q-binomial theorem
    >>> Z.coefficients
    [-q**n*x - 1, 1]
    """
    t = to_expr(term)
    Q, N = Dummy('Q'), Dummy('N')
    powers = _Powers(q, [(k, Q), (n, N)])
    ratio = _k_ratio(t, k, powers)
    if ratio is None:
        raise ValueError("%s is not q-hypergeometric in %s" % (t, k))
    ratios: list[Expr] = []
    for j in range(max_order + 1):
        shifted = _expr(t.subs(n, n + j))
        pair = _ratio_in_Q(shifted, t, k, powers)
        if pair is None:
            raise ValueError("%s is not q-hypergeometric in %s" % (t, n))
        ratios.append(pair)
    for J in range(1, max_order + 1):
        unknowns: list[Dummy] = [Dummy('a%d' % j) for j in range(J + 1)]
        denominators = [r.as_numer_denom()[1] for r in ratios[:J + 1]]
        D = lcm_list(denominators)
        P = expand(add(*[u*cancel(r*D) for u, r in zip(unknowns, ratios[:J + 1])]))
        solved = _solve_qgosper(cancel(ratio*D/_expr(D.subs(Q, q*Q))), Q, q, P, unknowns)
        if solved is None:
            continue
        certificate, assignment = solved
        coefficients = [normal_in(powers.back(_expr(assignment[u])), n, q) for u in unknowns]
        # G = certificate * T = certificate * P/D * t
        R = cancel(certificate*_evaluated(P, assignment)/D)
        return QTelescoper(t, n, k, q, coefficients, powers.back(R))
    return None


def _ratio_in_Q(f: Expr, g: Expr, k: Symbol, powers: _Powers) -> Optional[Expr]:
    """``f/g`` as a rational function of ``Q = q**k`` (the q-Pochhammer
    symbols cancelled through their shift rules: ``(a q**j; q)_{m + s}``
    through ``(a; q)_m``)."""
    f, g = _expanded_powers(f, powers.variables), _expanded_powers(g, powers.variables)
    bases = _symbols(g)
    opaque: dict[Basic, Basic] = {s: Dummy('P') for s in bases}
    replacements: dict[Basic, Basic] = {}
    for symbol in _symbols(f):
        if symbol in opaque:
            continue
        a, qq, m = _arguments(symbol)
        for base in bases:
            a2, qq2, m2 = _arguments(base)
            step = expand(m - m2)
            if qq2 != qq or not isinstance(step, Integer):
                continue
            j = 0 if a == a2 else _q_exponent(a/a2, qq)
            if j is None:
                continue
            replacements[symbol] = _shifted_symbol(base, j, step.p)
            break
    f_ = _evaluated(f, replacements)
    return _rational_in(_evaluated(f_/g, opaque), k, powers, opaque)
