"""Tractable forms of special functions for Gruntz's algorithm.

Gruntz's algorithm (:mod:`sympy_extras.core.gruntz`) puts a function which
has no tractable form (a form in exponentials, logarithms and functions
varying as powers) in the comparability class of its argument: it must
vary at most as a power of its argument where the argument goes. The
functions here grow or decay exponentially in an argument going to
infinity, and are written there as an exponential times a helper function
tending to a constant (as SymPy writes ``erf(z) = 1 - _erfs(z)*exp(-z**2)``):

* the Lerch transcendent and the functions it contains, as the order ``s``
  goes to ``+oo`` with ``z`` and ``a > 0`` fixed: ``lerchphi(z, s, a) =
  a**(-s) + z*(a + 1)**(-s) + z**2*(a + 2)**(-s)*_lerchs(z, s, a + 2)``,
  ``_lerchs(z, s, b) = b**s*lerchphi(z, s, b)`` tending to 1 (the series
  ``sum(z**k*(1 + k/b)**(-s))``, DLMF 25.14.1, its terms ``k >= 1`` going
  to 0 faster than any power of ``1/s``); ``zeta(s, a) = lerchphi(1, s,
  a)`` (DLMF 25.11.1), ``dirichlet_eta(s, a) = lerchphi(-1, s, a)``,
  ``polylog(s, z) = z*lerchphi(z, s, 1)`` (DLMF 25.14.3). For a fixed
  ``z`` off ``(1, oo)``: the integral ``lerchphi(z, s, a) = 1/gamma(s)*
  int_0^oo t**(s - 1)*exp(-a*t)/(1 - z*exp(-t)) dt`` (DLMF 25.14.5) has
  the same expansion as ``s`` goes to ``oo``, the weight concentrating at
  ``t = s/a``.

A helper whose argument goes to infinity in a sum of the same class as the
variable of the expansion (``_lerchs(log(x), ...)``, whose terms ``(1 +
k/b)**(-log(x))`` are powers of ``x``) is still a constant to the leading
term: its expansion ``1 + O(w**n)`` makes a difference with 1 vanish to
every order, and the limit stays unevaluated, never wrong.

References
==========

.. [1] F. W. J. Olver et al. (eds.), *NIST Digital Library of Mathematical
       Functions*, https://dlmf.nist.gov, chapter 25.
.. [2] D. Gruntz, *On Computing Limits in a Symbolic Manipulation
       System*, PhD thesis, ETH Zurich, 1996, chapter 5 (the tractable
       forms of the special functions).
"""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import Infinity, Integer, oo
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Symbol

__all__ = ['TractableHelper', 'LerchTail', 'lerchs', 'UpperGammaTail', 'uppergammas', 'IncompleteGammaShifted',
           'gammashift', 'IncompleteGammaTail', 'gammatail', 'StruveTail', 'struve_tail', 'ConfluentTail',
           'confluent_tail', 'tractable_at_infinity', 'unbounded_order']

ONE = Integer(1)
MINUS_ONE = Integer(-1)


class TractableHelper(DefinedFunction):
    """A helper function of a tractable form: it varies as a power of its
    arguments where they go, and is written back by
    :meth:`rewrite_intractable` once the limit is found."""

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """The helper in the functions it stands for."""
        raise NotImplementedError

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


class LerchTail(TractableHelper):
    """``_lerchs(z, s, b) = b**s*lerchphi(z, s, b)``, the tail of the
    Lerch series as the order ``s`` goes to ``+oo`` (it tends to 1 there),
    unevaluated (``lerchs`` evaluates)."""

    function_name = '_lerchs'
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    def _to_infinity(self, x: Symbol) -> bool:
        """Whether the order goes to ``+oo`` as ``x`` goes to 0."""
        s = self._args[1]
        if not s.has(x) or self._args[0].has(x) or self._args[2].has(x):
            return False
        return isinstance(s.limit(x, Integer(0)), Infinity)

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        if self._to_infinity(x):
            return ONE
        return self.rewrite_intractable(self._args).as_leading_term(x, logx=logx, cdir=cdir)

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.order import order
        if self._to_infinity(x):
            # the terms k >= 1, (1 + k/b)**(-s), vanish faster than any power of 1/s
            return add(ONE, order(pow(x, Integer(n)), x))
        return self.rewrite_intractable(self._args)._eval_nseries(x, n, logx, cdir)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.order import order
        if isinstance(args0[1], Infinity):
            return add(ONE, order(pow(x, Integer(n)), x))
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def fdiff(self, argindex: int) -> Expr:
        from sympy_extras.core.symbol import Dummy
        t = Dummy('t')
        args = list(self._args)
        args[argindex - 1] = t
        rule: dict[Basic, Basic] = {t: self._args[argindex - 1]}
        return self.rewrite_intractable(tuple(args)).diff(t).xreplace(rule)

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """``b**s*lerchphi(z, s, b)``."""
        from .zeta_functions import lerchphi
        z, s, b = args
        return mul(pow(b, s), lerchphi(z, s, b))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        from .zeta_functions import _lerchphi_value
        z, s, b = values
        try:
            return mpmath.mpc(mpmath.power(b, s) * _lerchphi_value(z, s, b))
        except (ValueError, ZeroDivisionError):
            return None


def lerchs(z: ExprLike, s: ExprLike, b: ExprLike) -> Expr:
    """``_lerchs(z, s, b)``, evaluated."""
    return LerchTail.apply(to_expr(z), to_expr(s), to_expr(b))


class _AtInfinity(TractableHelper):
    """A helper of an argument ``z`` (the last one) going to ``oo``, with
    fixed parameters: its asymptotic series there
    (:meth:`asymptotic_terms`), elsewhere the functions it stands for."""

    def _to_infinity(self, x: Symbol) -> bool:
        """Whether the last argument goes to ``oo`` as ``x`` goes to 0 and
        the others are free of ``x``."""
        z = self._args[-1]
        if not z.has(x) or any(a.has(x) for a in self._args[:-1]):
            return False
        return isinstance(z.limit(x, Integer(0)), Infinity)

    def asymptotic_terms(self, z: Expr, n: int) -> list[Expr]:
        """The first ``n`` terms of the asymptotic series in ``1/z``."""
        raise NotImplementedError

    def remainder(self, z: Expr, n: int) -> Expr:
        """The order of the remainder after ``n`` terms, a power of ``z``."""
        raise NotImplementedError

    def _series_at_infinity(self, x: Symbol, n: int, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.order import order
        z = self._args[-1]
        terms = add(*self.asymptotic_terms(z, n))
        return add(terms._eval_nseries(x, n, logx, Integer(0)), order(self.remainder(z, n), x))

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        if self._to_infinity(x):
            # (the first term which is not zero: those of the Struve functions of a half-integer order vanish)
            for term in self.asymptotic_terms(self._args[-1], 8):
                if term.is_zero is not True:
                    return term.as_leading_term(x, logx=logx, cdir=cdir)
            raise NotImplementedError('no leading term of %s' % (self,))
        return self.rewrite_intractable(self._args).as_leading_term(x, logx=logx, cdir=cdir)

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        if self._to_infinity(x):
            return self._series_at_infinity(x, n, logx)
        return self.rewrite_intractable(self._args)._eval_nseries(x, n, logx, cdir)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        if isinstance(args0[-1], Infinity) and not any(a.has(x) for a in self._args[:-1]):
            return self._series_at_infinity(x, n, logx)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def fdiff(self, argindex: int) -> Expr:
        from sympy_extras.core.symbol import Dummy
        t = Dummy('t')
        args = list(self._args)
        args[argindex - 1] = t
        rule: dict[Basic, Basic] = {t: self._args[argindex - 1]}
        return self.rewrite_intractable(tuple(args)).diff(t).xreplace(rule)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        from sympy_extras.core.evalf import mpf_to_fraction, numeric_value
        from sympy_extras.core.numbers import Float
        # (Float of an mpf raised TypeError: the exact binary value instead;
        # series round, task GR)
        args = tuple(Float(mpf_to_fraction(v.real)) if v.imag == 0 else None for v in values)
        exprs = [a for a in args if a is not None]
        if len(exprs) != len(args):
            return None
        return numeric_value(self.rewrite_intractable(tuple(exprs)), mpmath.mp.prec)


class UpperGammaTail(_AtInfinity):
    """``_uppergammas(a, z) = z**(1 - a)*exp(z)*uppergamma(a, z)``, which
    tends to 1 as ``z`` goes to ``oo`` (DLMF 8.11.2: the series of
    ``(a - 1)*(a - 2)*...*(a - k)/z**k``), unevaluated (``uppergammas``
    evaluates)."""

    function_name = '_uppergammas'
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    def asymptotic_terms(self, z: Expr, n: int) -> list[Expr]:
        a = self._args[0]
        terms: list[Expr] = []
        u: Expr = ONE
        for k in range(n):
            terms.append(mul(u, pow(z, Integer(-k))))
            u = mul(u, add(a, Integer(-k - 1)))
        return terms

    def remainder(self, z: Expr, n: int) -> Expr:
        return pow(z, Integer(-n))

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """``z**(1 - a)*exp(z)*uppergamma(a, z)``."""
        from sympy_extras.functions.elementary.exponential import exp
        from .gamma_functions import uppergamma
        a, z = args
        return mul(pow(z, add(ONE, mul(MINUS_ONE, a))), exp(z), uppergamma(a, z))


def uppergammas(a: ExprLike, z: ExprLike) -> Expr:
    """``_uppergammas(a, z)``, evaluated."""
    return UpperGammaTail.apply(to_expr(a), to_expr(z))


class IncompleteGammaShifted(_AtInfinity):
    """``_gammashift(kind, d, z) = z**(1/2 - a)*exp(z)*uppergamma(a, z)``
    with ``a = z - d`` (``kind = 0``), or the same with ``lowergamma``
    (``kind = 1``), for a fixed ``d``: it tends to ``sqrt(pi/2)`` as ``z``
    goes to ``oo``, with the expansion in powers of ``1/sqrt(z)`` of Temme's
    transition region
    (:func:`~sympy_extras.functions.special._incomplete_gamma_uniform.transition_body`;
    DLMF 8.11.12 at ``d = 0``), unevaluated (``gammashift`` evaluates;
    gaps round, task LS). The power of the argument, not of the order, is
    taken out: two functions of one argument have one exponential and power
    in front."""

    function_name = '_gammashift'
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    def _series_at_infinity(self, x: Symbol, n: int, logx: Optional[Expr]) -> Expr:
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.functions.elementary.exponential import exp, log
        from ._incomplete_gamma_uniform import transition_body
        kind, d, z = self._args
        a = add(z, mul(MINUS_ONE, d))
        # a**(a - 1/2)*exp(-a) = z**(a - 1/2)*exp(-z)*scale
        scale = exp(add(mul(add(a, Integer(-1) / Integer(2)), log(div(a, z))), d))
        found = transition_body(kind == ONE, a, z, x, n, logx, scale)
        if found is None:
            raise PoleError('no expansion of %s' % (self,))
        return found

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.numbers import pi
        from sympy_extras.core.power import sqrt
        if self._to_infinity(x):
            return sqrt(div(pi, Integer(2)))
        return self.rewrite_intractable(self._args).as_leading_term(x, logx=logx, cdir=cdir)

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """``z**(1/2 - a)*exp(z)*uppergamma(a, z)`` (or ``lowergamma``),
        ``a = z - d``."""
        from sympy_extras.functions.elementary.exponential import exp
        from .gamma_functions import lowergamma, uppergamma
        kind, d, z = args
        a = add(z, mul(MINUS_ONE, d))
        f = lowergamma if kind == ONE else uppergamma
        return mul(pow(z, add(Integer(1) / Integer(2), mul(MINUS_ONE, a))), exp(z), f(a, z))


def gammashift(kind: int, d: ExprLike, z: ExprLike) -> Expr:
    """``_gammashift(kind, d, z)``, evaluated."""
    return IncompleteGammaShifted.apply(Integer(kind), to_expr(d), to_expr(z))


class IncompleteGammaTail(_AtInfinity):
    """``_gammatail(lam, a) = (lam - 1)*a*(lam*a)**(-a)*exp(lam*a)*
    uppergamma(a, lam*a)`` for a fixed ``lam > 1``, and ``-(lam - 1)*a*
    (lam*a)**(-a)*exp(lam*a)*lowergamma(a, lam*a)`` for a fixed ``0 < lam
    < 1``: it tends to 1 as ``a`` goes to ``oo``, with the series of
    ``(-1)**k*b_k(lam)/((lam - 1)**(2*k)*a**k)`` (DLMF 8.11.6, 8.11.7),
    unevaluated (``gammatail`` evaluates; gaps round, task LS)."""

    function_name = '_gammatail'
    nargs = frozenset({2})
    call_nargs = frozenset({2})

    def asymptotic_terms(self, z: Expr, n: int) -> list[Expr]:
        from sympy_extras.core.numbers import number_from_fraction
        from ._incomplete_gamma_uniform import tail_polynomials
        lam = self._args[0]
        square = pow(add(lam, MINUS_ONE), Integer(2))
        terms: list[Expr] = []
        for k, b in enumerate(tail_polynomials(n)):
            value = add(*[mul(number_from_fraction(c), pow(lam, Integer(i))) for i, c in enumerate(b)])
            terms.append(mul(pow(MINUS_ONE, Integer(k)), value, pow(mul(square, z), Integer(-k))))
        return terms

    def remainder(self, z: Expr, n: int) -> Expr:
        return pow(z, Integer(-n))

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """``(lam - 1)*a*(lam*a)**(-a)*exp(lam*a)`` times ``uppergamma(a,
        lam*a)`` or ``-lowergamma(a, lam*a)``."""
        from sympy_extras.functions.elementary.exponential import exp
        from .gamma_functions import lowergamma, uppergamma
        lam, a = args
        z = mul(lam, a)
        factor = mul(add(lam, MINUS_ONE), a, pow(z, mul(MINUS_ONE, a)), exp(z))
        if add(lam, MINUS_ONE).is_negative is True:
            return mul(MINUS_ONE, factor, lowergamma(a, z))
        return mul(factor, uppergamma(a, z))


def gammatail(lam: ExprLike, a: ExprLike) -> Expr:
    """``_gammatail(lam, a)``, evaluated."""
    return IncompleteGammaTail.apply(to_expr(lam), to_expr(a))


def _both_arguments_form(lower: bool, a: Expr, z: Expr, limitvar: Symbol) -> Optional[Expr]:
    """The tractable form of ``uppergamma(a, z)`` (``lowergamma`` with
    ``lower``) where ``a`` and ``z`` go to ``+oo`` together: ``z**(a -
    1/2)*exp(-z)*_gammashift(kind, d, z)`` for ``z = a + d`` with a fixed
    ``d``; ``z**a*exp(-z)/(z - a)*_gammatail(lam, a)`` (and ``gamma(a)``
    minus or plus it, DLMF 8.2.3) for ``z = lam*a`` with a fixed ``lam >
    0`` other than 1; ``None`` otherwise (the helper of a function of two
    moving arguments has no place in Gruntz's comparability classes)."""
    from sympy_extras.core.numbers import Rational
    from sympy_extras.core.rewriting import rewrite_tractable
    from sympy_extras.functions.elementary.exponential import exp
    from .gamma_functions import gamma
    if a.is_extended_real is not True or z.is_extended_real is not True \
            or not isinstance(_argument_to_infinity(a, limitvar), Infinity) \
            or not isinstance(_argument_to_infinity(z, limitvar), Infinity):
        return None
    d = add(z, mul(MINUS_ONE, a))
    if not d.has(limitvar):
        half = Rational(1, 2)
        return mul(pow(z, add(a, mul(MINUS_ONE, half))), exp(mul(MINUS_ONE, z)), gammashift(int(lower), d, z))
    lam = div(z, a)
    if lam.has(limitvar) or lam.is_positive is not True:
        return None
    below = add(lam, MINUS_ONE).is_negative
    if below is None or add(lam, MINUS_ONE).is_zero is not False:
        return None
    tail = div(mul(pow(z, a), exp(mul(MINUS_ONE, z)), gammatail(lam, a)), d)
    if lower == below:
        # uppergamma above a, lowergamma below: the tail itself (with its sign, DLMF 8.11.6)
        return mul(MINUS_ONE, tail) if lower else tail
    complete = rewrite_tractable(gamma(a), limitvar)
    if not isinstance(complete, Expr):
        return None
    return add(complete, mul(MINUS_ONE, tail)) if lower else add(complete, tail)


def _lerch_terms(z: Expr, s: Expr, a: Expr) -> Expr:
    """``a**(-s) + z*(a + 1)**(-s) + z**2*(a + 2)**(-s)*_lerchs(z, s, a + 2)``."""
    minus_s = mul(MINUS_ONE, s)
    head = add(pow(a, minus_s), mul(z, pow(add(a, ONE), minus_s)))
    return add(head, mul(pow(z, Integer(2)), pow(add(a, Integer(2)), minus_s), lerchs(z, s, add(a, Integer(2)))))


def _fixed_argument(z: Expr, limitvar: Symbol) -> bool:
    """Whether ``z`` is free of the variable and off the cut ``(1, oo)``:
    real and at most 1, or of modulus at most 1."""
    from sympy_extras.core.add import sub
    from sympy_extras.functions.elementary.complexes import abs_
    if z.has(limitvar):
        return False
    if z.is_extended_real is True and sub(z, ONE).is_nonpositive is True:
        return True
    return z.is_number and sub(abs_(z), ONE).is_nonpositive is True


def _order_to_infinity(s: Expr, limitvar: Symbol) -> bool:
    """Whether the order ``s`` goes to ``+oo`` (its real part does: the
    limit is ``oo``)."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import limit
    if not s.has(limitvar):
        return False
    try:
        return isinstance(limit(s, limitvar, oo), Infinity)
    except (NotImplementedError, PoleError, ValueError):
        return False


class StruveTail(_AtInfinity):
    """``_struvek(nu, z) = struveh(nu, z) - bessely(nu, z)`` (``modified =
    0``) and ``_struvem(nu, z) = struvel(nu, z) - besseli(nu, z)``
    (``modified = 1``), which vary as powers of ``z`` as ``z`` goes to
    ``oo``: the series of ``(+-1)**(k + 1)*gamma(k + 1/2)*(z/2)**(nu - 2*k
    - 1)/(pi*gamma(nu + 1/2 - k))`` (DLMF 11.6.1, 11.6.2, 11.2.5, 11.2.6),
    unevaluated (``struvek``, ``struvem`` evaluate). The order is a
    rational number."""

    function_name = '_struvetail'
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    def asymptotic_terms(self, z: Expr, n: int) -> list[Expr]:
        from sympy_extras.core.numbers import pi
        from .gamma_functions import gamma
        modified, nu = self._args[0], self._args[1]
        half = Integer(1) / Integer(2)
        terms: list[Expr] = []
        for k in range(n):
            denominator = add(nu, half, Integer(-k))
            if denominator.is_integer is True and denominator.is_nonpositive is True:
                terms.append(Integer(0))  # 1/gamma at a pole
                continue
            sign: Expr = pow(MINUS_ONE, Integer(k + 1)) if modified == ONE else ONE
            terms.append(mul(sign, gamma(add(Integer(k), half)), pow(mul(z, half), add(nu, Integer(-2 * k - 1))),
                             pow(mul(pi, gamma(denominator)), MINUS_ONE)))
        return terms

    def remainder(self, z: Expr, n: int) -> Expr:
        return pow(z, add(self._args[1], Integer(-2 * n - 1)))

    def _at_gruntz_variable(self, x: Symbol, logx: Optional[Expr]) -> Optional[Expr]:
        """The value at ``x = 0`` of the argument when it has the symbol of
        ``logx`` in it (Gruntz's ``X``, which stands for ``-log(w)``:
        ``X - w``), ``None`` otherwise."""
        z = self._args[2]
        if logx is None or not z.has(x) or self._args[1].has(x):
            return None
        at = z.limit(x, Integer(0))
        return at if at.free_symbols & logx.free_symbols and at.is_finite is not False else None

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        # an argument X - w in Gruntz's algorithm: the helper at X, which varies as a power of X; written out,
        # the functions it stands for (struvel(0, X) - besseli(0, X) and their derivatives), which vary as
        # exp(X), were coefficients of the series in w, and the limit of x**2*exp(x)*(f(x - exp(-x)) - f(x))
        # for f = struvel(0, x) - besseli(0, x), -2/pi, was left unevaluated (known bugs, batch 39)
        at = self._at_gruntz_variable(x, logx)
        if at is not None:
            return StruveTail(self._args[0], self._args[1], at)
        return _AtInfinity._eval_as_leading_term(self, x, logx, cdir)

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        # (there the Taylor series in w, whose coefficients, the derivatives of the helper at X, are helpers
        # again: see fdiff)
        if self._at_gruntz_variable(x, logx) is not None:
            return DefinedFunction._eval_nseries(self, x, n, logx, cdir)
        return _AtInfinity._eval_nseries(self, x, n, logx, cdir)

    def fdiff(self, argindex: int) -> Expr:
        """The derivative in the argument, a helper again: ``f'(nu, z) =
        f(nu - 1, z) - nu/z*f(nu, z)``, as the Struve functions (DLMF 11.4.23,
        11.4.24) and the Bessel functions ``Y`` and ``I`` (DLMF 10.6.2,
        10.29.2) have it."""
        if argindex != 3:
            return _AtInfinity.fdiff(self, argindex)
        modified, nu, z = self._args
        return add(StruveTail.apply(modified, add(nu, MINUS_ONE), z), mul(MINUS_ONE, nu, pow(z, MINUS_ONE), self))

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """``struveh(nu, z) - bessely(nu, z)`` or ``struvel(nu, z) -
        besseli(nu, z)``."""
        from .bessel import besseli, bessely
        from .struve import struveh, struvel
        modified, nu, z = args
        if modified == ONE:
            return add(struvel(nu, z), mul(MINUS_ONE, besseli(nu, z)))
        return add(struveh(nu, z), mul(MINUS_ONE, bessely(nu, z)))


def struve_tail(modified: int, nu: ExprLike, z: ExprLike) -> Expr:
    """``_struvetail(modified, nu, z)``, evaluated."""
    return StruveTail.apply(Integer(modified), to_expr(nu), to_expr(z))


class ConfluentTail(_AtInfinity):
    """The power-like factors of functions which are an exponential times
    a power series in ``1/z`` as a real ``z`` goes to ``oo`` (series round,
    task AS2), unevaluated (``confluent_tail`` evaluates):

    * ``kind = 0``: ``exp(z/2)*whitw(a, b, z) ~ z**a*sum((1/2 + b - a)_j*(1/2
      - b - a)_j*(-z)**(-j)/j!)`` ([DLMF]_ 13.19.3);
    * ``kind = 1``: ``exp(z**2/4)*pcfd(a, z) ~ z**a*sum((-1)**j*(-a)_(2j)/
      (j!*(2*z**2)**j))`` ([DLMF]_ 12.9.1), ``b = 0``;
    * ``kind = 2``, ``3``: ``exp(-+I*z)*hankel1(a, z)``, ``exp(+-I*z)*hankel2(a,
      z) ~ sqrt(2/(pi*z))*exp(-+I*(a*pi/2 + pi/4))*sum((+-I)**j*a_j(a)*z**(-j))``
      ([DLMF]_ 10.17.5, 10.17.6), ``b = 0``.

    .. [DLMF] NIST Digital Library of Mathematical Functions, 10.17, 12.9,
       13.19."""

    function_name = '_confluenttail'
    nargs = frozenset({4})
    call_nargs = frozenset({4})

    def _kind(self) -> int:
        kind = self._args[0]
        assert isinstance(kind, Integer)
        return kind.p

    def asymptotic_terms(self, z: Expr, n: int) -> list[Expr]:
        from math import factorial
        from sympy_extras.core.numbers import I, Rational, pi
        from sympy_extras.core.power import sqrt
        from sympy_extras.functions.combinatorial.factorials import rf
        from sympy_extras.functions.elementary.exponential import exp
        from ._bessel_asymptotics import hankel_coefficient
        kind, a, b = self._kind(), self._args[1], self._args[2]
        half = Rational(1, 2)
        terms: list[Expr] = []
        for j in range(n):
            if kind == 0:
                c = mul(rf(add(half, b, mul(MINUS_ONE, a)), Integer(j)), rf(add(half, mul(MINUS_ONE, b), mul(MINUS_ONE, a)),
                                                                               Integer(j)))
                terms.append(mul(c, Rational((-1)**j, factorial(j)), pow(z, add(a, Integer(-j)))))
            elif kind == 1:
                c = rf(mul(MINUS_ONE, a), Integer(2*j))
                terms.append(mul(c, Rational((-1)**j, factorial(j)*2**j), pow(z, add(a, Integer(-2*j)))))
            else:
                sign = 1 if kind == 2 else -1
                phase = exp(mul(Integer(-sign), I, add(mul(a, pi, half), mul(pi, Rational(1, 4)))))
                terms.append(mul(sqrt(div(Integer(2), pi)), phase, pow(mul(Integer(sign), I), Integer(j)),
                                 hankel_coefficient(a, j), pow(z, add(Rational(-1, 2), Integer(-j)))))
        return terms

    def remainder(self, z: Expr, n: int) -> Expr:
        from sympy_extras.core.numbers import Rational
        kind, a = self._kind(), self._args[1]
        if kind == 0:
            return pow(z, add(a, Integer(-n)))
        if kind == 1:
            return pow(z, add(a, Integer(-2*n)))
        return pow(z, add(Rational(-1, 2), Integer(-n)))

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """The function times its exponential (see the class)."""
        from sympy_extras.core.numbers import I
        from sympy_extras.functions.elementary.exponential import exp
        from .bessel import hankel1, hankel2
        from .parabolic_cylinder import pcfd
        from .whittaker import whitw
        kind_expr, a, b, z = args
        kind = kind_expr.p if isinstance(kind_expr, Integer) else -1
        if kind == 0:
            return mul(exp(div(z, Integer(2))), whitw(a, b, z))
        if kind == 1:
            return mul(exp(div(pow(z, Integer(2)), Integer(4))), pcfd(a, z))
        if kind == 2:
            return mul(exp(mul(MINUS_ONE, I, z)), hankel1(a, z))
        return mul(exp(mul(I, z)), hankel2(a, z))


def confluent_tail(kind: int, a: ExprLike, b: ExprLike, z: ExprLike) -> Expr:
    """``_confluenttail(kind, a, b, z)``, evaluated."""
    return ConfluentTail.apply(Integer(kind), to_expr(a), to_expr(b), to_expr(z))


def _confluent_form(e: Expr, args: list[Expr], limitvar: Symbol) -> Optional[Expr]:
    """``whitw(k, m, z) = exp(-z/2)*_confluenttail(0, k, m, z)``, ``pcfd(nu, z) =
    exp(-z**2/4)*_confluenttail(1, nu, 0, z)``, ``hankel1(nu, z) =
    exp(I*z)*_confluenttail(2, nu, 0, z)``, ``hankel2(nu, z) =
    exp(-I*z)*_confluenttail(3, nu, 0, z)`` at a real argument going to
    ``oo``, the parameters fixed; ``None`` elsewhere."""
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.exponential import exp
    from .bessel import Hankel1, Hankel2
    from .parabolic_cylinder import ParabolicCylinderD
    from .whittaker import WhittakerW
    if not isinstance(e, (WhittakerW, ParabolicCylinderD, Hankel1, Hankel2)):
        return None
    z = args[-1]
    if any(a.has(limitvar) for a in args[:-1]) or z.is_extended_real is not True \
            or not isinstance(_argument_to_infinity(z, limitvar), Infinity):
        return None
    if isinstance(e, WhittakerW):
        return mul(exp(mul(Integer(-1) / Integer(2), z)), confluent_tail(0, args[0], args[1], z))
    if isinstance(e, ParabolicCylinderD):
        return mul(exp(mul(Integer(-1) / Integer(4), pow(z, Integer(2)))), confluent_tail(1, args[0], Integer(0), z))
    if isinstance(e, Hankel1):
        return mul(exp(mul(I, z)), confluent_tail(2, args[0], Integer(0), z))
    return mul(exp(mul(MINUS_ONE, I, z)), confluent_tail(3, args[0], Integer(0), z))


def _struve_form(e: Expr, args: list[Expr], limitvar: Symbol) -> Optional[Expr]:
    """``struveh(nu, z) = bessely(nu, z) + _struvek(nu, z)`` and
    ``struvel(nu, z) = besseli(nu, z) + _struvem(nu, z)`` (the modified
    Bessel function in its tractable form) at a real argument going to
    ``oo``, for a rational order; ``None`` elsewhere."""
    from sympy_extras.core.numbers import Rational
    from sympy_extras.core.rewriting import rewrite_tractable
    from .bessel import besseli, bessely
    from .struve import StruveH, StruveL
    if not isinstance(e, (StruveH, StruveL)):
        return None
    nu, z = args
    if not isinstance(nu, Rational) or z.is_extended_real is not True \
            or not isinstance(_argument_to_infinity(z, limitvar), Infinity):
        return None
    if isinstance(e, StruveH):
        return add(bessely(nu, z), struve_tail(0, nu, z))
    modified = rewrite_tractable(besseli(nu, z), limitvar)
    return add(modified, struve_tail(1, nu, z)) if isinstance(modified, Expr) else None


def _argument_to_infinity(z: Expr, limitvar: Symbol) -> Optional[Expr]:
    """The limit of ``z`` at ``limitvar = oo`` when it is ``oo`` or
    ``-oo``; ``None`` otherwise."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import limit
    from sympy_extras.core.numbers import NegativeInfinity
    if not z.has(limitvar):
        return None
    try:
        found = limit(z, limitvar, oo)
    except (NotImplementedError, PoleError, ValueError):
        return None
    return found if isinstance(found, (Infinity, NegativeInfinity)) else None


def _incomplete_gamma_form(e: Expr, args: list[Expr], limitvar: Symbol) -> Optional[Expr]:
    """``uppergamma(a, z) = exp(-z)*z**(a - 1)*_uppergammas(a, z)``,
    ``lowergamma(a, z) = gamma(a) - uppergamma(a, z)`` and ``expint(nu, z)
    = z**(nu - 1)*uppergamma(1 - nu, z)`` (DLMF 8.19.1) at an argument
    ``z`` going to ``oo``, the parameter fixed; ``None`` elsewhere."""
    from sympy_extras.functions.elementary.exponential import exp
    from .error_functions import Expint
    from .gamma_functions import LowerGamma, UpperGamma, gamma
    if not isinstance(e, (LowerGamma, UpperGamma, Expint)):
        return None
    a, z = args
    if a.has(limitvar) and z.has(limitvar) and not isinstance(e, Expint):
        return _both_arguments_form(isinstance(e, LowerGamma), a, z, limitvar)
    if a.has(limitvar) or not isinstance(_argument_to_infinity(z, limitvar), Infinity):
        return None
    if isinstance(e, Expint):
        return mul(exp(mul(MINUS_ONE, z)), pow(z, MINUS_ONE), uppergammas(add(ONE, mul(MINUS_ONE, a)), z))
    upper = mul(exp(mul(MINUS_ONE, z)), pow(z, add(a, MINUS_ONE)), uppergammas(a, z))
    if isinstance(e, UpperGamma):
        return upper
    if a.is_integer is True and a.is_nonpositive is True or a.is_integer is not False and a.is_positive is not True:
        # (gamma(a) infinite, or perhaps so: no form)
        return None
    from sympy_extras.core.rewriting import rewrite_tractable
    complete = rewrite_tractable(gamma(a), limitvar)
    return add(complete, mul(MINUS_ONE, upper)) if isinstance(complete, Expr) else None


def _hyperbolic_integral_form(e: Expr, args: list[Expr], limitvar: Symbol) -> Optional[Expr]:
    """``Shi(z) = (Ei(z) - Ei(-z))/2`` and ``Chi(z) = (Ei(z) + Ei(-z))/2``
    (``+ I*pi`` for ``z < 0``) for a real ``z`` going to ``oo`` or
    ``-oo`` (DLMF 6.2.15, 6.2.16 and 6.2.5 with the real ``Ei``), in the
    tractable form ``Ei(z) = exp(z)*_eis(z)``; ``None`` elsewhere."""
    from sympy_extras.core.numbers import I, pi
    from sympy_extras.functions.elementary.exponential import exp
    from .error_functions import ChiNode, ShiNode, eis
    if not isinstance(e, (ShiNode, ChiNode)):
        return None
    z = args[0]
    if z.is_extended_real is not True:
        return None
    side = _argument_to_infinity(z, limitvar)
    if side is None:
        return None
    minus_z = mul(MINUS_ONE, z)
    up, down = mul(exp(z), eis(z)), mul(exp(minus_z), eis(minus_z))
    half = Integer(1) / Integer(2)
    if isinstance(e, ShiNode):
        return mul(half, add(up, mul(MINUS_ONE, down)))
    both = mul(half, add(up, down))
    return both if isinstance(side, Infinity) else add(both, mul(I, pi))


def _real_part_form(e: Expr, args: list[Expr], limitvar: Symbol) -> Optional[Expr]:
    """``re(f) = (f + conjugate(f))/2``, ``im(f) = (f - conjugate(f))/(2*I)``
    and ``Abs(f) = exp(re(A))*...`` for a product ``f`` of exponentials
    ``exp(A)`` and factors of known modulus, where the conjugates evaluate
    (``f`` already in its tractable form): the real and imaginary parts
    of functions of a complex argument along a ray (``Abs(gamma(I*x))`` is
    ``exp((loggamma(I*x) + loggamma(-I*x))/2)``, of the class of
    ``exp(pi*x/2)``, which Stirling's series expands). ``None`` elsewhere,
    and for a real ``f``."""
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.complexes import Abs, Conjugate, Im, Re, abs_, conjugate
    from sympy_extras.functions.elementary.exponential import Exp, exp
    if not isinstance(e, (Abs, Re, Im)) or len(args) != 1:
        return None
    f = args[0]
    if not f.has(limitvar) or f.is_extended_real is True:
        return None
    half = Integer(1) / Integer(2)
    if not isinstance(e, Abs):
        c = conjugate(f)
        if c.has(Conjugate):
            return None
        if isinstance(e, Re):
            return mul(half, add(f, c))
        return mul(half, pow(I, MINUS_ONE), add(f, mul(MINUS_ONE, c)))
    from sympy_extras.core.mul import Mul
    factors: list[Expr] = []
    found = False
    for factor in Mul.make_args(f):
        if isinstance(factor, Exp) and factor.has(limitvar):
            exponent = factor.args[0]
            if not isinstance(exponent, Expr):
                return None
            c = conjugate(exponent)
            if c.has(Conjugate):
                return None
            factors.append(exp(mul(half, add(exponent, c)).expand()))
            found = True
        elif factor.has(limitvar) and factor.is_extended_real is not True \
                and not conjugate(factor).has(Conjugate):
            # (the modulus of a function of a complex argument whose conjugate is known: _erfs((1 + I)*x))
            factors.append(pow(mul(factor, conjugate(factor)), half))
        else:
            factors.append(abs_(factor))
    return mul(*factors) if found else None


def _polylog_inversion_form(e: Expr, args: list[Expr], limitvar: Symbol) -> Optional[Expr]:
    """``polylog(n, z) = -(2*pi*I)**n/n!*B_n(1/2 + log(-z)/(2*pi*I)) -
    (-1)**n*polylog(n, 1/z)`` (the inversion formula, ``B_n`` the Bernoulli
    polynomial; DLMF 25.12.4 for ``n = 2``; D. C. Wood, *The Computation
    of Polylogarithms*, 1992) for a positive integer ``n`` and a real
    argument going to ``-oo``: a polynomial in ``log(-z)`` and a function
    of an argument going to 0 (``polylog(2, -x) + log(x)**2/2`` had no
    limit, it is ``-pi**2/6``); ``None`` elsewhere."""
    from sympy_extras.core.numbers import I, NegativeInfinity, pi
    from sympy_extras.functions.elementary.exponential import log
    from .zeta_functions import PolyLog, bernoulli_polynomial, polylog
    if not isinstance(e, PolyLog):
        return None
    s, z = args
    if not isinstance(s, Integer) or s.p < 1 or z.is_extended_real is not True \
            or not isinstance(_argument_to_infinity(z, limitvar), NegativeInfinity):
        return None
    turn = mul(Integer(2), pi, I)
    from math import factorial
    t = add(Integer(1) / Integer(2), mul(log(mul(MINUS_ONE, z)), pow(turn, MINUS_ONE)))
    head = mul(MINUS_ONE, pow(turn, s), bernoulli_polynomial(s.p, t), Integer(1) / Integer(factorial(s.p))).expand()
    return add(head, mul(Integer(-(-1)**s.p), polylog(s, pow(z, MINUS_ONE))))


def tractable_at_infinity(e: Expr, args: tuple[Basic, ...], limitvar: Optional[Symbol]) -> Optional[Expr]:
    """The tractable form of ``e`` (its arguments ``args`` already
    rewritten) as the variable ``limitvar`` goes to ``+oo``, where a rule
    of this module applies; ``None`` elsewhere."""
    from .zeta_functions import DirichletEta, LerchPhi, PolyLog, Zeta
    if limitvar is None:
        return None
    expr_args = [a for a in args if isinstance(a, Expr)]
    if len(expr_args) != len(args):
        return None
    for rule in (_incomplete_gamma_form, _hyperbolic_integral_form, _struve_form, _real_part_form,
                 _polylog_inversion_form, _confluent_form):
        found = rule(e, expr_args, limitvar)
        if found is not None:
            return found
    if not isinstance(e, (Zeta, DirichletEta, LerchPhi, PolyLog)):
        return None
    if isinstance(e, (Zeta, DirichletEta)):
        s = expr_args[0]
        a = expr_args[1] if len(expr_args) > 1 else ONE
        z: Expr = ONE if isinstance(e, Zeta) else MINUS_ONE
    elif isinstance(e, LerchPhi):
        z, s, a = expr_args
    else:
        s, z = expr_args
        a = ONE
    if a.has(limitvar) or a.is_positive is not True or not _fixed_argument(z, limitvar) \
            or not _order_to_infinity(s, limitvar):
        return None
    terms = _lerch_terms(z, s, a)
    return mul(z, terms) if isinstance(e, PolyLog) else terms


def unbounded_order(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is a function of the zeta family (``zeta``,
    ``dirichlet_eta``, ``lerchphi``, ``polylog``) whose order goes to an
    infinity as ``x`` goes to ``oo``: left by :func:`tractable_at_infinity`,
    it grows or decays faster than any power of its order (``zeta(-x)``
    grows as ``gamma(x)``, ``zeta(x, a)`` with an ``a`` of unknown sign
    varies as ``a**(-x)``), and is not of the comparability class of its
    order."""
    from sympy_extras.core.gruntz import limitinf
    from .zeta_functions import DirichletEta, LerchPhi, PolyLog, Zeta
    if isinstance(e, (Zeta, DirichletEta, PolyLog)):
        s = e.args[0]
    elif isinstance(e, LerchPhi):
        s = e.args[1]
    else:
        return False
    if not isinstance(s, Expr) or not s.has(x):
        return False
    return limitinf(s, x).is_infinite is True
