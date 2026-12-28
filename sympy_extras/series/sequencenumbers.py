"""Combinatorial numbers in limits of sequences: exact forms in the
functions whose limits the algorithm of Gruntz finds, and asymptotic
equivalents, for :func:`~sympy_extras.series.limitseq.limit_seq`.

Exact forms (:func:`exact_number_forms`), valid wherever the number
stands:

* ``lucas(m) = GoldenRatio**m + (-GoldenRatio)**(-m)`` (Binet's formula);
* ``genocchi(m) = 2*(1 - 2**m)*bernoulli(m)``;
* ``bernoulli(m) = (-1)**(m/2 + 1)*2*m!*zeta(m)/(2*pi)**m`` for an even
  ``m`` (Euler's formula for ``zeta(m)``, [DLMF]_ 24.7.1 and 25.6.2;
  ``zeta(m)`` tends to 1). An odd index above 1 gives 0, and an index of
  either parity is split into its classes modulo 2
  (:mod:`~sympy_extras.series.sequenceclasses`).

Asymptotic equivalents (:func:`number_equivalents`), ``a_m/A_m -> 1``,
which replace a number only where it is a factor of a product, or the
base of a power whose exponent has a finite limit (then the quotient of
the two expressions tends to 1; in a sum the equivalents are not enough):

* ``euler(m) ~ (-1)**(m/2)*2**(m + 2)*m!/pi**(m + 1)`` for an even ``m``
  (``E_m = (-1)**(m/2)*2**(m + 2)*m!*beta(m + 1)/pi**(m + 1)`` with
  Dirichlet's beta function, which tends to 1, [DLMF]_ 24.7.3 and 25.15.3);
* ``andre(m) ~ 2*(2/pi)**(m + 1)*m!`` (the up/down numbers, the
  coefficients of ``sec + tan`` [FS]_ IV.6.1);
* ``bell(m) ~ m!*exp(m/W(m) - 1)/(W(m)**m*sqrt(2*pi*m*(1 + W(m))))`` with
  Lambert's function ``W`` (the saddle point of ``exp(exp(z) - 1)/z**(m +
  1)`` at ``z*exp(z) = m``, [MW]_, [FS]_ VIII.3);
* ``tribonacci(m) ~ alpha**(m + 2)/(alpha**2 + 2*alpha + 3)`` with the
  tribonacci constant ``alpha`` (the pole of ``x/(1 - x - x**2 - x**3)``
  nearest to 0 is ``1/alpha``, simple, and the other two are farther);
* ``partition(m) ~ exp(pi*sqrt(2*m/3))/(4*sqrt(3)*m)`` (Hardy and
  Ramanujan, [DLMF]_ 27.14.6).

Bell numbers whose indices differ by integers are written with one of
them first, ``bell(m + j) ~ bell(m)*(m/W(m))**j``: with ``A(m)`` the
equivalent above, the derivative of ``log(A(m)) - log(m!)`` is ``-log(W(m))
+ O(1/m)``, so that ``A(m + 1)/A(m) ~ (m + 1)/W(m) ~ exp(W(m))``. The
quotient ``bell(n + 1)/bell(n)`` is then ``n/W(n)``, whose limit is found
at once, where the quotient of the two equivalents took the algorithm of
Gruntz 50 s to give up (known bugs, batch 31).

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 24.7, 25.6,
   25.15, 27.14.
.. [FS] P. Flajolet, R. Sedgewick, Analytic Combinatorics, Cambridge
   University Press, 2009.
.. [MW] L. Moser, M. Wyman, An asymptotic formula for the Bell numbers,
   Trans. Roy. Soc. Canada 49 (1955), 49-54.
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import GoldenRatio, Infinity, Integer, TribonacciConstant, pi
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.symbol import Symbol

__all__ = ['exact_number_forms', 'number_equivalents']


def _index(node: Basic, n: Symbol) -> Optional[Expr]:
    """The index of a number node of one argument which depends on
    ``n``."""
    if len(node.args) != 1 or not isinstance(node.args[0], Expr) or not node.args[0].has(n):
        return None
    return node.args[0]


def _even(m: Expr) -> bool:
    return (m/2).is_integer is True


def exact_number_forms(e: Expr, n: Symbol) -> Expr:
    """``e`` with the Lucas, Genocchi and Bernoulli numbers of ``n`` in
    their exact forms (see the module); ``e`` itself without them.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import bernoulli, lucas
    >>> from sympy_extras.series.sequencenumbers import exact_number_forms
    >>> n = Symbol('n', integer=True, positive=True)
    >>> exact_number_forms(bernoulli(2*n), n)
    2*(-1)**(n + 1)*factorial(2*n)*zeta(2*n)/(2*pi)**(2*n)
    >>> exact_number_forms(lucas(n), n)
    GoldenRatio**n + (-GoldenRatio)**(-n)
    """
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.combinatorial.numbers import Bernoulli, Genocchi, Lucas, bernoulli
    from sympy_extras.functions.special.zeta_functions import zeta
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Lucas):
        m = _index(node, n)
        if m is not None:
            rules[node] = GoldenRatio**m + 1/(-GoldenRatio)**m
    for node in e.atoms(Genocchi):
        m = _index(node, n)
        if m is not None:
            rules[node] = 2*(1 - Integer(2)**m)*bernoulli(m)
    if rules:
        e = as_expr(e._xreplace_evaluated(rules))
        rules = {}
    for node in e.atoms(Bernoulli):
        m = _index(node, n)
        if m is not None and _even(m):
            rules[node] = (-1)**(m/2 + 1)*2*factorial(m)*zeta(m)/(2*pi)**m
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _equivalent(node: Expr, n: Symbol) -> Optional[Expr]:
    """An asymptotic equivalent of a number node of ``n``; ``None`` for
    another node."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.combinatorial.numbers import Andre, Bell, Euler, Partition, Tribonacci
    from sympy_extras.functions.elementary.exponential import exp, lambertw
    m = _index(node, n)
    if m is None:
        return None
    if isinstance(node, Euler):
        if not _even(m):
            return None
        return (-1)**(m/2)*Integer(2)**(m + 2)*factorial(m)/pi**(m + 1)
    if isinstance(node, Andre):
        return 2*(2/pi)**(m + 1)*factorial(m)
    if isinstance(node, Bell):
        w = lambertw(m)
        return factorial(m)*exp(m/w - 1)/(w**m*sqrt(2*pi*m*(1 + w)))
    if isinstance(node, Tribonacci):
        alpha = TribonacciConstant
        return alpha**(m + 2)/(alpha**2 + 2*alpha + 3)
    if isinstance(node, Partition):
        return exp(pi*sqrt(2*m/3))/(4*sqrt(3)*m)
    return None


def _bell_shifts(e: Expr, n: Symbol) -> Expr:
    """``e`` with the Bell numbers of ``n`` whose indices differ from the
    index of another one by a nonzero integer written with that one,
    ``bell(m + j) -> bell(m)*(m/W(m))**j`` (an asymptotic equivalent, see
    the module); ``e`` itself without such pairs.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import bell
    >>> from sympy_extras.series.sequencenumbers import _bell_shifts
    >>> n = Symbol('n', integer=True, positive=True)
    >>> _bell_shifts(bell(n + 2)/bell(n), n)
    n**2/LambertW(n)**2
    """
    from sympy_extras.functions.combinatorial.numbers import Bell, bell
    from sympy_extras.functions.elementary.exponential import lambertw
    first: list[Expr] = []
    rules: dict[Basic, Basic] = {}
    for node in sorted(e.atoms(Bell), key=lambda node: node.sort_key()):
        m = _index(node, n)
        if m is None:
            continue
        for m0 in first:
            j = m - m0
            if isinstance(j, Integer):
                rules[node] = bell(m0)*(m0/lambertw(m0))**j
                break
        else:
            first.append(m)
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _number_kinds() -> tuple[type, ...]:
    from sympy_extras.functions.combinatorial.numbers import Andre, Bell, Euler, Partition, Tribonacci
    return (Euler, Andre, Bell, Tribonacci, Partition)


def _tends_to_infinity(m: Expr, n: Symbol) -> bool:
    from sympy_extras.core.limits import Limit
    try:
        return isinstance(Limit(m, n, Infinity()).doit(deep=False), Infinity)
    except (NotImplementedError, ValueError, TypeError):
        return False


def _bounded_exponent(x: Expr, n: Symbol) -> bool:
    from sympy_extras.core.limits import Limit
    if not x.has(n):
        return True
    try:
        found = Limit(x, n, Infinity()).doit(deep=False)
    except (NotImplementedError, ValueError, TypeError):
        return False
    return not found.has(Limit) and found.is_number and found.is_finite is True


def number_equivalents(e: Expr, n: Symbol) -> Optional[Expr]:
    """``e`` with the Euler, Andre, Bell, tribonacci and partition numbers
    of ``n`` (an index which tends to infinity) replaced by their
    asymptotic equivalents (see the module): ``e`` must be a product of
    such numbers and their powers with bounded exponents and of other
    factors without them. ``None`` when a number stands elsewhere; ``e``
    itself without them.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import euler, factorial, tribonacci
    >>> from sympy_extras.series.sequencenumbers import number_equivalents
    >>> n = Symbol('n', integer=True, positive=True)
    >>> number_equivalents(euler(2*n)/factorial(2*n), n)
    (-1)**n*2**(2*n + 2)*pi**(-2*n - 1)
    >>> number_equivalents(tribonacci(n) + 1, n) is None
    True
    """
    kinds = _number_kinds()
    if not any(node.has(n) for node in e.atoms(*kinds)):
        return e
    shifted = _bell_shifts(e, n)
    if shifted == e:
        return _equivalents(e, n)
    # (the shifts only where the numbers are factors: a sum of equivalents is no equivalent of the sum)
    return None if _equivalents(e, n) is None else _equivalents(shifted, n)


def _equivalents(e: Expr, n: Symbol) -> Optional[Expr]:
    """:func:`number_equivalents` without the shifts of the Bell
    numbers."""
    kinds = _number_kinds()
    if not any(node.has(n) for node in e.atoms(*kinds)):
        return e
    if isinstance(e, kinds):
        m = _index(e, n)
        if m is None or not _tends_to_infinity(m, n):
            return None
        return _equivalent(e, n)
    if isinstance(e, Mul):
        factors: list[Expr] = []
        for factor in e.args:
            if not isinstance(factor, Expr):
                return None
            found = _equivalents(factor, n)
            if found is None:
                return None
            factors.append(found)
        return mul(*factors)
    if isinstance(e, Pow):
        if any(node.has(n) for node in e.exp.atoms(*kinds)) or not _bounded_exponent(e.exp, n):
            return None
        base = _equivalents(e.base, n)
        return None if base is None else base**e.exp
    return None
