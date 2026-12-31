r"""
Special polynomials of degree one and the Risch differential equation over
monomials other than the primitive, hyperexponential and hypertangent ones.

Explanation
===========

A polynomial ``p`` in ``k[t]`` is *special* when it divides ``Dp``
(Definition 3.4.2 of Bronstein's book); the special irreducible monic
polynomials form the set ``Sirr``. The special part of the denominator of a
solution of the Risch differential equation ``a*Dq + b*q == c``
(Section 6.2) is a product of elements of ``Sirr``, and its exponents are
bounded at each of them by the same argument as for the hyperexponential
monomials: for ``p == t - alpha`` special (``D(alpha) == Dt(alpha)``) and
``lam == (Dp/p)(alpha)``, ``p`` not dividing ``a``, a solution ``q`` with
``nu_p(q) == n < 0`` has

    ``n >= min(0, nu_p(c) - min(0, nu_p(b)))``

unless ``nu_p(b) == 0`` and ``-b(alpha)/a(alpha) - n*lam`` is the
logarithmic derivative ``Dz/z`` of some ``z`` in ``k*`` (the leading
coefficients of ``a*Dq`` and ``b*q`` at ``p`` cancel). When no nonzero
multiple of ``lam`` is a logarithmic derivative in ``k*`` (``p`` of the
first kind) at most one integer ``n`` has this property, the answer of the
parametric logarithmic derivative problem (Section 7.3), and the exponent is
bounded by it: :func:`cancellation_degree`, :func:`special_orders`,
:func:`special_denom_degree_one` and :func:`prde_special_denom_degree_one`
are ``RdeSpecialDenomExp`` and ``ParamRdeSpecialDenomExp`` written for any
such ``p`` instead of ``t``.

*Linear monomials* (``Dt == eta*t + beta`` with ``eta``, ``beta`` in ``k``,
``beta != 0``, the case ``'other_linear'`` of ``get_case``): a special ``p``
satisfies ``Dp == deg(p)*eta*p``, so its roots ``theta`` solve
``D(theta) == eta*theta + beta``; two of them would make
``(t - theta1)/(theta1 - theta2)`` a new constant, and the trace of one is a
solution in ``k``. Hence ``Sirr`` is empty or ``{t - a0}`` with ``a0`` the
unique solution in ``k`` of the Risch differential equation
``Dy - eta*y == beta`` (:func:`linear_special_point`); with ``a0``,
``s = t - a0`` is a hyperexponential monomial (``Ds == eta*s``) generating
the same field, every special polynomial is of the first kind and the
hyperexponential theory applies verbatim at ``p == s``.

*Nonlinear monomials.* The roots of a special irreducible polynomial are
algebraic solutions of ``D(theta) == Dt(theta)``. For a Riccati monomial
(``deg(Dt) == 2``) there are at most two of them, so ``Sirr`` follows from
one solution in ``k`` (:func:`riccati_special_primes`), and over ``C(x)``
it is empty when Kovacic's necessary conditions exclude algebraic solutions
of degree 1 and 2 (:func:`kovacic_excludes_degree_two`); over ``QQ(x)``
the complete Kovacic cases 1 and 2 of :mod:`.riccati` decide it otherwise
(two conjugate points over ``QQ(sqrt(d))``, or one polynomial of degree 2
irreducible over ``Qbar(x)``). For ``Dt == eta*P(t)`` with ``P`` of
constant coefficients and ``eta == Du``, ``u`` in ``C(x)``, ``Sirr`` is
the set of the irreducible factors of ``P``
(:func:`constant_coefficient_specials`); for other ``Dt`` of degree 3 or
more over ``QQ(x)`` it is empty when the residues and the degrees of the
divisors of the formal solutions at infinity prove that there is no
algebraic solution (:func:`no_algebraic_solution_orbits`, on the orbits
of :mod:`.algebraic_solutions`: ``Dt == t**3 + x``, ``t**3 + x*t + 1``).
A Riccati monomial with coefficients in ``C(x)`` above a Liouvillian tower
(:func:`is_liouvillian_level`) has the special polynomials of its
Riccati equation over ``C(x)``, and one more over ``k`` at most when there
is exactly one over ``C(x)`` (Kovacic's theorem, see
:func:`riccati_special_primes`). The other nonlinear monomials raise
``NotImplementedError``.

For the degree bound of a linear monomial (:func:`linear_bound_degree`),
the coefficient of ``t**n`` in ``Dq`` is ``lambda_n(q_n) == D(q_n) +
n*eta*q_n`` and the coefficient of ``t**(n - 1)`` is ``lambda_{n-1}(q_{n-1})
+ n*beta*q_n``. With ``a0`` the degree of ``Dq`` is that of ``q``
(``RdeBoundDegreeExp`` in ``s``: degrees and leading coefficients in ``s``
are those in ``t``). Without ``a0``, ``lambda_n(q_n)`` may vanish (when
``-n*eta`` is a logarithmic derivative ``D(q_n)/q_n``, e.g. ``t ==
log(x)/x`` with ``Dt == -t/x + 1/x**2``), but then writing ``q_{n-1} ==
q_n*y`` gives ``lambda_{n-1}(q_{n-1}) + n*beta*q_n == q_n*(Dy - eta*y +
n*beta)``, which does not vanish (``-y/n`` would be ``a0``): ``deg(Dq) >=
deg(q) - 1`` for every linear monomial. Comparing the two highest
coefficients of ``a*Dq + b*q == c`` (``alpha == -lc(b)/lc(a)``) gives, for
a solution of degree ``n`` exceeding the bound below:

* ``deg(b) > deg(a)``: ``n == deg(c) - deg(b)``;
* ``deg(b) == deg(a)``: either ``alpha - n*eta`` is never a logarithmic
  derivative (proved by the parametric logarithmic derivative problem) and
  ``n == deg(c) - deg(a)``, or ``n <= deg(c) - deg(a) + 1``, or both highest
  coefficients vanish, which happens only if ``Dy - eta*y == -gamma - n*beta``
  has a solution ``y`` in ``k``, ``gamma == (a_{da-1}*alpha +
  b_{da-1})/lc(a)``;
* ``deg(b) == deg(a) - 1``: ``n <= deg(c) - deg(a) + 1`` unless
  ``Dy - eta*y == alpha - n*beta`` has a solution in ``k``;
* ``deg(b) < deg(a) - 1``: ``n <= deg(c) - deg(a) + 1``.

The integer ``n`` of the last two equations is unique (two would make
``a0`` exist) and is found with the parametric Risch differential equation
over ``k`` (:func:`linear_cancellation_degree`). The same bounds hold for
the parametric problem with ``deg(c)`` the largest degree of the right hand
sides.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> from sympy_extras.integrals.risch.specials import linear_special_point, degree_one_special_primes
>>> x, t = symbols('x t')

``Dt == t + 1`` (``t == exp(x) - 1``): ``t + 1`` is special, ``a0 == -1``.

>>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t + 1, t)])
>>> DE.case, linear_special_point(DE)
('other_linear', -1)

``Dt == t + 1/x`` (``t == exp(x)*Integral(exp(-x)/x, x)``): no special
polynomial, ``Sirr`` is empty.

>>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t + 1/x, t)])
>>> linear_special_point(DE) is None, degree_one_special_primes(DE)
(True, [])

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Section 3.4 (special
   polynomials), Sections 6.2-6.3 (special denominators and degree bounds of
   the Risch differential equation), Section 7.1 (the parametric problem),
   Section 7.3 (the parametric logarithmic derivative problem).
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras.core.numbers import I
from sympy_extras.core.symbol import Symbol
from .polymatrix import FieldMatrix
from .prde import param_rischDE, parametric_log_deriv
from .rde import OO, Degree, order_at, rischDE
from .risch import DecrementLevel, DifferentialExtension, NonElementaryIntegralException, derivation, frac_in
from .tower import RationalFunction, TowerPoly

__all__ = ['SpecialPrime', 'linear_special_point', 'degree_one_special_primes', 'riccati_special_primes',
           'cancellation_degree',
           'special_orders', 'special_denom_degree_one', 'prde_special_denom_degree_one',
           'linear_cancellation_degree', 'linear_bound_degree', 'has_sqrt_minus_one', 'is_base_level',
           'riccati_normal_form', 'kovacic_excludes_degree_two', 'constant_coefficient_specials',
           'special_primes_and_others', 'other_cancellation_order', 'is_liouvillian_level',
           'no_algebraic_solution_orbits']

#: a fraction of the tower (numerator, denominator)
Fraction2 = tuple[TowerPoly, TowerPoly]

_ZERO: Final[RationalFunction] = RationalFunction.from_int(0)
_ONE: Final[RationalFunction] = RationalFunction.from_int(1)
_I: Final[RationalFunction] = RationalFunction.from_expr(I)


def _in_t(p: TowerPoly, DE: DifferentialExtension) -> TowerPoly:
    return p if p.gen == DE.t else p.as_poly_strict(DE.t)


class SpecialPrime:
    """
    A special polynomial ``p == t - alpha`` of degree one of the monomial
    ``t`` of a tower: ``Dp == (Dp/p)*p`` with ``Dp/p`` in ``k[t]``, and
    ``lam == (Dp/p)(alpha)``, the coefficient of ``n`` in the leading
    coefficient of ``D(p**n*u)/p**n`` at ``p`` (Section 6.2 of Bronstein's
    book). ``ValueError`` if ``t - alpha`` is not special.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly, RationalFunction
    >>> from sympy_extras.integrals.risch.specials import SpecialPrime
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(1 - t**2, t)])
    >>> P = SpecialPrime(RationalFunction.from_int(1), DE)
    >>> P.p, P.dp_over_p, P.lam
    (TowerPoly(t - 1, t), TowerPoly(-t - 1, t), -2)
    """

    __slots__ = ('alpha', 'p', 'dp_over_p', 'lam')

    def __init__(self, alpha: RationalFunction, DE: DifferentialExtension) -> None:
        p = TowerPoly.from_list([_ONE, -alpha], DE.t)
        q, r = derivation(p, DE).div(p)
        if not r.is_zero:
            raise ValueError("t - (%s) is not a special polynomial of the monomial %s" % (alpha, DE.t))
        self.alpha: Final[RationalFunction] = alpha
        self.p: Final[TowerPoly] = p
        self.dp_over_p: Final[TowerPoly] = q
        self.lam: Final[RationalFunction] = q.eval(alpha)

    def __repr__(self) -> str:
        return 'SpecialPrime(%s)' % (self.p,)


def has_sqrt_minus_one(DE: DifferentialExtension, *polys: TowerPoly) -> bool:
    """Whether ``I`` appears in the polynomials or in the derivations of the
    tower at or below the current level (``sqrt(-1)`` is then in the field
    the equation lives in)."""
    top = len(DE.T) + DE.level
    return any(p.has(I) for p in polys) or any(d.has(I) for d in DE.D[:top + 1])


#: the derivations of a tower up to a level and its generators
TowerKey = tuple[tuple[TowerPoly, ...], tuple[Symbol, ...]]
#: the tower -> a0 or None, for linear_special_point()
_SPECIAL_POINTS: dict[TowerKey, Optional[RationalFunction]] = {}


def _tower_key(DE: DifferentialExtension) -> TowerKey:
    top = len(DE.T) + DE.level
    return (tuple(DE.D[:top + 1]), tuple(DE.T[:top + 1]))


def linear_special_point(DE: DifferentialExtension) -> Optional[RationalFunction]:
    """
    For a linear monomial ``Dt == eta*t + beta`` (``beta != 0``), the unique
    ``a0`` in ``k`` with ``D(a0) == eta*a0 + beta``, which makes ``t - a0``
    the only special irreducible polynomial (a hyperexponential monomial), or
    ``None`` when there is none (``Sirr`` is empty). See the module docstring
    for the proof; ``a0`` is the solution of a Risch differential equation
    over ``k`` (``NotImplementedError`` when that cannot be decided).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.specials import linear_special_point
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t/x + 1, t)])
    >>> linear_special_point(DE)     # t == x*log(x) + c*x: t - x*log(x) is not in k[t]
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t + x, t)])
    >>> linear_special_point(DE)     # D(-x - 1) == (-x - 1) + x
    -x - 1
    """
    d = _in_t(DE.d, DE)
    if d.degree() != 1 or d.nth(0).is_zero:
        raise ValueError("linear_special_point() needs Dt == eta*t + beta with beta != 0, not %s" % (d,))
    key = _tower_key(DE)
    if key in _SPECIAL_POINTS:
        return _SPECIAL_POINTS[key]
    eta, beta = d.nth(1), d.nth(0)
    a0: Optional[RationalFunction]
    with DecrementLevel(DE):
        fa, fd = frac_in(-eta, DE.t)
        ga, gd = frac_in(beta, DE.t)
        try:
            ya, yd = rischDE(fa, fd, ga, gd, DE)
            a0 = ya.as_element()/yd.as_element()
        except NonElementaryIntegralException:
            a0 = None
    if len(_SPECIAL_POINTS) > 256:
        _SPECIAL_POINTS.clear()
    _SPECIAL_POINTS[key] = a0
    return a0


def degree_one_special_primes(DE: DifferentialExtension, *polys: TowerPoly) -> list[SpecialPrime]:
    """
    The special irreducible polynomials of the monomial ``DE.t``, when they
    are all of degree one and of the first kind (see the module docstring):
    ``[]`` for a primitive monomial, ``[t]`` for a hyperexponential one,
    ``[t - I, t + I]`` for a hypertangent monomial when ``sqrt(-1)`` is in
    the field (in the tower or in ``polys``, the inputs of the caller),
    ``[]`` or ``[t - a0]`` for a linear one (:func:`linear_special_point`),
    those of a Riccati monomial (:func:`riccati_special_primes`), and for
    ``Dt == eta*P(t)``, ``P`` with constant coefficients and ``eta`` a
    derivative over ``C(x)``, the factors of ``P`` of degree one (and two,
    for rational coefficients: with their square roots)
    (:func:`constant_coefficient_specials`), ``[]`` for ``deg(Dt) >= 3``
    when :func:`no_algebraic_solution_orbits` proves that
    ``Sirr`` is empty. ``NotImplementedError`` for
    the other nonlinear monomials, whose special polynomials are not known
    in general, when ``P`` has another irreducible factor (its roots are
    constants outside the field: ``t**3 - 2``, ``t**2 - a``),
    and ``ValueError`` for a hypertangent monomial without ``sqrt(-1)``,
    whose special polynomial ``t**2 + 1`` is irreducible.
    """
    case = DE.case
    if case in ('base', 'primitive'):
        return []
    if case == 'exp':
        return [SpecialPrime(_ZERO, DE)]
    if case == 'tan':
        if not has_sqrt_minus_one(DE, *polys):
            raise ValueError("t**2 + 1 is irreducible when sqrt(-1) is not in the field")
        return [SpecialPrime(_I, DE), SpecialPrime(-_I, DE)]
    if case == 'other_linear':
        a0 = linear_special_point(DE)
        return [] if a0 is None else [SpecialPrime(a0, DE)]
    if _in_t(DE.d, DE).degree() == 2:
        try:
            return riccati_special_primes(DE)
        except NotImplementedError:
            # Dt == eta*P(t) with constant coefficients involving parameters
            # (t**2 - a**2, t**2 - a): the factors of P
            found = constant_coefficient_specials(DE)
            if found is None:
                raise
    else:
        found = constant_coefficient_specials(DE)
        if found is None:
            # no algebraic solution of theta' == Dt(theta) at all, by the
            # residues on its curve (algebraic_solutions.py): Sirr is empty
            if no_algebraic_solution_orbits(DE):
                return []
    if found is None:
        raise NotImplementedError("The special polynomials of the nonlinear monomial %s with Dt == %s are "
                                  "not known." % (DE.t, DE.d.as_expr()))
    else:
        primes, others = found
        if others:
            raise NotImplementedError("The special polynomials %s of the monomial %s are irreducible of degree "
                                      "%s: their roots are constants outside the field." %
                                      (', '.join(str(p.as_expr()) for p in others), DE.t,
                                       ', '.join(str(p.degree()) for p in others)))
        return primes


#: the answers of no_algebraic_solution_orbits(), by tower
_ORBITS: dict[TowerKey, bool] = {}


def no_algebraic_solution_orbits(DE: DifferentialExtension) -> bool:
    """
    Whether ``theta' == Dt(theta)`` (``DE.t`` a nonlinear monomial over
    ``QQ(x)``, ``deg(Dt) >= 3``, polynomial coefficients, a rational leading
    one, ``Dt(0) != 0``) is proved to have no solution algebraic over
    ``Qbar(x)``, so that ``Sirr`` is empty: no union of orbits of the formal
    solutions at infinity satisfies the two conditions below. ``False``
    means that nothing is proved.

    Let ``theta`` be such a solution and ``theta_1, ..., theta_m`` its
    conjugates over ``QQ(x)``, all solutions. Their branches at infinity
    are distinct formal solutions (``theta_j - theta_l`` is a nonzero
    algebraic function), each formal solution is determined by its leading
    term (the orbits of :func:`~.algebraic_solutions.branch_traces`, whose
    edge roots are simple), and the set of them is stable under the
    conjugations of ``Qbar``: a union ``S`` of whole orbits, each taken once.
    With ``T(S)`` the sum of the traces (the coefficients ``rho`` of
    ``x**-1`` in ``d_delta*theta**(delta - 1)``) and ``M(S)`` the sum over
    the branches of the exponents ``mu`` of their leading terms:

    * the residue theorem for ``d_delta*theta_j**(delta - 1)*dx`` on each
      curve gives ``T(S) == -K``, ``K`` the sum of the orders of the poles
      of the ``theta_j`` at finite points (all movable, residue ``-k`` at a
      pole of order ``k``, see :mod:`.algebraic_solutions`): ``T(S) <= 0``
      and ``T(S)`` is an integer;
    * the degree of the divisor of each ``theta_j`` is 0: its zeros at
      finite points number ``Z >= 0``, its poles there ``K``, and the order
      of ``theta_j`` at a place over infinity of ramification ``e`` is
      ``-e*mu``, so ``Z - K - M(S) == 0``: ``T(S) <= M(S)``, an integer.

    The first condition alone is that of
    :func:`~.algebraic_solutions.no_algebraic_solutions` (every orbit of
    positive trace); the second excludes the orbits of trace 0 which
    vanish at infinity: ``Dt == t**3 + x*t + 1`` has the orbits ``theta ==
    -1/x + ...`` (trace 0, ``mu == -1``) and ``theta == +-I*sqrt(x) + ...``
    (trace 1), and no union passes. ``Dt == t**3 - x**3 + 1``, with the
    solution ``x``, has the orbit ``theta == x + ...`` of trace 0 and ``mu
    == 1``, which passes.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.specials import no_algebraic_solution_orbits
    >>> x, t = symbols('x t')
    >>> tower = lambda Dt: DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(Dt, t)])
    >>> no_algebraic_solution_orbits(tower(t**3 + x*t + 1)), no_algebraic_solution_orbits(tower(t**4 + x*t + 1))
    (True, True)
    >>> no_algebraic_solution_orbits(tower(t**3 - x**3 + 1)), no_algebraic_solution_orbits(tower(t**3 + 1/x))
    (False, False)
    """
    from fractions import Fraction
    from .algebraic_solutions import branch_traces
    key = _tower_key(DE)
    if key in _ORBITS:
        return _ORBITS[key]
    traces = branch_traces(DE)
    answer = False
    if traces is not None and traces and len(traces) <= 16:
        orbits = [(trace, mu*(len(q) - 1)) for mu, q, trace in traces]
        answer = True
        for mask in range(1, 1 << len(orbits)):
            T = sum((orbits[j][0] for j in range(len(orbits)) if mask >> j & 1), Fraction(0))
            M = sum((orbits[j][1] for j in range(len(orbits)) if mask >> j & 1), Fraction(0))
            if T <= 0 and T <= M and T.denominator == 1 and M.denominator == 1:
                answer = False
                break
    if len(_ORBITS) > 256:
        _ORBITS.clear()
    _ORBITS[key] = answer
    return answer


def is_base_level(DE: DifferentialExtension) -> bool:
    """Whether the field ``k`` below ``DE.t`` is ``C(x)``: ``DE.t`` is the
    first monomial above the base field (``Dx == 1``)."""
    return len(DE.T) + DE.level == 1 and DE.cases[0] == 'base'


def riccati_normal_form(DE: DifferentialExtension) -> RationalFunction:
    """
    For a Riccati monomial ``t`` over ``C(x)`` (``Dt == a*t**2 + b*t + c``),
    the ``r`` of the normal form ``z'' == r*z`` of the second order linear
    equation of the Riccati equation ``y' == a*y**2 + b*y + c``: ``y ==
    (p/2 - omega)/a`` with ``omega' + omega**2 == r``, ``p == -(b + a'/a)``,
    ``r == p**2/4 + p'/2 - a*c``. The change of the unknown is affine over
    ``C(x)``: the algebraic solutions of both Riccati equations have the
    same degrees over ``C(x)``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.specials import riccati_normal_form
    >>> x, t = symbols('x t')
    >>> riccati_normal_form(DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t**2 + x, t)]))
    -x
    """
    d = _in_t(DE.d, DE)
    if d.degree() != 2 or not is_base_level(DE):
        raise ValueError("riccati_normal_form() needs a Riccati monomial over C(x), not Dt == %s" % (d,))
    x = DE.T[0]
    a, b, c = d.nth(2), d.nth(1), d.nth(0)
    p = -(b + a.diff(x)/a)
    return p*p/4 + p.diff(x)/2 - a*c


def kovacic_excludes_degree_two(r: RationalFunction, x: Symbol) -> bool:
    """
    Whether the necessary conditions of cases 1 and 2 of Kovacic's algorithm
    both fail for ``z'' == r*z`` (``r`` in ``C(x)``): then the Riccati
    equation ``omega' + omega**2 == r`` has no solution algebraic of degree
    1 or 2 over ``C(x)``.

    Kovacic (1986, Section 2.1; the pole orders are those over the algebraic
    closure of ``C``, which a square-free decomposition over ``C`` gives):
    a solution ``omega`` in ``C(x)`` (case 1) needs every pole of ``r`` to
    have order 1 or an even order, and the order of ``r`` at infinity to be
    even or larger than 2; a solution of degree 2 and none of degree 1
    (case 2: the two conjugates span lines which the Galois group permutes)
    needs a pole of order 2 or of an odd order larger than 2. ``r == 0``
    has the solutions ``0`` and ``1/(x + c)``. The pole orders are those of
    generic values of the parameters, as everywhere in the Risch algorithm.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> from sympy_extras.integrals.risch.specials import kovacic_excludes_degree_two
    >>> x = symbols('x')
    >>> kovacic_excludes_degree_two(RationalFunction.from_expr(-x), x)       # Airy's equation
    True
    >>> kovacic_excludes_degree_two(RationalFunction.from_expr(x**2 + 1), x)  # exp(x**2/2) solves it
    False
    """
    if r.is_zero:
        return False
    num, den = frac_in(r, x, cancel=True)
    orders = [m for f, m in den.sqf_list()[1] if f.degree() > 0]
    at_infinity = den.degree() - num.degree()
    case1 = all(m == 1 or m % 2 == 0 for m in orders) and (at_infinity % 2 == 0 or at_infinity > 2)
    case2 = any(m == 2 or (m % 2 == 1 and m > 2) for m in orders)
    return not case1 and not case2


def _is_derivative_over_cx(eta: RationalFunction, DE: DifferentialExtension) -> bool:
    """Whether ``eta`` in ``C(x)`` (the base field of ``DE``, at its level 0)
    is the derivative of an element of ``C(x)``: its residues are all 0, the
    simple part of its Hermite reduction is 0."""
    from .risch import hermite_reduce
    level = DE.level
    try:
        while len(DE.T) + DE.level > 0:
            DE.decrement_level()
        x = DE.T[0]
        ea, ed = frac_in(eta, x, cancel=True)
        _, (ha, _), _ = hermite_reduce(ea, ed, DE)
        return ha.is_zero
    finally:
        while DE.level < level:
            DE.increment_level()


#: the answers of constant_coefficient_specials(), by tower
_CONSTANT_SPECIALS: dict[TowerKey, Optional[tuple[list[RationalFunction], list[TowerPoly]]]] = {}


def constant_coefficient_specials(DE: DifferentialExtension
                                  ) -> Optional[tuple[list[SpecialPrime], list[TowerPoly]]]:
    """
    The special irreducible polynomials of a monomial ``t`` over ``C(x)``
    with ``Dt == eta*P(t)``, ``eta`` in ``C(x)`` the derivative of an
    element ``u`` of ``C(x)``, and ``P`` square-free with constant
    coefficients, of degree at least 2: the irreducible factors of ``P``,
    as ``(primes, others)``, ``primes`` those of degree one (rational
    roots, and for rational coefficients the roots of the quadratic factors
    with their square roots, as :func:`~.cancellation.special_points` gives
    them) and ``others`` the irreducible factors of higher degree (and the
    quadratic ones with parameters, such as ``t**2 - a``). ``None`` when
    the hypotheses do not hold (nothing is proved then).

    Proof. A factor ``p`` of ``P`` is special: ``Dp == p'*eta*P`` (its
    coefficients are constants). Conversely let ``theta`` be a root of a
    special irreducible polynomial: ``D(theta) == eta*P(theta)``. If
    ``theta`` were not a constant, then on the curve ``C(x, theta)``
    ``dtheta/P(theta) == du``; at a place where ``theta`` takes the value of
    a root ``r`` of ``P`` (``theta`` is not constant, so it takes every
    value) the residue of the left side is ``e/P'(r) != 0`` (``e`` the order
    of ``theta - r`` there, ``P`` square-free) and that of ``du`` is 0. So
    ``theta`` is a constant root of ``P``.

    Every special polynomial of degree one is of the first kind: ``lam ==
    eta*P'(r)`` and ``m*eta*P'(r)`` (``m != 0``) has no residue and is not
    0, so it is not the logarithmic derivative of an element of
    ``C(r)(x)``, which has only simple poles and no polynomial part.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.specials import constant_coefficient_specials
    >>> x, t = symbols('x t')
    >>> constant_coefficient_specials(DifferentialExtension.manual([TowerPoly.from_expr(1, x),
    ...     TowerPoly.from_expr(2*x*(t**3 - 2)*(t - 1), t)]))
    ([SpecialPrime(TowerPoly(t - 1, t))], [TowerPoly(t**3 - 2, t)])
    """
    d = _in_t(DE.d, DE)
    if d.degree() < 2 or not is_base_level(DE):
        return None
    key = _tower_key(DE)
    if key in _CONSTANT_SPECIALS:
        found = _CONSTANT_SPECIALS[key]
        return None if found is None else ([SpecialPrime(alpha, DE) for alpha in found[0]], list(found[1]))
    result = _constant_coefficient_specials(d, DE)
    if len(_CONSTANT_SPECIALS) > 256:
        _CONSTANT_SPECIALS.clear()
    _CONSTANT_SPECIALS[key] = None if result is None else ([q.alpha for q in result[0]], result[1])
    return result


def _constant_coefficient_specials(d: TowerPoly, DE: DifferentialExtension
                                   ) -> Optional[tuple[list[SpecialPrime], list[TowerPoly]]]:
    from fractions import Fraction
    from math import lcm
    from sympy_extras.core.numbers import Integer, Rational
    from sympy_extras.core.power import Pow
    from sympy_extras.polys.domains import ZZ
    from sympy_extras.polys.factortools import dup_zz_factor
    eta = d.LC()
    P = d.monic()
    x = DE.T[0]
    if any(c.has(x) for c in P.all_coeffs()):
        return None
    if P.gcd(P.diff()).degree() > 0 or not _is_derivative_over_cx(eta, DE):
        return None
    coefficients: list[Fraction] = []
    for coefficient in P.all_coeffs():
        q = coefficient.as_fraction()
        if q is None:
            return _parametric_specials(P, DE)
        coefficients.append(q)
    scale = lcm(*[q.denominator for q in coefficients])
    dense = [int(q*scale) for q in coefficients]
    _, factors = dup_zz_factor(dense, ZZ)
    t = DE.t
    primes: list[SpecialPrime] = []
    others: list[TowerPoly] = []
    for f, _ in factors:
        if len(f) == 2:
            primes.append(SpecialPrime(RationalFunction.from_fraction(Fraction(-f[1], f[0])), DE))
        elif len(f) == 3:
            # the roots, with the square root of the discriminant (in the
            # field or not, as for the Riccati monomials)
            f2, f1, f0 = f
            root = RationalFunction.from_expr(Pow(Integer(f1*f1 - 4*f2*f0), Rational(1, 2)))
            for sign in (-1, 1):
                primes.append(SpecialPrime((RationalFunction.from_int(-f1) + root*sign)/(2*f2), DE))
        else:
            # irreducible over QQ of degree 3 or more (a factor of degree 4 or
            # more may split over algebraic constants of the field, which
            # makes no difference: the caller refuses them all)
            others.append(TowerPoly.from_list([RationalFunction.from_int(e) for e in f], t).monic())
    return primes, others


def _parametric_specials(P: TowerPoly, DE: DifferentialExtension) -> tuple[list[SpecialPrime], list[TowerPoly]]:
    """The irreducible factors of ``P`` (monic, square-free, with constant
    coefficients that involve parameters) over the field of the
    parameters: those of degree one as special primes, the others (a
    quadratic ``t**2 - a`` too: its roots are not in the field) as they
    are."""
    from sympy_extras.polys.polytools import factor_list
    t = DE.t
    primes: list[SpecialPrime] = []
    others: list[TowerPoly] = []
    for f, _ in factor_list(P.as_expr(), t)[1]:
        factor = TowerPoly.from_expr(f, t)
        if factor.degree() == 1:
            factor = factor.monic()
            primes.append(SpecialPrime(-factor.nth(0), DE))
        elif factor.degree() > 1:
            others.append(factor.monic())
    return primes, others


#: the special primes found by riccati_special_primes(), by tower
_RICCATI_PRIMES: dict[TowerKey, list[RationalFunction]] = {}


def _riccati_point(DE: DifferentialExtension) -> Optional[RationalFunction]:
    """A solution ``alpha1`` in ``k`` of ``D(alpha1) == Dt(alpha1)`` for a
    Riccati monomial (``deg(Dt) == 2``): a rational number which is a root
    of ``Dt`` for every value of the parameters, or, over ``k == C(x)``, a
    rational solution of the Riccati equation found by Kovacic's algorithm
    (its case 1, :func:`~sympy_extras.solvers.kovacic.rational_riccati`);
    every candidate is checked in the tower. ``None`` when none is found,
    which proves nothing."""
    from .rde import _rational_roots
    from .cancellation import special_points
    d = _in_t(DE.d, DE)
    for r in _rational_roots(d):
        if d.eval(r).is_zero:
            return r
    for theta, _ in special_points(DE):
        # a root of a quadratic factor of the constant part of Dt (with its
        # square root, in the field or not)
        return theta
    if not is_base_level(DE):
        return None
    # k == C(x): y' == a*y**2 + b*y + c with y == (p/2 - omega)/a,
    # omega' + omega**2 == r, p == -(b + a'/a), r == p**2/4 + p'/2 - a*c
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    from sympy_extras.solvers.kovacic import rational_riccati
    from .tower import UnsupportedConstant
    x = DE.T[0]
    a, b, c = d.nth(2), d.nth(1), d.nth(0)
    p = -(b + a.diff(x)/a)
    r = p*p/4 + p.diff(x)/2 - a*c
    found = attempt(lambda: rational_riccati(r.as_expr(), x), settings.timeout, native=True)
    for omega in found or []:
        try:
            alpha = (p/2 - RationalFunction.from_expr(omega))/a
            SpecialPrime(alpha, DE)
        except (UnsupportedConstant, ValueError):
            continue
        return alpha
    return None


def is_liouvillian_level(DE: DifferentialExtension, index: int) -> bool:
    """
    Whether the monomial ``DE.T[index]`` is proved Liouvillian over the
    field below it: primitive (``Dt`` in ``k``: an integral),
    hyperexponential (``Dt/t`` in ``k``: the exponential of an integral),
    hypertangent (``tan`` of an integral, over ``k(sqrt(-1))`` the quotient
    of two exponentials), linear (``Dt == eta*t + beta``: ``t == u*Integral(
    beta/u)``, ``u == exp(Integral(eta))``), or a Riccati monomial with a
    special polynomial ``t - alpha`` of degree one (``1/(t - alpha)`` is a
    linear monomial over ``k``, see :func:`riccati_special_primes`). The
    other monomials (``Dt == t**2 + x``, Airy's, with no special polynomial,
    and ``deg(Dt) >= 3``) are not.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.specials import is_liouvillian_level
    >>> x, t = symbols('x t')
    >>> tower = lambda d: DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(d, t)])
    >>> is_liouvillian_level(tower(t*x), 1), is_liouvillian_level(tower(1 - t**2), 1)
    (True, True)
    >>> is_liouvillian_level(tower(t**2 + x), 1), is_liouvillian_level(tower(t**3 + x), 1)
    (False, False)
    """
    case = DE.cases[index]
    if case in ('base', 'primitive', 'exp', 'tan', 'other_linear'):
        return True
    if case != 'other_nonlinear' or DE.D[index].degree() != 2:
        return False
    level = DE.level
    try:
        while len(DE.T) + DE.level > index:
            DE.decrement_level()
        return bool(riccati_special_primes(DE))
    except NotImplementedError:
        return False
    finally:
        while DE.level < level:
            DE.increment_level()


def _riccati_base(DE: DifferentialExtension) -> Optional[DifferentialExtension]:
    """
    For a Riccati monomial ``t`` above ``C(x)`` whose derivative has its
    coefficients in ``C(x)``, and a field ``k`` Liouvillian over ``C(x)``
    (each monomial of :func:`is_liouvillian_level`), the tower ``C(x)(t)``
    with the same derivative, over which the special polynomials are
    decided; ``None`` otherwise.

    Over such a ``k`` the Riccati equation ``theta' == Dt(theta)`` has the
    same algebraic solutions as over ``C(x)`` when it has none there or two,
    and those in ``k`` given one rational solution: an algebraic solution
    ``theta`` over ``k`` is Liouvillian over ``C(x)``, and so is ``z ==
    exp(Integral(omega))`` for ``omega == p/2 - a*theta`` (the change of
    unknown of :func:`riccati_normal_form`), a solution of ``z'' == r*z``
    over ``C(x)``. By Kovacic's theorem (Kovacic 1986, Section 1; Singer
    1981 for the structure of Liouvillian solutions) such a solution has a
    logarithmic derivative algebraic over ``C(x)`` of degree 1, 2, 4, 6 or
    12, and degrees 4, 6 and 12 (all the solutions algebraic, infinitely
    many) do not occur for a monomial, whose Riccati equation has at most two
    algebraic solutions over ``k`` (three would give ``k(t)`` a new constant,
    their cross ratio with ``t``). So when Kovacic's cases 1 and 2 give
    nothing over ``C(x)``, ``Sirr`` over ``k`` is empty; when they give two
    solutions, they are all of them; when one, ``alpha1`` in ``C(x)``, the
    other (in ``k``, or there would be three with its conjugates) solves the
    linear equation of ``1/(t - alpha1)`` over ``k``.
    """
    top = len(DE.T) + DE.level
    if top < 2 or DE.cases[0] != 'base':
        return None
    d = _in_t(DE.d, DE)
    upper = DE.T[1:top]
    if any(d.nth(i).has(*upper) for i in range(d.degree() + 1)):
        return None
    if not all(is_liouvillian_level(DE, i) for i in range(1, top)):
        return None
    return DifferentialExtension.manual([DE.D[0], d], T=[DE.T[0], DE.t])


def riccati_special_primes(DE: DifferentialExtension) -> list[SpecialPrime]:
    """
    The special irreducible polynomials of a Riccati monomial (``Dt == a*t**2
    + b*t + c``, ``a != 0``) when one of degree one, ``t - alpha1``, is
    found (:func:`_riccati_point`), and they are all of the first kind.

    With ``alpha1``, ``s == 1/(t - alpha1)`` is a linear monomial: ``Ds ==
    -(2*a*alpha1 + b)*s - a``, and ``k(s) == k(t)``. An irreducible ``p !=
    t - alpha1`` of ``k[t]`` is special iff ``s**deg(p)*p(alpha1 + 1/s)``
    is special in ``k[s]`` (``Dp/p`` and its counterpart differ by a
    multiple of ``Ds/s``, regular there), and ``s`` itself is not special;
    so ``Sirr`` is ``{t - alpha1}`` and, when ``D(sigma0) ==
    -(2*a*alpha1 + b)*sigma0 - a`` has a solution ``sigma0`` in ``k``,
    ``t - alpha1 - 1/sigma0`` (see the linear monomials in the module
    docstring). With both, ``(t - alpha2)/(t - alpha1)`` is a
    hyperexponential monomial and both are of the first kind; with
    ``t - alpha1`` alone it is of the first kind when no nonzero multiple of
    ``lam == 2*a*alpha1 + b`` is a logarithmic derivative in ``k*``.

    Without a special polynomial of degree one: the roots of the special
    irreducible polynomials are the solutions algebraic over ``k`` of the
    Riccati equation ``D(theta) == Dt(theta)``, and there are at most two
    of them (three would have a constant cross ratio with ``t``, a constant
    of ``k(t)`` algebraic over ``k`` only if ``t`` is), so ``Sirr`` is empty
    or one polynomial of degree 2. Over ``k == C(x)``, when the necessary
    conditions of Kovacic's cases 1 and 2 fail for the normal form
    (:func:`kovacic_excludes_degree_two`), there is no solution of degree 1
    or 2 and ``Sirr`` is empty: ``Dt == t**2 + x`` (Airy), ``t**2 + 1/x``.
    Otherwise, over ``k == QQ(x)``, the complete Kovacic cases 1 and 2
    (:func:`~.riccati.riccati_specials`, since round 30) decide ``Sirr``:
    empty (``Dt == t**2 - x**2``), or two points conjugate over
    ``QQ(sqrt(d))`` (``Dt == t**2 + 2/x**2``: ``sqrt(-7)``), both of the
    first kind. Above ``C(x)``, when ``Dt`` has its coefficients in
    ``C(x)`` and ``k`` is Liouvillian over ``C(x)`` (since round 32,
    :func:`_riccati_base`): the same decision over ``C(x)``, whose answer
    holds over ``k`` (no solution, or two), or whose one rational solution
    is ``alpha1`` above (``Dt == t**2 + x`` over ``QQ(x, exp(x))``: empty).

    ``NotImplementedError`` for the other nonlinear monomials, when no
    special polynomial of degree one is found above ``C(x)`` and the
    coefficients or the tower are not of that kind, when the
    special polynomial is of degree 2 with roots of degree 2 over
    ``Qbar(x)`` (it is not of degree one: the callers which handle it use
    :func:`~.riccati.riccati_specials`), when :mod:`.riccati` refuses
    (parameters, algebraic constants), and for a special polynomial of the
    second kind.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.specials import riccati_special_primes
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(1 - t**2, t)])
    >>> riccati_special_primes(DE)      # t == tanh(x)
    [SpecialPrime(TowerPoly(t + 1, t)), SpecialPrime(TowerPoly(t - 1, t))]
    """
    d = _in_t(DE.d, DE)
    if d.degree() != 2 or DE.case != 'other_nonlinear':
        raise NotImplementedError("The special polynomials of the nonlinear monomial %s with Dt == %s are "
                                  "not known." % (DE.t, d.as_expr()))
    key = _tower_key(DE)
    if key in _RICCATI_PRIMES:
        return [SpecialPrime(alpha, DE) for alpha in _RICCATI_PRIMES[key]]
    base: Optional[DifferentialExtension] = None
    alpha1 = _riccati_point(DE)
    if alpha1 is None:
        # over C(x), or over a Liouvillian tower when Dt has its coefficients
        # in C(x): the Riccati equation decided over C(x) (round 32)
        base = DE if is_base_level(DE) else _riccati_base(DE)
        if base is None:
            raise NotImplementedError("The special polynomials of the Riccati monomial %s with Dt == %s are "
                                      "not known: no special polynomial of degree one was found." %
                                      (DE.t, d.as_expr()))
        if base is not DE:
            alpha1 = _riccati_point(base)
    if alpha1 is None and base is not None:
        if kovacic_excludes_degree_two(riccati_normal_form(base), DE.T[0]):
            # no algebraic solution of degree 1 or 2: Sirr is empty (a special
            # polynomial's roots are algebraic solutions of the Riccati equation,
            # and at most two of them exist, see the docstring)
            if len(_RICCATI_PRIMES) > 256:
                _RICCATI_PRIMES.clear()
            _RICCATI_PRIMES[key] = []
            return []
        # Kovacic's cases 1 and 2, complete over QQ (riccati.py): every
        # special polynomial, or NotImplementedError
        from .riccati import riccati_specials
        found = riccati_specials(base)
        if found.quadratic is not None:
            raise NotImplementedError("The special polynomial %s of the Riccati monomial %s has degree 2 and "
                                      "roots of degree 2 over Qbar(x) (riccati.riccati_specials)." %
                                      (found.quadratic.as_expr(), DE.t))
        if len(found.points) != 1:
            # none, or two (of the first kind: (t - alpha1)/(t - alpha2) is a
            # hyperexponential monomial over k(alpha1, alpha2))
            pair = sorted((SpecialPrime(alpha, DE) for alpha in found.points), key=lambda q: str(q.p))
            if len(_RICCATI_PRIMES) > 256:
                _RICCATI_PRIMES.clear()
            _RICCATI_PRIMES[key] = [q.alpha for q in pair]
            return pair
        alpha1 = found.points[0]
    if alpha1 is None:
        raise RuntimeError("riccati_special_primes(): no point and no decision")
    a, b = d.nth(2), d.nth(1)
    first = SpecialPrime(alpha1, DE)
    # sigma0: D(sigma0) == eta*sigma0 + beta, eta == -(2*a*alpha1 + b), beta == -a
    with DecrementLevel(DE):
        fa, fd = frac_in(a*alpha1*2 + b, DE.t)
        ga, gd = frac_in(-a, DE.t)
        try:
            ya, yd = rischDE(fa, fd, ga, gd, DE)
            sigma0: Optional[RationalFunction] = ya.as_element()/yd.as_element()
        except NonElementaryIntegralException:
            sigma0 = None
    primes = [first]
    if sigma0 is not None:
        primes.append(SpecialPrime(alpha1 + sigma0.invert(), DE))
    else:
        from .prde import is_log_deriv_k_t_radical_in_field
        with DecrementLevel(DE):
            la, ld = frac_in(first.lam, DE.t)
            radical = is_log_deriv_k_t_radical_in_field(la, ld, DE)
        if radical is not None:
            raise NotImplementedError("The special polynomial %s of %s is of the second kind (%s*(%s) is a "
                                      "logarithmic derivative)." % (first.p.as_expr(), DE.t, radical[0], first.lam))
    primes.sort(key=lambda q: str(q.p))
    if len(_RICCATI_PRIMES) > 256:
        _RICCATI_PRIMES.clear()
    _RICCATI_PRIMES[key] = [q.alpha for q in primes]
    return primes


def cancellation_degree(f: RationalFunction, w: RationalFunction, DE: DifferentialExtension) -> Optional[int]:
    """
    The integer ``n`` such that ``f - n*w`` is the logarithmic derivative
    ``Dz/z`` of an element ``z`` of ``k*`` (``k`` the field below ``DE.t``),
    or ``None`` when no integer has this property, given that at most one
    has it (no nonzero multiple of ``w`` is a logarithmic derivative in
    ``k*``).

    The parametric logarithmic derivative problem (Section 7.3 of
    Bronstein's book) answers ``(Q, m, v)`` with ``Q*f == m*w + Dv/v``; if
    ``f == n*w + Dz/z`` as well, ``(Q*n - m)*w`` is the logarithmic
    derivative of ``v/z**Q``, so ``Q*n == m``: ``m/Q`` is the only candidate
    and there is none when ``Q`` does not divide ``m``. The candidate is
    returned even when ``f - (m/Q)*w`` is only the logarithmic derivative of
    a radical: the callers use it as a bound, which is then looser but
    sound. ``NotImplementedError`` when the problem cannot be decided.
    """
    with DecrementLevel(DE):
        fa, fd = frac_in(f, DE.t)
        wa, wd = frac_in(w, DE.t)
        found = parametric_log_deriv(fa, fd, wa, wd, DE)
    if found is None:
        return None
    Q, m, _ = found
    if Q == 0 or m % Q:
        return None
    return m//Q


def special_orders(a: TowerPoly, ba: TowerPoly, bd: TowerPoly, cs: Sequence[Fraction2], prime: SpecialPrime,
                   DE: DifferentialExtension) -> tuple[Degree, Degree, Degree]:
    """
    ``(n, nb, nc)`` at the special prime ``p == t - alpha`` of the first
    kind, ``p`` not dividing ``a``: ``nb == nu_p(b)``, ``nc`` the least
    ``nu_p(ci)`` of the right hand sides and ``n`` a lower bound of
    ``nu_p(q)`` for every solution ``q`` in ``k<t>`` of ``a*Dq + b*q ==
    Sum(ci*ci_coefficient)`` (Section 6.2 of Bronstein's book, at ``p``
    instead of ``t``; see the module docstring).
    """
    t = DE.t
    p = prime.p
    nb = order_at(ba, p, t) - order_at(bd, p, t)
    nc = min([order_at(ca, p, t) - order_at(cd, p, t) for ca, cd in cs], default=OO)
    n = min(0, nc - min(0, nb))
    if nb == 0:
        # possible cancellation of the leading coefficients at p
        alpha = prime.alpha
        f = -(ba.eval(alpha)/bd.eval(alpha))/a.eval(alpha)
        m = cancellation_degree(f, prime.lam, DE)
        if m is not None:
            n = min(n, m)
    return (n, nb, nc)


def special_primes_and_others(DE: DifferentialExtension, *polys: TowerPoly
                              ) -> tuple[list[SpecialPrime], list[TowerPoly]]:
    """
    All the special irreducible polynomials of ``DE.t``, all of the first
    kind: those of degree one (:func:`degree_one_special_primes`) and, for
    ``Dt == eta*P(t)`` with constant coefficients over ``C(x)``, the factors
    of ``P`` whose roots are not in the field
    (:func:`constant_coefficient_specials`), or the special polynomial of
    degree 2 of a Riccati monomial over ``QQ(x)`` whose roots are of degree 2
    over ``Qbar(x)`` (:func:`~.riccati.riccati_specials`; its order of
    cancellation in :func:`special_orders` is
    :func:`~.riccati.quadratic_cancellation_order`). ``NotImplementedError``
    when they are not known.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.specials import special_primes_and_others
    >>> x, t = symbols('x t')
    >>> special_primes_and_others(DifferentialExtension.manual([TowerPoly.from_expr(1, x),
    ...     TowerPoly.from_expr(t**4 - 2*t, t)]))
    ([SpecialPrime(TowerPoly(t, t))], [TowerPoly(t**3 - 2, t)])
    """
    try:
        return (degree_one_special_primes(DE, *polys), [])
    except NotImplementedError:
        found = constant_coefficient_specials(DE) if DE.case == 'other_nonlinear' else None
        if found is None and DE.case == 'other_nonlinear' and is_base_level(DE) and _in_t(DE.d, DE).degree() == 2:
            # a Riccati monomial over QQ(x) whose special polynomial has roots
            # of degree 2 over Qbar(x) (riccati.riccati_specials)
            from .riccati import riccati_specials
            quadratic = riccati_specials(DE).quadratic
            if quadratic is not None:
                return ([], [quadratic])
        if found is None:
            raise
        return found


def other_cancellation_order(f: TowerPoly, p: TowerPoly, DE: DifferentialExtension) -> Optional[int]:
    """
    For a special irreducible ``p`` of degree 2 or more with constant
    coefficients, a factor of ``P`` in ``Dt == eta*P(t)`` over ``C(x)``
    (``eta == Du``, ``u`` in ``C(x)``), and ``f`` in ``k[t]`` read modulo
    ``p`` (an element of the residue field ``K == C(x)[t]/(p) ==
    C(theta)(x)``, ``theta`` a constant root of ``p``): the only integer
    ``m`` for which ``f - m*s`` can be a logarithmic derivative in ``K*``,
    ``s == (Dp/p) mod p``, or ``None`` when there is none.

    ``D`` acts on ``K`` coefficientwise (``Dt`` is 0 modulo ``p``). A
    logarithmic derivative in ``K*`` is, at each embedding ``theta ->
    theta_i`` into ``Cbar(x)``, one in ``Cbar(x)``, which has no part left
    by the simple part of Hermite's reduction (its integral is a sum of
    logarithms). The components ``f_j`` (``f == Sum(f_j*theta**j)``) and
    ``s_j == eta*kappa_j`` (``kappa_j`` constants) give, by the
    invertibility of Vandermonde's matrix of the ``theta_i``, ``f_j - h_j
    == m*eta*kappa_j`` for every ``j``, ``h_j`` the simple part of
    ``f_j``; this determines ``m`` (``s != 0``). It is a necessary
    condition only: the candidate is used as a bound, which is then looser
    but sound, as in :func:`cancellation_degree`.
    """
    from .risch import hermite_reduce
    s = derivation(p, DE).exquo(p).rem(p)
    f = f.rem(p)
    x = DE.T[0]
    level = DE.level
    try:
        while len(DE.T) + DE.level > 0:
            DE.decrement_level()
        candidate: Optional[RationalFunction] = None
        for j in range(p.degree()):
            fa, fd = frac_in(f.nth(j), x, cancel=True)
            _, (ha, hd), _ = hermite_reduce(fa, fd, DE)
            rest = f.nth(j) - ha.as_element()/hd.as_element()
            sj = s.nth(j)
            if sj.is_zero:
                if not rest.is_zero:
                    return None
                continue
            m = rest/sj
            if m.has(x):
                return None
            if candidate is None:
                candidate = m
            elif candidate != m:
                return None
    finally:
        while DE.level < level:
            DE.increment_level()
    if candidate is None:
        return None
    q = candidate.as_fraction()
    if q is None or q.denominator != 1:
        return None
    return q.numerator


def _other_orders(a: TowerPoly, ba: TowerPoly, bd: TowerPoly, cs: Sequence[Fraction2], p: TowerPoly,
                  DE: DifferentialExtension) -> tuple[Degree, Degree, Degree]:
    """:func:`special_orders` at a special irreducible ``p`` of degree 2 or
    more with constant coefficients (:func:`other_cancellation_order`), or
    at the quadratic special polynomial of a Riccati monomial
    (:func:`~.riccati.quadratic_cancellation_order`)."""
    t = DE.t
    nb = order_at(ba, p, t) - order_at(bd, p, t)
    nc = min([order_at(ca, p, t) - order_at(cd, p, t) for ca, cd in cs], default=OO)
    n = min(0, nc - min(0, nb))
    if nb == 0:
        # f == -b/a modulo p, through the inverse of bd*a modulo p
        f = -(ba*(bd*a).invert(p)).rem(p)
        if any(c.has(DE.T[0]) for c in p.all_coeffs()):
            # the special polynomial of degree 2 of a Riccati monomial, its
            # roots of degree 2 over Qbar(x) (riccati.py)
            from .riccati import quadratic_cancellation_order
            m = quadratic_cancellation_order(f, p, DE)
        else:
            m = other_cancellation_order(f, p, DE)
        if m is not None:
            n = min(n, m)
    return (n, nb, nc)


def special_denom_degree_one(a: TowerPoly, ba: TowerPoly, bd: TowerPoly, ca: TowerPoly, cd: TowerPoly,
                             primes: Sequence[SpecialPrime], DE: DifferentialExtension,
                             others: Sequence[TowerPoly] = ()
                             ) -> tuple[TowerPoly, TowerPoly, TowerPoly, TowerPoly]:
    """
    The special part of the denominator (``RdeSpecialDenomExp`` of Section
    6.2 of Bronstein's book) at the special primes of degree one ``primes``
    (all the special irreducible polynomials, of the first kind): given
    ``a`` in ``k[t]`` prime to them and ``b``, ``c`` in ``k<t>``, return
    ``(A, B, C, h)`` with ``A``, ``B``, ``C``, ``h`` in ``k[t]`` such that
    for any solution ``q`` in ``k<t>`` of ``a*Dq + b*q == c``, ``r == q*h``
    is in ``k[t]`` and satisfies ``A*Dr + B*r == C``. ``others`` are
    special irreducible polynomials of higher degree with constant
    coefficients (:func:`special_primes_and_others`), treated the same way
    with :func:`other_cancellation_order`.
    """
    a, ba, bd, ca, cd = (_in_t(p, DE) for p in (a, ba, bd, ca, cd))
    one = TowerPoly.one(DE.t)
    pN, pn, dsum = one, one, TowerPoly.zero(DE.t)
    for prime in primes:
        n, nb, nc = special_orders(a, ba, bd, [(ca, cd)], prime, DE)
        N = max(0, -nb, n - nc)
        pN = pN*prime.p**N
        pn = pn*prime.p**-n
        dsum = dsum + prime.dp_over_p.mul_ground(n)
    for other in others:
        n, nb, nc = _other_orders(a, ba, bd, [(ca, cd)], other, DE)
        N = max(0, -nb, n - nc)
        pN = pN*other**N
        pn = pn*other**-n
        dsum = dsum + derivation(other, DE).exquo(other).mul_ground(n)
    # q == r/h: a*Dr + (b - a*Dh/h)*r == c*h with Dh/h == -Sum(n*Dp/p),
    # multiplied by p**N to clear the denominators of b and c*h
    A = a*pN
    B = (ba*pN).exquo(bd) + a*dsum*pN
    C = (ca*pN*pn).exquo(cd)
    return (A, B, C, pn)


def prde_special_denom_degree_one(a: TowerPoly, ba: TowerPoly, bd: TowerPoly, G: Sequence[Fraction2],
                                  primes: Sequence[SpecialPrime], DE: DifferentialExtension,
                                  others: Sequence[TowerPoly] = ()
                                  ) -> tuple[TowerPoly, TowerPoly, list[Fraction2], TowerPoly]:
    """
    The parametric version of :func:`special_denom_degree_one`
    (``ParamRdeSpecialDenomExp`` of Section 7.1 of Bronstein's book): return
    ``(A, B, GG, h)`` such that for any solution ``c1, ..., cm`` in
    ``Const(k)`` and ``q`` in ``k<t>`` of ``a*Dq + b*q == Sum(ci*gi)``,
    ``r == q*h`` is in ``k[t]`` and satisfies ``A*Dr + B*r ==
    Sum(ci*ggi)``.
    """
    a, ba, bd = (_in_t(p, DE) for p in (a, ba, bd))
    G = [(_in_t(ga, DE), _in_t(gd, DE)) for ga, gd in G]
    one = TowerPoly.one(DE.t)
    pN, pn, dsum = one, one, TowerPoly.zero(DE.t)
    for prime in primes:
        n, nb, _ = special_orders(a, ba, bd, G, prime, DE)
        N = max(0, -nb)
        pN = pN*prime.p**N
        pn = pn*prime.p**-n
        dsum = dsum + prime.dp_over_p.mul_ground(n)
    for other in others:
        n, nb, _ = _other_orders(a, ba, bd, G, other, DE)
        N = max(0, -nb)
        pN = pN*other**N
        pn = pn*other**-n
        dsum = dsum + derivation(other, DE).exquo(other).mul_ground(n)
    A = a*pN
    B = (ba*pN).exquo(bd) + a*dsum*pN
    GG = [(ga*pN*pn).cancel(gd, include=True) for ga, gd in G]
    return (A, B, GG, pn)


def linear_cancellation_degree(u: RationalFunction, v: RationalFunction, DE: DifferentialExtension
                               ) -> Optional[int]:
    """
    For a linear monomial ``Dt == eta*t + beta`` without special polynomial,
    the integer ``n`` such that ``Dy - eta*y == u + n*v`` has a solution
    ``y`` in ``k``, or ``None`` when there is none, assuming ``v`` is
    ``beta`` up to a nonzero constant factor (then at most one ``n`` has
    one: two would give a solution of ``Dy - eta*y == beta``, a special
    polynomial). Found by the parametric Risch differential equation over
    ``k`` (Section 7.1 of Bronstein's book) with the right hand sides ``u``
    and ``v``: the pairs ``(c1, c2)`` of constants for which ``Dy - eta*y ==
    c1*u + c2*v`` is solvable form a subspace, and ``n == c2/c1`` for its
    vectors with ``c1 != 0``. A ratio which is not an integer (or not a
    number: a parameter) gives ``None``.
    """
    d = _in_t(DE.d, DE)
    eta = d.nth(1)
    with DecrementLevel(DE):
        fa, fd = frac_in(-eta, DE.t)
        G = [frac_in(u, DE.t), frac_in(v, DE.t)]
        _, A = param_rischDE(fa, fd, G, DE)
    pairs = [[w.element(0), w.element(1)] for w in A.nullspace()]
    if not pairs:
        return None
    R, pivots = FieldMatrix.from_rows(pairs).rref()
    if len(pivots) > 1:
        raise NotImplementedError("Dy - eta*y == u + n*v is solvable for every n: %s is not a monomial "
                                  "without special polynomials." % (DE.t,))
    if not pivots or pivots[0] != 0:
        # no solution, or only with c1 == 0
        return None
    # the row (1, c2/c1)
    return R.entry(0, 1).as_int()


def linear_bound_degree(a: TowerPoly, b: TowerPoly, dc: int, DE: DifferentialExtension) -> Degree:
    """
    A bound on the degree of the solutions ``q`` in ``k[t]`` of ``a*Dq +
    b*q == c`` (or of the parametric problem, ``dc`` the largest degree of
    the right hand sides) for a linear monomial ``Dt == eta*t + beta``,
    ``beta != 0`` (the case ``'other_linear'``); ``a != 0``. See the module
    docstring for the derivation: ``RdeBoundDegreeExp`` of Section 6.3 of
    Bronstein's book in ``s == t - a0`` when there is a special polynomial
    ``t - a0``, otherwise bounds from the two highest coefficients.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.specials import linear_bound_degree
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(-t/x + 1/x**2, t)])
    >>> P = lambda e: TowerPoly.from_expr(e, t)
    >>> linear_bound_degree(P(t), P(1), 1, DE)  # t*Dq + q == (x + 1/x)*t: q == x*t == log(x)
    1

    Here ``D(q_1) + eta*q_1`` vanishes for ``q_1 == x`` (``eta == -1/x``), so
    the bound ``max(0, deg(c) - deg(a))`` of a hyperexponential monomial
    would miss the solution.
    """
    a, b = _in_t(a, DE), _in_t(b, DE)
    d = _in_t(DE.d, DE)
    eta, beta = d.nth(1), d.nth(0)
    da, db = a.degree(), b.degree()
    a0 = linear_special_point(DE)
    if a0 is not None:
        # RdeBoundDegreeExp in s == t - a0, Ds == eta*s
        n = max(0, dc - max(db, da))
        if da == db:
            m = cancellation_degree(-b.LC()/a.LC(), eta, DE)
            if m is not None:
                n = max(n, m)
        return n
    if b.is_zero or db < da - 1:
        return max(0, dc - da + 1)
    if db > da:
        return max(0, dc - db)
    alpha = -b.LC()/a.LC()
    if db == da:
        try:
            with DecrementLevel(DE):
                fa, fd = frac_in(alpha, DE.t)
                wa, wd = frac_in(eta, DE.t)
                top = parametric_log_deriv(fa, fd, wa, wd, DE)
        except NotImplementedError:
            # undecided: the bound below holds whether the highest
            # coefficients cancel or not
            top = (1, 0, _ONE)
        if top is None:
            # the highest coefficient lc(a)*(D(q_n) + n*eta*q_n) + lc(b)*q_n never vanishes
            return max(0, dc - da)
        gamma = (a.nth(da - 1)*alpha + b.nth(da - 1))/a.LC()
        n = max(0, dc - da + 1)
        m = linear_cancellation_degree(-gamma, -beta, DE)
    else:
        # db == da - 1
        n = max(0, dc - da + 1)
        m = linear_cancellation_degree(alpha, -beta, DE)
    if m is not None:
        n = max(n, m)
    return n
