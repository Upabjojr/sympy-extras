"""Cauchy principal values of definite integrals: poles on the range of
integration, and the symmetric limit at infinity.

The principal value of an integral whose integrand has poles
`c_1 < \\cdots < c_n` inside the range `(a, b)` is the limit of the
integral with symmetric holes around them,

.. math::

    \\mathrm{PV}\\int_a^b f\\, dx = \\lim_{\\epsilon \\to 0^+}
    \\int_{(a, b) \\setminus \\bigcup_i (c_i - \\epsilon, c_i + \\epsilon)} f\\, dx,

and over the real line the two ends tend to infinity together,
`\\lim_{R \\to \\infty} \\int_{-R}^{R}`; where the integral converges it
is its value [Henrici]_, section 14.1 (the Cauchy principal value),
[EstradaKanwal]_, chapter 2. The limit exists at a simple pole (the
divergent parts ``log(epsilon)`` of the two sides cancel) and at the
poles whose principal part has odd orders only, and not at a pole with a
nonzero coefficient of an even order (``1/x**2`` diverges to ``+oo`` on
both sides). Six exact methods, each a theorem with the conditions
checked:

1. **Rational functions over a segment** `(a, b)`, the ends any
   (complex or symbolic) numbers, the path the straight segment
   `x = a + t(b - a)`, `0 \\le t \\le 1`
   (:func:`rational_principal_value`). With the partial fractions
   `S(x) + \\sum_r \\sum_j c_{r,j}/(x - r)^j` and `t_r = (r - a)/(b - a)`,
   a pole off the closed segment contributes

   .. math::

       c_{r,1} \\log\\frac{b - r}{a - r} + \\sum_{j \\ge 2}
       \\frac{c_{r,j}}{1 - j} \\big((b - r)^{1 - j} - (a - r)^{1 - j}\\big),

   the principal logarithm being continuous along the path (``x - r``
   stays in one open half plane of the direction of the path, so
   ``(b - r)/(a - r) = 1 - 1/t_r`` is never on the cut); a pole inside
   the open segment (`t_r` real, `0 < t_r < 1`) contributes
   `c_{r,1} \\log((b - r)/(r - a))` (the symmetric holes cut the
   logarithms at `\\pm\\epsilon (b - a)`, whose quotient is ``-1``), its
   terms of odd order `j \\ge 3` as above (the holes cancel), and a
   nonzero term of even order makes the principal value diverge. A pole at
   an end makes the integral diverge and is refused.

2. **Rational functions over the real line** with `\\deg Q \\ge \\deg P + 1`
   (:func:`rational_principal_value`): the real segment indented above the
   real poles by half circles of radius `\\epsilon` and closed by the half
   circle `|z| = R` in the upper half plane gives [Ahlfors]_, 4.5.3,
   example 4, [Mitrinovic]_, chapter 4,

   .. math::

       \\mathrm{PV}\\int_{-\\infty}^\\infty R\\, dx = 2\\pi i \\sum_{\\operatorname{Im} z > 0}
       \\operatorname{Res} R + \\pi i \\sum_{z \\in \\mathbb{R}} \\operatorname{Res} R
       - \\pi i \\lim_{x \\to \\infty} x R(x),

   the small half circles giving `-\\pi i` times the residue at a pole with
   no even orders in its principal part (the odd powers `(z - r)^{-j}`,
   `j \\ge 3`, integrate to zero over them), the large one `\\pi i c` for
   `R = c/z + O(1/z^2)`. Over a half line `(a, \\infty)` (and
   `(-\\infty, b)` by `x \\to -x`), `\\deg Q \\ge \\deg P + 2`, the formula of
   the segment as `b \\to \\infty`: the logarithms `c_{r,1} \\log b` sum to
   zero (the residues of a function which is `O(1/x^2)` sum to zero) and a
   pole off the closed half line contributes
   `-c_{r,1} \\log(a - r) - \\sum_{j \\ge 2} c_{r,j} (a - r)^{1 - j}/(1 - j)`,
   one inside it `-c_{r,1} \\log(r - a)` and its odd orders.

3. **Sums of exponentials times rational functions over the real line**,
   `f = \\sum_k R_k(x) e^{i k x}` with real frequencies `k` (the sines and
   cosines of linear arguments written as exponentials,
   :func:`fourier_principal_value`): each term by the indented contour of
   Jordan's lemma, in the upper half plane for `k > 0` and the lower one
   for `k < 0` (`\\deg Q_k \\ge \\deg P_k + 1`), the term `k = 0` by the
   second method,

   .. math::

       \\mathrm{FP}_k = \\pm 2\\pi i \\sum_{\\pm \\operatorname{Im} z > 0}
       \\operatorname{Res} R_k e^{ikz} \\pm \\pi i \\sum_{z \\in \\mathbb{R}}
       \\operatorname{Res} R_k e^{ikz}.

   A term alone need not have a principal value (``sin(x)**2/x**2`` is
   ``(2 - exp(2*I*x) - exp(-2*I*x))/(4*x**2)``): with the small half
   circles each contour gives Hadamard's finite part `\\mathrm{FP}_k` of
   the symmetric excision, the divergent parts being the powers
   `\\epsilon^{1-j}` of the even orders `j` of the Laurent coefficients
   `d_{k,j}` of `R_k e^{ikz}` at the real poles; these sum to zero, and the
   principal value of `f` is `\\sum_k \\mathrm{FP}_k`, exactly when
   `\\sum_k d_{k,j} = 0` for every real pole and every even `j \\ge 2`,
   which is checked [EstradaKanwal]_, 2.4. Over `(0, \\infty)` an even
   integrand gives half of the integral over the line (its term `k = 0` is
   even, `O(1/x^2)`, and the others converge by Dirichlet's test).
   Parameters not known to be real give cases (gaps round, task IC): all
   real, by this method, and the poles off the real line, where the
   principal value is the integral itself
   (:func:`~sympy_extras.integrals.residues.crossing_oscillatory_integral`).

4. **An antiderivative over the real line** (:func:`symmetric_principal_value`):
   with `F` an antiderivative on each interval between the points `c_i`
   where `f` is singular or `F` jumps, the value is
   `\\lim_{R \\to \\infty} (F(R) - F(-R)) - \\sum_i \\lim_{\\epsilon \\to 0^+}
   (F(c_i + \\epsilon) - F(c_i - \\epsilon))`, each limit taken as one
   limit; over a finite range this is
   :func:`~sympy_extras.integrals.antiderivative.principal_value_integral`,
   which :func:`cauchy_principal_value` calls.

5. **The poles subtracted** (:func:`subtracted_principal_value`): with
   `r_p = \\lim_{x \\to p} (x - p) f` at each pole inside the range and the
   kernel `K(u) = 1/u` (a finite range) or `1/(u (1 + u^2))` (an infinite
   end, so that nothing is added at infinity), `f - \\sum_p r_p K(x - p)`
   has removable singularities there and is integrated as an ordinary
   integral by :func:`~sympy_extras.integrals.definite.definite_integral`,
   and the principal values of the kernels are elementary
   ([EstradaKanwal]_, 2.2: the principal value is the integral of the
   regular part plus that of the singular part).

6. **Powers of** `x` **times rational functions over** `(0, \\infty)`
   with simple poles on the positive axis (:func:`keyhole_principal_value`,
   gaps round, task IC): the keyhole contour indented at those poles,
   ``x**s/(1 - x)`` is ``pi*cot(pi*s)`` for ``-1 < re(s) < 0``.

The positions of the poles (on the path or not, in which half plane) are
decided exactly, for numbers, or by
:func:`~sympy_extras.assumptions.ask.ask` under the assumptions; a
position decided only at a sample of the parameters is not accepted, and
nothing is returned. Whether the principal value is the default meaning
of an integral which diverges at a pole is a decision of
:func:`~sympy_extras.integrals.definite.definite_integral`
(``principal_value=True``), see ``docs/conventions.md``.

The module works on the expressions of the typed core
(:mod:`sympy_extras.core`) and imports no SymPy: the poles, residues and
principal parts of :mod:`.residues`. :mod:`.principalvalues_sympy` is
its face on SymPy objects.

Examples
========

>>> from sympy_extras.core import symbols, oo, Integer, I
>>> from sympy_extras.functions import cos, exp, sin
>>> from sympy_extras.integrals.principalvalues import cauchy_principal_value
>>> x = symbols('x')
>>> a, b = symbols('a b', positive=True)
>>> cauchy_principal_value(1/x, x, -oo, oo)
ConditionalValue(0)
>>> cauchy_principal_value(1/(x - 2), x, Integer(0), Integer(8))
ConditionalValue(log(3))
>>> cauchy_principal_value(cos(a*x)/(b**2 - x**2), x, -oo, oo)
ConditionalValue(pi*sin(a*b)/b)
>>> cauchy_principal_value(exp(I*x)*sin(x)/x, x, -oo, oo)
ConditionalValue(pi/2)

References
==========

.. [Ahlfors] L. V. Ahlfors, *Complex Analysis*, 3rd ed., McGraw-Hill,
   1979, chapter 4, section 5.3 (example 4: the indented contour).
.. [Henrici] P. Henrici, *Applied and Computational Complex Analysis*,
   vol. 3, Wiley, 1986, section 14.1 (Cauchy principal values and the
   Plemelj formulas).
.. [EstradaKanwal] R. Estrada, R. P. Kanwal, *Singular Integral
   Equations*, Birkhäuser, 2000, chapter 2 (principal values and finite
   parts).
.. [Mitrinovic] D. S. Mitrinović, J. D. Kečkić, *The Cauchy Method of
   Residues: Theory and Applications*, Reidel, 1984, chapter 4 (principal
   values of integrals).
"""
from __future__ import annotations

import itertools
from typing import Callable, Final, Optional, Sequence

from sympy_extras._numeric import proved_zero, reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, or_
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.relational import eq, gt, lt, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.elementary.complexes import Im, Re, im, re
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise, piecewise
from sympy_extras.functions.elementary.trigonometric import Cos, Sin
from sympy_extras.functions.special.error_functions import Chi, ChiNode, Ci, CiNode
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.rationaltools import together
from sympy_extras.sets.sets import Reals
from sympy_extras.settings import settings
from .conditions import ConditionalValue
from .integral import Integral
from .residues import (_divide, _Fraction, _fresh, _is_bad, _light, _numerically, _part, _Pole, _principal_part,
                       _replace, _residue, _tidy, _with_facts, poles, rational_function)

__all__ = ['cauchy_principal_value', 'rational_principal_value', 'fourier_principal_value',
           'symmetric_principal_value', 'subtracted_principal_value', 'keyhole_principal_value']

#: where a pole lies with respect to the path: off its closure, inside it,
#: or at an end
_OFF: Final = 'off'
#: the names of the dummies of the parameters
_COUNTER = itertools.count()
#: the most parameters of frequencies split into the cases of their signs
_MAX_CASES: Final = 2
_INSIDE: Final = 'inside'
_END: Final = 'end'


def _budget() -> Optional[float]:
    return settings.timeout


def _minus(e: Expr) -> Expr:
    return mul(Integer(-1), e)


def _difference(p: Expr, q: Expr) -> Expr:
    return add(p, _minus(q))


def _quotient(p: Expr, q: Expr) -> Expr:
    return mul(p, pow(q, Integer(-1)))


def _finite(e: Expr) -> bool:
    """Whether ``e`` is a finite end (a symbol is one: it stands for a
    number)."""
    return e.is_finite is True or not e.has(oo, S.NegativeInfinity, zoo, nan)


def _is_zero(c: Expr) -> Optional[bool]:
    """Whether ``c`` is zero: ``True`` when proved, ``False`` when proved
    not, ``None`` when undecided."""
    if c == 0:
        return True
    cancelled = attempt(lambda: cancel(expand(c)), _budget(), native=True)
    if cancelled is not None and cancelled == 0:
        return True
    if c.is_zero is False:
        return False
    if c.is_number:
        if proved_zero(c):
            return True
        # a number whose reliable value (hidden zeros proved) is clearly
        # not zero
        value = reliable_complex(c, 30)
        if value is not None and abs(value) > 1e-20:
            return False
    return None


# ---------------------------------------------------------------------------
# Positions of the poles

def _signed_part(e: Expr, real: bool, assumptions: Assumptions) -> Optional[Expr]:
    """The real (or imaginary) part of ``e`` for the values of its
    parameters which the assumptions allow, each replaced by a dummy with
    the sign the assumptions give it (positive, negative or real), so that
    ``log(I*b)`` is ``log(b) + I*pi/2`` for ``b > 0``; ``None`` when a
    parameter is not known real or the part keeps ``re``, ``im`` or ``I``
    (the residues' ``_part`` with real dummies only)."""
    rule: dict[Basic, Basic] = {}
    for s in sorted(e.free_symbols, key=lambda t: str(t)):
        if not isinstance(s, Symbol):
            return None
        name = '%s_%d' % (s.name, next(_COUNTER))
        if s.is_positive or ask(gt(s, 0), assumptions) is True:
            rule[s] = Dummy(name, positive=True)
        elif s.is_negative or ask(lt(s, 0), assumptions) is True:
            rule[s] = Dummy(name, negative=True)
        elif s.is_extended_real or ask(element(s, Reals), assumptions) is True:
            rule[s] = Dummy(name, real=True)
        else:
            return None
    back: dict[Basic, Basic] = {d: s for s, d in rule.items()}
    replaced = _replace(e, rule)
    found = attempt(lambda: expand(re(replaced) if real else im(replaced), complex=True), _budget(), native=True)
    if found is None or found.has(Re, Im, I):
        return None
    return _replace(found, back)


class _Placer:
    """Decides the positions of the poles: questions about numbers by
    their reliable values (:func:`.residues._numerically`), about
    parameters by :func:`~sympy_extras.assumptions.ask.ask` under the
    assumptions; never at a sample of the parameters (the residues'
    ``_Locator`` does that, and then verifies the value by a quadrature,
    which a principal value would fail)."""

    def __init__(self, assumptions: Assumptions) -> None:
        self.assumptions: Final[Assumptions] = assumptions
        #: the conditions on the parameters which the assumptions do not
        #: settle, under which the poles are those found (no two of them
        #: meet, the leading coefficient of the denominator is not zero)
        self.conditions: Final[list[Boolean]] = []

    def require(self, e: Expr) -> bool:
        """Whether ``e != 0``, the statement added to :attr:`conditions`
        when the assumptions do not settle it; ``False`` when ``e`` is
        zero."""
        if not e.free_symbols:
            return _is_zero(e) is False
        if self.decide(ne(e, 0)) is True:
            return True
        if _is_zero(e) is True:
            return False
        # a real or an imaginary part known not to vanish (b + sqrt(-c**2),
        # the distance of two poles, for b > 0 and c > 0)
        for real in (True, False):
            part = _signed_part(e, real, self.assumptions)
            if part is not None and part != 0 and self.decide(ne(part, 0)) is True:
                return True
        # a number times a product of powers of parameters is zero where
        # one of them is: Ne(b, 0) for 2*b, Ne(b, 0) & Ne(c, 0) for b*c**2
        _, rest = e.as_coeff_Mul()
        statements: list[Boolean] = []
        for factor in Mul.make_args(rest):
            base = factor.base if isinstance(factor, Pow) and isinstance(factor.exp, Integer) \
                and factor.exp.p > 0 else factor
            statement = ne(base, 0)
            if statement not in statements:
                statements.append(statement)
        for statement in statements:
            if self.decide(statement) is not True and statement not in self.conditions:
                self.conditions.append(statement)
        return True

    def decide(self, query: Boolean) -> Optional[bool]:
        if isinstance(query, BooleanTrue):
            return True
        if isinstance(query, BooleanFalse):
            return False
        if not query.free_symbols:
            verdict = _numerically(query)
            if verdict is not None:
                return verdict
        return attempt(lambda: ask(query, self.assumptions), _budget(), native=True)

    def imaginary_sign(self, point: Expr, numeric: bool = False) -> Optional[int]:
        """The sign of the imaginary part of ``point``: ``1``, ``-1``,
        ``0`` (real) or ``None``; ``numeric`` for a ``CRootOf`` (or an
        expression of one), whose value places it."""
        if point.is_extended_real is True:
            return 0
        if numeric and not point.free_symbols:
            value = numeric_value(point, 100)
            if value is None:
                return None
            if value.imag == 0:
                # (a real root is known real to the core: not one which
                # rounds to the real line)
                return None
            return 1 if value.imag > 0 else -1
        if point.free_symbols and self.decide(element(point, Reals)) is True:
            return 0
        imaginary: Optional[Expr] = None
        if point.free_symbols:
            imaginary = _signed_part(point, False, self.assumptions)
        if imaginary is None:
            imaginary = im(point)
        if imaginary == 0:
            return 0
        if self.decide(gt(imaginary, 0)):
            return 1
        if self.decide(lt(imaginary, 0)):
            return -1
        if self.decide(element(point, Reals)):
            return 0
        return None


def _found_poles(fraction: _Fraction, locator: _Placer) -> Optional[list[_Pole]]:
    """The poles of ``fraction``, the generic ones when they depend on the
    parameters: the values at which two of them meet (their multiplicity
    changes, and with it the value: the principal value of ``1/(x**2 -
    b**2)`` over the real line is 0 for real ``b != 0`` and does not exist
    at ``b = 0``) or the leading coefficient of the denominator vanishes
    are excluded by conditions on ``locator``."""
    found = poles(fraction.denominator)
    if found is None:
        return None
    lead = fraction.denominator.coefficients[0]
    if lead.free_symbols and not locator.require(lead):
        return None
    for i, p in enumerate(found):
        for q in found[i + 1:]:
            if not p.point.free_symbols and not q.point.free_symbols:
                continue
            distance = attempt(lambda: cancel(_difference(p.point, q.point)), _budget(), native=True)
            if distance is None or not locator.require(distance):
                return None
    return found


def _sign_of(e: Expr, locator: _Placer) -> Optional[int]:
    """The sign of a real ``e``: ``1``, ``-1``, ``0`` or ``None``."""
    if e == 0:
        return 0
    if locator.decide(gt(e, 0)):
        return 1
    if locator.decide(lt(e, 0)):
        return -1
    if locator.decide(eq(e, 0)):
        return 0
    return None


def _is_real(e: Expr, locator: _Placer, numeric: bool = False) -> Optional[bool]:
    """Whether ``e`` is real: ``None`` when undecided."""
    sign = locator.imaginary_sign(e, numeric)
    if sign is None:
        return None
    return sign == 0


def _place_on_segment(pole: _Pole, lower: Expr, upper: Expr, locator: _Placer) -> Optional[str]:
    """Where the pole lies with respect to the straight segment from
    ``lower`` to ``upper``: :data:`_OFF`, :data:`_INSIDE` or
    :data:`_END`; ``None`` when undecided. The pole is on the line of the
    segment when ``t = (r - lower)/(upper - lower)`` is real, and on the
    segment when moreover ``0 <= t <= 1``."""
    t = _quotient(_difference(pole.point, lower), _difference(upper, lower))
    if t.free_symbols:
        cancelled = attempt(lambda: cancel(t), _budget(), native=True)
        if cancelled is not None:
            t = cancelled
    real = _is_real(t, locator, pole.numeric and not lower.free_symbols and not upper.free_symbols)
    if real is None:
        return None
    if not real:
        return _OFF
    below = _sign_of(t, locator)
    above = _sign_of(_difference(t, S.One), locator)
    if below is None or above is None:
        return None
    if below == 0 or above == 0:
        return _END
    if below < 0 or above > 0:
        return _OFF
    return _INSIDE


def _place_on_ray(pole: _Pole, lower: Expr, locator: _Placer) -> Optional[str]:
    """Where the pole lies with respect to the ray ``(lower, oo)`` of the
    real line (``lower`` real)."""
    real = _is_real(pole.point, locator, pole.numeric)
    if real is None:
        return None
    if not real:
        return _OFF
    sign = _sign_of(_difference(pole.point, lower), locator)
    if sign is None:
        return None
    if sign == 0:
        return _END
    return _INSIDE if sign > 0 else _OFF


# ---------------------------------------------------------------------------
# 1. and 2.: rational functions

def _power_term(c: Expr, j: int, to_upper: Optional[Expr], to_lower: Expr) -> Expr:
    """``c/(1 - j) * (to_upper**(1 - j) - to_lower**(1 - j))``, the integral
    of ``c/(x - r)**j``; without ``to_upper`` (an infinite end) its
    term at the lower end only."""
    power = Integer(1 - j)
    ends = _minus(pow(to_lower, power)) if to_upper is None else _difference(pow(to_upper, power),
                                                                             pow(to_lower, power))
    return mul(c, pow(power, Integer(-1)), ends)


def _principal_terms(proper: _Fraction, pole: _Pole, place: str, to_upper: Optional[Expr],
                     to_lower: Expr, inside_lower: Expr) -> Optional[list[Expr]]:
    """The terms of the principal part of ``proper`` at the pole,
    integrated: ``to_upper`` and ``to_lower`` are ``upper - r`` and ``lower
    - r`` (``to_upper`` ``None`` for an infinite end, where the logarithms
    cancel between the poles), ``inside_lower`` is ``r - lower``, the
    argument of the logarithm at the lower side of a pole inside."""
    terms: list[Expr] = []
    for j, c in enumerate(_principal_part(proper, pole), start=1):
        zero = _is_zero(c)
        if zero is True:
            continue
        if place == _INSIDE and j % 2 == 0:
            # a term of even order: the two sides diverge to infinities of
            # one sign, and the principal value does not exist
            return None
        if zero is None and place == _INSIDE and j > 1:
            return None
        if j == 1:
            below = inside_lower if place == _INSIDE else to_lower
            if to_upper is None:
                terms.append(_minus(mul(c, log(below))))
            else:
                terms.append(mul(c, log(_quotient(to_upper, below))))
        else:
            terms.append(_power_term(c, j, to_upper, to_lower))
    return terms


def _polynomial_integral(quotient_coefficients: tuple[Expr, ...], lower: Expr, upper: Expr) -> Expr:
    n = len(quotient_coefficients) - 1
    terms: list[Expr] = []
    for i, c in enumerate(quotient_coefficients):
        k = Integer(n - i + 1)
        terms.append(mul(c, pow(k, Integer(-1)), _difference(pow(upper, k), pow(lower, k))))
    return add(*terms)


def _segment_value(fraction: _Fraction, lower: Expr, upper: Expr, locator: _Placer) -> Optional[Expr]:
    """The principal value over the straight segment (method 1)."""
    found = _found_poles(fraction, locator)
    if found is None:
        return None
    quotient, remainder = _divide(fraction.numerator, fraction.denominator)
    terms: list[Expr] = []
    if not quotient.is_zero:
        terms.append(_polynomial_integral(quotient.coefficients, lower, upper))
    if not remainder.is_zero:
        proper = _Fraction(remainder, fraction.denominator, fraction.x)
        for pole in found:
            place = _place_on_segment(pole, lower, upper, locator)
            if place is None or place == _END:
                return None
            r = pole.point
            found_terms = _principal_terms(proper, pole, place, _difference(upper, r), _difference(lower, r),
                                           _difference(r, lower))
            if found_terms is None:
                return None
            terms.extend(found_terms)
    return add(*terms)


def _ray_value(fraction: _Fraction, lower: Expr, locator: _Placer) -> Optional[Expr]:
    """The principal value over ``(lower, oo)``, ``deg Q >= deg P + 2``
    (method 2, the half line)."""
    if fraction.excess < 2:
        return None
    found = _found_poles(fraction, locator)
    if found is None:
        return None
    terms: list[Expr] = []
    for pole in found:
        place = _place_on_ray(pole, lower, locator)
        if place is None or place == _END:
            return None
        r = pole.point
        found_terms = _principal_terms(fraction, pole, place, None, _difference(lower, r), _difference(r, lower))
        if found_terms is None:
            return None
        terms.extend(found_terms)
    return add(*terms)


class _RealPole:
    """The Laurent coefficients ``d_1, ..., d_m`` at a real pole of a term
    of the sum of method 3 (method 2 is its term ``k = 0``)."""

    __slots__ = ('point', 'coefficients')

    def __init__(self, point: Expr, coefficients: list[Expr]) -> None:
        self.point: Final[Expr] = point
        self.coefficients: Final[list[Expr]] = coefficients


def _laurent(fraction: _Fraction, pole: _Pole, k: Expr) -> list[Expr]:
    """The coefficients ``d_1, ..., d_m`` of ``(z - r)**(-j)`` in the
    Laurent expansion of ``R(z)*exp(I*k*z)`` at the pole ``r`` of ``R``:
    ``d_j = exp(I*k*r) sum_{i >= j} c_i (I*k)**(i - j)/(i - j)!`` with
    ``c_i`` the principal part of ``R``."""
    c = _principal_part(fraction, pole)
    m = len(c)
    phase = exp(mul(I, k, pole.point)) if k != 0 else S.One
    found: list[Expr] = []
    for j in range(1, m + 1):
        total: Expr = S.Zero
        for i in range(j, m + 1):
            total = add(total, mul(c[i - 1], pow(mul(I, k), Integer(i - j)),
                                   pow(factorial(Integer(i - j)), Integer(-1))))
        found.append(mul(phase, total))
    return found


def _line_term(fraction: _Fraction, k: Expr, sign: int, locator: _Placer,
               real_poles: list[_RealPole]) -> Optional[Expr]:
    """Hadamard's finite part of the symmetric excision of
    ``Integral(R(x)*exp(I*k*x), (x, -oo, oo))`` by the indented contour in
    the upper half plane (``sign`` 1, and 0 for ``k = 0``, with the half
    circle at infinity) or the lower one (``sign`` -1); the Laurent
    coefficients at the real poles are appended to ``real_poles``."""
    if fraction.excess < 1:
        return None
    found = _found_poles(fraction, locator)
    if found is None:
        return None
    z = _fresh('z')
    factor = exp(mul(I, k, z)) if k != 0 else S.One
    closed = 1 if sign >= 0 else -1
    total: Expr = S.Zero
    for pole in found:
        s = locator.imaginary_sign(pole.point, pole.numeric)
        if s is None:
            return None
        if s != 0 and s != closed:
            continue
        value = _residue(fraction, pole, factor, z)
        if value is None:
            return None
        if s == 0:
            real_poles.append(_RealPole(pole.point, _laurent(fraction, pole, k)))
            total = add(total, mul(Integer(closed), pi, I, value))
        else:
            total = add(total, mul(Integer(2 * closed), pi, I, value))
    if sign == 0 and fraction.excess == 1:
        # the half circle at infinity: R = c/z + O(1/z**2)
        c = _quotient(fraction.numerator.coefficients[0], fraction.denominator.coefficients[0])
        total = add(total, _minus(mul(pi, I, c)))
    return total


def _even_orders_cancel(real_poles: list[_RealPole]) -> bool:
    """Whether the coefficients of the even orders ``j >= 2`` of the
    Laurent expansions at each real pole sum to zero over the terms: the
    poles equal as expressions are grouped (two equal poles written
    differently are checked apart, which can only refuse)."""
    groups: dict[Expr, list[_RealPole]] = {}
    for pole in real_poles:
        groups.setdefault(expand(pole.point), []).append(pole)
    for members in groups.values():
        order = max(len(p.coefficients) for p in members)
        for j in range(2, order + 1, 2):
            total = add(*[p.coefficients[j - 1] for p in members if len(p.coefficients) >= j])
            if _is_zero(total) is not True:
                return False
    return True


def rational_principal_value(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                             assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """The principal value of ``Integral(R(x), (x, a, b))`` for a rational
    function ``R``: over a segment between any two finite ends (the
    straight path, complex and symbolic ends allowed), over the real line
    (``deg Q >= deg P + 1``, the symmetric limit at infinity) and over a
    half line with a real end (``deg Q >= deg P + 2``); see the methods 1
    and 2 of the module. ``None`` when a pole is at an end, a pole on the
    range has a term of even order, a position is undecided, or the
    integral diverges at infinity.

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo, Integer
    >>> from sympy_extras.integrals.principalvalues import rational_principal_value
    >>> x, a = symbols('x a')
    >>> rational_principal_value(1/((x - 2)*(x - 1)), x, Integer(0), Integer(3))
    ConditionalValue(-2*log(2))
    >>> rational_principal_value(1/(x - a), x, a - 1, a + 1)
    ConditionalValue(0)
    >>> rational_principal_value(x/(x**2 + 1), x, -oo, oo)
    ConditionalValue(0)
    >>> rational_principal_value(1/(x**2 - 1), x, Integer(0), oo)
    ConditionalValue(0)
    >>> rational_principal_value(1/x**2, x, Integer(-1), Integer(1)) is None
    True
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    if not e.has(x) or lower.has(x) or upper.has(x):
        return None
    fraction = rational_function(e, x)
    if fraction is None:
        return None
    locator = _Placer(assumptions)
    value: Optional[Expr] = None
    if lower == S.NegativeInfinity and upper == oo:
        real_poles: list[_RealPole] = []
        value = _line_term(fraction, S.Zero, 0, locator, real_poles)
        if value is not None and not _even_orders_cancel(real_poles):
            return None
    elif upper == oo and _finite(lower):
        if _is_real(lower, locator) is not True:
            return None
        value = _ray_value(fraction, lower, locator)
    elif lower == S.NegativeInfinity and _finite(upper):
        if _is_real(upper, locator) is not True:
            return None
        mirrored = rational_function(_replace(e, {x: _minus(x)}), x)
        if mirrored is None:
            return None
        value = _ray_value(mirrored, _minus(upper), locator)
    elif _finite(lower) and _finite(upper):
        if _is_zero(_difference(upper, lower)) is not False:
            return None
        value = _segment_value(fraction, lower, upper, locator)
    if value is None:
        return None
    real_path = _is_real(lower, locator) is True and _is_real(upper, locator) is True
    return _finished(value, e, x, real_path, locator)


# ---------------------------------------------------------------------------
# 3.: exponentials times rational functions

#: the most terms of the exponential form of an integrand (a power of a
#: sum of sines multiplies them out)
_MAX_TERMS: Final = 200


def _linear_frequency(u: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(k, c)`` with ``u == I*k*x + c``, ``k`` and ``c`` free of ``x``."""
    slope = expand(u.diff(x))
    if slope.has(x):
        return None
    offset = expand(_difference(u, mul(slope, x)))
    if offset.has(x):
        return None
    return expand(mul(Integer(-1), I, slope)), offset


def _merged(groups: list[dict[Expr, Expr]], product: bool) -> Optional[dict[Expr, Expr]]:
    """The sum (or the product) of the exponential forms ``groups``."""
    if not product:
        total: dict[Expr, Expr] = {}
        for g in groups:
            for k, r in g.items():
                total[k] = add(total[k], r) if k in total else r
        return total
    found: dict[Expr, Expr] = {S.Zero: S.One}
    for g in groups:
        step: dict[Expr, Expr] = {}
        for k1, r1 in found.items():
            for k2, r2 in g.items():
                k = expand(add(k1, k2))
                term = mul(r1, r2)
                step[k] = add(step[k], term) if k in step else term
        if len(step) > _MAX_TERMS:
            return None
        found = step
    return found


def _exponential_form(e: Expr, x: Symbol) -> Optional[dict[Expr, Expr]]:
    """``{k: R_k}`` with ``e == sum R_k(x)*exp(I*k*x)``, the ``R_k`` free of
    exponentials, sines and cosines of ``x`` (rational functions when the
    method applies), read off the tree: the sines and cosines of
    arguments linear in ``x`` are written as exponentials, the sums and
    products and nonnegative integer powers multiplied out; ``None`` when
    an exponent is not linear in ``x`` or an exponential is under a
    negative power (``1/cosh(x)``)."""
    if not e.has(x) or not e.has(Exp, Sin, Cos):
        return {S.Zero: e}
    if isinstance(e, Add) or isinstance(e, Mul):
        parts: list[dict[Expr, Expr]] = []
        for arg in e.args:
            found = _exponential_form(to_expr(arg), x)
            if found is None:
                return None
            parts.append(found)
        return _merged(parts, isinstance(e, Mul))
    if isinstance(e, Pow):
        if not isinstance(e.exp, Integer) or e.exp.p < 0 or e.exp.p > _MAX_TERMS:
            return None
        base = _exponential_form(e.base, x)
        if base is None:
            return None
        return _merged([base] * e.exp.p, True)
    if isinstance(e, Exp):
        linear = _linear_frequency(to_expr(e.args[0]), x)
        if linear is None:
            return None
        k, offset = linear
        return {k: exp(offset)}
    if isinstance(e, (Sin, Cos)):
        linear = _linear_frequency(mul(I, to_expr(e.args[0])), x)
        if linear is None:
            return None
        k, offset = linear
        plus, minus = exp(offset), exp(_minus(offset))
        if k == 0:
            return {S.Zero: e}
        if isinstance(e, Sin):
            half = pow(mul(Integer(2), I), Integer(-1))
            return {k: mul(half, plus), expand(_minus(k)): mul(Integer(-1), half, minus)}
        return {k: mul(S.Half, plus), expand(_minus(k)): mul(S.Half, minus)}
    return None


def _frequencies(e: Expr, x: Symbol) -> Optional[dict[Expr, Expr]]:
    """:func:`_exponential_form` under the time limit."""
    return attempt(lambda: _exponential_form(e, x), _budget(), native=True)


def _frequency_sign(k: Expr, locator: _Placer) -> Optional[int]:
    """The sign of a real frequency, ``None`` when it is not known real or
    its sign is undecided."""
    if k == 0:
        return 0
    if k.is_number:
        if im(k) != 0:
            return None
    elif ask(element(k, Reals), locator.assumptions) is not True:
        return None
    return _sign_of(k, locator)


def _is_even(e: Expr, x: Symbol) -> bool:
    """Whether ``e(-x) == e(x)``, proved on the exponential form."""
    difference = _difference(e, _replace(e, {x: _minus(x)}))
    groups = _frequencies(difference, x)
    if groups is None:
        return False
    for r in groups.values():
        reduced = attempt(lambda: cancel(r), _budget(), native=True)
        if reduced is None or reduced != 0:
            return False
    return True


def _single_parameter(k: Expr) -> Optional[Symbol]:
    """The parameter ``s`` of a frequency ``k`` which is a real number times
    ``s``, else ``None``."""
    coefficient, rest = k.as_coeff_Mul()
    if isinstance(rest, Symbol) and coefficient != 0 and coefficient.is_extended_real is True:
        return rest
    return None


def _principal_branches(value: Expr) -> Expr:
    """``Ci(-c)`` and ``Chi(-c)`` at a positive number ``c`` written
    ``Ci(c) + I*pi`` and ``Chi(c) + I*pi``, their values on the principal
    branch (DLMF 6.2.11 and 6.2.16: ``log(-c) = log(c) + I*pi``), so that
    the imaginary parts which the integrators leave cancel
    (``-sin(1)*Ci(-1) + sin(1)*Ci(1) + I*pi*sin(1)`` is ``0``)."""
    def query(node: Basic) -> bool:
        if not isinstance(node, (CiNode, ChiNode)):
            return False
        argument = as_expr(node.args[0])
        return argument.is_number and argument.is_extended_negative is True

    def rewritten(node: Basic) -> Basic:
        argument = _minus(as_expr(node.args[0]))
        function = Ci(argument) if isinstance(node, CiNode) else Chi(argument)
        return add(function, mul(I, pi))

    if not value.has(CiNode, ChiNode):
        return value
    return as_expr(value.replace(query, rewritten))


def _tidied(value: Expr, assumptions: Assumptions) -> Expr:
    """The value tidied: by the residues' ``_tidy`` (``simplify`` under a
    budget), except for a number with logarithms, which ``radsimp`` and
    ``cancel`` tidy (``simplify`` spent minutes in ``logcombine`` on the
    logarithms of the large rationals of the partial fractions of a quintic
    over a cubic, out of reach of the time limit)."""
    if value.free_symbols or not value.has(Log):
        return _tidy(value, assumptions)
    return _light(value)


def _real_value(value: Expr, e: Expr, x: Symbol, assumptions: Assumptions) -> Expr:
    """The real part of ``value`` when the integrand ``e`` is real for real
    ``x`` and the real values of its parameters (the principal value over
    a real path is real then, and its imaginary parts, the half residues
    at the real poles, cancel)."""
    real = _fresh(x.name, real=True)
    imaginary = _part(_replace(e, {x: real}), False, assumptions)
    if imaginary is None or imaginary != 0:
        return value
    value = _principal_branches(value)
    found = _signed_part(value, True, assumptions)
    return value if found is None else found


def _finished(value: Expr, e: Expr, x: Symbol, real_path: bool, locator: _Placer) -> Optional[ConditionalValue]:
    """The value, real for a real integrand on a real path, tidied, under
    the conditions the placer collected."""
    if _is_bad(value):
        return None
    if real_path:
        value = _real_value(value, e, x, locator.assumptions)
    return ConditionalValue(_tidied(value, locator.assumptions), and_(*locator.conditions))


def _sign_cases(e: Expr, x: Symbol, lower: Expr, upper: Expr, assumptions: Assumptions, s: Symbol,
                depth: int) -> Optional[ConditionalValue]:
    """The principal value in the cases of the sign of the real parameter
    ``s`` of a frequency: ``Eq(s, 0)`` first, computed at the point (an
    isolated value), then ``s > 0`` and ``s < 0``; the cases which no
    method settles are left out of the condition."""
    branches: list[tuple[Expr, Boolean]] = []
    at_zero = _replace(e, {s: S.Zero})
    if at_zero == 0:
        branches.append((S.Zero, eq(s, 0)))
    else:
        found = cauchy_principal_value(at_zero, x, lower, upper, _with_facts(assumptions, [eq(s, 0)]))
        if found is not None:
            branches.append((found.value, and_(eq(s, 0), found.condition)))
    for statement in (gt(s, 0), lt(s, 0)):
        found = _fourier(e, x, lower, upper, _with_facts(assumptions, [statement]), depth + 1)
        if found is not None:
            branches.append((found.value, and_(statement, found.condition)))
    if not branches:
        return None
    return ConditionalValue(piecewise(*branches), or_(*[c for _, c in branches]))


def _fourier(e: Expr, x: Symbol, lower: Expr, upper: Expr, assumptions: Assumptions,
             depth: int) -> Optional[ConditionalValue]:
    half = lower == 0 and upper == oo
    if not half and not (lower == S.NegativeInfinity and upper == oo):
        return None
    if not e.has(x) or not e.has(Exp, Sin, Cos):
        return None
    if half and not _is_even(e, x):
        return None
    groups = _frequencies(e, x)
    if groups is None:
        return None
    locator = _Placer(assumptions)
    real_poles: list[_RealPole] = []
    total: Expr = S.Zero
    for k, r in groups.items():
        if r == 0:
            continue
        sign = _frequency_sign(k, locator)
        if sign is None:
            s = _single_parameter(k)
            if s is None or depth >= _MAX_CASES or locator.decide(element(s, Reals)) is not True:
                return None
            return _sign_cases(e, x, lower, upper, assumptions, s, depth)
        fraction = rational_function(r, x)
        if fraction is None:
            reduced = attempt(lambda: cancel(r), _budget(), native=True)
            if reduced is not None and reduced == 0:
                continue
            return None
        term = _line_term(fraction, k, sign, locator, real_poles)
        if term is None:
            return None
        total = add(total, term)
    if not _even_orders_cancel(real_poles):
        return None
    if half:
        total = mul(total, S.Half)
    return _finished(total, e, x, True, locator)


def fourier_principal_value(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                            assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """The principal value of ``Integral(f, (x, -oo, oo))`` for ``f`` a sum
    of rational functions times ``exp(I*k*x)``, ``sin(k*x + c)``,
    ``cos(k*x + c)`` with real frequencies (method 3 of the module), and
    over ``(0, oo)`` for an even ``f``. A frequency ``c*s`` with a real
    parameter ``s`` of unknown sign gives the cases ``Eq(s, 0)``, ``s >
    0``, ``s < 0``; the values of the parameters at which two poles meet
    are excluded by the condition.

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo, S
    >>> from sympy_extras.functions import cos, sin
    >>> from sympy_extras.integrals.principalvalues import fourier_principal_value
    >>> x = symbols('x')
    >>> a, b = symbols('a b', positive=True)
    >>> fourier_principal_value(sin(x)**2/x, x, -oo, oo)
    ConditionalValue(0)
    >>> fourier_principal_value(x*sin(a*x)/(x**2 - b**2), x, S.Zero, oo)
    ConditionalValue(pi*cos(a*b)/2)
    >>> c = symbols('c', real=True)
    >>> fourier_principal_value(cos(c*x)/(x**2 - 1), x, -oo, oo)
    ConditionalValue(Piecewise((0, Eq(c, 0)), (-pi*sin(c), c > 0), (pi*sin(c), c < 0)), Eq(c, 0) | (c > 0) | (c < 0))
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    found = _fourier(e, x, lower, upper, assumptions, 0)
    if found is None:
        found = _reality_cases(e, x, lower, upper, assumptions)
    return found


def _unknown_reality(e: Expr, x: Symbol, assumptions: Assumptions) -> list[Symbol]:
    """The parameters of ``e`` which are not known to be real."""
    found: list[Symbol] = []
    for s in sorted(e.free_symbols - {x}, key=lambda t: str(t)):
        if not isinstance(s, Symbol):
            continue
        if s.is_extended_real or ask(element(s, Reals), assumptions) is True:
            continue
        found.append(s)
    return found


def _reality_cases(e: Expr, x: Symbol, lower: Expr, upper: Expr,
                   assumptions: Assumptions) -> Optional[ConditionalValue]:
    """The principal value of method 3 with parameters not known to be
    real (gaps round, task IC): the case where they are all real, by
    :func:`_fourier` (the poles on the real line as principal values), and
    the cases where the poles are off the real line, where the principal
    value is the integral itself
    (:func:`~sympy_extras.integrals.residues.crossing_oscillatory_integral`:
    the signs of the imaginary parts of the poles and of the frequencies,
    whose parameters must be real). A value of the parameters which no
    case covers (a pole real while the others are not) stays out of the
    condition."""
    from .residues import crossing_oscillatory_integral
    unknown = _unknown_reality(e, x, assumptions)
    if not unknown or len(unknown) > _MAX_CASES:
        return None
    facts = [element(s, Reals) for s in unknown]
    branches: list[tuple[Expr, Boolean]] = []
    real = _fourier(e, x, lower, upper, _with_facts(assumptions, facts), 0)
    if real is not None:
        branches.extend(_flattened(real, facts))
    off = attempt(lambda: crossing_oscillatory_integral(e, x, lower, upper, assumptions), _budget(), native=True)
    if off is not None:
        branches.extend(_flattened(off, []))
    if not branches:
        return None
    if len(branches) == 1:
        return ConditionalValue(branches[0][0], branches[0][1])
    return ConditionalValue(piecewise(*branches), or_(*[c for _, c in branches]))


def _flattened(found: ConditionalValue, facts: Sequence[Boolean]) -> list[tuple[Expr, Boolean]]:
    """The branches of the value ``found`` (one when it is not a
    ``Piecewise``) under ``facts``, which hold in the whole case (the
    branches of the cases are disjoint, so that their order is kept)."""
    if isinstance(found.value, Piecewise):
        pairs: list[tuple[Expr, Boolean]] = []
        for branch in found.value.args:
            if isinstance(branch, ExprCondPair):
                pairs.append((branch.expr, and_(*facts, branch.cond)))
        return pairs
    return [(found.value, and_(*facts, found.condition))]


# ---------------------------------------------------------------------------
# 6.: powers of x times rational functions over (0, oo) (gaps round, task IC)

def keyhole_principal_value(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """The principal value of ``Integral(x**alpha*R(x), (x, 0, oo))`` for a
    rational ``R`` with simple poles on the positive real axis and
    ``alpha`` not an integer, by the keyhole contour indented at those
    poles.

    With ``z**alpha`` on the branch ``0 < arg z < 2*pi``, the upper edge of
    the cut passes above a pole ``p > 0`` by a small half circle (clockwise
    around it: ``-pi*I`` times the residue, ``z**alpha = p**alpha``), the
    lower edge below it (clockwise again, ``z**alpha = p**alpha*exp(2*pi*I*alpha)``),
    and the two edges give ``(1 - exp(2*pi*I*alpha))`` times the principal
    value ([Mitrinovic]_, chapter 4; [Ahlfors]_, 4.5.3, example 3 without
    the poles on the cut):

    .. math::

        \\mathrm{PV}\\int_0^\\infty x^\\alpha R\\, dx =
        \\frac{2 \\pi i \\sum_{q \\notin (0, \\infty)} \\operatorname{Res}_q z^\\alpha R
        + \\pi i (1 + e^{2 \\pi i \\alpha}) \\sum_{p > 0} p^\\alpha \\operatorname{Res}_p R}
        {1 - e^{2 \\pi i \\alpha}},

    under the conditions of convergence at the ends, ``-1 < re(alpha) <
    deg Q - deg P - 1`` (``alpha`` may be complex). The integers ``n`` in
    that range where the formula divides by zero are cases ``Eq(s, ...)``
    of their own (the exponent ``c*s + d`` of a parameter ``s``), the
    principal value of the rational integrand ``x**n*R``. ``None`` when a
    pole is not placed exactly, a pole on the axis is not simple, or
    ``alpha`` is an integer.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.principalvalues import keyhole_principal_value
    >>> x, s = symbols('x s')
    >>> keyhole_principal_value(x**s/(1 - x), x)
    ConditionalValue(pi/tan(pi*s), (re(s) > -1) & (re(s) < 0))
    """
    from .residues import _absorb_zero, _branch_log, _power_and_logs
    e = to_expr(f)
    found = _power_and_logs(e, x)
    if found is None:
        return None
    alpha, n, r = found
    if n != 0:
        return None
    fraction = rational_function(r, x)
    if fraction is None:
        return None
    fraction, alpha = _absorb_zero(fraction, alpha)
    if alpha.is_integer is True or alpha == 0:
        return None
    locator = _Placer(assumptions)
    found_poles = _found_poles(fraction, locator)
    if found_poles is None:
        return None
    z = _fresh('z')
    branch = _fresh('L')
    off_axis: Expr = S.Zero
    on_axis: Expr = S.Zero
    on = 0
    for pole in found_poles:
        s = locator.imaginary_sign(pole.point, pole.numeric)
        if s is None:
            return None
        if s == 0:
            side = _sign_of(pole.point, locator)
            if side is None or side == 0:
                return None
            if side > 0:
                if pole.multiplicity != 1:
                    return None
                residue = _residue(fraction, pole, S.One, z)
                if residue is None:
                    return None
                on_axis = add(on_axis, mul(pow(pole.point, alpha), residue))
                on += 1
                continue
        value = _residue(fraction, pole, exp(mul(alpha, branch)), z, branch)
        if value is None:
            return None
        off_axis = add(off_axis, _replace(value, {branch: _branch_log(pole.point, s)}))
    if not on:
        # no pole on the axis: the integral itself (residues.keyhole_integral)
        return None
    turn = exp(mul(Integer(2), pi, I, alpha))
    value = mul(add(mul(Integer(2), pi, I, off_axis), mul(pi, I, add(S.One, turn), on_axis)),
                pow(_difference(S.One, turn), Integer(-1)))
    real_part = re(alpha)
    bounds = and_(gt(real_part, -1), lt(real_part, Integer(fraction.excess - 1)))
    if isinstance(bounds, BooleanFalse):
        return None
    result = _finished(value, e, x, True, locator)
    if result is None:
        return None
    generic = ConditionalValue(result.value, and_(bounds, result.condition))
    integers = [Integer(k) for k in range(0, fraction.excess - 1)]
    if not integers:
        return generic
    return _integer_exponents(generic, e, x, alpha, integers, assumptions)


def _integer_exponents(generic: ConditionalValue, e: Expr, x: Symbol, alpha: Expr, integers: list[Integer],
                       assumptions: Assumptions) -> Optional[ConditionalValue]:
    """The cases ``Eq(alpha, n)`` of the integers ``n`` in the range of
    the exponent where the value of :func:`keyhole_principal_value`
    divides by zero (``1 - exp(2*pi*I*alpha)`` vanishes), each the
    principal value of the rational integrand at that exponent
    (:func:`rational_principal_value`), before the generic value; the
    exponent ``c*s + d`` of a single parameter ``s``. ``None`` when the
    exponent is not of that form or a case is not found."""
    symbols = sorted(alpha.free_symbols, key=lambda t: str(t))
    if len(symbols) != 1 or not isinstance(symbols[0], Symbol):
        return None
    parameter = symbols[0]
    slope = expand(alpha.diff(parameter))
    offset = expand(_difference(alpha, mul(slope, parameter)))
    if slope.free_symbols or offset.free_symbols or _is_zero(slope) is not False:
        return None
    cases: list[tuple[Expr, Boolean]] = []
    for n in integers:
        point = _quotient(_difference(n, offset), slope)
        at = _replace(generic.value, {parameter: point})
        if not at.has(nan, zoo, oo, -oo):
            continue
        integrand = _replace(e, {parameter: point})
        found = rational_principal_value(integrand, x, S.Zero, oo, assumptions)
        if found is None:
            return None
        cases.append((found.value, and_(eq(parameter, point), found.condition)))
    if not cases:
        return generic
    cases.append((generic.value, generic.condition))
    return ConditionalValue(piecewise(*cases), or_(*[c for _, c in cases]))


# ---------------------------------------------------------------------------
# 4.: an antiderivative with the symmetric limit at infinity

def symmetric_principal_value(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """The principal value of ``Integral(f, (x, -oo, oo))`` from an
    antiderivative ``F``: ``lim_{R -> oo} (F(R) - F(-R))`` less the jumps
    ``lim_{eps -> 0+} (F(c + eps) - F(c - eps))`` at the singularities of
    ``f`` and the discontinuities of ``F`` (method 4 of the module);
    ``None`` when a limit is infinite or not found.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import tanh
    >>> from sympy_extras.integrals.principalvalues import symmetric_principal_value
    >>> x = symbols('x')
    >>> symmetric_principal_value(tanh(x), x)
    ConditionalValue(0)
    """
    from .antiderivative import _cut_points, _prepared
    e = to_expr(f)
    lower, upper = S.NegativeInfinity, oo
    F = _prepared(e, x, lower, upper, assumptions, False, None, None)
    if F is None:
        return None
    inside = _cut_points(e, F, x, lower, upper, assumptions)
    if inside is None:
        return None
    big = _fresh('R')
    radius = Symbol(big.name, positive=True)
    ends = _difference(_replace(F, {x: radius}), _replace(F, {x: _minus(radius)}))
    total = attempt(lambda: limit(ends, radius, oo), _budget(), native=True)
    if total is None or total.has(oo, -oo, zoo, nan, Limit) or total.has(radius):
        return None
    epsilon = Symbol(_fresh('epsilon').name, positive=True)
    for c in inside:
        excised = _difference(_replace(F, {x: add(c, epsilon)}), _replace(F, {x: _difference(c, epsilon)}))
        jump = attempt(lambda: limit(excised, epsilon, S.Zero, '+'), _budget(), native=True)
        if jump is None or jump.has(oo, -oo, zoo, nan, Limit) or jump.has(epsilon):
            return None
        total = _difference(total, jump)
    return ConditionalValue(_tidied(_real_value(total, e, x, assumptions), assumptions))


# ---------------------------------------------------------------------------
# 5.: the poles subtracted

def _kernel(u: Expr, finite: bool) -> Expr:
    """``1/u`` over a finite range; ``1/(u*(1 + u**2))``, the same pole and
    a decay of ``1/u**3`` at infinity, over an infinite one."""
    if finite:
        return pow(u, Integer(-1))
    return pow(mul(u, add(S.One, pow(u, Integer(2)))), Integer(-1))


def _kernel_value(p: Expr, lower: Expr, upper: Expr) -> Expr:
    """The principal value of the integral of the kernel of
    :func:`_kernel` at the pole ``p`` over ``(lower, upper)``, ``p``
    inside: ``log((upper - p)/(p - lower))`` over a finite range,
    ``-log|u| + log(1 + u**2)/2`` (the antiderivative) at a finite end
    otherwise, 0 over the line (the kernel is odd)."""
    if _finite(lower) and _finite(upper):
        return log(_quotient(_difference(upper, p), _difference(p, lower)))
    terms: list[Expr] = []
    if _finite(lower):
        # -[log|u| - log(1 + u**2)/2] at u = lower - p < 0
        u = _difference(p, lower)
        terms.append(_minus(log(u)))
        terms.append(mul(S.Half, log(add(S.One, pow(u, Integer(2))))))
    if _finite(upper):
        # [log|u| - log(1 + u**2)/2] at u = upper - p > 0
        u = _difference(upper, p)
        terms.append(log(u))
        terms.append(mul(Integer(-1), S.Half, log(add(S.One, pow(u, Integer(2))))))
    return add(*terms)


def subtracted_principal_value(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                               assumptions: Assumptions = None,
                               integrate: Optional[Callable[[Expr, Symbol, Expr, Expr, Assumptions],
                                                            Optional[Expr]]] = None) -> Optional[ConditionalValue]:
    """The principal value of ``Integral(f, (x, a, b))`` (real ends) with
    the simple poles inside the range subtracted: with ``r_p`` the residue
    ``lim (x - p) f`` at each pole and ``K`` the kernel ``1/u`` (a finite
    range) or ``1/(u*(1 + u**2))`` (an infinite end),

    .. math::

        \\mathrm{PV}\\int_a^b f\\, dx = \\int_a^b \\Big(f - \\sum_p r_p K(x - p)\\Big) dx
        + \\sum_p r_p\\, \\mathrm{PV}\\int_a^b K(x - p)\\, dx,

    the first integral an ordinary one, its singularities removed, the
    second elementary (method 5 of the module). ``integrate(g, x, a, b,
    assumptions)`` computes the ordinary integral,
    :func:`~sympy_extras.integrals.definite.definite_integral` by default;
    ``None`` when a singular point is undecided, a limit is infinite (a
    pole of higher order), or the ordinary integral has no value.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.integrals.principalvalues import subtracted_principal_value
    >>> x = symbols('x')
    >>> subtracted_principal_value(sin(x)/(x - 1), x, Integer(0), Integer(2))
    ConditionalValue(2*cos(1)*Si(1))
    """
    from .antiderivative import _bounded, _points_in, singularities
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    if not e.has(x) or lower.has(x) or upper.has(x):
        return None
    if lower.is_extended_real is not True or upper.is_extended_real is not True:
        return None
    found = attempt(lambda: singularities(e, x, _bounded(assumptions, x, lower, upper)), _budget(), native=True)
    if found is None:
        return None
    inside = _points_in(found, lower, upper, assumptions)
    if not inside:
        # no point inside: the integral itself is not a principal value
        return None
    finite = _finite(lower) and _finite(upper)
    remainder = e
    correction: Expr = S.Zero
    for p in inside:
        near = mul(_difference(x, p), e)
        right = attempt(lambda: limit(near, x, p, '+'), _budget(), native=True)
        left = attempt(lambda: limit(near, x, p, '-'), _budget(), native=True)
        if right is None or left is None or right.has(oo, S.NegativeInfinity, zoo, nan, Limit) \
                or _is_zero(_difference(right, left)) is not True:
            return None
        if _is_zero(right) is True:
            continue
        remainder = _difference(remainder, mul(right, _kernel(_difference(x, p), finite)))
        correction = add(correction, mul(right, _kernel_value(p, lower, upper)))
    if integrate is None:
        from .definite import definite_integral

        def integrate(g: Expr, t: Symbol, low: Expr, high: Expr, facts: Assumptions) -> Optional[Expr]:
            return definite_integral(g, (t, low, high), facts, special_values=False)

    integrator = integrate
    # one fraction, so that the integrator does not take the divergent
    # terms one by one ((sin(x) - sin(1))/(x - 1), not sin(x)/(x - 1) -
    # sin(1)/(x - 1))
    combined = attempt(lambda: together(remainder), _budget(), native=True)
    regular = remainder if combined is None else combined
    value = attempt(lambda: integrator(regular, x, lower, upper, assumptions), _budget(), native=True)
    if value is None or value.has(Integral, oo, S.NegativeInfinity, zoo, nan, Limit):
        return None
    return ConditionalValue(_tidied(_real_value(add(value, correction), e, x, assumptions), assumptions))


# ---------------------------------------------------------------------------
# The entry point

def cauchy_principal_value(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                           assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """Cauchy's principal value of ``Integral(f, (x, a, b))``: the limit of
    the integral with symmetric holes around the poles inside the range,
    and over the real line the symmetric limit ``lim_{R -> oo}`` of the
    integral over ``(-R, R)``; the integral itself where it converges.
    ``None`` when no method of the module applies, or when the principal
    value does not exist (a pole of even order, a pole at an end, a
    divergence at an infinite end of a half line).

    Parameters
    ==========

    f : Expr
    x : Symbol
    a, b : Expr
        The ends: any two finite numbers for a rational function (the
        straight path between them), else real ones, ``-oo`` and ``oo``
        allowed.
    assumptions : Boolean or list of Booleans, optional
        Assumptions on the parameters, which place the poles.

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo, Integer
    >>> from sympy_extras.functions import cos, sin
    >>> from sympy_extras.integrals.principalvalues import cauchy_principal_value
    >>> x = symbols('x')
    >>> a, b = symbols('a b', positive=True)
    >>> cauchy_principal_value(1/x, x, Integer(-1), Integer(1))
    ConditionalValue(0)
    >>> cauchy_principal_value(sin(x)**2/x, x, -oo, oo)
    ConditionalValue(0)
    >>> cauchy_principal_value(cos(a*x)/(b**4 - x**4), x, -oo, oo)
    ConditionalValue(pi*(exp(a*b)*sin(a*b) + 1)*exp(-a*b)/(2*b**3))
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    if not e.has(x):
        return None
    constant, rest = e.as_independent(x, as_Add=False)
    if constant != 1:
        found = cauchy_principal_value(rest, x, lower, upper, assumptions)
        return None if found is None else ConditionalValue(_tidied(mul(constant, found.value), assumptions),
                                                           found.condition)
    if rest.is_rational_function(x) is True:
        return rational_principal_value(rest, x, lower, upper, assumptions)
    if (upper == oo and (lower == S.NegativeInfinity or lower == 0)) and rest.has(Exp, Sin, Cos):
        found = fourier_principal_value(rest, x, lower, upper, assumptions)
        if found is not None:
            return found
    if lower == 0 and upper == oo and any(isinstance(p, Pow) and p.base == x and not p.exp.has(x)
                                          for p in rest.atoms(Pow)):
        found = attempt(lambda: keyhole_principal_value(rest, x, assumptions), _budget(), native=True)
        if found is not None:
            return found
    # half of the time limit for the antiderivative, half for the
    # subtraction of the poles
    budget = None if settings.timeout is None else settings.timeout / 2
    if lower == S.NegativeInfinity and upper == oo:
        found = attempt(lambda: symmetric_principal_value(rest, x, assumptions), budget, native=True)
    elif lower.is_extended_real is True and upper.is_extended_real is True:
        from .antiderivative import principal_value_integral
        found = attempt(lambda: principal_value_integral(rest, x, lower, upper, assumptions), budget, native=True)
    else:
        return None
    if found is not None:
        return found
    return attempt(lambda: subtracted_principal_value(rest, x, lower, upper, assumptions), budget, native=True)

