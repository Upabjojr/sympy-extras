"""The classes of the index of a sequence on which an oscillating term
has a simple form, and the oscillations whose values are dense, for
:func:`~sympy_extras.series.limitseq.limit_seq`.

A sequence is a function sampled at the integers: the limit of the
function of a real variable, when it is a bound
(:class:`~sympy_extras.core.accumbounds.AccumBounds`), says nothing of the
terms. ``sin(pi*sqrt(n**2 + 1))`` tends to 0, ``n*sin(2*pi*E*n!)`` to
``2*pi``, ``frac(n/2)`` takes the values 0 and 1/2 only; the functions
oscillate between -1 and 1, ``-oo`` and ``oo``, 0 and 1.

:func:`class_forms` finds the nodes which take a simple form on every
class of ``n`` modulo a period ``T``, so that the limit of each class is
that of a sequence without the oscillation:

* a trigonometric function of ``p(n) + r(n)``, ``p`` a polynomial whose
  coefficients of the positive powers are rational multiples of ``pi``
  and ``r(n)/n`` tending to 0: on ``n = T*N + j`` the argument is
  ``p(j) + r(n)`` modulo the period of the function (the linear part of
  ``r`` is found as the limit of ``r(n)/n``: ``pi*sqrt(n**2 + 1)`` is
  ``pi*n + pi*(sqrt(n**2 + 1) - n)``);
* ``floor``, ``ceiling`` and ``frac`` of a polynomial with rational
  coefficients plus a real number ``c``: on a class ``floor(p(n) + c) =
  p(n) - p(j) + floor(p(j) + c)``;
* ``(-1)**p(n)`` with a polynomial of rational coefficients ``p`` (other
  than ``m*n + c`` with integers, which are split into the even and the
  odd terms): ``p(n) - p(j)`` is even on a class;
* the Bernoulli, Euler and Genocchi numbers of an odd multiple of ``n``:
  on each class of ``n`` modulo 2 their index has one parity (the numbers
  of an odd index above 1 are 0);
* a trigonometric function of ``pi*c*m! + r(n)``, ``m = a*n + b``, ``c`` a
  rational combination of ``E``, ``exp(-1)``, ``sinh(1)``, ``cosh(1)``,
  ``sin(1)``, ``cos(1)`` (``E*m!`` is the integer ``sum(m!/k!, k = 0..m)``
  plus ``1/(m + 1) + 1/((m + 1)*(m + 2)) + ...``): with ``c =
  sum(q_k/k!)/D``, ``q`` an integer sequence of period ``P`` (1 for ``E``,
  2 for ``exp(-1)``, ...), ``c*m! = (N_m + t_m)/D`` where ``N_m =
  sum(q_k*m!/k!, k = 0..m)`` is an integer whose residue modulo ``2*D``
  depends on the class of ``n`` modulo ``lcm(2*D, P)`` (the terms with
  ``m - k >= 2*D`` are multiples of ``(2*D)!``), and ``t_m = sum(q_(m +
  i)*m!/(m + i)!, i >= 1)`` is written to the order ``K`` with an error
  ``delta/(m + 1)**(K + 1)``, ``|delta| <= 2*max|q|``: the limit of a class
  must not depend on ``delta`` (a symbol), else it is not found.

:func:`dense_oscillations` decides whether the bounds of the limit of a
function are the bounds of the sequence: every trigonometric function
(``floor``, ``ceiling``, ``frac``) of an argument which tends to infinity
must take values dense in its range over the integers. That holds for an
argument ``p(n) + r(n)`` with a coefficient of a positive power of ``p``
which is no rational multiple of the period (Weyl's equidistribution
theorem [Weyl]_; a symbol is taken as a generic, irrational number, and so
is a number whose rationality is not known, as ``E/pi``) and ``r``
tending to a finite limit, and for an argument which tends to infinity
with differences tending to 0 (``sqrt(n)``, ``log(n)``: every value is
passed within a step which tends to 0). Other arguments (``2**n``,
``n!``, ``n*log(n)``) are not decided.

References
==========

.. [Weyl] H. Weyl, Über die Gleichverteilung von Zahlen mod. Eins, Math.
   Ann. 77 (1916), 313-352.
.. [Kuipers] L. Kuipers, H. Niederreiter, Uniform Distribution of
   Sequences, Wiley, 1974, chapter 1 (theorems 2.5 and 3.2).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, lcm
from typing import Final, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.numbers import E, Infinity, Integer, NegativeInfinity, Rational, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['ClassForm', 'class_forms', 'dense_oscillations']


def _limit_at_infinity(e: Expr, n: Symbol) -> Optional[Expr]:
    """The limit of the function ``e`` of a real ``n`` at ``oo``; ``None``
    when it is not found or is a bound."""
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import Limit
    try:
        found = Limit(e, n, Infinity()).doit(deep=False)
    except (NotImplementedError, PoleError, ValueError, TypeError):
        return None
    if found.has(Limit) or found.has(AccumBounds):
        return None
    return found


def _finite_number(e: Optional[Expr]) -> bool:
    return e is not None and e.is_number and e.is_finite is True


class _Polynomial:
    """An argument as ``coefficients`` of the powers of ``n`` (``n**0``
    included) plus ``rest``, the terms which are no such monomials."""

    def __init__(self, coefficients: dict[int, Expr], rest: Expr) -> None:
        self.coefficients: Final[dict[int, Expr]] = coefficients
        self.rest: Final[Expr] = rest


def _polynomial_part(a: Expr, n: Symbol) -> _Polynomial:
    terms: dict[int, list[Expr]] = {}
    rest: list[Expr] = []
    for term in Add.make_args(a.expand()):
        coefficient, monomial = term.as_independent(n, as_Add=False)
        degree: Optional[int] = None
        if monomial == 1:
            degree = 0
        elif monomial == n:
            degree = 1
        elif isinstance(monomial, Pow) and monomial.base == n and isinstance(monomial.exp, Integer) \
                and monomial.exp.p > 0:
            degree = monomial.exp.p
        if degree is None:
            rest.append(term)
        else:
            terms.setdefault(degree, []).append(coefficient)
    return _Polynomial({degree: add(*found) for degree, found in terms.items()}, add(*rest))


class _Split:
    """An argument ``a(n)`` as ``periodic + remainder``: ``periodic`` the
    polynomial ``sum(c_d*n**d, d >= 1)``, ``remainder`` the rest, which is
    ``o(n)`` when it is not a polynomial (the constant term and the terms
    of lower growth); ``ratios`` the ``c_d/unit`` (``None`` for those which
    are no rational number)."""

    def __init__(self, periodic: Expr, remainder: Expr, ratios: list[Optional[Rational]]) -> None:
        self.periodic: Final[Expr] = periodic
        self.remainder: Final[Expr] = remainder
        self.ratios: Final[list[Optional[Rational]]] = ratios


def _split(a: Expr, unit: Expr, n: Symbol) -> Optional[_Split]:
    """:class:`_Split` of ``a``; ``None`` when the terms which are no
    monomials grow faster than ``n`` or their growth is not found."""
    polynomial = _polynomial_part(a, n)
    coefficients = dict(polynomial.coefficients)
    rest = polynomial.rest
    if rest.has(n):
        slope = _limit_at_infinity(rest/n, n)
        if slope is None or not _finite_number(slope):
            return None
        if slope != 0:
            coefficients[1] = coefficients.get(1, Integer(0)) + slope
            rest = rest - slope*n
    periodic: list[Expr] = []
    ratios: list[Optional[Rational]] = []
    for degree, coefficient in sorted(coefficients.items()):
        if degree == 0 or coefficient == 0:
            continue
        periodic.append(coefficient*n**degree)
        ratio = coefficient/unit
        ratios.append(ratio if isinstance(ratio, Rational) else None)
    return _Split(add(*periodic), coefficients.get(0, Integer(0)) + rest, ratios)


def _common_denominator(ratios: list[Optional[Rational]]) -> int:
    q = 1
    for ratio in ratios:
        if ratio is not None:
            q = lcm(q, ratio.q)
    return q


def _trigonometric_classes() -> tuple[type, ...]:
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    return (Sin, Cos, Tan, Cot, Sec, Csc)


def _integer_part_classes() -> tuple[type, ...]:
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    return (Floor, Ceiling, Frac)


def _applied(node: Expr, argument: Expr) -> Expr:
    """The function of ``node`` (a trigonometric function, ``floor``,
    ``ceiling`` or ``frac``) applied to ``argument``, evaluated."""
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac, ceiling, floor, frac
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Sec, Sin, Tan, cos, cot, csc, sec, sin, tan
    if isinstance(node, Sin):
        return sin(argument)
    if isinstance(node, Cos):
        return cos(argument)
    if isinstance(node, Tan):
        return tan(argument)
    if isinstance(node, Cot):
        return cot(argument)
    if isinstance(node, Sec):
        return sec(argument)
    if isinstance(node, Floor):
        return floor(argument)
    if isinstance(node, Ceiling):
        return ceiling(argument)
    if isinstance(node, Frac):
        return frac(argument)
    if isinstance(node, Pow):
        return Integer(-1)**argument
    return csc(argument)


def _outside_sums(e: Expr, kinds: tuple[type, ...], n: Symbol) -> list[Expr]:
    """The nodes of the kinds with ``n`` and one argument, outside the
    sums and products (their summands are no sequences of ``n`` alone),
    sorted."""
    from sympy_extras.concrete.expr_with_limits import Product, Sum
    inside: set[Basic] = set()
    for node in e.atoms(Sum, Product):
        inside |= node.atoms(*kinds)
    found: list[Expr] = []
    for node in sorted(e.atoms(*kinds) - inside, key=str):
        if isinstance(node, Expr) and len(node.args) == 1 and node.has(n):
            found.append(node)
    return found


class ClassForm:
    """A node of a sequence which has the form :meth:`at` on every class
    of ``n`` modulo a multiple of ``period``; ``errors`` the symbols of
    the error terms in the forms (a limit must not depend on them)."""

    def __init__(self, node: Expr, period: int, errors: Optional[list[Dummy]] = None) -> None:
        self.node: Final[Expr] = node
        self.period: Final[int] = period
        self.errors: Final[list[Dummy]] = errors if errors is not None else []

    def at(self, residue: int) -> Expr:
        """The node on the class ``n = residue`` modulo the period."""
        return self.node


class _PolynomialWave(ClassForm):
    """``f(p(n) + r(n))``: ``p(n) - p(j)`` is a multiple of the period of
    ``f`` (``unit`` times 2, or 1 for ``tan`` and ``cot``, ``floor``,
    ``ceiling``, ``frac``) on the class ``j``. For ``floor`` and
    ``ceiling`` the multiple comes out of the function."""

    def __init__(self, node: Expr, periodic: Expr, remainder: Expr, period: int, n: Symbol) -> None:
        super().__init__(node, period)
        self.periodic: Final[Expr] = periodic
        self.remainder: Final[Expr] = remainder
        self.n: Final[Symbol] = n

    def at(self, residue: int) -> Expr:
        from sympy_extras.functions.elementary.integers import Ceiling, Floor
        at_residue = as_expr(self.periodic.subs(self.n, Integer(residue % self.period)))
        value = _applied(self.node, at_residue + self.remainder)
        if isinstance(self.node, (Floor, Ceiling)):
            return value + self.periodic - at_residue
        return value


class _Parity(ClassForm):
    """A Bernoulli, Euler or Genocchi number of an odd multiple of ``n``:
    its index has one parity on each class modulo 2."""

    def __init__(self, node: Expr) -> None:
        super().__init__(node, 2)


#: the order of the expansion of the tail ``t_m`` in :class:`_FactorialWave`
_TAIL_ORDER: Final[int] = 4


class _FactorialTerm:
    """A term ``pi*c*m!`` of an argument: ``c = sum(q_k/k!)/denominator``
    with the integers ``q_k = sequence[k % len(sequence)]``, ``m = slope*n
    + shift``."""

    def __init__(self, sequence: list[int], denominator: int, slope: int, shift: int) -> None:
        self.sequence: Final[list[int]] = sequence
        self.denominator: Final[int] = denominator
        self.slope: Final[int] = slope
        self.shift: Final[int] = shift

    @property
    def period(self) -> int:
        return lcm(2*self.denominator, len(self.sequence))

    def angle(self, residue: int, period: int) -> Rational:
        """``N_m/denominator`` modulo 2 on the class ``residue`` of ``n``
        modulo ``period`` (a multiple of :attr:`period`): ``N_m`` modulo
        ``2*denominator`` at an index of the class which is large enough."""
        modulus = 2*self.denominator
        index = residue % period
        while self.slope*index + self.shift < modulus + len(self.sequence):
            index += period
        m = self.slope*index + self.shift
        size = len(self.sequence)
        total = 0
        falling = 1
        for i in range(modulus):
            total += self.sequence[(m - i) % size]*falling
            falling *= m - i
        return Rational(total % modulus, self.denominator)

    def tail(self, residue: int, period: int, n: Symbol, error: Dummy) -> Expr:
        """``t_m`` to the order :data:`_TAIL_ORDER` with the error term
        ``error/(m + 1)**(order + 1)`` on the class ``residue``."""
        m = self.slope*n + self.shift
        index = self.slope*(residue % period) + self.shift
        size = len(self.sequence)
        terms: list[Expr] = []
        rising: Expr = Integer(1)
        for i in range(1, _TAIL_ORDER + 1):
            rising = rising*(m + i)
            terms.append(Integer(self.sequence[(index + i) % size])/rising)
        terms.append(error/(m + 1)**(_TAIL_ORDER + 1))
        return add(*terms)


class _FactorialWave(ClassForm):
    """A trigonometric function of ``sum(pi*c_i*m_i!) + r(n)``
    (:class:`_FactorialTerm`)."""

    def __init__(self, node: Expr, terms: list[_FactorialTerm], remainder: Expr, n: Symbol) -> None:
        period = 1
        for term in terms:
            period = lcm(period, term.period)
        errors = [Dummy('delta', real=True) for _ in terms]
        super().__init__(node, period, errors)
        self.terms: Final[list[_FactorialTerm]] = terms
        self.remainder: Final[Expr] = remainder
        self.n: Final[Symbol] = n

    def at(self, residue: int) -> Expr:
        angle: Expr = Integer(0)
        tails: list[Expr] = []
        for term, error in zip(self.terms, self.errors):
            angle = angle + term.angle(residue, self.period)
            tails.append(pi*term.tail(residue, self.period, self.n, error)/Integer(term.denominator))
        return _applied(self.node, pi*angle + add(*tails) + self.remainder)


def _series_constants() -> list[tuple[Expr, list[int]]]:
    """The constants ``sum(q_k/k!)`` with a periodic integer sequence ``q``
    which are recognised, with one period of ``q``."""
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.elementary.hyperbolic import cosh, sinh
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    one = Integer(1)
    return [(E, [1]), (exp(-one), [1, -1]), (sinh(one), [0, 1]), (cosh(one), [1, 0]),
            (sin(one), [0, 1, 0, -1]), (cos(one), [1, 0, -1, 0])]


def _factorial_term(term: Expr, n: Symbol) -> Optional[_FactorialTerm]:
    """``term`` as ``pi*c*gamma(m + 1)`` (:class:`_FactorialTerm`), ``None``
    when it is not one."""
    from sympy_extras.core.mul import Mul
    from sympy_extras.functions.special.gamma_functions import Gamma
    gammas = [factor for factor in Mul.make_args(term) if isinstance(factor, Gamma) and factor.has(n)]
    if len(gammas) != 1:
        return None
    argument = as_expr(gammas[0].args[0])
    coefficient = term/gammas[0]
    if coefficient.has(n):
        return None
    slope = argument.diff(n)
    shift = as_expr(argument.subs(n, Integer(0)))
    if not isinstance(slope, Integer) or slope.p < 1 or not isinstance(shift, Integer) \
            or (argument - slope*n - shift).expand() != 0:
        return None
    combination: dict[int, Fraction] = {}
    constants = _series_constants()
    for part in Add.make_args((coefficient/pi).expand()):
        rational, constant = part.as_coeff_Mul()
        if not isinstance(rational, Rational):
            return None
        if constant == 1:
            # (a rational multiple of pi*m! is a multiple of 2*pi once m is large)
            continue
        position = next((i for i, (basis, _) in enumerate(constants) if constant == basis), None)
        if position is None:
            return None
        combination[position] = combination.get(position, Fraction(0)) + Fraction(rational.p, rational.q)
    combination = {position: weight for position, weight in combination.items() if weight != 0}
    if not combination:
        return None
    denominator = 1
    size = 1
    for position, weight in combination.items():
        denominator = lcm(denominator, weight.denominator)
        size = lcm(size, len(constants[position][1]))
    sequence = [0]*size
    for position, weight in combination.items():
        weights = constants[position][1]
        multiple = weight.numerator*(denominator//weight.denominator)
        for i in range(size):
            sequence[i] += multiple*weights[i % len(weights)]
    if not any(sequence):
        return None
    common = denominator
    for entry in sequence:
        common = gcd(common, entry)
    return _FactorialTerm([entry//common for entry in sequence], denominator//common, slope.p, shift.p - 1)


def _factorial_wave(node: Expr, n: Symbol) -> Optional[_FactorialWave]:
    from sympy_extras.functions.special.gamma_functions import Gamma
    argument = as_expr(node.args[0])
    if not argument.has(Gamma):
        return None
    terms: list[_FactorialTerm] = []
    rest: list[Expr] = []
    for part in Add.make_args(argument.expand()):
        found = _factorial_term(part, n) if part.has(Gamma) else None
        if found is None:
            if part.has(Gamma) and part.has(n):
                return None
            rest.append(part)
        else:
            terms.append(found)
    remainder = add(*rest)
    if not terms or (remainder.has(n) and not _finite_number(_limit_at_infinity(remainder, n))):
        return None
    return _FactorialWave(node, terms, remainder, n)


def _polynomial_wave(node: Expr, n: Symbol) -> Optional[_PolynomialWave]:
    from sympy_extras.functions.elementary.trigonometric import Cot, Tan
    trigonometric = isinstance(node, _trigonometric_classes())
    argument = as_expr(node.args[0])
    if trigonometric:
        split = _split(argument, pi, n)
    else:
        # floor, ceiling, frac: a polynomial plus a real number
        polynomial = _polynomial_part(argument, n)
        if polynomial.rest.has(n):
            return None
        split = _split(argument, Integer(1), n)
        if split is not None and (split.remainder.is_extended_real is not True or not split.remainder.is_number):
            return None
    if split is None or not split.ratios or any(ratio is None for ratio in split.ratios):
        return None
    q = _common_denominator(split.ratios)
    period = 2*q if trigonometric and not isinstance(node, (Tan, Cot)) else q
    return _PolynomialWave(node, split.periodic, split.remainder, period, n)


def _signs(e: Expr, n: Symbol) -> list[Pow]:
    """The powers ``(-1)**p(n)`` of ``e`` outside the sums whose exponent
    is not ``m*n + c`` with integers ``m``, ``c`` (those are split into the
    even and the odd terms)."""
    from sympy_extras.concrete.expr_with_limits import Product, Sum
    from sympy_extras.concrete.fouriersums import alternating_sign
    inside: set[Basic] = set()
    for node in e.atoms(Sum, Product):
        inside |= node.atoms(Pow)
    found: list[Pow] = []
    for node in sorted(e.atoms(Pow) - inside, key=str):
        if isinstance(node, Pow) and node.base == -1 and node.exp.has(n) and alternating_sign(node, n) is None:
            found.append(node)
    return found


def class_forms(e: Expr, n: Symbol, handled: set[Expr]) -> list[ClassForm]:
    """The nodes of ``e`` (outside sums, not in ``handled``) which have a
    form on every class of ``n`` modulo their period (see the module).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, pi, sqrt
    >>> from sympy_extras.functions import frac, sin
    >>> from sympy_extras.series.sequenceclasses import class_forms
    >>> n = Symbol('n', integer=True, positive=True)
    >>> [(f.period, [f.at(j) for j in range(f.period)]) for f in class_forms(frac(n/2), n, set())]
    [(2, [0, 1/2])]
    >>> [(f.period, f.at(1)) for f in class_forms(sin(pi*sqrt(n**2 + 1)), n, set())]
    [(2, sin(pi*n - pi*sqrt(n**2 + 1)))]
    """
    from sympy_extras.functions.combinatorial.numbers import Bernoulli, Euler, Genocchi
    found: list[ClassForm] = []
    for node in _outside_sums(e, _trigonometric_classes() + _integer_part_classes(), n):
        if node in handled:
            continue
        form: Optional[ClassForm] = None
        if isinstance(node, _trigonometric_classes()):
            form = _factorial_wave(node, n)
        if form is None:
            form = _polynomial_wave(node, n)
        if form is not None:
            found.append(form)
    for node in _signs(e, n):
        if node in handled:
            continue
        split = _split(as_expr(node.exp), Integer(1), n)
        if split is None or not split.ratios or any(ratio is None for ratio in split.ratios) \
                or split.remainder.has(n):
            continue
        found.append(_PolynomialWave(node, split.periodic, split.remainder, 2*_common_denominator(split.ratios), n))
    for node in _outside_sums(e, (Bernoulli, Euler, Genocchi), n):
        argument = as_expr(node.args[0])
        slope = argument.diff(n)
        shift = as_expr(argument.subs(n, Integer(0)))
        if isinstance(slope, Integer) and slope.p % 2 == 1 and isinstance(shift, Integer) \
                and (argument - slope*n - shift).expand() == 0:
            found.append(_Parity(node))
    return found


def _dense_argument(a: Expr, unit: Expr, n: Symbol) -> bool:
    """Whether ``a(n)`` modulo ``unit`` is dense over the integers, or
    tends to a finite limit (no oscillation); ``False`` when it is periodic
    or not decided."""
    split = _split(a, unit, n)
    if split is None:
        return False
    if not split.ratios:
        # o(n): a finite limit, or infinite with differences tending to 0
        if not split.remainder.has(n):
            return True
        limit = _limit_at_infinity(split.remainder, n)
        if _finite_number(limit):
            return True
        if not isinstance(limit, (Infinity, NegativeInfinity)):
            return False
        step = _limit_at_infinity(as_expr(split.remainder.subs(n, n + 1)) - split.remainder, n)
        return step is not None and step.is_zero is True
    if all(ratio is not None for ratio in split.ratios):
        # periodic: dense only with a slowly varying remainder
        if not split.remainder.has(n):
            return False
        limit = _limit_at_infinity(split.remainder, n)
        if not isinstance(limit, (Infinity, NegativeInfinity)):
            return False
        step = _limit_at_infinity(as_expr(split.remainder.subs(n, n + 1)) - split.remainder, n)
        return step is not None and step.is_zero is True
    # Weyl: equidistributed, and so with a remainder which converges
    return not split.remainder.has(n) or _finite_number(_limit_at_infinity(split.remainder, n))


def dense_oscillations(e: Expr, n: Symbol) -> bool:
    """Whether every trigonometric function, ``floor``, ``ceiling`` and
    ``frac`` of ``n`` in ``e`` (outside sums) has an argument whose values
    are dense modulo the period over the integers, or which converges
    (see the module): then the bounds of the limit of the function are
    those of the sequence.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, pi, sqrt
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.series.sequenceclasses import dense_oscillations
    >>> n = Symbol('n', integer=True, positive=True)
    >>> dense_oscillations(sin(n**2), n), dense_oscillations(sin(sqrt(n)), n)
    (True, True)
    >>> dense_oscillations(sin(pi*n/2), n), dense_oscillations(sin(2**n), n)
    (False, False)
    """
    for node in _outside_sums(e, _trigonometric_classes() + _integer_part_classes(), n):
        unit = pi if isinstance(node, _trigonometric_classes()) else Integer(1)
        if not _dense_argument(as_expr(node.args[0]), unit, n):
            return False
    return True

