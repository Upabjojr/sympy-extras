"""The line of a real parameter cut where an integral changes its nature.

``Integral(f, (x, a, b))`` with one real parameter ``p`` in an integrand
built from polynomials by rational powers and logarithms, over a range
with numeric ends, is one analytic function of ``p`` on each interval in
which the singularities of ``f`` keep their position against the range.
The singularities are zeros in ``x`` of polynomials ``P(x, p)``, and
their position changes only at the real roots in ``p`` of

- ``P(a, p)`` and ``P(b, p)``: a zero crosses a finite end;
- the discriminant of ``P`` in ``x``: two zeros meet, on the real line
  or leaving it;
- the leading coefficient of ``P`` in ``x``: a zero goes to infinity,
  and the order of growth at an infinite end changes;
- the resultant in ``x`` of two of the polynomials: zeros of different
  factors meet (a zero of the numerator on a pole).

These roots are the *cuts* (:func:`parameter_line`): between two
consecutive cuts the number and the order of the singularities inside
the range and the convergence at its ends are those of any one sample,
so that one sample of an interval decides the divergence in all of it,
exactly. The line is the list of the *cells*, the open intervals and
the cuts in turn, each with rational samples (:class:`Cell`).

The module computes on the typed polynomials only: nothing is
integrated here (:mod:`.definite` evaluates the integral in each cell).

Examples
========

>>> from sympy_extras.core import symbols, Integer
>>> from sympy_extras.integrals.parameterline import parameter_line
>>> x, a = symbols('x a')
>>> line = parameter_line(1/(x**2 - a*x + 1), x, Integer(0), Integer(1), a, [])
>>> line.cuts
[-2, 2]
>>> [cell.condition(a) for cell in line.cells]
[a < -2, Eq(a, -2), (a > -2) & (a < 2), Eq(a, 2), a > 2]

References
==========

.. [1] G. E. Collins, Quantifier elimination for real closed fields by
       cylindrical algebraic decomposition, LNCS 33 (1975): the
       projection (discriminants, resultants, leading coefficients)
       which keeps the roots delineable.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional, Sequence, Union

import mpmath

from sympy_extras.core._precision import working_digits

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, and_, or_, true
from sympy_extras.core.mul import Mul
from sympy_extras.core.function import expand
from sympy_extras.core.numbers import Exp1, Integer, Rational, oo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Relational, eq, ge, gt, le, lt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log
from sympy_extras.polys.complexrootof import real_roots
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.polys.rationaltools import together

__all__ = ['pole_pair_polynomials', 'exponential_end', 'Cell', 'ParameterLine', 'parameter_line', 'singular_polynomials', 'removable_polynomials',
           'merged_condition']

#: the cuts beyond which the line is not built
_MAX_CUTS: Final = 12

#: the degree in the parameter beyond which a polynomial of cuts is not solved
_MAX_DEGREE: Final = 24


def _rational(q: Fraction) -> Rational:
    return Rational(q.numerator, q.denominator)


class Cell:
    """A cell of the line of a parameter: the open interval between the
    cuts ``lower`` and ``upper`` (``None`` for an infinite side), with
    rational ``samples`` inside, or the cut ``point`` itself.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.integrals.parameterline import parameter_line
    >>> x, a = symbols('x a')
    >>> cell = parameter_line(1/(x**2 - a), x, Integer(0), Integer(1), a, []).cells[2]
    >>> cell.condition(a), cell.samples
    ((a > 0) & (a < 1), [1/2, 1/4, 3/4, 1/12, 11/12])
    """

    __slots__ = ('lower', 'upper', 'point', 'samples')

    def __init__(self, lower: Optional[Expr], upper: Optional[Expr], point: Optional[Expr],
                 samples: list[Rational]) -> None:
        self.lower: Final[Optional[Expr]] = lower
        self.upper: Final[Optional[Expr]] = upper
        self.point: Final[Optional[Expr]] = point
        self.samples: Final[list[Rational]] = samples

    def __repr__(self) -> str:
        if self.point is not None:
            return 'Cell(%s)' % (self.point,)
        lower = '-oo' if self.lower is None else str(self.lower)
        return 'Cell(%s, %s)' % (lower, 'oo' if self.upper is None else self.upper)

    def condition(self, p: Symbol) -> Boolean:
        """The cell as a condition on the parameter."""
        if self.point is not None:
            return eq(p, self.point)
        parts: list[Boolean] = []
        if self.lower is not None:
            parts.append(gt(p, self.lower))
        if self.upper is not None:
            parts.append(lt(p, self.upper))
        return and_(*parts)

    def value(self) -> Expr:
        """A value of the parameter in the cell: the cut, or the first sample."""
        return self.point if self.point is not None else self.samples[0]


class ParameterLine:
    """The cuts of the line of the ``parameter`` in their order, its
    ``cells`` (the intervals and the cuts in turn, ``2*len(cuts) + 1`` of
    them) and the ``polynomials`` in the variable and the parameter whose
    zeros are the singularities of the integrand."""

    __slots__ = ('parameter', 'cuts', 'cells', 'polynomials')

    def __init__(self, parameter: Symbol, cuts: list[Expr], cells: list[Cell], polynomials: list[Expr]) -> None:
        self.parameter: Final[Symbol] = parameter
        self.cuts: Final[list[Expr]] = cuts
        self.cells: Final[list[Cell]] = cells
        self.polynomials: Final[list[Expr]] = polynomials

    def __repr__(self) -> str:
        return 'ParameterLine(%s, %s)' % (self.parameter, self.cuts)


def singular_polynomials(f: Expr, x: Symbol, exponents: Optional[list[Expr]] = None,
                         rational_exponents: bool = False) -> Optional[tuple[list[Expr], list[Expr]]]:
    """The polynomials in ``x`` from which ``f`` is built by sums,
    products, rational powers and logarithms: those whose zeros can be
    singularities of ``f`` (the bases of the powers which are not
    positive integers, the arguments of the logarithms) and the others;
    ``None`` when ``f`` is built otherwise (a function of ``x`` which is
    neither, a power whose exponent is not a rational number). With a
    list ``exponents`` the exponentials of polynomials outside the
    denominators, the roots and the logarithms are taken too, they have
    no singularity, and their arguments are added to the list. With
    ``rational_exponents`` the exponentials of rational functions are
    taken as well: their arguments go to the list and their denominators
    are singular (the exponential has an essential singularity at their
    zeros).

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.functions import log, exp
    >>> from sympy_extras.integrals.parameterline import singular_polynomials
    >>> x, a = symbols('x a')
    >>> singular_polynomials(x*log(x**2 - a)/sqrt(a*x + 1), x)
    ([a*x + 1, -a + x**2], [x])
    >>> singular_polynomials(exp(-a*x)/x, x) is None
    True
    >>> exponents = []
    >>> singular_polynomials(exp(-a*x)/x, x, exponents), exponents
    (([x], []), [-a*x])
    """
    singular: list[Expr] = []
    regular: list[Expr] = []

    def walk(e: Expr, critical: bool) -> bool:
        if not e.has(x):
            return True
        if e.is_polynomial(x):
            target = singular if critical else regular
            if e not in target:
                target.append(e)
            return True
        if isinstance(e, (Add, Mul)):
            return all(walk(as_expr(part), critical) for part in e.args)
        if isinstance(e, Pow):
            if not isinstance(e.exp, Rational):
                return False
            return walk(e.base, critical or not (isinstance(e.exp, Integer) and e.exp.p > 0))
        if isinstance(e, Log):
            return walk(as_expr(e.args[0]), True)
        if isinstance(e, Exp) and exponents is not None and not critical:
            argument = as_expr(e.args[0])
            if argument.is_polynomial(x):
                if argument not in exponents:
                    exponents.append(argument)
                return True
            if rational_exponents and argument.is_rational_function(x):
                denominator = together(argument).as_numer_denom()[1]
                if not denominator.is_polynomial(x):
                    return False
                if argument not in exponents:
                    exponents.append(argument)
                return walk(denominator, True)
        return False

    if not walk(f, False):
        return None
    return singular, [u for u in regular if u not in singular]


def removable_polynomials(f: Expr, x: Symbol) -> list[Expr]:
    """The irreducible polynomials in the parameters of ``f = c *
    log(P)**k * ...`` on whose zero sets the logarithm of the polynomial
    ``P`` vanishes at a zero of a polynomial ``D`` whose zeros are
    singularities of ``f``: the factors of the resultants in ``x`` of
    ``P - 1`` and ``D``. There a pole of the other factors can be
    removable, and the integral converge on a curve of a region of the
    space of the parameters in which it diverges (``log(t**2 + a)/(t**2
    + b)`` over ``(0, oo)`` with ``b < 0`` on ``a = b + 1``); whether it
    is, the callers decide at the points of the zero set. None when
    ``f`` is of another shape.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.parameterline import removable_polynomials
    >>> x, a, b = symbols('x a b')
    >>> removable_polynomials(log(x**2 + a)/(x**2 + b), x)
    [a - b - 1]
    >>> removable_polynomials(log(x + a)/(x**2 - 2), x)
    [a**2 - 2*a - 1]
    >>> removable_polynomials(1/(x**2 + b), x)
    []
    """
    arguments: list[Expr] = []
    for factor in Mul.make_args(f):
        node = factor.base if isinstance(factor, Pow) and isinstance(factor.exp, Rational) and factor.exp.p > 0 \
            else factor
        if isinstance(node, Log) and node.has(x):
            argument = as_expr(node.args[0])
            if argument.is_polynomial(x) and argument not in arguments:
                arguments.append(argument)
    parts = singular_polynomials(f, x) if arguments else None
    if parts is None:
        return []
    gens = [x] + sorted((s for s in f.free_symbols if isinstance(s, Symbol) and s != x), key=lambda s: s.name)
    if len(gens) == 1:
        return []
    found: list[Expr] = []
    try:
        singular: list[Expr] = []
        for u in parts[0]:
            for factor_, _ in Poly(u, *gens, domain='QQ').factor_list()[1]:
                e = factor_.as_expr()
                if e.has(x) and e not in singular:
                    singular.append(e)
        for argument in arguments:
            shifted = Poly(argument - 1, x)
            if shifted.degree() < 1:
                continue
            for e in singular:
                resultant = _expression(shifted.resultant(Poly(e, x)))
                if not resultant.free_symbols:
                    continue
                for part, _ in Poly(resultant, *gens[1:], domain='QQ').factor_list()[1]:
                    locus = part.as_expr()
                    if locus not in found:
                        found.append(locus)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return []
    return found


def pole_pair_polynomials(f: Expr, x: Symbol, gens: Sequence[Symbol]) -> list[tuple[Expr, Expr]]:
    """For a rational function times half-integer powers whose radicands
    have a product ``Q`` of degree one or two, and each irreducible
    quadratic ``D`` of a denominator, with the zeros ``p +- I*q``:
    polynomials in the parameters ``gens`` with the signs of the
    imaginary part ``Q'(p)`` (over ``q``) and of the real part of ``Q(p
    + I*q)``. For complex zeros the real form of the integral takes the
    square root of this number (:mod:`.quadraticradicals`), which is
    continued round its zero, not across both of these walls at once;
    for real ones the second polynomial is the mean of the values of
    ``Q`` at them, whose sign is theirs where they have the same sign
    (that of their product is the sign of the resultant). A pair
    with a first polynomial which is zero is left out: the second one
    is the square root of the resultant of ``Q`` and ``D``.

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.integrals.parameterline import pole_pair_polynomials
    >>> x, a, b = symbols('x a b')
    >>> pole_pair_polynomials(1/((x**2 - a*x + 1)*sqrt(x**2 + b)), x, [a, b])
    [(a, a**2 + 2*b - 2)]
    >>> pole_pair_polynomials(1/((x**2 + a)*sqrt(x + b)), x, [a, b])
    [(1, 2*b)]
    >>> pole_pair_polynomials(1/((x**2 + a)*sqrt(x**2 + b)), x, [a, b])
    []
    """
    powers = [node for node in f.atoms(Pow) if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.has(x)]
    bases: list[Expr] = []
    for node in powers:
        if isinstance(node.exp, Rational) and node.exp.q == 2 and node.base not in bases:
            bases.append(node.base)
    if not bases or any(not base.is_polynomial(x) for base in bases):
        return []
    found: list[tuple[Expr, Expr]] = []
    try:
        product = Poly(bases[0], x)
        for base in bases[1:]:
            product = product * Poly(base, x)
        if product.degree() not in (1, 2):
            return []
        A, B, C = product.nth(2), product.nth(1), product.nth(0)
        for node in powers:
            if not isinstance(node.exp, Integer) or node.exp.p > 0 or not node.base.is_polynomial(x):
                continue
            for factor, _ in Poly(node.base, x, *gens, domain='QQ').factor_list()[1]:
                e = factor.as_expr()
                D = Poly(e, x)
                if D.degree() != 2:
                    continue
                d2, d1, d0 = D.nth(2), D.nth(1), D.nth(0)
                imaginary = expand(B * d2 - A * d1)
                real = expand(A * d1**2 - B * d1 * d2 + 2 * C * d2**2 - 2 * A * d0 * d2)
                if imaginary != 0 and (imaginary, real) not in found:
                    found.append((imaginary, real))
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return []
    return found


def _univariate(e: Expr, p: Symbol) -> Optional[Poly]:
    """``e`` as a polynomial in ``p`` with rational coefficients, when it
    is one and not zero."""
    if e.free_symbols - {p}:
        return None
    try:
        poly = Poly(e, p, domain='QQ')
    except (BasePolynomialError, ValueError, TypeError):
        return None
    return None if poly.is_zero else poly


def _factors(u: Expr, x: Symbol, p: Symbol) -> Optional[list[Poly]]:
    """The irreducible factors of ``u`` over the rationals, as polynomials
    in ``x`` and ``p``; ``None`` when ``u`` is not such a polynomial."""
    if u.free_symbols - {x, p}:
        return None
    try:
        _, factors = Poly(u, x, p, domain='QQ').factor_list()
    except (BasePolynomialError, ValueError, TypeError):
        return None
    return [factor for factor, _ in factors]


def _expression(value: Union[Poly, Expr]) -> Expr:
    """A discriminant or a resultant, which the typed polynomials give
    as a polynomial in the other generators or as an expression."""
    return value.as_expr() if isinstance(value, Poly) else value


def _cut_polynomials(f: Expr, x: Symbol, a: Expr, b: Expr, p: Symbol) -> Optional[tuple[list[Expr], list[Expr]]]:
    """The expressions in ``p`` whose real roots are the cuts, and the
    irreducible polynomials in ``x`` and ``p`` whose zeros can be
    singularities of ``f``; ``None`` when ``f`` is not built from
    polynomials with rational coefficients (:func:`singular_polynomials`)."""
    exponents: list[Expr] = []
    parts = singular_polynomials(f, x, exponents, True)
    if parts is None:
        return None
    infinite = a == -oo or b == oo
    critical: list[Poly] = []
    others: list[Poly] = []
    for group, target in ((parts[0], critical), (parts[1], others)):
        for u in group:
            factors = _factors(u, x, p)
            if factors is None:
                return None
            target.extend(factor for factor in factors if factor not in target)
    others = [factor for factor in others if factor not in critical]
    cuts: list[Expr] = []
    for exponent in exponents:
        # where the leading coefficient of the exponent changes its sign
        # an exponential decays on one side and grows on the other, and
        # on a finite range an error function is a real one on one side
        # and an imaginary one on the other
        # (an exponential of a rational function N/D: at a pole of the
        # exponent its principal part changes its sign where N vanishes
        # there too, at the zeros of the resultant of N and D, and at an
        # infinite end where the leading coefficient of N/D does, when the
        # exponent is unbounded there; the bug: exp(a/t) over (0, 1)
        # came back unevaluated for every real a, the line being refused)
        try:
            if exponent.is_polynomial(x):
                cuts.append(Poly(exponent, x).LC())
                continue
            top, bottom = together(exponent).as_numer_denom()
            above, below = Poly(top, x), Poly(bottom, x)
            cuts.append(_expression(above.resultant(below)))
            if infinite and above.degree() > below.degree():
                cuts.extend([above.LC(), below.LC()])
        except (BasePolynomialError, ValueError, TypeError):
            return None
    # (the zero of the imaginary part of the radicand at a complex pole:
    # a point of its own, the real form of a neighbouring interval holds
    # at it on one side of the zero of the real part only)
    cuts.extend(imaginary for imaginary, _ in pole_pair_polynomials(f, x, [p]))
    in_x: list[Poly] = []
    for factor in critical + others:
        e = factor.as_expr()
        if not e.has(x):
            # a factor in the parameter alone: the polynomial vanishes
            # identically at its roots (singular ones only: a numerator
            # which vanishes changes nothing)
            if factor in critical:
                cuts.append(e)
            continue
        try:
            poly = Poly(e, x)
        except (BasePolynomialError, ValueError, TypeError):
            return None
        in_x.append(poly)
        if not e.has(p):
            continue
        singular = factor in critical
        if singular:
            for end in (a, b):
                if end != oo and end != -oo:
                    cuts.append(e.subs(x, end))
            if poly.degree() >= 2:
                cuts.append(_expression(poly.discriminant()))
        if singular or infinite:
            cuts.append(poly.LC())
    for i, first in enumerate(in_x):
        for second in in_x[i + 1:]:
            if first.as_expr().has(p) or second.as_expr().has(p):
                cuts.append(_expression(first.resultant(second)))
    return cuts, [factor.as_expr() for factor in critical if factor.as_expr().has(x)]


def exponential_end(end: Expr) -> bool:
    """Whether an end of the range is ``exp(q)`` for a rational ``q``
    which is not 0, a transcendental number (Lindemann), so that a
    polynomial in the parameter with such coefficients has no rational
    factor which its form does not show.

    >>> from sympy_extras.core import Integer
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.parameterline import exponential_end
    >>> exponential_end(exp(Integer(2))), exponential_end(Integer(2))
    (True, False)
    """
    return isinstance(end, Exp1) or (isinstance(end, Exp) and isinstance(end.args[0], Rational))


def _roots_at_exponential_end(e: Expr, p: Symbol) -> Optional[list[Expr]]:
    """The real roots in ``p`` of a polynomial of degree one or two
    whose coefficients are rational functions of an exponential of a
    number; ``None`` for another one."""
    if e.free_symbols - {p} or not e.is_polynomial(p):
        return None
    coefficients: list[Expr] = [S.Zero, S.Zero, S.Zero]
    for term in Add.make_args(expand(e)):
        c, power = term.as_independent(p, as_Add=False)
        n = 0 if power == 1 else 1 if power == p else 2 if power == p**2 else 3
        if n == 3:
            return None
        coefficients[n] = coefficients[n] + c
    c0, c1, c2 = coefficients
    if c2 == 0:
        return None if c1 == 0 else [cancel(-c0 / c1)]
    middle, square = cancel(-c1 / (2 * c2)), cancel((c1**2 - 4 * c0 * c2) / (4 * c2**2))
    number = _float(square)
    if number is None or abs(number) < Fraction(1, 10**20):
        return None
    return [middle - sqrt(square), middle + sqrt(square)] if number > 0 else []


def _statement_polynomials(statements: Sequence[Boolean], p: Symbol) -> Optional[list[Expr]]:
    """The differences of the sides of the relations on ``p`` among the
    statements (the assumptions), whose roots bound the regions where
    they hold; ``None`` when a statement on ``p`` is not a polynomial
    relation."""
    found: list[Expr] = []
    for statement in statements:
        if not statement.has(p):
            continue
        for atom in statement.atoms(Relational):
            if not isinstance(atom, Relational) or not atom.has(p):
                continue
            difference = atom.lhs - atom.rhs
            if _univariate(difference, p) is None:
                return None
            found.append(difference)
        rest: Basic = statement.replace(lambda node: isinstance(node, Relational), lambda node: true)
        if rest.has(p):
            # (an element(p, S) and the like: not a region of this line)
            return None
    return found


def _float(e: Expr) -> Optional[Fraction]:
    with working_digits(40):
        value = numeric_value(e, mpmath.mp.prec)
        if value is None or abs(mpmath.im(value)) > mpmath.mpf(10)**(-30):
            return None
        scaled = mpmath.floor(mpmath.re(value) * mpmath.mpf(10)**30)
        return Fraction(int(scaled), 10**30)


def _simplest_between(low: Fraction, high: Fraction) -> Fraction:
    """The fraction of the smallest denominator in ``[low, high]``."""
    denominator = 1
    while True:
        numerator = -((-low.numerator * denominator) // low.denominator)
        if Fraction(numerator, denominator) <= high:
            return Fraction(numerator, denominator)
        denominator += 1


def _samples(lower: Optional[Fraction], upper: Optional[Fraction]) -> list[Rational]:
    """Five rational samples of the open interval, simple ones: three
    well inside it, and one towards each of its ends."""
    if lower is None and upper is None:
        return [Rational(1, 2), Integer(-3), Integer(7), Rational(-1, 8), Integer(-101)]
    if lower is None and upper is not None:
        return [Rational(-sample.p, sample.q) for sample in _half_line(-upper)]
    if upper is None and lower is not None:
        return _half_line(lower)
    assert lower is not None and upper is not None
    width = upper - lower
    found: list[Rational] = []
    for k in (8, 4, 12, 1, 15):
        centre = lower + width * k / 16
        sample = _rational(_simplest_between(centre - width / 40, centre + width / 40))
        if sample not in found:
            found.append(sample)
    return found


def _half_line(lower: Fraction) -> list[Rational]:
    """The samples of the half-line above ``lower``."""
    bottom = lower.numerator // lower.denominator
    if lower == bottom:
        near, close = Fraction(2 * bottom + 3, 2), Fraction(8 * bottom + 1, 8)
        return [Integer(bottom + 2), _rational(near), Integer(bottom + 11), _rational(close), Integer(bottom + 101)]
    near = _simplest_between(lower + Fraction(1, 4), lower + 1)
    close = _simplest_between(lower + Fraction(1, 16), lower + Fraction(1, 8))
    return [_rational(near), Integer(bottom + 3), Integer(bottom + 11), _rational(close), Integer(bottom + 101)]


def parameter_line(f: Expr, x: Symbol, a: Expr, b: Expr, p: Symbol,
                   statements: Sequence[Boolean]) -> Optional[ParameterLine]:
    """The line of the real parameter ``p`` of ``Integral(f, (x, a, b))``
    cut where a singularity of ``f`` enters or leaves the range ``(a,
    b)`` (rational numbers, exponentials of them or infinities), where two of them meet or one goes to
    infinity, and at the bounds of the polynomial ``statements`` on ``p``
    (the assumptions, so that each holds in the whole of a cell or
    nowhere in it); ``None`` when ``f`` is not built from polynomials in
    ``x`` and ``p`` with rational coefficients by rational powers,
    logarithms and exponentials, when a statement on ``p`` is not polynomial, or when
    there are more cuts than a case analysis can use.

    >>> from sympy_extras.core import symbols, Integer, oo
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.parameterline import parameter_line
    >>> x, a = symbols('x a')
    >>> parameter_line(log(x**2 - a), x, Integer(0), Integer(2), a, []).cuts
    [0, 4]
    >>> parameter_line(1/(x**3 - a), x, Integer(1), oo, a, [a > -2]).cuts
    [-2, 0, 1]
    >>> parameter_line(x**a, x, Integer(0), Integer(1), a, []) is None
    True
    """
    if (a.free_symbols | b.free_symbols) or not f.has(p) or f.free_symbols - {x, p}:
        return None
    for end in (a, b):
        if end != oo and end != -oo and not isinstance(end, Rational) and not exponential_end(end):
            return None
    found = _cut_polynomials(f, x, a, b, p)
    bounds = _statement_polynomials(statements, p)
    if found is None or bounds is None:
        return None
    product: Optional[Poly] = None
    at_exponentials: list[Expr] = []
    for e in found[0] + bounds:
        if not e.has(p):
            continue
        poly = _univariate(e, p)
        if poly is None:
            if not e.atoms(Exp1, Exp):
                return None
            special = _roots_at_exponential_end(e, p)
            if special is None:
                return None
            at_exponentials.extend(root for root in special if root not in at_exponentials)
            continue
        product = poly if product is None else product * poly
    cuts: list[Expr] = []
    if product is not None:
        if product.degree() > _MAX_DEGREE:
            return None
        try:
            cuts = real_roots(product.as_expr(), p)
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            return None
        cuts = [c for i, c in enumerate(cuts) if c not in cuts[:i]]
    if at_exponentials:
        placed: list[tuple[Fraction, Expr]] = []
        for c in cuts + at_exponentials:
            value = Fraction(c.p, c.q) if isinstance(c, Rational) else _float(c)
            if value is None:
                return None
            placed.append((value, c))
        cuts = [c for _, c in sorted(placed, key=lambda item: item[0])]
    if len(cuts) > _MAX_CUTS:
        return None
    numbers: list[Fraction] = []
    for c in cuts:
        number = Fraction(c.p, c.q) if isinstance(c, Rational) else _float(c)
        if number is None or (numbers and number - numbers[-1] < Fraction(1, 10**9)):
            return None
        numbers.append(number)
    cells: list[Cell] = []
    for i in range(len(cuts) + 1):
        lower = cuts[i - 1] if i > 0 else None
        upper = cuts[i] if i < len(cuts) else None
        cells.append(Cell(lower, upper, None, _samples(numbers[i - 1] if i > 0 else None,
                                                       numbers[i] if i < len(cuts) else None)))
        if upper is not None:
            cells.append(Cell(None, None, upper, []))
    return ParameterLine(p, cuts, cells, found[1])


def merged_condition(line: ParameterLine, chosen: Sequence[int], parameter: Optional[Symbol] = None) -> Boolean:
    """The union of the cells of the line with the indices ``chosen`` as
    a condition on the parameter (written on the symbol ``parameter``
    when it is given), the neighbouring cells joined: an interval with
    its ends when they are chosen, the whole line ``true``.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.integrals.parameterline import merged_condition, parameter_line
    >>> x, a = symbols('x a')
    >>> line = parameter_line(1/(x**2 - a*x + 1), x, Integer(0), Integer(1), a, [])
    >>> merged_condition(line, [0, 1, 2]), merged_condition(line, [1, 2, 4]), merged_condition(line, [1])
    (a < 2, (a > 2) | ((a >= -2) & (a < 2)), Eq(a, -2))
    """
    p = line.parameter if parameter is None else parameter
    indices = sorted(set(chosen))
    runs: list[tuple[int, int]] = []
    for i in indices:
        if runs and runs[-1][1] == i - 1:
            runs[-1] = (runs[-1][0], i)
        else:
            runs.append((i, i))
    parts: list[Boolean] = []
    for first, last in runs:
        if first == last and line.cells[first].point is not None:
            parts.append(line.cells[first].condition(p))
            continue
        bounds: list[Boolean] = []
        start, end = line.cells[first], line.cells[last]
        if start.point is not None:
            bounds.append(ge(p, start.point))
        elif start.lower is not None:
            bounds.append(gt(p, start.lower))
        if end.point is not None:
            bounds.append(le(p, end.point))
        elif end.upper is not None:
            bounds.append(lt(p, end.upper))
        parts.append(and_(*bounds))
    return or_(*parts) if parts else S.false
