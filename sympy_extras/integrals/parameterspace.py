"""The space of several real parameters cut where an integral changes its nature.

:mod:`.parameterline` cuts the line of one real parameter of
``Integral(f, (x, a, b))`` at the values where a singularity of the
integrand enters or leaves the range. With several parameters ``p_1,
..., p_k`` the same polynomials (the values at the ends, the
discriminants, the leading coefficients and the resultants of the
polynomials ``P(x, p)`` whose zeros are the singularities) are
polynomials in the parameters, and their zero sets are hypersurfaces,
the *walls*. A cylindrical algebraic decomposition of the space of the
parameters which is sign-invariant for the irreducible factors ``F_1,
..., F_m`` of these polynomials (:mod:`sympy_extras.polys.cad`) has
connected cells on each of which no singularity crosses an end, meets
another or goes to infinity: on a cell of full dimension the nature of
the integral (which singularities lie in the range, whether it
diverges) is that of its rational sample point.

The cells of full dimension with the same signs of the factors form a
*region* (:class:`Region`), described by these signs: ``(b > 0) & (a +
b > 0)``. A region need not be connected, so the callers decide at the
sample of every cell of the region. The condition of a union of
regions (:meth:`ParameterSpace.condition`) is simplified against the
sign vectors of *all* the cells of the decomposition, those of the
walls too: a relation is left out only when no cell which satisfies
the others lies outside the union, and replaced by ``Ne(F, 0)`` when
both sides belong to the union but the wall between them does not, so
that every point at which the condition holds lies in a cell of the
union. The walls themselves are left to the callers
(:meth:`ParameterSpace.linear_walls`: a wall on which a parameter is a
polynomial in the others, where the integral has one parameter less).

Nothing is integrated here (:mod:`.definite` evaluates the integral in
each region). The module is native: SymPy is not imported.

Examples
========

>>> from sympy_extras.core import symbols, Integer
>>> from sympy_extras.integrals.parameterspace import parameter_space
>>> x, a, b = symbols('x a b')
>>> space = parameter_space(1/(a*x + b), x, Integer(0), Integer(1), [a, b], [])
>>> space.factors
[b, a + b, a]
>>> [region.signs for region in space.regions]
[(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, -1, 1), (-1, 1, 1), (1, 1, 1)]
>>> space.condition([0, 3])
(b < 0) & Ne(a, 0) & (a + b < 0)

References
==========

.. [1] G. E. Collins, Quantifier elimination for real closed fields by
       cylindrical algebraic decomposition, LNCS 33 (1975).
.. [2] S. McCallum, An improved projection operation for cylindrical
       algebraic decomposition of three-dimensional space, J. Symbolic
       Comput. 5 (1988) (the projection used by the decomposition).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional, Sequence, Union

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff, expand
from sympy_extras.core.logic import Boolean, and_, or_, to_boolean, true
from sympy_extras.core.numbers import Rational, oo
from sympy_extras.core.relational import Relational, gt, lt, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.cad.lifting import cylindrical_algebraic_decomposition
from sympy_extras.polys.complexrootof import real_roots
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly

from .parameterline import pole_pair_polynomials, singular_polynomials

__all__ = ['Region', 'ParameterSpace', 'parameter_space']

#: the factors beyond which the space is not decomposed
_MAX_FACTORS: Final = 9

#: the cells of full dimension beyond which a case analysis is of no use
_MAX_CELLS: Final = 120

#: the samples wanted in a region
_SAMPLES: Final = 5

#: the samples of a region on the curves inside it where the radicand at
#: a complex pole is real
_HIDDEN_SAMPLES: Final = 2

#: a state of a factor in a term of a condition: its sign, ``0`` for
#: "not zero" and ``None`` for no relation
_State = Optional[int]


class Region:
    """A region of the space of the parameters: the cells of full
    dimension on which the factors have the ``signs``, with the rational
    sample of each cell first among the ``samples`` (``cells`` of them,
    with those of the curves inside it at which a form of the value can
    fail, :func:`.parameterline.pole_pair_polynomials`) and other points of the region after them."""

    __slots__ = ('signs', 'samples', 'cells')

    def __init__(self, signs: tuple[int, ...], samples: list[dict[Symbol, Expr]], cells: int) -> None:
        self.signs: Final[tuple[int, ...]] = signs
        self.samples: Final[list[dict[Symbol, Expr]]] = samples
        self.cells: Final[int] = cells

    def __repr__(self) -> str:
        return 'Region(%s)' % (self.signs,)


class ParameterSpace:
    """The space of the ``parameters`` cut by the zero sets of the
    ``factors`` (irreducible polynomials in the parameters): its
    ``regions`` within the assumptions, the sign vectors ``realised`` by
    the cells of every dimension of the decomposition, and the
    ``polynomials`` in the variable and the parameters whose zeros are
    the singularities of the integrand; the ``points``, the cells of
    dimension zero within the assumptions, each with its sign vector
    and its coordinates (``None`` when they are not rational)."""

    __slots__ = ('parameters', 'factors', 'regions', 'realised', 'polynomials', 'points')

    def __init__(self, parameters: list[Symbol], factors: list[Expr], regions: list[Region],
                 realised: set[tuple[int, ...]], polynomials: list[Expr],
                 points: Sequence[tuple[tuple[int, ...], Optional[dict[Symbol, Expr]]]] = ()) -> None:
        self.parameters: Final[list[Symbol]] = parameters
        self.factors: Final[list[Expr]] = factors
        self.regions: Final[list[Region]] = regions
        self.realised: Final[set[tuple[int, ...]]] = realised
        self.polynomials: Final[list[Expr]] = polynomials
        self.points: Final[list[tuple[tuple[int, ...], Optional[dict[Symbol, Expr]]]]] = list(points)

    def __repr__(self) -> str:
        return 'ParameterSpace(%s, %s)' % (self.parameters, self.factors)

    def _satisfying(self, term: Sequence[_State]) -> list[tuple[int, ...]]:
        """The sign vectors of the cells of the decomposition which
        satisfy the term."""
        return [signs for signs in self.realised
                if all(state is None or (state == 0 and sign != 0) or (state != 0 and state == sign)
                       for state, sign in zip(term, signs))]

    def _valid(self, term: Sequence[_State], chosen: set[tuple[int, ...]]) -> bool:
        """Whether every cell of the decomposition whose signs satisfy
        the term is a cell of full dimension of a chosen region."""
        return all(signs in chosen for signs in self._satisfying(term))

    def condition(self, chosen: Sequence[int], walls: Sequence[tuple[int, ...]] = ()) -> Boolean:
        """The union of the regions with the indices ``chosen`` as a
        condition on the parameters, simplified within the assumptions
        (a sign vector no cell realises there is free): a relation which
        the others imply is left out, and ``F > 0`` and ``F < 0`` of two
        regions which differ in it alone become ``Ne(F, 0)``, or are
        left out when the cells of the wall between them belong to the
        union as well (their sign vectors are given in ``walls``).

        >>> from sympy_extras.core import symbols, Integer, oo
        >>> from sympy_extras.integrals.parameterspace import parameter_space
        >>> x, a, b = symbols('x a b')
        >>> space = parameter_space(1/((x + a)*(x + b)), x, Integer(0), oo, [a, b], [])
        >>> space.factors
        [a, b, a - b]
        >>> space.condition([i for i, region in enumerate(space.regions) if region.signs[:2] == (1, 1)])
        (a > 0) & (b > 0) & Ne(a, b)
        """
        vectors = {self.regions[i].signs for i in chosen}
        if not vectors:
            return S.false
        vectors.update(walls)
        terms: list[tuple[_State, ...]] = []
        for i in chosen:
            signs = self.regions[i].signs
            term: list[_State] = list(signs)
            # first the walls between two regions of the union (F > 0 and
            # F < 0 become Ne(F, 0)), then the relations the others imply
            changed = True
            while changed:
                changed = False
                for position in range(len(term)):
                    kept = term[position]
                    if kept is None or kept == 0:
                        continue
                    before = len(self._satisfying(term))
                    term[position] = 0
                    if len(self._satisfying(term)) > before and self._valid(term, vectors):
                        changed = True
                    else:
                        term[position] = kept
            for position in range(len(term)):
                kept = term[position]
                term[position] = None
                if not self._valid(term, vectors):
                    term[position] = kept
            if tuple(term) not in terms:
                terms.append(tuple(term))
        terms = [term for term in terms
                 if not any(other != term and _weaker(other, term) for other in terms)]
        parts: list[Boolean] = []
        for found in terms:
            literals: list[Boolean] = []
            for state, factor in zip(found, self.factors):
                if state is None:
                    continue
                literals.append(_relation(factor, state))
            parts.append(and_(*literals) if literals else true)
        return or_(*parts)

    def wall_position(self, wall: tuple[Symbol, Expr]) -> Optional[int]:
        """The index of the factor which vanishes on the wall ``p = g``
        of :meth:`linear_walls` or :meth:`rational_wall`."""
        p, g = wall
        for position, factor in enumerate(self.factors):
            if not factor.has(p):
                continue
            poly = Poly(factor, p)
            if poly.degree() == 1 and -poly.nth(0) / poly.nth(1) == g:
                return position
        return None

    def rational_wall(self, position: int) -> Optional[tuple[Symbol, Expr]]:
        """The wall of the factor at ``position`` as ``(p, g)`` with a
        parameter ``p`` in which the factor is of degree one, ``g`` a
        rational function of the others; ``None`` when there is none.

        >>> from sympy_extras.core import symbols, Integer, oo
        >>> from sympy_extras.integrals.parameterspace import parameter_space
        >>> x, a, b = symbols('x a b')
        >>> space = parameter_space(1/((x**2 + b**2)*(a*x**2 + 1)), x, Integer(0), oo, [a, b], [])
        >>> space.factors, space.rational_wall(2)
        ([a, b, a*b**2 - 1], (a, b**(-2)))
        """
        factor = self.factors[position]
        for p in self.parameters:
            if factor.has(p):
                poly = Poly(factor, p)
                if poly.degree() == 1:
                    return p, -poly.nth(0) / poly.nth(1)
        return None

    def linear_walls(self) -> list[tuple[Symbol, Expr]]:
        """The walls on which a parameter is a polynomial in the others:
        ``(p, g)`` for a factor ``c*p - c*g`` with a number ``c``.

        >>> from sympy_extras.core import symbols, Integer
        >>> from sympy_extras.integrals.parameterspace import parameter_space
        >>> x, a, b = symbols('x a b')
        >>> parameter_space(1/(x**2 - a*x + b), x, Integer(0), Integer(1), [a, b], []).linear_walls()
        [(b, 0), (a, b + 1), (b, a**2/4)]
        """
        walls: list[tuple[Symbol, Expr]] = []
        for factor in self.factors:
            for p in self.parameters:
                if not factor.has(p):
                    continue
                poly = Poly(factor, p)
                if poly.degree() == 1 and isinstance(poly.nth(1), Rational):
                    walls.append((p, -poly.nth(0) / poly.nth(1)))
                    break
        return walls


def _weaker(first: Sequence[_State], second: Sequence[_State]) -> bool:
    """Whether the term ``second`` implies the term ``first``."""
    return all(a is None or a == b or (a == 0 and b is not None) for a, b in zip(first, second))


def _relation(factor: Expr, state: int) -> Boolean:
    """``factor > 0``, ``factor < 0`` or ``Ne(factor, 0)``, written on
    the parameter when the factor is ``p - c`` or ``c - p``, and on the
    two parameters when it is ``p - q`` (``Ne(p, q)``, which the case
    ``Eq(p, q)`` of the wall completes)."""
    if isinstance(factor, Add) and len(factor.args) == 2:
        plus = [term for term in factor.args if isinstance(term, Symbol)]
        minus = [-term for term in factor.args if isinstance(term, Expr) and not isinstance(term, Symbol)]
        if len(plus) == 1 and len(minus) == 1 and isinstance(minus[0], Symbol):
            if state == 0:
                return ne(plus[0], minus[0])
            return gt(plus[0], minus[0]) if state > 0 else lt(plus[0], minus[0])
    if isinstance(factor, Symbol) or not factor.is_Add:
        constant: Expr = S.Zero
        rest = factor
    else:
        constant, rest = factor.as_coeff_Add()
    if not isinstance(rest, Symbol):
        constant, rest = S.Zero, factor
    if state == 0:
        return ne(rest, -constant)
    return gt(rest, -constant) if state > 0 else lt(rest, -constant)


def _rational_point(gens: Sequence[Symbol], coordinates: Sequence[Optional[Fraction]]) -> Optional[dict[Symbol, Expr]]:
    """The point with these coordinates; ``None`` when one is not
    rational."""
    point: dict[Symbol, Expr] = {}
    for p, q in zip(gens, coordinates):
        if q is None:
            return None
        point[p] = Rational(q.numerator, q.denominator)
    return point


def _expression(value: Union[Poly, Expr]) -> Expr:
    return value.as_expr() if isinstance(value, Poly) else value


def _factors(u: Expr, gens: Sequence[Symbol]) -> Optional[list[Expr]]:
    """The irreducible factors of ``u`` over the rationals as a
    polynomial in ``gens``; ``None`` when it is not one."""
    if u.free_symbols - set(gens):
        return None
    try:
        _, factors = Poly(u, *gens, domain='QQ').factor_list()
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None
    return [factor.as_expr() for factor, _ in factors]


def _outside(e: Expr, x: Symbol, a: Expr, b: Expr) -> bool:
    """Whether ``e`` is a polynomial in ``x`` alone with no zero in the
    closed range, whose ends are numbers or infinite."""
    if e.free_symbols != {x} or a.free_symbols or b.free_symbols:
        return False
    try:
        roots = real_roots(e, x)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return False
    return all((a != -oo and (root < a) is true) or (b != oo and (root > b) is true) for root in roots)


def _cut_polynomials(f: Expr, x: Symbol, a: Expr, b: Expr, parameters: Sequence[Symbol],
                     refine: bool) -> Optional[tuple[list[Expr], list[Expr]]]:
    """The expressions in the parameters whose zero sets are the walls,
    and the irreducible polynomials in ``x`` and the parameters whose
    zeros can be singularities of ``f``
    (:func:`.parameterline.singular_polynomials`: as on the line of one
    parameter). With ``refine`` the derivatives in ``x`` of the singular
    polynomials at the finite ends are walls too: by Thom's lemma the
    signs of a polynomial and of its derivatives at a point tell on
    which side of it the real roots lie, which the discriminant and the
    value at the point do not (the two roots of ``x**2 + a*x + b`` with
    ``b > 0`` and ``a**2 > 4*b`` are both positive or both negative,
    with the sign of ``-a``)."""
    exponents: list[Expr] = []
    parts = singular_polynomials(f, x, exponents)
    if parts is None:
        return None
    gens = [x] + list(parameters)
    infinite = a == -oo or b == oo
    critical: list[Expr] = []
    others: list[Expr] = []
    for group, target in ((parts[0], critical), (parts[1], others)):
        for u in group:
            factors = _factors(u, gens)
            if factors is None:
                return None
            target.extend(factor for factor in factors if factor not in target)
    # (the zeros of a numerator outside the range cut nothing: the
    # integrand is regular there, and a pole which meets them does not
    # enter the range; the bug: t*sqrt((a + t)*(t + 1))/(b + t) over (1,
    # 2) had the factors a and b of the meetings at t = 0, and the space
    # was refused for their number)
    others = [factor for factor in others if factor not in critical and not _outside(factor, x, a, b)]
    cuts: list[Expr] = []
    for e in exponents:
        # (an exponential of a polynomial: where its leading coefficient
        # vanishes the convergence and the form of the value change)
        try:
            cuts.append(_expression(Poly(e, x).LC()))
        except (BasePolynomialError, ValueError, TypeError):
            return None
    in_x: list[Poly] = []
    for e in critical + others:
        singular = e in critical
        if not e.has(x):
            if singular:
                cuts.append(e)
            continue
        try:
            poly = Poly(e, x)
        except (BasePolynomialError, ValueError, TypeError):
            return None
        in_x.append(poly)
        if singular:
            # (a zero of a polynomial without parameters crosses an end
            # with parameters too)
            # (one which is at an end for every value of the parameters,
            # as that of log(b - x) over (0, b), cuts nothing: the space
            # was refused for it)
            for end in (a, b):
                if end != oo and end != -oo and (end.free_symbols or e.free_symbols - {x}):
                    at_end = expand(e.subs(x, end))
                    if at_end != 0:
                        cuts.append(at_end)
        if not e.free_symbols - {x}:
            continue
        if singular:
            if poly.degree() >= 2:
                cuts.append(_expression(poly.discriminant()))
            if refine:
                for end in (a, b):
                    derivative = e
                    for _ in range(poly.degree() - 1):
                        derivative = diff(derivative, x)
                        if end != oo and end != -oo:
                            cuts.append(derivative.subs(x, end))
        if singular or infinite:
            cuts.append(poly.LC())
    for i, first in enumerate(in_x):
        for second in in_x[i + 1:]:
            if (first.as_expr().free_symbols | second.as_expr().free_symbols) - {x}:
                cuts.append(_expression(first.resultant(second)))
    if (a.free_symbols or b.free_symbols) and not infinite:
        # the ends meet, and the range turns round
        cuts.append(b - a)
    return cuts, [e for e in critical if e.has(x)]


def _statement_polynomials(statements: Sequence[Boolean], parameters: Sequence[Symbol]) -> Optional[list[Expr]]:
    """The differences of the sides of the relations among the
    statements (the assumptions); ``None`` when a statement on the
    parameters is not a polynomial relation."""
    found: list[Expr] = []
    symbols = set(parameters)
    for statement in statements:
        if not statement.free_symbols & symbols:
            continue
        for atom in statement.atoms(Relational):
            if isinstance(atom, Relational):
                found.append(atom.lhs - atom.rhs)
        rest: Basic = statement.replace(lambda node: isinstance(node, Relational), lambda node: true)
        if rest.free_symbols & symbols:
            return None
    return found


#: a relation of the statements with its difference as a product: the
#: sign of the constant (and of the factors which are never zero) and the
#: factors of the space with their multiplicities
_Signed = tuple[Relational, int, list[tuple[int, int]]]


def _signed_relations(statements: Sequence[Boolean], gens: Sequence[Symbol],
                      factors: Sequence[Expr]) -> Optional[list[_Signed]]:
    """The relations among the statements, each with the sign of its
    difference written on the signs of the factors of the space;
    ``None`` when a difference is not a product of them."""
    found: list[_Signed] = []
    origin: dict[Symbol, Expr] = {p: S.Zero for p in gens}
    for statement in statements:
        for atom in statement.atoms(Relational):
            if not isinstance(atom, Relational):
                continue
            difference = atom.lhs - atom.rhs
            if difference.free_symbols - set(gens):
                return None
            try:
                constant, parts = Poly(difference, *gens, domain='QQ').factor_list()
            except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
                return None
            if not isinstance(constant, Rational) or constant == 0:
                return None
            sign = 1 if constant.p > 0 else -1
            powers: list[tuple[int, int]] = []
            for part, multiplicity in parts:
                e = part.as_expr()
                if e in factors:
                    powers.append((factors.index(e), int(multiplicity)))
                    continue
                # (a factor which is never zero: its sign anywhere)
                at = _signs_at([e], origin)
                if at is None or at[0] == 0 or not _never_zero(e):
                    return None
                if at[0] < 0 and int(multiplicity) % 2:
                    sign = -sign
            found.append((atom, sign, powers))
    return found


def _holds_by_signs(statements: Sequence[Boolean], signed: Optional[list[_Signed]],
                    signs: Sequence[int]) -> Optional[bool]:
    """Whether the statements hold on a cell with these signs of the
    factors; ``None`` when that is not decided."""
    if signed is None:
        return None
    rule: dict[Basic, Basic] = {}
    for atom, constant, powers in signed:
        sign = constant
        for index, multiplicity in powers:
            sign = sign * signs[index]**multiplicity
        truth = {'>': sign > 0, '>=': sign >= 0, '<': sign < 0, '<=': sign <= 0, '==': sign == 0,
                 '!=': sign != 0}.get(atom.rel_op)
        if truth is None:
            return None
        rule[atom] = true if truth else S.false
    verdicts = [to_boolean(statement.xreplace(rule)) for statement in statements]
    if all(verdict is true for verdict in verdicts):
        return True
    if any(verdict is S.false for verdict in verdicts):
        return False
    return None


def _never_zero(factor: Expr) -> bool:
    """Whether the factor is a polynomial in one parameter without real
    roots."""
    symbols = factor.free_symbols
    if len(symbols) != 1:
        return False
    (p,) = symbols
    if not isinstance(p, Symbol):
        return False
    try:
        return not real_roots(factor, p)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return False


def _rule(values: dict[Symbol, Expr]) -> dict[Basic, Basic]:
    rule: dict[Basic, Basic] = {}
    for key, value in values.items():
        rule[key] = value
    return rule


def _signs_at(factors: Sequence[Expr], values: dict[Symbol, Expr]) -> Optional[tuple[int, ...]]:
    signs: list[int] = []
    for factor in factors:
        at = factor._xreplace_evaluated(_rule(values))
        if not isinstance(at, Rational):
            return None
        signs.append((at.p > 0) - (at.p < 0))
    return tuple(signs)


def _holds(statements: Sequence[Boolean], values: dict[Symbol, Expr]) -> Optional[bool]:
    verdicts = [to_boolean(statement._xreplace_evaluated(_rule(values))) for statement in statements]
    if all(verdict is true for verdict in verdicts):
        return True
    if all(verdict is true or verdict is S.false for verdict in verdicts):
        return False
    return None


#: the steps by which a sample is moved to find other points of its region
_STEPS: Final[tuple[Rational, ...]] = (Rational(1, 3), Rational(-1, 3), Rational(1, 7), Rational(-1, 7),
                                       Rational(3, 2), Rational(-3, 2))


def _more_samples(region: Region, parameters: Sequence[Symbol], factors: Sequence[Expr],
                  statements: Sequence[Boolean]) -> None:
    """Other rational points of the region, near the samples of its
    cells: a point belongs to it when the factors have its signs there
    and the statements hold."""
    for base in list(region.samples):
        for step in _STEPS:
            for p in parameters:
                if len(region.samples) >= _SAMPLES:
                    return
                moved = dict(base)
                moved[p] = base[p] + step
                if moved in region.samples:
                    continue
                if _signs_at(factors, moved) == region.signs and _holds(statements, moved) is True:
                    region.samples.append(moved)


def parameter_space(f: Expr, x: Symbol, a: Expr, b: Expr, parameters: Sequence[Symbol],
                    statements: Sequence[Boolean], refine: bool = False) -> Optional[ParameterSpace]:
    """The space of the real ``parameters`` of ``Integral(f, (x, a,
    b))`` (rational numbers, infinities or polynomials in the parameters
    with rational coefficients for ends: where two such ends meet is a
    wall too, the range turning round there) cut where a singularity of
    ``f`` enters or leaves the range, where two of them meet or one goes
    to infinity, and at the bounds of the polynomial ``statements`` (the
    assumptions, each of which holds in the whole of a region or nowhere
    in it); ``None`` when ``f`` is not built from polynomials with
    rational coefficients by rational powers and logarithms, when a
    statement is not polynomial, or when the decomposition has more
    factors or cells than a case analysis can use. With ``refine`` the
    derivatives of the singular polynomials at the finite ends are walls
    as well, which separates the parts of a region in which the
    singularities lie on different sides of the range (the callers ask
    for it when the samples of a region disagree).

    >>> from sympy_extras.core import symbols, Integer, oo
    >>> from sympy_extras.integrals.parameterspace import parameter_space
    >>> x, a, b = symbols('x a b')
    >>> parameter_space(1/(x**2 + a*x + b), x, Integer(0), oo, [a, b], []).factors
    [b, a**2 - 4*b]
    >>> parameter_space(1/(x**2 + a*x + b), x, Integer(0), oo, [a, b], [], refine=True).factors
    [b, a**2 - 4*b, a]
    >>> space = parameter_space(1/(x**2 + a*x + b), x, Integer(0), oo, [a, b], [a > 0])
    >>> space.factors
    [b, a**2 - 4*b, a]
    >>> [(region.signs, region.samples[0]) for region in space.regions]
    [((-1, 1, 1), {a: 1, b: -1}), ((1, 1, 1), {a: 1, b: 1/5}), ((1, -1, 1), {a: 1, b: 1})]
    >>> parameter_space(x**a/(x + b), x, Integer(0), oo, [a, b], []) is None
    True
    >>> parameter_space(1/(x**2 - a), x, Integer(0), b, [a, b], []).factors
    [a, a - b**2, b]
    """
    gens = sorted(parameters, key=lambda p: p.name)
    if not gens or (f.free_symbols | a.free_symbols | b.free_symbols) - {x} - set(gens) \
            or a.has(x) or b.has(x):
        return None
    for end in (a, b):
        if end != oo and end != -oo and not isinstance(end, Rational) \
                and (not end.free_symbols or _factors(end, gens) is None):
            return None
    found = _cut_polynomials(f, x, a, b, gens, refine)
    bounds = _statement_polynomials(statements, gens)
    if found is None or bounds is None:
        return None
    factors: list[Expr] = []
    for e in found[0] + bounds:
        if not e.free_symbols:
            if e == 0:
                return None
            continue
        parts = _factors(e, gens)
        if parts is None:
            return None
        for part in parts:
            if part.free_symbols and part not in factors and not _never_zero(part):
                factors.append(part)
    if not factors or len(factors) > _MAX_FACTORS:
        return None
    # the real part of the radicand at a pair of poles keeps its sign in a
    # region, which has parts of different forms otherwise (the bug:
    # 1/((t**2 + a)*sqrt(t + b)) over (1, oo) had no value for b**2 > -a >
    # 0, where b > 0 or b < 0); and where the imaginary part vanishes too,
    # on no wall, the real form of the one sign is not that of the other (the bug:
    # 1/((t**2 - a*t + 1)*sqrt(t**2 + b)) over (0, 1) was 0 at a = 0, b = 1/4);
    # and the cells on which the imaginary part vanishes have a sample,
    # at which a value of the region must hold (``hidden``)
    hidden: list[Expr] = []
    for imaginary, real in pole_pair_polynomials(f, x, gens):
        for e, target in ((real, factors), (imaginary, hidden)):
            for part in _factors(e, gens) or []:
                if part.free_symbols and part not in target and part not in factors and not _never_zero(part):
                    target.append(part)
    hidden = [part for part in hidden if part not in factors]
    if hidden and any(not any(Poly(part, p).degree() == 1 for p in gens if part.has(p)) for part in hidden):
        # (a curve which may have no rational point: a wall)
        factors.extend(hidden)
        hidden = []
    try:
        cad = cylindrical_algebraic_decomposition(factors + hidden, gens)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return None
    realised: set[tuple[int, ...]] = set()
    points: list[tuple[tuple[int, ...], Optional[dict[Symbol, Expr]]]] = []
    regions: list[Region] = []
    full = 0
    on_hidden: list[tuple[tuple[int, ...], dict[Symbol, Expr]]] = []
    signed = _signed_relations(statements, gens, factors)
    for cell in cad.cells:
        signs = tuple(int(sign) for sign in cell.signs)[:len(factors)]
        if hidden and cell.dimension < len(gens) and all(sign != 0 for sign in signs):
            # (a cell of a hidden polynomial, inside a region)
            at_hidden = _rational_point(gens, [coordinate.rational_value() if coordinate.is_rational else None
                                               for coordinate in cell.point])
            if at_hidden is not None and _holds(statements, at_hidden) is True:
                on_hidden.append((signs, at_hidden))
            continue
        if cell.dimension < len(gens):
            # a cell of a wall: within the assumptions unless the signs
            # of the factors refute a statement
            if _holds_by_signs(statements, signed, signs) is not False:
                realised.add(signs)
                if cell.dimension == 0:
                    at: Optional[dict[Symbol, Expr]] = {}
                    for p, coordinate in zip(gens, cell.point):
                        if at is None or not coordinate.is_rational:
                            at = None
                            continue
                        q = coordinate.rational_value()
                        at[p] = Rational(q.numerator, q.denominator)
                    if at is None or _holds(statements, at) is not False:
                        points.append((signs, at))
            continue
        full += 1
        if full > _MAX_CELLS:
            return None
        sample: dict[Symbol, Expr] = {}
        for p, coordinate in zip(gens, cell.point):
            q = coordinate.rational_value()
            sample[p] = Rational(q.numerator, q.denominator)
        admitted = _holds(statements, sample)
        if admitted is None:
            return None
        if not admitted:
            continue
        realised.add(signs)
        for region in regions:
            if region.signs == signs:
                region.samples.append(sample)
                break
        else:
            regions.append(Region(signs, [sample], 0))
    if not regions:
        return None
    for region in regions:
        region.samples.extend([sample for signs, sample in on_hidden if signs == region.signs][:_HIDDEN_SAMPLES])
    counted = [Region(region.signs, region.samples, len(region.samples)) for region in regions]
    for region in counted:
        _more_samples(region, gens, factors, statements)
    return ParameterSpace(gens, factors, counted, realised, found[1], points)

