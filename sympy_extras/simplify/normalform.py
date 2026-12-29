r"""A normal form for rational expressions in trigonometric functions and
radicals: the quotient of two polynomials in the kernels, reduced modulo
the algebraic relations between them.

An expression is read as a rational function of its *kernels* (the
symbols and the subexpressions which are not sums, products or integer
powers). Taken as independent indeterminates the kernels give the
quotient of expanded polynomials of
:func:`sympy_extras.matrices.linalg.normal`, in which
$\sin^2\theta + \cos^2\theta - 1$ or $\sqrt{x}^2 - x$ are not zero. Here
the kernels are first brought to a set with known relations:

* $\tan u$, $\cot u$, $\sec u$, $\csc u$ are written with $\sin u$ and
  $\cos u$, which satisfy $\cos^2 u = 1 - \sin^2 u$; the hyperbolic
  functions likewise, with $\cosh^2 u = 1 + \sinh^2 u$;
* a power $b^{p/q}$ is written with the root $\rho = d\, b^{1/q}$, where
  $b = n/d$ in lowest terms, which satisfies the polynomial relation
  $\rho^q = n\, d^{q-1}$ (no choice of branch is involved: this is an
  identity of the principal root), so that all the fractional powers of
  the same base and denominator become powers of one kernel;
* the exponentials $e^{r w}$ with rational $r$ are integer powers of one
  kernel $e^{g w}$ for each $w$ ($g$ the greatest common divisor of the
  $r$; a sum $w$ is taken with its rational content out and its sign
  normalised), so that $e^{x} e^{-x} = 1$, $e^{x+1} e^{-x-1} = 1$ and
  $e^{2x} = (e^x)^2$ hold; the
  hyperbolic functions of a multiple of $w$ are written with these
  exponentials when both occur;
* the logarithm of a product of powers of positive rational numbers
  and of symbols declared positive is the combination of the logarithms
  of the primes and of the symbols ($\log 12 = 2 \log 2 + \log 3$),
  which is an identity of the real logarithm; other logarithms are left
  alone;
* the imaginary unit satisfies $i^2 = -1$.

With the roots ordered from the outermost in, then the cosines, then the
sines and the other kernels, these relations have the pairwise coprime
leading monomials $\rho^q$, $\cos^2 u$, $i^2$ in the lexicographic order:
they are a Gröbner basis of the ideal they generate [1]_, and the
remainder of the division by them is a canonical form modulo that ideal.
The numerator and the denominator are replaced by their remainders and
the quotient is cancelled again; the reduction is in fact done after
every operation, so that the denominators met on the way are in one form
and have common factors to find. With the sines before the cosines the
same holds with $\sin^2 u \to 1 - \cos^2 u$: the result is converted to
that form at the end, and the one with fewer terms (then with fewer
kernels) is returned.

The result is zero exactly when the numerator lies in the ideal of the
relations: a zero test for these expressions as long as the kernels have
no relation beyond the ones listed (``sin(2*x)`` and ``sin(x)`` are
independent kernels here, and so are ``exp(x)`` and ``exp(x**2)``, or
``log(x)`` and ``log(2*x)`` for a symbol ``x`` of unknown sign). The
common factors are those of the polynomials: ``(x - 1)/(sqrt(x) - 1)``
is left as it is.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import sin, cos, tan, sqrt
>>> from sympy_extras.simplify.normalform import normal_form
>>> x, y = Symbol('x'), Symbol('y')
>>> normal_form(sin(x)**4 - cos(x)**4 + cos(x)**2 - sin(x)**2)
0
>>> normal_form(1/(1 - sin(x)) + 1/(1 + sin(x)) - 2/cos(x)**2), normal_form(tan(x)*cos(x))
(0, sin(x))
>>> normal_form(x**2/sqrt(x**2 + 1) - sqrt(x**2 + 1) + 1/sqrt(x**2 + 1))
0
>>> normal_form((1 - cos(x)**2)/(sin(x)*(y + sin(x)) - sin(x)**2))
sin(x)/y

References
==========

.. [1] D. Cox, J. Little, D. O'Shea, *Ideals, Varieties, and Algorithms*,
       4th ed., Springer, 2015, Section 2.9 (polynomials with relatively
       prime leading monomials form a Gröbner basis) and Section 2.6
       (remainders as normal forms).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd
from typing import Final, Optional, Sequence

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.basic import Basic
from sympy_extras.core.numbers import E, I, ImaginaryUnit, Integer, Rational, number_from_fraction
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.hyperbolic import Cosh, Coth, Csch, Sech, Sinh, Tanh
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
from sympy_extras.functions import cos, cosh, exp, log, sin, sinh
from sympy_extras.functions.elementary.exponential import Exp, Log
from sympy_extras.matrices.linalg import _IntegerLift, _PolynomialLift, _collect_kernels
from sympy_extras.polys.rings import PolyElement

__all__ = ['normal_form']


def _numer_denom(e: Expr) -> tuple[Expr, Expr]:
    """The numerator and the denominator of the quotient of expanded
    polynomials in the kernels, in lowest terms."""
    found: dict[Expr, int] = {}
    _collect_kernels(e, found)
    if not found:
        integers = _IntegerLift()
        p, q = integers.cancel(*integers.fraction(e))
        return Integer(p), Integer(q)
    lift = _PolynomialLift(list(found))
    n, d = lift.cancel(*lift.fraction(e))
    return lift.expr(n), lift.expr(d)


class _Abstraction:
    """The expression with its kernels replaced by placeholders which
    satisfy polynomial relations."""

    def __init__(self) -> None:
        self.roots: Final[dict[tuple[Expr, int], tuple[Symbol, Expr]]] = {}      # (base, q) -> (rho, d)
        self.root_order: Final[list[Symbol]] = []
        self.cosines: Final[dict[tuple[bool, Expr], Symbol]] = {}                 # (hyperbolic, argument) -> c
        self.sines: Final[dict[tuple[bool, Expr], Symbol]] = {}
        self.relations: Final[list[Expr]] = []
        self.back: Final[dict[Symbol, Expr]] = {}
        self.imaginary: bool = False

    def _pair(self, hyperbolic: bool, argument: Expr) -> tuple[Symbol, Symbol]:
        key = (hyperbolic, argument)
        if key not in self.sines:
            s: Symbol = Dummy('s')
            c: Symbol = Dummy('c')
            self.sines[key], self.cosines[key] = s, c
            if hyperbolic:
                self.back[s], self.back[c] = sinh(argument), cosh(argument)
                self.relations.append(c**2 - s**2 - 1)
            else:
                self.back[s], self.back[c] = sin(argument), cos(argument)
                self.relations.append(c**2 + s**2 - 1)
        return self.sines[key], self.cosines[key]

    def _restore(self, e: Expr) -> Expr:
        # the latest first: the original of a placeholder may contain the earlier ones (an exponential under a root)
        for placeholder, original in reversed(list(self.back.items())):
            if e.has(placeholder):
                e = e.subs(placeholder, original)
        return e

    def abstract(self, e: Expr) -> Expr:
        if isinstance(e, (Rational, Symbol)):
            return e
        if isinstance(e, ImaginaryUnit):
            self.imaginary = True
            return e
        if isinstance(e, Add):
            return add(*[self.abstract(a) for a in e.args if isinstance(a, Expr)])
        if isinstance(e, Mul):
            return mul(*[self.abstract(a) for a in e.args if isinstance(a, Expr)])
        if isinstance(e, Pow):
            exponent = e.exp
            if isinstance(exponent, Integer):
                return pow(self.abstract(e.base), exponent)
            if isinstance(exponent, Rational):
                p, q = exponent.p, exponent.q
                key = (e.base, q)
                if key not in self.roots:
                    numerator, denominator = _numer_denom(self.abstract(e.base))
                    rho: Symbol = Dummy('rho')
                    self.roots[key] = (rho, denominator)
                    self.root_order.append(rho)
                    self.relations.append(rho**q - numerator*denominator**(q - 1))
                    self.back[rho] = self._restore(denominator)*pow(e.base, Rational(1, q))
                rho, denominator = self.roots[key]
                return pow(rho, Integer(p))/pow(denominator, Integer(p))
            return e
        if isinstance(e, (Sin, Cos, Tan, Cot, Sec, Csc)):
            argument = e.args[0]
            if isinstance(argument, Expr):
                s, c = self._pair(False, argument)
                if isinstance(e, Sin):
                    return s
                if isinstance(e, Cos):
                    return c
                if isinstance(e, Tan):
                    return s/c
                if isinstance(e, Cot):
                    return c/s
                return 1/c if isinstance(e, Sec) else 1/s
        if isinstance(e, (Sinh, Cosh, Tanh, Coth, Sech, Csch)):
            argument = e.args[0]
            if isinstance(argument, Expr):
                s, c = self._pair(True, argument)
                if isinstance(e, Sinh):
                    return s
                if isinstance(e, Cosh):
                    return c
                if isinstance(e, Tanh):
                    return s/c
                if isinstance(e, Coth):
                    return c/s
                return 1/c if isinstance(e, Sech) else 1/s
        return e


def _logarithms_split(expression: Expr) -> Expr:
    """``log`` of a product of powers of positive quantities (rational
    numbers, split into primes, and symbols declared positive) written as
    the combination of the logarithms of the bases: an identity of the
    real logarithm. A logarithm with any other factor is left as it is."""
    from sympy_extras.ntheory import factorint
    rule: dict[Basic, Basic] = {}
    for node in expression.atoms(Log):
        argument = node.args[0]
        if not isinstance(argument, Expr):
            continue
        coefficient, rest = argument.as_coeff_Mul()
        if not isinstance(coefficient, Rational) or coefficient.p <= 0:
            continue
        terms: list[Expr] = []
        for prime, exponent in sorted(factorint(coefficient.p).items()):
            terms.append(exponent*log(Integer(prime)))
        for prime, exponent in sorted(factorint(coefficient.q).items()):
            terms.append(-exponent*log(Integer(prime)))
        factors = [a for a in rest.args if isinstance(a, Expr)] if isinstance(rest, Mul) else ([] if rest == 1 else [rest])
        valid = True
        for factor in factors:
            base, power = (factor.base, factor.exp) if isinstance(factor, Pow) else (factor, Integer(1))
            if not (isinstance(base, Symbol) and base.is_positive is True and isinstance(power, Rational)):
                valid = False
                break
            terms.append(power*log(base))
        if not valid:
            continue
        replacement = add(*terms) if terms else Integer(0)
        if replacement != node:
            rule[node] = replacement
    return expression.xreplace(rule) if rule else expression


def _hyperbolic_as_exponentials(expression: Expr) -> Expr:
    """The hyperbolic functions of ``c*w + d`` written with exponentials
    when the expression has an exponential ``exp(r*w + e)`` with the same
    ``w`` (``c`` and ``r`` rational, ``d`` and ``e`` numbers): the two
    families are then related."""
    bases: set[Expr] = set()
    for node in expression.atoms(Exp):
        argument = node.args[0]
        if isinstance(argument, Expr):
            parts = _exponent_parts(argument)
            if parts is not None:
                bases.add(parts[1])
    if not bases:
        return expression
    rule: dict[Basic, Basic] = {}
    for node in expression.atoms(Sinh, Cosh, Tanh, Coth, Sech, Csch):
        argument = node.args[0]
        if not isinstance(argument, Expr):
            continue
        parts = _exponent_parts(argument)
        if parts is None or parts[1] not in bases:
            continue
        up, down = exp(argument), exp(-argument)
        if isinstance(node, Sinh):
            rule[node] = (up - down)/2
        elif isinstance(node, Cosh):
            rule[node] = (up + down)/2
        elif isinstance(node, Tanh):
            rule[node] = (up - down)/(up + down)
        elif isinstance(node, Coth):
            rule[node] = (up + down)/(up - down)
        elif isinstance(node, Sech):
            rule[node] = 2/(up + down)
        else:
            rule[node] = 2/(up - down)
    return expression.xreplace(rule) if rule else expression


def _exponent_parts(argument: Expr) -> Optional[tuple[Fraction, Expr, Expr]]:
    """``(r, w, c)`` with ``argument = r*w + c``: ``c`` the sum of the terms
    which are numbers (none when the whole argument is a number), ``r``
    rational and ``w`` with its rational content out and its sign
    normalised (``1`` when the argument is a rational number); ``None``
    for a coefficient which is not rational."""
    terms = [a for a in argument.args if isinstance(a, Expr)] if isinstance(argument, Add) else [argument]
    constant = add(*[t for t in terms if not t.free_symbols])
    variable = add(*[t for t in terms if t.free_symbols])
    if variable == 0:
        if isinstance(constant, Rational):
            return Fraction(constant.p, constant.q), Integer(1), Integer(0)
        # exp(sqrt(2)) and exp(-sqrt(2)): powers of one kernel
        variable, constant = constant, Integer(0)
    coefficient, rest = variable.as_coeff_Mul()
    if not isinstance(coefficient, Rational):
        return None
    r = Fraction(coefficient.p, coefficient.q)
    if isinstance(rest, Add):
        # exp(x + 1), exp(-x - 1) and exp(2*x + 2) are powers of one kernel: the sum is
        # taken with its rational content out and its sign normalised
        content, primitive = rest.primitive()
        if isinstance(content, Rational):
            r, rest = r*Fraction(content.p, content.q), primitive
    if rest.could_extract_minus_sign():
        r, rest = -r, -rest
    return r, rest, constant


def _constants_split(expression: Expr) -> Expr:
    """``exp(r*w + c)`` written as ``exp(r*w)*exp(c)`` (an identity) when
    the exponentials of ``w`` do not all have the constant ``c = r*k`` of
    one ``k``: ``exp(x + 1)`` and ``exp(x)`` are then ``E*exp(x)`` and
    ``exp(x)``, which the kernels relate; ``exp(x + 1)`` alone, or with
    ``exp(-x - 1)``, stays one kernel."""
    groups: dict[Expr, list[tuple[Exp, Fraction, Expr]]] = {}
    for node in expression.atoms(Exp):
        argument = node.args[0]
        if not isinstance(node, Exp) or not isinstance(argument, Expr):
            continue
        parts = _exponent_parts(argument)
        if parts is None or parts[1] == 1:
            continue
        r, w, c = parts
        groups.setdefault(w, []).append((node, r, c))
    rule: dict[Basic, Basic] = {}
    for w, nodes in groups.items():
        shifts = {mul(c, number_from_fraction(1/r)) for _, r, c in nodes}
        if len(shifts) < 2:
            continue
        for node, r, c in nodes:
            if c != 0:
                rule[node] = mul(exp(mul(number_from_fraction(r), w)), exp(c))
    return expression.xreplace(rule) if rule else expression


def _exponentials(expressions: Sequence[Expr], back: dict[Symbol, Expr]) -> list[Expr]:
    """The expressions with ``exp(r*w)``, ``r`` rational, written as
    integer powers of one indeterminate standing for ``exp(g*w)`` (``g``
    the greatest common divisor of the ``r`` met for that ``w``), which is
    recorded in ``back``. The core turns ``exp(t)**2`` into ``exp(2*t)``:
    without this the two would be unrelated kernels. The constant ``E``
    and the exponentials of rational numbers are powers of one kernel
    too, and the constant terms of the exponents are split off where they
    differ (:func:`_constants_split`)."""
    expressions = [_constants_split(e) for e in expressions]
    groups: dict[Expr, list[tuple[Basic, Fraction]]] = {}
    for expression in expressions:
        for node in expression.atoms(Exp):
            argument = node.args[0]
            if not isinstance(argument, Expr):
                continue
            parts = _exponent_parts(argument)
            if parts is None:
                continue
            r, rest, c = parts
            if c != 0:
                # exp(x + 1) is the kernel exp(x + 1), a power of exp(g*(x + 1))
                rest = add(rest, mul(c, number_from_fraction(1/r)))
            groups.setdefault(rest, []).append((node, r))
    if Integer(1) in groups:
        for expression in expressions:
            if expression.has(E):
                groups[Integer(1)].append((E, Fraction(1)))
                break
    rule: dict[Basic, Basic] = {}
    for rest, nodes in groups.items():
        numerator, denominator = 0, 1
        for _, r in nodes:
            numerator = gcd(numerator*r.denominator, r.numerator*denominator)
            denominator *= r.denominator
        step = Fraction(numerator, denominator)
        placeholder: Symbol = Dummy('E')
        back[placeholder] = exp(number_from_fraction(step)*rest)
        for node, r in nodes:
            power = r/step
            rule[node] = pow(placeholder, Integer(power.numerator))
    return [e.xreplace(rule) for e in expressions] if rule else list(expressions)


class _QuotientLift(_PolynomialLift):
    """Fractions of polynomials in the kernels, reduced modulo the
    relations after every operation."""

    def __init__(self, kernels: Sequence[Expr]) -> None:
        super().__init__(kernels)
        self.divisors: list[PolyElement[int]] = []

    def fraction(self, e: Expr) -> tuple[PolyElement[int], PolyElement[int]]:
        n, d = super().fraction(e)
        if self.divisors and isinstance(e, (Add, Mul, Pow)):
            n, d = n.rem(self.divisors), d.rem(self.divisors)
            if not d:
                raise ZeroDivisionError('division by zero in %s' % (e,))
        return n, d


def _lift(abstraction: _Abstraction, found: dict[Expr, int], sines_first: bool) -> _QuotientLift:
    special: list[Expr] = list(reversed(abstraction.root_order))
    if abstraction.imaginary:
        special.append(I)
    if sines_first:
        special.extend(abstraction.sines.values())
        special.extend(abstraction.cosines.values())
    else:
        special.extend(abstraction.cosines.values())
        special.extend(abstraction.sines.values())
    chosen = set(special)
    lift = _QuotientLift(special + [k for k in found if k not in chosen])
    divisors = [_PolynomialLift.fraction(lift, relation)[0] for relation in abstraction.relations]
    if abstraction.imaginary:
        unit = lift.index[I]
        divisors.append(unit*unit + lift.ring.one)
    lift.divisors = divisors
    return lift


def _measure(numerator: PolyElement[int], denominator: PolyElement[int]) -> tuple[int, int]:
    """The number of terms, then the number of kernels which occur."""
    used: set[int] = set()
    for f in (numerator, denominator):
        for monomial in f.terms:
            used.update(i for i, exponent in enumerate(monomial) if exponent)
    return len(numerator.terms) + len(denominator.terms), len(used)


def _moved(f: PolyElement[int], source: _QuotientLift, target: _QuotientLift) -> PolyElement[int]:
    """The polynomial in the ring of ``target`` (the same kernels in
    another order), reduced there."""
    positions = [source.kernels.index(kernel) for kernel in target.kernels]
    terms = {tuple(monomial[i] for i in positions): coefficient for monomial, coefficient in f.terms.items()}
    return target.ring.ring.from_dict(terms).rem(target.divisors)


@evaluating
def normal_form(e: ExprLike) -> Expr:
    """The expression as a quotient of two expanded polynomials in its
    kernels, in lowest terms, reduced modulo the relations of sines and
    cosines, of fractional powers and of the imaginary unit. Tangents,
    cotangents, secants and cosecants come out as sines and cosines.

    >>> from sympy_extras.core import I, Symbol
    >>> from sympy_extras.functions import cosh, sinh, sqrt, tan, cos
    >>> from sympy_extras.simplify.normalform import normal_form
    >>> x = Symbol('x')
    >>> normal_form(cosh(x)**2 - sinh(x)**2), normal_form((1 + I)**2/(1 - I)), normal_form(1 + tan(x)**2)
    (1, -1 + I, cos(x)**(-2))
    >>> normal_form((sqrt(x) + 1)*(sqrt(x) - 1)), normal_form(sqrt(x)**3/x + 1/sqrt(x))
    (x - 1, (x + 1)/sqrt(x))
    """
    expression = to_expr(e)
    abstraction = _Abstraction()
    [prepared] = _exponentials([_hyperbolic_as_exponentials(_logarithms_split(expression))], abstraction.back)
    abstracted = abstraction.abstract(prepared)
    found: dict[Expr, int] = {}
    _collect_kernels(abstracted, found)
    relations = abstraction.relations
    for relation in relations:
        _collect_kernels(relation, found)
    if not found:
        integers = _IntegerLift()
        return integers.ratio(*integers.fraction(abstracted))
    # the arithmetic is done modulo the relations, with cos**2 -> 1 - sin**2: the denominators of the terms of a
    # sum are then in one form, and their least common multiple is found
    lift = _lift(abstraction, found, False)
    numerator, denominator = lift.cancel(*lift.fraction(abstracted))
    best = lift.ratio(numerator, denominator)
    if abstraction.sines:
        # sin**2 -> 1 - cos**2 gives another normal form: the one with fewer terms is returned
        other = _lift(abstraction, found, True)
        p, q = _moved(numerator, lift, other), _moved(denominator, lift, other)
        if not q:
            raise ZeroDivisionError('division by zero in %s' % (expression,))
        p, q = other.cancel(p, q)
        if _measure(p, q) < _measure(numerator, denominator):
            best = other.ratio(p, q)
    return abstraction._restore(best)
