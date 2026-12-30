r"""
Radicals inside a transcendental tower: the integrands of the Risch
algorithm which are algebraic over a tower of exponentials, logarithms,
tangents and arc-tangents, when a change of the derivation makes the tower
transcendental again, and the purely algebraic integrands (Trager).

The integrand `f` lies in `E = K(y)` with `K = C(x, t_1, \ldots, t_k)`
the transcendental tower of :class:`~.risch.DifferentialExtension` and `y`
a radical: every root ``g**(p/q)`` of one radicand `g` is a power of `y =
g^{1/N}` (`N` the least common multiple of the `q`). When `g` is a rational
function `R(\theta)` of one function `\theta` of `x`, namely `x` itself,
`e^{c x}`, `\log(\alpha x + \beta)`, `\arctan(\alpha x + \beta)` or
`\tan(c x + d)`, and the curve `y^N = R(\theta)` has a rational
parametrisation `\theta = s(u)`, `y = r(u)` whose parameter `u = w(\theta,
y)` is a rational function on the curve, the field `C(\theta, y)` is
`C(u)` and the radical disappears:

- **Möbius radicands** `R = (a\theta + b)/(c\theta + d)` with `ad - bc
  \neq 0`, of any index `N`: `u = y`, `\theta = (b - d u^N)/(c u^N - a)`,
  and ``g**(p/q)`` is `u^{pN/q}` exactly, because `(z^{1/N})^k = z^{k/N}`
  for the principal roots and every integer `k`.
- **Square roots of quadratics** `R = A\theta^2 + B\theta + C` without a
  repeated root, by Euler's substitutions over the rationals: `u = y +
  \alpha\theta` when `A = \alpha^2`, `u = (y - \gamma)/\theta` when `C =
  \gamma^2`, `u = y/(\theta - r_1)` when `R` has the rational root `r_1`.
  In each case `\theta(u(x)) = \theta(x)` and `y(u(x)) = y(x)` hold
  exactly, since they only use `y^2 = R(\theta)`.

**The change of the derivation.** Let `(E, D)` be a differential field
with constant field `C`, `u \in E` with `Du \neq 0` and `D_u = D/Du`. An
extension `F` of `E` is elementary over `(E, D)` if and only if it is over
`(E, D_u)`: a logarithm (`D\vartheta = Dv/v`), an exponential
(`D\vartheta/\vartheta = Dv`) or an algebraic element for `D` is one for
`D_u`, and both derivations have the same constants. Since `D g = f` if and
only if `D_u g = f/Du`, **`f` has an elementary integral over `(E, D)` if
and only if `f/Du` has one over `(E, D_u)`** [Risch]_, [Bronstein]_
(Liouville's theorem holds over any differential field of characteristic
zero). With `E = C(u)(\ldots)` the integrand `f/Du = f\,dx/du` is in a
transcendental tower over `(C(u), d/du)` which the Risch algorithm of
:mod:`.risch` builds and decides; a :class:`~.risch.NonElementaryIntegral`
in `u` is therefore a proof for `x`.

The generator `\theta` and `x` itself are rewritten through `u`:

- `\theta = x`: `x = s(u)`, rational;
- `\theta = \log(\alpha x + \beta)`: `x = (e^{s(u)} - \beta)/\alpha`,
  exact since `e^{\log z} = z`;
- `\theta = \arctan(\alpha x + \beta)`: `x = (\tan s(u) - \beta)/\alpha`,
  exact since `\tan \arctan z = z`;
- `\theta = e^{c x}` (the exponentials `e^{k x + e}` with `k/c` an integer
  become `e^e \theta^{k/c}`, exactly) and `\theta = \tan(c x + d)`: `x` is
  not a rational function of `u` but a primitive over `C(u)`, with
  `dx/du = s'/(c s)`, respectively `s'/(c (1 + s^2))`. The integrand is
  written with the *stand-in* `\log s(u)` for `c x`, respectively
  `\arctan s(u)` for `c x + d`, which has the right derivative; the
  generator of the tower built for the stand-in is then mapped to `c x`
  (`c x + d`) and not to its own function, and so are the stand-ins inside
  the branch constants recorded by the tower: the antiderivative is a
  formal one in the tower, and `c x` is, like `\log s(u)`, a function with
  that derivative, so it is an antiderivative wherever `u(x)` is analytic,
  also off the strip `|\operatorname{Im} c x| < \pi` where `\log e^{c x} =
  c x`.

After the integration `u` is replaced by `w(\theta(x), y(x))` (the
principal root `g^{1/N}` for the Möbius radicands): `F(x) = G(u(x))` has
`F' = G'(u(x)) u'(x) = f(x)` wherever `u(x)` is analytic, because
`x(u(x)) = x` there.

When the radicand has no rational parametrisation but `x` appears only
through `\theta` and the radicals, the integrand in `\theta` (`f\,dx/d\theta`
with `dx/d\theta = 1, 1/(c\theta), e^\theta/\alpha, \ldots`) is algebraic or
transcendental over `C(\theta)` without radicals of other kinds; the
algebraic ones go to Trager's algorithm (:mod:`sympy_extras.integrals.trager`),
which decides them: an antiderivative, or a proof that the integral is not
elementary (a pole of order two or more at infinity which no function of
the field removes, or a residue divisor which is not torsion, by Mazur's
bound on a curve of genus one), or no decision (``NotImplementedError``).

Several radicands are removed one after the other, the innermost first
(each change of variable keeps the other radicals as radicals of rational
functions of `u`).

One radicand which is not rational in one such `\theta` but depends on the
top generator `t` of the tower (`\sqrt{x + e^x}`, `(x + \log x)^{1/3}`)
goes to :mod:`.radical_tower`: the components of the integrand in the
powers of the radical, each one decided by a Risch differential equation
and the residues and units of the curve `w^{N'} = f(t)`.

**Constant radicals.** A radical `\alpha = c^{1/n}` of a positive rational
`c` with `n` odd and `X^n - c` irreducible (Capelli: `c` is no `p`-th
power for a prime `p` dividing `n`) next to the radical of the integrand
(`2^{1/3} (x \tan x)^{2/3}`) is not in the constant field of the tower.
The integrand, a polynomial in `\alpha` over the tower, is written `f =
\sum_{i<n} \alpha^i f_i` with the `f_i` free of `\alpha`. The embeddings
`\alpha \mapsto \zeta^k \alpha` extend to automorphisms of `\bar C L`
commuting with `D` (`\alpha` is a constant), so if `f` has an elementary
integral so have its conjugates `\sum_i \zeta^{ik}\alpha^i f_i`, and the
invertible Vandermonde matrix of the `\zeta^{ik}` gives each
`\alpha^i f_i` back: **`f` has an elementary integral if and only if every
`f_i` has one**, and the integral is `\sum_i \alpha^i \int f_i`
[Risch]_. A radical in a denominator, of even index or of several bases
is left to the constant field of the tower (refused there).

**Isolated values of the parameters.** An elementary answer for a
radicand with parameters holds for their generic values;
:func:`parameter_cases` adds ``(F_v, Eq(p, v))`` for each isolated zero `p
= v` of the determinant of a Möbius radicand (or of the leading
coefficient of a radicand over the tower) where the generic answer is
undefined, `F_v` the integral of the integrand at `p = v` (see
``docs/conventions.md``).

What is not done: several radicands which mix the generators, square
roots of quadratics whose Euler substitution needs an irrational number,
the cases refused by :mod:`.radical_tower`, and radicals hidden in
exponentials or tangents
(`e^{\log(x)/2}` the tower builder cannot rewrite, `\tan(\arctan(x)/2)`):
the general algorithm (Risch, Davenport, Bronstein: integral bases over
`K[t]` for the derivation, the residue criterion at the places above `t`,
the Risch differential equation on an algebraic curve over `K`) is not
implemented, and these raise ``NotImplementedError`` as before. Curves of
positive genus below the top of the tower (`\log(x)/\sqrt{x^3 + 1}`) are
decided by :mod:`.algebraic_primitive` (a primitive monomial over a
curve) after this module.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import exp, log, sqrt
>>> from sympy_extras.integrals.risch.risch import risch_integrate
>>> x = symbols('x')
>>> risch_integrate(exp(x)*sqrt(exp(x) + 1), x)
2*(exp(x) + 1)**(3/2)/3
>>> risch_integrate(log(x)/sqrt(x), x)
2*sqrt(x)*log(x) - 4*sqrt(x)
>>> risch_integrate(exp(x)/sqrt(x), x)
Integral(exp(x)/sqrt(x), x)

References
==========

.. [Risch] R. H. Risch, *The problem of integration in finite terms*,
   Trans. AMS 139 (1969), the structure of elementary extensions and
   Liouville's theorem over a differential field.
.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005, sections 3.1 (differential
   fields, the derivation `D/Du`), 5.1 (Liouville's theorem) and 9.3;
   *Symbolic integration tutorial*, ISSAC 1998, section 5 (the mixed
   algebraic-transcendental case, not implemented here).
.. [Euler] L. Euler, *Institutiones calculi integralis* I (1768), the
   substitutions which make `\sqrt{A x^2 + B x + C}` rational.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import gcd, isqrt, lcm
from typing import Final, Literal, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import Lambda, diff, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational, nan, zoo
from sympy_extras.core.relational import eq
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.elementary.trigonometric import Atan, Tan, atan, tan
from sympy_extras.polys.polytools import factor
from .risch import DifferentialExtension, NonElementaryIntegral, risch_integrate_separate, unique_dummy
from .tower import RationalFunction, TowerPoly, UnsupportedConstant

__all__ = ['integrate_algebraic', 'radicands', 'parameter_cases']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: the function of ``x`` the radicand is a rational function of
Kind = Literal['x', 'exp', 'log', 'atan', 'tan']


def _xrep(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``xreplace`` with the rebuilt nodes evaluated."""
    return as_expr(e._xreplace_evaluated(rule))


def _is_radical(p: Pow, x: Symbol) -> bool:
    return isinstance(p.exp, Rational) and not isinstance(p.exp, Integer) and p.base.has(x)


def _radicals(f: Expr, x: Symbol) -> dict[Expr, list[Pow]]:
    """The roots ``g**(p/q)`` of ``f`` (``q > 1``, ``g`` depending on
    ``x``), by radicand."""
    found: dict[Expr, list[Pow]] = {}
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and _is_radical(node, x):
            found.setdefault(node.base, []).append(node)
    return found


def radicands(f: Expr, x: Symbol) -> list[Expr]:
    """The radicands of the roots of ``f`` which depend on ``x``, the
    innermost (those without a root of ``x`` inside) first.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt, exp
    >>> from sympy_extras.integrals.risch.algebraic import radicands
    >>> x = symbols('x')
    >>> radicands(sqrt(1 + sqrt(x))*exp(x), x)
    [x, sqrt(x) + 1]
    """
    bases = list(_radicals(f, x))
    inner = sorted((b for b in bases if not _radicals(b, x)), key=default_sort_key)
    outer = sorted((b for b in bases if _radicals(b, x)), key=default_sort_key)
    return inner + outer


def _linear(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(k, e0)`` with ``e == k*x + e0``, ``k`` nonzero and both free of ``x``."""
    if not e.has(x):
        return None
    k = diff(e, x)
    if k.has(x) or k == _ZERO:
        return None
    e0 = expand(e - k*x)
    if e0.has(x):
        return None
    return k, e0


def _rational_ratio(a: Expr, b: Expr) -> Optional[Fraction]:
    """``a/b`` when it is a rational number."""
    try:
        return (RationalFunction.from_expr(a) / RationalFunction.from_expr(b)).as_fraction()
    except (UnsupportedConstant, ZeroDivisionError):
        return None


def _number(q: Fraction) -> Expr:
    return Rational(q.numerator, q.denominator)


@dataclass(frozen=True)
class _Generator:
    """The function ``theta`` of ``x`` through which the radicand is rational.

    ``kind`` 'x': ``theta = x``; 'exp': ``theta = exp(c*x)``; 'log' and
    'atan': ``theta = log(c*x + d)``, ``atan(c*x + d)``; 'tan': ``theta =
    tan(c*x + d)``. ``atoms`` maps the nodes of the integrand which are
    functions of ``theta`` to their values in the placeholder ``Theta``."""
    kind: Kind
    theta: Expr
    c: Expr
    d: Expr
    Theta: Symbol
    atoms: dict[Basic, Basic] = field(default_factory=dict)

    def inverse(self, T: Expr) -> tuple[Expr, Optional[Expr]]:
        """``x`` as an expression of ``theta = T`` and the stand-in of the
        primitive cases (``log(T)`` for ``c*x``, ``atan(T)`` for ``c*x + d``)."""
        if self.kind == 'x':
            return T, None
        if self.kind == 'log':
            return (exp(T) - self.d)/self.c, None
        if self.kind == 'atan':
            return (tan(T) - self.d)/self.c, None
        if self.kind == 'exp':
            stand = log(T)
            return stand/self.c, stand
        stand = atan(T)
        return (stand - self.d)/self.c, stand

    def dx_dtheta(self, T: Expr) -> Expr:
        """``dx/dtheta`` at ``theta = T``."""
        if self.kind == 'x':
            return _ONE
        if self.kind == 'log':
            return exp(T)/self.c
        if self.kind == 'atan':
            return (1 + tan(T)**2)/self.c
        if self.kind == 'exp':
            return 1/(self.c*T)
        return 1/(self.c*(1 + T**2))

    def target(self, X: Symbol) -> Expr:
        """What the stand-in stands for, in ``X`` for ``x``."""
        if self.kind == 'exp':
            return self.c*X
        return self.c*X + self.d


def _exponentials(e: Expr, x: Symbol) -> dict[Basic, tuple[Expr, Expr]]:
    """The exponentials ``exp(k*x + e0)`` of ``e`` with ``(k, e0)``, and the
    powers ``b**(k*x + e0)`` of the positive numbers ``b``, which are
    ``exp(k*log(b)*x + e0*log(b))`` by the definition of the principal power,
    with ``(k*log(b), e0*log(b))``."""
    found: dict[Basic, tuple[Expr, Expr]] = {}
    for node in e.atoms(Exp):
        if isinstance(node, Exp):
            linear = _linear(as_expr(node.args[0]), x)
            if linear is not None:
                found[node] = linear
    for node in e.atoms(Pow):
        if isinstance(node, Pow) and node.exp.has(x) and not node.base.free_symbols \
                and node.base.is_positive is True:
            linear = _linear(node.exp, x)
            if linear is not None:
                lb = log(node.base)
                found[node] = (linear[0]*lb, linear[1]*lb)
    return found


def _exponential_generator(f: Expr, base: Expr, x: Symbol, Theta: Symbol) -> Optional[_Generator]:
    """``theta = exp(c*x)`` when the exponentials of ``x`` in the radicand
    have linear arguments; ``c`` divides the coefficients of ``x`` of all
    the linear exponentials of ``f`` commensurable with them."""
    inside = [e for e in base.atoms(Exp, Pow) if e.has(x) and (isinstance(e, Exp) or (
        isinstance(e, Pow) and e.exp.has(x)))]
    if not inside:
        return None
    linear = _exponentials(f, x)
    if any(e not in linear for e in inside):
        return None
    k0 = linear[min(inside, key=default_sort_key)][0]
    ratios: dict[Basic, Fraction] = {}
    for e, (k, _) in linear.items():
        q = _rational_ratio(k, k0)
        if q is not None:
            ratios[e] = q
    if any(e not in ratios for e in inside):
        return None
    numerator = 0
    denominator = 1
    for q in ratios.values():
        numerator = gcd(numerator, q.numerator)
        denominator = lcm(denominator, q.denominator)
    g = Fraction(numerator, denominator)
    c = expand(k0*_number(g))
    atoms: dict[Basic, Basic] = {}
    theta = exp(c*x)
    for e, q in sorted(ratios.items(), key=lambda item: default_sort_key(item[0])):
        m = q/g
        e0 = linear[e][1]
        atoms[e] = exp(e0)*pow(Theta, Integer(m.numerator))
        if m == 1 and e0 == _ZERO:
            # theta as the integrand writes it (2**x rather than exp(x*log(2)))
            theta = as_expr(e)
    return _Generator('exp', theta, c, _ZERO, Theta, atoms)


def _single_generator(base: Expr, x: Symbol, Theta: Symbol) -> Optional[_Generator]:
    """``theta = log(c*x + d)``, ``atan(c*x + d)`` or ``tan(c*x + d)``,
    the only function of ``x`` in the radicand."""
    for cls, kind in ((Log, 'log'), (Atan, 'atan'), (Tan, 'tan')):
        nodes = {e for e in base.atoms(cls) if e.has(x)}
        if len(nodes) != 1:
            continue
        node = as_expr(nodes.pop())
        found = _linear(as_expr(node.args[0]), x)
        if found is None:
            return None
        c, d = found
        if kind == 'log':
            return _Generator('log', node, c, d, Theta, {node: Theta})
        if kind == 'atan':
            return _Generator('atan', node, c, d, Theta, {node: Theta})
        return _Generator('tan', node, c, d, Theta, {node: Theta})
    return None


def _generator(f: Expr, base: Expr, x: Symbol) -> Optional[tuple[_Generator, Expr]]:
    """The generator of the radicand ``base`` and the radicand as a rational
    function of ``Theta``."""
    Theta = unique_dummy('theta')
    gen: Optional[_Generator]
    if base.is_rational_function(x):
        gen = _Generator('x', x, _ONE, _ZERO, Theta)
        R = _xrep(base, {x: Theta})
    else:
        gen = _exponential_generator(f, base, x, Theta)
        if gen is None:
            gen = _single_generator(base, x, Theta)
        if gen is None:
            return None
        R = _xrep(base, gen.atoms)
    if R.has(x) or not R.has(Theta) or not R.is_rational_function(Theta):
        return None
    return gen, R


@dataclass(frozen=True)
class _Parametrisation:
    """``theta = s(u)``; the root ``base**q`` is ``r(u)**(q*N)`` (``N`` the
    index); ``u`` is ``w(theta, y)`` with ``y = base**(1/N)``."""
    s: Expr
    r: Expr
    N: int
    euler: Literal['moebius', 'leading', 'constant', 'root']
    alpha: Expr
    #: ``a*d - b*c`` of a Möbius radicand ``(a*theta + b)/(c*theta + d)``
    #: (its zeros in the parameters make the radicand constant)
    determinant: Expr = Integer(1)


def _coefficients(R: Expr, Theta: Symbol) -> Optional[tuple[list[RationalFunction], list[RationalFunction]]]:
    """The coefficients in ``Theta`` of the numerator and the denominator of
    ``R``, highest first."""
    try:
        F = RationalFunction.from_expr(R)
    except (UnsupportedConstant, ZeroDivisionError):
        return None
    num, den = F.as_numer_denom()
    p = TowerPoly.from_element(num, Theta)
    q = TowerPoly.from_element(den, Theta)
    if p is None or q is None:
        return None
    return p.all_coeffs(), q.all_coeffs()


def _rational_root(q: Fraction) -> Optional[Fraction]:
    """The nonnegative square root of ``q`` when it is rational."""
    if q < 0:
        return None
    a, b = isqrt(q.numerator), isqrt(q.denominator)
    if a*a == q.numerator and b*b == q.denominator:
        return Fraction(a, b)
    return None


def _parametrise(R: Expr, Theta: Symbol, N: int, u: Symbol) -> Optional[_Parametrisation]:
    """A rational parametrisation of ``y**N == R(Theta)``: Möbius radicands
    of any index, square roots of quadratics with a rational Euler
    substitution."""
    found = _coefficients(R, Theta)
    if found is None:
        return None
    num, den = found
    if len(num) <= 2 and len(den) <= 2 and max(len(num), len(den)) == 2:
        a, b = (num if len(num) == 2 else [RationalFunction.from_int(0)] + num)
        c, d = (den if len(den) == 2 else [RationalFunction.from_int(0)] + den)
        if (a*d - b*c).is_zero:
            return None
        A, B, C, D = a.as_expr(), b.as_expr(), c.as_expr(), d.as_expr()
        uN = pow(u, Integer(N))
        return _Parametrisation((B - D*uN)/(C*uN - A), u, N, 'moebius', _ZERO, (a*d - b*c).as_expr())
    if N != 2 or len(num) != 3 or len(den) != 1:
        return None
    lead, mid, const = (k/den[0] for k in num)
    qa, qb, qc = lead.as_fraction(), mid.as_fraction(), const.as_fraction()
    if qa is None or qb is None or qc is None or qa == 0 or qb*qb == 4*qa*qc:
        return None
    A, B, C = _number(qa), _number(qb), _number(qc)
    alpha = _rational_root(qa)
    if alpha is not None:
        # y = u - alpha*theta
        al = _number(alpha)
        s = (u**2 - C)/(2*al*u + B)
        return _Parametrisation(s, u - al*s, 2, 'leading', al)
    gamma = _rational_root(qc)
    if gamma is not None and gamma != 0:
        # y = u*theta + gamma
        ga = _number(gamma)
        s = (B - 2*ga*u)/(u**2 - A)
        return _Parametrisation(s, u*s + ga, 2, 'constant', ga)
    disc = _rational_root(qb*qb - 4*qa*qc)
    if disc is not None:
        # y = u*(theta - r1), r1 and r2 the rational roots
        r1, r2 = (-qb + disc)/(2*qa), (-qb - disc)/(2*qa)
        R1, R2 = _number(r1), _number(r2)
        s = (A*R2 - R1*u**2)/(A - u**2)
        return _Parametrisation(s, u*(s - R1), 2, 'root', R1)
    return None


def _parameter_of_x(gen: _Generator, param: _Parametrisation, base: Expr) -> Expr:
    """``u`` as a function of ``x``."""
    y = pow(base, Rational(1, param.N))
    theta = gen.theta
    if param.euler == 'moebius':
        return y
    if param.euler == 'leading':
        return y + param.alpha*theta
    if param.euler == 'constant':
        return (y - param.alpha)/theta
    return y/(theta - param.alpha)


def _count(f: Expr, x: Symbol) -> int:
    return len(_radicals(f, x))


def _patched(DE: DifferentialExtension, stand: Expr, target: Expr, kind: Literal['log', 'atan']) -> bool:
    """Map the generator of the stand-in, and the stand-in inside the branch
    constants, to ``target``; ``False`` when the tower uses the stand-in in a
    way this does not cover (then nothing is integrated with it)."""
    if DE.sincos_args:
        # restore_sincos() drops the terms free of the variable u, which
        # would drop terms in x
        return False
    arg = as_expr(stand.args[0])
    i = unique_dummy('i')
    accounted = False
    for j, (ext, extarg) in enumerate(zip(DE.exts, DE.extargs)):
        if ext == kind and extarg == arg:
            DE.Tfuncs[j] = Lambda(i, target)
            accounted = True
        elif DE.Tfuncs[j](DE.x).has(stand):
            return False
    backsubs: list[tuple[Expr, Expr]] = []
    for old, new in DE.backsubs:
        if old.has(stand):
            return False
        if new.has(stand):
            # a branch constant log(w) - (the generators of log(w)), with
            # the stand-in inside w: in x
            accounted = True
            new = _xrep(new, {stand: target})
        backsubs.append((old, new))
    DE.backsubs = backsubs
    # the stand-in went into the tower either as its own generator or
    # through a branch constant; anything else is not understood
    return accounted


def _stand_node(stand: Expr) -> tuple[Optional[Expr], int]:
    """``(node, sign)`` with ``stand == sign*node`` and ``node`` the ``log``
    or ``atan`` node the tower sees: the core writes ``atan(-u**2)`` as
    ``-atan(u**2)`` (an odd function), so the node of the stand-in is
    ``atan(u**2)`` with the sign -1; ``(None, 0)`` for another form."""
    if isinstance(stand, (Log, Atan)):
        return stand, 1
    coeff, rest = stand.as_coeff_Mul()
    if coeff == -1 and isinstance(rest, Atan):
        return rest, -1
    return None, 0


def _back(e: Expr, rule: dict[Basic, Basic], gen: _Generator) -> Expr:
    """``e`` with the parameters replaced by their functions of ``x``; for
    ``theta = atan(L)``, ``tan(atan(L))`` written ``L`` (the core leaves it,
    where SymPy evaluates it)."""
    e = _xrep(e, rule)
    if gen.kind == 'atan':
        e = _xrep(e, {tan(gen.theta): as_expr(gen.theta.args[0])})
    return e


def _mapped(f: Expr, x: Symbol, A: Expr, I: Expr, rule: dict[Basic, Basic], U: Expr,
            gen: _Generator) -> tuple[Expr, Expr]:
    """The integral ``(A, I)`` in the parameter ``u`` as an integral in
    ``x``: ``u = U(x)`` and the nonelementary part ``i(u) du = i(U(x))
    U'(x) dx``."""
    elementary = _back(A, rule, gen)
    if isinstance(I, NonElementaryIntegral):
        if elementary == _ZERO:
            return _ZERO, NonElementaryIntegral(f, x)
        return elementary, NonElementaryIntegral(_back(I.function, rule, gen)*diff(U, x), x)
    return elementary, _ZERO


@dataclass(frozen=True)
class _Plan:
    """The change of variable which removes the radicand ``base``: its
    roots ``radicals``, its generator and the parametrisation of the curve
    (``None`` when there is none)."""
    base: Expr
    radicals: list[Pow]
    gen: _Generator
    param: Optional[_Parametrisation]
    u: Symbol


def _plan(f: Expr, x: Symbol, base: Expr, radicals: list[Pow]) -> Optional[_Plan]:
    found = _generator(f, base, x)
    if found is None:
        return None
    gen, R = found
    N = 1
    for p in radicals:
        exponent = p.exp
        if isinstance(exponent, Rational):
            N = lcm(N, exponent.q)
    u = unique_dummy('u')
    return _Plan(base, radicals, gen, _parametrise(R, gen.Theta, N, u), u)


def _substituted(f: Expr, x: Symbol, plan: _Plan, param: _Parametrisation, handle_first: str,
                 rewrite_complex: Optional[bool], conds: str) -> Optional[tuple[Expr, Expr]]:
    """The integral of ``f`` by the change of variable ``theta = s(u)``
    which removes the radicand of ``plan``; ``None`` when the integrand in
    ``u`` is not a transcendental one (or one with fewer radicands)."""
    gen, u = plan.gen, plan.u
    rule: dict[Basic, Basic] = dict(gen.atoms)
    for p in plan.radicals:
        exponent = p.exp
        if isinstance(exponent, Rational):
            k = Fraction(exponent.p, exponent.q)*param.N
            rule[p] = pow(param.r, Integer(k.numerator))
    s = param.s
    rule = {old: _xrep(as_expr(new), {gen.Theta: s}) for old, new in rule.items()}
    f1 = _xrep(f, rule)
    xs, stand = gen.inverse(s)
    node: Optional[Expr] = None
    sign = 1
    if stand is not None:
        node, sign = _stand_node(stand)
        if node is None or f1.has(node):
            # the stand-in is not a node of its own, or it would be ambiguous
            return None
    h = _xrep(f1, {x: xs})*gen.dx_dtheta(s)*diff(s, u)
    if h.has(x) or _count(h, u) >= _count(f, x):
        return None
    U = _parameter_of_x(gen, param, plan.base)
    back: dict[Basic, Basic] = {u: U}
    if node is not None and h.has(node):
        kind: Literal['log', 'atan'] = 'log' if gen.kind == 'exp' else 'atan'
        X = unique_dummy('x')
        DE = DifferentialExtension(h, u, handle_first=handle_first, dummy=True, rewrite_complex=rewrite_complex)
        # node == sign*stand, and the stand-in stands for the target
        if not _patched(DE, node, sign*gen.target(X), kind):
            return None
        A, I = risch_integrate_separate(h, u, DE, handle_first, rewrite_complex, conds)
        back[X] = x
    else:
        A, I = risch_integrate_separate(h, u, None, handle_first, rewrite_complex, conds)
    elementary, rest = _mapped(f, x, A, I, back, U, gen)
    if rest == _ZERO:
        # the radicand is constant where the determinant vanishes
        elementary = parameter_cases(f, x, elementary, [param.determinant], handle_first, rewrite_complex, conds)
    return elementary, rest


def _algebraic_in_theta(f: Expr, x: Symbol, gen: _Generator) -> Optional[tuple[Expr, Expr]]:
    """Trager's algorithm on ``f dx/dtheta`` when it is an algebraic
    function of ``theta`` (``x`` only through ``theta`` and the radicals);
    ``None`` when it is not or the integral is not decided."""
    if gen.kind == 'tan' or gen.kind == 'atan':
        # dx/dtheta is not algebraic in theta
        return None
    T = gen.Theta
    xs, stand = gen.inverse(T)
    g = _xrep(_xrep(f, gen.atoms), {x: xs})*gen.dx_dtheta(T)
    if g.has(x) or (stand is not None and g.has(stand)) or not g.is_algebraic_expr(T):
        return None
    found = _trager(g, T)
    if found is None:
        return None
    A, I = found
    return _mapped(f, x, A, I, {T: gen.theta}, gen.theta, gen)


def _trager(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """Trager's algorithm on the algebraic function ``f``: ``(F, 0)``,
    ``(F, NonElementaryIntegral(h, x))`` when the remainder ``h`` is proved
    nonelementary, ``None`` when the integral is not decided."""
    from ..trager import is_nonelementary_algebraic, trager_reduce
    found = trager_reduce(f, x)
    if found is None:
        return None
    F, h = found
    if h == _ZERO:
        return F, _ZERO
    if is_nonelementary_algebraic(f, x) is not True:
        return None
    if F == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return F, NonElementaryIntegral(h, x)


def _parameter_points(parts: Sequence[Expr], x: Symbol) -> list[tuple[Symbol, Expr]]:
    """The isolated values ``(p, v)`` of the parameters at which a factor
    of one of ``parts`` free of ``x`` vanishes: for each irreducible factor
    linear in a parameter ``p`` with a numerical coefficient, ``p`` as a
    function of the others."""
    points: list[tuple[Symbol, Expr]] = []
    for part in parts:
        if not (part.free_symbols - {x}):
            continue
        for g in Mul.make_args(factor(part)):
            g = as_expr(g)
            while isinstance(g, Pow) and g.exp.is_positive is True:
                g = g.base
            if g.has(x):
                continue
            for p in sorted((s for s in g.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name):
                if not g.is_polynomial(p):
                    continue
                c1 = diff(g, p)
                if c1.has(p) or not c1.is_number or c1 == _ZERO:
                    continue
                point = (p, expand(-(g - c1*p)/c1))
                if point not in points:
                    points.append(point)
                break
    return points


def parameter_cases(f: Expr, x: Symbol, generic: Expr, parts: Sequence[Expr], handle_first: str = 'log',
                    rewrite_complex: Optional[bool] = None, conds: str = 'piecewise') -> Expr:
    r"""The antiderivative ``generic`` of ``f`` (for generic values of the
    parameters) with a case for each isolated value of a parameter at which
    one of ``parts`` (expressions in the parameters whose zeros change the
    structure of the radicals: the determinant of a Möbius radicand, the
    leading coefficient of a radicand in the top generator of the tower)
    vanishes and ``generic`` is undefined (``zoo`` or ``nan`` after the
    substitution) while ``f`` is defined and has an elementary integral
    there: ``Piecewise((value, Eq(p, v)), ..., (generic, True))``. Only
    with ``conds == 'piecewise'``; the other isolated values are left to
    :func:`~sympy_extras.integrals.indefinite.indefinite_integral`.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, sqrt
    >>> from sympy_extras.integrals.risch.algebraic import parameter_cases
    >>> x, a, b = symbols('x a b')
    >>> parameter_cases(sqrt(a*exp(x) + b), x, 2*sqrt(a*exp(x) + b)
    ...     + sqrt(b)*log((sqrt(a*exp(x) + b) - sqrt(b))/(sqrt(a*exp(x) + b) + sqrt(b))), [a])
    Piecewise((sqrt(b)*x, Eq(a, 0)), (sqrt(b)*log((-sqrt(b) + sqrt(a*exp(x) + b))/(sqrt(b) + sqrt(a*exp(x) + b))) + 2*sqrt(a*exp(x) + b), True))
    """
    if conds != 'piecewise' or not (f.free_symbols - {x}):
        return generic
    cases: list[tuple[Expr, Boolean]] = []
    for p, v in _parameter_points(parts, x):
        at = generic.subs(p, v)
        if not at.has(zoo, nan):
            continue
        f_at = f.subs(p, v)
        if f_at.has(zoo, nan):
            # the integrand is not defined there
            continue
        # the radicals of the parameters alone (sqrt(b)) as new constants:
        # an antiderivative for every value of them is one for theirs
        constants: dict[Basic, Basic] = {}
        for node in f_at.atoms(Pow):
            if isinstance(node, Pow) and not node.has(x) and node.free_symbols \
                    and isinstance(node.exp, Rational) and not isinstance(node.exp, Integer):
                constants[node] = unique_dummy('c')
        try:
            A, rest = risch_integrate_separate(_xrep(f_at, constants), x, None, handle_first, rewrite_complex, conds)
        except NotImplementedError:
            continue
        if rest != _ZERO:
            continue
        A = _xrep(A, {c: node for node, c in constants.items()})
        if A.has(zoo, nan):
            continue
        cases.append((A, eq(p, v)))
    if not cases:
        return generic
    return piecewise(*cases, (generic, true))


def _prime_factors(n: int) -> list[int]:
    found: list[int] = []
    p = 2
    while p*p <= n:
        if n % p == 0:
            found.append(p)
            while n % p == 0:
                n //= p
        p += 1
    if n > 1:
        found.append(n)
    return found


def _is_power(q: Fraction, n: int) -> bool:
    """Whether the positive rational ``q`` is the ``n``-th power of a
    rational number."""
    def root(m: int) -> bool:
        r = round(m ** (1/n))
        return any(c > 0 and c**n == m for c in (r - 1, r, r + 1))
    return root(q.numerator) and root(q.denominator)


@dataclass(frozen=True)
class _ConstantRadical:
    """The constant radicals ``c**(p/q)`` of an integrand as the powers
    ``A**k`` of ``alpha = c**(1/n)`` (``n`` odd, ``A**n - c`` irreducible
    over the rationals)."""
    c: Fraction
    n: int
    A: Symbol
    rule: dict[Basic, Basic]


def _constant_radical(f: Expr) -> Optional[_ConstantRadical]:
    """The radicals of one positive rational number with odd indices in
    ``f`` (``2**(1/3)``, ``3**(2/5)``), which the field of the tower does
    not have (it has ``I`` and the square roots of integers); ``None``
    when there are none, several bases, or ``c**(1/n)`` has a smaller
    degree than ``n``."""
    nodes: list[Pow] = []
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and isinstance(node.exp, Rational) and not isinstance(node.exp, Integer) \
                and isinstance(node.base, Rational) and node.base.is_positive is True and node.exp.q % 2 == 1:
            nodes.append(node)
    bases = {p.base for p in nodes}
    if len(bases) != 1:
        return None
    base = bases.pop()
    if not isinstance(base, Rational):
        return None
    c = Fraction(base.p, base.q)
    n = 1
    for p in nodes:
        exponent = p.exp
        if isinstance(exponent, Rational):
            n = lcm(n, exponent.q)
    # Capelli: A**n - c is irreducible over QQ when c is no l-th power for
    # the primes l dividing n (n odd)
    if any(_is_power(c, ell) for ell in _prime_factors(n)):
        return None
    A = unique_dummy('alpha')
    rule: dict[Basic, Basic] = {}
    for p in nodes:
        exponent = p.exp
        if isinstance(exponent, Rational):
            rule[p] = pow(A, Integer(exponent.p*n//exponent.q))
    return _ConstantRadical(c, n, A, rule)


def _in_powers(e: Expr, radical: _ConstantRadical) -> Optional[list[Expr]]:
    """The coefficients ``[e_0, ..., e_(n-1)]``, free of ``A``, with ``e ==
    sum e_i*A**i`` modulo ``A**n - c``; ``None`` when ``A`` is in ``e``
    other than in sums, products and integer powers of ``A`` and of
    polynomials in it (inside a function, a radical or a denominator)."""
    n, A = radical.n, radical.A
    c = Rational(radical.c.numerator, radical.c.denominator)
    if not e.has(A):
        return [e] + [_ZERO]*(n - 1)

    def monomial(k: int) -> list[Expr]:
        # A**k = c**(k//n)*A**(k % n)
        found = [_ZERO]*n
        found[k % n] = pow(c, Integer(k//n))
        return found

    def times(a: list[Expr], b: list[Expr]) -> list[Expr]:
        found = [_ZERO]*n
        for i, ai in enumerate(a):
            if ai == _ZERO:
                continue
            for j, bj in enumerate(b):
                if bj == _ZERO:
                    continue
                k = i + j
                term = mul(ai, bj) if k < n else mul(c, ai, bj)
                found[k % n] = add(found[k % n], term)
        return found

    if e == A:
        return monomial(1)
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        if e.base == A:
            return monomial(e.exp.p)
        if e.exp.p < 0:
            return None
        inner = _in_powers(e.base, radical)
        if inner is None:
            return None
        found = monomial(0)
        for _ in range(e.exp.p):
            found = times(found, inner)
        return found
    if isinstance(e, Add):
        found = [_ZERO]*n
        for a in e.args:
            part = _in_powers(as_expr(a), radical)
            if part is None:
                return None
            found = [add(u, v) for u, v in zip(found, part)]
        return found
    if isinstance(e, Mul):
        found = monomial(0)
        for a in e.args:
            part = _in_powers(as_expr(a), radical)
            if part is None:
                return None
            found = times(found, part)
        return found
    return None


def _by_constant_radical(f: Expr, x: Symbol, handle_first: str, rewrite_complex: Optional[bool],
                         conds: str) -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f`` with a constant radical ``alpha = c**(1/n)``
    (``n`` odd) which the field of the tower does not have, from those of
    the parts ``f_i`` of ``f = sum_i alpha**i f_i`` (``i < n``, the ``f_i``
    free of ``alpha``).

    Theorem: ``f`` has an elementary integral if and only if every ``f_i``
    has one. The constant field ``C_0`` of the other parts (the rationals,
    ``I``, square roots, parameters) has degree a power of two over the
    rationals (times a purely transcendental extension), so ``alpha``,
    of odd degree ``n`` over the rationals (Capelli), has degree ``n`` over
    ``C_0`` and over the field ``L`` of the ``f_i`` (algebraic over the
    constants means constant). The embeddings ``tau_k: alpha -> zeta**k
    alpha`` over ``L`` commute with the derivation and map an elementary
    integral of ``f`` to one of ``tau_k(f) = sum_i (zeta**k alpha)**i f_i``;
    the Vandermonde matrix of the ``n`` distinct conjugates gives back each
    ``f_i`` as a constant combination of the ``tau_k(f)`` (Liouville's
    theorem: the constants enter linearly). Hence the nonelementary parts,
    summed with their powers of ``alpha``, are not elementary."""
    radical = _constant_radical(f)
    if radical is None:
        return None
    parts = _in_powers(_xrep(f, radical.rule), radical)
    if parts is None or any(p.has(radical.A) for p in parts):
        return None
    elementary: list[Expr] = []
    rest: list[Expr] = []
    for i, part in enumerate(parts):
        if part == _ZERO:
            continue
        alpha = pow(Rational(radical.c.numerator, radical.c.denominator), Rational(i, radical.n))
        A, I = risch_integrate_separate(part, x, None, handle_first, rewrite_complex, conds)
        if A != _ZERO:
            elementary.append(mul(alpha, A))
        if isinstance(I, NonElementaryIntegral):
            rest.append(mul(alpha, I.function))
    result = add(*elementary)
    if not rest:
        return result, _ZERO
    if result == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return result, NonElementaryIntegral(add(*rest), x)


def integrate_algebraic(f: Expr, x: Symbol, handle_first: str = 'log', rewrite_complex: Optional[bool] = None,
                        conds: str = 'piecewise') -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, which has roots of functions of ``x``, as
    :func:`~.risch.risch_integrate_separate` returns it: ``(ans, i)`` with
    ``ans`` elementary and ``i`` a :class:`~.risch.NonElementaryIntegral`
    (proved) or ``0``; ``None`` when no change of variable removes the
    roots and the integrand is not algebraic, or the integral is not
    decided.

    The roots are removed one radicand at a time, the innermost first, by
    the rational parametrisations of the module docstring; a radicand
    without one goes to Trager's algorithm when ``f`` is algebraic in its
    generator. ``None`` also when the Risch algorithm on every transformed
    integrand raises ``NotImplementedError`` or Trager's algorithm does not
    decide: :func:`~.risch.risch_integrate_separate` then raises its own
    ``NotImplementedError`` about ``f``.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log, sqrt
    >>> from sympy_extras.integrals.risch.algebraic import integrate_algebraic
    >>> x = symbols('x')
    >>> integrate_algebraic(sqrt(log(x))/x, x)
    (2*log(x)**(3/2)/3, 0)
    >>> integrate_algebraic(exp(sqrt(x)), x)
    ((2*sqrt(x) - 2)*exp(sqrt(x)), 0)
    >>> integrate_algebraic(x*sqrt(exp(x) + 1), x)
    (0, Integral(x*sqrt(exp(x) + 1), x))
    """
    found = _by_constant_radical(f, x, handle_first, rewrite_complex, conds)
    if found is not None:
        return found
    radicals = _radicals(f, x)
    if not radicals:
        return None
    plans: list[_Plan] = []
    for base in radicands(f, x):
        plan = _plan(f, x, base, radicals[base])
        if plan is not None:
            plans.append(plan)
    # the Möbius radicands first: the substitution is fast, and the answer
    # is written in powers of the root; then the others by Trager's
    # algorithm when the integrand is algebraic in their generator (its
    # answers are written with the roots themselves), else by Euler's
    # substitutions
    steps: list[tuple[_Plan, bool]] = []
    for plan in plans:
        param = plan.param
        if param is not None and param.euler == 'moebius':
            steps.append((plan, False))
    algebraic_tried = False
    for plan in plans:
        param = plan.param
        if param is not None and param.euler == 'moebius':
            continue
        if plan.gen.kind != 'x' or not algebraic_tried:
            algebraic_tried = algebraic_tried or plan.gen.kind == 'x'
            steps.append((plan, True))
        if param is not None:
            steps.append((plan, False))
    for plan, trager in steps:
        param = plan.param
        try:
            if trager:
                found = _algebraic_in_theta(f, x, plan.gen)
            elif param is not None:
                found = _substituted(f, x, plan, param, handle_first, rewrite_complex, conds)
            else:
                found = None
        except NotImplementedError:
            # the integrand in u is not one the Risch algorithm handles;
            # another radicand may still do (every change of variable is
            # valid), else the caller's error about f is raised
            continue
        if found is not None:
            return found
    if not algebraic_tried and f.is_algebraic_expr(x):
        return _trager(f, x)
    # one radicand which mixes the generators of the tower (sqrt(x +
    # exp(x))): the components in the powers of the radical
    from .radical_tower import integrate_radical_tower
    return integrate_radical_tower(f, x, handle_first, rewrite_complex, conds)
