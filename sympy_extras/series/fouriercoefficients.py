r"""Fourier series of piecewise exponential-trigonometric polynomials,
with the coefficients in closed form for a symbolic index.

For a function $f$ on $(a, b)$, extended with the period $T = b - a$,
and $\omega = 2\pi/T$,

.. math:: f(x) \sim \frac{a_0}{2} + \sum_{n \ge 1} a_n \cos n \omega x + b_n \sin n \omega x,
          \qquad
          a_n = \frac{2}{T} \int_a^b f(x) \cos n \omega x\, dx, \quad
          b_n = \frac{2}{T} \int_a^b f(x) \sin n \omega x\, dx.

**The pieces.** ``f`` is a ``Piecewise`` whose conditions are bounds
``x < c``, ``x <= c``, ``x > c`` or ``x >= c`` (each piece takes what the
earlier ones leave, as ``Piecewise`` does), or an expression; ``Abs``,
``sign`` and ``Heaviside`` of a linear function of ``x``, or of the sine
or cosine of one (with numbers), are split at their zeros. The breakpoints
may contain parameters: their order is decided from the assumptions on
the symbols (or the ``assumptions`` given); when it is not, the ends of
the pieces are ``Min`` and ``Max`` of the breakpoints, which is the
exact value for every order.

**The integrals.** On a piece, $f$ is a sum of terms $x^k e^{px}(\alpha
\cos qx + \beta \sin qx)$ (products and integer powers of polynomials,
``exp``, ``sin``, ``cos``, ``sinh``, ``cosh`` of linear functions of $x$,
written in this form by the product formulas). The product with $\cos
\nu x$ or $\sin \nu x$ ($\nu = n\omega$) is a sum of terms $x^k e^{px}
\cos rx$, $x^k e^{px} \sin rx$ with $r = q \pm \nu$, whose antiderivatives
are, with $\lambda = p + i r$ and $(p - ir)^{j+1} = A_j + i B_j$,

.. math:: \int x^k e^{px} \cos rx\, dx = e^{px} \sum_{j=0}^{k} (-1)^j \frac{k!}{(k-j)!}\,
          x^{k-j}\, \frac{A_j \cos rx - B_j \sin rx}{(p^2 + r^2)^{j+1}}

(the imaginary part, with $A_j \sin rx + B_j \cos rx$, for the sine):
the real and imaginary parts of $\int x^k e^{\lambda x} dx = e^{\lambda x}
\sum_j (-1)^j k!/(k-j)!\, x^{k-j}/\lambda^{j+1}$ [1]_. They hold unless
$p = r = 0$, where the integrand is $x^k$ (or 0).

**The isolated values.** The index $n$ stays a symbol (a positive
integer), so that $\sin n\pi = 0$ and $\cos n\pi = (-1)^n$ at the ends,
and $a_n$, $b_n$ are formulas in $n$. A term with $p = 0$ and $r = q - n
\omega$ is degenerate at $n = q/\omega$: the formula divides by zero
there (the *resonance*: $x \sin x$ on $(-\pi, \pi)$ has $a_n = 2(-1)^{n+1}
/(n^2 - 1)$ but $a_1 = -1/2$). Each such value of $n$ which is a positive
integer, or each value of a parameter which makes a term degenerate
($\cos ax$ at $a = n$), gets its own case, ``Eq(n, 1)`` first, the value
computed at the point rather than taken as a limit; the values of $n$
which are not integers ($\sin(x/2)$: $n = 1/2$) need none. The mean
$a_0$ is computed separately, with its cases on the parameters. The
coefficients are given in normal form; the exponentials at the ends of a
symmetric interval, which come in pairs $e^{\pm pL}$, are written with
$\cosh pL$ and $\sinh pL$ when that is shorter ($2\sinh(\pi)/\pi$ for
$e^x$ on $(-\pi, \pi)$).

At a point of discontinuity the series converges to the mean of the
one-sided limits of the periodic extension (Dirichlet; at the ends of
the interval, the mean of $f(a^+)$ and $f(b^-)$) [2]_:
:func:`fourier_sum_at`. The half-range series
(:func:`half_range_coefficients`) are those of the odd or even extension
of $f$ from $(0, L)$ to $(-L, L)$.

Examples
========

>>> from sympy_extras.core import Symbol, pi
>>> from sympy_extras.functions import cos, piecewise, sin
>>> from sympy_extras.series.fouriercoefficients import fourier_coefficients, fourier_sum_at
>>> x = Symbol('x')
>>> saw = fourier_coefficients(x, x, (-pi, pi))
>>> saw.a0, saw.an, saw.bn
(0, 0, -2*(-1)**n/n)
>>> saw.partial_sum(3)
2*sin(x) - sin(2*x) + 2*sin(3*x)/3
>>> square = fourier_coefficients(piecewise((-1, x < 0), (1, True)), x, (-pi, pi))
>>> square.bn, square.partial_sum(3)
((2 - 2*(-1)**n)/(pi*n), 4*sin(x)/pi + 4*sin(3*x)/(3*pi))
>>> parabola = fourier_coefficients(x**2, x, (-pi, pi))
>>> parabola.a0, parabola.an
(2*pi**2/3, 4*(-1)**n/n**2)
>>> fourier_coefficients(x*sin(x), x, (-pi, pi)).an
Piecewise((-1/2, Eq(n, 1)), (-2*(-1)**n/(n**2 - 1), True))
>>> fourier_sum_at(x, x, (-pi, pi), pi)
0

References
==========

.. [1] G. P. Tolstov, *Fourier Series*, Dover, 1976, Chapter 1 (the
       coefficients of piecewise smooth functions) and Chapter 3.
.. [2] A. Zygmund, *Trigonometric Series*, 3rd ed., Cambridge University
       Press, 2002, Chapter II (convergence at a point; Dirichlet and
       Jordan).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Final, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, BooleanTrue, and_, true
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import I, Integer, Number, Rational, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Ge, Gt, Le, Lt, Relational, eq
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import cos, sin
from sympy_extras.functions.elementary.exponential import Exp, exp
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.functions.elementary.trigonometric import Cos, Sin

__all__ = ['FourierCoefficients', 'fourier_coefficients', 'fourier_partial_sum', 'half_range_coefficients',
           'fourier_sum_at']

#: the ``assumptions`` of the functions: statements (``c < 2*pi``) which decide the order of the breakpoints
Assumptions = Optional[Sequence[Boolean]]


class FourierCoefficients:
    """The series ``a0/2 + sum(an*cos(n*omega*x) + bn*sin(n*omega*x))``:
    ``an`` and ``bn`` are expressions in the index ``n`` (a ``Piecewise``
    with the isolated values of ``n`` where the general formula fails)."""

    __slots__ = ('a0', 'an', 'bn', 'n', 'x', 'omega')

    def __init__(self, a0: Expr, an: Expr, bn: Expr, n: Symbol, x: Symbol, omega: Expr) -> None:
        self.a0: Final[Expr] = a0
        self.an: Final[Expr] = an
        self.bn: Final[Expr] = bn
        self.n: Final[Symbol] = n
        self.x: Final[Symbol] = x
        self.omega: Final[Expr] = omega

    def coefficients(self, k: int) -> tuple[Expr, Expr]:
        """``(a_k, b_k)`` for an integer ``k >= 1``."""
        if k < 1:
            raise ValueError('the index of a harmonic is at least one')
        return as_expr(self.an.subs(self.n, Integer(k))), as_expr(self.bn.subs(self.n, Integer(k)))

    def term(self, k: int) -> Expr:
        """The harmonic of order ``k`` (the constant ``a0/2`` for
        ``k = 0``)."""
        if k == 0:
            return self.a0/2
        a, b = self.coefficients(k)
        angle = k*self.omega*self.x
        return a*cos(angle) + b*sin(angle)

    def partial_sum(self, order: int) -> Expr:
        """The sum of the harmonics up to ``order``."""
        return add(*[self.term(k) for k in range(order + 1)])

    def __repr__(self) -> str:
        return 'FourierCoefficients(a0=%s, an=%s, bn=%s)' % (self.a0, self.an, self.bn)


# ---------------------------------------------------------------- deciding the order of the breakpoints

class _Decider:
    """The order of two expressions, from the assumptions on the symbols,
    then from the statements given."""

    __slots__ = ('assumptions',)

    def __init__(self, assumptions: Assumptions) -> None:
        self.assumptions: Final[list[Boolean]] = list(assumptions or [])

    def positive(self, e: Expr) -> Optional[bool]:
        """Whether ``e > 0`` (``None`` when not decided)."""
        if e.is_extended_positive is True:
            return True
        if e.is_extended_nonpositive is True:
            return False
        if not self.assumptions or not e.free_symbols:
            return None
        from sympy_extras.assumptions.ask import ask
        if ask(e > 0, self.assumptions) is True:
            return True
        if ask(e <= 0, self.assumptions) is True:
            return False
        return None

    def less(self, a: Expr, b: Expr) -> Optional[bool]:
        """Whether ``a < b``."""
        return self.positive(expand(b - a))

    def at_most(self, a: Expr, b: Expr) -> Optional[bool]:
        """Whether ``a <= b``."""
        decided = self.positive(expand(a - b))
        return None if decided is None else not decided

    def maximum(self, a: Expr, b: Expr) -> Expr:
        if self.at_most(a, b) is True:
            return b
        if self.at_most(b, a) is True:
            return a
        from sympy_extras.functions.elementary.miscellaneous import max_
        return max_(a, b)

    def minimum(self, a: Expr, b: Expr) -> Expr:
        if self.at_most(a, b) is True:
            return a
        if self.at_most(b, a) is True:
            return b
        from sympy_extras.functions.elementary.miscellaneous import min_
        return min_(a, b)

    def empty(self, a: Expr, b: Expr) -> bool:
        """Whether the interval ``(a, b)`` is proved empty."""
        return a == b or self.at_most(b, a) is True


# ---------------------------------------------------------------- the pieces

Piece = tuple[Expr, Expr, Expr]


def _bound(condition: Basic, x: Symbol) -> tuple[str, Expr]:
    """``('upper', c)`` for ``x < c`` or ``x <= c``, ``('lower', c)`` for
    ``x > c`` or ``x >= c`` (either side written first)."""
    if isinstance(condition, Relational) and isinstance(condition, (Lt, Le, Gt, Ge)):
        lhs, rhs = condition.args
        if isinstance(lhs, Expr) and isinstance(rhs, Expr):
            if lhs == x and not rhs.has(x):
                return ('upper' if isinstance(condition, (Lt, Le)) else 'lower'), rhs
            if rhs == x and not lhs.has(x):
                return ('lower' if isinstance(condition, (Lt, Le)) else 'upper'), lhs
    raise NotImplementedError('the condition %s: the pieces must be given by bounds x < c, x <= c, x > c or x >= c'
                              % (condition,))


def _split(f: Expr, x: Symbol, low: Expr, high: Expr, decide: _Decider) -> list[Piece]:
    """``(expression, from, to)`` on the consecutive pieces of the
    interval (``Min`` and ``Max`` of the breakpoints when their order is
    not decided)."""
    from sympy_extras.functions.elementary.piecewise import piecewise_fold
    folded = piecewise_fold(f) if f.has(Piecewise) else f
    if not isinstance(folded, Piecewise):
        if folded.has(Piecewise):
            raise NotImplementedError('a Piecewise inside %s' % (folded,))
        return [(folded, low, high)]
    pieces: list[Piece] = []
    left, right = low, high          # what the earlier conditions leave: an interval
    for pair in folded.args:
        expression, condition = pair.args[0], pair.args[1]
        if not isinstance(expression, Expr):
            raise TypeError('%s is not an expression' % (expression,))
        if decide.empty(left, right):
            break
        if isinstance(condition, BooleanTrue):
            pieces.append((expression, left, right))
            left = right
            break
        side, c = _bound(condition, x)
        if side == 'upper':
            cut = decide.maximum(left, decide.minimum(c, right))
            if not decide.empty(left, cut):
                pieces.append((expression, left, cut))
            left = cut
        else:
            cut = decide.minimum(right, decide.maximum(c, left))
            if not decide.empty(cut, right):
                pieces.append((expression, cut, right))
            right = cut
    if not decide.empty(left, right):
        raise ValueError('the function is not defined on (%s, %s)' % (left, right))
    for expression, _, _ in pieces:
        if expression.has(Piecewise):
            raise NotImplementedError('a Piecewise inside %s' % (expression,))
    return pieces


def _linear(u: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(s, t)`` with ``u = s*x + t``, or ``None``."""
    e = expand(u)
    s = expand(e.diff(x))
    if s.has(x):
        return None
    return s, expand(as_expr(e.subs(x, Integer(0))))


def _sign_nodes(e: Expr, x: Symbol) -> list[Expr]:
    from sympy_extras.functions.elementary.complexes import Abs, Sign
    from sympy_extras.functions.special.delta_functions import Heaviside
    return sorted((as_expr(node) for node in e.atoms(Abs, Sign, Heaviside) if node.has(x)), key=str)


def _zeros(u: Expr, x: Symbol, low: Expr, high: Expr, decide: _Decider) -> list[Expr]:
    """The zeros of ``u`` strictly inside ``(low, high)``, in increasing
    order, where ``u`` changes its sign: of a linear ``u`` (``Min`` and
    ``Max`` of the zero when its place is not decided), of the sine or
    cosine of a linear function with numbers."""
    from sympy_extras.functions.elementary.integers import ceiling, floor
    linear = _linear(u, x)
    if linear is not None:
        s, t = linear
        if decide.positive(s) is None and decide.positive(-s) is None:
            raise NotImplementedError('the sign of %s' % (s,))
        if s == 0:
            return []
        c = -t/s
        if decide.less(low, c) is True and decide.less(c, high) is True:
            return [c]
        if decide.at_most(c, low) is True or decide.at_most(high, c) is True:
            return []
        return [decide.minimum(decide.maximum(c, low), high)]
    if isinstance(u, (Sin, Cos)):
        inner = _linear(as_expr(u.args[0]), x)
        if inner is None:
            raise NotImplementedError('the zeros of %s' % (u,))
        s, t = inner
        if not all(v.is_number and v.is_real for v in (s, t, low, high)) or s == 0:
            raise NotImplementedError('the zeros of %s' % (u,))
        shift = Rational(1, 2) if isinstance(u, Cos) else Integer(0)
        # s x + t = (m + shift) pi
        ends = sorted([as_expr((s*low + t)/pi - shift), as_expr((s*high + t)/pi - shift)], key=lambda v: float(v.evalf()))
        first, last = as_expr(floor(ends[0])) + 1, as_expr(ceiling(ends[1])) - 1
        if not (isinstance(first, Integer) and isinstance(last, Integer)):
            raise NotImplementedError('the zeros of %s' % (u,))
        if last.p - first.p > 256:
            raise NotImplementedError('too many zeros of %s' % (u,))
        points = [as_expr(((m + shift)*pi - t)/s) for m in range(first.p, last.p + 1)]
        return sorted(points, key=lambda v: float(v.evalf()))
    raise NotImplementedError('the zeros of %s' % (u,))


def _signed(e: Expr, node: Expr, sign: int) -> Expr:
    """``e`` with ``node`` (``Abs(u)``, ``sign(u)``, ``Heaviside(u)``)
    written for ``u`` of the sign ``sign``."""
    from sympy_extras.functions.elementary.complexes import Abs, Sign
    u = as_expr(node.args[0])
    if isinstance(node, Abs):
        value: Expr = u if sign > 0 else -u
    elif isinstance(node, Sign):
        value = Integer(sign)
    else:
        value = Integer(1) if sign > 0 else Integer(0)
    return as_expr(e._xreplace_evaluated({node: value}))


def _signs(u: Expr, x: Symbol, points: list[Expr], decide: _Decider) -> list[int]:
    """The signs of ``u`` between the consecutive ``points`` (its zeros
    found by :func:`_zeros` between the ends)."""
    linear = _linear(u, x)
    if linear is not None:
        s, t = linear
        if s == 0:
            decided = decide.positive(t)
            if decided is None or (decided is False and decide.positive(-t) is not True):
                raise NotImplementedError('the sign of %s' % (t,))
            return [1 if decided else -1]
        up = 1 if decide.positive(s) is True else -1
        if len(points) == 3:
            return [-up, up]
        zero = -t/s
        if decide.at_most(zero, points[0]) is True:
            return [up]
        if decide.at_most(points[1], zero) is True:
            return [-up]
        raise NotImplementedError('the sign of %s on (%s, %s)' % (u, points[0], points[1]))
    signs: list[int] = []
    for a, b in zip(points, points[1:]):
        middle = as_expr(u.subs(x, (a + b)/2))
        value = float(middle.evalf(30))
        if value == 0:
            raise NotImplementedError('the sign of %s on (%s, %s)' % (u, a, b))
        signs.append(1 if value > 0 else -1)
    return signs


def _refined(pieces: list[Piece], x: Symbol, decide: _Decider) -> list[Piece]:
    """The pieces split at the zeros of the arguments of ``Abs``, ``sign``
    and ``Heaviside``, these written without them."""
    out: list[Piece] = []
    work = list(pieces)
    rounds = 0
    while work:
        rounds += 1
        if rounds > 4096:
            raise NotImplementedError('too many pieces')
        expression, a, b = work.pop(0)
        nodes = _sign_nodes(expression, x)
        if not nodes:
            out.append((expression, a, b))
            continue
        node = nodes[0]
        u = as_expr(node.args[0])
        points = [a] + _zeros(u, x, a, b, decide) + [b]
        signs = _signs(u, x, points, decide)
        parts: list[Piece] = []
        for left, right, sign in zip(points, points[1:], signs):
            if decide.empty(left, right):
                continue
            parts.append((_signed(expression, node, sign), left, right))
        work = parts + work
    return out


# ---------------------------------------------------------------- exponential-trigonometric polynomials

#: ``{(k, p, q): (alpha, beta)}``: the sum of ``x**k*exp(p*x)*(alpha*cos(q*x) + beta*sin(q*x))``
Terms = dict[tuple[int, Expr, Expr], tuple[Expr, Expr]]

_ZERO: Final[Integer] = Integer(0)
_ONE: Final[Integer] = Integer(1)


def _negative(q: Expr) -> bool:
    if isinstance(q, Number):
        return bool(q.is_negative)
    return q.could_extract_minus_sign()


def _put(terms: Terms, k: int, p: Expr, q: Expr, alpha: Expr, beta: Expr) -> None:
    p, q = expand(p), expand(q)
    if q == 0:
        beta = _ZERO
    elif _negative(q):
        q, beta = -q, -beta
    old = terms.get((k, p, q), (_ZERO, _ZERO))
    terms[(k, p, q)] = (old[0] + alpha, old[1] + beta)


def _times(t1: Terms, t2: Terms) -> Terms:
    out: Terms = {}
    for (k1, p1, q1), (a1, b1) in t1.items():
        for (k2, p2, q2), (a2, b2) in t2.items():
            k, p = k1 + k2, p1 + p2
            _put(out, k, p, q1 + q2, (a1*a2 - b1*b2)/2, (a1*b2 + b1*a2)/2)
            _put(out, k, p, q1 - q2, (a1*a2 + b1*b2)/2, (b1*a2 - a1*b2)/2)
    return out


def _real_imaginary(s: Expr) -> tuple[Expr, Expr]:
    """``(p, q)`` real with ``s = p + I*q``; ``NotImplementedError`` when
    the parts are not known."""
    if s.is_real is True:
        return s, _ZERO
    over = expand(s/I)
    if over.is_real is True:
        return _ZERO, over
    re_part, im_part = s.as_real_imag()
    from sympy_extras.functions.elementary.complexes import Im, Re
    if re_part.is_real is True and im_part.is_real is True and not (re_part.has(Re, Im) or im_part.has(Re, Im)):
        return expand(re_part), expand(im_part)
    raise NotImplementedError('the real and imaginary parts of %s' % (s,))


def _terms(e: Expr, x: Symbol) -> Terms:
    """``e`` as a sum of ``x**k*exp(p*x)*(alpha*cos(q*x) + beta*sin(q*x))``
    with ``p`` and ``q`` real; ``NotImplementedError`` for another
    function of ``x``."""
    if not e.has(x):
        return {(0, _ZERO, _ZERO): (e, _ZERO)}
    if e == x:
        return {(1, _ZERO, _ZERO): (_ONE, _ZERO)}
    if isinstance(e, Add):
        out: Terms = {}
        for arg in e.args:
            for (k, p, q), (alpha, beta) in _terms(as_expr(arg), x).items():
                _put(out, k, p, q, alpha, beta)
        return out
    if isinstance(e, Mul):
        product: Terms = {(0, _ZERO, _ZERO): (_ONE, _ZERO)}
        for arg in e.args:
            product = _times(product, _terms(as_expr(arg), x))
        return product
    if isinstance(e, Pow):
        exponent = e.exp
        if not isinstance(exponent, Integer) or exponent.p < 0 or exponent.p > 64:
            raise NotImplementedError('the power %s' % (e,))
        factor = _terms(as_expr(e.base), x)
        power: Terms = {(0, _ZERO, _ZERO): (_ONE, _ZERO)}
        for _ in range(exponent.p):
            power = _times(power, factor)
        return power
    if isinstance(e, Exp):
        linear = _linear(as_expr(e.args[0]), x)
        if linear is None:
            raise NotImplementedError('the exponential %s' % (e,))
        s, t = linear
        p, q = _real_imaginary(s)
        scale = exp(t)
        result: Terms = {}
        _put(result, 0, p, q, scale, I*scale)
        return result
    if isinstance(e, (Sin, Cos)):
        linear = _linear(as_expr(e.args[0]), x)
        if linear is None:
            raise NotImplementedError('the function %s' % (e,))
        s, t = linear
        if s.is_real is not True:
            return _terms(expand(as_expr(e.rewrite(Exp))), x)
        result = {}
        if isinstance(e, Sin):
            _put(result, 0, _ZERO, s, sin(t), cos(t))
        else:
            _put(result, 0, _ZERO, s, cos(t), -sin(t))
        return result
    if isinstance(e, (Sinh, Cosh)):
        return _terms(expand(as_expr(e.rewrite(Exp))), x)
    raise NotImplementedError('%s is not a sum of products of polynomials, exponentials, sines and cosines of %s'
                              % (e, x))


# ---------------------------------------------------------------- the integrals

class _Angle:
    """``cos`` and ``sin`` of ``m*theta`` for the index ``m`` (a symbol
    declared an integer, or a number): the multiples of ``pi`` in
    ``theta`` taken out, so that ``cos(n*pi) = (-1)**n`` and
    ``sin(n*(a + 2*pi)) = sin(n*a)``."""

    @staticmethod
    def values(m: Expr, theta: Expr) -> tuple[Expr, Expr]:
        angle = expand(theta)
        multiple: Expr = _ZERO
        rest: list[Expr] = []
        for term in Add.make_args(angle):
            if not isinstance(term, Expr):
                continue
            c = term.as_coefficient(pi)
            if c is not None and isinstance(c, Rational):
                multiple = multiple + c
            else:
                rest.append(term)
        r = add(*rest)
        c1, s1 = cos(expand(m*multiple*pi)), sin(expand(m*multiple*pi))
        c2, s2 = cos(expand(m*r)), sin(expand(m*r))
        return expand(c1*c2 - s1*s2), expand(s1*c2 + c1*s2)


class _Integrator:
    """The integrals of ``f*cos(nu*x)`` and ``f*sin(nu*x)`` over the
    pieces, ``nu = m*w`` for the index ``m``; the pairs ``(p, r)`` of the
    terms whose degeneracy (``p = r = 0``) is not decided are kept in
    ``undecided``."""

    def __init__(self, x: Symbol, m: Expr, w: Expr) -> None:
        self.x: Final[Symbol] = x
        self.m: Final[Expr] = m
        self.w: Final[Expr] = w
        self.undecided: Final[list[tuple[Expr, Expr]]] = []

    def _trig(self, q: Expr, s: int, t: Expr) -> tuple[Expr, Expr]:
        """``cos((q + s*nu)*t)``, ``sin((q + s*nu)*t)``."""
        cq, sq = cos(expand(q*t)), sin(expand(q*t))
        if s == 0:
            return cq, sq
        cn, sn = _Angle.values(self.m, self.w*t)
        return expand(cq*cn - s*sq*sn), expand(sq*cn + s*cq*sn)

    def _primitive(self, k: int, p: Expr, q: Expr, s: int, cosine: bool, t: Expr) -> Expr:
        """The antiderivative of ``x**k*exp(p*x)*cos(r*x)`` (``sin``),
        ``r = q + s*nu``, at ``x = t``."""
        r = expand(q + s*self.m*self.w)
        p_zero, r_zero = p.is_zero, r.is_zero
        if p_zero is True and r_zero is True:
            return t**(k + 1)/(k + 1) if cosine else _ZERO
        if p_zero is not False and r_zero is not False:
            self.undecided.append((p, r))
        c, sn = self._trig(q, s, t)
        D = p**2 + r**2
        A: Expr = _ONE
        B: Expr = _ZERO
        falling: Expr = _ONE
        total: list[Expr] = []
        for j in range(k + 1):
            A, B = expand(A*p + B*r), expand(B*p - A*r)
            coefficient = (-1)**j*falling*t**(k - j)/D**(j + 1)
            falling = falling*(k - j)
            total.append(coefficient*(A*c - B*sn if cosine else A*sn + B*c))
        return exp(expand(p*t))*add(*total)

    def _definite(self, k: int, p: Expr, q: Expr, s: int, cosine: bool, a: Expr, b: Expr) -> Expr:
        return self._primitive(k, p, q, s, cosine, b) - self._primitive(k, p, q, s, cosine, a)

    def integrals(self, pieces: list[tuple[Terms, Expr, Expr]], harmonic: bool) -> tuple[Expr, Expr]:
        """``(int f cos(nu x), int f sin(nu x))``; ``(int f, 0)`` without
        ``harmonic``."""
        cosine: list[Expr] = []
        sine: list[Expr] = []
        for terms, a, b in pieces:
            for (k, p, q), (alpha, beta) in terms.items():
                if not harmonic:
                    cosine.append(alpha*self._definite(k, p, q, 0, True, a, b))
                    if beta != 0:
                        cosine.append(beta*self._definite(k, p, q, 0, False, a, b))
                    continue
                for s in (1, -1):
                    ic = self._definite(k, p, q, s, True, a, b)
                    isn = self._definite(k, p, q, s, False, a, b)
                    cosine.append((alpha*ic + beta*isn)/2)
                    sine.append(s*(alpha*isn - beta*ic)/2)
        return add(*cosine), add(*sine)


# ---------------------------------------------------------------- the cases of the isolated values

def _consistent(symbol: Symbol, value: Expr) -> bool:
    """Whether ``value`` may be a value of ``symbol`` by its
    assumptions."""
    checks = (('is_integer', value.is_integer), ('is_positive', value.is_positive),
              ('is_nonnegative', value.is_nonnegative), ('is_negative', value.is_negative),
              ('is_nonpositive', value.is_nonpositive), ('is_real', value.is_real), ('is_nonzero', value.is_nonzero))
    for name, held in checks:
        declared = {'is_integer': symbol.is_integer, 'is_positive': symbol.is_positive,
                    'is_nonnegative': symbol.is_nonnegative, 'is_negative': symbol.is_negative,
                    'is_nonpositive': symbol.is_nonpositive, 'is_real': symbol.is_real,
                    'is_nonzero': symbol.is_nonzero}[name]
        if declared is True and held is False:
            return False
    return True


def _degenerate(p: Expr, r: Expr, n: Symbol, fixed: set[Symbol]) -> Optional[dict[Symbol, Expr]]:
    """A substitution of the symbols under which ``p = r = 0``: a
    parameter (other than the index ``n`` and the symbols already
    substituted) solved from a linear equation first, else ``n``;
    ``None`` when there is none."""
    found: dict[Symbol, Expr] = {}
    for e in (r, p):
        current = expand(as_expr(e.subs(found))) if found else e
        if current.is_zero is True:
            continue
        if current.is_zero is False:
            return None
        candidates = sorted((s for s in current.free_symbols if s not in fixed and s != n), key=str) + \
            ([n] if n in current.free_symbols and n not in fixed else [])
        solved = False
        for symbol in candidates:
            slope = expand(current.diff(symbol))
            if slope == 0 or slope.has(symbol) or slope.is_zero is not False:
                continue
            value = expand(symbol - current/slope)
            if value.has(symbol) or not _consistent(symbol, value):
                continue
            if symbol == n and not (value.is_integer is not False and value.is_positive is not False):
                continue
            found[symbol] = value
            solved = True
            break
        if not solved:
            return None
    return found or None


Compute = Callable[[dict[Symbol, Expr]], tuple[tuple[Expr, ...], list[tuple[Expr, Expr]]]]


def _with_cases(compute: Compute, n: Symbol, given: dict[Symbol, Expr], depth: int = 0) -> tuple[Expr, ...]:
    """The values of ``compute`` (a tuple of expressions) for the generic
    symbols, with a ``Piecewise`` case for every substitution which makes a
    term degenerate, the values at it computed by ``compute`` (and so with
    their own cases)."""
    values, undecided = compute(given)
    if depth > 6:
        if undecided:
            raise NotImplementedError('too many isolated values')
        return values
    fixed = set(given)
    cases: list[tuple[dict[Symbol, Expr], tuple[Expr, ...]]] = []
    for p, r in undecided:
        substitution = _degenerate(p, r, n, fixed)
        if substitution is None or any(substitution == seen for seen, _ in cases):
            continue
        cases.append((substitution, _with_cases(compute, n, {**given, **substitution}, depth + 1)))
    if not cases:
        return values
    out: list[Expr] = []
    for i, value in enumerate(values):
        pairs: list[tuple[Expr, Boolean]] = []
        for substitution, special in cases:
            condition = and_(*[eq(symbol, v) for symbol, v in sorted(substitution.items(), key=lambda kv: str(kv[0]))])
            pairs.append((special[i], condition))
        out.append(piecewise(*pairs, (value, true)))
    return tuple(out)


def _simplified(e: Expr) -> Expr:
    """The normal form of ``e``, branch by branch in a ``Piecewise``."""
    from sympy_extras.simplify.normalform import normal_form
    if isinstance(e, Piecewise):
        pairs: list[tuple[Expr, Boolean]] = []
        for pair in e.args:
            value, condition = pair.args
            if not isinstance(value, Expr) or not isinstance(condition, Boolean):
                raise TypeError('invalid Piecewise %s' % (e,))
            pairs.append((_simplified(value), condition))
        return piecewise(*pairs)
    if e.has(Piecewise):
        return e
    plain = _presented(normal_form(e))
    hyperbolic = _hyperbolic(e)
    if hyperbolic is None:
        return plain
    rewritten = _presented(normal_form(hyperbolic))
    return rewritten if len(str(rewritten)) < len(str(plain)) else plain


def _hyperbolic(e: Expr) -> Optional[Expr]:
    """``e`` with ``exp(u) = cosh(u) + sinh(u)`` when its exponentials come
    in pairs ``exp(u)``, ``exp(-u)`` (the ends of a symmetric interval:
    ``exp(pi) - exp(-pi)`` is ``2*sinh(pi)``), ``None`` otherwise."""
    from sympy_extras.core.numbers import E
    from sympy_extras.functions.elementary.hyperbolic import cosh, sinh
    powers: dict[Basic, Expr] = {node: as_expr(node.args[0]) for node in e.atoms(Exp) if isinstance(node, Exp)}
    if e.has(E):
        powers[E] = Integer(1)
    if not powers:
        return None
    exponents = {expand(u) for u in powers.values()}
    if any(expand(-u) not in exponents for u in exponents):
        return None
    rules: dict[Basic, Basic] = {node: cosh(u) + sinh(u) for node, u in powers.items()}
    return as_expr(e._xreplace_evaluated(rules))


def _presented(e: Expr) -> Expr:
    """The quotient of the normal form with the denominator in square-free
    factors (``(n**2 - 1)**2`` rather than ``n**4 - 2*n**2 + 1``)."""
    from sympy_extras.polys.polyerrors import PolynomialError
    from sympy_extras.polys.polytools import sqf
    numerator, denominator = e.as_numer_denom()
    try:
        bottom = sqf(denominator) if denominator.free_symbols else denominator
    except (PolynomialError, NotImplementedError, ValueError):
        bottom = denominator
    return numerator/bottom


# ---------------------------------------------------------------- the coefficients

def _prepared(f: Expr, x: Symbol, low: Expr, high: Expr, decide: _Decider) -> list[Piece]:
    return _refined(_split(f, x, low, high, decide), x, decide)


def _check_index(n: Optional[Symbol]) -> Symbol:
    index = Symbol('n', integer=True, positive=True) if n is None else n
    if index.is_integer is not True or index.is_positive is not True:
        raise ValueError('the index must be a symbol declared a positive integer')
    return index


def _coefficients(pieces: list[Piece], x: Symbol, index: Symbol, w: Expr, scale: Expr
                  ) -> tuple[Expr, Expr, Expr]:
    """``scale`` times the integrals of ``f``, ``f*cos(n*w*x)`` and
    ``f*sin(n*w*x)`` over the pieces, with the cases."""

    def substituted(given: dict[Symbol, Expr]) -> list[tuple[Terms, Expr, Expr]]:
        out: list[tuple[Terms, Expr, Expr]] = []
        for expression, a, b in pieces:
            if given:
                expression = as_expr(expression.subs(given))
                a, b = as_expr(a.subs(given)), as_expr(b.subs(given))
            out.append((_terms(expression, x), a, b))
        return out

    def mean(given: dict[Symbol, Expr]) -> tuple[tuple[Expr, ...], list[tuple[Expr, Expr]]]:
        integrator = _Integrator(x, _ZERO, as_expr(w.subs(given)) if given else w)
        total, _ = integrator.integrals(substituted(given), False)
        return (total*(as_expr(scale.subs(given)) if given else scale),), integrator.undecided

    def harmonics(given: dict[Symbol, Expr]) -> tuple[tuple[Expr, ...], list[tuple[Expr, Expr]]]:
        m = as_expr(index.subs(given)) if given else index
        integrator = _Integrator(x, m, as_expr(w.subs(given)) if given else w)
        c, s = integrator.integrals(substituted(given), True)
        factor = as_expr(scale.subs(given)) if given else scale
        return (c*factor, s*factor), integrator.undecided

    (a0,) = _with_cases(mean, index, {})
    an, bn = _with_cases(harmonics, index, {})
    return _simplified(a0), _simplified(an), _simplified(bn)


def fourier_coefficients(f: ExprLike, x: Symbol, interval: tuple[ExprLike, ExprLike], n: Optional[Symbol] = None,
                         assumptions: Assumptions = None) -> FourierCoefficients:
    """The Fourier coefficients on ``interval = (a, b)`` (the period is
    ``b - a``) of a sum of products of polynomials, exponentials, sines,
    cosines, hyperbolic sines and cosines of linear functions of ``x``, or
    of a ``Piecewise`` of such functions whose conditions are bounds
    ``x < c``, ``x <= c``, ``x > c``, ``x >= c`` (``Abs``, ``sign`` and
    ``Heaviside`` of linear functions, and of sines and cosines of linear
    functions with numbers, are split at their zeros). ``n`` is the index
    of the formulas (a positive integer symbol named ``n`` by default);
    ``an`` and ``bn`` are ``Piecewise`` with the isolated values of ``n``
    (or of the parameters) at which the general formula fails, these
    values computed at the point. ``assumptions`` (statements such as ``c <
    2*pi``) decide the order of breakpoints with parameters; when it is not
    decided, the pieces end at ``Min`` and ``Max`` of them.
    ``NotImplementedError`` for another function.

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.functions import cos, exp, piecewise
    >>> from sympy_extras.series.fouriercoefficients import fourier_coefficients
    >>> x = Symbol('x')
    >>> triangle = fourier_coefficients(piecewise((x, x < 1), (2 - x, True)), x, (0, 2))
    >>> triangle.a0, triangle.an, triangle.bn
    (1, (2*(-1)**n - 2)/(pi**2*n**2), 0)
    >>> a = Symbol('a', positive=True)
    >>> fourier_coefficients(cos(a*x), x, (-pi, pi)).an
    Piecewise((1, Eq(a, n)), (2*(-1)**n*a*sin(pi*a)/(pi*a**2 - pi*n**2), True))
    >>> c = Symbol('c', positive=True)
    >>> step = fourier_coefficients(piecewise((1, x < c), (0, True)), x, (0, 2*pi), assumptions=[c < 2*pi])
    >>> step.a0, step.bn
    (c/pi, (1 - cos(c*n))/(pi*n))
    """
    expression = to_expr(f)
    low, high = to_expr(interval[0]), to_expr(interval[1])
    period = high - low
    decide = _Decider(assumptions)
    if decide.positive(period) is not True:
        raise ValueError('the interval (%s, %s) is not increasing' % (low, high))
    index = _check_index(n)
    omega = 2*pi/period
    pieces = _prepared(expression, x, low, high, decide)
    a0, an, bn = _coefficients(pieces, x, index, omega, 2/period)
    return FourierCoefficients(a0, an, bn, index, x, omega)


def half_range_coefficients(f: ExprLike, x: Symbol, interval: tuple[ExprLike, ExprLike], kind: str = 'sine',
                            n: Optional[Symbol] = None, assumptions: Assumptions = None) -> FourierCoefficients:
    """The half-range Fourier series of ``f`` on ``(0, L)``: the sine
    series (``kind='sine'``, the series of the odd extension of ``f`` to
    ``(-L, L)``, ``b_n = 2/L int_0^L f(x) sin(n pi x/L) dx``) or the cosine
    series (``kind='cosine'``, of the even extension, ``a_n = 2/L int_0^L
    f(x) cos(n pi x/L) dx``); the functions are those of
    :func:`fourier_coefficients`.

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.series.fouriercoefficients import half_range_coefficients
    >>> x = Symbol('x')
    >>> half_range_coefficients(x, x, (0, pi)).bn
    -2*(-1)**n/n
    >>> cosine = half_range_coefficients(x, x, (0, pi), 'cosine')
    >>> cosine.a0, cosine.an
    (pi, (2*(-1)**n - 2)/(pi*n**2))
    """
    if kind not in ('sine', 'cosine'):
        raise ValueError("the kind of a half-range series is 'sine' or 'cosine', not %r" % (kind,))
    expression = to_expr(f)
    low, length = to_expr(interval[0]), to_expr(interval[1])
    if low != 0:
        raise ValueError('a half-range series is on an interval (0, L)')
    decide = _Decider(assumptions)
    if decide.positive(length) is not True:
        raise ValueError('the interval (0, %s) is not increasing' % (length,))
    index = _check_index(n)
    omega = pi/length
    pieces = _prepared(expression, x, low, length, decide)
    a0, an, bn = _coefficients(pieces, x, index, omega, 2/length)
    if kind == 'sine':
        return FourierCoefficients(_ZERO, _ZERO, bn, index, x, omega)
    return FourierCoefficients(a0, an, _ZERO, index, x, omega)


def fourier_partial_sum(f: ExprLike, x: Symbol, interval: tuple[ExprLike, ExprLike], order: int) -> Expr:
    """The partial sum up to the harmonic ``order`` of the Fourier
    series of ``f`` on ``interval`` (see :func:`fourier_coefficients`).

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.series.fouriercoefficients import fourier_partial_sum
    >>> x = Symbol('x')
    >>> fourier_partial_sum(x**2, x, (-pi, pi), 2)
    -4*cos(x) + cos(2*x) + pi**2/3
    """
    return fourier_coefficients(f, x, interval).partial_sum(order)


def _one_sided(e: Expr, x: Symbol, point: Expr, direction: str) -> Expr:
    from sympy_extras.core.limits import limit
    value = as_expr(e.subs(x, point))
    if value.is_finite is True and not value.has(Piecewise):
        return value
    return limit(e, x, point, direction)


def fourier_sum_at(f: ExprLike, x: Symbol, interval: tuple[ExprLike, ExprLike], point: ExprLike,
                   assumptions: Assumptions = None) -> Expr:
    """The sum at ``point`` of the Fourier series of ``f`` on ``interval =
    (a, b)``: the mean of the one-sided limits at ``point`` of the periodic
    extension of ``f`` (Dirichlet's theorem, for ``f`` piecewise smooth),
    which is ``f(point)`` where the extension is continuous and ``(f(a+) +
    f(b-))/2`` at the ends of the interval. A number ``point`` outside the
    interval is moved into it by the period.

    >>> from sympy_extras.core import Symbol, pi
    >>> from sympy_extras.functions import piecewise
    >>> from sympy_extras.series.fouriercoefficients import fourier_sum_at
    >>> x = Symbol('x')
    >>> square = piecewise((-1, x < 0), (1, True))
    >>> fourier_sum_at(square, x, (-pi, pi), 0), fourier_sum_at(square, x, (-pi, pi), pi/2)
    (0, 1)
    >>> fourier_sum_at(x**2 + x, x, (-pi, pi), 3*pi)
    pi**2
    """
    from sympy_extras.functions.elementary.integers import floor
    expression = to_expr(f)
    low, high = to_expr(interval[0]), to_expr(interval[1])
    period = high - low
    decide = _Decider(assumptions)
    if decide.positive(period) is not True:
        raise ValueError('the interval (%s, %s) is not increasing' % (low, high))
    t = to_expr(point)
    if t.is_number and low.is_number and high.is_number:
        turns = as_expr(floor((t - low)/period))
        if not isinstance(turns, Integer):
            raise NotImplementedError('the place of %s in the period' % (t,))
        t = expand(t - turns*period)
    pieces = _prepared(expression, x, low, high, decide)

    def side(target: Expr, left: bool) -> Expr:
        for e, a, b in pieces:
            if left and decide.less(a, target) is True and decide.at_most(target, b) is True:
                return _one_sided(e, x, target, '-')
            if not left and decide.at_most(a, target) is True and decide.less(target, b) is True:
                return _one_sided(e, x, target, '+')
        raise NotImplementedError('the piece of the function at %s' % (target,))

    if t == low or t == high or expand(t - low) == 0 or expand(t - high) == 0:
        return _simplified((side(low, False) + side(high, True))/2)
    if decide.less(low, t) is not True or decide.less(t, high) is not True:
        raise NotImplementedError('the place of %s in the interval (%s, %s)' % (t, low, high))
    return _simplified((side(t, True) + side(t, False))/2)
