"""Numerical values of the Meijer G-function by its Mellin–Barnes
integral, where mpmath's series do not give one: on the circle ``|z| = 1``
of a function with ``p = q`` (the singular point ``(-1)**(p - m - n)``
included, where the series diverge or converge too slowly), and for the
generalised hypergeometric functions there through their G-function.

The integral ([DLMF]_ 16.17.1)

``G(z) = 1/(2*pi*I)*Integral(Phi(s)*z**s, (s, L))``

converges along a vertical line ``re(s) = c`` when ``|arg(z)| < delta*pi``,
``delta = m + n - (p + q)/2`` (the integrand decreases there as
``exp(-(delta*pi - |arg(z)|)*|im(s)|)``, [DLMF]_ 5.11.9), and on the edge
``|arg(z)| = delta*pi`` when the power ``|im(s)|**(re(nu) + (c + 1/2)*(p -
q))`` of the integrand, ``nu = sum(b) - sum(a)``, is integrable. ``L``
separates the poles ``b_j + k`` (``j <= m``), on its right, from the poles
``a_j - 1 - k`` (``j <= n``), on its left; where no vertical line does, or
where another line converges better, the line is taken with the residues
of the poles on its wrong side, each the integral on a small circle around
it (so that poles of any order are taken alike):

``G(z) = (1/(2*pi))*Integral(Phi(c + I*t)*z**(c + I*t), (t, -oo, oo)) - sum(Res, right poles left of the line) + sum(Res, left poles right of it)``.

The argument is given by its modulus and its argument on the Riemann
surface of the logarithm (``z**s = exp(s*(log|z| + I*arg))``), so that the
other sheets of a polar argument are evaluated alike. The quadrature is
mpmath's (tanh-sinh), and a value is returned only when its error
estimate is small against the value.

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 5.11.9, 16.17.1,
   16.18.1.
.. [Luke] Y. L. Luke, The Special Functions and Their Approximations,
   vol. 1, Academic Press, 1969, 5.2.
"""

from __future__ import annotations

from typing import Final, Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_precision

#: the most residues taken on the wrong side of the line
_MOST_RESIDUES: Final[int] = 64


def _gamma(c: mpmath.mpc) -> mpmath.mpc:
    return mpmath.mpc(mpmath.gamma(c))


def _integrand(an: Sequence[mpmath.mpc], aother: Sequence[mpmath.mpc], bm: Sequence[mpmath.mpc],
               bother: Sequence[mpmath.mpc], log_z: mpmath.mpc, s: mpmath.mpc) -> mpmath.mpc:
    """``Phi(s)*z**s``."""
    value = mpmath.exp(s*log_z)
    for b in bm:
        value *= mpmath.gamma(b - s)
    for a in an:
        value *= mpmath.gamma(1 - a + s)
    for b in bother:
        value *= mpmath.rgamma(1 - b + s)
    for a in aother:
        value *= mpmath.rgamma(a - s)
    return mpmath.mpc(value)


def _poles(starts: Sequence[mpmath.mpc], sign: int, below: mpmath.mpf, above: mpmath.mpf) -> list[mpmath.mpc]:
    """The points ``start + sign*k`` (``k >= 0``) with a real part in
    ``(below, above)``."""
    points: list[mpmath.mpc] = []
    for start in starts:
        k = 0
        while k <= _MOST_RESIDUES:
            point = start + sign*k
            if (sign > 0 and point.real >= above) or (sign < 0 and point.real <= below):
                break
            if below < point.real < above:
                points.append(mpmath.mpc(point))
            k += 1
    return points


def _distinct(points: Sequence[mpmath.mpc], tolerance: mpmath.mpf) -> list[mpmath.mpc]:
    found: list[mpmath.mpc] = []
    for point in points:
        if all(abs(point - other) > tolerance for other in found):
            found.append(point)
    return found


def _residue(an: Sequence[mpmath.mpc], aother: Sequence[mpmath.mpc], bm: Sequence[mpmath.mpc],
             bother: Sequence[mpmath.mpc], log_z: mpmath.mpc, point: mpmath.mpc,
             radius: mpmath.mpf) -> tuple[mpmath.mpc, mpmath.mpf]:
    """The residue of the integrand at ``point`` and its error: the
    integral on the circle of ``radius`` around it (the trapezoidal rule of
    mpmath's ``quad`` converges fast on a periodic analytic integrand)."""
    def on_circle(phi: mpmath.mpf) -> mpmath.mpc:
        w = radius*mpmath.expj(phi)
        return mpmath.mpc(_integrand(an, aother, bm, bother, log_z, point + w)*w)
    value, error = mpmath.quad(on_circle, [0, mpmath.pi/2, mpmath.pi, 3*mpmath.pi/2, 2*mpmath.pi], error=True)
    return mpmath.mpc(value/(2*mpmath.pi)), mpmath.mpf(error/(2*mpmath.pi))


def integral_first(p: int, q: int, mn: int, modulus: mpmath.mpf, angle: mpmath.mpf) -> bool:
    """Whether the integral is tried before mpmath's series: near the
    circle ``|z| = 1`` of a function with ``p = q`` and ``delta > 0`` (``mn
    = m + n``) inside the sector of the integral, where the series are
    those of ``pF(p-1)`` on or near their circle of convergence (mpmath
    has ``nan`` for ``meijerg([[1/3, 1/5], []], [[1/7, 2/7], []], 1)``, and
    took 25 s at ``z = 101/100`` for a function with ``p = q = 6``)."""
    if p != q or 2*mn <= p + q:
        return False
    delta = mpmath.mpf(2*mn - p - q)/2
    return abs(modulus - 1) < mpmath.mpf(1)/8 and abs(angle) < delta*mpmath.pi - mpmath.mpf(1)/4


def mellin_barnes_value(an: Sequence[mpmath.mpc], aother: Sequence[mpmath.mpc], bm: Sequence[mpmath.mpc],
                        bother: Sequence[mpmath.mpc], modulus: mpmath.mpf, angle: mpmath.mpf,
                        prec: int) -> Optional[mpmath.mpc]:
    """The value of ``G^{m,n}_{p,q}`` at the point of the modulus ``modulus``
    and the argument ``angle`` (on the Riemann surface of the logarithm)
    by its Mellin–Barnes integral, at the precision ``prec`` (bits);
    ``None`` where the integral does not converge or the error estimate
    is not small.

    >>> import mpmath
    >>> from sympy_extras.functions.special._meijerg_numeric import mellin_barnes_value
    >>> v = mellin_barnes_value([], [], [mpmath.mpc(0)], [], mpmath.mpf(1), mpmath.mpf(0), 53)
    >>> abs(v - mpmath.exp(-1)) < 1e-12
    True
    """
    if modulus == 0:
        return None
    m, n = len(bm), len(an)
    p, q = n + len(aother), m + len(bother)
    if m + n == 0:
        return None
    with working_precision(prec + 30):
        an_ = [mpmath.mpc(a) for a in an]
        aother_ = [mpmath.mpc(a) for a in aother]
        bm_ = [mpmath.mpc(b) for b in bm]
        bother_ = [mpmath.mpc(b) for b in bother]
        delta = mpmath.mpf(2*(m + n) - p - q)/2
        excess = delta*mpmath.pi - abs(angle)
        nu = mpmath.re(sum(bm_ + bother_, mpmath.mpc(0)) - sum(an_ + aother_, mpmath.mpc(0)))
        tolerance = mpmath.ldexp(1, -prec//2)
        if excess < -tolerance:
            return None
        edge = abs(excess) <= tolerance
        if edge and p == q:
            # (on the edge the integrand decreases like a power of |t| only, and the quadrature of such a tail
            # is not reliable: G(r*exp(I*pi)) of meijerg(((2,), ()), ((1/2,), ()), z) had no value)
            return None
        lefts = [a - 1 for a in an_]
        rights = list(bm_)
        lo = max([a.real for a in lefts]) if lefts else None
        hi = min([b.real for b in rights]) if rights else None
        c: mpmath.mpf
        if lo is not None and hi is not None:
            c = (lo + hi)/2
        elif hi is not None:
            c = hi - mpmath.mpf(1)/2
        else:
            assert lo is not None
            c = lo + mpmath.mpf(1)/2
        if edge:
            # on the edge of the sector the power of |t| decides, re(nu) + (c + 1/2)*(p - q): the line is moved
            # until it is -4
            wanted = (-4 - nu)/(p - q) - mpmath.mpf(1)/2
            c = min(c, wanted) if p > q else max(c, wanted)
        # away from the real parts of the poles near the line (the integrand is large next to them)
        nearby = _poles(lefts, -1, c - 4, c + 4) + _poles(rights, 1, c - 4, c + 4)
        for _ in range(8):
            close = [point for point in nearby if abs(point.real - c) < mpmath.mpf(1)/8 and abs(point.imag) < 4]
            if not close:
                break
            c += mpmath.mpf(1)/4
        log_z = mpmath.log(modulus) + 1j*angle
        span = max([mpmath.mpf(2)] + [abs(point.imag) + 2 for point in nearby])

        def on_line(t: mpmath.mpf) -> mpmath.mpc:
            return _integrand(an_, aother_, bm_, bother_, log_z, mpmath.mpc(c, t))
        try:
            integral, error = mpmath.quad(on_line, [-mpmath.inf, -span, 0, span, mpmath.inf], error=True)
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
        value = mpmath.mpc(integral/(2*mpmath.pi))
        error = mpmath.mpf(error/(2*mpmath.pi))
        # the poles on the wrong side of the line
        wrong_right = _poles(rights, 1, mpmath.mpf(-mpmath.inf), c)
        wrong_left = _poles(lefts, -1, c, mpmath.mpf(mpmath.inf))
        if len(wrong_right) + len(wrong_left) > _MOST_RESIDUES:
            return None
        every = (_poles(rights, 1, mpmath.mpf(-mpmath.inf), c + 2) + _poles(lefts, -1, c - 2, mpmath.mpf(mpmath.inf)))
        for points, sign in ((wrong_right, -1), (wrong_left, 1)):
            for point in _distinct(points, tolerance):
                others = [abs(point - other) for other in every if abs(point - other) > tolerance]
                radius = min([mpmath.mpf(1)/4] + [d*2/5 for d in others])
                residue, residue_error = _residue(an_, aother_, bm_, bother_, log_z, point, radius)
                value += sign*residue
                error += residue_error
        scale = max(abs(value), mpmath.ldexp(1, -prec))
        if not mpmath.isfinite(value) or error > mpmath.ldexp(scale, 8 - prec):
            return None
        if angle == 0 and all(mpmath.im(c) == 0 for c in an_ + aother_ + bm_ + bother_):
            # real parameters and a positive argument: a real value (the imaginary part is the error)
            return mpmath.mpc(mpmath.re(value))
        return value


def hyper_by_mellin_barnes(ap: Sequence[mpmath.mpc], bq: Sequence[mpmath.mpc], z: mpmath.mpc,
                           prec: int) -> Optional[mpmath.mpc]:
    """``hyper(ap, bq, z)`` for ``p <= q + 1`` by the G-function ``prod(gamma(b))/
    prod(gamma(a))*G^{1,p}_{p,q+1}(-z | 1 - a; 0, 1 - b)`` ([DLMF]_ 16.18.1), on
    the principal branch (the argument of ``-z`` in ``(-pi, pi]``: on the
    cut beyond 1 the limit from below); ``None`` where the integral does
    not give a value (a parameter at a pole of the gamma functions
    among them).

    >>> import mpmath
    >>> from sympy_extras.functions.special._meijerg_numeric import hyper_by_mellin_barnes
    >>> v = hyper_by_mellin_barnes([mpmath.mpc(1), mpmath.mpc(1)], [mpmath.mpc(2)], mpmath.mpc(1j), 53)
    >>> abs(v - (-mpmath.log(1 - 1j)/1j)) < 1e-12
    True
    """
    if len(ap) > len(bq) + 1:
        return None
    with working_precision(prec + 30):
        try:
            constant = mpmath.fprod([mpmath.gamma(b) for b in bq])*mpmath.fprod([mpmath.rgamma(a) for a in ap])
        except (ValueError, ZeroDivisionError):
            return None
        if constant == 0 or not mpmath.isfinite(constant):
            return None
        w = -mpmath.mpc(z)
        angle = mpmath.arg(w)
        if mpmath.im(z) == 0 and mpmath.re(z) > 0:
            # (-z on the negative axis: the argument pi, the limit from below the cut of z)
            angle = +mpmath.pi
        value = mellin_barnes_value([1 - a for a in ap], [], [mpmath.mpc(0)], [1 - b for b in bq], abs(w), angle, prec)
        if value is None:
            return None
        return mpmath.mpc(constant*value)
