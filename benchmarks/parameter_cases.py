"""Definite integrals with one real parameter against mpmath's quadrature,
at values of the parameter in every case.

Usage::

    python benchmarks/parameter_cases.py [--limit N] [--chunk K N] [--seed N] [--verbose]

A seeded family of 102 kernels is built from a polynomial in the variable
``t`` and the real parameter ``a`` (``t**2 - a``, ``a*t - 1``, ``t**3 -
a``, ``t**2 - a*t + 1``, ...) and a shape (``1/P``, ``t/P``, ``1/P**2``,
``1/sqrt(P)``, ``log(P)``, ...) over ``(0, 1)``, ``(0, 2)``, ``(1, oo)``
and ``(0, oo)``; the first thirteen are the integrals of sympy-extras#53.
``definite_integral`` is run on each with a real ``a``, and the result is
evaluated at twenty values of the parameter on both sides of every
boundary of its cases. At each value the integral is classified
independently of the package, with mpmath alone: divergent when the
integrand grows like a pole at a real zero of the polynomial in the
closed range, or decays no faster than ``1/t`` at an infinite end;
otherwise its value is the quadrature cut at those zeros, trusted when
two subdivisions agree. A value of the package is

- ``ok`` when it agrees with the quadrature, ``WRONG-value`` when it does
  not, ``WRONG-finite-where-divergent`` when the integral diverges;
- ``missing`` when the integral converges and the package leaves it
  unevaluated, ``div-ok`` when it diverges and the package gives no
  finite value (the unevaluated integral or an infinity);
- ``unchecked`` when the quadrature is not trusted.

The exit status is 1 when a value is wrong.
"""
from __future__ import annotations

import argparse
import pathlib
import random
import sys
import time
from typing import Callable, Optional

import mpmath

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from sympy_extras.core import Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Piecewise, log
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import Integral

t = Symbol('t')
a = Symbol('a', real=True)

#: a polynomial in the variable and the parameter, numerically
Polynomial = Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpf]
#: a shape on the value of the polynomial and the variable, numerically
Shape = Callable[[mpmath.mpc, mpmath.mpf], mpmath.mpc]

POLYNOMIALS: dict[str, tuple[Expr, Polynomial]] = {
    'q-': (t**2 - a, lambda u, c: u * u - c), 'q+': (t**2 + a, lambda u, c: u * u + c),
    'lin': (a * t - 1, lambda u, c: c * u - 1), 'cub': (t**3 - a, lambda u, c: u**3 - c),
    'qua': (t**4 - a, lambda u, c: u**4 - c), 'ql': (t**2 - a * t + 1, lambda u, c: u * u - c * u + 1),
    'sh': (t - a, lambda u, c: u - c), 'sq': (t**2 - a**2, lambda u, c: u * u - c * c),
    'lc': (a * t**2 + 1, lambda u, c: c * u * u + 1), 'mix': (t**2 + a * t + a, lambda u, c: u * u + c * u + c),
    'q2': (2 * t**2 - a, lambda u, c: 2 * u * u - c), 'l3': (t + 3 * a, lambda u, c: u + 3 * c),
}

SHAPES: dict[str, tuple[Callable[[Expr], Expr], Shape]] = {
    'inv': (lambda p: 1 / p, lambda p, u: 1 / p), 'tinv': (lambda p: t / p, lambda p, u: u / p),
    'inv2': (lambda p: 1 / p**2, lambda p, u: 1 / p**2),
    'isqrt': (lambda p: 1 / sqrt(p), lambda p, u: 1 / mpmath.sqrt(p)),
    'log': (lambda p: log(p), lambda p, u: mpmath.log(p)),
    'invs': (lambda p: 1 / (p * (t + 1)), lambda p, u: 1 / (p * (u + 1))),
    'logd': (lambda p: log(p) / (t + 1)**2, lambda p, u: mpmath.log(p) / (u + 1)**2),
    'sqrt': (lambda p: sqrt(p) / (t + 2)**3, lambda p, u: mpmath.sqrt(p) / (u + 2)**3),
}

#: the ranges: the lower end and the upper one (``None`` for infinity)
RANGES: dict[str, tuple[int, Optional[int]]] = {'01': (0, 1), '02': (0, 2), '1oo': (1, None), '0oo': (0, None)}

#: the integrals of sympy-extras#53, always in the family
ISSUE_53: list[tuple[str, str, str]] = [
    ('q-', 'inv', '01'), ('q-', 'inv', '02'), ('q-', 'inv', '1oo'), ('q-', 'tinv', '01'), ('q-', 'inv2', '01'),
    ('q-', 'isqrt', '01'), ('q-', 'log', '01'), ('lin', 'inv', '01'), ('q+', 'inv', '01'), ('cub', 'inv', '01'),
    ('qua', 'inv', '01'), ('q-', 'log', '02'), ('ql', 'inv', '01')]

#: the values of the parameter: both sides of -2, -1, -1/2, 0, 1, 2, 4
VALUES: list[Rational] = [Rational(p, q) for p, q in (
    (-20, 1), (-5, 1), (-3, 1), (-2, 1), (-3, 2), (-1, 1), (-1, 2), (-1, 4), (0, 1), (1, 4), (1, 2), (9, 10), (1, 1),
    (11, 10), (3, 2), (2, 1), (3, 1), (4, 1), (5, 1), (17, 1))]

SIZE = 102


def family(seed: int) -> list[tuple[str, str, str]]:
    """The integrals of the issue, then others drawn with the seed."""
    rng = random.Random(seed)
    every = [(p, w, r) for p in POLYNOMIALS for w in SHAPES for r in RANGES]
    chosen = list(ISSUE_53)
    for item in rng.sample(every, len(every)):
        if len(chosen) >= SIZE:
            break
        if item not in chosen:
            chosen.append(item)
    return chosen


def _persists(sizes: list[mpmath.mpf]) -> bool:
    return bool(sizes[0] > 0 and sizes[1] >= 0.9 * sizes[0] and sizes[2] >= 0.9 * sizes[1])


def expected(polynomial: Polynomial, shape: Shape, lower: int, upper: Optional[int],
             value: Rational) -> tuple[str, Optional[complex]]:
    """``('div', None)`` when the integral diverges at this value of the
    parameter, ``('conv', number)`` with its quadrature when it
    converges, ``('unknown', None)`` when the quadrature is not trusted;
    by mpmath alone."""
    c = mpmath.mpf(int(value.p)) / int(value.q)

    def g(u: mpmath.mpf) -> mpmath.mpc:
        return shape(polynomial(mpmath.mpf(u), c), mpmath.mpf(u))

    tiny = mpmath.mpf(10)**(-12)
    with mpmath.workdps(30):
        # the coefficients of the polynomial (of degree 4 at most) from its values
        xs = [mpmath.mpf(k) for k in range(5)]
        coefficients = list(mpmath.lu_solve(mpmath.matrix([[x**(4 - j) for j in range(5)] for x in xs]),
                                            mpmath.matrix([polynomial(x, c) for x in xs])))
        coefficients = [z if abs(z) > mpmath.mpf(10)**(-20) else mpmath.mpf(0) for z in coefficients]
        while coefficients and coefficients[0] == 0:
            coefficients = coefficients[1:]
        if not coefficients:
            return 'unknown', None
        roots = mpmath.polyroots(coefficients, maxsteps=200, extraprec=200) if len(coefficients) > 1 else []
        top = mpmath.inf if upper is None else mpmath.mpf(upper)
        real = [mpmath.re(r) for r in roots if abs(mpmath.im(r)) < tiny]
        inside = sorted(r for r in real if lower - tiny <= r <= top + tiny)
        for r in inside:
            for step in (1, -1):
                if (step > 0 and r >= top - tiny) or (step < 0 and r <= lower + tiny):
                    continue
                try:
                    sizes = [abs(g(r + step * mpmath.mpf(10)**(-k))) * mpmath.mpf(10)**(-k) for k in (4, 6, 8)]
                except ZeroDivisionError:
                    return 'div', None
                if _persists(sizes):
                    return 'div', None
        if upper is None and _persists([abs(g(mpmath.mpf(10)**k)) * mpmath.mpf(10)**k for k in (4, 6, 8)]):
            return 'div', None
        tail = [mpmath.mpf(lower + 1), mpmath.mpf(lower + 10), mpmath.mpf(lower + 100), mpmath.inf] \
            if upper is None else [mpmath.mpf(upper)]
        nodes = sorted(set([mpmath.mpf(lower)] + [r for r in inside if lower < r < top] + tail))
    with mpmath.workdps(25):
        finer: list[mpmath.mpf] = []
        for x, y in zip(nodes[:-1], nodes[1:]):
            finer.append(x)
            if mpmath.isfinite(y):
                finer.append((x + y) / 2)
        finer.append(nodes[-1])
        try:
            first = mpmath.quad(g, nodes, maxdegree=10)
            second = mpmath.quad(g, finer, maxdegree=10)
        except (ZeroDivisionError, ValueError, OverflowError, mpmath.libmp.NoConvergence):
            return 'unknown', None
        if not mpmath.isfinite(first) or abs(first - second) > 1e-7 * (1 + abs(first)):
            return 'unknown', None
        return 'conv', complex(first)


def value_at(result: Expr, point: Rational) -> tuple[str, Optional[complex]]:
    """What the result gives at the value of the parameter: ``'value'``
    with the number, ``'uneval'``, ``'inf'`` or ``'nan'``."""
    branch = result
    if isinstance(result, Piecewise):
        for pair in result.args:
            if pair.cond.subs(a, point) == True:  # noqa: E712
                branch = pair.expr
                break
    try:
        at = branch.subs(a, point)
    except (ZeroDivisionError, ValueError, TypeError, RecursionError):
        return 'nan', None
    if at.has(Integral):
        return 'uneval', None
    if at.has(oo, -oo):
        return 'inf', None
    number = numeric_value(at, 80) if at.is_number else None
    if number is None or not mpmath.isfinite(number):
        return 'nan', None
    return 'value', complex(number)


def verdict(kind: str, reference: Optional[complex], got: str, number: Optional[complex]) -> str:
    if got == 'value' and number is not None:
        if kind == 'div':
            return 'WRONG-finite-where-divergent'
        if kind == 'conv' and reference is not None:
            return 'ok' if abs(number - reference) <= 1e-6 * (1 + abs(reference)) else 'WRONG-value'
        return 'unchecked'
    if kind == 'div':
        return 'div-ok'
    if kind == 'conv':
        return 'WRONG-infinite-where-convergent' if got == 'inf' else ('WRONG-nan' if got == 'nan' else 'missing')
    return 'unchecked'


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=SIZE, help='the first integrals of the family only')
    parser.add_argument('--chunk', type=int, nargs=2, default=[0, 1], metavar=('K', 'N'),
                        help='the integrals whose index is K modulo N')
    parser.add_argument('--seed', type=int, default=53)
    parser.add_argument('--verbose', action='store_true', help='print the result of every integral')
    args = parser.parse_args(argv)
    totals: dict[str, int] = {}
    complete = 0
    wrong: list[str] = []
    started = time.time()
    done = 0
    for index, (pname, sname, rname) in enumerate(family(args.seed)[:args.limit]):
        if index % args.chunk[1] != args.chunk[0]:
            continue
        f = SHAPES[sname][0](POLYNOMIALS[pname][0])
        lower, upper = RANGES[rname]
        before = time.time()
        result = definite_integral(f, (t, Integer(lower), oo if upper is None else Integer(upper)))
        elapsed = time.time() - before
        counts: dict[str, int] = {}
        for point in VALUES:
            kind, reference = expected(POLYNOMIALS[pname][1], SHAPES[sname][1], lower, upper, point)
            got, number = value_at(result, point)
            outcome = verdict(kind, reference, got, number)
            counts[outcome] = counts.get(outcome, 0) + 1
            totals[outcome] = totals.get(outcome, 0) + 1
            if outcome.startswith('WRONG'):
                wrong.append('%s/%s/%s at a = %s: %s (%s for %s)'
                             % (pname, sname, rname, point, outcome, number, reference))
        done += 1
        if not any(key == 'missing' or key.startswith('WRONG') for key in counts):
            complete += 1
        line = '%3d %-14s %6.1fs %s' % (index, '%s/%s/%s' % (pname, sname, rname), elapsed,
                                         ' '.join('%s=%d' % item for item in sorted(counts.items())))
        print(line + ('  ' + str(result) if args.verbose else ''), flush=True)
    print('%d integrals in %.0f s: %d complete and right at every value' % (done, time.time() - started, complete))
    print(' '.join('%s=%d' % item for item in sorted(totals.items())))
    for line in wrong:
        print(line)
    return 1 if wrong else 0


if __name__ == '__main__':
    raise SystemExit(main())
