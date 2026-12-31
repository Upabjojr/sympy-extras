"""Regression tests for the bugs found by checking the items SS1-SS11 of
sympy/sympy#32176 (``solveset`` of one equation) against
:func:`sympy_extras.solvers.solveset.solveset` and
:func:`sympy_extras.solvers.transcendental.solve_transcendental`.

The expected sets are derived by hand in each test; the answers are also
checked by substitution."""
from __future__ import annotations

from sympy_extras.core import Eq, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.containers import Tuple
from sympy_extras.core.evalf import N
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.symbol import Dummy
from sympy_extras.functions import cos, cosh, cot, exp, sec, sin, sinh, tan
from sympy_extras.sets import Complexes, EmptySet, Integers, Reals
from sympy_extras.sets.fancysets import ImageSet, image_set
from sympy_extras.sets.sets import Complement, FiniteSet, Interval, Set, Union, finite_set
from sympy_extras.solvers.solveset import solveset
from sympy_extras.solvers.transcendental import _family_without, solve_transcendental

x = Symbol('x')
k = Dummy('k')


def _family(step: Expr, start: Expr) -> Set:
    return image_set(Tuple(k), step*k + start, Integers)


def _same_family(s: Set, step: Expr, start: Expr) -> bool:
    """Whether ``s`` is the image ``step*n + start`` of the integers
    (possibly with another start of the same class, or written as two
    images of twice the step)."""
    parts = s.sets if isinstance(s, Union) else (s,)
    starts: list[float] = []
    period = float(N(step, 20))
    for part in parts:
        assert isinstance(part, ImageSet) and part.base_sets == (Integers,), s
        image = part.image
        assert isinstance(image, Expr)
        [n] = part.variables
        a = float(N(as_expr(image._xreplace_evaluated({n: Integer(0)})), 20))
        b = float(N(as_expr(image._xreplace_evaluated({n: Integer(1)})), 20)) - a
        ratio = b/period
        assert abs(ratio - round(ratio)) < 1e-12 and round(ratio) != 0, s
        for j in range(abs(round(ratio))):
            starts.append((a + j*period) % period)
    target = float(N(start, 20)) % period
    return len(starts) >= 1 and all(abs(t - target) < 1e-9 or abs(abs(t - target) - period) < 1e-9 for t in starts)


def test_SS2_poles_cancelled_by_the_kernel_are_no_solutions() -> None:
    # sympy/sympy#32176 SS2: (1 - cos(x)**2)/sin(x) is sin(x) where it is defined, and undefined (0/0) exactly at
    # the zeros of sin(x): no solution; the kernel tan(x/2) cancelled the denominator and 2*k*pi came back
    for f in ((1 - cos(x)**2)/sin(x), (1 - sin(x)**2)/cos(x), (sec(x)**2 - 1)/tan(x), (1 - cos(2*x))/sin(x),
              sin(x)**3/(1 - cos(x)**2)):
        assert solveset(Eq(f, 0), x, Reals) == EmptySet, f
        assert solveset(Eq(f, 0), x, Complexes) == EmptySet, f
    assert solveset(Eq((1 - cos(x)**2)/sin(x), 0), x, Interval(-1, 1)) == EmptySet
    # the exponential kernel: (cosh(x)**2 - 1)/sinh(x) is 0/0 at 0, which was the solution {0}
    assert solveset(Eq((cosh(x)**2 - 1)/sinh(x), 0), x, Reals) == EmptySet
    # the zeros which are not poles stay: sin(2*x)**2/sin(x) at pi/2 + pi*k (the poles k*pi of k*pi/2 out)
    assert _same_family(solveset(Eq(sin(2*x)**2/sin(x), 0), x, Reals), pi, pi/2)
    assert _same_family(solveset(Eq(sin(x)**2/(1 - cos(x)), 0), x, Reals), 2*pi, pi)
    # the zeros at the poles of a function stay (1/zoo is 0, docs/conventions.md "Zeros at the poles of a
    # denominator"): 1/tan(x) and 1/(tan(x) + 1) vanish at pi/2 + k*pi; x*cot(x) and sin(x)/tan(x) are 0*zoo and
    # 0/0 at k*pi, and vanish at pi/2 + k*pi (the poles of tan were taken out first, which broke an initial
    # value problem with -C1/tan(C1*C2) = 0)
    for f in (1/tan(x), 1/(tan(x) + 1), x*cot(x), sin(x)/tan(x), cos(x)/tan(x)):
        assert _same_family(solveset(Eq(f, 0), x, Reals), pi, pi/2), f
    assert _same_family(solveset(Eq(cos(x)*tan(x), 0), x, Reals), pi, Integer(0))


def test_SS2_family_without_family() -> None:
    # 2*k*pi without the zeros k*pi of sin: nothing; k*pi/2 without them: the odd multiples of pi/2
    assert _family_without(ImageSet(Tuple(k), 2*pi*k, Integers), _family(pi, Integer(0))) == EmptySet
    found = _family_without(ImageSet(Tuple(k), pi*k/2, Integers), _family(pi, Integer(0)))
    assert found is not None and _same_family(found, pi, pi/2)
    # a point taken out of the family: its index out of the integers
    found = _family_without(ImageSet(Tuple(k), pi*k, Integers), finite_set(Integer(0)))
    assert found is not None
    assert isinstance(found, ImageSet) and isinstance(found.base_sets[0], Complement)
    # incommensurable steps: not decided here
    assert _family_without(ImageSet(Tuple(k), pi*k, Integers), _family(Integer(1), Integer(0))) is None
    # an offset which is no rational multiple of the step: 2*k*pi + 1 meets the poles m*pi only if 1/pi is an
    # integer, and 1/pi is certified away from the integers, so the family stays whole (it was given up, and
    # cos(x/2)*cos(x + pi/4)*cot(x/2) = 2 over the reals was left unsolved, the family 4*k*pi + 4*atan(w) of a root w
    # of degree 16 against the poles 2*m*pi of cot(x/2))
    found = _family_without(ImageSet(Tuple(k), 2*pi*k + 1, Integers), _family(pi, Integer(0)))
    assert found is not None and _same_family(found, 2*pi, Integer(1))


def test_SS3_arguments_which_are_not_real() -> None:
    # sympy/sympy#32176 SS3: cos(u) = cos(v) iff u = +-v + 2*n*pi, so x + I = +-I + 2*n*pi: the real solutions are
    # 2*n*pi; tan(x + I) = tan(1 + I) iff x = 1 + n*pi; cosh(x + I) = cosh(1 + I) and sinh(x + I) = sinh(1 + I)
    # only at x = 1. All were EmptySet: the functions were inverted as if x + I were real
    assert _same_family(solveset(Eq(cos(x + I) - cos(I), 0), x, Reals), 2*pi, Integer(0))
    assert _same_family(solveset(Eq(tan(x + I) - tan(1 + I), 0), x, Reals), pi, Integer(1))
    assert solveset(Eq(cosh(x + I) - cosh(1 + I), 0), x, Reals) == FiniteSet(Integer(1))
    assert solveset(Eq(sinh(x + I) - sinh(1 + I), 0), x, Reals) == FiniteSet(Integer(1))
    assert solveset(Eq(sin(x + I), 0), x, Reals) == EmptySet
    # sin(u) = sin(v): u = v + 2*n*pi or pi - v + 2*n*pi, the second never real here
    assert _same_family(solveset(Eq(sin(x + I) - sin(1 + I), 0), x, Reals), 2*pi, Integer(1))
    # the real solutions by the real and imaginary parts, directly
    real = Symbol('x', real=True)
    found = solve_transcendental(Eq(cos(real + I), cos(I)), real)
    assert found is not None and _same_family(found, 2*pi, Integer(0))
    # an inequality between numbers which are not real is not solved
    assert solve_transcendental(cos(real + I) > 0, real) is None
    # over the complex numbers, g(u) = g(c) by c and its mirror image
    found = solveset(Eq(tan(x + I) - tan(1 + I), 0), x, Complexes)
    assert _same_family(found, pi, Integer(1))
    for n in range(-2, 3):
        value = complex(N(as_expr(tan(1 + n*pi + I) - tan(1 + I)), 20))
        assert abs(value) < 1e-15


def test_SS_answers_which_were_right() -> None:
    # sympy/sympy#32176 SS1: only real members over the reals
    found = solveset(Eq(sin(exp(x)), 0), x, Reals)
    assert isinstance(found, Union)
    for part in found.sets:
        assert isinstance(part, ImageSet) and not isinstance(part.base_sets[0], type(Integers))
    # SS5: tan and sec at the values they never take
    assert solveset(Eq(tan(x) - I, 0), x, Complexes) == EmptySet
    assert solveset(Eq(sec(x), 0), x, Complexes) == EmptySet
    # SS8: principal roots with nonnegative real parts and a positive constant
    assert solveset(Eq(x**Rational(1, 4) + 2/sqrt(x - 1) + 6, 0), x, Complexes) == EmptySet
    # SS10: (-1)**x = exp(I*pi*x) for a real x
    assert _same_family(solveset(Eq((-1)**x - 1, 0), x, Reals), Integer(2), Integer(0))
    # SS9: two real roots, -3.5630... and -0.0838...
    found = solveset(Eq(-(x**2 - x + 2)**Rational(1, 4) + sqrt(x**2 + 3*x + 1) + Rational(1, 3), 0), x, Reals)
    assert isinstance(found, FiniteSet)
    values = sorted(float(N(as_expr(e), 20)) for e in found.elements)
    assert abs(values[0] + 3.56300142589748) < 1e-12 and abs(values[1] + 0.0838639038529306) < 1e-12
