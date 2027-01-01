"""Numerical evaluation with mpmath.

``evalf(expr, n)`` (also ``N``) evaluates the numerical subexpressions
to ``n`` digits: numbers, the constants ``pi``, ``E``, ``EulerGamma``,
``Catalan``, ``GoldenRatio``, ``TribonacciConstant`` and ``I``, the
sums, products and powers of such, and any other numerical node through
SymPy (the wrapped functions of SymPy, ``Mod``, ...). What contains a
symbol is rebuilt with the evaluating functions around the evaluated
parts, as SymPy does (``(x + pi).evalf()`` is ``x + 3.14159265358979``).
A complex value is ``re + im*I`` with two floats.
"""
from __future__ import annotations

import threading
from fractions import Fraction
from typing import Callable, Final, Optional, Sequence, TypeVar

import mpmath

from ._precision import working_precision
from .basic import Basic, SubsMapping
from .coreerrors import PrecisionExhausted
from .expr import Expr, as_expr
from .numbers import mpf_to_fraction as _exact_fraction
from .numbers import (AlgebraicNumber, CatalanType, EulerGammaType, Exp1, Float, GoldenRatioType,
    ImaginaryUnit, Number, Pi, TribonacciConstantType, dps_to_prec, fraction_to_mpf, number_from_fraction)

__all__ = ['evalf', 'N', 'to_float', 'to_complex', 'numeric_value', 'mpf_to_fraction', 'PrecisionExhausted',
           'floats_at', 'has_float_value']

_T = TypeVar('_T')

_GUARD_BITS = 20
#: the most bits which the size of the terms of a cancelling sum adds to
#: the largest working precision of :func:`_value_to`
_TOP_BITS = 8192


class _EvaluationState(threading.local):
    """What an evaluation in progress keeps, for each thread its own
    (the object was one for the process: two threads in ``evalf`` at
    once read the bits lost by each other's sums, and the precision of
    the results was that of another call).

    The rules of the functions and the ``_numeric_node`` hooks of the
    other packages call :func:`numeric_value` again with the precision
    alone, so the state is not an argument of the chain of calls; it is
    saved and put back around every evaluation (:func:`_value_to`,
    :func:`numeric_value`), by an exception too, so that an evaluation
    inside another leaves the outer one's as it would have without it."""

    def __init__(self) -> None:
        #: the largest number of leading bits which a sum has lost by
        #: cancellation since :func:`_value_to` reset it (the working
        #: precision itself for a sum which is exactly zero)
        self.bits: int = 0
        #: the binary exponent of the largest term of the sum which lost
        #: those bits: a sum of terms near ``2**top`` which cancels to a
        #: number near 1 needs ``top`` bits more than one of terms near 1
        self.top: int = 0
        #: the precision which the innermost :func:`numeric_value` in
        #: progress in this thread has set, ``0`` outside one
        self.scope: int = 0
        #: whether the functions and the powers of an expression which
        #: :func:`_value_to` does not evaluate again as a whole (it has a
        #: special function) confirm their value with more exact
        #: arguments (:func:`_refined`)
        self.refine: bool = False
        #: whether a sum which has lost all its bits is 0 (the last pass
        #: of :func:`_value_of_sums` when the bits asked are not reached)
        self.flush: bool = False


_STATE: Final[_EvaluationState] = _EvaluationState()


def _exponent(x: mpmath.mpf) -> int:
    return int(mpmath.frexp(x)[1])


def record_cancellation(parts: Sequence[mpmath.mpc], total: mpmath.mpc, prec: int) -> None:
    """Record the bits which the sum ``total`` of ``parts`` has lost, in
    its real and in its imaginary part (also for a sum inside the
    numerical rule of a function: ``erf2`` is ``erfc(x) - erfc(y)``), for
    :func:`evalf` to raise the working precision."""
    for part_of in (mpmath.re, mpmath.im):
        terms = [part_of(p) for p in parts]
        terms = [t for t in terms if t != 0 and mpmath.isfinite(t)]
        value = part_of(total)
        if len(terms) < 2 or not mpmath.isfinite(value):
            continue
        top = max(_exponent(t) for t in terms)
        lost = prec if value == 0 else top - _exponent(value)
        if lost > _STATE.bits:
            _STATE.bits = lost
            _STATE.top = top


def mpf_to_fraction(x: mpmath.mpf) -> Fraction:
    """The exact value of an mpmath float; ``OverflowError`` when it is
    too large or too small to be written exactly
    (:func:`sympy_extras.core.numbers.check_exact_size`)."""
    return _exact_fraction(x)


_mpf_to_fraction = mpf_to_fraction


def _tribonacci() -> mpmath.mpf:
    s = mpmath.sqrt(33)
    return (1 + mpmath.cbrt(19 + 3 * s) + mpmath.cbrt(19 - 3 * s)) / 3


def numeric_value(e: Expr, prec: int) -> Optional[mpmath.mpc]:
    """The value of a numerical expression as an mpmath complex number at
    the working precision ``prec`` (bits), ``None`` when ``e`` contains a
    symbol or something not evaluable.

    The precision of mpmath is set for this thread only, under
    :data:`~sympy_extras.core._precision.PRECISION_LOCK`, and put back
    when the evaluation is left, by an exception too."""
    state = _STATE
    if state.scope == prec and mpmath.mp.prec == prec:
        # inside an evaluation of this thread at that precision (a rule
        # of a function evaluating a part of its argument)
        return _numeric_value_at(e, prec)
    # (the block of the precision is the one of _precision, which a time
    # limit does not interrupt: its exception raised in this function,
    # inside the setter of mpmath which puts the precision back, left the
    # precision of the evaluation in place for the process)
    with working_precision(prec):
        outer = state.scope
        try:
            state.scope = prec
            return _numeric_value_at(e, prec)
        finally:
            state.scope = outer


def _numeric_value_at(e: Expr, prec: int) -> Optional[mpmath.mpc]:
    """:func:`numeric_value` once mpmath works at ``prec`` bits."""
    from .add import Add
    from .function import DefinedFunction
    from .mul import Mul
    from .power import Pow
    if isinstance(e, Number):
        value = e.exact_value()
        if value is None:
            return None
        return mpmath.mpc(fraction_to_mpf(value))
    if isinstance(e, Pi):
        return mpmath.mpc(mpmath.pi)
    if isinstance(e, Exp1):
        return mpmath.mpc(mpmath.e)
    if isinstance(e, EulerGammaType):
        return mpmath.mpc(mpmath.euler)
    if isinstance(e, CatalanType):
        return mpmath.mpc(mpmath.catalan)
    if isinstance(e, GoldenRatioType):
        return mpmath.mpc(mpmath.phi)
    if isinstance(e, TribonacciConstantType):
        return mpmath.mpc(_tribonacci())
    if isinstance(e, ImaginaryUnit):
        return mpmath.mpc(0, 1)
    if isinstance(e, AlgebraicNumber):
        return _numeric_value_at(e.as_expr(), prec)
    if isinstance(e, (Add, Mul)):
        parts = [_numeric_value_at(a, prec) for a in e.args]
        if any(p is None for p in parts):
            return None
        result = mpmath.mpc(0) if isinstance(e, Add) else mpmath.mpc(1)
        known = [p for p in parts if p is not None]
        for p in known:
            result = result + p if isinstance(e, Add) else result * p
        if isinstance(e, Add):
            record_cancellation(known, result, prec)
            if _STATE.flush:
                result = _flushed(known, result, prec)
        return result
    if isinstance(e, Pow):
        refine = _STATE.refine and not _moderate_exponent(e.exp) and _refinable(e.args)
        operands, lost = _operand_values((e.base, e.exp), prec)
        b, x = operands
        if b is None or x is None:
            return None
        first = _power(e, b, x, prec)
        if not refine:
            return first
        return _refined(e, [b, x], first, prec, lost, lambda values, p: _power(e, values[0], values[1], p))
    if isinstance(e, DefinedFunction):
        whole = _without_refinement(lambda: e._numeric_node(prec))
        if whole is not None:
            # a rule on the node itself (periodic_argument of a polar number)
            return whole
        refine = _STATE.refine and _refinable(e.args)
        values, lost = _operand_values(e.args, prec)
        known = [v for v in values if v is not None]
        if len(known) != len(values) or any(_beyond_reach(v) for v in known):
            return None
        first, inner = _with_losses(lambda: _function_value(e, known, prec))
        if not refine:
            return first
        # (the bits which the rule of the function has lost itself, as
        # erf2's erf(y) - erf(x) or harmonic's digamma(x + 1) + EulerGamma,
        # are those of the arguments too: the evaluation around raises the
        # precision of both)
        return _refined(e, known, first, prec, max(lost, inner), lambda values, p: _function_value(e, values, p))
    own = _without_refinement(lambda: e._numeric_node(prec))
    if own is not None:
        return own
    if e.args and e.is_number and e._has_foreign_class():
        # a wrapped foreign node with no numeric rule here: the
        # foreign system's (a native node without one has no value)
        from .bridge import bridge
        parts = [_numeric_value_at(a, prec) for a in e.args if isinstance(a, Expr)]
        if any(p is None for p in parts):
            return None
        return bridge().numeric(e, int(mpmath.mp.dps) + 5)
    return None


def _power(e: Expr, b: mpmath.mpc, x: mpmath.mpc, prec: int) -> Optional[mpmath.mpc]:
    """The value of the power ``e`` at the values ``b`` of its base and
    ``x`` of its exponent, computed at ``prec`` bits (for the side of the
    cut on which a base next to the negative axis lies)."""
    from .power import Pow
    if b == 0:
        if x == 0:
            return mpmath.mpc(1)
        if mpmath.re(x) > 0:
            return mpmath.mpc(0)
        return None
    if mpmath.re(b) < 0 and isinstance(e, Pow):
        b = _off_the_noise(e.base, b, prec)
    return mpmath.mpc(mpmath.power(b, x))


def _function_value(e: Expr, values: Sequence[mpmath.mpc], prec: int) -> Optional[mpmath.mpc]:
    """The value of the function ``e`` at the ``values`` of its arguments,
    computed at ``prec`` bits (for the parts which are a rounding error)."""
    from .function import DefinedFunction
    if not isinstance(e, DefinedFunction):
        return None
    arguments = [_off_the_noise(a, v, prec) for a, v in zip(e.args, values)]
    return _without_refinement(lambda: e.numeric(arguments))


def _without_refinement(compute: Callable[[], Optional[mpmath.mpc]]) -> Optional[mpmath.mpc]:
    """``compute()`` with :attr:`_EvaluationState.refine` off: the rules of
    the functions which evaluate parts of their arguments (a sum's terms,
    ``erfc(x) - erfc(y)``) are not refined part by part."""
    state = _STATE
    if not state.refine:
        return compute()
    state.refine = False
    try:
        return compute()
    finally:
        state.refine = True


def _operand_values(operands: Sequence[Basic], prec: int) -> tuple[list[Optional[mpmath.mpc]], int]:
    """The values of the arguments of a node at ``prec`` bits, and the
    largest number of bits their sums have lost (added to the count of the
    evaluation around)."""
    return _with_losses(lambda: [_numeric_value_at(a, prec) if isinstance(a, Expr) else None for a in operands])


def _with_losses(compute: Callable[[], _T]) -> tuple[_T, int]:
    """``compute()`` and the largest number of bits which the sums inside
    it have lost (:func:`record_cancellation`, added to the count of the
    evaluation around)."""
    state = _STATE
    outer, outer_top = state.bits, state.top
    state.bits, state.top = 0, 0
    try:
        value = compute()
        return value, state.bits
    finally:
        if state.bits < outer:
            state.bits, state.top = outer, outer_top


def _refinable(operands: Sequence[Basic]) -> bool:
    """Whether the arguments of a node are made of numbers, constants,
    sums, products, powers and elementary functions, whose values at a
    higher precision cost little (:func:`_bits_lost_by`)."""
    return all(isinstance(a, Expr) and _bits_lost_by(a) is not None for a in operands)


def _exact_operand(a: Basic, value: mpmath.mpc) -> bool:
    """Whether ``value`` is the exact value of the argument ``a``: ``0``
    (an exact zero, or a sum which is 0 by :attr:`_EvaluationState.flush`),
    ``I``, or a number which the working precision holds exactly."""
    if value == 0 or isinstance(a, ImaginaryUnit):
        return True
    if not isinstance(a, Number) or mpmath.im(value) != 0:
        return False
    exact = a.exact_value()
    return exact is not None and mpmath.isfinite(value) and _mpf_to_fraction(mpmath.re(value)) == exact


def _refined(e: Expr, coarse: Sequence[mpmath.mpc], first: Optional[mpmath.mpc], prec: int, lost: int,
             apply: Callable[[Sequence[mpmath.mpc], int], Optional[mpmath.mpc]]) -> Optional[mpmath.mpc]:
    """The value ``first`` of a function or a power ``e`` computed at
    ``prec`` bits from the values ``coarse`` of its arguments at ``prec``
    bits, confirmed by its values (``apply``) computed at a higher
    precision from its arguments evaluated at that precision: a function
    evaluated at the working precision, its arguments rounded to it, can
    be wrong by more than their rounding error. ``gamma(-10 + 10**-12)``
    had 9 right digits of 15, ``besselj(0, 10**10 + 1/3)`` 11,
    ``zeta(1 + 10**-20)`` and ``airyai(-10**22 - 1/7)`` none
    (sympy/sympy#32168 EA2).

    The arguments and the function are evaluated again with the bits
    before the point of the arguments, those after the point which tell a
    number given from the integer next to it (``1 - 10**-200`` is 1 to 664
    bits) and ``max(prec, 64)`` more bits, then with twice as many more, until two values agree
    to ``prec - 10`` bits. Two zeros agree at arguments which have changed
    (``RisingFactorial(-26, -19/3)``, whose ``gamma(-26)`` in the
    denominator makes it 0 at every value of the second argument), or at
    the same arguments at precisions far apart (no number given whose
    rounding is that argument), not at the same arguments otherwise
    (``acos(1 - 10**-40)`` rounds its argument to 1). A value which never
    agrees is no value. Arguments which, or a rule of the function which,
    lost more than a few bits to a cancellation keep ``first``: the
    evaluation around raises the precision. Arguments held exactly need
    no second value."""
    if lost > _GUARD_BITS // 2 or all(_exact_operand(a, v) for a, v in zip(e.args, coarse)):
        return first
    resolution = max(_resolution(a) for a in e.args)
    if resolution > _RESOLUTION_BITS:
        return None
    state = _STATE
    best, previous_arguments = first, list(coarse)
    reduction = 0
    for v in coarse:
        for part in (mpmath.re(v), mpmath.im(v)):
            if part != 0 and mpmath.isfinite(part):
                reduction = max(reduction, min(int(mpmath.mag(part)), _ARGUMENT_EXPONENT_BITS))
    extra = max(prec, 64)
    outer, outer_top = state.bits, state.top
    state.refine = False
    try:
        for _ in range(_DOUBLINGS + 1):
            finer = prec + extra + reduction + resolution
            arguments = [numeric_value(a, finer) if isinstance(a, Expr) else None for a in e.args]
            known = [v for v in arguments if v is not None]
            if len(known) != len(arguments) or any(_beyond_reach(v) for v in known):
                return None
            # (at the higher precision: a rule which rounds its arguments
            # to the precision of mpmath, besselj's real values, or which
            # cancels, erf2's erf(y) - erf(x), loses their bits otherwise)
            with working_precision(finer):
                again = apply(known, finer)
            if again is not None and best is not None:
                if best == 0 and again == 0:
                    changed = all(_exact_operand(a, v) or v != w
                                  for a, v, w in zip(e.args, known, previous_arguments))
                    if changed or (known == previous_arguments and extra >= 4*max(prec, 64)):
                        return again
                elif _agree(best, again, prec - _GUARD_BITS//2):
                    return again
            best, previous_arguments = again, known
            extra *= 2
        return None
    finally:
        state.refine = True
        state.bits, state.top = outer, outer_top


#: the most bits which :func:`_refined` adds to tell a number given from
#: the integer next to it (:func:`_resolution`): ``gamma(-10 + 10**-300)``
#: takes 1 s at 1100 bits (mpmath's Taylor coefficients of gamma),
#: ``gamma(-10 + 10**-1000)`` 12 s; beyond it the function has no value
_RESOLUTION_BITS = 2**10


def _resolution(a: Basic) -> int:
    """The bits after the point which tell the number ``a`` from the
    integer next to it, where a function can have a pole, a zero or a
    branch point (``1 - 10**-200``, 1 to 664 bits, needs 665; ``1/3`` 2),
    0 for another argument and a number next to 0 (held with all its bits
    by a float)."""
    if not isinstance(a, Number):
        return 0
    exact = a.exact_value()
    if exact is None:
        return 0
    nearest = round(exact)
    distance = abs(exact - nearest)
    if nearest == 0 or distance == 0:
        return 0
    return max(0, -_magnitude(distance))


def _magnitude(x: Fraction) -> int:
    """An integer within 1 of ``log2(abs(x))``, ``x`` not zero."""
    return abs(x.numerator).bit_length() - x.denominator.bit_length()


#: the bits within the working precision which a sum must keep not to be
#: taken for 0 by :attr:`_EvaluationState.flush`
_FLUSH_BITS = _GUARD_BITS // 2


def _flushed(parts: Sequence[mpmath.mpc], total: mpmath.mpc, prec: int) -> mpmath.mpc:
    """``total``, the sum of ``parts`` at ``prec`` bits, with a part (real
    or imaginary) which has kept fewer than :data:`_FLUSH_BITS` of the
    bits of its terms put to 0: a rounding error, the value of a sum which
    is 0 (sympy/sympy#32168 EA5)."""
    flushed: list[mpmath.mpf] = []
    for part_of in (mpmath.re, mpmath.im):
        value = part_of(total)
        terms = [part_of(p) for p in parts]
        terms = [t for t in terms if t != 0 and mpmath.isfinite(t)]
        if value != 0 and len(terms) >= 2 and mpmath.isfinite(value) \
                and max(_exponent(t) for t in terms) - _exponent(value) >= prec - _FLUSH_BITS:
            value = mpmath.mpf(0)
        flushed.append(value)
    return mpmath.mpc(flushed[0], flushed[1])


#: the most bits of the exponent of an argument of a function which
#: :func:`numeric_value` evaluates: the reduction of ``sin(x)`` modulo
#: ``pi`` (of ``exp(x)`` modulo ``log(2)``) needs as many bits of ``pi``
#: as ``x`` has before its point, 0.03 s for ``x`` near ``2**10**5``,
#: 1.4 s near ``2**10**6``, 50 s near ``2**10**7``
_ARGUMENT_EXPONENT_BITS = 2**18


def _beyond_reach(z: mpmath.mpc) -> bool:
    """Whether a part of ``z`` is larger than ``2**2**18``, an argument
    whose function :func:`numeric_value` gives no value: ``csc(sinh(10**17*pi))``
    hung in its reduction modulo ``pi`` (an assumption of a product with
    it evaluates it), ``tanh`` of it raised a ``MemoryError``."""
    for part in (mpmath.re(z), mpmath.im(z)):
        if part != 0 and mpmath.isfinite(part) and mpmath.mag(part) > _ARGUMENT_EXPONENT_BITS:
            return True
    return False


#: the bits above the working precision's last one within which a part of
#: a number is taken for a rounding error of the other part
_NOISE_BITS = 24


def _is_noise_level(z: mpmath.mpc, part: mpmath.mpf, prec: int) -> bool:
    """Whether ``part``, a part of ``z`` computed at ``prec`` bits, is not
    zero and no larger than the rounding error of ``z``."""
    if part == 0 or not mpmath.isfinite(z):
        return False
    return bool(mpmath.fabs(part) <= mpmath.ldexp(abs(z), _NOISE_BITS - prec))


def _off_the_noise(e: Expr, value: mpmath.mpc, prec: int) -> mpmath.mpc:
    """``value``, computed for ``e`` at ``prec`` bits, with a part which is
    only a rounding error put to zero.

    The cuts of the powers, of the logarithm and of the inverse functions
    lie on the axes, and the sign of the noise chose the side: the square
    root of ``-I*I**(-1 + I)``, which is ``-exp(-pi/2)``, was
    ``-0.4559*I`` (sympy/sympy#31279, P4, P5). A small part which is there
    (``-1 - I*10**-40``) is the same at twice the precision; a rounding
    error shrinks with it."""
    re, im = mpmath.re(value), mpmath.im(value)
    if not (_is_noise_level(value, re, prec) or _is_noise_level(value, im, prec)):
        return value
    finer = 2*prec + 64
    again = numeric_value(e, finer)
    if again is None or not mpmath.isfinite(again):
        return value
    parts: list[mpmath.mpf] = []
    for old, new in ((re, mpmath.re(again)), (im, mpmath.im(again))):
        noise = _is_noise_level(value, old, prec) and _is_noise_level(again, new, finer) \
            and mpmath.fabs(new - old) > mpmath.fabs(new)/4
        parts.append(mpmath.mpf(0) if noise else +new)
    return mpmath.mpc(parts[0], parts[1])


def _from_mpc(z: mpmath.mpc, prec: int) -> Expr:
    from .add import add
    from .mul import mul
    with working_precision(prec):
        re, im = mpmath.re(z), mpmath.im(z)
        real = Float(number_from_fraction(_mpf_to_fraction(mpmath.mpf(re))), precision=prec)
        imag = _mpf_to_fraction(mpmath.mpf(im))
    if imag == 0:
        return real
    imaginary = mul(Float(number_from_fraction(imag), precision=prec), ImaginaryUnit())
    if real.as_fraction() == 0:
        return imaginary
    return add(real, imaginary)


def _value_to(e: Expr, prec: int) -> Optional[mpmath.mpc]:
    """The value of a numerical expression right to ``prec`` bits,
    ``None`` as :func:`numeric_value`.

    The value of a sum is right by :func:`_value_of_sums`. A function or
    a power can lose more bits than the guard bits without any sum: of a
    large argument (``sin(E*10**30)`` had no right digit, the argument is
    known to 73 bits, absolutely to 2**27), of an argument near a point
    where the function is flat or steep (``acos(1 - 10**-40)``,
    ``log(1 + 10**-50)`` were ``0.0``: the argument rounds to 1). Such an
    expression is evaluated again at the largest precision of the sums
    plus the bits before the point of the arguments of its functions
    (an argument ``1 + 10**-50`` is no longer 1, ``exp(10**5)`` is
    reduced modulo ``pi`` with its 144270 bits), then with twice as many
    bits more above those of the arguments, until two evaluations agree on the bits asked, in the real
    and in the imaginary part, at most :data:`_DOUBLINGS` times. When they
    never agree the value is ``None`` (``evalf`` leaves the expression),
    except a value which shrinks with the precision (a hidden zero), which
    is 0. Two zeros do not agree (``log(1 + 10**-130)`` was ``0.0``: its
    argument rounds to 1 at the first two precisions, sympy/sympy#32168
    EA4), zeros at every precision are 0. An evaluation with no value (the
    argument rounded onto a pole: ``atanh(1 - 10**-53)``) is passed over.

    An expression with a special function (or another node whose value
    at a higher precision costs a computation of its own) is evaluated
    once, its functions and powers confirming their values with more exact
    arguments (:func:`_refined`)."""
    found = _bits_lost_by(e)
    value = _value_of_sums(e, prec, refine=found is None)
    if not found or (value is None and not e.is_number):
        return value
    # the bits before the point of the arguments of the functions: an
    # argument near 2**k is needed to k bits more for its reduction
    # (sin(exp(10**5)), 144270 bits)
    extra, reduction = max(4*prec, 256), _argument_bits(e)
    if reduction >= _ARGUMENT_EXPONENT_BITS:
        # (a function of an argument beyond reach, no value at any precision)
        return value
    previous: Optional[mpmath.mpc] = None
    for _ in range(_DOUBLINGS):
        again = _value_of_sums(e, prec + extra + reduction)
        if again is not None:
            if value is not None and not (value == 0 and again == 0) and _agree(value, again, prec):
                return _without_noise(value, again, prec + extra + reduction)
            previous, value = value, again
        extra *= 2
    if value is not None and previous is not None and _vanishing(previous, value, prec):
        # a number which shrinks as the precision grows, a function of a sum
        # which is exactly zero: 0, below any digit asked (its last value
        # was printed with the digits asked, all of them wrong: the sine of
        # a hidden zero was 1.2e-330, sympy/sympy#32168 EA5)
        return mpmath.mpc(0)
    # values of a size which never agree: the digits are not found, no
    # value rather than a wrong one
    return None


def _without_noise(a: mpmath.mpc, b: mpmath.mpc, prec: int) -> mpmath.mpc:
    """``b``, computed at ``prec`` bits, with a part put to zero which is
    below its rounding error and which was another number in ``a``, the
    value at a lower precision: the imaginary part of a real number
    written with complex powers (``(-0.2078... - 2.4e-289*I)``)."""
    parts: list[mpmath.mpf] = []
    with working_precision(max(prec, 53)):
        for old, new in ((mpmath.re(a), mpmath.re(b)), (mpmath.im(a), mpmath.im(b))):
            noise = _is_noise_level(b, new, prec) and mpmath.fabs(new - old) > mpmath.fabs(new)/4
            parts.append(mpmath.mpf(0) if noise else new)
        return mpmath.mpc(parts[0], parts[1])


#: the most times :func:`_value_to` doubles the precision of a function
#: or a power to confirm the bits asked
_DOUBLINGS = 3


def _may_lose_bits(e: Expr) -> bool:
    """Whether ``e`` is made of numbers, constants, sums, products, powers
    and elementary functions (``DefinedFunction.elementary_numeric``),
    with one power or function at least, whose value can
    lose more bits than its argument (sums, products and constants keep
    their relative precision, a cancellation is counted by the sums). A
    node of another kind (a special function, a sum or an integral
    evaluated numerically, a foreign node) is not evaluated again: its
    value at a higher precision costs a computation of its own, minutes
    for ``Sum(1/i**(3/2), (i, 1, oo))``, more than an hour for the Bessel
    functions of a Riccati equation's solution."""
    found = _bits_lost_by(e)
    return found is not None and found


def _bits_lost_by(e: Expr) -> Optional[bool]:
    """``True`` when ``e`` has a power or a function, ``False`` when it
    has neither, ``None`` when it has a node of another kind."""
    from .add import Add
    from .function import DefinedFunction
    from .mul import Mul
    from .power import Pow
    if not e.args or isinstance(e, (Number, AlgebraicNumber)):
        return False
    if not isinstance(e, (Add, Mul, Pow, DefinedFunction)):
        return None
    if isinstance(e, DefinedFunction) and not type(e).elementary_numeric:
        return None
    # (a power with a rational exponent of moderate size multiplies the
    # relative error of its base by the exponent: the radicals of the
    # roots of a quartic need no second evaluation, which made solving a
    # system of two quadrics five times slower)
    lost = isinstance(e, DefinedFunction) or (isinstance(e, Pow) and not _moderate_exponent(e.exp))
    for a in e.args:
        if not isinstance(a, Expr):
            return None
        found = _bits_lost_by(a)
        if found is None:
            return None
        lost = lost or found
    return lost


def _argument_bits(e: Expr) -> int:
    """The largest binary exponent, at most :data:`_ARGUMENT_EXPONENT_BITS`,
    of the real and imaginary parts of the arguments of the functions in
    ``e``, 0 when they are below 1 (evaluated at 53 bits)."""
    from .function import DefinedFunction
    found = 0
    for a in e.args:
        if not isinstance(a, Expr):
            continue
        if isinstance(e, DefinedFunction):
            v = numeric_value(a, 53)
            if v is not None:
                for part in (mpmath.re(v), mpmath.im(v)):
                    if part != 0 and mpmath.isfinite(part):
                        found = max(found, min(int(mpmath.mag(part)), _ARGUMENT_EXPONENT_BITS))
        found = max(found, _argument_bits(a))
    return found


def _vanishing(a: mpmath.mpc, b: mpmath.mpc, prec: int) -> bool:
    """Whether ``b`` is below ``2**-prec`` times ``a``: the rounding error
    of a hidden zero, which shrinks as the precision grows."""
    with working_precision(max(prec, 53)):
        return bool(abs(b) <= mpmath.ldexp(abs(a), -prec))


def _moderate_exponent(x: Expr) -> bool:
    """Whether ``x`` is a rational number of absolute value at most 64."""
    from .numbers import Rational
    return isinstance(x, Rational) and abs(x.p) <= 64*x.q


def _agree(a: mpmath.mpc, b: mpmath.mpc, prec: int) -> bool:
    """Whether the real parts and the imaginary parts of ``a`` and ``b``
    agree to ``prec`` bits relative to the part of ``b``; a part below
    ``2**-prec`` times the modulus of ``b`` needs to agree only to
    ``2**(-2*prec)`` times the modulus (the rounding error of a part which
    is exactly zero changes with the precision and never agrees)."""
    with working_precision(max(prec, 53)):
        size = mpmath.ldexp(abs(b), -prec)
        for part_of in (mpmath.re, mpmath.im):
            x, y = part_of(a), part_of(b)
            if x == y:
                continue
            if not (mpmath.isfinite(x) and mpmath.isfinite(y)):
                return False
            if mpmath.fabs(mpmath.fsub(x, y, exact=True)) > mpmath.ldexp(max(mpmath.fabs(y), size), -prec):
                return False
    return True


def _value_of_sums(e: Expr, prec: int, refine: bool = False) -> Optional[mpmath.mpc]:
    """The value of a numerical expression whose sums are right to
    ``prec`` bits, ``None`` as :func:`numeric_value`.

    A sum which cancels has lost its leading bits: the working precision
    is raised by the bits lost until the bits asked are there, as SymPy's
    ``evalf_add`` does (``lowergamma(77/2, 6)``, a difference of two
    numbers equal to 18 digits, had 5 right digits of 15: sympy/sympy#31275
    V102). A sum which is zero at the working precision is tried once
    more, at the largest precision, and a sum still short of bits there
    once more at twice that precision. When the bits asked are still not
    there, the expression is evaluated once more at the last precision
    with the sums which kept fewer than :data:`_FLUSH_BITS` bits put to 0
    (:attr:`_EvaluationState.flush`): their value is a rounding error, and
    so was that of the functions of them (``sqrt((pi + 1)**2 - pi**2 - 2*pi
    - 1)`` was ``1.8e-100`` with 15 digits, all wrong: sympy/sympy#32168
    EA5). With ``refine``, the functions and powers confirm their values
    with more exact arguments (:func:`_refined`).

    The bits lost are counted for this evaluation alone and the count of
    the evaluation around it (a rule of a function which evaluates a
    part) is put back with them added, also when this one is left by an
    exception (an error of a rule, a time limit) which the outer one
    catches: it went on with the count of a sum it had not evaluated."""
    state = _STATE
    outer, outer_top = state.bits, state.top
    outer_refine, outer_flush = state.refine, state.flush
    working = prec + _GUARD_BITS
    base = working + max(4*prec, 256)
    limit = base
    value: Optional[mpmath.mpc] = None
    value_working = working
    extended = False
    reached = False
    try:
        state.refine, state.flush = refine, False
        for _ in range(5):
            state.bits, state.top = 0, 0
            attempt = numeric_value(e, working)
            lost = state.bits
            if attempt is None and extended:
                # the extra pass found no value (the Euler-Maclaurin value of
                # Sum(harmonic(i)/i**3, (i, 1, oo)) at twice the precision):
                # the value of the pass before it stands
                break
            value, value_working = attempt, working
            if value is None or lost <= working - prec - _GUARD_BITS//2:
                reached = True
                break
            if working >= limit:
                doubled = min(2*limit, base + _TOP_BITS)
                if extended or doubled <= limit:
                    break
                # still short of bits at the limit: once more at twice the
                # precision (1 - erf(15), 7.2e-100 under terms of size 1, was
                # 9.1e-100 at the 329 bits of the limit, and the exact value
                # of the integral of sympy/sympy#14637, 4.545e-102, was
                # 4.535e-102: the difference rounded to 0 there)
                extended = True
                limit = working = doubled
                continue
            # terms of a size 2**top which cancel: the result may be of a
            # size 1 under them, the bits above 1 come on top of the usual
            # limit (erf(x).rewrite(fresnels) at 24 + 9*I/5, terms of 10**248
            # and the value 1, was 0.0, airyai(x).rewrite(hyper) at 40 was
            # 7.3e-40 for 6.4e-75)
            limit = max(limit, base + min(max(state.top, 0), _TOP_BITS))
            working = limit if lost >= working else min(limit, working + lost)
        if not reached and value is not None:
            # still short of the bits asked: the sums which kept no bit are 0
            state.bits, state.top = 0, 0
            state.flush = True
            value = numeric_value(e, value_working)
    finally:
        # (the bits of the last evaluation, whole or not: more of them
        # only make the outer evaluation more careful)
        state.refine, state.flush = outer_refine, outer_flush
        if state.bits < outer:
            state.bits, state.top = outer, outer_top
    return value


def floats_at(e: Basic, prec: int) -> Basic:
    """``e`` with each float of fewer than ``prec`` bits given ``prec``
    bits: the same exact binary number, whose arithmetic (in a
    substitution, which evaluates) is then rounded to ``prec`` bits and
    not to the precision the float was written with.

    >>> from sympy_extras.core import Float, symbols
    >>> from sympy_extras.core.evalf import floats_at
    >>> x = symbols('x')
    >>> [f.precision for f in floats_at(x + Float(0.5), 200).atoms(Float)]
    [200]
    """
    rule: dict[Basic, Basic] = {}
    for f in e.atoms(Float):
        if isinstance(f, Float) and f.precision < prec:
            rule[f] = Float(f, precision=prec)
    return e.xreplace(rule) if rule else e


def has_float_value(values: SubsMapping) -> bool:
    """Whether a value of a substitution contains a float."""
    return any(isinstance(v, Basic) and v.has(Float) for v in values.values())


#: the doublings of the precision of the floats substituted by
#: :func:`evalf` until two values agree
_FLOAT_DOUBLINGS = 3


def _value_at_floats(e: Expr, rules: dict[Basic, Basic], prec: int) -> Optional[Expr]:
    """The value to ``prec`` bits of ``e`` at the values ``rules`` which
    contain floats, ``None`` when a symbol is left or the value is beyond
    the floats of the core.

    A float denotes an exact binary number, as in SymPy's ``evalf`` with
    ``subs``; but the substitution evaluates, and the arithmetic of the
    floats (``x**20`` at ``x = 1.001``) was done at their own precision
    before any value was computed, where no cancellation is counted:
    ``expand((x - 1)**20)`` at ``Float('1.001', 30)`` was ``-7.75e-26``
    for ``1.0e-60``. The floats are substituted at doubling precisions
    until two values agree (the last value when they never do; a
    substitution without a value, the rounding of the floats onto a pole,
    is passed over; two zeros, which the arithmetic of floats gives
    when it cancels, do not agree)."""
    work = prec + _GUARD_BITS
    previous: Optional[mpmath.mpc] = None
    last: Optional[Expr] = None
    for _ in range(_FLOAT_DOUBLINGS + 1):
        raised = {k: floats_at(v, work) for k, v in rules.items()}
        substituted = as_expr(e.xreplace(raised).doit())
        work *= 2
        if substituted.free_symbols:
            return None
        last = substituted
        value = _value_to(substituted, prec)
        if value is None:
            previous = None
            continue
        if previous is not None and previous != 0 and value != 0 and _agree(previous, value, prec):
            previous = value
            break
        previous = value
    if last is not None and last.is_Number and last == 0:
        return last  # zero at every precision: SymPy keeps an exact zero
    if previous is None:
        return None
    try:
        return _from_mpc(previous, prec)
    except OverflowError:
        return None


def evalf(e: Expr, n: int = 15, subs: Optional[SubsMapping] = None) -> Expr:
    """``e`` evaluated numerically to ``n`` digits.

    Examples
    ========

    >>> from sympy_extras.core import symbols, pi, I, sqrt, Rational
    >>> from sympy_extras.core.evalf import evalf
    >>> x = symbols('x')
    >>> evalf(pi), evalf(Rational(1, 3), 20), evalf(sqrt(2)*x, 5)
    (3.14159265358979, 0.33333333333333333333, 1.4142*x)
    >>> evalf(pi + I)
    3.14159265358979 + 1.0*I
    >>> evalf(x**2 + pi, subs={x: 2})
    7.14159265358979

    A number which is 0 at every precision tried, or which shrinks as
    the precision grows, is ``0.0``: an exact zero written with terms
    which cancel, a function of it, a number too small for the last
    precision (``docs/conventions.md``, *evalf of a number with no bit
    left*). Ask for more digits to see a number which is not 0.

    >>> z0 = (pi + 1)**2 - pi**2 - 2*pi - 1
    >>> evalf(z0), evalf(sqrt(z0)), evalf(sqrt(10**240 + 1) - 10**120)
    (0.0, 0.0, 5.00000000000000e-121)
    """
    if subs:
        rules: dict[Basic, Basic] = {}
        from .sympify import sympify
        for k, v in subs.items():
            rules[k] = sympify(v)
        if has_float_value(rules):
            found = _value_at_floats(e, rules, dps_to_prec(n))
            if found is not None:
                return found
        e = e.xreplace(rules).doit()
    if e.is_Number and e == 0:
        return e  # SymPy keeps an exact zero
    prec = dps_to_prec(n)
    # (a sum with a closed form is the closed form evaluated: see Expr._evalf_form)
    form = e._evalf_form(prec)
    if form is not None:
        e = form
    value = _value_to(e, prec)
    if value is not None:
        try:
            return _from_mpc(value, prec)
        except OverflowError:
            # a value which is no float of the core, an exact number: its
            # exponent is beyond the size allowed (exp(10**10) was a float
            # of 1.8 GB, built in hours which no time limit interrupted).
            # The expression is left as it is, numeric_value has its value
            return e
    return _evalf_inside(e, n)


def _evalf_inside(e: Expr, n: int) -> Expr:
    """The numerical evaluation of what a symbolic node contains, with
    SymPy's conventions: the numerical factors of a product are evaluated
    as one number (a coefficient ``-1`` is kept), the terms of a sum one
    by one (``I`` is kept), an integer exponent is kept, a function of a
    symbolic argument is left as it is (``log(3*z/8 - 3*pi/8)``)."""
    from .add import Add, add
    from .function import Application
    from .mul import Mul, mul
    from .numbers import ImaginaryUnit, Integer, NaN, Rational
    from .parameters import distribute
    from .power import Pow
    if isinstance(e, ImaginaryUnit) or not e.args:
        return e if not isinstance(e, Rational) or e == 0 else evalf(e, n)
    if isinstance(e, Add):
        return add(*[_evalf_term(t, n) for t in e.args])
    if isinstance(e, Mul):
        numeric = [f for f in e.args if f.is_number]
        symbolic = [_evalf_inside(f, n) for f in e.args if not f.is_number]
        if not numeric:
            return mul(*symbolic)
        if all(_is_unit(f) for f in numeric):
            return mul(*numeric, *symbolic)  # -I*x stays
        if len(numeric) == 2 and isinstance(numeric[0], Rational) and numeric[0] == -1 and isinstance(numeric[1], Add):
            with distribute(False):  # SymPy: -(3.33 + I)/(p - 4.0), the sum factor term by term
                return mul(Integer(-1), _evalf_inside(numeric[1], n), *symbolic)
        coefficient = mul(*numeric)
        if isinstance(coefficient, Add):
            return mul(_evalf_inside(coefficient, n), *symbolic)
        if coefficient == e:
            # a product of numbers with no value (-atan(AccumBounds(0, oo))):
            # its factors one by one, the coefficient -1 kept; a product
            # which is nan that way, 0.0*zoo, stays as it is (z/(-z) at
            # a hidden zero z, in besselj(1, z): sympy/sympy#32168 EA5)
            factors = mul(*[f if isinstance(f, Rational) and f == -1 else _evalf_term(f, n) for f in e.args])
            return e if isinstance(factors, NaN) else factors
        return mul(evalf(coefficient, n), *symbolic)
    if isinstance(e, Pow):
        exponent = e.exp
        keep = isinstance(exponent, Rational) and exponent.q == 1
        return as_expr(e._evaluated((_evalf_term(e.base, n), exponent if keep else _evalf_term(exponent, n))))
    if isinstance(e, Application):
        return e
    args = tuple(_evalf_term(a, n) if isinstance(a, Expr) else a for a in e.args)
    return as_expr(e._evaluated(args))


def _evalf_term(e: Expr, n: int) -> Expr:
    """A term or a base: as a number when it is one, else from inside;
    ``I``, ``-I`` and ``I**e`` keep the imaginary unit, as in SymPy."""
    from .mul import Mul
    from .numbers import ImaginaryUnit
    from .power import Pow
    if isinstance(e, ImaginaryUnit) or (isinstance(e, Mul) and all(_is_unit(f) for f in e.args)):
        return e
    if isinstance(e, Pow) and isinstance(e.base, ImaginaryUnit):
        return as_expr(e._evaluated((e.base, _evalf_term(e.exp, n))))
    if e.is_number:
        return evalf(e, n)
    return _evalf_inside(e, n)


def _is_unit(f: Expr) -> bool:
    """Whether ``f`` is ``1``, ``-1`` or ``I``."""
    from .numbers import ImaginaryUnit, Rational
    return isinstance(f, ImaginaryUnit) or (isinstance(f, Rational) and f.q == 1 and f.p in (1, -1))


def N(e: Expr, n: int = 15, subs: Optional[SubsMapping] = None) -> Expr:
    """``e.evalf(n)``.

    Examples
    ========

    >>> from sympy_extras.core import N, pi, Symbol
    >>> N(pi, 20), N(Symbol('x') + pi, 5)
    (3.1415926535897932385, x + 3.1416)
    """
    return evalf(e, n, subs)


def to_float(e: Expr) -> float:
    """``float(e)`` for a real numerical expression."""
    value = _value_to(e, 53)
    if value is None:
        raise TypeError("cannot convert %s to a float" % (e,))
    if mpmath.im(value) != 0:
        raise TypeError("cannot convert the complex number %s to a float" % (e,))
    return float(mpmath.re(value))


#: the most bits below the point at which :func:`_off_the_breaks` looks
#: for the side of a break on which a number lies
_BREAK_BITS = 4096


def _off_the_breaks(e: Expr, imaginary: bool, scale: Fraction, offset: Fraction) -> Optional[Fraction]:
    """``scale`` times the real (or the imaginary) part of ``e``, exact
    enough to tell its side of the numbers ``k + offset`` with an integer
    ``k``: the precision is raised until the value differs from the
    nearest of them by more than its error, and a value which never does
    (a number equal to it) is that number. ``None`` for a value which is
    not found or not finite."""
    exact = Fraction(0) if imaginary and isinstance(e, Number) else e.exact_value() if isinstance(e, Number) else None
    if exact is not None:
        return exact*scale
    prec = 64
    while True:
        value = _value_to(e, prec)
        if value is None or not mpmath.isfinite(value):
            return None
        part = mpmath.im(value) if imaginary else mpmath.re(value)
        found = _mpf_to_fraction(part)*scale
        size = max(_exponent(abs(value)) if value != 0 else 0, 0) + abs(scale.numerator).bit_length() + 2
        error = Fraction(1, 1 << (prec - size)) if prec > size else Fraction(1)
        nearest = offset + round(found - offset)
        if abs(found - nearest) > error:
            return found
        if prec > size + _BREAK_BITS:
            return nearest
        prec = 2*prec + size


def to_floor(e: Expr) -> int:
    """The largest integer not above a real numerical expression."""
    if isinstance(e, Number):
        exact = e.exact_value()
        return exact.__floor__() if exact is not None else int(float(e))  # (int(nan) raises Python's exceptions)
    value = _value_to(e, 53)
    if value is None:
        raise TypeError("cannot convert %s to an integer" % (e,))
    if mpmath.im(value) != 0:
        raise TypeError("cannot convert the complex number %s to an integer" % (e,))
    found = _off_the_breaks(e, False, Fraction(1), Fraction(0))
    if found is None:
        raise TypeError("cannot convert %s to an integer" % (e,))
    return found.__floor__()


def to_int(e: Expr) -> int:
    """``int(e)`` for a real numerical expression: the integer part,
    towards zero.

    Examples
    ========

    >>> from sympy_extras.core import pi, Integer
    >>> from sympy_extras.core.evalf import to_int
    >>> to_int(3 - pi/10**20), to_int(-3 - pi/10**20), to_int(pi/10**20 - 3), to_int(pi*10**20)
    (2, -3, -2, 314159265358979323846)
    """
    below = to_floor(e)
    if below >= 0:
        return below
    return -to_floor(-e)


def to_complex(e: Expr) -> complex:
    """``complex(e)`` for a numerical expression."""
    value = _value_to(e, 53)
    if value is None:
        raise TypeError("cannot convert %s to a complex number" % (e,))
    return complex(float(mpmath.re(value)), float(mpmath.im(value)))

