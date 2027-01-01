"""Numerical values which do not depend on a rounding error.

The numerical checks of the package evaluate constants numerically: the
value of an integral against a quadrature, a difference at a sample
point, the residual of an equation at a candidate. Two things make such
a value a matter of luck:

* a sum which is exactly zero (*a hidden zero*) evaluates to a rounding
  error of either sign (or to an exact ``0.0``), and what is built on it
  carries the precision asked for: for ``z = -6 + (-2 + sqrt(2))**2 +
  4*sqrt(2)``, which is 0, ``sqrt(z)`` evaluates to a number of the size
  of the rounding, real at some precisions and imaginary at others;
* the argument of a logarithm, of a fractional power or of an inverse
  function whose real or imaginary part is exactly zero and evaluates to
  a rounding error lies on an axis, where the cuts are, on the side the
  rounding chooses: ``log(-2*sqrt(2) - 2*sqrt(z))`` is ``log(2*sqrt(2))``
  plus or minus ``I*pi``.

A wrong value passed a check this way (sympy-extras#65), and a right
identity was refuted (the zero test of ``atan(x)**(1/3)`` against its
form in logarithms). :func:`reliable_form` writes the hidden zeros ``0``
where they are proved and refuses (``None``) the constants whose value
still hangs on a rounding; :func:`reliable_value` evaluates the others.

The module works on the expressions of the typed core
(:mod:`sympy_extras.core`) with mpmath and imports no SymPy:
:mod:`sympy_extras._numeric_sympy` is its face on SymPy objects.

The rules
=========

The values are computed by :func:`~sympy_extras.core.evalf.numeric_value`,
mpmath at a fixed working precision, so a cancellation loses digits where
SymPy's ``evalf`` raises the precision. Hence:

* a part (real or imaginary) of a value is a *suspect* when it is not
  zero and negligible next to the scale of the terms, or when it is
  exactly zero while some term of the sum has that part (a hidden zero
  can cancel exactly in binary);
* a suspect is a *rounding error* unless two evaluations at successive
  higher precisions (15, 30 and 60 more digits) agree on it: a small
  value which is there (``exp(-200) + I``, or ``(1 + exp(-100)) - 1``,
  which needs more precision) is found again, a hidden zero changes with
  the precision;
* a sum whose part is a rounding error is written 0 only when that part
  is *proved* zero: by the core's ``is_zero``, or, for an algebraic
  number, by its minimal polynomial being ``x`` (the step by which SymPy's
  ``is_zero`` decides such numbers); otherwise the value is undecided;
* an algebraic number whose imaginary part alone is a rounding error is
  real when its minimal polynomial has one root only in a small square
  about its value, symmetric about the real axis (the roots of a real
  cubic with three real roots by Cardano's formula, whose imaginary
  parts are hidden zeros: a root which is not real would have its
  conjugate in the square too); it is then written as its real part;
* the value returned by :func:`reliable_value` is evaluated at doubling
  precisions until two evaluations agree to the digits asked for.
"""
from __future__ import annotations

from typing import Callable, Mapping, Optional

import mpmath

from sympy_extras.core._precision import ambient_precision, working_precision

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.evalf import floats_at, has_float_value, mpf_to_fraction, numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Application
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Float, ImaginaryUnit, Integer, Rational, dps_to_prec, number_from_fraction
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.complexes import Arg, Re
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Acoth, Asinh, Atanh
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import Acos, Acot, Asin, Atan

__all__ = ['reliable_form', 'reliable_value', 'reliable_complex', 'proved_zero', 'vanishes']

#: the seconds given to prove one hidden zero
_PROOF_SECONDS = 2.0
#: the time (seconds) of the check at a high precision of a value which is 0 at the doublings
_ZERO_CHECK_SECONDS = 4.0
#: the additional digits of the evaluations of a part which looks like a
#: rounding error
_MORE_DIGITS = (15, 30, 60)
#: the guard bits of every evaluation
_GUARD_BITS = 20
#: the doublings of the precision allowed for the final value
_DOUBLINGS = 2
#: the doublings of the precision of the floats of the values
#: (:func:`_value_at_floats`): their arithmetic in the substitution may
#: cancel, 216 bits for ``expand((x - 1)**20)`` at ``x = 1.001``
_FLOAT_DOUBLINGS = 3

_ANGULAR = (Log, Arg)
_INVERSE = (Asin, Acos, Atan, Acot, Asinh, Acosh, Atanh, Acoth)

#: the real and the imaginary part of a value
_Parts = tuple[mpmath.mpf, mpmath.mpf]


class _Undecided(Exception):
    """A sum without a significant digit which is not proved zero."""


def _number(e: Expr, prec: int) -> Optional[mpmath.mpc]:
    """The value of ``e`` at the working precision ``prec`` (bits), ``None``
    when it is not a finite number."""
    z = numeric_value(e, prec)
    if z is None or not mpmath.isfinite(z):
        return None
    return z


def _parts(e: Expr, digits: int) -> Optional[_Parts]:
    """The real and imaginary parts of the value with ``digits`` digits."""
    z = _number(e, dps_to_prec(digits) + _GUARD_BITS)
    if z is None:
        return None
    return mpmath.mpf(z.real), mpmath.mpf(z.imag)


def _size(x: mpmath.mpf) -> float:
    return float(abs(x))


def _is_function(node: Basic) -> bool:
    """A function application (SymPy's ``Function``, ``Piecewise`` among
    them)."""
    return isinstance(node, (Application, Piecewise))


def _noise(e: Expr, digits: int, scale: float, parts: _Parts,
           structural: tuple[bool, bool]) -> Optional[tuple[bool, bool]]:
    """Whether the real and the imaginary part of the value of ``e`` are
    rounding errors. A part is a suspect when it is not zero and
    negligible next to ``scale``, or zero while ``structural`` says that
    the terms have such a part; a suspect is a rounding error unless two
    evaluations at successive higher precisions agree on it (the
    imaginary part of ``I*(log(1 + 3*I) - log(1 - 3*I))``, which is zero,
    changes with the precision; a small part which is there,
    ``exp(-200) + I``, does not). ``None`` when a value at a higher
    precision cannot be computed."""
    threshold = 10.0**(-(digits * 3 // 5)) * scale
    suspects = [(part != 0 and _size(part) < threshold) or (part == 0 and has_part)
                for part, has_part in zip(parts, structural)]
    if not any(suspects):
        return False, False
    genuine = [False, False]
    previous = parts
    for more in _MORE_DIGITS:
        again = _parts(e, digits + more)
        if again is None:
            return None
        for k in (0, 1):
            if suspects[k] and not genuine[k]:
                first, second = previous[k], again[k]
                if first != 0 and second != 0 and _size(first - second) <= 1e-5 * _size(second):
                    genuine[k] = True
        if all(genuine[k] or not suspects[k] for k in (0, 1)):
            break
        previous = again
    return suspects[0] and not genuine[0], suspects[1] and not genuine[1]


def _has_foreign(e: Basic) -> bool:
    """Whether ``e`` contains a wrapped object of a foreign system (SymPy's
    ``CRootOf``, ...)."""
    return any(node._is_foreign_node() for node in preorder_traversal(e))


def _is_constant(e: Expr) -> bool:
    """Whether ``e`` is a number: the core's ``is_number``, or no symbol in
    an expression with wrapped foreign objects (whose ``is_number`` the
    core does not know)."""
    return e.is_number or (not e.free_symbols and _has_foreign(e))


def _foreign_minimal_polynomial_is_x(part: Expr) -> bool:
    """Whether the foreign system's minimal polynomial of ``part`` is ``x``
    (SymPy's ``minimal_polynomial`` knows ``CRootOf``, the native one
    does not); ``False`` when it cannot tell."""
    from sympy_extras.core.bridge import bridge
    if not bridge().available():
        # no foreign system: nothing to ask, and no limit set (a limit
        # without native prepares SymPy's tables, importing SymPy)
        return False
    x = Symbol('x')

    def foreign() -> bool:
        try:
            return bridge().minimal_polynomial(part, x) == x
        except Exception:
            # any error of the foreign system (not algebraic, not
            # implemented, not available) proves nothing
            return False

    return attempt(foreign, _PROOF_SECONDS) is True


def _proved_zero(part: Expr) -> bool:
    """Whether ``part`` is proved zero: by the core's ``is_zero`` (its
    ``is_positive`` and ``is_negative`` are not asked: with a hidden zero
    inside they would be guesses, sympy-extras#25), or, for an algebraic
    number without functions, by its minimal polynomial ``x`` (the step by
    which SymPy's ``is_zero`` decides such numbers; through the foreign
    system for a number with wrapped foreign objects)."""
    if part.is_zero is True:
        return True
    if part.is_zero is False or part.free_symbols:
        return False
    if _logarithms_of_rationals_cancel(part):
        return True
    if part.has(Application, Piecewise):
        return False
    from sympy_extras.polys.numberfields.minpoly import minimal_polynomial_coeffs
    from sympy_extras.polys.polyerrors import NotAlgebraic
    try:
        return minimal_polynomial_coeffs(part) == [1, 0]
    except (NotAlgebraic, NotImplementedError):
        return _has_foreign(part) and _foreign_minimal_polynomial_is_x(part)


def _logarithms_of_rationals_cancel(part: Expr) -> bool:
    """Whether ``part`` is a sum of rational multiples of logarithms of
    positive rational numbers whose exponents of each prime cancel (with no
    other term): zero, since the logarithms of the primes are linearly
    independent over the rationals (``log(3/7)/3 - log(2)/3 - log(3/14)/3``,
    which evaluates to exactly 0 at some precisions and to a rounding
    error at others)."""
    from fractions import Fraction
    from sympy_extras.ntheory.factor_ import factorint
    from sympy_extras.core.numbers import Rational as _Rational
    exponents: dict[int, Fraction] = {}
    terms = part.args if isinstance(part, Add) else (part,)
    found = False
    for term in terms:
        if not isinstance(term, Expr):
            return False
        coefficient, rest = term.as_coeff_Mul()
        if not (isinstance(coefficient, _Rational) and isinstance(rest, Log)):
            return False
        argument = rest.args[0]
        if not (isinstance(argument, _Rational) and argument.p > 0):
            return False
        found = True
        weight = Fraction(coefficient.p, coefficient.q)
        for prime, k in factorint(argument.p).items():
            exponents[prime] = exponents.get(prime, Fraction(0)) + weight*k
        for prime, k in factorint(argument.q).items():
            exponents[prime] = exponents.get(prime, Fraction(0)) - weight*k
    return found and all(e == 0 for e in exponents.values())


def _proved_real(node: Expr, real_part: mpmath.mpf, digits: int) -> Optional[Expr]:
    """The algebraic number ``node``, whose value has the real part
    ``real_part`` and an imaginary part which is a rounding error, as a
    real number when it is one: the rational number of a minimal
    polynomial of degree one, otherwise its real part ``Re(node)`` when
    its minimal polynomial (irreducible, so square-free, with
    rational coefficients, so its roots closed under conjugation) has
    exactly one root in the open square of half side ``10**(-digits/2)``
    times the size of the value about ``real_part``, counted exactly
    (:func:`~sympy_extras.polys.complexroots.dup_count_complex_roots`);
    ``node``, a root within the error of its value, is that root, which is
    its own conjugate. ``None`` when it cannot be told (functions in it,
    no minimal polynomial, a root on the boundary)."""
    if node.free_symbols or node.has(Application, Piecewise):
        return None
    from fractions import Fraction
    from sympy_extras.polys.complexroots import Rectangle, dup_count_complex_roots
    from sympy_extras.polys.numberfields.minpoly import minimal_polynomial_coeffs
    from sympy_extras.polys.polyerrors import NotAlgebraic
    try:
        coefficients = minimal_polynomial_coeffs(node)
    except (NotAlgebraic, NotImplementedError):
        return None
    if len(coefficients) == 2:
        return number_from_fraction(Fraction(-coefficients[1], coefficients[0]))
    centre = mpf_to_fraction(real_part)
    half = Fraction(1, 10**max(digits // 2, 5)) * max(Fraction(1), abs(centre))
    try:
        found = dup_count_complex_roots([Fraction(c) for c in coefficients],
                                        Rectangle(centre - half, centre + half, -half, half))
    except ValueError:
        return None
    return Re(node) if found == 1 else None


def proved_zero(e: Expr) -> bool:
    """Whether the number ``e`` is proved zero (the core's ``is_zero``, or
    the minimal polynomial ``x`` of an algebraic number); ``False`` when
    it is not or nothing proves it.

    >>> from sympy_extras.core import Add, sqrt
    >>> from sympy_extras._numeric import proved_zero
    >>> proved_zero(Add((1 + sqrt(2))**2, -2*sqrt(2), -3)), proved_zero(sqrt(2) - 1)
    (True, False)
    """
    return _proved_zero(e)


def vanishes(e: Expr) -> Optional[bool]:
    """Whether ``e`` is zero for every value of its symbols, the question a
    solver asks of a coefficient before it divides by it: ``True`` when it
    is proved (the core's ``is_zero``, or its ``equals(0)``: the simplified
    form, the minimal polynomial of an algebraic number), ``False`` when it
    is shown not to be (``is_zero``, or a value at a point of the symbols
    well above the noise at two precisions, so not identically zero),
    ``None`` when neither is shown within the time limit (a number with
    functions, ``cos(2*pi/9)``, goes to its minimal polynomial first). A
    coefficient which is zero without being written ``0``
    (sympy/sympy#32176 SL3, SL5, SL6) made the solvers divide by zero:
    ``-1/((1 + I)**2 - 2*I)`` was a root of ``((1 + I)**2 - 2*I)*x = 1``.

    >>> from sympy_extras.core import I, symbols
    >>> from sympy_extras.functions import cos, sin
    >>> from sympy_extras._numeric import vanishes
    >>> a = symbols('a')
    >>> vanishes((1 + I)**2 - 2*I), vanishes(sin(a)**2 + cos(a)**2 - 1), vanishes(2*sin(1)*cos(1) - sin(2))
    (True, True, True)
    >>> vanishes(a - 1), vanishes(sin(a)), vanishes(sin(1)**2 - cos(1)**2)
    (False, False, False)
    """
    if e == Integer(0):
        return True
    zero = e.is_zero
    if zero is not None:
        return zero
    from sympy_extras.settings import settings
    if e.is_number and e.has(Application) and not e.has(Piecewise):
        # (a polynomial in cos(2*pi/9), zero at a root of a cubic: its minimal polynomial decides it in
        # milliseconds, the simplification of equals, before its own minimal polynomial, in seconds; for
        # radicals alone, those of Cardano's formula, equals is the faster)
        algebraic = attempt(lambda: _algebraic_zero(e), settings.timeout, native=True)
        if algebraic is not None:
            return algebraic
    return attempt(lambda: e.equals(Integer(0)), settings.timeout, native=True)


def _algebraic_zero(e: Expr) -> Optional[bool]:
    """Whether the number ``e`` is zero: ``False`` for a value at two
    precisions well above the noise, otherwise by its minimal polynomial
    (``x`` for zero), ``None`` for a number which is not algebraic."""
    from sympy_extras.core.expr import _nonzero_at_a_point
    from sympy_extras.polys.numberfields.minpoly import minimal_polynomial_coeffs
    from sympy_extras.polys.polyerrors import NotAlgebraic
    if _nonzero_at_a_point(e):
        return False
    try:
        return minimal_polynomial_coeffs(e) == [1, 0]
    except (NotAlgebraic, NotImplementedError):
        return None


def _structural(terms: tuple[Expr, ...], digits: int) -> Optional[tuple[tuple[bool, bool], float]]:
    """Whether some term has a real part, and an imaginary part, which is
    not exactly zero, and the size of the largest term; ``None`` when a
    term has no value."""
    has_real, has_imaginary, scale = False, False, 0.0
    for term in terms:
        parts = _parts(term, digits)
        if parts is None:
            return None
        has_real = has_real or parts[0] != 0
        has_imaginary = has_imaginary or parts[1] != 0
        scale = max(scale, abs(complex(parts[0], parts[1])))
    return (has_real, has_imaginary), scale


def _resolved_sum(node: Add, digits: int) -> Expr:
    """The sum with its parts which are hidden zeros written 0."""
    parts = _parts(node, digits)
    if parts is None:
        return node
    found = _structural(node.args, digits)
    if found is None:
        raise _Undecided
    structural, scale = found
    noise = _noise(node, digits, scale, parts, structural)
    if noise is None:
        raise _Undecided
    if not any(noise):
        return node
    if parts[1] == 0 and node.is_extended_real:
        exact: tuple[Expr, Expr] = (node, Integer(0))
    else:
        if noise == (False, True):
            # (a real algebraic number written with complex radicals, Cardano's root of a cubic with three
            # real roots: its real part, whose value has no imaginary noise, or its rational value)
            real = attempt(lambda: _proved_real(node, parts[0], digits), _PROOF_SECONDS, native=True)
            if real is not None:
                return real
        split = attempt(lambda: node.as_real_imag(), _PROOF_SECONDS, native=True)
        if split is None:
            raise _Undecided
        exact = split
    kept: list[Expr] = []
    for noisy, part in zip(noise, exact):
        if noisy:
            proof: Callable[[], bool] = lambda: _proved_zero(part)
            if attempt(proof, _PROOF_SECONDS, native=True) is not True:
                raise _Undecided
            kept.append(Integer(0))
        else:
            kept.append(part)
    return add(kept[0], mul(ImaginaryUnit(), kept[1]))


def _on_a_cut(e: Expr, digits: int) -> bool:
    """Whether a constant argument of a logarithm, of a fractional power or
    of an inverse function in ``e`` has a part which is a rounding
    error and decides the branch: the imaginary part of the argument of a
    logarithm or of the base of a power whose real part is not clearly
    positive (or the real part when the imaginary one is not clearly
    there); any part for the inverse functions, whose cuts lie on both
    axes."""
    stack: list[Basic] = [e]
    # (each different subexpression once: the value of an elliptic
    # integral with a parameter has six occurrences of each)
    seen: set[Basic] = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(node.args)
        argument: Expr
        if isinstance(node, Pow):
            if node.exp.is_integer:
                continue
            argument, angular = node.base, True
        elif isinstance(node, _ANGULAR) and isinstance(node.args[0], Expr):
            argument, angular = node.args[0], True
        elif isinstance(node, _INVERSE) and isinstance(node.args[0], Expr):
            argument, angular = node.args[0], False
        else:
            continue
        if not _is_constant(argument) or isinstance(argument, Rational):
            continue
        parts = _parts(argument, digits)
        if parts is None:
            return True
        structural = (False, False)
        if isinstance(argument, Add):
            found = _structural(argument.args, digits)
            if found is None:
                return True
            structural = found[0]
        noise = _noise(argument, digits, _size(parts[0]) + _size(parts[1]), parts, structural)
        if noise is None:
            return True
        if not any(noise):
            continue
        if not angular or all(noise):
            return True
        if noise[1] and not parts[0] > 0:
            return True
        if noise[0] and parts[1] == 0:
            return True
    return False


def _walk(node: Expr, exposed: bool, digits: int, done: dict[tuple[Expr, bool], Optional[Expr]]) -> Expr:
    """``node`` with the constant sums under a function or a fractional
    power resolved (:func:`_resolved_sum`), rebuilt with the evaluating
    functions where an argument changed; each different subexpression
    once (``done``, by the node and whether it is ``exposed``: the sums
    of a value of four thousand nodes, six hundred of them different,
    were resolved at every occurrence, each with the numbers of all its
    terms). A subexpression which is left as it is is recorded as
    ``None``, and the node asked about is returned: an equal node which
    is another object would read as a change to the nodes above it."""
    if not node.args:
        return node
    key = (node, exposed)
    if key in done:
        known = done[key]
        return node if known is None else known
    inside = exposed or _is_function(node) or (isinstance(node, Pow) and not node.exp.is_integer)
    changed = False
    args: list[Basic] = []
    for argument in node.args:
        new = _walk(argument, inside, digits, done) if isinstance(argument, Expr) else argument
        changed = changed or new is not argument
        args.append(new)
    rebuilt = node
    if changed:
        evaluated = node._evaluated(tuple(args))
        if not isinstance(evaluated, Expr):
            raise TypeError("expected an expression, got %s" % (evaluated,))
        rebuilt = evaluated
    if exposed and isinstance(rebuilt, Add) and _is_constant(rebuilt):
        rebuilt = _resolved_sum(rebuilt, digits)
    done[key] = None if rebuilt is node else rebuilt
    return rebuilt


def reliable_form(e: Expr, digits: int = 20) -> Optional[Expr]:
    """The expression ``e`` with its constant sums which are exactly zero
    written 0, or ``None`` when the numerical value of a constant in it
    depends on a rounding error: a sum without a significant digit which
    is not proved zero, or an argument on a cut on a side which the
    rounding chooses.

    Only the sums under a function or a fractional power are looked at:
    a value which is itself zero (an area at the sample where the region
    is empty, ``asin(-1) + pi/2``) is a sum without a significant digit
    too, and harmless. The sums of an expression with floating point
    numbers are left alone (there is nothing exact to decide).

    Examples
    ========

    >>> from sympy_extras.core import sqrt
    >>> from sympy_extras.functions import Log, sin, cos
    >>> from sympy_extras._numeric import reliable_form
    >>> z = -6 + (-2 + sqrt(2))**2 + 4*sqrt(2)
    >>> reliable_form(Log(-2*sqrt(2) - 2*sqrt(z)))
    log(2*sqrt(2)) + I*pi
    >>> reliable_form(sqrt(sin(1)**2 + cos(1)**2 - 1) + 1) is None
    True
    >>> reliable_form(sin(1)**2 + cos(1)**2 - 1) is None
    False
    """
    try:
        resolved = e if e.has(Float) else _walk(e, False, digits, {})
        if _on_a_cut(resolved, digits):
            return None
    except (_Undecided, RecursionError, TypeError, ValueError, ArithmeticError):
        # a value which cannot be computed (a hypergeometric series at a
        # pole) is not reliable either
        return None
    return resolved


def _float(x: mpmath.mpf, prec: int) -> Float:
    return Float(number_from_fraction(mpf_to_fraction(x)), precision=prec)


def _as_expr(z: mpmath.mpc, prec: int) -> Expr:
    """``z`` as ``re + im*I`` with floats of precision ``prec`` (a real
    float alone when the imaginary part is zero)."""
    with working_precision(prec):
        real, imaginary = mpmath.mpf(z.real), mpmath.mpf(z.imag)
    if imaginary == 0:
        return _float(real, prec)
    term = mul(_float(imaginary, prec), ImaginaryUnit())
    if real == 0:
        return term
    return add(_float(real, prec), term)


def _accurate(e: Expr, digits: int) -> Optional[mpmath.mpc]:
    """The value of ``e`` to ``digits`` digits: evaluated at doubling
    precisions until two evaluations agree (the last one when they never
    do, a value without significant digits, as SymPy's ``evalf`` returns
    it); ``None`` when it is not a finite number. Two zeros alone do not
    agree: a zero which is not proved is a value whose digits all cancelled
    at both precisions, and the true value may be below them
    (``log(1 + 10**-100)``, whose argument rounds to 1, was 0 and a check
    comparing it with another zero could miss a wrong result). It is
    evaluated again at :data:`_ZERO_CHECK_BITS` bits at least: a zero there
    too is taken (the residuals of the checks which cancel exactly), another
    value is confirmed at twice that precision or is ``None``."""
    target = dps_to_prec(digits)
    # (at least the size of the exact rationals: 1 + 10**-100 rounds to 1 below 333 bits, and the two first
    # evaluations of log(1 + 10**-100) - 10**-100 agreed on -10**-100, not on -5.0e-201)
    prec = max(target, _rational_bits(e)) + _GUARD_BITS
    value = _number(e, prec)
    if value is None:
        return None
    for _ in range(_DOUBLINGS):
        prec *= 2
        again = _number(e, prec)
        if again is None:
            return None
        if again == 0 and value == 0:
            # (the proof within a time limit: the minimal polynomial of the residual of an antiderivative
            # with parameters at sample values did not end, (bp + t)**(-ap) in meijerint)
            if attempt(lambda: _proved_zero(e), _PROOF_SECONDS, native=True) is True:
                return again
            # (within a time limit too, then 0 as before the check: a Meijer G-function at 1024 bits and
            # more took minutes, the residuals of meijerint's antiderivatives of x**(1/4)*log(x))
            expired = [False]
            checked = attempt(lambda: _zero_at_a_high_precision(e, prec, target), _ZERO_CHECK_SECONDS,
                              native=True, on_expiry=lambda: expired.__setitem__(0, True))
            return again if expired[0] else checked
        # (the difference is rounded to the precision of the process,
        # which another thread must not be changing meanwhile)
        with ambient_precision():
            agree = abs(again - value) <= mpmath.ldexp(abs(again), 4 - target)
        if agree:
            return again
        value = again
    return value


#: the largest starting precision (bits) set by the size of the rationals of an expression
_RATIONAL_BITS_CAP = 4096


def _rational_bits(e: Expr) -> int:
    """The bit size of the largest numerator or denominator of the exact
    rationals of ``e``, at most :data:`_RATIONAL_BITS_CAP`: the precision
    below which they are rounded."""
    from sympy_extras.core.numbers import Rational as _Rational
    size = 0
    for r in e.atoms(_Rational):
        if isinstance(r, _Rational):
            size = max(size, abs(r.p).bit_length(), r.q.bit_length())
    return min(size, _RATIONAL_BITS_CAP)


#: the precision (bits) at which a value which is 0 at the doublings is evaluated again
_ZERO_CHECK_BITS = 1024


def _zero_at_a_high_precision(e: Expr, prec: int, target: int) -> Optional[mpmath.mpc]:
    """The value of ``e``, 0 at the precision ``prec`` and at half of it,
    at :data:`_ZERO_CHECK_BITS` bits at least: 0 when it is 0 there too or
    below ``2**(-bits/2)`` there and at twice the precision (the rounding
    errors of a sum which is 0: the derivative of an antiderivative less
    the integrand), the value when it is confirmed at twice the precision,
    ``None`` otherwise."""
    deep = max(4 * prec, _ZERO_CHECK_BITS)
    value = _number(e, deep)
    if value is None or value == 0:
        return value
    again = _number(e, 2 * deep)
    if again is None:
        return None
    with ambient_precision():
        agree = abs(again - value) <= mpmath.ldexp(abs(again), 4 - target)
        noise = mpmath.ldexp(1, -deep // 2)
        negligible = abs(value) < noise and abs(again) < noise
    if agree:
        return again
    return mpmath.mpc(0) if negligible else None


def _substituted(e: Basic, rule: dict[Basic, Basic], done: dict[Basic, Basic]) -> Basic:
    """``e._xreplace_evaluated(rule)``, each different subexpression
    substituted once (``done``): the value of an elliptic integral with
    a parameter is a tree of four thousand nodes, six hundred of them
    different, and its check against a quadrature substitutes each
    sample of the parameter in it. The classes with a substitution of
    their own (``Piecewise``, the roots) keep it, but for the sums over
    the roots, which stay nodes (taken at their numerical roots).

    >>> from sympy_extras.core import Integer, sqrt, symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras._numeric import _substituted
    >>> x = symbols('x')
    >>> _substituted(sqrt(x) + log(sqrt(x) + 1)/sqrt(x), {x: Integer(4)}, {})
    log(3)/2 + 2
    >>> from sympy_extras.functions import Piecewise
    >>> _substituted(Piecewise((1/(x - 4), x > 5), (sqrt(x), True)), {x: Integer(4)}, {})
    2
    """
    if e in rule:
        return rule[e]
    if not e.args:
        return e
    if isinstance(e, Piecewise):
        # the cases which the conditions leave, by the substitution of
        # the class (the conditions first), each different subexpression
        # of their values once too (the bug: a value which holds off an
        # isolated point of its cell, the one case of a Piecewise, was
        # substituted occurrence by occurrence, half a second a sample)
        reached = e._reachable(lambda part: _substituted(part, rule, done), True)
        return e._xreplace_evaluated(rule) if reached is None else reached
    from sympy_extras.polys.rootoftools import RootSum
    if isinstance(e, RootSum):
        # the sum is taken at its numerical roots: the substitution of the
        # class writes it in the coefficients, which took a minute a sample
        # on a sum of degree eight over nested radicals (the derivative of
        # Trager's antiderivative of sqrt(1 - sqrt(x))/(x**2 - 1))
        return e.substituted_node(lambda part: _substituted(part, rule, done))
    if type(e)._xreplace_evaluated is not Basic._xreplace_evaluated:
        return e._xreplace_evaluated(rule)
    found = done.get(e)
    if found is None:
        args = tuple([_substituted(arg, rule, done) for arg in e.args])
        found = e if all(u is v for u, v in zip(args, e.args)) else e._evaluated(args)
        done[e] = found
    return found


def reliable_value(e: Expr, digits: int, values: Optional[Mapping[Symbol, Expr]] = None) -> Optional[Expr]:
    """The numerical value with ``digits`` digits of ``e`` at the
    ``values`` of its symbols, or ``None`` when it depends on a rounding
    error (see :func:`reliable_form`) or is not a finite number. The
    hidden zeros are written 0 before the substitution too, which
    evaluates the functions again (the logarithm of a sum with a hidden
    zero inside can evaluate to the wrong branch).

    Examples
    ========

    >>> from sympy_extras.core import Integer, sqrt, symbols
    >>> from sympy_extras.functions import Log, sin, cos, log
    >>> from sympy_extras._numeric import reliable_value
    >>> x = symbols('x')
    >>> z = -6 + (-2 + sqrt(2))**2 + 4*sqrt(2)
    >>> reliable_value(Log(-2*sqrt(2) - 2*sqrt(z)), 15)
    1.03972077083992 + 3.14159265358979*I
    >>> reliable_value(Log(-x - sqrt(z)), 15, {x: Integer(2)})
    0.693147180559945 + 3.14159265358979*I
    >>> reliable_value(log(-1 - sqrt(sin(1)**2 + cos(1)**2 - 1)), 15) is None
    True
    """
    form = reliable_form(e, digits)
    if form is not None and values and has_float_value(values):
        # a float denotes an exact binary number, but the substitution
        # evaluates, at the precision of the floats: the cancellation of
        # their arithmetic was invisible to the doublings of the precision
        # (expand((x - 1)**20) at Float('1.001', 30) was -7.75e-26 for 1.0e-60)
        try:
            z = _value_at_floats(form, values, digits)
        except (RecursionError, TypeError, ValueError, ArithmeticError):
            return None
        return None if z is None else _as_expr(z, dps_to_prec(digits))
    if form is not None and values:
        rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
        substituted = _substituted_or_none(form, rule)
        if substituted is None:
            return None
        form = reliable_form(substituted, digits)
    if form is None or form.free_symbols:
        return None
    try:
        z = _accurate(form, digits)
    except (RecursionError, TypeError, ValueError, ArithmeticError):
        return None
    if z is None:
        return None
    return _as_expr(z, dps_to_prec(digits))


def _value_at_floats(symbolic: Expr, values: Mapping[Symbol, Expr], digits: int) -> Optional[mpmath.mpc]:
    """The value to ``digits`` digits of ``symbolic`` at the ``values``,
    which contain floats: substituted with their floats at the working
    precision, doubled until two values agree (as :func:`_accurate`, with
    :data:`_FLOAT_DOUBLINGS` doublings). A float denotes an exact binary
    number, but the substitution evaluates, and its arithmetic at a
    precision too low (``x**20`` at ``x = 1.001``, whose sum cancels)
    gives values of no significant digit, zero or on a pole: a pass
    without a value is passed over, two zeros do not agree. ``None`` when
    the last substitution has a constant on a cut (:func:`reliable_form`)
    or no value."""
    target = dps_to_prec(digits)
    prec = target + _GUARD_BITS
    value: Optional[mpmath.mpc] = None
    last: Optional[Expr] = None
    for _ in range(_FLOAT_DOUBLINGS + 1):
        substituted = _substituted_or_none(symbolic, {s: floats_at(v, prec) for s, v in values.items()})
        if substituted is None or substituted.free_symbols:
            return None
        last = substituted
        again = _number(substituted, prec)
        prec *= 2
        if again is None:
            value = None
            continue
        if value is not None and value != 0 and again != 0:
            with ambient_precision():
                agree = abs(again - value) <= mpmath.ldexp(abs(again), 4 - target)
            if agree:
                value = again
                break
        value = again
    if last is None or reliable_form(last, digits) is None:
        return None
    return value


def _substituted_or_none(e: Expr, rule: dict[Basic, Basic]) -> Optional[Expr]:
    """:func:`_substituted` as an expression, ``None`` when it fails or is
    not an expression."""
    try:
        substituted = _substituted(e, rule, {})
    except (RecursionError, TypeError, ValueError, ArithmeticError):
        return None
    return substituted if isinstance(substituted, Expr) else None


def reliable_complex(e: Expr, digits: int, values: Optional[Mapping[Symbol, Expr]] = None) -> Optional[complex]:
    """:func:`reliable_value` as a Python complex number, ``None`` when it
    is not reliable or does not fit in a float.

    >>> from sympy_extras.core import Integer, sqrt, symbols
    >>> from sympy_extras._numeric import reliable_complex
    >>> x = symbols('x')
    >>> reliable_complex(sqrt(x), 15, {x: Integer(-4)})
    2j
    """
    value = reliable_value(e, digits, values)
    if value is None:
        return None
    z = numeric_value(value, dps_to_prec(digits) + _GUARD_BITS)
    if z is None:
        return None
    try:
        return complex(z)
    except (TypeError, ValueError, OverflowError):
        return None
