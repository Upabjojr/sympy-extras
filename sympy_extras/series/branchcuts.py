"""Limits of special functions at a point of a branch cut, from the side
on which the function is not continuous.

The series and the substitutions of the limit algorithm take the value at
the limit of the argument. On a cut this is the limit from one side of it
only: ``expint(1, -1 - I*x)`` tends to ``conjugate(expint(1, -1))`` as
``x -> 0+``, and ``expint(1, -1)`` is the limit of ``expint(1, -1 + I*x)``.
The powers, the logarithm and the inverse functions have their own rules
(``_eval_as_leading_term`` with the direction); this module is for the
others, told by their values next to the point, and for the powers and
logarithms inside another function, which substitutes the point in its
argument: ``sin(sqrt(-1 - I*x))`` is ``-sin(I*sqrt(1 + I*x))`` for a
small ``x > 0``.

>>> from sympy_extras.core import I, Symbol
>>> from sympy_extras.core.limits import limit
>>> from sympy_extras.functions import elliptic_k
>>> x = Symbol('x')
>>> limit(elliptic_k(2 - I*x), x, 0), limit(elliptic_k(2 + I*x), x, 0)
(elliptic_k(2), conjugate(elliptic_k(2)))
"""
from __future__ import annotations

from typing import Optional

import mpmath

from sympy_extras.core._precision import working_precision
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.limits import Limit
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import ComplexInfinity, Exp1, I, Infinity, Integer, NaN, NegativeInfinity, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['contradicted', 'jumps_on_cuts', 'limit_on_cut']

#: the bits of the values compared
_PREC = 160


def _inside_functions(e: Expr, z: Symbol) -> set[Basic]:
    """The nodes with ``z`` which lie in an argument of a function or in
    an exponent of ``e``."""
    from sympy_extras.functions.special.hyper import Hyper
    found: set[Basic] = set()

    def visit(node: Basic, inside: bool) -> None:
        if not node.has(z):
            return
        if inside:
            found.add(node)
        for k, a in enumerate(node.args):
            visit(a, inside or isinstance(node, (DefinedFunction, Hyper)) or (isinstance(node, Pow) and k == 1))

    visit(e, False)
    return found


def _side(base: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[int]:
    """1 when ``base`` tends to a negative number from the upper half
    plane, -1 from the lower one; ``None`` otherwise or when not known."""
    from sympy_extras.functions.elementary.complexes import im
    if z0.is_infinite is not False or as_expr(base.subs(z, Dummy('x', real=True))).is_extended_real is True:
        return None
    at = as_expr(base.subs(z, z0))
    if at.is_extended_negative is not True or at.is_finite is False:
        return None
    t = Dummy('t', positive=True)
    moved = as_expr(base.subs(z, z0 + t if dir == '+' else z0 - t))
    try:
        c = im((moved - at).as_leading_term(t).as_coeff_exponent(t)[0])
    except (NotImplementedError, ValueError, PoleError):
        c = Integer(0)
    if c.is_positive is True:
        return 1
    if c.is_negative is True:
        return -1
    signs: set[int] = set()
    for digits in (6, 9, 12):
        there = number_near(moved, t, 1/Integer(10)**digits)
        if there is None or abs(there.imag) < mpmath.mpf(10)**-40*(1 + abs(there)):
            return None
        signs.add(1 if there.imag > 0 else -1)
    return signs.pop() if len(signs) == 1 else None


def _continued(e: Expr, z: Symbol, z0: Expr, dir: str) -> Expr:
    """``e`` with the logarithms and the powers of a base on its way to a
    negative number from one side, where they lie inside a function,
    written by the opposite base: ``log(u) = log(-u) +- I*pi`` and ``u**a
    = exp(+-I*pi*a)*(-u)**a`` in the half planes ``im(u) > 0`` and ``im(u)
    < 0``."""
    from sympy_extras.functions.elementary.exponential import Log, exp, log
    for _ in range(4):
        rules: dict[Basic, Basic] = {}
        for node in _inside_functions(e, z):
            if isinstance(node, Log) and len(node.args) == 1 and isinstance(node.args[0], Expr):
                side = _side(node.args[0], z, z0, dir)
                if side is not None:
                    rules[node] = log((-node.args[0]).expand()) + side*I*pi
            elif isinstance(node, Pow) and node.exp.is_integer is not True and node.base.has(z):
                side = _side(node.base, z, z0, dir)
                if side is not None:
                    rules[node] = exp(side*I*pi*node.exp)*(-node.base).expand()**node.exp
        # (the innermost ones first: the others are looked at again)
        rules = {node: value for node, value in rules.items()
                 if not any(other != node and node.has(other) for other in rules)}
        if not rules:
            return e
        e = as_expr(e._xreplace_evaluated(rules))
    return e


def _candidates(e: Expr, z: Symbol) -> list[Expr]:
    """The nodes of ``e`` with a cut which no rule of the series knows (the
    inverse functions inside another function too) and with an argument
    which is not real for a real ``z``."""
    from sympy_extras.functions.elementary.complexes import Arg
    from sympy_extras.functions.elementary.exponential import LambertW
    from sympy_extras.functions.elementary.hyperbolic import Acosh, Acoth, Acsch, Asech, Asinh, Atanh
    from sympy_extras.functions.elementary.trigonometric import Acos, Acot, Acsc, Asec, Asin, Atan
    from sympy_extras.functions.special.error_functions import LiNode
    from sympy_extras.functions.special.hyper import Hyper
    inverse = (Acos, Acosh, Acot, Acoth, Acsc, Acsch, Asec, Asech, Asin, Asinh, Atan, Atanh)
    inside = _inside_functions(e, z) if e.has(*inverse) else set()
    real = Dummy('x', real=True)
    found: list[Expr] = []
    for node in e.atoms(DefinedFunction) | e.atoms(Hyper):
        if not isinstance(node, (DefinedFunction, Hyper)) or not node.has(z):
            continue
        if not isinstance(node, (Arg, LambertW)) and '.special.' not in type(node).__module__ \
                and not (isinstance(node, inverse) and node in inside):
            continue
        moving = [a for a in node.args if isinstance(a, Expr) and a.has(z)]
        # (li, with the value 0 at 0, tends to +-I*pi there but on the cut (0, 1); real arguments too)
        if not isinstance(node, LiNode) and all(as_expr(a.subs(z, real)).is_extended_real is True for a in moving):
            continue
        found.append(node)
    return sorted(found, key=lambda node: (node.count_ops(), str(node)))


def _number(e: Expr) -> Optional[mpmath.mpc]:
    # (the precision is set here too: some functions of mpmath round their value to the one in use)
    with working_precision(_PREC):
        try:
            value = numeric_value(e, _PREC)
        except (ValueError, ZeroDivisionError, OverflowError, NotImplementedError, TypeError):
            return None
        return None if value is None or not mpmath.isfinite(value) else mpmath.mpc(value)


def number_near(e: Expr, z: Symbol, point: Expr) -> Optional[mpmath.mpc]:
    """The value of ``e`` at ``point``; ``None`` when it has a large exact
    power or root there (``(1 + I*x)**(1/x)`` at ``10**-24``, and
    ``Abs(sin(n)/n)**(1/n)``, for which it looked for exact roots)."""
    for node in e.atoms(Pow):
        if isinstance(node, Pow) and node.exp.has(z) and not isinstance(node.base, Exp1):
            exponent = _number(as_expr(node.exp.subs(z, point)))
            if exponent is None or not 0.01 < abs(exponent) < 100:
                return None
    try:
        return _number(as_expr(e.subs(z, point)))
    except (RecursionError, ValueError, ZeroDivisionError):
        # (mpmath's lower incomplete gamma function at -1, in subfactorial(n)/factorial(n), calls itself without end)
        return None


def _real(a: Basic) -> bool:
    return a.is_extended_real is True if isinstance(a, Expr) else all(_real(b) for b in a.args)


def _value_at_cut(node: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[tuple[Expr, bool]]:
    """The limit of ``node`` and whether it is proved (``False``: there is
    a jump and the limit is not known) when its value at the limits of its
    arguments is not its limit; ``None`` when no jump is seen."""
    from sympy_extras.functions.elementary.complexes import Arg, conjugate
    from sympy_extras.functions.special.error_functions import ChiNode, CiNode, EiNode, LiNode
    args: list[Basic] = []
    for a in node.args:
        if not isinstance(a, Expr):
            if a.has(z) or a.free_symbols:
                return None
            args.append(a)  # (the parameters of a hypergeometric function)
            continue
        try:
            at = Limit(a, z, z0, dir).doit(deep=False) if a.has(z) else a
        except (NotImplementedError, ValueError, PoleError):
            return None
        if not at.is_number or at.has(Limit) or (
                at.is_finite is False and not (isinstance(node, (ChiNode, CiNode, EiNode)) and isinstance(at, NegativeInfinity))):
            return None
        args.append(at)
    value = as_expr(node._evaluated(tuple(args)))
    here = _number(value)
    if here is None:
        return None
    near: list[mpmath.mpc] = []
    for digits in (12, 24):
        step = Integer(10)**digits
        point: Expr
        if isinstance(z0, (Infinity, NegativeInfinity)):
            point = step if isinstance(z0, Infinity) else -step
        else:
            point = z0 + 1/step if dir == '+' else z0 - 1/step
        there = number_near(node, z, point)
        if there is None:
            return None
        near.append(there)
    with working_precision(_PREC):
        def tends_to(target: mpmath.mpc) -> bool:
            first, second = abs(near[0] - target), abs(near[1] - target)
            return bool(second < mpmath.mpf(10)**-4*(1 + abs(target)) and (second < first/8 or second < 1e-30))

        if tends_to(here):
            return None
        if tends_to(mpmath.conj(here)) and all(_real(a) for a in args):
            # (Schwarz' reflection, the other arguments being real)
            return conjugate(value), True
        if tends_to(-mpmath.conj(here)) and len(args) == 1 \
                and isinstance(args[0], Expr) and _real((I*args[0]).expand()):
            # (an odd function on the imaginary axis: atan, asinh, acot, acsch)
            return -conjugate(value), True
        if isinstance(node, Arg) and tends_to(-here):
            return -value, True
        if isinstance(node, (EiNode, LiNode)):
            # real on the cut, the mean of its two limits
            for side in (1, -1):
                if tends_to(here + side*mpmath.pi*1j):
                    return value + side*I*pi, True
        jump = abs(near[1] - here) > mpmath.mpf(10)**-3*(1 + abs(here)) and abs(near[1] - near[0]) < abs(near[1] - here)/1e4
    return (value, False) if jump else None


def jumps_on_cuts(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[dict[Expr, tuple[Expr, bool]]]:
    """The functions of ``e`` whose limit is not their value, with
    :func:`_value_at_cut`; ``None`` when there are none."""
    found: dict[Expr, tuple[Expr, bool]] = {}
    for node in _candidates(e, z):
        value = _value_at_cut(node, z, z0, dir)
        if value is not None:
            found[node] = value
    return found or None


def limit_on_cut(e: Expr, z: Symbol, z0: Expr, dir: str) -> Optional[Expr]:
    """The limit of ``e`` when some function of it jumps on its cut: with
    a symbol in the place of each such function, then its limit; the
    unevaluated ``Limit`` when this is not a finite value which depends
    continuously on it (a pole, a cancellation which needs the next term
    of the function). ``None`` when no function jumps."""
    continued = _continued(e, z, z0, dir)
    jumps = jumps_on_cuts(continued, z, z0, dir)
    if jumps is None:
        if continued == e:
            return None
        try:
            found = Limit(continued, z, z0, dir).doit(deep=False)
        except (NotImplementedError, ValueError, PoleError):
            found = Limit(e, z, z0, dir)
        return Limit(e, z, z0, dir) if found.has(Limit) else found
    unevaluated = Limit(e, z, z0, dir)
    rules: dict[Basic, Basic] = {}
    back: dict[Expr, Expr] = {}
    for node, (value, known) in jumps.items():
        if not known:
            return unevaluated
        symbol = Dummy('c', zero=False)
        rules[node] = symbol
        back[symbol] = value
    moved = as_expr(continued._xreplace_evaluated(rules))
    try:
        found = Limit(moved, z, z0, dir).doit(deep=False)
    except (NotImplementedError, ValueError, PoleError):
        return unevaluated
    if found.has(Limit, NaN) or found.has(z):
        return unevaluated
    if found.has(Infinity, NegativeInfinity, ComplexInfinity) and found.has(*back):
        # (an infinity whatever the value, log(x) + c, is the limit; its direction is known for a factor only)
        factors = Mul.make_args(moved)
        if not all(symbol in factors or not moved.has(symbol) for symbol in back) \
                or any(value.is_zero is not False and _is_small(value) for value in back.values()):
            return unevaluated
    return as_expr(found._xreplace_evaluated({symbol: value for symbol, value in back.items()}))


def _is_small(value: Expr) -> bool:
    number = _number(value)
    return number is None or abs(number) < mpmath.mpf(10)**-20


#: the functions whose expansions where the argument goes to an infinity are used, for all directions, and the
#: incomplete gamma functions (for lowergamma(n, -1) mpmath needs a minute to find no value)
_WITH_EXPANSION = frozenset({'Beta', 'Binomial', 'DiGamma', 'Factorial', 'Gamma', 'LogGamma', 'LowerGamma', 'PolyGamma',
                             'TriGamma', 'UpperGamma'})


def contradicted(e: Expr, found: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    """Whether the values of ``e`` on the way to ``z0`` go away from the
    limit ``found``, for an ``e`` with a function which has no expansion
    where its argument goes to an infinity: the algorithm takes it for a
    constant there, and the limits of ``x*lucas(-1/x)``,
    ``exp(-1/x)*catalan(1/x)`` and ``exp(-1/x)*airybi(1/x)`` at 0 were 0."""
    infinite = isinstance(z0, (Infinity, NegativeInfinity))
    if e.free_symbols != {z} or not (infinite or z0.is_number):
        return False
    if not any(isinstance(node, DefinedFunction) and type(node).__name__ not in _WITH_EXPANSION
               and type(node).__module__.startswith(('sympy_extras.functions.special',
                                                     'sympy_extras.functions.combinatorial'))
               and any(isinstance(a, Expr) and a.has(z) and (
                   infinite or as_expr(a.subs(z, z0)).has(Infinity, NegativeInfinity, ComplexInfinity))
                   for a in node.args) for node in e.atoms(DefinedFunction)):
        return False
    values: list[mpmath.mpc] = []
    # (of different phases modulo 2 and 4: lucas and zeta oscillate at -oo)
    for distance in (Integer(307)/10, Integer(1003)/10, Integer(3027)/10, Integer(10004)/10):
        point: Expr
        if infinite:
            point = distance if isinstance(z0, Infinity) else -distance
        else:
            point = z0 + 1/distance if dir == '+' else z0 - 1/distance
        value = number_near(e, z, point)
        if value is None:
            return False
        values.append(value)
    if isinstance(found, (Infinity, NegativeInfinity)):
        sign = 1 if isinstance(found, Infinity) else -1
        reals = [sign*value.real for value in values]
        sizes = [abs(value) for value in values]
        sideways = sizes[3] > 1000 and sizes[3] > 1000*abs(reals[3])  # (erfc(sqrt(-1/x)) + 1/x)
        return sideways or sizes[3] < min(1, sizes[1]/2) or min(reals[2], reals[3]) < -1000
    limit_value = _number(found)
    if limit_value is None:
        return False
    errors = [abs(value - limit_value) for value in values]
    return bool(errors[3] > 1 + abs(limit_value) and errors[3] > 10*errors[1])
