"""The series expansion of an expression: ``series`` and ``lseries``.

``series(e, x, x0, n, dir)`` is the expansion of ``e`` at ``x = x0`` up to
``O((x - x0)**n, (x, x0))``: the point is moved to zero from the right
(``x0 + x`` from the right, ``x0 - x`` from the left, ``1/x`` at infinity),
the variable is made positive, and the ``_eval_nseries`` of the classes
expand the tree up to the order asked for, asking for more terms when an
expansion returns fewer; ``lseries`` gives the terms one by one. These are
the methods ``series`` and ``lseries`` of ``Expr``.

References
==========

.. [1] SymPy Development Team, *SymPy documentation: series*,
       https://docs.sympy.org/latest/modules/series/series.html
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/core/expr.py (Expr.series) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the generator of n=None is the separate lseries; the
# asymptotic series is still SymPy's (through the conversion).
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from typing import Iterator, Optional

from .parameters import evaluating
from .basic import Basic
from .coreerrors import PoleError, UnknownSignError
from .expr import Expr
from .numbers import Float, Integer
from .symbol import Dummy, Symbol

__all__ = ['series', 'lseries', 'aseries']


def _is_zero_number(e: Expr) -> bool:
    """SymPy's falsity of an expression: a number equal to zero."""
    return e.is_Number and e == 0


def _less(a: Expr, b: Expr) -> bool:
    """``a < b`` of SymPy for numbers (``TypeError`` when undecided)."""
    from .add import add
    from .mul import mul
    answer = add(a, mul(Integer(-1), b)).is_extended_negative
    if answer is None:
        raise TypeError("cannot determine truth value of %s < %s" % (a, b))
    return answer


def _direction(x0: Expr, dir: str, cdir: Expr) -> tuple[str, Expr]:
    """SymPy's normalisation of the direction: ``dir`` from a nonzero
    ``cdir``, ``cdir`` from ``dir`` (from the sign of an infinite point),
    then ``cdir/abs(cdir)``."""
    from sympy_extras.functions.elementary.complexes import abs_, im, sign
    if len(dir) != 1 or dir not in '+-':
        raise ValueError("Dir must be '+' or '-'")
    if cdir.is_zero is not True:
        if cdir.is_real is True:
            dir = '+' if cdir.is_positive is True else '-'
        else:
            dir = '+' if im(cdir).is_positive is True else '-'
    else:
        if not _is_zero_number(x0) and x0.is_infinite is True:
            cdir = sign(x0).simplify()
        elif dir == '+':
            cdir = Integer(1)
        elif dir == '-':
            cdir = Integer(-1)
        elif cdir == Integer(0):
            cdir = Integer(1)
    return dir, cdir / abs_(cdir)


def _variable(e: Expr, x: Optional[Symbol]) -> Optional[Symbol]:
    """The variable of the series (the only free symbol when not given);
    ``None`` when ``e`` is free of it."""
    if x is None:
        syms = e.free_symbols
        if not syms:
            return None
        if len(syms) > 1:
            raise ValueError('x must be given for multivariate functions.')
        x = next(iter(syms))
    if x not in e.free_symbols:
        return None
    return x


def _exact_value(x0: Float) -> Expr:
    """The rational number a float stands for (its exact binary value)."""
    from .numbers import Rational
    value = x0.exact_value()
    if value is None:
        return x0
    return Rational(value.numerator, value.denominator)


def _with_rounded_coefficients(s: Expr, x: Symbol, x0: Float) -> Expr:
    """The series ``s`` in ``x`` computed at the exact value of the float
    ``x0``, its coefficients with fractions or floats evaluated to the
    precision of ``x0``.

    A series at a floating-point point is the series at the rational number
    the float stands for: in floating-point arithmetic a leading term which
    cancels exactly leaves a rounding error, and the terms after it were
    lost (``log(x/(1 - x))`` at ``0.491`` was ``-0.036 + O((x - 0.491)**2)``,
    since ``(x + 0.491)/((0.509 - x)*0.9646...) - 1`` had the constant term
    ``2.2e-16``; sympy/sympy#18842). See docs/conventions.md, "Series at a
    floating-point point"."""
    from .add import Add, add
    from .mul import mul
    from .numbers import Rational, prec_to_dps
    from .order import Order
    o = s.getO()
    dps = prec_to_dps(x0._prec)
    terms: list[Expr] = []
    for term in Add.make_args(s.removeO()):
        c, rest = term.as_independent(x, as_Add=False)
        # (a coefficient without fractions, I*pi from log(x - 0.1) at 0.1 from the left, is kept as the
        # floating-point arithmetic kept it)
        if any(isinstance(a, Float) or (isinstance(a, Rational) and not isinstance(a, Integer))
               for a in c.atoms(Rational, Float)):
            c = c.evalf(dps)
        terms.append(mul(c, rest))
    rounded = add(*terms)
    return add(rounded, o) if isinstance(o, Order) else rounded


def _in_the_variable(s: Expr, x: Symbol, value: Expr) -> Expr:
    """The series ``s`` with ``value`` for the positive ``x`` it was found
    with. The ends of bounds must be real, which ``value`` need not be known
    to be: ``AccumBounds(x, x + 1)``, the series of ``ceiling(x)`` at ``oo``,
    is written ``x + AccumBounds(0, 1)`` then, as that of ``ceiling(1/x)`` at 0
    is (it raised ``ValueError``)."""
    from .accumbounds import AccumBounds
    from .add import add
    try:
        return s.subs(x, value)
    except ValueError:
        rules: dict[Basic, Basic] = {}
        for node in s.atoms(AccumBounds):
            if isinstance(node, AccumBounds) and node.has(x):
                width = (node.max - node.min).expand()
                if width.has(x):
                    raise
                rules[node] = add(node.min, AccumBounds(Integer(0), width))
        if not rules:
            raise
        return _as_expr(s._xreplace_evaluated(rules)).subs(x, value)


@evaluating
def series(e: Expr, x: Optional[Symbol], x0: Expr, n: int, dir: str, logx: Optional[Expr], cdir: Expr) -> Expr:
    """The series of ``e`` at ``x = x0`` up to ``O((x - x0)**n, (x, x0))``
    (``Expr.series``).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.core.series import series
    >>> from sympy_extras.functions import sin
    >>> x = Symbol('x')
    >>> series(sin(x)/x, x, Integer(0), 4, '+', None, Integer(0))
    1 - x**2/6 + O(x**4)
    >>> series(1/(x + 1), x, oo, 3, '+', None, Integer(0))
    -1/x**2 + 1/x + O(x**(-3), (x, oo))

    A symbol declared negative is expanded as a plain one (the expression
    is already written with what its sign gave); an exponential whose
    exponent goes to ``-oo`` more slowly than a power is ``x**c*exp(r)``
    expanded or the function itself, not ``O(x**n)``; the series of
    ``sign`` of a complex argument is that of ``z/abs(z)`` (see
    docs/conventions.md, "Branches, signs and symbolic exponents in
    series").

    >>> xn = Symbol('xn', negative=True)
    >>> from sympy_extras.functions import sqrt
    >>> series(sqrt(xn**2 + 1), xn, -oo, 3, '+', None, Integer(0))
    -1/(2*xn) - xn + O(-1/xn**3, (xn, -oo))
    """
    from .order import Order, order
    from .power import pow
    v = _variable(e, x)
    if v is None:
        return e
    x = v
    if n < 0:
        raise ValueError("Number of terms should be nonnegative")
    if x.is_nonpositive is True and x.is_zero is not True:
        # the substitutions below (x -> -x, x -> -1/x, x -> x0 + x) keep the symbol, which tends to 0 from the
        # right after them: a negative symbol would make sqrt(x**2) -x there, and the series of
        # sqrt(x**2 + 1) at -oo came out as x + 1/(2*x) (sympy/sympy#32055 LS7). The expression is
        # already written with what the sign gave; a plain symbol takes its place
        plain = Dummy(x.name)
        return series(e.subs(x, plain), plain, x0, n, dir, logx, cdir).subs(plain, x)
    dir, cdir = _direction(x0, dir, cdir)
    if not _is_zero_number(x0) and x0.is_infinite is True:
        from .numbers import Infinity
        if isinstance(x0, Infinity) and n >= 1:
            # a product of gamma functions: Stirling's series, the logarithms added before the exponential
            # (the factors x**x and exp(-x) of the single functions have no power series: the series of
            # gamma(2*n + 1)/(4**n*gamma(n + 1)**2) was O(exp(-2*n*log(2))), that of gamma(x) a PoleError)
            from sympy_extras.series.stirling import stirling_series
            stirling = stirling_series(e, x, n)
            if stirling is not None:
                return stirling
        try:
            s = series(e.subs(x, cdir / x), x, Integer(0), n, '+', None, Integer(1))
            return _in_the_variable(s, x, cdir / x)
        except PoleError:
            s = e.subs(x, cdir * x).aseries(x, n=n)
            return _in_the_variable(s, x, cdir * x)
    # the origin moved to x0 and the sign changed (dir negative), and back
    if not _is_zero_number(x0) or cdir != Integer(1):
        if isinstance(x0, Float):
            # at the exact value of the float, the coefficients rounded to its precision (sympy/sympy#18842)
            s = series(e.subs({x: _exact_value(x0) + cdir * x}), x, Integer(0), n, '+', logx, Integer(1))
            s = _with_rounded_coefficients(s, x, x0)
        else:
            s = series(e.subs({x: x0 + cdir * x}), x, Integer(0), n, '+', logx, Integer(1))
        return s.subs({x: x / cdir - x0 / cdir})
    # from here on x0 = 0 and dir = '+'
    if x.is_positive is None and x.is_negative is None:
        xpos = Dummy('x', positive=True)
        rv = series(e.subs(x, xpos), xpos, x0, n, dir, logx, cdir)
        return _in_the_variable(rv, xpos, x)
    from sympy_extras.functions.elementary._piecewise_germs import has_piecewise_of, piecewise_series
    if has_piecewise_of(e, x):
        # each Piecewise by its branch next to 0, or the Piecewise of the series of the branches at the top:
        # one inside a product, a power or a function was one term there, of which the leading term was
        # kept (sympy/sympy#32181 PI2)
        expanded = piecewise_series(e, x, n, logx, cdir)
        if expanded is not None:
            return expanded
    if e.free_symbols - {x}:
        e = _with_parameter_coefficients(e, x)
    try:
        s1 = e._eval_nseries(x, n, logx, cdir)
    except UnknownSignError:
        # exp(w**b) with a symbol b of unknown sign: 1 + w**b + ... for a positive b (with a number of
        # terms which grows as b decreases), an essential singularity for a negative one. There is no
        # expansion which holds for all b: the expression itself, without an order term (which is exact,
        # as for exp(1/w)), instead of NotImplementedError('Not sure of sign of b')
        kept = _with_bounded_power_factors(e, x, n, logx, cdir)
        return e if kept is None else kept
    s1 = _with_remainder_of_symbolic_power(e, s1, x, n)
    o: Optional[Expr] = s1.getO()
    from .add import Add
    if isinstance(o, Add):
        return _with_incomparable_orders(e, s1, x, n, logx, cdir)
    if o is not None and not _is_zero_number(o):
        # make sure that the order asked for is returned
        try:
            ngot = s1.getn()
        except NotImplementedError:
            if s1.is_Order:
                raise
            # O(w**6*exp(1/w**2)), of no order w**n: the expansion to the order it reached, a true statement
            return s1
        if ngot is None:
            raise NotImplementedError('not sure of order of %s' % (o,))
        if _less(Integer(n), ngot):
            # o kept as it is (x*log(x), ...) to absorb the terms properly,
            # replaced below
            if n != 0:
                s1 = s1 + o.subs(x, pow(x, Integer(n) / ngot))
            else:
                s1 = s1 + order(Integer(1), x)
        elif _less(ngot, Integer(n)):
            # more terms until the order changes, then the number of terms
            # predicted
            from sympy_extras.functions.elementary.integers import ceiling
            first = s1
            for more in range(1, 9):
                s1 = _with_remainder_of_symbolic_power(e, e._eval_nseries(x, n + more, logx, cdir), x, n + more)
                newn = s1.getn()
                if newn is None:
                    raise NotImplementedError('not sure of order of %s' % (s1,))
                if newn != ngot:
                    predicted = ceiling((Integer(n) - ngot) * Integer(more) / (newn - ngot))
                    if not isinstance(predicted, Integer):
                        # a symbolic exponent, exp(w)/w**b for a positive b: how many terms lie below
                        # O(w**n) depends on b. The expansion to the order it reached, O(w**(n - b)),
                        # which is a true statement of a lower order than the one asked for (a
                        # TypeError, then NotImplementedError before)
                        return first
                    ndo = n + predicted.p
                    s1 = _with_remainder_of_symbolic_power(e, e._eval_nseries(x, ndo, logx, cdir), x, ndo)
                    while _less(_getn_or_raise(s1), Integer(n)):
                        s1 = _with_remainder_of_symbolic_power(e, e._eval_nseries(x, ndo, logx, cdir), x, ndo)
                        ndo += 1
                    break
            else:
                raise ValueError('Could not calculate %s terms for %s' % (str(n), e))
            s1 = s1 + order(pow(x, Integer(n)), x)
        o = s1.getO()
        s1 = s1.removeO()
    elif s1.has(Order):
        # an asymptotic expansion
        return s1
    else:
        o = order(pow(x, Integer(n)), x)
        s1done = s1.doit()
        try:
            if (s1done + o).removeO() == s1done:
                o = Integer(0)
        except NotImplementedError:
            return s1
    from sympy_extras.simplify.radsimp import collect
    if logx is None and isinstance(o, Order):
        o = _with_log_power_of_remainder(e, s1, o, x, n, cdir)
    rest: Expr = Integer(0) if o is None else o
    try:
        return collect(s1, x) + rest
    except NotImplementedError:
        return s1 + rest


#: the values tried for a parameter (the first six which its assumptions allow): generic, real of both signs and
#: complex, integers for an integer parameter
_SAMPLE_VALUES: tuple[tuple[int, int, int, int], ...] = (
    (7, 3, 0, 1), (-5, 2, 0, 1), (3, 5, 4, 7), (-2, 7, -9, 4), (11, 4, 0, 1), (-13, 5, 1, 3), (17, 6, 0, 1),
    (-19, 7, 0, 1), (5, 1, 0, 1), (-3, 1, 0, 1), (8, 1, 0, 1), (-6, 1, 0, 1), (13, 1, 0, 1), (-11, 1, 0, 1),
    (2, 9, 0, 1), (23, 1, 0, 1))


def _sample_points(parameters: list[Symbol]) -> Optional[list[dict[Basic, Basic]]]:
    """Six points of the parameters which their assumptions allow, ``None``
    when a parameter has fewer than three such values."""
    from .add import add
    from .mul import mul
    from .numbers import I, Rational
    from .assumptions import check_assumptions
    columns: list[list[Expr]] = []
    for p in parameters:
        allowed: list[Expr] = []
        for re_p, re_q, im_p, im_q in _SAMPLE_VALUES:
            v = add(Rational(re_p, re_q), mul(Rational(im_p, im_q), I))
            if check_assumptions(v, p) is True:
                allowed.append(v)
            if len(allowed) == 6:
                break
        if len(allowed) < 3:
            return None
        columns.append(allowed)
    return [{p: column[(k + 2*j) % len(column)] for j, (p, column) in enumerate(zip(parameters, columns))}
            for k in range(6)]


def _zero_pattern(c: Expr, points: list[dict[Basic, Basic]]) -> tuple[int, int, int, int]:
    """How many of the points make ``c`` zero, nonzero, tiny (below
    ``1e-20``: a zero the evaluation did not see, as likely as not), or are
    undecided (the values by :func:`~sympy_extras._numeric.reliable_value`,
    which writes the hidden zeros it finds 0)."""
    from sympy_extras._numeric import proved_zero, reliable_value
    zeros = nonzeros = tiny = unknown = 0
    for point in points:
        value = c.subs(point)
        if value.is_zero is True or (not value.free_symbols and proved_zero(value)):
            zeros += 1
            continue
        if value.is_zero is False:
            nonzeros += 1
            continue
        numeric = reliable_value(value, 30)
        if numeric is None:
            unknown += 1
        elif numeric.is_zero is True:
            zeros += 1
        elif _size(numeric) < Fraction(1, 10**20) and not _stable(numeric, reliable_value(value, 60)):
            # (sin(7/3)**2 + cos(7/3)**2 - 1 comes out as 7.8e-149 with 30 digits, -3.0e-269 with 60: a hidden zero
            # is noise, which moves with the precision; exp(-50*(7/3)**2) = 6.0e-119 does not)
            tiny += 1
        else:
            nonzeros += 1
    return zeros, nonzeros, tiny, unknown


def _size(numeric: Expr) -> Fraction:
    """The absolute value of a number (``0`` when it is not one)."""
    from sympy_extras.functions.elementary.complexes import abs_
    size = abs_(numeric)
    value = size.exact_value() if isinstance(size, (Float, Integer)) else None
    return Fraction(0) if value is None else value


def _stable(low: Expr, high: Optional[Expr]) -> bool:
    """Whether a value with 60 digits agrees with the one with 30 to 20
    digits, relative."""
    from .add import add
    from .mul import mul
    if high is None:
        return False
    return _size(add(high, mul(Integer(-1), low))) <= _size(high) / 10**20


def _leading_part(u: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(c, p)`` with ``c*x**p`` the leading term of ``u`` at ``x = 0``
    as the series takes it (the value at 0 when it is finite)."""
    from .numbers import ComplexInfinity, Infinity, NaN, NegativeInfinity
    value = u.subs(x, Integer(0))
    if not value.has(ComplexInfinity, Infinity, NegativeInfinity, NaN) and not _is_zero_number(value):
        return value, Integer(0)
    try:
        lead = u.as_leading_term(x)
    except (PoleError, NotImplementedError, ValueError, TypeError):
        return None
    c, p = lead.as_coeff_exponent(x)
    if c.has(x) or p.has(x):
        return None
    return c, p


def _expanded_inner(e: Expr, x: Symbol) -> list[Expr]:
    """The subexpressions of ``e`` whose leading coefficient its expansion
    divides by or takes a root or a logarithm of: the bases of powers whose
    exponent is not a nonnegative integer, the arguments of logarithms."""
    from .basic import preorder_traversal
    from .power import Pow
    from sympy_extras.functions.elementary.exponential import Log
    found: list[Expr] = []
    for node in preorder_traversal(e):
        inner: Optional[Expr] = None
        if isinstance(node, Pow):
            exponent = node.exp
            if not (isinstance(exponent, Integer) and exponent.p >= 0):
                inner = node.base
        elif isinstance(node, Log):
            arg = node.args[0]
            if isinstance(arg, Expr):
                inner = arg
        if inner is not None and inner.has(x) and inner.free_symbols - {x} and inner not in found:
            found.append(inner)
    return found


def _with_parameter_coefficients(e: Expr, x: Symbol) -> Expr:
    """``e`` checked for leading coefficients of its inner expansions which
    vanish for some values of the parameters only.

    The expansion of ``log(u)``, ``u**p`` and ``1/u`` starts from the
    leading term ``c*x**m`` of ``u``, a coefficient ``c`` of the parameters
    which the expansion takes to be nonzero (the generic answer: at the
    isolated values where it vanishes, ``log(a + x)`` at ``a = 0``, the
    series is undefined, as SymPy has it). When ``c`` vanishes on a whole
    region (``sqrt(a**2) - a``, zero for ``re(a) > 0``), the generic series
    is wrong there: ``log(sqrt(a**2) - a + x)`` was ``log(-a + sqrt(a**2)) -
    x/(a - sqrt(a**2)) + O(x**2)``, which divides by zero for every positive
    ``a``. ``c`` is evaluated at six points of the parameters (real of both
    signs, complex, as their assumptions allow; a value below ``1e-20``
    which changes with the precision is a zero the evaluation did not see):
    zero at some and not at others, ``NotImplementedError`` is raised; zero
    at all, ``c`` is written 0 when ``simplify`` proves it (``re(a)**2 +
    im(a)**2 - Abs(a)**2``, of which ``log(x + re(a)**2 + im(a)**2 -
    Abs(a)**2)`` is ``log(x)``), ``NotImplementedError`` is raised
    otherwise. A coefficient with no zero among the points is taken
    nonzero, as before (see docs/conventions.md, "Parameters in the
    coefficients of a series")."""
    from .add import add
    from .mul import mul
    from .power import pow
    from .sorting import default_sort_key
    parameters = sorted((s for s in e.free_symbols - {x} if isinstance(s, Symbol)), key=default_sort_key)
    if not parameters:
        return e
    points = _sample_points(parameters)
    if points is None:
        return e
    for _ in range(4):
        rewritten: Optional[Expr] = None
        for u in _expanded_inner(e, x):
            part = _leading_part(u, x)
            if part is None:
                continue
            c, m = part
            if not (c.free_symbols - {x}) or c.is_zero is not None:
                continue
            zeros, nonzeros, tiny, _ = _zero_pattern(c, points)
            if not zeros and not tiny:
                # (no sign of a zero: generic, as before; f(a) of an undefined f is not evaluated at all)
                continue
            if nonzeros or not _proved_identically_zero(c):
                raise NotImplementedError("the series depends on whether %s is zero, which it is for some values "
                                          "of the parameters and not for others" % (c,))
            rewritten = e.xreplace({u: add(u, mul(Integer(-1), c, pow(x, m)))})
            break
        if rewritten is None:
            return e
        e = rewritten
    return e


def _proved_identically_zero(c: Expr) -> bool:
    """Whether ``simplify`` proves ``c`` zero for every value of its
    symbols (directly or after ``expand_complex``)."""
    from sympy_extras._timeout import attempt
    from .function import expand_complex
    from sympy_extras.simplify.simplify import simplify
    for form in (lambda: simplify(c), lambda: simplify(expand_complex(c))):
        result = attempt(form, 5.0, native=True)
        if result is not None and result.is_zero is True:
            return True
    return False


#: the functions whose expansions at a point bring no ``log(x)`` which is not already in the terms below the order
#: term (the other functions, a logarithm, a power with ``x`` in the exponent may: ``besselk(2, x)`` is
#: ``2/x**2 - 1/2 + O(x**2*log(x))``)
_LOG_FREE = ('Sin', 'Cos', 'Tan', 'Cot', 'Sec', 'Csc', 'Sinh', 'Cosh', 'Tanh', 'Coth', 'Sech', 'Csch', 'Exp',
             'Asin', 'Acos', 'Atan', 'Acot', 'Asinh', 'Abs', 'Sign', 'Re', 'Im', 'Floor', 'Ceiling', 'Frac')


def _may_have_logarithms(e: Expr, x: Symbol) -> bool:
    """Whether the expansion of ``e`` at ``x = 0`` may have ``log(x)`` in
    its terms beyond the order asked for."""
    from .function import Application
    from .power import Pow
    from .basic import preorder_traversal
    for node in preorder_traversal(e):
        if not isinstance(node, Expr) or not node.has(x):
            continue
        if isinstance(node, Pow):
            if node.exp.has(x):
                return True
        elif isinstance(node, Application) and type(node).__name__ not in _LOG_FREE:
            return True
    return False


def _logarithms_only_in_the_constant_term(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is a sum of terms whose expansions have no ``log(x)``
    and of logarithms of such terms: ``log(u)`` is ``log(c) + m*log(x) +
    log(1 + p)`` with ``c*x**m`` the leading term of ``u`` and ``p`` a
    series in powers of ``x``, so ``log(x)`` is in no term but the constant
    one (``log(cos(x)**2 + sin(x)**2 - 1 + x)``, whose deeper expansions
    for the check below are slow)."""
    from .add import Add
    from sympy_extras.functions.elementary.exponential import Log
    for term in Add.make_args(e):
        if isinstance(term, Log):
            term = term.args[0]
        if _may_have_logarithms(term, x):
            return False
    return True


def _log_degree(c: Expr, logw: Symbol) -> Optional[int]:
    """The degree in ``logw`` of a coefficient rational in it (``2`` for
    ``logw**2/3 - logw``, ``-1`` for ``1/logw``), its growth as ``logw``
    goes to ``-oo``; ``None`` when it is not rational in ``logw``."""
    from sympy_extras.polys.polytools import Poly
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    if not c.has(logw):
        return 0
    numerator, denominator = fraction(together(c))
    try:
        top, bottom = Poly(numerator, logw), Poly(denominator, logw)
    except BasePolynomialError:
        return None
    if top.is_zero:
        return None
    return top.degree() - bottom.degree()


def _x_log_monomial(t: Expr, x: Symbol, logw: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(c, p)`` for a term ``c*x**p`` with ``c`` free of ``x`` (rational in
    ``logw``, which stands for ``log(x)``); ``None`` for another term."""
    from sympy_extras.functions.elementary.exponential import log
    c, p = t.subs(log(x), logw).as_coeff_exponent(x)
    if c.has(x) or not p.is_number or p.has(x):
        return None
    return c, p


def _with_log_power_of_remainder(e: Expr, s1: Expr, o: Expr, x: Symbol, n: int, cdir: Expr) -> Expr:
    """The order term ``o = O(x**m*log(x)**k)`` of the series ``s1`` of
    ``e``, with the power of ``log(x)`` of the remainder.

    The ``_eval_nseries`` of the classes count the order of a term by its
    power of ``x``, ``log(x)`` being a constant, and the power of ``log(x)``
    of their order term is not always that of the remainder: the series of
    ``1/(1 + x*log(x))`` to ``O(x**2)`` is ``1 - x*log(x)``, and the
    remainder ``x**2*log(x)**2`` is not ``O(x**2)``; ``log(x)/(1 +
    x*log(x))`` was ``log(x) - x*log(x)**2 + O(x**2*log(x))``, its remainder
    ``x**2*log(x)**3`` (SymPy 1.14 the same). The terms of a deeper
    expansion whose power of ``x`` is ``m``, less those of ``s1``, are the
    leading part of the remainder: their
    coefficient, a rational function of ``log(x)``, gives the power of
    ``log(x)`` (the deeper expansion's own order term is not used)."""
    from .order import Order, order
    from .add import Add, add
    from .function import expand
    from .power import pow
    from .symbol import Dummy
    from sympy_extras.functions.elementary.exponential import log
    if not isinstance(o, Order) or o.variables != (x,) or not _is_zero_number(o.point[0]):
        return o
    if not (s1.has(log(x)) or o.expr.has(log(x)) or _may_have_logarithms(e, x)):
        return o
    if _logarithms_only_in_the_constant_term(e, x):
        return o
    logw = Dummy('logw')
    claimed = _x_log_monomial(o.expr, x, logw)
    if claimed is None:
        return o
    k_claimed = _log_degree(claimed[0], logw)
    m = claimed[1]
    if k_claimed is None:
        return o
    deeper: Optional[Expr] = None
    for more in (1, 2, 3):
        try:
            candidate = e._eval_nseries(x, n + more, None, cdir)
        except (PoleError, NotImplementedError, ValueError, TypeError):
            return o
        reached = candidate.getn()
        if reached is not None and reached.is_number and _less(m, reached):
            deeper = candidate
            break
    if deeper is None:
        return o
    coefficient: Expr = Integer(0)
    # (the terms of s1 subtracted: x**2*log(x)**2 + O(x**2) for atan(x*log(x))**2 is right, its remainder x**4*...)
    for t in Add.make_args(expand(add(deeper.removeO(), -s1))):
        if not isinstance(t, Expr):
            continue
        found = _x_log_monomial(t, x, logw)
        if found is None:
            # a term which is not a power of x times logarithms (x**a, exp(-1/x)): not decided here
            return o
        c, p = found
        if p == m:
            coefficient = add(coefficient, c)
    k = _log_degree(coefficient, logw)
    if k is None or k <= k_claimed:
        return o
    return order(pow(x, m) * pow(log(x), Integer(k)), x)


def _with_bounded_power_factors(e: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series of a product ``h(x)*u(x**D)``, ``D`` a symbol and ``u``
    a rational function bounded at ``0`` and at infinity, written
    ``series(h)*u(x**D)``: ``u`` is kept as a coefficient, as ``x**D``
    alone is. For ``re(D) != 0`` the power ``x**D`` tends to ``0`` or to
    infinity, where ``u`` is bounded, so the order term of ``h`` is that
    of the product; the expansion of ``u`` itself has a number of terms
    below the order asked for which grows as ``D`` decreases
    (sympy/sympy#6235: ``((N - 1)**D + 1)/(N**D - 1)`` at ``0`` was
    returned unchanged). ``None`` when ``e`` is not such a product."""
    from .mul import Mul, mul
    from .power import Pow
    from .add import add
    from sympy_extras.polys.polytools import Poly
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    if not isinstance(e, Mul):
        return None
    powers = {node for node in e.atoms(Pow) if isinstance(node, Pow) and node.base == x and not node.exp.is_number}
    if len(powers) != 1:
        return None
    power = powers.pop()
    t = Dummy('t')
    rule: dict[Basic, Basic] = {power: t}
    kept: list[Expr] = []
    rest: list[Expr] = []
    for factor in Mul.make_args(e):
        if factor.has(power) and not factor.xreplace(rule).has(x):
            kept.append(factor)
        else:
            rest.append(factor)
    h = mul(*rest)
    if not kept or h.has(power):
        return None
    u = mul(*kept)
    numerator, denominator = fraction(together(u.xreplace(rule)))
    try:
        top, bottom = Poly(numerator, t), Poly(denominator, t)
    except BasePolynomialError:
        return None
    if top.degree() > bottom.degree() or bottom.TC().is_zero is not False:
        return None
    try:
        s = series(h, x, Integer(0), n, '+', logx, cdir)
    except (UnknownSignError, PoleError, NotImplementedError):
        return None
    o = s.getO()
    if o is None:
        return None
    return add(mul(s.removeO(), u), o)


def _with_incomparable_orders(e: Expr, s1: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    """The series when the expansion has several order terms, none known
    to contain the others: ``w**b*exp(w)`` with a symbol ``b`` of unknown
    sign is ``w**b + w**(b + 1) + w**(b + 2)/2 + O(w**(b + 3))``, and
    whether ``O(w**3)``, the order asked for, contains this remainder
    depends on the sign of ``b``. Both order terms are returned with the
    terms which neither is known to contain (their sum is the smaller
    order whatever ``b`` is; for a positive exponent it is ``O(w**3)``).
    The expansion is taken further while an order term is known to be
    larger than the one asked for."""
    from .add import Add
    from .order import Order, order
    from .power import pow
    target = order(pow(x, Integer(n)), x)
    for more in range(9):
        if more:
            s1 = e._eval_nseries(x, n + more, logx, cdir)
        o = s1.getO()
        parts = [part for part in Add.make_args(o) if isinstance(part, Order)] if o is not None else []
        if not any(_known_larger(target, part) for part in parts):
            break
    else:
        raise NotImplementedError('not sure of order of %s' % (s1,))
    if not isinstance(target, Order):
        return s1
    return s1 + target


def _known_larger(target: Expr, part: Expr) -> bool:
    """Whether the order term ``part`` is known not to be contained in
    ``target``."""
    from .order import Order
    if not isinstance(target, Order):
        return False
    try:
        return target.contains(part) is False
    except NotImplementedError:
        return False


def _getn_or_raise(s: Expr) -> Expr:
    n = s.getn()
    if n is None:
        raise TypeError("the series %s has no order term" % (s,))
    return n


def lseries(e: Expr, x: Optional[Symbol], x0: Expr, dir: str, logx: Optional[Expr], cdir: Expr) -> Iterator[Expr]:
    """The terms of the series of ``e`` at ``x = x0`` one by one
    (``Expr.lseries``).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.core.series import lseries
    >>> from sympy_extras.functions import exp
    >>> x = Symbol('x')
    >>> terms = lseries(exp(x), x, Integer(1), '+', None, Integer(0))
    >>> next(terms), next(terms)
    (E, E*(x - 1))
    """
    v = _variable(e, x)
    if v is None:
        yield e
        return
    x = v
    if x.is_nonpositive is True and x.is_zero is not True:
        # a plain symbol for a negative one, as in series (sympy/sympy#32055 LS7)
        plain = Dummy(x.name)
        for si in lseries(e.subs(x, plain), plain, x0, dir, logx, cdir):
            yield si.subs(plain, x)
        return
    dir, cdir = _direction(x0, dir, cdir)
    if not _is_zero_number(x0) and x0.is_infinite is True:
        try:
            for si in lseries(e.subs(x, cdir / x), x, Integer(0), '+', None, Integer(1)):
                yield si.subs(x, cdir / x)
            return
        except PoleError:
            s = e.subs(x, cdir * x).aseries(x)
            yield s.subs(x, cdir * x)
            return
    if not _is_zero_number(x0) or cdir != Integer(1):
        for si in lseries(e.subs({x: x0 + cdir * x}), x, Integer(0), '+', logx, Integer(1)):
            yield si.subs({x: x / cdir - x0 / cdir})
        return
    if x.is_positive is None and x.is_negative is None:
        xpos = Dummy('x', positive=True)
        for si in lseries(e.subs(x, xpos), xpos, x0, dir, logx, cdir):
            yield si.subs(xpos, x)
        return
    yield from _yield_lseries(e.removeO()._eval_lseries(x, logx, cdir), x)


def _yield_lseries(s: Iterator[Expr], x: Symbol) -> Iterator[Expr]:
    """The terms of the sums of ``s`` one at a time, by increasing order
    until all the terms are returned."""
    from .add import Add
    from .order import order
    for si in s:
        if not isinstance(si, Add):
            yield si
            continue
        powers = _by_power(si, x)
        if powers is not None:
            yield from powers
            continue
        yielded: Expr = Integer(0)
        o = order(si, x) * x
        ndid = 0
        ndo = len(si.args)
        while True:
            do = (si - yielded + o).removeO()
            o = o * x
            if _is_zero_number(do) or do.is_Order:
                continue
            ndid += len(do.args) if isinstance(do, Add) else 1
            yield do
            if ndid == ndo:
                break
            yielded = yielded + do


def _by_power(si: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The terms of the sum ``si`` grouped by their power of ``x`` (the
    coefficients may have ``log(x)``), by increasing power; ``None`` when a
    term is not a numerical power of ``x`` times such a coefficient. The
    shells ``O(x**k)``, ``O(x**(k + 1))``, ... of the other terms took the
    terms of a Puiseux series together: ``x**(1/3) + x`` was one term,
    ``log(x + sqrt(x))`` gave ``x**(3/2)/3 - x/2``."""
    from fractions import Fraction
    from .add import Add, add
    from .numbers import Rational
    logw = Dummy('logw')
    groups: dict[Fraction, list[Expr]] = {}
    for t in Add.make_args(si):
        if not isinstance(t, Expr):
            return None
        found = _x_log_monomial(t, x, logw)
        if found is None or not isinstance(found[1], Rational):
            return None
        p = found[1]
        groups.setdefault(Fraction(p.p, p.q), []).append(t)
    return [add(*groups[k]) for k in sorted(groups)]


# PORTED FROM SYMPY: sympy/core/expr.py:Expr.aseries
@evaluating
def aseries(e: Expr, x: Symbol, n: int = 6, bound: int = 0, hir: bool = False) -> Expr:
    """The asymptotic series of ``e`` as ``x`` goes to ``oo``, in terms of
    the most rapidly varying subexpressions (Gruntz's mrv sets), the
    coefficients expanded recursively (``bound`` levels for the
    exponentials of the mrv set); with ``hir`` the hierarchical series.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.core.series import aseries
    >>> from sympy_extras.functions import exp
    >>> x = Symbol('x')
    >>> aseries(exp(1/x + exp(-x**2)), x, 3)
    1/(2*x**2) + 1/x + 1 + O(x**(-3), (x, oo))
    """
    from .add import Add, add
    from .function import expand_mul
    from .gruntz import mrv, rewrite
    from .numbers import oo
    from .order import order
    from .containers import Tuple
    from sympy_extras.functions.elementary.exponential import Exp, exp, log
    if n >= 1 and not hir:
        # a product of gamma functions (binomial(2*n, n)/4**n, for which the mrv set is not computed)
        from sympy_extras.series.stirling import stirling_series
        stirling = stirling_series(e, x, n)
        if stirling is not None:
            return stirling
    if x.is_positive is None and x.is_negative is None:
        xpos = Dummy('x', positive=True)
        return _in_the_variable(aseries(e.subs(x, xpos), xpos, n, bound, hir), xpos, x)
    try:
        om, exps = mrv(e, x)
    except PoleError:
        return e
    if len(om) == 0:
        # free of x, or so once simplified (x**(1/log(x)) is E): the expression is its own expansion, as
        # series gives it (ValueError('Length cannot be 0') from rewrite, sympy/sympy#32055 LO18)
        return exps
    # one level up, x replaced by exp(x), the series of f(exp(x)) taken
    # and moved back with x replaced by log(x)
    if x in om:
        s = aseries(e.subs(x, exp(x)), x, n, bound, hir).subs(x, log(x))
        if s.getO() is not None:
            return s + order(1 / x**n, Tuple(x, oo))
        return s
    k = Dummy('k', positive=True)
    # e rewritten in terms of omega
    func, logw = rewrite(exps, om, x, k)
    if e in om:
        if bound <= 0:
            return e
        exponent = e.args[0]
        if not isinstance(exponent, Expr):
            raise TypeError("an expression is expected")
        s = aseries(exponent, x, n, bound=bound)
        if s.args and all(isinstance(t, Expr) for t in s.args):
            s = _as_expr(s._evaluated(tuple(_as_expr(t).removeO() for t in s.args)))
        res: Expr
        try:
            res = exp(s.subs(x, 1 / x).as_leading_term(x).subs(x, 1 / x))
        except PoleError:
            res = e
        if not isinstance(res, Exp):
            raise TypeError("an exponential is expected, got %s" % (res,))
        func = exp(exponent - res.args[0]) / k
        logw = log(1 / res)
    s = func.series(k, 0, n)
    s = expand_mul(s)
    # the hierarchical series
    if hir:
        return add(s.removeO().subs(k, exp(logw)), _order_at_infinity(s.getO(), k, logw, x))
    o = s.getO()
    removed = s.removeO()
    unsorted = [_as_expr(t) for t in (removed.args if isinstance(removed, Add) else (removed,))]
    if len({t.as_coeff_exponent(k)[1].as_coeff_Add()[1] for t in unsorted}) > 1:
        # exponents of k which differ by symbols (k**(-p) and k**(1 - q)): no order is known
        raise NotImplementedError('the exponents of the terms of %s are not comparable' % (removed,))
    terms = sorted(unsorted, key=lambda t: _int_exponent(t, k))
    result: Expr = Integer(0)
    has_ord = False
    # the coefficients expanded recursively in their own mrv sets
    for t0 in terms:
        t = _as_expr(t0)
        coeff, expo = t.as_coeff_exponent(k)
        if coeff.has(x):
            snew = aseries(coeff, x, n, bound=bound - 1)
            if snew.is_Order and not _is_zero_number(expo):
                # a coefficient below every power (erfc(x) for exp(x**2)*erfc(x)): its bare order term
                # times k**expo is the order term alone, the factor k free of x being dropped as a
                # constant, and exp(x**2)*erfc(x) came out as O(x**(-n)) (sympy/sympy#32055 LO6). Its
                # series at oo keeps the exponential scale, which k**expo then cancels; the coefficient
                # stays unexpanded when that series is a bare order term too
                snew = _with_scale(coeff, x, n, k, expo, logw)
                result = result + snew
                if snew.getO() is not None:
                    has_ord = True
                continue
            if has_ord and snew.getO() is not None:
                break
            if snew.getO() is not None:
                has_ord = True
            result = result + snew * k**expo
        else:
            result = result + t
    if o is None or has_ord:
        return result.subs(k, exp(logw))
    return add(result.subs(k, exp(logw)), _order_at_infinity(o, k, logw, x))


def _with_remainder_of_symbolic_power(e: Expr, s1: Expr, x: Symbol, n: int) -> Expr:
    """The series ``s1`` of a power ``e = b**p`` to ``O(x**n)`` with the
    remainder ``O(x**(n + m*p))`` of its binomial series, ``x**m`` being
    the leading power of ``b``, when the exponent ``m*p`` has a symbol and
    is not known to be nonnegative.

    ``Pow._eval_nseries`` keeps such a binomial series to the relative
    order ``n`` (the terms ``x**(m*p + k)``, ``k < n``) and claims
    ``O(x**n)``, as SymPy does: the series at ``oo`` of ``(x + 1)**p`` for
    a positive ``p`` claimed ``O(x**(-3))`` for the remainder ``x**(p - 3)``
    (sympy/sympy#32055 LO16). The remainder is added here, for the power
    itself, and not inside ``_eval_nseries``: in a larger expression the
    symbolic power is a coefficient of the order term, as in ``Mul``, and
    the expansions of the singular part of ``polylog(a, x)`` at 1 and of
    the ``gamma(1 - a)*(-log(x))**(a - 1)`` taken from it, truncated alike,
    cancel term by term (with the remainder their difference had no limit
    for a symbolic ``a < 1``, which is ``zeta(a)``; see docs/conventions.md,
    "Branches, signs and symbolic exponents in series")."""
    from .add import add
    from .mul import mul
    from .order import order
    from .power import Pow, pow
    if not isinstance(e, Pow) or s1.getO() is None:
        return s1
    b, p = e.base, e.exp
    if p.is_number or p.has(x) or not b.has(x):
        return s1
    try:
        _, m = b.leadterm(x)
    except (ValueError, NotImplementedError, PoleError):
        return s1
    if not m.is_number or m.is_zero is not False:
        return s1
    if mul(m, p).is_nonnegative is True:
        return s1
    return add(s1, order(pow(x, add(Integer(n), mul(m, p))), x))


def _order_at_infinity(o: Optional[Expr], k: Symbol, logw: Expr, x: Symbol) -> Expr:
    """The order term ``O(k**n)`` of the series in the mrv variable ``k``
    (at 0) as an order term at ``x = oo``, ``k`` being ``exp(logw)``. The
    substitution in the order term cannot tell which symbol of ``logw``
    is the variable when it has others (``-p*x``): ``O(1, p, x)`` was made
    of it, an order at 0 in ``p`` and ``x`` which absorbed every term
    (sympy/sympy#32055 LO4)."""
    from .numbers import oo
    from .order import Order, order
    from .containers import Tuple
    from sympy_extras.functions.elementary.exponential import exp
    if o is None:
        return Integer(0)
    if isinstance(o, Order) and o.variables == (k,) and _is_zero_number(o.point[0]):
        return order(o.expr.subs(k, exp(logw)), Tuple(x, oo))
    return o.subs(k, exp(logw))


def _with_scale(coeff: Expr, x: Symbol, n: int, k: Symbol, expo: Expr, logw: Expr) -> Expr:
    """``coeff*k**expo`` with ``k = exp(logw)``, for a coefficient whose
    asymptotic series is a bare order term: the series of the coefficient
    at ``oo`` (``(1/x + ...)*exp(-x**2)/sqrt(pi)`` for ``erfc(x)``) times
    the scale, or the product itself."""
    from .function import expand_mul
    from .numbers import oo
    from sympy_extras.functions.elementary.exponential import exp
    scale = exp(expo * logw)
    exact = coeff * scale
    try:
        s = coeff.series(x, oo, n)
    except (PoleError, NotImplementedError, ValueError, TypeError):
        return exact
    if s.is_Order:
        return exact
    product = expand_mul(s * scale)
    if product.is_Order or product.getO() is None or product.has(k):
        return exact
    return product


def _as_expr(b: object) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


def _int_exponent(t: Expr, k: Symbol) -> int:
    """``int`` of the exponent of ``k`` in the term (SymPy's sort key)."""
    from .numbers import Rational
    # (the part of the exponent which is a number: the terms k**(-p), k**(1 - p) of (1/k + 1)**p differ by it,
    # and a TypeError was raised for them, sympy/sympy#32055 LO16)
    e = t.as_coeff_exponent(k)[1].as_coeff_Add()[0]
    if isinstance(e, Integer):
        return e.p
    if isinstance(e, Rational):
        return int(e.p / e.q)
    raise TypeError("the exponent %s is not a number" % (e,))
