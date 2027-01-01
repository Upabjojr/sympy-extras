"""The exponential and the logarithm on the typed core.

``Exp(x)`` and ``Log(x)`` are the unevaluated nodes, ``exp`` and ``log``
evaluate, as ``Add`` and ``add`` do in :mod:`sympy_extras.core`. The
evaluation rules, derivatives and assumptions are ported from SymPy's
``sympy.functions.elementary.exponential`` (``exp.eval``, ``log.eval``
and their ``_eval_is_*`` methods), restricted to what the typed core
provides; the rules which need ``logcombine``, ``re``/``im``,
matrices or set expressions are not ported yet and leave
the node unevaluated:

* ``exp(oo*z)`` for a number ``z`` which is not real (SymPy decides it
  by the signs of ``re(z)`` and ``im(z)``);
* ``exp(c*log(x)*...)`` when the log factor is only found by
  ``logcombine`` (``exp(log(x) + log(y))`` is found term by term);
* ``log(exp(z))`` for a number ``z`` which is not real (SymPy reduces
  the imaginary part into ``(-pi, pi]``);
* ``log`` of algebraic numbers ``r + i*I`` with ``r != 0`` through the
  arctangent table (the purely imaginary ones are ported).

Examples
========

>>> from sympy_extras.core import Symbol, Rational, I, pi, E
>>> from sympy_extras.functions.elementary.exponential import exp, log, Exp
>>> x, y = Symbol('x'), Symbol('y')
>>> r = Symbol('r', real=True)
>>> exp(0), exp(1), exp(log(x)), exp(2*log(x)), exp(x + log(y))
(1, E, x, x**2, y*exp(x))
>>> exp(3*pi*I/2), exp(Rational(7, 3)*pi*I)
(-I, exp(I*pi/3))
>>> log(1), log(E), log(-3), log(3*I), log(Rational(1, 7)), log(exp(r))
(0, 1, log(3) + I*pi, log(3) + I*pi/2, -log(7), r)
>>> log(24, 2), log(Rational(1, 8), 2)
(log(3)/log(2) + 3, -3)
>>> Exp(x).diff(x), log(x).diff(x), exp(r).is_positive, log(x).is_real
(exp(x), 1/x, True, None)
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/elementary/exponential.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: unevaluating classes Exp/Log with evaluating functions exp/log,
# strict typing, the subset of the rules the typed core supports.
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Optional, Sequence, Union

import mpmath

from sympy_extras.core._precision import working_precision

from sympy_extras.core.add import Add, add
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import COMMUTING_WITH_ARGS, Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction, ExpandHints, expand_mul
from sympy_extras.core.kind import Kind, NumberKind
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import (ComplexInfinity, E, Exp1, Float, I, Infinity, Integer, NaN, NegativeInfinity,
                                       Rational, nan, number_from_fraction, oo, pi, zoo)
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Symbol

__all__ = ['Exp', 'Log', 'LambertW', 'ExpPolar', 'exp', 'log', 'ln', 'lambertw', 'exp_polar']


def _coefficient_of_pi_i(arg: Expr) -> Optional[Expr]:
    """``c`` with ``arg = c*pi*I``, ``c`` free of ``pi`` and ``I``."""
    return arg.as_coefficient(mul(pi, I))


def _multiplicity(base: int, n: int) -> int:
    """The largest ``k`` with ``base**k`` dividing ``n`` (``base > 1``,
    ``n != 0``)."""
    k = 0
    while n % base == 0:
        n //= base
        k += 1
    return k


def _power_of_x_apart(arg: Expr, x: Symbol, logx: Optional[Expr]) -> Optional[tuple[Rational, Expr]]:
    """``(c, r)`` with ``arg = c*log(x) + r`` (``c*logx`` when ``logx`` is
    given), ``c`` a nonzero rational number and ``r`` with a finite limit
    at ``x = 0``; ``None`` otherwise."""
    lx = log(x) if logx is None else logx
    ks: list[Rational] = []
    rest: list[Expr] = []
    for term in Add.make_args(arg.expand()):
        k = (term / lx).cancel()
        if isinstance(k, Rational) and k != 0:
            ks.append(k)
        else:
            rest.append(term)
    c = add(*ks)
    if not isinstance(c, Rational) or c == 0:
        return None
    r = add(*rest)
    if r.has(x):
        limit_r = r.limit(x, Integer(0))
        if limit_r.is_finite is not True or limit_r.has(x):
            return None
    return c, r


def _logarithmic_split(a: Expr, x: Symbol, logx: Optional[Expr]) -> Optional[tuple[Expr, Expr, Expr]]:
    """``a`` written ``c*log(x) + rest`` with a number or symbol ``c`` free
    of ``x`` and a ``rest`` which has a finite limit at ``x = 0`` (from the
    right): ``(c, rest, limit)``, ``None`` when ``a`` is not of this form
    (``exp(a)`` is then not ``x**c`` times a function with a limit)."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.symbol import Dummy
    marker = Dummy('L')
    logarithm = log(x)
    marked = a.subs(logarithm, marker)
    if logx is not None:
        marked = marked.subs(logx, marker)
    marked = marked.expand()
    # (the part of the coefficient of log(x) free of x: 1 for (x + 1)*log(x), whose x*log(x) has a limit)
    c = marked.coeff(marker, 1).as_independent(x, as_Add=True)[0]
    if c.has(x, marker) or c.is_zero is not False:
        return None
    rest = add(marked, mul(Integer(-1), c, marker)).subs(marker, logarithm)
    try:
        rest0 = rest.limit(x, Integer(0))
    except (NotImplementedError, PoleError, ValueError):
        return None
    if rest0.is_finite is not True or rest0.has(x):
        return None
    return c, rest, rest0


def _exp_of_negative_infinity(f: Expr, arg_series: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
    """The series of ``f = exp(a)`` at ``x = 0`` when ``a`` goes to ``-oo``:
    ``O(x**n)`` when ``a`` does so as a negative power of ``x`` (``-1/x``),
    ``x**c*exp(a - c*log(x))`` expanded when ``a`` is ``c*log(x)`` plus a
    part with a finite limit, the function itself otherwise
    (``exp(-sqrt(-log(x)))``, which goes to 0 more slowly than every
    power). SymPy's ``O(x**n)`` for every ``a`` going to ``-oo`` was false
    for these: ``x**(x + 1)`` and ``x**(1 + 1/log(x))``, which is ``E*x``,
    came out as ``O(x**3)`` (sympy/sympy#32055 LO2; docs/conventions.md,
    "Exponentials of slowly diverging exponents in a series")."""
    from sympy_extras.core.order import order
    from sympy_extras.core.coreerrors import PoleError
    body = arg_series.removeO()
    try:
        _, k = body.leadterm(x, logx=logx)
    except (ValueError, NotImplementedError, PoleError):
        k = Integer(0)
    if k.is_negative is True:
        return order(pow(x, Integer(n)), x)
    # faster than every multiple of log(x) (-exp(1/x), -log(x)**2): smaller than every power too
    try:
        ratio = mul(body.subs(logx, log(x)) if logx is not None else body, pow(log(x), Integer(-1))).limit(
            x, Integer(0))
    except (NotImplementedError, PoleError, ValueError):
        ratio = Integer(0)
    if isinstance(ratio, Infinity):
        return order(pow(x, Integer(n)), x)
    split = _logarithmic_split(body, x, logx)
    if split is None:
        return f
    c, rest, _ = split
    power = pow(x, c)
    if rest.is_zero is True:
        return power
    # the terms of exp(rest) up to x**(n - c), which the power moves to x**n
    more = n
    if isinstance(c, Rational):
        more = max(1, -((c.p - n*c.q)//c.q))
    try:
        inner = exp(rest)._eval_nseries(x, more, logx, cdir)
    except (NotImplementedError, PoleError, ValueError):
        return f
    return expand_mul(mul(power, inner))


# PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp
class Exp(DefinedFunction):
    """The exponential function ``exp(x)``, unevaluated (``exp`` evaluates).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, E
    >>> from sympy_extras.functions.elementary.exponential import Exp
    >>> x = Symbol('x')
    >>> Exp(x).as_base_exp(), Exp(-x).as_numer_denom()
    ((E, x), (1, exp(x)))
    """

    unbranched = True

    function_name = 'exp'
    elementary_numeric = True
    # PORTED FROM SYMPY: _singularities
    singularities: Union[None, bool, tuple[Expr, ...]] = (zoo,)
    nargs = frozenset({1})

    @property
    def exp(self) -> Expr:
        """The argument (``exp(x)`` is ``E**x``)."""
        return self.args[0]

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [arg] = args
        if isinstance(arg, NaN):
            return nan
        if isinstance(arg, Rational) and arg.p == 0:
            return Integer(1)
        if isinstance(arg, Rational) and arg == 1:
            return E
        if isinstance(arg, Infinity):
            return oo
        if isinstance(arg, NegativeInfinity):
            return Integer(0)
        from sympy_extras.core.accumbounds import AccumBounds, accum_bounds
        if isinstance(arg, AccumBounds):
            # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp.eval (AccumBounds)
            return accum_bounds(exp(arg.min), exp(arg.max))
        if isinstance(arg, ComplexInfinity):
            return nan
        if isinstance(arg, Log):
            return arg.args[0]
        if isinstance(arg, Mul):
            coeff = _coefficient_of_pi_i(arg)
            if coeff is not None:
                twice = mul(Integer(2), coeff)
                if twice.is_integer:
                    if coeff.is_even:
                        return Integer(1)
                    if coeff.is_odd:
                        return Integer(-1)
                    shifted = add(coeff, Rational(1, 2))
                    if shifted.is_even:
                        return mul(Integer(-1), I)
                    if shifted.is_odd:
                        return I
                elif isinstance(coeff, Rational):
                    reduced = coeff.as_fraction() % 2  # into [0, 2)
                    if reduced > 1:  # into (-1, 1]
                        reduced -= 2
                    if reduced != coeff.as_fraction():
                        return cls.apply(mul(number_from_fraction(reduced), pi, I))
            # a single log factor: exp(c*log(x)) is x**c
            number, terms = arg.as_coeff_Mul()
            if isinstance(number, (Infinity, NegativeInfinity)):
                # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp.eval (oo times a number)
                if terms.is_number:
                    from .complexes import im, re
                    if isinstance(number, NegativeInfinity):
                        terms = mul(Integer(-1), terms)
                    real = re(terms)
                    if real.is_zero and not (isinstance(terms, Rational) and terms.p == 0):
                        return nan
                    if real.is_positive and not (isinstance(im(terms), Rational) and im(terms) == 0):
                        return zoo
                    if real.is_negative:
                        return Integer(0)
                return None
            coefficients: list[Expr] = [number]
            log_term: Optional[Expr] = None
            for term in (terms.args if isinstance(terms, Mul) else (terms,)):
                if isinstance(term, Log):
                    if log_term is not None:
                        return None
                    log_term = term.args[0]
                elif term.is_comparable:
                    coefficients.append(term)
                else:
                    return None
            return pow(log_term, mul(*coefficients)) if log_term is not None else None
        if isinstance(arg, Add):
            out: list[Expr] = []
            kept: list[Expr] = []
            changed = False
            for a in arg.args:
                if isinstance(a, Rational) and a == 1:
                    kept.append(a)
                    continue
                value = cls.apply(a)
                if isinstance(value, Exp):
                    if value.args[0] != a:
                        kept.append(value.args[0])
                        changed = True
                    else:
                        kept.append(a)
                else:
                    out.append(value)
            if out or changed:
                if not kept:
                    return mul(*out)
                return mul(*out, Exp(add(*kept)))
        if arg.is_zero:
            return Integer(1)
        return None

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:ExpBase._eval_conjugate
    def _eval_conjugate(self) -> Optional[Expr]:
        from .complexes import conjugate
        return exp(conjugate(self.args[0]))

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp.as_real_imag
    def _eval_as_real_imag(self, deep: bool, ignore: Optional[Expr], hints: Optional[ExpandHints] = None) -> Optional[tuple[Expr, Expr]]:
        from .complexes import as_real_imag
        from .trigonometric import cos, sin
        parts = as_real_imag(self.args[0])
        if parts is None:
            return None
        real, imaginary = parts
        if deep:
            from sympy_extras.core.function import expand_with_hints
            real, imaginary = expand_with_hints(real, hints), expand_with_hints(imaginary, hints)
        return (mul(exp(real), cos(imaginary)), mul(exp(real), sin(imaginary)))

    def fdiff(self, argindex: int) -> Expr:
        return self

    @property
    def kind(self) -> Kind:
        return NumberKind

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mpmath.mpc(mpmath.exp(values[0]))

    def as_base_exp(self) -> tuple[Expr, Expr]:
        return (E, self.args[0])

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:ExpBase._eval_transpose, _eval_adjoint
    def _eval_transpose_node(self) -> Optional[Expr]:
        return exp(self.args[0].transpose())

    def _eval_adjoint_node(self) -> Optional[Expr]:
        return exp(self.args[0].adjoint())

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp.taylor_term
    def taylor_term(self, n: int, x: Expr, previous: Optional[Expr] = None) -> Expr:
        if n < 0:
            return Integer(0)
        if n == 0:
            return Integer(1)
        if previous is not None:
            return mul(previous, x, pow(Integer(n), Integer(-1)))
        from sympy_extras.functions.combinatorial.factorials import factorial
        return mul(pow(x, Integer(n)), pow(factorial(Integer(n)), Integer(-1)))

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp._taylor
    def _taylor(self, x: Symbol, n: int) -> Expr:
        terms: list[Expr] = []
        g: Optional[Expr] = None
        for i in range(n):
            g = self.taylor_term(i, self.args[0], g)
            g = g.nseries(x, n=n)
            terms.append(g.removeO())
        return add(*terms)

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp._eval_nseries
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.add import _ceiling_int
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.function import expand_complex
        from sympy_extras.core.order import order
        from sympy_extras.core.series import _less
        from sympy_extras.core.symbol import Dummy, Wild
        from sympy_extras.functions.elementary.complexes import Sign
        from sympy_extras.simplify.powsimp import powsimp
        arg = self.args[0]
        arg_series = arg._eval_nseries(x, n, logx, Integer(0))
        if arg_series.is_Order:
            vanishing = arg_series.getn()
            if vanishing is not None and vanishing.is_Number and _less(Integer(0), vanishing):
                return add(Integer(1), arg_series)
            # (an argument of the order O(log(x)), which does not vanish: exp(-(x + 1)*log(x)) to O(1) was
            # 1 + O(log(x)), and it is 1/x + O(log(x)); sympy/sympy#32055 LG4)
            arg_series = arg._eval_nseries(x, max(n, 0) + 1, logx, Integer(0))
            if arg_series.is_Order:
                return add(Integer(1), arg_series)
        arg0 = arg_series.removeO().limit(x, Integer(0))
        if isinstance(arg0, (Infinity, NegativeInfinity)):
            # not SymPy's: an argument c*log(x) + r with r finite is x**c*exp(r) (exp((-x - 1)*log(x)), which is
            # x**(-x - 1), was its own series, and the leading term of x**(-x - 1) - log(1/x) - 1/x, which is
            # x*log(x)**2/2, was -1/x; sympy/sympy#32055 LG4)
            split = _power_of_x_apart(arg_series.removeO(), x, logx)
            if split is not None:
                c, rest = split
                remainder = arg_series.getO()
                if remainder is not None:
                    rest = add(rest, remainder)
                order_left = _ceiling_int(add(Integer(n), mul(Integer(-1), c)))
                return mul(pow(x, c), Exp(rest)._eval_nseries(x, order_left, logx, cdir)).expand()
        if isinstance(arg0, NegativeInfinity):
            return _exp_of_negative_infinity(self, arg_series, x, n, logx, cdir)
        if isinstance(arg0, Infinity):
            return self
        if arg0.is_infinite is True:
            raise PoleError("Cannot expand %s around 0" % (self,))
        # undecided sign terms in arg0
        if any(isinstance(a, Sign) for a in arg0.args):
            return self
        # an argument with a part of the order x**0 through logarithms only
        # (1/log(x)): exp of that part times the Taylor terms of the rest.
        # The Taylor terms in the whole argument left O((1/log(x))**n),
        # which is not O(x**n): exp(1/log(x)).series(x, 0, 3) raised
        # ValueError from the right and hung from the left
        from sympy_extras.core.function import _logarithmic_nseries
        logarithmic = _logarithmic_nseries(self, x, n, logx)
        if logarithmic is not None:
            return logarithmic
        t = Dummy("t")
        nterms = n
        cf: Optional[Expr]
        try:
            cf = order(arg.as_leading_term(x, logx=logx), x).getn()
        except (NotImplementedError, PoleError):
            cf = Integer(0)
        positive_cf = cf is not None and not (cf.is_Number and cf == 0) and _less(Integer(0), cf)
        if cf is not None and positive_cf:
            nterms = _ceiling_int(mul(Integer(n), pow(cf, Integer(-1))))
        exp_series = Exp(t)._taylor(t, nterms)
        shift = add(arg_series, mul(Integer(-1), arg0))
        r = mul(exp(arg0), exp_series.subs(t, shift))
        if logx is not None:
            if r.subs(logx, log(x)) == self:
                return r
        elif r == self:
            return r
        if cf is not None and positive_cf and _less(Integer(1), cf):
            r = add(r, mul(order(pow(shift, Integer(n)), x),
                           pow(x, mul(Integer(-1), add(cf, Integer(-1)), Integer(n)))))
        elif cf is not None and positive_cf:
            # the remainder of the nterms Taylor terms in the shift: O(shift**nterms), which is O(x**n) or
            # smaller. SymPy's O(shift**n) is O(x**(cf*n)), larger for cf < 1: exp(sqrt(x)) to O(x**2) was
            # 1 + sqrt(x) + O(x), and log(1 + exp(sqrt(x))) took it for O(x**2), so that its series had
            # -x/8 for x/8 (sympy/sympy#32055 LS1)
            r = add(r, order(pow(shift, Integer(nterms)), x))
        else:
            r = add(r, order(pow(shift, Integer(n)), x))
        r = r.expand()
        r = powsimp(r, deep=True, combine='exp')
        # powsimp may introduce unexpanded (-1)**Rational (SymPy's PR #17201)
        w = Wild('w', properties=[lambda e: isinstance(e, Rational) and e.q in (3, 4, 6)])
        replaced = r.replace(pow(Integer(-1), w), expand_complex(pow(Integer(-1), w)))
        return replaced if isinstance(replaced, Expr) else r

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp._eval_as_leading_term
    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.accumbounds import AccumBounds
        from sympy_extras.functions.elementary.complexes import re
        # (the leading term of the argument from the side cdir: exp(acot(x)) and exp(floor(x)) at 0 from the
        # left were exp(pi/2) and 1, the leading terms of acot(x) and floor(x) from the right; SymPy has the same)
        arg = self.args[0].cancel().as_leading_term(x, logx=logx, cdir=cdir)
        if logx is not None and arg.has(logx) and not arg.has(x):
            # not SymPy's: exp(c*logx + r) is x**c*exp(r), a power of x and no constant (the leading term of
            # x**(-x - 1) - 1/x was -1/x with the sum of logarithms, its exp(-logx) taken for a constant;
            # sympy/sympy#32055 LG4)
            split = _power_of_x_apart(arg, x, logx)
            # (a rest free of the symbol of logx: with logx = -x in Gruntz's
            # algorithm, the rest exp(digamma(x)) of -x + exp(digamma(x)),
            # which is about x - 1/2, was free of -x, and x*exp(rest) was
            # taken for the leading term of a function of the order of 1)
            if split is not None and not split[1].free_symbols & logx.free_symbols:
                return mul(pow(x, split[0]), exp(split[1]))
        arg0 = arg.subs(x, Integer(0))
        if isinstance(arg, NaN):
            return nan
        if isinstance(arg0, AccumBounds):
            # a corner case of SymPy's (its test_issue_18473): arg0 is 0,
            # AccumBounds(-oo, 0) or AccumBounds(-oo, oo), the sign of x lost at x = 0: from the left the
            # leading term is taken at -x (not SymPy's exp(-arg0), which is wrong for a leading term
            # without x: the limit of exp(sin(1/x) + 1) at 0 from the left was AccumBounds(exp(-2), 1))
            if re(cdir).is_negative is True:
                arg0 = arg.subs(x, -x).subs(x, Integer(0))
            return exp(arg0)
        if isinstance(arg0, NaN):
            arg0 = arg.limit(x, Integer(0))
        elif _unresolved_leading_term(arg, x):
            # not SymPy's: a leading term which is not c*x**e (that of x*log(catalan(1/x)) is itself) has no
            # value by substitution: 0*log(catalan(zoo)) is 0, and the limit of catalan(n)**(1/n) at oo was 1
            # for 4 (SymPy has the same)
            found = arg.limit(x, Integer(0), '-' if re(cdir).is_negative is True else '+')
            if found.is_finite is True and not found.has(x):
                arg0 = found
            else:
                raise PoleError("Cannot expand %s around 0" % (self,))
        stands_for_log = logx is not None and bool(logx.free_symbols & arg0.free_symbols)
        if not stands_for_log and (arg0.is_infinite is False or _finite_constant(arg0, x)):
            return exp(arg0)
        if re(cdir).is_negative is not True and isinstance(self.args[0], Expr):
            # an exponent c*log(x) + (a part with a limit r): the leading term is x**c*exp(r); x**(x + 1)
            # raised PoleError, and limit((x**(x + 1) - x)/(x**2*log(x)), x, 0) was oo for 1
            # (sympy/sympy#32055 LO2)
            # (with logx, the symbol which stands for log(x), the leading term of the exponent was taken
            # for a finite constant: x**(x + 1) had the leading term exp(logx), of the order of 1)
            log_split = _logarithmic_split(self.args[0], x, logx)
            if log_split is not None:
                return mul(pow(x, log_split[0]), exp(log_split[2]))
        if stands_for_log and logx is not None:
            # not SymPy's: an exponent which is a function of logx (the
            # symbol for log(x)) of its order (exp(exp(digamma(-logx))),
            # exp(digamma(-logx)) being about -logx - 1/2) is a power of x
            # hidden in what is taken for a constant: the leading term of
            # x*exp(exp(digamma(digamma(1/x)))) was of the order of x, and
            # that of 2*sqrt(E) - 2*E*x*exp(exp(digamma(digamma(1/x)))),
            # which tends to 0, 2*sqrt(E). Written x**k*exp(arg0 - k*logx)
            hidden = _hidden_power(arg0, logx)
            if hidden is not None:
                return mul(pow(x, hidden), exp(add(arg0, mul(Integer(-1), hidden, logx))))
        if stands_for_log and (arg0.is_infinite is False or _finite_constant(arg0, x)):
            return exp(arg0)
        raise PoleError("Cannot expand %s around 0" % (self,))

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp._eval_subs
    def _subs_partial(self, old: Basic, new: Basic) -> Optional[Basic]:
        """``exp(a)`` as ``E**a`` for SymPy's power substitution
        (``exp(2*x)`` with ``exp(x) -> y`` is ``y**2``)."""
        from sympy_extras.core.power import Pow, power_subs
        if not (isinstance(old, Expr) and isinstance(new, Expr)):
            return None
        target: Expr = old
        if isinstance(old, Pow):
            rewritten = exp(mul(old.exp, log(old.base)))
            if not isinstance(rewritten, Exp):
                return None
            target = rewritten
        if isinstance(target, Exp) or target == E:
            return power_subs(E, self.args[0], target, new)
        return None

    def as_numer_denom(self) -> tuple[Expr, Expr]:
        # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:ExpBase.as_numer_denom
        # (a noncommutative exponential is no denominator: exp(-a)*b was b/exp(a), recombined as b*exp(-a)
        # by normal and radsimp, sympy/sympy#32180 ST2 and ST5)
        if self.is_commutative is False:
            return (self, Integer(1))
        arg = self.args[0]
        # (not the sign of a positive argument: for a negative symbol g, exp(g) was 1/exp(-g) and exp(-g)
        # was 1/exp(g) again, and abs_(exp(g)) never ended)
        if arg.is_negative is True or (arg.is_positive is not True and arg.could_extract_minus_sign()):
            return (Integer(1), exp(mul(Integer(-1), arg)))
        return (self, Integer(1))

    def _eval_facts(self) -> dict[str, bool]:
        arg = facts_of(self.args[0])
        facts: dict[str, bool] = {'commutative': True}
        # exp is zero only at -oo; not decided for an extended real argument which may be -oo (SymPy has
        # False, and exp(e) > 0, for it). A symbol without assumptions counts as finite here
        at_infinity = isinstance(self.args[0], NegativeInfinity)
        above = bool(arg.get('finite')) or bool(arg.get('extended_nonnegative'))
        if arg.get('infinite') and arg.get('extended_negative'):
            facts.update(zero=True, real=True, finite=True)
        elif at_infinity or above or not (arg.get('extended_real') or arg.get('infinite')):
            # (an infinite argument may be -oo: sympy/sympy#31291, N7)
            facts['zero'] = at_infinity
        if arg.get('extended_real'):
            facts['extended_real'] = True
            if above:
                facts['extended_positive'] = True
            else:
                facts['extended_nonnegative'] = True
        if arg.get('real'):
            facts.update(real=True, positive=True)
        if arg.get('finite'):
            facts.update(finite=True, zero=False)
        if arg.get('complex'):
            facts['complex'] = True
        # Lindemann-Weierstrass: exp of a nonzero algebraic number is
        # transcendental; exp(q*pi*I) for a rational q is a root of unity
        if arg.get('zero') is False:
            if arg.get('algebraic'):
                facts['algebraic'] = False
            if arg.get('rational'):
                facts['rational'] = False
        coefficient = _coefficient_of_pi_i(self.args[0]) if isinstance(self.args[0], Mul) else None
        if coefficient is not None and coefficient.is_rational:
            facts['algebraic'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log
class Log(DefinedFunction):
    """The natural logarithm ``log(x)`` (principal branch), unevaluated
    (``log`` evaluates; ``log(x, b)`` is ``log(x)/log(b)``).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions.elementary.exponential import Log
    >>> p = Symbol('p', positive=True)
    >>> Log(p).is_real, Log(p + 1).is_positive
    (True, True)
    """

    function_name = 'log'
    elementary_numeric = True
    # PORTED FROM SYMPY: _singularities
    singularities: Union[None, bool, tuple[Expr, ...]] = (Integer(0), zoo)
    nargs = frozenset({1})
    call_nargs = frozenset({1, 2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [arg] = args
        if isinstance(arg, Rational):
            if arg.p == 0:
                return zoo
            if arg == 1:
                return Integer(0)
            if arg.p == 1:
                return mul(Integer(-1), cls.apply(Integer(arg.q)))
        if isinstance(arg, (Infinity, NegativeInfinity)):
            return oo
        if isinstance(arg, NaN):
            return nan
        if isinstance(arg, Exp) and arg.args[0].is_extended_real:
            return arg.args[0]
        if isinstance(arg, ExpPolar):
            # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log.eval (exp_polar)
            from sympy_extras.functions.elementary.complexes import unpolarify
            return unpolarify(arg.args[0])
        from sympy_extras.core.accumbounds import AccumBounds, accum_bounds
        if isinstance(arg, AccumBounds):
            # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log.eval (AccumBounds)
            if arg.min.is_positive is True:
                return accum_bounds(cls.apply(arg.min), cls.apply(arg.max))
            if arg.min.is_zero is True:
                return accum_bounds(-oo, cls.apply(arg.max))
            return nan
        if isinstance(arg, Mul) and arg.is_number and any(isinstance(a, ExpPolar) for a in arg.args):
            # not in SymPy, whose log(2*exp_polar(I*pi)) is log(-2*exp_polar(I*pi)) + I*pi (the rule of the
            # negative numbers), 2*I*pi too much: the angle of a polar number is that of its exponent
            from sympy_extras.functions.elementary.complexes import unpolarify
            modulus = mul(*[a for a in arg.args if not isinstance(a, ExpPolar)])
            if modulus.is_positive:
                return add(cls.apply(modulus), *[unpolarify(_expr_of(a.args[0])) for a in arg.args
                                                 if isinstance(a, ExpPolar)])
            return None
        if arg.is_number:
            if arg.is_negative:
                return add(mul(pi, I), cls.apply(mul(Integer(-1), arg)))
            if isinstance(arg, ComplexInfinity):
                return zoo
            if isinstance(arg, Exp1):
                return Integer(1)
        if arg.is_zero:
            return zoo
        if not isinstance(arg, Add):
            coeff = arg.as_coefficient(I)
            if coeff is not None:
                if isinstance(coeff, (Infinity, NegativeInfinity)):
                    return oo
                if isinstance(coeff, Rational):
                    if coeff.p >= 0:
                        return add(mul(pi, I, Rational(1, 2)), cls.apply(coeff))
                    return add(mul(Integer(-1), pi, I, Rational(1, 2)), cls.apply(mul(Integer(-1), coeff)))
        if arg.is_number and arg.is_algebraic:
            # arg = coeff*(r + i*I) with coeff > 0: the purely imaginary case
            # (SymPy's further case r != 0 uses the arctangent table, not ported)
            coefficient, rest = arg.as_independent(I, as_Add=False)
            if coefficient.is_negative:
                coefficient, rest = mul(Integer(-1), coefficient), mul(Integer(-1), rest)
            rest = expand_mul(rest)
            real_part, imaginary_term = rest.as_independent(I, as_Add=True)
            imaginary_part = imaginary_term.as_coefficient(I)
            if coefficient.is_real and imaginary_part is not None and not _is_zero(imaginary_part) \
                    and imaginary_part.is_real and real_part.is_real:
                if real_part.is_zero:
                    if imaginary_part.is_positive:
                        return add(mul(pi, I, Rational(1, 2)), cls.apply(mul(coefficient, imaginary_part)))
                    if imaginary_part.is_negative:
                        return add(mul(Integer(-1), pi, I, Rational(1, 2)),
                                   cls.apply(mul(coefficient, mul(Integer(-1), imaginary_part))))
                else:
                    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log.eval
                    # (the arguments with rational multiples of pi)
                    return _log_of_angle(cls, coefficient, rest, real_part, imaginary_part)
        return None

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log.as_real_imag
    def _eval_as_real_imag(self, deep: bool, ignore: Optional[Expr], hints: Optional[ExpandHints] = None) -> Optional[tuple[Expr, Expr]]:
        # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log.as_real_imag
        from sympy_extras.core.function import expand_with_hints
        from .complexes import abs_, arg
        z = expand_with_hints(self.args[0], hints) if deep else self.args[0]
        modulus = abs_(z)
        if modulus == z:
            return (self, Integer(0))
        if hints is not None and hints.log:
            return (expand_with_hints(log(modulus), hints, complex=False), arg(z))
        return (log(modulus), arg(z))

    def fdiff(self, argindex: int) -> Expr:
        return pow(self.args[0], Integer(-1))

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log.taylor_term
    def taylor_term(self, n: int, x: Expr, previous: Optional[Expr] = None) -> Expr:
        """The ``n``-th term of the series of ``log(1 + x)``."""
        from sympy_extras.simplify.powsimp import powsimp
        if n < 0:
            return Integer(0)
        if n == 0:
            return x
        if previous is not None:
            return powsimp(mul(Integer(-n), previous, x, pow(Integer(n + 1), Integer(-1))), deep=True, combine='exp')
        return mul(Integer(1 - 2 * (n % 2)), pow(x, Integer(n + 1)), pow(Integer(n + 1), Integer(-1)))

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log._eval_nseries
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.add import _ceiling_int
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.expr import factors_of
        from sympy_extras.core.function import _expand_logs
        from sympy_extras.core.order import Order, order
        from sympy_extras.core.series import _less
        from sympy_extras.core.symbol import Dummy, Wild
        from sympy_extras.functions.elementary.complexes import im
        from sympy_extras.simplify.simplify import logcombine
        arg = self.args[0]
        if arg == x:
            return log(x) if logx is None else logx
        t = Dummy('t', positive=True)
        if cdir.is_Number and cdir == 0:
            cdir = Integer(1)
        z = arg.subs(x, mul(cdir, t))
        wk, wl = Wild("k"), Wild("l")
        matched = z.match(mul(wk, pow(t, wl)))
        if matched is not None and wk in matched and wl in matched:
            k, l = _expr_of(matched[wk]), _expr_of(matched[wl])
            if l != Integer(0) and not l.has(t) and not k.has(t):
                r = mul(l, log(x) if logx is None else logx)
                return add(r, log(k), mul(Integer(-1), l, log(cdir)))

        def coeff_exp(term: Expr) -> tuple[Expr, Expr]:
            coeff: Expr = Integer(1)
            exponent: Expr = Integer(0)
            for factor in factors_of(term):
                if factor.has(t):
                    base, exponent = factor.as_base_exp()
                    if base != t:
                        try:
                            return term.leadterm(t)
                        except ValueError:
                            return term, Integer(0)
                else:
                    coeff = mul(coeff, factor)
            return coeff, exponent

        nn: Expr = Integer(n)
        a: Expr
        b: Expr
        try:
            a, b = z.leadterm(t, logx=logx, cdir=1)
        except (ValueError, NotImplementedError, PoleError):
            m = n
            s = z._eval_nseries(t, m, logx, Integer(1))
            while s.is_Order:
                m += 1
                s = z._eval_nseries(t, m, logx, Integer(1))
            nn = Integer(m)
            try:
                a, b = s.removeO().leadterm(t, cdir=1)
            except ValueError:
                a, b = s.removeO().as_leading_term(t, cdir=1), Integer(0)
        # the operators, as SymPy (the accumulation bounds absorb real factors)
        p = (z / (a * t**b) - 1).cancel()
        p = p._eval_nseries(t, _ceiling_int(nn), logx, Integer(1))
        if isinstance(p, Add) and p.has(Float):
            # z/(a*t**b) - 1 tends to 0: a constant term is the rounding residue of Float coefficients (the series of
            # log((x + 0.491)/(0.509 - x)) was its constant term alone, the residue -2.2e-16 taken for the leading
            # term of p; SymPy has the bug too)
            p = add(*[term for term in p.args if not (term.is_number and term.has(Float))])
        if p.has(Exp):
            p = logcombine(p)
        if isinstance(p, Order):
            found = p.getn()
            if found is not None:
                nn = found
        _, d = coeff_exp(p)
        logx_ = log(x) if logx is None else logx
        # (a leading coefficient with t in logarithms, 1 + 1/log(t) for log(1 + 1/log(x)), is written in x: the
        # dummy t was left in the series)
        a_x = a.subs(t, mul(x, pow(cdir, Integer(-1)))) if a.has(t) else a
        if d.is_positive is not True:
            res = add(log(a_x), mul(Integer(-1), b, log(cdir)), mul(b, logx_))
            expr = _expand_logs(self, True, True, False)
            if not a.could_extract_minus_sign() and logx_.could_extract_minus_sign():
                _res = _expand_logs(res.subs(mul(Integer(-1), logx_), mul(Integer(-1), log(x))), True, True, False)
            else:
                _res = _expand_logs(res.subs(logx_, log(x)), True, True, False)
            if _res == expr:
                return res
            return add(res, order(pow(x, nn), x))

        def product(d1: dict[Expr, Expr], d2: dict[Expr, Expr]) -> dict[Expr, Expr]:
            res: dict[Expr, Expr] = {}
            for e1 in d1:
                for e2 in d2:
                    ex = add(e1, e2)
                    if _less(ex, nn):
                        res[ex] = add(res.get(ex, Integer(0)), mul(d1[e1], d2[e2]))
            return res

        pterms: dict[Expr, Expr] = {}
        removed = p.removeO()
        for term in (removed.args if isinstance(removed, Add) else (removed,)):
            if not isinstance(term, Expr):
                continue
            co1, e1 = coeff_exp(term)
            pterms[e1] = add(pterms.get(e1, Integer(0)), co1)
        kk = 1
        terms: dict[Expr, Expr] = {}
        pk = pterms
        while _less(mul(Integer(kk), d), nn):
            coeff = mul(Integer(-1), pow(Integer(-1), Integer(kk)), pow(Integer(kk), Integer(-1)))
            for ex in pk:
                terms[ex] = add(terms.get(ex, Integer(0)), mul(coeff, pk[ex]))
            pk = product(pk, pterms)
            kk += 1
        res = add(log(a_x), mul(Integer(-1), b, log(cdir)), mul(b, logx_))
        for ex in terms:
            res = add(res, mul(terms[ex].cancel(), pow(t, ex)))
        if a.is_negative is True and im(z) != Integer(0):
            res = add(res, _branch_jump(z, t))
        res = res.subs(t, mul(x, pow(cdir, Integer(-1))))
        return add(res, order(pow(x, nn), x))

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log._eval_as_leading_term
    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.coreerrors import PoleError
        from sympy_extras.core.symbol import Dummy
        from sympy_extras.functions.elementary.complexes import im
        # the steps of SymPy's PR #23592
        arg0 = self.args[0].together()
        t = Dummy('t', positive=True)
        if cdir.is_Number and cdir == 0:
            cdir = Integer(1)
        z = arg0.subs(x, mul(cdir, t))
        try:
            c, e = z.leadterm(t, logx=logx, cdir=1)
        except ValueError:
            return log(arg0.as_leading_term(x, logx=logx, cdir=cdir))
        if c.has(t):
            c = c.subs(t, mul(x, pow(cdir, Integer(-1))))
            if e != Integer(0):
                raise PoleError("Cannot expand %s around 0" % (self,))
            return log(c)
        if c == Integer(1) and e == Integer(0):
            # (from the side cdir: log(ceiling(x)) at 1 from the left was 1, the leading term of ceiling(x) - 1
            # from the right; sympy/sympy#32055 LF3)
            return add(arg0, Integer(-1)).as_leading_term(x, logx=logx, cdir=cdir)
        res = add(log(c), mul(Integer(-1), e, log(cdir)), mul(e, log(x) if logx is None else logx))
        if c.is_negative is True and im(z) != Integer(0):
            res = add(res, _branch_jump(z, t))
        return res

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        if values[0] == 0:
            return None
        return mpmath.mpc(mpmath.log(values[0]))

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value at a polar argument: ``2*pi*I*n`` more on the sheet
        ``n``."""
        from sympy_extras.functions.elementary.complexes import polar_sheet
        sheet = polar_sheet(self.args[0], prec)
        return None if sheet is None else mpmath.mpc(mpmath.log(sheet[0]) + 2j * mpmath.pi * sheet[1])

    def _eval_facts(self) -> dict[str, bool]:
        arg = self.args[0]
        a = facts_of(arg)
        facts: dict[str, bool] = {'commutative': True}
        if a.get('extended_positive') is True:
            facts['extended_real'] = True
        elif a.get('extended_positive') is False and (a.get('finite') or a.get('extended_real') is False):
            # (not SymPy's, for every argument which is not positive: log(-oo) is oo)
            facts['extended_real'] = False
        if a.get('positive') and a.get('finite'):
            facts['real'] = True
        if a.get('complex') and a.get('zero') is False:
            facts['complex'] = True
        if a.get('zero'):
            facts['finite'] = False
        elif a.get('finite') and a.get('zero') is False:
            facts['finite'] = True
        elif a.get('finite') is False or _infinite_factor(arg):
            # the logarithm of an infinite argument is infinite, and that of zoo*b is zoo or, at b = 0, nan:
            # never finite (0*log(zoo*b) was 0, and the value of log(c/a**5)/log(a) at a = 0, which is
            # nan, was 0: sympy/sympy#17528)
            facts['finite'] = False
        shifted = facts_of(add(arg, Integer(-1)))
        # (an extended real argument may be -oo, and log(-oo) is oo)
        above = bool(a.get('finite') or a.get('extended_nonnegative') or not a.get('extended_real'))
        if shifted.get('extended_positive') is True or shifted.get('extended_positive') is False and above:
            facts['extended_positive'] = shifted['extended_positive']
        if shifted.get('zero') is not None:
            facts['zero'] = shifted['zero']
        if shifted.get('extended_nonnegative') is True or shifted.get('extended_nonnegative') is False and above:
            facts['extended_nonnegative'] = shifted['extended_nonnegative']
        # log(1) = 0 is rational; the log of another rational (algebraic)
        # number is irrational (transcendental)
        if shifted.get('zero') is True:
            facts.update(rational=True, algebraic=True)
        elif shifted.get('zero') is False:
            if a.get('rational'):
                facts['rational'] = False
            if a.get('algebraic'):
                facts['algebraic'] = False
        return facts


def _infinite_factor(e: Expr) -> bool:
    """Whether ``e`` is a product with a factor ``oo``, ``-oo`` or ``zoo``:
    infinite, or nan where the other factors vanish."""
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.numbers import ComplexInfinity, Infinity, NegativeInfinity
    return isinstance(e, Mul) and any(isinstance(f, (ComplexInfinity, Infinity, NegativeInfinity)) for f in e.args)


def _is_zero(e: Expr) -> bool:
    return e.is_Number and e == 0


_LOG_ATAN: dict[Expr, Expr] = {}


# PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:_log_atan_table
def _log_atan_table() -> dict[Expr, Expr]:
    """``tan(a) -> a`` for the angles of the first quadrant with algebraic
    tangents."""
    global _LOG_ATAN
    if not _LOG_ATAN:
        from sympy_extras.core.power import sqrt
        s2, s3, s5 = sqrt(Integer(2)), sqrt(Integer(3)), sqrt(Integer(5))
        one = Integer(1)
        entries: list[tuple[Expr, Expr]] = [
            (s3, pi / 3), (one, pi / 4), (sqrt(5 - 2 * s5), pi / 5),
            (s2 * sqrt(5 - s5) / (1 + s5), pi / 5), (sqrt(5 + 2 * s5), pi * Rational(2, 5)),
            (s2 * sqrt(s5 + 5) / (-1 + s5), pi * Rational(2, 5)), (s3 / 3, pi / 6), (s2 - 1, pi / 8),
            (sqrt(2 - s2) / sqrt(s2 + 2), pi / 8), (s2 + 1, pi * Rational(3, 8)),
            (sqrt(s2 + 2) / sqrt(2 - s2), pi * Rational(3, 8)), (sqrt(1 - 2 * s5 / 5), pi / 10),
            ((-s2 + sqrt(Integer(10))) / (2 * sqrt(s5 + 5)), pi / 10), (sqrt(1 + 2 * s5 / 5), pi * Rational(3, 10)),
            ((s2 + sqrt(Integer(10))) / (2 * sqrt(5 - s5)), pi * Rational(3, 10)), (2 - s3, pi / 12),
            ((-1 + s3) / (1 + s3), pi / 12), (2 + s3, pi * Rational(5, 12)),
            ((1 + s3) / (-1 + s3), pi * Rational(5, 12))]
        # built apart and published by one assignment: a time limit firing
        # during the first build left a half-filled table for the process
        _LOG_ATAN = dict(entries)
    return _LOG_ATAN


def _log_of_angle(cls: type[Log], coefficient: Expr, rest: Expr, real_part: Expr,
                  imaginary_part: Expr) -> Optional[Expr]:
    """``log(coefficient*(r + i*I)) = log(|...|) + I*a`` when ``i/r`` is the
    tangent of a rational multiple ``a`` of pi in the table."""
    from sympy_extras.functions.elementary.complexes import abs_
    from sympy_extras.simplify.ratsimp import ratsimp
    t = (imaginary_part / real_part).cancel()
    t1 = (-t).cancel()
    table = _log_atan_table()
    if t in table:
        modulus = ratsimp(coefficient * abs_(rest))
        if real_part.is_positive is True:
            return cls.apply(modulus) + I * table[t]
        return cls.apply(modulus) + I * (table[t] - pi)
    if t1 in table:
        modulus = ratsimp(coefficient * abs_(rest))
        if real_part.is_positive is True:
            return cls.apply(modulus) + I * (-table[t1])
        return cls.apply(modulus) + I * (pi - table[t1])
    return None


def _expr_of(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


# PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:log._eval_nseries (the branch cut)
def _branch_jump(z: Expr, t: Symbol) -> Expr:
    """-2*I*pi*Heaviside(-im(c), 0) for the first non-real term c*t**e
    among the first five of the series of z (the jump of log across
    its branch cut), 0 when they are real."""
    from sympy_extras.core.numbers import pi
    from sympy_extras.functions.elementary.complexes import im
    from sympy_extras.functions.special.delta_functions import heaviside
    term: Expr = Integer(0)
    i = 0
    for i, term in enumerate(z.lseries(t)):
        if term.is_real is not True or i == 5:
            break
    if i < 5:
        coeff, _ = term.as_coeff_exponent(t)
        return mul(Integer(-2), I, pi, heaviside(mul(Integer(-1), im(coeff)), Integer(0)))
    return Integer(0)


def exp(x: ExprLike) -> Expr:
    """The exponential of ``x``, evaluated."""
    return Exp.apply(x)


def log(x: ExprLike, base: Optional[ExprLike] = None) -> Expr:
    """The natural logarithm of ``x``, evaluated; ``log(x, b)`` is
    ``log(x)/log(b)``, with the powers of an integer base taken out of a
    rational argument (``log(24, 2) = 3 + log(3)/log(2)``)."""
    arg = to_expr(x)
    if base is None:
        return Log.apply(arg)
    b = to_expr(base)
    if isinstance(b, Rational) and b == 1:
        return nan if isinstance(arg, Rational) and arg == 1 else zoo
    if isinstance(b, Exp1):
        return Log.apply(arg)
    if isinstance(b, Rational) and b.q == 1 and b.p > 1 and isinstance(arg, Rational) and arg.p != 0:
        n = _multiplicity(b.p, abs(arg.p)) - _multiplicity(b.p, arg.q)
        if n:
            rest = mul(arg, pow(b, Integer(-n)))
            return add(Integer(n), mul(Log.apply(rest), pow(Log.apply(b), Integer(-1))))
    return mul(Log.apply(arg), pow(Log.apply(b), Integer(-1)))


def _fuzzy_not(v: Optional[bool]) -> Optional[bool]:
    return None if v is None else not v


# PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:LambertW
class LambertW(DefinedFunction):
    """The Lambert W function ``LambertW(x)`` (principal branch) and its
    branch ``LambertW(x, k)``, unevaluated (``lambertw`` evaluates): the
    inverse of ``w*exp(w)``.

    Examples
    ========

    >>> from sympy_extras.core import E, Integer, Symbol, pi
    >>> from sympy_extras.functions.elementary.exponential import lambertw, log
    >>> x = Symbol('x')
    >>> lambertw(E), lambertw(-1/E), lambertw(-pi/2), lambertw(0, 1), lambertw(x, 0), lambertw(-2*E**-2, -1)
    (1, -1, I*pi/2, -oo, LambertW(x), -2)
    >>> lambertw(x).diff(x)
    LambertW(x)/(x*(LambertW(x) + 1))
    """

    function_name = 'LambertW'
    elementary_numeric = True
    # PORTED FROM SYMPY: _singularities
    singularities: Union[None, bool, tuple[Expr, ...]] = (-pow(E, Integer(-1)), zoo)
    nargs = frozenset({1, 2})
    call_nargs = frozenset({1, 2})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        x = args[0]
        k: Expr = args[1] if len(args) > 1 else Integer(0)
        if len(args) > 1 and k.is_zero:
            return lambertw(x)
        minus_one_over_e = mul(Integer(-1), pow(E, Integer(-1)))
        if k.is_zero:
            if x.is_zero:
                return Integer(0)
            if isinstance(x, Exp1):
                return Integer(1)
            if x == minus_one_over_e:
                return Integer(-1)
            log2 = log(Integer(2))
            if x == mul(Rational(-1, 2), log2):
                return mul(Integer(-1), log2)
            if x == mul(Integer(2), log2):
                return log2
            if x == mul(Rational(-1, 2), pi):
                return mul(I, pi, Rational(1, 2))
            if x == exp(add(Integer(1), E)):
                return E
            if isinstance(x, Infinity):
                return x
        if _fuzzy_not(k.is_zero):
            if x.is_zero:
                return NegativeInfinity()
        if k == Integer(-1):
            if x == mul(Rational(-1, 2), pi):
                return mul(Rational(-1, 2), I, pi)
            if x == minus_one_over_e:
                return Integer(-1)
            if x == mul(Integer(-2), exp(Integer(-2))):
                return Integer(-2)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex == 1:
            w = self
            return mul(w, pow(mul(self.args[0], add(Integer(1), w)), Integer(-1)))
        return DefinedFunction.fdiff(self, argindex)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        x = values[0]
        k = values[1] if len(values) > 1 else mpmath.mpc(0)
        if mpmath.im(k) != 0 or mpmath.re(k) != int(mpmath.re(k)):
            return None
        if x == 0 and k != 0:
            return None
        return mpmath.mpc(mpmath.lambertw(x, int(mpmath.re(k))))

    def _eval_facts(self) -> dict[str, bool]:
        x = self.args[0]
        k: Expr = self.args[1] if len(self.args) > 1 else Integer(0)
        facts: dict[str, bool] = {'commutative': True}
        shifted = add(x, pow(E, Integer(-1)))
        real: Optional[bool] = None
        if k.is_zero:
            if shifted.is_positive:
                real = True
            elif shifted.is_negative:  # (not at -1/E, where the value is -1)
                real = False
            # (not SymPy's, which decides LambertW(1) > 0 by a numerical value)
            if x.is_positive:
                facts['extended_positive'] = True
            elif real and x.is_negative:
                facts['extended_negative'] = True
        elif add(k, Integer(1)).is_zero:
            # real on [-1/E, 0) and -oo at 0 (SymPy's conditions are the opposite ones, False for every
            # negative x)
            if x.is_negative and shifted.is_nonnegative:
                real = True
            elif x.is_positive or shifted.is_negative:
                real = False
        elif _fuzzy_not(k.is_zero) and _fuzzy_not(add(k, Integer(1)).is_zero):
            if x.is_extended_real:
                if x.is_zero is False:
                    real = False
                else:
                    facts['real'] = False  # (-oo at 0)
        if real is not None:
            facts['extended_real'] = real
        a = facts_of(x)
        if k.is_zero or a.get('zero') is False:
            if a.get('finite') is not None:
                facts['finite'] = a['finite']
        elif a.get('zero') and _fuzzy_not(k.is_zero):
            facts['finite'] = False
        if len(self.args) == 1:
            if a.get('zero') is not None:
                facts['zero'] = a['zero']
        else:
            kz = facts_of(k).get('zero')
            if a.get('zero') is False or kz is False:
                facts['zero'] = False
            elif a.get('zero') and kz:
                facts['zero'] = True
        if a.get('zero') is False and a.get('algebraic'):
            facts['algebraic'] = False
        return facts


def lambertw(x: ExprLike, k: Optional[ExprLike] = None) -> Expr:
    """``LambertW(x)`` or the branch ``LambertW(x, k)``, evaluated."""
    if k is None:
        return LambertW.apply(to_expr(x))
    return LambertW.apply(to_expr(x), to_expr(k))


#: SymPy's alias of ``log``
ln = log



# PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp_polar
class ExpPolar(DefinedFunction):
    """The exponential on the Riemann surface of the logarithm,
    ``exp_polar(z)``: it never evaluates (``exp_polar(2*I*pi)`` is not
    ``1``), its powers are ``exp_polar(z*b)``, its modulus is
    ``exp(re(z))``; numerically it is ``exp(z)`` for ``-pi < im(z) <= pi``."""

    function_name = 'exp_polar'
    # SymPy's exp_polar takes any number of arguments (nargs Naturals0)
    sympy_variadic = True
    # PORTED FROM SYMPY: _singularities
    singularities: Union[None, bool, tuple[Expr, ...]] = (zoo,)
    unbranched = True

    def _eval_power_node(self, exponent: Expr) -> Optional[Expr]:
        return exp_polar(mul(self.args[0], exponent))

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp_polar.as_base_exp
    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:ExpBase._eval_transpose, _eval_adjoint
    def _eval_transpose_node(self) -> Optional[Expr]:
        return exp_polar(self.args[0].transpose())

    def _eval_adjoint_node(self) -> Optional[Expr]:
        return exp_polar(self.args[0].adjoint())

    def as_base_exp(self) -> tuple[Expr, Expr]:
        """``(exp_polar(1), z)``, so that products collect the exponents
        (``exp_polar(1)*exp_polar(2)`` is ``exp_polar(3)``, ``exp_polar(x)*
        exp_polar(-x)`` is ``1``); ``(self, 1)`` for ``exp_polar(0)``."""
        if self.args[0].is_zero:
            return (self, Integer(1))
        return (ExpPolar(Integer(1)), self.args[0])

    # SymPy's exp_polar has no fdiff: its derivative stays unevaluated
    # (Derivative(exp_polar(x), x))

    # PORTED FROM SYMPY: sympy/functions/elementary/exponential.py:exp_polar._eval_evalf (the value of exp)
    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value of ``exp(z)`` when it evaluates to another node
        (``exp_polar(I*pi)`` is ``-1`` exactly, as SymPy's ``exp(I*pi)``),
        for ``-pi < im(z) <= pi`` only; ``None`` to fall back to
        :meth:`numeric`."""
        from sympy_extras.core.evalf import numeric_value
        from .complexes import im
        z = self.args[0]
        part = numeric_value(im(z), prec)
        if part is None or mpmath.im(part) != 0:
            return None
        with working_precision(prec):
            if not -mpmath.pi < mpmath.re(part) <= mpmath.pi:
                return None
        value = exp(z)
        if isinstance(value, Exp):
            return None
        return numeric_value(value, prec)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        z = values[0]
        if not -mpmath.pi < mpmath.im(z) <= mpmath.pi:
            return None
        value = mpmath.exp(z)
        if mpmath.im(z) > 0 and mpmath.im(value) < 0:
            return mpmath.mpc(mpmath.re(value))
        return mpmath.mpc(value)

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True, 'polar': True, 'zero': False}
        argument = facts_of(self.args[0])
        if argument.get('extended_real'):
            facts['extended_real'] = True
        z = self.args[0]
        if z.is_number and not z.free_symbols:
            # SymPy decides the sign of a number by its value, exp(z) for
            # -pi < im(z) <= pi: exp_polar(1) is positive, exp_polar(I*pi)
            # negative
            from .complexes import as_real_imag
            parts = as_real_imag(z)
            if parts is not None and facts_of(parts[0]).get('real'):
                ratio = parts[1] / pi
                if ratio.is_zero:
                    facts.update(extended_real=True, real=True, positive=True, negative=False)
                elif ratio.is_Number and ratio == 1:
                    facts.update(extended_real=True, real=True, positive=False, negative=True)
        return facts


def exp_polar(z: ExprLike) -> Expr:
    """``exp_polar(z)`` (never evaluates)."""
    return ExpPolar.apply(to_expr(z))


COMMUTING_WITH_ARGS.add(Exp)


def _hidden_power(a: Expr, logx: Expr) -> Optional[Expr]:
    """``k``, the limit of ``a/logx`` as ``logx`` (which stands for
    ``log(x)``: a symbol, or a nonzero number times a symbol, ``-x`` in
    Gruntz's algorithm) goes to ``-oo``, when it is a nonzero real number:
    ``exp(a)`` is then ``x**k`` times a function of ``logx`` which varies
    more slowly than any power of ``x``. ``None`` when the limit is 0,
    infinite or not found, and when ``logx`` is of another form (the
    leading term is then what it was: ``exp(a)``, or ``PoleError``)."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import Limit, limit
    c, s = logx.as_coeff_Mul()
    if not isinstance(s, Symbol) or not c.is_number or c.is_extended_real is not True or c.is_zero is not False:
        return None
    # (logx goes to -oo: s to -oo for a positive c)
    toward: Expr = NegativeInfinity() if c.is_positive is True else Infinity()
    try:
        k = limit(mul(a, pow(logx, Integer(-1))), s, toward)
    except (NotImplementedError, PoleError, ValueError):
        return None
    if isinstance(k, Limit) or k.has(s) or not k.is_number or k.is_extended_real is not True \
            or k.is_finite is not True or k.is_zero is not False:
        return None
    return k


def _finite_constant(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is free of ``x`` and of the infinities, and each of
    its symbols stands for a finite number (a plain symbol does, see
    ``docs/conventions.md``; one declared infinite or extended real does
    not): ``I*pi*D``, the leading term of ``D*log(N - 1)`` at ``N = 0``,
    whose ``is_infinite`` is ``None``, made the series of ``(N - 1)**D``
    raise ``PoleError`` (sympy/sympy#6235, #6236)."""
    from sympy_extras.core.numbers import ComplexInfinity, Infinity, NaN, NegativeInfinity
    if e.has(x) or e.has(Infinity, NegativeInfinity, ComplexInfinity, NaN):
        return False
    return all(s.is_finite is True or (s.is_infinite is not True and s.is_extended_real is not True)
               for s in e.free_symbols)


def _unresolved_leading_term(lead: Expr, x: Symbol) -> bool:
    """Whether the leading term ``lead`` has a term which is not
    ``c*x**e*log(x)**k`` with ``c`` free of ``x``."""
    for t in Add.make_args(lead):
        coeff, _ = t.as_coeff_exponent(x)
        for factor in Mul.make_args(coeff):
            base = factor.base if isinstance(factor, Pow) else factor
            if base.has(x) and not (isinstance(base, Log) and base.args[0] == x):
                return True
    return False
