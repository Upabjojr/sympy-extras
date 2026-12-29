"""The classical hints of SymPy's ``dsolve`` on the objects of the core.

:func:`dsolve` solves an ordinary differential equation in one unknown
function by the methods of the textbooks, as SymPy's
:func:`sympy.solvers.ode.dsolve` does with its hints:

* **linear equations** ``a_n y^(n) + ... + a_0 y = b``: a basis of the
  homogeneous equation, from the roots of the characteristic polynomial
  for constant coefficients (``nth_linear_constant_coeff_homogeneous``:
  ``x**k exp(a x) cos(b x)``, ``x**k exp(a x) sin(b x)`` for a pair of
  conjugate roots ``a +- b I``), of the indicial polynomial for Euler's
  equations ``a_i = c_i x**i`` (``nth_linear_euler_eq_homogeneous``:
  ``x**a log(x)**k cos(b log(x))``, ...), by a quadrature for the first
  order (``1st_linear``), by reduction to the lowest derivative present
  (``nth_order_reducible``) and otherwise by the algorithms of
  :mod:`~sympy_extras.solvers.linear_ode` for rational coefficients
  (rational and hyperexponential solutions, Kovacic's algorithm); the
  particular solution of an inhomogeneous equation by variation of
  parameters (:func:`~sympy_extras.solvers.factorization.variation_of_parameters`,
  which gives what SymPy's undetermined coefficients give when the
  quadratures are elementary), and, for constant coefficients and
  Euler's equations with parameters or irrational numbers, by
  undetermined coefficients (``nth_linear_constant_coeff_undetermined_coefficients``,
  the right-hand side a sum of ``x**j exp(s x) cos(w x + phi)``, ``x**j
  exp(s x) sin(w x + phi)``, or of ``x**s log(x)**j cos(w log(x) + phi)``,
  ... for Euler's equations: linear algebra over the field of the
  parameters, no quadrature);
* **first order equations** ``y' = R(x, y)``: ``separable`` ones
  (``R = g(x) h(y)``), ``Bernoulli`` ones (``R = P y + Q y**n``),
  ``1st_exact`` ones (``M + N y' = 0`` with ``M_y = N_x``) and those with
  homogeneous coefficients (``R(x, x u) = R(1, u)``,
  ``1st_homogeneous_coeff_subs_dep_div_indep``), the implicit solutions
  made explicit when the relation is inverted by elementary steps;
* **factorable** equations, whose left hand side is a product: the
  solutions of each factor.

The general solution is written with the constants ``C1, C2, ...``
(those not already in the equation), and is a list of equations
``Eq(f(x), ...)`` or implicit ones, as SymPy's are. The cases of the
isolated values of the parameters are not made here: the callers make
them (:mod:`sympy_extras.solvers._special_values`).

The module works on the objects of the core and imports no SymPy: the
quadratures come from the native indefinite integration
(:func:`~sympy_extras.integrals.indefinite.closed_antiderivative`, an
:class:`~sympy_extras.integrals.integral.Integral` left where none is
found), the roots of the characteristic polynomials from the native
:func:`~sympy_extras.polys.polyroots.roots`.

Ported from SymPy's ``sympy.solvers.ode.single`` (the solvers of the
hints listed above), rewritten on the typed core.

References
==========

.. [Tenenbaum] M. Tenenbaum, H. Pollard, Ordinary Differential Equations,
   Dover 1963, lessons 6-11 (first order), 19-21 (constant coefficients),
   38 (Euler's equation), 40 (variation of parameters).

Examples
========

>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.solvers.dsolve import dsolve
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> dsolve(y.diff(x, 2) + y, y)
[Eq(y(x), C1*sin(x) + C2*cos(x))]
>>> dsolve(x**2*y.diff(x, 2) - 2*y, y)
[Eq(y(x), C1/x + C2*x**2)]
>>> dsolve(y.diff(x) - x*y**2, y)
[Eq(y(x), 1/(-C1 - x**2/2))]
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/solvers/ode/single.py, sympy/solvers/ode/ode.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: the solvers of the hints as typed functions on the core, no
# classification table; variation of parameters for the particular solutions.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import AppliedUndef, Derivative, diff, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Float, I, Integer, Number, Rational, nan, number_from_fraction, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Asinh, sinh
from sympy_extras.functions.elementary.trigonometric import cos, sin
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel, factor
from sympy_extras._timeout import attempt
from sympy_extras.settings import settings

__all__ = ['dsolve', 'explicit_solution', 'solution_parts', 'linear_coefficients', 'linear_basis']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: what the polynomial routines raise on coefficients they cannot take
_FAILURES = (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError)


# ---------------------------------------------------------------------------
# helpers

def _sum(terms: Sequence[Expr]) -> Expr:
    return add(*terms) if terms else _ZERO


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    value = e._xreplace_evaluated(rule)
    if not isinstance(value, Expr):
        raise TypeError("%s is not an expression" % (value,))
    return value


def _normal(e: Expr) -> Expr:
    try:
        return cancel(e)
    except _FAILURES:
        return e


def _as_zero(equation: Basic) -> Expr:
    if isinstance(equation, Eq):
        lhs, rhs = equation.lhs, equation.rhs
        if isinstance(lhs, Expr) and isinstance(rhs, Expr):
            return lhs - rhs
        raise TypeError("%s is not an equation of expressions" % (equation,))
    if not isinstance(equation, Expr):
        raise TypeError("%s is not an equation" % (equation,))
    return equation


def _variable(f: AppliedUndef) -> Symbol:
    if len(f.args) != 1 or not isinstance(f.args[0], Symbol):
        raise ValueError("%s is not a function of one symbol" % (f,))
    return f.args[0]


def _order(e: Expr, f: AppliedUndef) -> int:
    """The order of the highest derivative of ``f`` in ``e`` (``0`` for none)."""
    x = _variable(f)
    n = 0
    for d in e.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == f:
            n = max(n, sum(int(count) for v, count in d.variable_count if v == x))
    return n


def _constants(taken: set[Symbol], n: int) -> list[Symbol]:
    """``n`` constants ``C1, C2, ...`` not in ``taken`` (SymPy's
    ``iter_numbered_constants``)."""
    names = {s.name for s in taken}
    result: list[Symbol] = []
    k = 1
    while len(result) < n:
        name = 'C%d' % k
        if name not in names:
            result.append(Symbol(name))
        k += 1
    return result


def _symbols(e: Basic) -> set[Symbol]:
    return {s for s in e.free_symbols if isinstance(s, Symbol)}


def _integral(e: Expr, x: Symbol) -> Expr:
    """An antiderivative by the native indefinite integration, the
    unevaluated ``Integral`` when none is found."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    from sympy_extras.integrals.integral import Integral
    found = closed_antiderivative(e, x)
    return Integral(e, x) if found is None else found


def _closed_integral(e: Expr, x: Symbol) -> Optional[Expr]:
    from sympy_extras.integrals.indefinite import closed_antiderivative
    return closed_antiderivative(e, x)


# ---------------------------------------------------------------------------
# linear equations

def linear_coefficients(equation: Basic, f: AppliedUndef) -> Optional[tuple[list[Expr], Expr]]:
    """``([a_0, ..., a_n], b)`` with ``a_n y^(n) + ... + a_0 y = b`` the
    equation, when it is linear in ``f`` and its derivatives (``None``
    otherwise; ``a_n`` nonzero).

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.dsolve import linear_coefficients
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> linear_coefficients(x*y.diff(x, 2) + y - x**2, y)
    ([1, 0, x], x**2)
    """
    e = _as_zero(equation)
    x = _variable(f)
    n = _order(e, f)
    expanded = expand(e)
    coefficients: list[Expr] = []
    rest = expanded
    for i in range(n, -1, -1):
        term: Expr = f.diff(x, i) if i > 0 else f
        c = rest.coeff(term)
        if c != _ZERO:
            rest = expand(rest - c*term)
        coefficients.append(c)
    if rest.has(f) or any(c.has(f) for c in coefficients):
        return None
    coefficients.reverse()
    if coefficients[-1] == _ZERO:
        return None
    return coefficients, -rest


def _cleared(p: list[Expr]) -> list[Expr]:
    """The coefficients times the product of their distinct denominators,
    polynomial in the parameters (the native ``Poly`` takes no fractions
    of the parameters as coefficients)."""
    denominators: list[Expr] = []
    for c in p:
        d = _normal(c).as_numer_denom()[1]
        if d != _ONE and not any(expand(d - e) == _ZERO for e in denominators):
            denominators.append(d)
    if not denominators:
        return p
    common = mul(*denominators)
    return [_normal(c*common) for c in p]


def _cleared_polynomial(e: Expr, m: Symbol) -> Expr:
    """``e``, a polynomial in ``m``, with the denominators of its
    coefficients cleared."""
    from .kovacic import _coefficients
    terms = _coefficients(e, m)
    degree = max(terms) if terms else 0
    cleared = _cleared([terms.get(i, _ZERO) for i in range(degree + 1)])
    return expand(_sum([mul(c, m**i) for i, c in enumerate(cleared)]))


def _characteristic_roots(p: list[Expr]) -> Optional[list[tuple[Expr, int]]]:
    """The roots of ``sum p_i m**i`` with their multiplicities, ``None``
    when they are not all found in radicals."""
    from sympy_extras.polys.polyroots import generic_roots
    m = Dummy('m')
    polynomial = _sum([mul(c, m**i) for i, c in enumerate(p)])
    try:
        # (roots, but for a cubic whose depressed coefficient is zero without being written 0, which
        # Cardano's formula made nan for every value of the parameters)
        found = generic_roots(polynomial, m)
    except _FAILURES:
        return None
    if not isinstance(found, dict):
        return None
    pairs: list[tuple[Expr, int]] = []
    for r, k in found.items():
        if isinstance(r, Expr):
            pairs.append((r, k))
    if sum(k for _, k in pairs) != len(p) - 1:
        return None
    from sympy_extras.core.sorting import default_sort_key
    return sorted(pairs, key=lambda pair: default_sort_key(pair[0]))


def _real_imaginary(r: Expr) -> Optional[tuple[Expr, Expr]]:
    """``(a, b)`` with ``r = a + b I``, ``b`` a nonzero number times
    real-looking factors, when ``r`` has an explicit imaginary part."""
    if not r.has(I):
        return None
    a = _replaced(r, {I: _ZERO})
    b = expand(r - a).coeff(I)
    # as SymPy: the real form only for an imaginary part known to be real
    # (exp(I k x), not sin(k x), for a k which may be complex)
    if b == _ZERO or b.has(I) or b.is_extended_real is not True or a.is_extended_real is not True \
            or expand(a + b*I - r) != _ZERO:
        return None
    return expand(a), b


def _root_basis(pairs: list[tuple[Expr, int]], x: Symbol, t: Expr) -> list[Expr]:
    """The solutions ``x**k exp(r t)`` (``t = x``) or ``x**r log(x)**k``
    (``t = log(x)``) for the roots ``r``; a conjugate pair ``a +- b I`` as
    the real ``exp(a t) cos(b t)``, ``exp(a t) sin(b t)``."""
    euler = t != x
    basis: list[Expr] = []
    done: list[Expr] = []

    def power(k: int) -> Expr:
        return t**k if k else _ONE

    def growth(a: Expr) -> Expr:
        return x**a if euler else exp(a*x)

    for r, k in pairs:
        if any(expand(r - d) == _ZERO for d in done):
            continue
        parts = _real_imaginary(r)
        if parts is not None:
            a, b = parts
            conjugate = a - b*I
            partner = [q for q, j in pairs if j == k and expand(q - conjugate) == _ZERO]
            if partner:
                done.append(conjugate)
                if isinstance(b, Number) and b.is_negative is True:
                    b = -b
                for j in range(k):
                    basis.append(mul(power(j), growth(a), sin(b*t)))
                    basis.append(mul(power(j), growth(a), cos(b*t)))
                continue
        done.append(r)
        for j in range(k):
            basis.append(mul(power(j), growth(r)))
    return basis


def linear_basis(coefficients: Sequence[Expr], x: Symbol, general: bool = True) -> Optional[list[Expr]]:
    """A basis of the solutions of ``sum a_i y^(i) = 0`` (the coefficients
    from ``a_0``), ``None`` when not all of them are found: constant
    coefficients, Euler's equations, the first order, the reduction to
    the lowest derivative and (with ``general``) the algorithms for
    rational coefficients of :mod:`~sympy_extras.solvers.linear_ode`.

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.solvers.dsolve import linear_basis
    >>> x = Symbol('x')
    >>> linear_basis([Integer(1), Integer(2), Integer(1)], x)
    [exp(-x), x*exp(-x)]
    """
    n = len(coefficients) - 1
    leading = coefficients[-1]
    p = [_normal(c/leading) for c in coefficients]
    if n == 0:
        return []
    if all(not c.has(x) for c in p):
        pairs = _characteristic_roots(_cleared(p))
        return None if pairs is None else _root_basis(pairs, x, x)
    scaled = [_normal(c*x**(n - i)) for i, c in enumerate(p)]
    if all(not c.has(x) for c in scaled):
        # Euler: x**n y^(n) + ... with y = x**m: sum c_i m (m - 1) ... (m - i + 1)
        m = Dummy('m')
        indicial = _ZERO
        for i, c in enumerate(scaled):
            falling: Expr = _ONE
            for j in range(i):
                falling = falling*(m - j)
            indicial = indicial + c*falling
        from sympy_extras.polys.polyroots import generic_roots
        try:
            found = generic_roots(_cleared_polynomial(indicial, m), m)
        except _FAILURES:
            found = {}
        if isinstance(found, dict):
            pairs = [(r, k) for r, k in found.items() if isinstance(r, Expr)]
            if sum(k for _, k in pairs) == n:
                from sympy_extras.core.sorting import default_sort_key
                pairs.sort(key=lambda pair: default_sort_key(pair[0]))
                return _root_basis(pairs, x, log(x))
    if n == 1:
        exponent = _closed_integral(-p[0], x)
        if exponent is None:
            from sympy_extras.integrals.integral import Integral
            return [exp(Integral(-p[0], x))]
        return [_simplified_exp(exponent)]
    k = 0
    while p[k] == _ZERO:
        k += 1
    if k > 0:
        reduced = linear_basis(p[k:], x, general)
        if reduced is None:
            return None
        basis: list[Expr] = [x**j if j else _ONE for j in range(k)]
        for v in reduced:
            w = v
            for _ in range(k):
                integral = _closed_integral(w, x)
                if integral is None:
                    return None
                w = integral
            basis.append(w)
        return basis
    if not general:
        return None
    from sympy_extras.core.function import Function
    from .linear_ode import dsolve_linear
    y = Function('_y')(x)
    equation = _sum([mul(c, y.diff(x, i)) if i else mul(c, y) for i, c in enumerate(p)])
    try:
        found_basis = attempt(lambda: dsolve_linear(equation, y, use_dsolve=False, special_values=False),
                              settings.timeout, native=True)
    except _FAILURES:
        return None
    if found_basis is None or len(found_basis) != n:
        return None
    return found_basis


def _simplified_exp(exponent: Expr) -> Expr:
    """``exp(exponent)`` with the logarithms of the exponent taken out
    (``exp(2 log(x)) = x**2``)."""
    from sympy_extras.simplify.powsimp import powsimp
    value = exp(exponent)
    try:
        return powsimp(value)
    except _FAILURES:
        return value


def _linear(coefficients: list[Expr], b: Expr, f: AppliedUndef, taken: set[Symbol]) -> Optional[list[Eq]]:
    """The general solution of a linear equation, ``None`` when no basis
    or particular solution is found."""
    x = _variable(f)
    n = len(coefficients) - 1
    found_basis = linear_basis(coefficients, x)
    if found_basis is None or len(found_basis) != n:
        return None
    # a basis is defined up to constant factors: the numbers are left out
    # of the solutions, as SymPy's are (C2*erf(z/2), not sqrt(pi)*C2*erf(z/2))
    basis = [_without_number(b, x) for b in found_basis]
    particular: Expr = _ZERO
    leading = coefficients[-1]
    p = [_normal(c/leading) for c in coefficients]
    # (with parameters or irrational numbers, whose equations at the special values of the parameters
    # must be solved within the budget of the cases, and from the third order on: the bug was that
    # y(4) + (k - 3)*y(3) + (3 - 3*k)*y(2) + (3*k - 1)*y(1) - k*y = sin(x) at k = -1 took variation
    # of parameters 3 seconds, the whole budget, and its triple root had no case)
    parametric = any(_symbols(c) - {x} or not _rational_numbers(c) for c in coefficients + [b])
    undetermined = _parametric_particular(p, _normal(b/leading), x) \
        if b != _ZERO and (parametric or n >= 3) else None
    if undetermined is not None:
        # (with parameters: variation of parameters and the simplification of its quadratures took more
        # than the budget of the cases of the special values, which were then missing: the resonance
        # a = -4*k - 4 of a*y'' + 2*y' + k*y = exp(x/2))
        particular = _reduced_particular(undetermined, basis, x)
    elif b != _ZERO:
        from .factorization import variation_of_parameters
        from .linear_ode import LinearOperator
        L = LinearOperator(list(coefficients), x)
        try:
            found = attempt(lambda: variation_of_parameters(L, basis, b), settings.timeout, native=True)
        except _FAILURES:
            return None
        if found is None:
            return None
        # a right-hand side with jumps or point masses: the particular solution in its family (Heaviside,
        # Abs, Piecewise), each piece simplified
        stepped = _in_family(found, x, b)
        particular = _reduced_particular(_tidy(found, x) if stepped is None else stepped, basis, x)
    constants = _constants(taken, n)
    general = add(particular, *[mul(c, s) for c, s in zip(constants, basis)])
    if n == 1 and particular != _ZERO and not _has_steps(b, x):
        # SymPy's form of the first order (C1 + Integral(Q/y1)) y1 when it
        # is shorter: (C1 + x) exp(x) rather than C1 exp(x) + x exp(x)
        quotient = _tidy(particular/basis[0], x)
        factored = mul(add(constants[0], quotient), basis[0])
        if _ops(factored) < _ops(general):
            general = factored
    return [Eq(f, general)]


def _has_steps(e: Expr, x: Symbol) -> bool:
    from .distributional import has_steps
    return has_steps(e, x)


def _in_family(e: Expr, x: Symbol, like: Expr) -> Optional[Expr]:
    """``e`` written as :func:`~sympy_extras.solvers.distributional.in_family`
    does when ``like`` has steps in ``x``, ``None`` otherwise."""
    from .distributional import has_steps, in_family
    if not has_steps(like, x):
        return None
    return in_family(e, x, like)


def _ops(e: Expr) -> int:
    from sympy_extras.core.function import count_ops
    found = count_ops(e)
    return int(found) if isinstance(found, Integer) else 0


def _reduced_particular(particular: Expr, basis: list[Expr], x: Symbol) -> Expr:
    """The particular solution without its terms which are constant
    multiples of solutions of the basis (the constants absorb them), as
    SymPy's undetermined coefficients give it."""
    terms = Add.make_args(expand(particular))
    kept: list[Expr] = []
    for term in terms:
        if any(not _normal(term/b).has(x) for b in basis if b != _ZERO):
            continue
        kept.append(term)
    if len(kept) == len(terms):
        return particular
    return _sum(kept)


def _without_number(b: Expr, x: Symbol) -> Expr:
    """``b`` without a constant factor which is a nonzero number."""
    if not isinstance(b, Mul):
        return b
    numbers = [f for f in b.args if isinstance(f, Expr) and not f.free_symbols]
    if not numbers:
        return b
    rest = [f for f in b.args if isinstance(f, Expr) and f.free_symbols]
    return mul(*rest) if rest else b


#: a term ``c x**j exp(s x) cos(w x + phi)`` (``sin`` when the flag is
#: set, no trigonometric factor when ``w`` is 0) of a right-hand side:
#: ``(c, j, s, w, phi, is_sin)``
_ForcingTerm = tuple[Expr, int, Expr, Expr, Expr, bool]
#: a polynomial in ``x`` by its coefficients, from the constant term
_Coefficients = list[Expr]


def _linear_in(argument: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(slope, rest)`` with ``argument = slope x + rest``, both free of
    ``x``, when it is so."""
    slope = diff(argument, x)
    if slope.has(x):
        return None
    rest = expand(argument - slope*x)
    if rest.has(x):
        return None
    return slope, rest


def _forcing_term(term: Expr, x: Symbol, euler: bool) -> Optional[_ForcingTerm]:
    """``term`` as ``c t**j g(s) cos(w t + phi)`` or ``... sin(w t +
    phi)`` (see :data:`_ForcingTerm`), with ``t = x``, ``g(s) = exp(s x)``
    or, for an Euler equation, ``t = log(x)``, ``g(s) = x**s``; ``None``
    when it is not of that form (two trigonometric factors, a power of
    one, a negative power of ``t``)."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    t: Symbol = Dummy('t') if euler else x
    if euler:
        term = _replaced(term, {log(x): t})
    c: Expr = _ONE
    j = 0
    s: Expr = _ZERO
    trigonometric: Optional[tuple[Expr, Expr, bool]] = None
    for factor_ in Mul.make_args(term):
        if not factor_.has(x) and not factor_.has(t):
            c = c*factor_
        elif factor_ == t:
            j += 1
        elif isinstance(factor_, Pow) and factor_.base == t and isinstance(factor_.exp, Integer) \
                and factor_.exp.is_positive:
            j += int(factor_.exp)
        elif euler and factor_ == x:
            s = s + _ONE
        elif euler and isinstance(factor_, Pow) and factor_.base == x and not factor_.exp.has(x) \
                and not factor_.exp.has(t):
            s = s + factor_.exp
        elif not euler and isinstance(factor_, Exp):
            linear = _linear_in(factor_.args[0], x)
            if linear is None:
                return None
            s = s + linear[0]
            c = c*exp(linear[1])
        elif isinstance(factor_, (Sin, Cos)) and trigonometric is None:
            argument = factor_.args[0]
            linear = None if euler and argument.has(x) else _linear_in(argument, t)
            if linear is None or linear[0] == _ZERO:
                return None
            trigonometric = (linear[0], linear[1], isinstance(factor_, Sin))
        else:
            return None
    if trigonometric is None:
        return c, j, s, _ZERO, _ZERO, False
    return c, j, s, trigonometric[0], trigonometric[1], trigonometric[2]


def _polynomial_derivative(p: _Coefficients) -> _Coefficients:
    return [mul(Integer(i + 1), p[i + 1]) for i in range(len(p) - 1)] + [_ZERO]


def _shifted_derivative(A: _Coefficients, B: _Coefficients, s: Expr, w: Expr
                        ) -> tuple[_Coefficients, _Coefficients]:
    """The derivative of ``exp(s x) (A cos(t) + B sin(t))``, ``t = w x +
    phi``, as the pair of polynomials of the same form."""
    dA = _polynomial_derivative(A)
    dB = _polynomial_derivative(B)
    return ([add(mul(s, a), da, mul(w, b)) for a, da, b in zip(A, dA, B)],
            [add(mul(s, b), db, mul(-w, a)) for a, db, b in zip(A, dB, B)])


#: the seconds of the proof that a number is zero (a root of the characteristic polynomial)
_ZERO_PROOF_SECONDS = 0.5


def _hidden_zero(value: Expr) -> bool:
    """Whether the number ``value``, which is not written ``0``, is proved
    zero (``GoldenRatio**2 - GoldenRatio - 1``, ``1 + exp(2*I*pi/3) +
    exp(-2*I*pi/3)``)."""
    if isinstance(value, Number) or not value.is_number:
        return False
    from ._special_values import proved_identically_zero
    return proved_identically_zero(value, _ZERO_PROOF_SECONDS)


def _without_hidden_zeros(e: Expr, unknowns: Sequence[Symbol]) -> Expr:
    """The linear form ``e`` in the ``unknowns`` with its coefficients
    which are proved zero (:func:`_hidden_zero`) written ``0``."""
    rest = e
    terms: list[Expr] = []
    for u in unknowns:
        c = rest.coeff(u)
        if c == _ZERO:
            continue
        rest = expand(rest - c*u)
        c = _normal(c)
        if not _hidden_zero(c):
            terms.append(mul(c, u))
    constant = _normal(rest)
    if not _hidden_zero(constant):
        terms.append(constant)
    return _sum(terms)


def _undetermined_term(p: list[Expr], term: _ForcingTerm, x: Symbol, euler: bool) -> Optional[Expr]:
    """A solution of ``sum p_i y^(i) = c x**j exp(s x) cos(w x + phi)``
    (or ``sin``), constant ``p_i``, by undetermined coefficients: ``exp(s
    x) x**m (A cos + B sin)`` with polynomials ``A``, ``B`` of degree
    ``j``, ``m`` the multiplicity of ``s + w I`` as a root of the
    characteristic polynomial (identically in the parameters). For an
    Euler equation (``euler``), ``p`` are the coefficients of the
    indicial polynomial and the same in ``t = log(x)``: ``x**s t**m (A
    cos(w t + phi) + B sin(w t + phi))``."""
    from .linsolve import solve_linear_unique
    c, j, s, w, phi, is_sin = term
    trigonometric = w != _ZERO
    root = add(s, mul(w, I))
    m = 0
    derivative = list(p)
    while m < len(p) - 1:
        value = _normal(expand(_sum([mul(a, root**i) if i else a for i, a in enumerate(derivative)])))
        if value != _ZERO and not _hidden_zero(value):
            break
        derivative = [mul(Integer(i), a) for i, a in enumerate(derivative)][1:]
        m += 1
    size = m + j + 1
    us: list[Symbol] = [Dummy('u%d' % i) for i in range(j + 1)]
    vs: list[Symbol] = [Dummy('v%d' % i) for i in range(j + 1)] if trigonometric else []
    A: _Coefficients = [_ZERO]*m + list(us)
    B: _Coefficients = [_ZERO]*m + list(vs) if trigonometric else [_ZERO]*size
    total_A: _Coefficients = [mul(p[0], a) for a in A]
    total_B: _Coefficients = [mul(p[0], b) for b in B]
    current = (A, B)
    for p_i in p[1:]:
        current = _shifted_derivative(current[0], current[1], s, w)
        total_A = [add(total, mul(p_i, a)) for total, a in zip(total_A, current[0])]
        total_B = [add(total, mul(p_i, b)) for total, b in zip(total_B, current[1])]
    equations: list[Expr] = []
    for d in range(size):
        target_A = _ONE if d == j and not is_sin else _ZERO
        target_B = _ONE if d == j and is_sin else _ZERO
        equations.append(expand(total_A[d] - target_A))
        if trigonometric:
            equations.append(expand(total_B[d] - target_B))
    unknowns: list[Symbol] = list(us) + list(vs)
    # (sympy/sympy#32046 DH11: the coefficient GoldenRatio**2 - GoldenRatio - 1 of u0, which is zero, made the
    # system of y'' - y' - y = exp(GoldenRatio*x) inconsistent and the particular solution zoo*exp(GoldenRatio*x))
    equations = [_without_hidden_zeros(e, unknowns) for e in equations]
    generic, back = _placeholders(equations, set(unknowns))
    try:
        solution = solve_linear_unique(generic, unknowns)
    except _FAILURES:
        return None
    if solution is None:
        return None
    values: dict[Basic, Basic] = {u: _normal(_replaced(v, back)) for u, v in zip(unknowns, solution)}
    if any(isinstance(v, Expr) and v.has(nan, zoo) for v in values.values()):
        return None
    t: Expr = log(x) if euler else x

    def polynomial(q: _Coefficients) -> Expr:
        coefficients = [_normal(mul(c, _replaced(a, values))) for a in q]
        return _sum([mul(a, t**i) if i else a for i, a in enumerate(coefficients)])

    shape = polynomial(A)
    if trigonometric:
        angle = add(mul(w, t), phi)
        shape = add(mul(shape, cos(angle)), mul(polynomial(B), sin(angle)))
    return mul(x**s if euler else exp(mul(s, x)), shape)


def _rational_numbers(e: Expr) -> bool:
    """Whether the numbers of ``e`` (outside the arguments of its
    functions) are rational: no ``sqrt(6)``, ``pi``, ``I``."""
    for node in preorder_traversal(e):
        if isinstance(node, Pow) and not node.free_symbols and not isinstance(node, Rational):
            return False
        if isinstance(node, Number) and not isinstance(node, Rational):
            return False
        if node == I or (isinstance(node, Expr) and node.is_number and not node.args
                         and not isinstance(node, Rational)):
            return False
    return True


def _placeholders(equations: list[Expr], unknowns: set[Symbol]) -> tuple[list[Expr], dict[Basic, Basic]]:
    """The ``equations`` with the numbers which are not rational
    (``sqrt(6)``, ``I``, ``pi``) and the functions of the parameters
    (``sqrt(a)``) replaced by symbols, the same in every equation, so that
    their coefficients are rational functions; and the replacements back."""
    forward: dict[Expr, Expr] = {}
    back: dict[Basic, Basic] = {}

    def walk(node: Expr) -> Expr:
        if isinstance(node, (Symbol, Rational)):
            return node
        if isinstance(node, Add):
            return _sum([walk(a) for a in node.args if isinstance(a, Expr)])
        if isinstance(node, Mul):
            return mul(*[walk(a) for a in node.args if isinstance(a, Expr)])
        if isinstance(node, Pow) and isinstance(node.exp, Integer):
            return walk(node.base)**node.exp
        if _symbols(node) & unknowns:
            return node
        if node not in forward:
            d = Dummy('g%d' % len(forward))
            forward[node] = d
            back[d] = node
        return forward[node]

    return [walk(e) for e in equations], back


def _parametric_particular(p: list[Expr], b: Expr, x: Symbol) -> Optional[Expr]:
    """A particular solution of ``sum p_i y^(i) = b`` (``p_n = 1``) by
    undetermined coefficients, for constant coefficients and for Euler's
    equations (through the indicial polynomial); ``None`` otherwise."""
    n = len(p) - 1
    if all(not c.has(x) for c in p):
        return _undetermined_coefficients(p, b, x)
    scaled = [_normal(c*x**(n - i)) for i, c in enumerate(p)]
    if any(c.has(x) for c in scaled):
        return None
    from .kovacic import _coefficients
    m = Dummy('m')
    indicial: Expr = _ZERO
    for i, c in enumerate(scaled):
        falling: Expr = _ONE
        for j in range(i):
            falling = falling*(m - j)
        indicial = indicial + c*falling
    try:
        terms = _coefficients(expand(indicial), m)
    except ValueError:
        return None
    if max(terms, default=0) != n:
        return None
    return _undetermined_coefficients([terms.get(i, _ZERO) for i in range(n + 1)], _normal(b*x**n), x, euler=True)


def _undetermined_coefficients(p: list[Expr], b: Expr, x: Symbol, euler: bool = False) -> Optional[Expr]:
    """A particular solution of ``sum p_i y^(i) = b`` with constant
    coefficients ``p_i`` and a right-hand side which is a sum of terms
    ``x**j exp(s x) cos(w x + phi)``, ``x**j exp(s x) sin(w x + phi)``
    (SymPy's ``nth_linear_constant_coeff_undetermined_coefficients``,
    written with the exponential shift: linear algebra over the field of
    the parameters, no quadrature); ``None`` for another right-hand side
    or coefficients outside that field. With ``euler``, ``p`` are the
    coefficients of the indicial polynomial of an Euler equation and the
    terms ``x**s log(x)**j cos(w log(x) + phi)``, ... of ``b`` are those
    of the right-hand side ``x**n b/a_n``."""
    terms: list[_ForcingTerm] = []
    from sympy_extras.core.exprtools import factor_terms
    for summand in Add.make_args(expand(b)):
        # (the common factors of a denominator taken out: -3/(4*k*sqrt(x) + 2*sqrt(x)) is
        # -3/((4*k + 2)*sqrt(x)))
        found = _forcing_term(factor_terms(summand), x, euler)
        if found is None:
            return None
        terms.append(found)
    parts: list[Expr] = []
    for term in terms:
        part = _undetermined_term(p, term, x, euler)
        if part is None:
            return None
        parts.append(part)
    return _sum(parts)


def _tidy(e: Expr, x: Symbol) -> Expr:
    """A particular solution in a short form: expanded and cancelled term
    by term."""
    from sympy_extras.simplify.simplify import simplify
    found = attempt(lambda: simplify(e), settings.timeout, native=True)
    return e if found is None else found


# ---------------------------------------------------------------------------
# first order equations

def _invert(g: Expr, y: Symbol, value: Expr) -> list[Expr]:
    """The ``y`` with ``g(y) = value`` by elementary inversions (all the
    branches of a square, the principal one of other powers), ``[]`` when
    ``g`` is not inverted so."""
    if g == y:
        return [value]
    if not g.has(y):
        return []
    if isinstance(g, Add):
        independent, dependent = g.as_independent(y, as_Add=True)
        if independent != _ZERO:
            return _invert(dependent, y, value - independent)
    elif isinstance(g, Mul):
        independent, dependent = g.as_independent(y, as_Add=False)
        if independent != _ONE:
            return _invert(dependent, y, value/independent)
    elif isinstance(g, Pow):
        base, exponent = g.base, g.exp
        if not exponent.has(y):
            if exponent == Integer(2):
                return _invert(base, y, sqrt(value)) + _invert(base, y, -sqrt(value))
            if isinstance(exponent, Integer) and int(exponent) % 2 == 0:
                # both real branches of an even power (y**(-2) = v gave
                # y = 1/sqrt(v) alone, the general solution of y' = y**3
                # without its branch y = -1/sqrt(v))
                root = value**(1/exponent)
                return _invert(base, y, root) + _invert(base, y, -root)
            return _invert(base, y, value**(1/exponent))
        if not base.has(y):
            return _invert(exponent, y, log(value)/log(base))
    elif isinstance(g, Exp):
        argument = g.args[0]
        if isinstance(argument, Expr) and argument.could_extract_minus_sign():
            # SymPy's form: exp(-y) = v gives y = log(1/v)
            return _invert(-argument, y, log(_normal(1/value)))
        return _invert(argument, y, log(value))
    elif isinstance(g, Log):
        return _invert(g.args[0], y, exp(value))
    elif isinstance(g, Asinh):
        return _invert(as_expr(g.args[0]), y, sinh(value))
    # a polynomial of degree two in y
    from .kovacic import _coefficients
    try:
        terms = _coefficients(g - value, y)
    except ValueError:
        return []
    if max(terms) == 2 and min(terms) >= 0:
        a, b_, c = terms.get(2, _ZERO), terms.get(1, _ZERO), terms.get(0, _ZERO)
        d = sqrt(b_**2 - 4*a*c)
        return [_normal((-b_ + d)/(2*a)), _normal((-b_ - d)/(2*a))]
    return []


def _implicit_or_explicit(lhs: Expr, rhs: Expr, u: Symbol, f: AppliedUndef) -> list[Eq]:
    """``lhs(u) = rhs`` solved for ``u = f`` when inverted, else as the
    implicit relation in ``f``."""
    values = _invert(lhs, u, rhs)
    if values:
        return [Eq(f, _replaced(v, {u: f})) for v in values]
    return [Eq(_replaced(lhs, {u: f}), _replaced(rhs, {u: f}))]


def _separated(R: Expr, x: Symbol, u: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(g(x), h(u))`` with ``R = g h``, ``None`` when ``R`` does not
    separate."""
    if not R.has(u):
        return R, _ONE
    # the constant factors go with g, as in SymPy: C1 exp(y) is g = C1, h = exp(y)
    candidates = [R]
    try:
        factored = factor(R)
        candidates.append(factored)
    except _FAILURES:
        pass
    for candidate in candidates:
        g_parts: list[Expr] = []
        h_parts: list[Expr] = []
        for factor_ in Mul.make_args(candidate):
            if not factor_.has(u):
                g_parts.append(factor_)
            elif not factor_.has(x):
                h_parts.append(factor_)
            else:
                break
        else:
            return mul(*g_parts) if g_parts else _ONE, mul(*h_parts) if h_parts else _ONE
    return None


def _separable(R: Expr, x: Symbol, u: Symbol, f: AppliedUndef, C: Symbol) -> Optional[list[Eq]]:
    parts = _separated(R, x, u)
    if parts is None:
        return None
    g, h = parts
    left = _closed_integral(_normal(1/h), u)
    right = _closed_integral(g, x)
    if left is None or right is None:
        return None
    return _implicit_or_explicit(left, right + C, u, f)


def _bernoulli(R: Expr, x: Symbol, u: Symbol, f: AppliedUndef, C: Symbol) -> Optional[list[Eq]]:
    """``y' = P y + Q y**n``: ``v = y**(1 - n)`` solves ``v' = (1 - n)(P v + Q)``."""
    P: Expr = _ZERO
    Q: Expr = _ZERO
    n: Optional[Expr] = None
    for term in Add.make_args(expand(R)):
        coefficient, rest = term.as_independent(u, as_Add=False)
        if rest == u:
            P = P + coefficient
            continue
        if rest == _ONE:
            return None
        if isinstance(rest, Pow) and rest.base == u and not rest.exp.has(x, u):
            if n is None or expand(n - rest.exp) == _ZERO:
                n = rest.exp
                Q = Q + coefficient
                continue
        return None
    if n is None or Q == _ZERO or n == _ONE or n == _ZERO:
        return None
    k = 1 - n
    integrating = _closed_integral(-k*P, x)
    if integrating is None:
        return None
    mu = _simplified_exp(integrating)
    quadrature = _closed_integral(_normal(k*Q*mu), x)
    if quadrature is None:
        return None
    v = (quadrature + C)/mu
    # every real branch of y**k = v (y' = y**3/x + 2*k*x*y gave y = 1/sqrt(v)
    # alone, without y = -1/sqrt(v) and its cases)
    branches = _invert(u**k, u, v) if isinstance(k, Integer) else []
    return [Eq(f, w) for w in branches] if branches else [Eq(f, v**(1/k))]


def _integrating_factor(M: Expr, N: Expr, difference: Expr, x: Symbol, u: Symbol) -> Optional[Expr]:
    """An integrating factor of ``M + N y' = 0`` which depends on ``x``
    alone (when ``(M_y - N_x)/N`` is free of ``y``) or on ``y`` alone (when
    ``(N_x - M_y)/M`` is free of ``x``), as SymPy's ``1st_exact`` finds
    them; ``None`` otherwise."""
    in_x = _normal(difference/N)
    if not in_x.has(u):
        exponent = _closed_integral(in_x, x)
        return None if exponent is None else _simplified_exp(exponent)
    in_y = _normal(-difference/M)
    if not in_y.has(x):
        exponent = _closed_integral(in_y, u)
        return None if exponent is None else _simplified_exp(exponent)
    return None


def _exact(M: Expr, N: Expr, x: Symbol, u: Symbol, f: AppliedUndef, C: Symbol) -> Optional[list[Eq]]:
    """``M + N y' = 0`` with ``M_y = N_x``: the potential ``F`` with
    ``F_x = M``, ``F_y = N`` is constant. An equation which is not exact
    is made exact by an integrating factor of ``x`` or of ``y`` alone
    (:func:`_integrating_factor`)."""
    difference = _normal(diff(M, u) - diff(N, x))
    if difference != _ZERO:
        # (sympy/sympy#32046 DF1: cos(y)*y' + sin(y)/x + sin(x) = 0, exact
        # once multiplied by x, was not solved, and solve_ode spent 384
        # seconds in the symmetry method to find nothing)
        mu = _integrating_factor(M, N, difference, x, u)
        if mu is None:
            return None
        M, N = _normal(M*mu), _normal(N*mu)
        if _normal(diff(M, u) - diff(N, x)) != _ZERO:
            return None
    first = _closed_integral(M, x)
    if first is None:
        return None
    rest = _normal(N - diff(first, u))
    if rest.has(x):
        return None
    second = _closed_integral(rest, u) if rest != _ZERO else _ZERO
    if second is None:
        return None
    potential = first + second
    return _implicit_or_explicit(potential, C, u, f)


def _homogeneous(R: Expr, x: Symbol, u: Symbol, f: AppliedUndef, C: Symbol) -> Optional[list[Eq]]:
    """``R(x, x w) = R(1, w)``: ``y = x w`` gives ``x w' = R(1, w) - w``,
    separable."""
    w = Dummy('w')
    scaled = _normal(_replaced(R, {u: x*w}))
    side: Optional[Symbol] = None
    if scaled.has(x):
        # sqrt(x**2 + y**2) is x*sqrt(1 + w**2) for x > 0 and its opposite for x < 0: the sign of x is a constant s
        # on either side, sqrt(x**2)/x (sympy/sympy#31017, C7)
        X, side = Dummy('X', positive=True), Dummy('s')
        right = _normal(_replaced(R, {x: X, u: X*w}))
        left_side = _normal(_replaced(R, {x: -X, u: -X*w}))
        if right.has(X) or left_side.has(X):
            return None
        scaled = (right + left_side)/2 + side*(right - left_side)/2
    denominator = _normal(scaled - w)
    if denominator == _ZERO:
        return None
    left = _closed_integral(_normal(1/denominator), w)
    if left is None:
        return None
    if side is not None:
        sign = sqrt(x**2)/x
        # log(s*x) = log(|x|): the I*pi of log(x) at x < 0 is no constant once multiplied by the sign s in the
        # inversion (y = x*sinh((C1 + log(x))*sqrt(x**2)/x) did not solve x*y' = y + sqrt(x**2 + y**2) at x < 0)
        values = _invert(left, w, C + log(side*x))
        if values:
            return [Eq(f, x*_replaced(v, {side: sign})) for v in values]
        left = _replaced(left, {side: sign})
    relation = _replaced(left, {w: u/x}) - log(x)
    return _implicit_or_explicit(relation, C, u, f)


def _one_branch(value: Expr) -> bool:
    """Whether ``value`` is a power with an exponent which is not an
    integer (one branch of a root)."""
    return isinstance(value, Pow) and not (isinstance(value.exp, Integer))


def _first_order(e: Expr, f: AppliedUndef, taken: set[Symbol]) -> Optional[list[Eq]]:
    x = _variable(f)
    u, p = Dummy('y'), Dummy('p')
    replaced = _replaced(_replaced(e, {Derivative(f, x): p}), {f: u})
    if replaced.has(f) or replaced.atoms(Derivative):
        return None
    from .kovacic import _coefficients
    try:
        terms = _coefficients(replaced, p)
    except ValueError:
        return None
    if set(terms) - {0, 1} or 1 not in terms:
        return None
    N, M = terms[1], terms.get(0, _ZERO)
    [C] = _constants(taken, 1)
    R = _normal(-M/N)
    fallback: Optional[list[Eq]] = None
    for method in (_separable, _bernoulli):
        try:
            found = method(R, x, u, f, C)
        except _FAILURES:
            found = None
        if found is None:
            continue
        if all(solution.lhs == f and not _one_branch(solution.rhs) for solution in found) or \
                (fallback is None and method is _bernoulli):
            return found
        # an implicit separable solution (or one branch of a root):
        # Bernoulli's explicit one first
        # (log(y + k)/(2*k) - log(y)/(2*k) = C1 + x for y' = -2*k*y - 2*y**2
        # was undefined at k = 0, and the cases of the isolated values of
        # the parameters are made of explicit solutions only), unless it is
        # one branch of a root (y = 1/sqrt(v) of y' = 2*k*y - y**3, whose
        # relation has y = -1/sqrt(v) too)
        if fallback is None:
            fallback = found
    if fallback is not None:
        return fallback
    try:
        exact = _exact(M, N, x, u, f, C)
    except _FAILURES:
        exact = None
    if exact is not None:
        return exact
    try:
        return _homogeneous(R, x, u, f, C)
    except _FAILURES:
        return None


# ---------------------------------------------------------------------------
# the dispatcher

def _factors(e: Expr, f: AppliedUndef) -> list[tuple[Expr, int]]:
    """The factors of ``e`` with ``f`` in them and their exponents (a
    negative one for a factor of the denominator), when ``e`` is a product
    of several (SymPy's hint ``factorable``)."""
    x = _variable(f)
    n = _order(e, f)
    jets = [Dummy('y%d' % i) for i in range(n + 1)]
    rule: dict[Basic, Basic] = {}
    for i in range(n, 0, -1):
        rule[Derivative(f, (x, i))] = jets[i]
    rule[f] = jets[0]
    replaced = _replaced(e, rule)
    try:
        factored = factor(replaced)
    except _FAILURES:
        return []
    if not isinstance(factored, Mul):
        return []
    back: dict[Basic, Basic] = {jets[i]: (f.diff(x, i) if i else f) for i in range(n + 1)}
    found: list[tuple[Expr, int]] = []
    for g in factored.args:
        if not g.has(*jets):
            continue
        if isinstance(g, Pow) and isinstance(g.exp, Integer):
            found.append((_replaced(g.base, back), int(g.exp)))
        else:
            found.append((_replaced(g, back), 1))
    return found if len(found) > 1 else []


def _never_zero(g: Expr) -> bool:
    """Whether ``g`` has no zeros: an exponential, a power of a positive
    number."""
    if isinstance(g, Exp):
        return True
    return isinstance(g, Pow) and not g.base.has(*g.exp.free_symbols) and g.base.is_positive is True


def _algebraic_zeros(g: Expr, f: AppliedUndef) -> Optional[list[Expr]]:
    """The functions ``y = z(x)`` at which the factor ``g(x, y)`` (no
    derivative in it) vanishes, when it is a polynomial in ``y`` whose
    roots are all found, ``[]`` when it has no zeros; ``None`` otherwise."""
    if _never_zero(g):
        return []
    u = Dummy('u')
    numerator = _normal(_replaced(g, {f: u})).as_numer_denom()[0]
    from .kovacic import _coefficients
    try:
        terms = _coefficients(numerator, u)
    except ValueError:
        return None
    degree = max(terms) if terms else 0
    if degree == 0:
        return []
    if degree == 1:
        return [_normal(-terms.get(0, _ZERO)/terms[1])]
    from sympy_extras.polys.polyroots import generic_roots
    try:
        found = generic_roots(numerator, u)
    except _FAILURES:
        return None
    if not isinstance(found, dict) or sum(found.values()) != degree:
        return None
    return [r for r in found if isinstance(r, Expr)]


def _vanishes_at(e: Expr, f: AppliedUndef, z: Expr) -> bool:
    """Whether the equation ``e = 0`` holds for ``y = z(x)``: its left-hand
    side, with ``y`` and its derivatives replaced, is exactly zero (no
    pole of another factor there)."""
    x = _variable(f)
    n = _order(e, f)
    rule: dict[Basic, Basic] = {}
    for i in range(n, 0, -1):
        rule[Derivative(f, (x, i))] = diff(z, x, i)
    rule[f] = z
    try:
        value = _replaced(e, rule)
    except _FAILURES:
        return False
    if value.has(nan, zoo):
        return False
    return value == _ZERO or _normal(value) == _ZERO


def _factorable(e: Expr, factors: list[tuple[Expr, int]], f: AppliedUndef) -> Optional[list[Eq]]:
    """The solutions of a product: the general solutions of each factor of
    the numerator with a derivative, and the zeros ``y = z(x)`` of the
    algebraic factors of the numerator at which the whole equation
    vanishes (not the poles of another factor); ``None`` when a factor
    with a derivative is not solved (sympy/sympy#32046 DF8: the solutions
    of the other factors alone are not the general solution), or when the
    zeros of an algebraic factor are not all found. The zeros of a factor
    which is no polynomial in ``y`` (``sin(y)``) are not looked for: such a
    factor is left out, as the first order hints divide by it."""
    solutions: list[Eq] = []
    for g, k in factors:
        if k < 0:
            continue
        if _order(g, f) > 0:
            found = dsolve(g, f)
            if not found:
                return None
            for s in found:
                if s not in solutions:
                    solutions.append(s)
            continue
        zeros = _algebraic_zeros(g, f)
        if zeros is None:
            # (sin(y)*(y' - 1): the constant solutions k*pi are not found)
            continue
        # (sympy/sympy#32046 DF5, DF13: the zero y = -x of the factor y + x of
        # (y**2 - x**2)*y'/(y - x)**2 and (x + y)*y' was missing; y = x, a pole
        # of the first equation, is no solution)
        for z in zeros:
            candidate = Eq(f, z)
            if candidate not in solutions and _vanishes_at(e, f, z):
                solutions.append(candidate)
    return solutions or None


def _floated(e: Expr, digits: int) -> Expr:
    """``e`` with its numbers which are not integers written as floats of
    ``digits`` digits, inside the functions as well (``evalf`` leaves the
    arguments of ``exp(x*(-1/2 + sqrt(5)/2))``); the integer exponents
    stay."""
    if isinstance(e, Integer) or not e.args:
        return e
    if e.is_number:
        return e.evalf(digits)
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        return as_expr(e._evaluated((_floated(e.base, digits), e.exp)))
    return as_expr(e._evaluated(tuple(_floated(a, digits) if isinstance(a, Expr) else a for a in e.args)))


def _with_floats(solution: Eq, f: AppliedUndef, digits: int) -> Eq:
    """The solution with its numbers written as floats of ``digits``
    digits (``f`` stays)."""
    lhs, rhs = as_expr(solution.lhs), as_expr(solution.rhs)
    return Eq(lhs if lhs == f else _floated(lhs, digits), _floated(rhs, digits))


def explicit_solution(equation: Basic, f: AppliedUndef) -> Optional[tuple[Expr, list[Symbol]]]:
    """The right hand side of the explicit general solution of
    :func:`dsolve` and its constants ``C1, C2, ...`` in order, ``None``
    when it does not give one explicit solution.

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.dsolve import explicit_solution
    >>> t = Symbol('t')
    >>> I = Function('I')(t)
    >>> explicit_solution(I.diff(t) + I/t - 1, I)
    (C1/t + t/2, [C1])
    """
    found = dsolve(equation, f)
    if len(found) != 1 or found[0].lhs != f:
        return None
    rhs = found[0].rhs
    if not isinstance(rhs, Expr):
        return None
    taken = {s.name for s in _symbols(_as_zero(equation))}
    constants = sorted((s for s in _symbols(rhs) if s.name not in taken and s.name.startswith('C')
                        and s.name[1:].isdigit()), key=lambda s: int(s.name[1:]))
    return rhs, constants


def solution_parts(equation: Basic, f: AppliedUndef) -> Optional[list[Expr]]:
    """Independent solutions of a homogeneous linear equation by the
    methods of :func:`linear_basis` which need no algorithm for rational
    coefficients (constant coefficients, Euler's equations, the first
    order and the reduction to the lowest derivative), each free of
    unevaluated integrals; ``None`` when there are none.

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.dsolve import solution_parts
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> solution_parts(y.diff(x, 2) - y, y)
    [exp(-x), exp(x)]
    """
    from .linear_ode import has_integral
    linear = linear_coefficients(equation, f)
    if linear is None or linear[1] != _ZERO:
        return None
    basis = linear_basis(linear[0], _variable(f), general=False)
    if basis is None:
        return None
    parts = [b for b in basis if not has_integral(b)]
    return parts or None


@evaluating
def dsolve(equation: Basic, f: AppliedUndef) -> list[Eq]:
    """The general solution of an ordinary differential equation in
    ``f`` by the classical methods (see the module docstring), as a list
    of equations (explicit ``Eq(f, ...)`` or implicit); ``[]`` when none
    of the methods applies.

    Parameters
    ==========

    equation : Eq or Expr
        The equation, an expression being equated to zero.
    f : AppliedUndef
        The unknown function ``f(x)``.

    Notes
    =====

    A float is the rational number it stores, as in the recurrences, the
    matrices and ``solve``: the equation of these numbers is solved and
    the numbers of its solutions are written back as floats of the
    largest precision of the input. ``0.1`` is not ``1/10``, and ``y'' +
    0.2*y' + 0.01*y`` has two close exponentials, not ``exp(-x/10)`` and
    ``x*exp(-x/10)``; ``nsimplify`` the input for the decimal fractions.

    A product of factors is solved factor by factor only when every factor
    with a derivative is solved (else ``[]``: the solutions of some factors
    are no general solution); a factor free of derivatives adds its zeros
    when it is a polynomial in ``f`` whose roots are found and which make
    the whole equation vanish, not where it has a pole. The zeros of other
    factors (``sin(f)``: ``f = k*pi``) are not given.

    Examples
    ========

    >>> from sympy_extras.core import Float, Function, Symbol
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers.dsolve import dsolve
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> dsolve(y.diff(x, 2) - 2*y.diff(x) + y - exp(2*x), y)
    [Eq(y(x), C1*exp(x) + C2*x*exp(x) + exp(2*x))]
    >>> dsolve(y.diff(x) - y/x, y)
    [Eq(y(x), C1*x)]
    >>> dsolve(y.diff(x, 2) + Float(2.0)*y.diff(x) + Float(1.0)*y, y)
    [Eq(y(x), C1*exp(-x) + C2*x*exp(-x))]
    >>> dsolve((x + y)*y.diff(x), y)
    [Eq(y(x), -x), Eq(y(x), C1)]
    """
    e = _as_zero(equation)
    x = _variable(f)
    n = _order(e, f)
    if n == 0:
        return []
    floats = [a for a in e.atoms(Float) if isinstance(a, Float)]
    if floats:
        # (sympy/sympy#32046 DH5: with the coefficients 2.0 and 1.0 the
        # characteristic roots were not found and y'' + 2.0*y' + 1.0*y gave a
        # family without its solution exp(-x)) a float is the rational
        # number it stores, as in the recurrences, the matrices and solve:
        # the equation of these numbers is solved, the numbers of the
        # solutions are written back as floats of the largest precision
        digits = max(a.dps for a in floats)
        exact = dsolve(_replaced(e, {a: number_from_fraction(a.as_fraction()) for a in floats}), f)
        return [_with_floats(s, f, digits) for s in exact]
    taken = _symbols(e)
    linear = linear_coefficients(e, f)
    if linear is not None:
        coefficients, b = linear
        found = _linear(coefficients, b, f, taken)
        return [] if found is None else found
    factors = _factors(e, f)
    if factors:
        solutions = _factorable(e, factors, f)
        if solutions is not None:
            return solutions
    if n == 1:
        found = _first_order(e, f, taken)
        return [] if found is None else found
    del x
    return []
