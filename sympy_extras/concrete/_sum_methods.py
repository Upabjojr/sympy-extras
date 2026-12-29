"""The methods of summation which :func:`~sympy_extras.concrete.summations.eval_sum`
tries after SymPy's own (``eval_sum_symbolic``) have found nothing (not in
SymPy).

Each method takes the summand ``f`` and the limits ``(i, a, b)`` of a sum
whose range is not a small number of terms, and returns its value, or
``None`` when the method does not apply or finds nothing; it is never
given a sum it must evaluate term by term. A value is checked by the
method itself: a wrong value is worse than none. The cases of the
parameters (the poles, the ends of the range, the reversed ranges) are
added to the value afterwards by ``eval_sum``, as for SymPy's methods.

The methods are tried in the order of :func:`methods`; each one is
imported where it is listed, so that a module of the methods may import
:mod:`~sympy_extras.concrete.summations`.
"""

from __future__ import annotations

from typing import Callable, Optional

from sympy_extras.core.expr import Expr
from sympy_extras.core.symbol import Symbol

#: a method of summation: ``(f, i, a, b)`` to the value of the sum of
#: ``f`` over ``a <= i <= b``, or ``None``
SumMethod = Callable[[Expr, Symbol, Expr, Expr], Optional[Expr]]


def methods() -> list[SumMethod]:
    """The methods of summation in the order they are tried (one import
    and one append for each)."""
    found: list[SumMethod] = []
    # task SA: rational functions (and (-1)**k times one) by the polygamma functions of their poles
    from .rational import polygamma_sum
    found.append(polygamma_sum)
    # task SC: Euler sums (harmonic numbers and polygamma functions) and series of zeta values
    from .eulersums import euler_series_method
    found.append(euler_series_method)
    # task SE: a Piecewise with conditions in the index (the cases an inner sum leaves in the index of a double sum)
    from .multisums import piecewise_sum
    found.append(piecewise_sum)
    # task SF of the summation round: q-hypergeometric terms (q-Gosper, q-Zeilberger, the q-summation theorems)
    from .qsums import q_sum
    found.append(q_sum)
    # task SB of the summation round: harmonic numbers and nested sums by
    # Karr's algorithm in difference fields, with new sums of a smaller
    # depth where needed; powers and harmonic numbers of a symbolic order
    from .karr import difference_field_sum
    found.append(difference_field_sum)
    # task SG: sums of C-finite terms (Fibonacci, Lucas, tribonacci numbers, Chebyshev polynomials of the index)
    from .cfinite import cfinite_sum_method
    found.append(cfinite_sum_method)
    # known bugs, batch 30: creative telescoping (Zeilberger's recurrence solved in closed form), last as the
    # slowest, within a tenth of the time limit
    from .zeilberger import creative_telescoping_sum
    found.append(creative_telescoping_sum)
    return found


def sum_by_methods(f: Expr, i: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """The value of the first method of :func:`methods` which finds one."""
    for method in methods():
        value = method(f, i, a, b)
        if value is not None:
            return value
    return None
