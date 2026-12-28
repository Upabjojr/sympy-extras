"""Meijer G-functions with coincident poles: the logarithmic cases of
Slater's theorem which have closed forms.

When two of the parameters ``b_1, ..., b_m`` differ by an integer, the
poles of ``Gamma(b_j - s)`` in the Mellin–Barnes integral coincide, the
residues have logarithms and Slater's theorem (DLMF 16.17.2) gives no
sum of hypergeometric functions. ``hyperexpand`` expands such a function
in two ways:

- by a formula of the table of :mod:`~sympy_extras.simplify.hyperexpand`
  for a family whose coincident parameters are all congruent modulo 1
  (the matchers below), every member being reached by the shift
  operators: Macdonald's function ``K_0`` (already in SymPy's table),
  Tricomi's function ``U(1/2 + k, 1 + n, z)`` written with ``K_0`` and
  ``K_1``, the products ``K_0(x)**2``, ``I_0(x)*K_0(x)`` and
  ``J_0(x)*Y_0(x)`` of Bessel functions, with their integer-order
  members ``K_n(x)**2``, ``I_n(x)*K_n(x)`` and ``J_n(x)*Y_n(x)``, and
  Bessel's function of the second kind ``Y_0(2*x)`` with its members
  ``Y_n`` (known bugs, batch 29: the integral of
  ``cos(sqrt(x**2 + 1))/sqrt(x**2 + 1)`` over ``(0, oo)`` was left a
  G-function);
- for ``p = q = 2`` by the representation of ``G^{2,2}_{2,2}`` and
  ``G^{2,0}_{2,2}`` as one Gauss function of ``1 - z``
  (:func:`second_kind_2f1`), whose expansion knows nothing of the
  coincident poles at ``z = 0``.

The formulas, with ``x = sqrt(z)``:

- ``G^{2,0}_{1,2}(z | a; b1, b2) = z**b2*exp(-z)*U(a - b1, b2 - b1 + 1, z)``
  and ``G^{2,1}_{1,2}(z | a; b1, b2) = Gamma(1 - a + b1)*Gamma(1 - a +
  b2)*z**b1*U(1 - a + b1, 1 + b1 - b2, z)`` [Luke]_ 5.6, with
  ``U(1/2, 1, 2*y) = exp(y)*K_0(y)/sqrt(pi)`` (DLMF 13.6.10);
- ``K_nu(x)**2 = sqrt(pi)/2*G^{3,0}_{1,3}(x**2 | 1/2; 0, nu, -nu)``,
  ``I_nu(x)*K_nu(x) = G^{2,1}_{1,3}(x**2 | 1/2; 0, nu; -nu)/(2*sqrt(pi))``,
  ``J_nu(x)*Y_nu(x) = -G^{2,0}_{1,3}(x**2 | 1/2; 0, nu; -nu)/sqrt(pi)``
  ([PBM3]_ 8.4.23, 8.4.19);
- ``G^{2,0}_{1,3}(z | rho + 1/2; rho, rho; rho + 1/2) =
  -z**rho*Y_0(2*x)``, from the case ``nu = 0`` of ``Y_nu(2*x) =
  G^{2,0}_{1,3}(z | -nu/2 - 1/2; nu/2, -nu/2; -nu/2 - 1/2)`` (checked
  against ``mpmath.meijerg``; the parameters ``1/2`` in place of
  ``-1/2`` change the sign), with the basis ``z**rho*Y_0(2*x),
  z**(rho + 1/2)*Y_1(2*x)`` (``theta`` of it is ``[[rho, -1], [z,
  rho]]`` times it);
- ``G^{2,2}_{2,2}(z | a1, a2; b1, b2) = Gamma(1 - a1 + b1)*Gamma(1 - a1 +
  b2)*Gamma(1 - a2 + b1)*Gamma(1 - a2 + b2)/Gamma(2 - a1 - a2 + b1 + b2)
  * z**b1*2F1(1 - a1 + b1, 1 - a2 + b1; 2 - a1 - a2 + b1 + b2; 1 - z)``
  and, for ``|z| < 1``, ``G^{2,0}_{2,2}(z | a1, a2; b1, b2) = z**b1*(1 -
  z)**(s - 1)/Gamma(s)*2F1(a2 - b2, a1 - b2; s; 1 - z)``, ``s = a1 + a2 -
  b1 - b2`` ([Luke]_ 5.4, [PBM3]_ 8.4.49).

Each formula was checked against ``mpmath.meijerg`` at non-integer
parameters, and the bases and their derivatives (``theta = z*d/dz``)
against the recurrences of the Bessel functions (``K_0' = -K_1``,
``K_1'(x) = -K_0(x) - K_1(x)/x`` and the like); the tests check the
expansions of shifted members numerically.

References
==========

.. [Luke] Y. L. Luke, *The special functions and their approximations*,
   volume 1, Academic Press, 1969, chapter 5.
.. [PBM3] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, *Integrals
   and series, volume 3: more special functions*, Gordon and Breach,
   1990, section 8.4.
.. [DLMF] NIST Digital Library of Mathematical Functions, 13.6.10,
   16.17, https://dlmf.nist.gov.

Examples
========

>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.functions.special.hyper import meijerg
>>> from sympy_extras.simplify.hyperexpand import hyperexpand
>>> z = Symbol('z', positive=True)
>>> hyperexpand(meijerg([], [Rational(1, 2)], [0, 0], [], z))
exp(-z/2)*besselk(0, z/2)/sqrt(pi)
>>> hyperexpand(meijerg([], [Rational(1, 2)], [0, 0], [Rational(1, 2)], z))
-bessely(0, 2*sqrt(z))
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Integer, Rational, pi
from sympy_extras.core.power import sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.matrices.dense import ExprMatrix

from .hyperexpand import GFunction, MeijerFormula, _mod1

__all__ = ['add_logarithmic_meijerg_formulae', 'second_kind_2f1']

HALF = Rational(1, 2)
Repl = dict[Basic, Basic]
Matcher = Callable[[GFunction], Optional[tuple[Repl, GFunction]]]


def _difference(u: Expr, v: Expr) -> Optional[int]:
    """``u - v`` when it is an integer."""
    from sympy_extras.core.function import expand
    d = expand(u - v)
    return d.p if isinstance(d, Integer) else None


def _half_apart(x: Expr, b: Expr) -> bool:
    """Whether ``x - b`` is an integer plus one half."""
    from sympy_extras.core.function import expand
    return _mod1(expand(x - b)) == HALF


def _lowest(values: Sequence[Expr]) -> Optional[Expr]:
    """The lowest of parameters which differ by integers, ``None`` when
    two of them do not."""
    low = values[0]
    for v in values[1:]:
        d = _difference(v, low)
        if d is None:
            return None
        if d < 0:
            low = v
    return low


def _family(an: int, ap: int, bm: int, bq: int) -> Callable[[Expr], GFunction]:
    """The function of a family with the lower parameters all ``rho`` and the
    upper one ``rho + 1/2`` (in ``an`` or in ``ap``)."""
    def make(rho: Expr) -> GFunction:
        return GFunction([rho + HALF] * an, [rho + HALF] * ap, [rho] * bm, [rho] * bq)
    return make


def _matcher(rho: Symbol, sizes: tuple[int, int, int, int]) -> Matcher:
    """The matcher of the family of ``sizes`` (``len`` of ``an``, ``ap``,
    ``bm``, ``bq``, one upper parameter): every lower parameter congruent
    to the others modulo 1, the upper one half an integer away; the
    member of the formula has them at the lowest lower parameter, which
    the shift operators raise."""
    make = _family(*sizes)

    def match(func: GFunction) -> Optional[tuple[Repl, GFunction]]:
        upper = (func.an + func.ap)[0]
        y = _lowest(list(func.bm + func.bq))
        if y is None or not _half_apart(upper, y):
            return None
        return {rho: y}, make(y)
    return match


def add_logarithmic_meijerg_formulae(formulae: list[MeijerFormula]) -> None:
    """Append to ``formulae`` the families of G-functions with coincident
    poles (module docstring): their basis ``B``, ``C`` with ``G = C*B`` and
    ``M`` with ``z*d/dz B = M*B``."""
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.bessel import besseli, besselj, besselk, bessely
    z = Dummy('z')
    rho = Dummy('rho')
    x = sqrt(z)

    def add(sizes: tuple[int, int, int, int], B: Sequence[Expr], C: Sequence[Expr],
            M: Sequence[Sequence[Expr]]) -> None:
        f = _family(*sizes)(rho)
        formulae.append(MeijerFormula(f.an, f.ap, f.bm, f.bq, z, [rho], ExprMatrix.column(B),
                                      ExprMatrix.from_rows([C]), ExprMatrix.from_rows(M), _matcher(rho, sizes)))

    zr = z**rho
    # G^{2,0}_{1,2}(z | rho + 1/2; rho, rho) = z**rho*exp(-z/2)*K_0(z/2)/sqrt(pi)
    f0, f1 = exp(-z/2)*besselk(0, z/2), z*exp(-z/2)*besselk(1, z/2)
    add((0, 1, 2, 0), [zr*f0, zr*f1], [1/sqrt(pi), Integer(0)],
        [[rho - z/2, -HALF], [-z**2/2, rho - z/2]])
    # G^{2,1}_{1,2}(z | rho + 1/2; rho, rho) = sqrt(pi)*z**rho*exp(z/2)*K_0(z/2)
    g0, g1 = exp(z/2)*besselk(0, z/2), z*exp(z/2)*besselk(1, z/2)
    add((1, 0, 2, 0), [zr*g0, zr*g1], [sqrt(pi), Integer(0)],
        [[rho + z/2, -HALF], [-z**2/2, rho + z/2]])
    # G^{3,0}_{1,3}(z | rho + 1/2; rho, rho, rho) = 2*z**rho*K_0(sqrt(z))**2/sqrt(pi)
    k0, k1 = besselk(0, x), besselk(1, x)
    add((0, 1, 3, 0), [zr*k0**2, zr*x*k0*k1, zr*z*k1**2], [2/sqrt(pi), Integer(0), Integer(0)],
        [[rho, Integer(-1), Integer(0)], [-z/2, rho, -HALF], [Integer(0), -z, rho]])
    # G^{2,1}_{1,3}(z | rho + 1/2; rho, rho; rho) = 2*sqrt(pi)*z**rho*I_0(sqrt(z))*K_0(sqrt(z))
    i0, i1 = besseli(0, x), besseli(1, x)
    add((1, 0, 2, 1), [zr*i0*k0, zr*x*(i1*k0 - i0*k1), zr*z*i1*k1], [2*sqrt(pi), Integer(0), Integer(0)],
        [[rho, HALF, Integer(0)], [z, rho, Integer(-1)], [Integer(0), -z/2, rho]])
    # G^{2,0}_{1,3}(z | rho + 1/2; rho, rho; rho) = -sqrt(pi)*z**rho*J_0(sqrt(z))*Y_0(sqrt(z))
    j0, j1, y0, y1 = besselj(0, x), besselj(1, x), bessely(0, x), bessely(1, x)
    add((0, 1, 2, 1), [zr*j0*y0, zr*x*(j1*y0 + j0*y1), zr*z*j1*y1], [-sqrt(pi), Integer(0), Integer(0)],
        [[rho, -HALF, Integer(0)], [z, rho, Integer(-1)], [Integer(0), z/2, rho]])
    # G^{2,0}_{1,3}(z | rho + 1/2; rho, rho; rho + 1/2) = -z**rho*Y_0(2*sqrt(z)) (known bugs, batch 29: the
    # cosine of sqrt(x**2 + 1) over its argument stayed a G-function)
    w = 2*x
    formulae.append(MeijerFormula([], [rho + HALF], [rho, rho], [rho + HALF], z, [rho],
                                  ExprMatrix.column([zr*bessely(0, w), zr*x*bessely(1, w)]),
                                  ExprMatrix.from_rows([[Integer(-1), Integer(0)]]),
                                  ExprMatrix.from_rows([[rho, Integer(-1)], [z, rho]]), _bessely_matcher(rho)))


def _bessely_matcher(rho: Symbol) -> Matcher:
    """The matcher of ``G^{2,0}_{1,3}(z | a; b1, b2; b3)`` with ``b1 - b2``
    an integer and ``a`` and ``b3`` half an integer away from them (the
    Bessel function ``Y_n``, DLMF 10.9 with 16.18): the member of the
    formula has the lower parameters ``b1, b2`` at the lowest of them,
    which the shift operators raise."""
    def match(func: GFunction) -> Optional[tuple[Repl, GFunction]]:
        y = _lowest(list(func.bm))
        if y is None or not _half_apart(func.ap[0], y) or not _half_apart(func.bq[0], y):
            return None
        return {rho: y}, GFunction([], [y + HALF], [y, y], [y + HALF])
    return match


def second_kind_2f1(an: Sequence[Expr], ap: Sequence[Expr], bm: Sequence[Expr], bq: Sequence[Expr],
                    z: Symbol) -> Optional[Expr]:
    """``G^{2,2}_{2,2}(z)`` (every ``z`` off the cut) or ``G^{2,0}_{2,2}(z)``
    (``|z| < 1``) as one Gauss function of ``1 - z``, expanded by
    ``hyperexpand`` where it can be (module docstring); ``None`` for other
    signatures, or where the formula is a limit (a lower parameter of the
    Gauss function a nonpositive integer).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.core.numbers import Integer
    >>> from sympy_extras.simplify.meijerlog import second_kind_2f1
    >>> z = Symbol('z')
    >>> second_kind_2f1([Integer(0), Integer(0)], [], [Integer(0), Integer(0)], [], z)
    -log(z)/(1 - z)
    """
    from sympy_extras.core.function import expand
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.functions.special.hyper import hyper
    from .hyperexpand import hyperexpand
    if len(bm) != 2 or bq or len(an) + len(ap) != 2:
        return None
    b1, b2 = bm
    w = Dummy('w')
    if len(an) == 2:
        a1, a2 = an
        c = expand(2 - a1 - a2 + b1 + b2)
        if c.is_integer is True and c.is_nonpositive is True:
            return None
        factor = gamma(1 - a1 + b1)*gamma(1 - a1 + b2)*gamma(1 - a2 + b1)*gamma(1 - a2 + b2)/gamma(c)
        upper = [expand(1 - a1 + b1), expand(1 - a2 + b1)]
    elif len(ap) == 2:
        a1, a2 = ap
        c = expand(a1 + a2 - b1 - b2)
        if c.is_integer is True and c.is_nonpositive is True:
            return None
        factor = (1 - z)**(c - 1)/gamma(c)
        upper = [expand(a2 - b2), expand(a1 - b2)]
    else:
        return None
    expanded = hyperexpand(hyper(upper, [c], w))._xreplace_evaluated({w: 1 - z})
    assert isinstance(expanded, Expr)
    return factor * z**b1 * expanded
