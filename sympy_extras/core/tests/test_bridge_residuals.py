"""The last operations the core sent to SymPy through the bridge, now
native: each test records the calls of the bridge (SymPy's, registered by
``sympy_extras.interop``) while the operation runs, checks that there are
none, and compares the result with SymPy's."""
from __future__ import annotations

from typing import Callable, Iterator, Optional
from contextlib import contextmanager

import mpmath
import sympy

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.symbol import Symbol
from sympy_extras.core.bridge import RewriteTarget, bridge, register_bridge
from sympy_extras.interop import SymPyBridge, expr_from_sympy, to_sympy

s = sympy


class _RecordingBridge(SymPyBridge):
    """SymPy's bridge, recording the operations which reach it."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def rewrite_node(self, e: Basic, args: tuple[Basic, ...], target: RewriteTarget, piecewise: bool
                     ) -> Optional[Basic]:
        self.calls.append('rewrite_node %s' % type(e).__name__)
        return SymPyBridge.rewrite_node(self, e, args, target, piecewise)

    def expand_func_node(self, e: Basic) -> Optional[Basic]:
        self.calls.append('expand_func_node %s' % type(e).__name__)
        return SymPyBridge.expand_func_node(self, e)

    def rewrite_named_node(self, e: Basic, args: tuple[Basic, ...], name: str, limitvar: Optional[Symbol]
                           ) -> Optional[Basic]:
        self.calls.append('rewrite_named_node %s' % type(e).__name__)
        return SymPyBridge.rewrite_named_node(self, e, args, name, limitvar)

    def nseries(self, node: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        self.calls.append('nseries %s' % type(node).__name__)
        return SymPyBridge.nseries(self, node, x, n, logx, cdir)

    def equals_zero(self, e: Expr) -> Optional[bool]:
        self.calls.append('equals_zero %s' % type(e).__name__)
        return SymPyBridge.equals_zero(self, e)

    def numeric(self, e: Expr, dps: int) -> Optional[mpmath.mpc]:
        self.calls.append('numeric %s' % type(e).__name__)
        return SymPyBridge.numeric(self, e, dps)


@contextmanager
def _recording() -> Iterator[_RecordingBridge]:
    previous = bridge()
    recorder = _RecordingBridge()
    register_bridge(recorder)
    try:
        yield recorder
    finally:
        register_bridge(previous)


def _same(theirs: sympy.Basic, ours: Callable[[], Basic]) -> None:
    with _recording() as recorder:
        result = ours()
    assert recorder.calls == [], recorder.calls
    assert str(theirs) in (str(to_sympy(result, evaluate=False)), str(to_sympy(result))), (result, theirs)


def test_rewrite_of_nodes_without_rules_needs_no_bridge() -> None:
    # hyper, meijerg, the pairs of Piecewise and IndexedRoot were sent to
    # SymPy's rewrite one by one (it has no rule for them and answered None)
    from sympy_extras.functions.elementary.trigonometric import Cos
    from sympy_extras.functions.special.gamma_functions import Gamma
    from sympy_extras.polys.cad.indexedroot_sympy import IndexedRoot
    a, u, n, x = s.symbols('a u n x')
    for e, theirs, ours in [
            (s.hyper((a / 2,), (s.Rational(1, 2),), -s.factorial(a)), s.cos, Cos),
            (s.hyper((s.Rational(1, 6),), (s.Rational(1, 2),), s.factorial(a)), s.gamma, Gamma),
            (s.meijerg(((-1, n + 1), ()), ((), (-1, 0)), u / a * s.factorial(n)), s.gamma, Gamma),
            (s.Piecewise((s.factorial(a), a > 0), (0, True)), s.gamma, Gamma),
            (IndexedRoot(x**3 - x - 1, x, 0) + s.factorial(a), s.gamma, Gamma)]:
        native = expr_from_sympy(e)
        _same(e.rewrite(theirs), lambda: native.rewrite(ours))


def test_divergent_sum_value_needs_no_bridge() -> None:
    # numeric_value(Sum(1, (i, 1, oo))) went to SymPy's evalf for its ValueError
    from sympy.testing.pytest import raises
    from sympy_extras.core.evalf import numeric_value
    i = s.Symbol('i', integer=True)
    native = expr_from_sympy(s.Sum(1, (i, 1, s.oo)))
    assert isinstance(native, Expr)
    with _recording() as recorder:
        raises(ValueError, lambda: numeric_value(native, 80))
    assert recorder.calls == [], recorder.calls
    raises(ValueError, lambda: s.Sum(1, (i, 1, s.oo)).evalf())


def test_tractable_rewrites_need_no_bridge() -> None:
    # erf, erfc, erfi, Ei, li, Li, uppergamma, besseli, besselk and
    # fibonacci went to SymPy's _eval_rewrite_as_tractable, whose helpers
    # _erfs, _eis, _besseli, _besselk came back wrapped
    from sympy_extras.core.rewriting import rewrite_tractable
    x, y = s.Symbol('x', positive=True), s.Symbol('y')
    # uppergamma has its own tractable form since the limits round (task LA,
    # functions/special/_tractable.py): exp(-z)*z**(a - 1)*_uppergammas(a, z),
    # where SymPy writes gamma(a) - lowergamma(a, z); it is checked below
    for e in [s.erf(x), -s.erf(x - 1), s.erfc(x), s.erfi(x), s.Ei(x), s.li(x), s.Li(x),
              s.besseli(y, x), s.besselk(2, x), s.besseli(1, y), s.fibonacci(x), s.erf(s.sinh(x)), s.Ei(s.erf(x))]:
        native, variable = expr_from_sympy(e), expr_from_sympy(x)
        assert isinstance(variable, Symbol)
        theirs = e.rewrite('tractable', deep=True, limitvar=x)
        _same(theirs, lambda: rewrite_tractable(native, variable))
        back = expr_from_sympy(theirs)
        _same(theirs.rewrite('intractable', deep=True), lambda: rewrite_tractable(back, None, True))
    native_upper, upper_variable = expr_from_sympy(s.uppergamma(y, x)), expr_from_sympy(x)
    assert isinstance(upper_variable, Symbol)
    tractable = rewrite_tractable(native_upper, upper_variable)
    assert str(tractable) == 'x**(y - 1)*exp(-x)*_uppergammas(y, x)'
    upper_back = rewrite_tractable(tractable, None, True)
    assert '_uppergammas' not in str(upper_back)
    at = {upper_variable: expr_from_sympy(s.Integer(2)), expr_from_sympy(y): expr_from_sympy(s.Rational(1, 3))}
    value = upper_back.subs(at)
    assert isinstance(value, Expr)
    assert abs(complex(value.evalf()) - complex(mpmath.gammainc(mpmath.mpf(1)/3, 2))) < 1e-12


def test_asymptotic_series_need_no_bridge() -> None:
    # the _eval_aseries of erf, erfc, erfi, Ei, Si, Ci, besseli, besselk and
    # of the helpers of the Gruntz algorithm went to SymPy's nseries
    from sympy.functions.special.bessel import _besseli, _besselk
    from sympy.functions.special.error_functions import _eis, _erfs
    w = s.Symbol('w', positive=True)
    variable = expr_from_sympy(w)
    assert isinstance(variable, Symbol)
    # (erfi(1/w): SymPy's series has the constant -I of the sector above the real axis, ours none, the function
    # being real there; series round, task AS1, docs/conventions.md)
    erfi_native = expr_from_sympy(s.erfi(1 / w))
    assert isinstance(erfi_native, Expr)
    _same(s.erfi(1 / w).nseries(w, n=4) + s.I, lambda: erfi_native.nseries(variable, n=4))
    for e in [s.erf(1 / w), s.erfc(1 / w), s.Ei(1 / w), s.Ei(-1 / w), s.Si(1 / w), s.Ci(1 / w),
              _erfs(1 / w), _eis(1 / w), _eis(-1 / w),
              s.Si((2 * w + 1) / w), s.erf(1 / w + 1 / w**2), _erfs(s.I / w),
              _eis(w), _erfs(w)]:
        native = expr_from_sympy(e)
        assert isinstance(native, Expr)
        _same(e.nseries(w, n=4), lambda: native.nseries(variable, n=4))
    # besseli, besselk and their helpers: native too, with the coefficients of DLMF 10.40.1-2,
    # a_k(nu) = (1/2 - nu)_k*(1/2 + nu)_k/((-2)**k*k!), where SymPy 1.14 has (nu - 1/2)_k
    # (sympy/sympy#31275, V89 and V90)
    expected = {
        s.besseli(2, 1 / w): 'sqrt(2)*(sqrt(w) - 15*w**(3/2)/8 + 105*w**(5/2)/128 + 315*w**(7/2)/1024 '
                             '+ O(w**(9/2)))*exp(1/w)/(2*sqrt(pi))',
        # (the factor 1/sqrt(2*pi) of besseli above: this helper is exp(-z)*besseli(nu, z). SymPy 1.14 has
        # sqrt(pi/2), the factor of besselk, and the test had it: the limit of sqrt(x)*exp(-x)*besseli(1, x)
        # at oo was sqrt(pi/2) for 1/sqrt(2*pi), see test_limits_of_functions_met_in_closed_forms)
        _besseli(1, 1 / w): 'sqrt(2)*(-105*w**(7/2)/1024 - 15*w**(5/2)/128 - 3*w**(3/2)/8 + sqrt(w))/(2*sqrt(pi)) '
                            '+ O(w**(9/2))',
        # (the same terms as before, now by the expansion of the helper: at the order 0 the helper was
        # written exp(z)*besselk(0, z) first, SymPy's test of the order for the argument)
        _besselk(0, 1 / w): 'sqrt(2)*sqrt(pi)*(-75*w**(7/2)/1024 + 9*w**(5/2)/128 - w**(3/2)/8 + sqrt(w))/2 '
                            '+ O(w**(9/2))'}
    for e, text in expected.items():
        native = expr_from_sympy(e)
        assert isinstance(native, Expr)
        with _recording() as recorder:
            result = native.nseries(variable, n=4)
        assert recorder.calls == [], recorder.calls
        assert str(to_sympy(result, evaluate=False)) == text, (e, result)


def test_limits_with_the_special_functions_match_sympy() -> None:
    from sympy_extras.core.limits import limit
    x = s.Symbol('x', positive=True)
    for e in [(s.erf(x) - 1) * s.exp(x**2) * x, s.erfc(x) * s.exp(x**2) * x, s.erfi(x) * s.exp(-x**2) * x,
              s.Ei(x) * s.exp(-x) * x, s.li(x) * s.log(x) / x, s.Li(x) * s.log(x) / x,
              s.besselk(1, x) * s.exp(x) * s.sqrt(x), s.Si(x), s.Ei(-x) * x * s.exp(x),
              s.fibonacci(x + 1) / s.fibonacci(x), s.erf(x)**x]:
        native, variable, point = expr_from_sympy(e), expr_from_sympy(x), expr_from_sympy(s.oo)
        assert isinstance(variable, Symbol)
        _same(s.limit(e, x, s.oo), lambda: limit(native, variable, point))


def test_expint_series_through_a_polar_ei_is_not_sympys() -> None:
    # SymPy 1.14 expands Ei(exp_polar(I*pi)/w) without its branch term
    # I*pi: expint(2, 1/w).series(w) is -I*pi/w + O(w**3), and
    # limit(x*exp(x)*expint(2, x), x, oo) is -oo*I (it is 1); the native
    # asymptotic series of Ei keeps the branch term of a polar argument
    from sympy_extras.core.limits import limit
    from sympy_extras.core.numbers import I
    w = s.Symbol('w', positive=True)
    assert str(s.expint(2, 1 / w).series(w, 0, 3)) == '-I*pi/w + O(w**3)'
    native, variable = expr_from_sympy(s.expint(2, 1 / w)), expr_from_sympy(w)
    assert isinstance(native, Expr) and isinstance(variable, Symbol)
    assert not native.nseries(variable, n=4).has(I)
    x = s.Symbol('x', positive=True)
    e, v = expr_from_sympy(x * s.exp(x) * s.expint(2, x)), expr_from_sympy(x)
    assert isinstance(v, Symbol)
    assert limit(e, v, expr_from_sympy(s.oo)) == 1


def test_equals_of_polar_differences_needs_no_bridge() -> None:
    # the differences with exp_polar went to SymPy's equals (the native
    # simplify would take exp_polar(0) - 1 for zero; SymPy does not)
    import random
    z, x = s.symbols('z x')
    I, pi = s.I, s.pi
    logged = [-1 + s.exp_polar(0), z**s.Rational(1, 3) * s.exp_polar(4 * I * pi / 3) - 1,
              s.sqrt(z) * s.exp_polar(3 * I * pi / 2) - 1, z**(s.exp_polar(0) / 2) * s.exp_polar(3 * I * pi / 2) - 1,
              x * s.exp_polar(2 * I * pi) - 1]
    rng = random.Random(3)
    polars = [s.exp_polar(0), s.exp_polar(I * pi), s.exp_polar(2 * I * pi), s.exp_polar(3 * I * pi / 2),
              s.exp_polar(-I * pi), s.polar_lift(-1), s.exp_polar(I * pi / 2), s.exp_polar(1)]
    atoms = [z, x, s.sqrt(z), z**s.Rational(1, 3), s.Integer(2), s.sqrt(2), z**2]
    drawn = [rng.choice(polars) * rng.choice(atoms) - rng.choice([1, 2, z, rng.choice(polars) * rng.choice(atoms)])
             for _ in range(40)]
    for e in logged + drawn:
        if e == 0:
            continue
        native = expr_from_sympy(e)
        assert isinstance(native, Expr)
        with _recording() as recorder:
            ours = native.equals(0)
        assert recorder.calls == [], (e, recorder.calls)
        theirs = e.equals(0)
        # undecided where SymPy decides is allowed, a different decision is not
        assert ours is None or theirs is None or ours == theirs, (e, ours, theirs)
        if e in logged:
            assert ours == theirs, (e, ours, theirs)


def test_values_and_signs_of_polar_numbers_match_sympy() -> None:
    # periodic_argument, principal_branch had no value; the sign of
    # exp_polar(I*pi) was unknown (SymPy's is -1, by its value)
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.elementary.complexes import sign as native_sign
    I, pi = s.I, s.pi
    for e in [s.principal_branch(s.exp_polar(5 * I * pi / 2) * s.polar_lift(2 + I), 2 * pi),
              s.exp_polar(I * pi / 3), s.polar_lift(2 + I) * s.exp_polar(0), s.exp_polar(I * pi / 2) + 1]:
        native = expr_from_sympy(e)
        assert isinstance(native, Expr)
        value = numeric_value(native, 80)
        assert value is not None and abs(complex(value) - complex(e.evalf(25))) < 1e-15, e
    for e in [s.exp_polar(1), s.exp_polar(I * pi), s.exp_polar(1 + I * pi), s.exp_polar(-I * pi),
              s.exp_polar(3 * I * pi)]:
        native = expr_from_sympy(e)
        assert isinstance(native, Expr)
        assert (native.is_positive, native.is_negative) == (e.is_positive, e.is_negative), e
        assert str(to_sympy(native_sign(native))) == str(s.sign(e)), e
