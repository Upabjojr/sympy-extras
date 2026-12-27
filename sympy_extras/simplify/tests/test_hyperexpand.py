"""hyperexpand against SymPy (the oracle): the formula found for a
function, with its basis, closed form and matrices."""
from __future__ import annotations

import importlib
from typing import Callable

import sympy
from sympy import Rational as R

from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.interop import expr_from_sympy
from sympy_extras.matrices import ExprMatrix
from sympy_extras.simplify.hyperexpand import Formula, FormulaCollection, HyperFunction

sympy_hyperexpand = importlib.import_module('sympy.simplify.hyperexpand')


def _strs(m: ExprMatrix) -> list[str]:
    return [str(to_sympy(e, evaluate=False)) for e in m]


def _ours(f: Formula) -> tuple[str, list[str], list[str], list[str]]:
    params = str(tuple(to_sympy(e) for e in f.func.ap)) + str(tuple(to_sympy(e) for e in f.func.bq))
    return (params, _strs(f.B), _strs(f.C), _strs(f.M))


def test_lookup_origin_matches_sympy() -> None:
    a, b = sympy.symbols('a b')
    cases = [([R(1, 2), 1], [R(3, 2)]), ([1, 1], [2]), ([], []), ([a], []), ([R(1, 2), R(1, 2)], [R(3, 2)]),
             ([a, a + R(1, 2)], [2*a]), ([3, 3], [4]), ([R(1, 2), 2], [R(5, 2)]), ([1], [b]), ([1], [5]), ([a], [2*a]),
             ([2], [3]), ([], [R(1, 2)]), ([], [b]), ([1, 1], [2, 2]), ([R(1, 2)], [R(3, 2), R(3, 2)]),
             ([a, -a], [R(1, 2)]), ([R(1, 2), R(1, 2)], [1]), ([R(1, 2), a], [R(3, 2), a + 1]),
             ([1, 1, a], [2, 2, a + 1]), ([a], [a + 1]), ([R(1, 2)], [b, 2 - b]), ([1, 2], [3]), ([R(1, 3)], [R(4, 3)]),
             ([a, b], [a + b])]
    theirs_collection, ours_collection = sympy_hyperexpand.FormulaCollection(), FormulaCollection()
    for ap, bq in cases:
        theirs = theirs_collection.lookup_origin(sympy_hyperexpand.Hyper_Function(ap, bq))
        ap_ours: list[Expr] = [expr_from_sympy(sympy.sympify(x)) for x in ap]
        bq_ours: list[Expr] = [expr_from_sympy(sympy.sympify(x)) for x in bq]
        ours = ours_collection.lookup_origin(HyperFunction(ap_ours, bq_ours))
        if theirs is None:
            assert ours is None, (ap, bq)
            continue
        assert ours is not None, (ap, bq)
        want = (str(tuple(theirs.func.ap)) + str(tuple(theirs.func.bq)), [str(e) for e in theirs.B],
                [str(e) for e in theirs.C], [str(e) for e in theirs.M])
        assert _ours(ours) == want, (ap, bq)


def test_operators_and_reduce_order_match_sympy() -> None:
    import random
    from sympy_extras.simplify import hyperexpand as H
    a, b, z = sympy.symbols('a b z')

    def ours_list(values: list[sympy.Expr]) -> list[Expr]:
        return [expr_from_sympy(sympy.sympify(v)) for v in values]

    def attempt(make: Callable[[], list[str]]) -> list[str]:
        try:
            return make()
        except (ValueError, ZeroDivisionError):
            return ['error']

    def ours(op: H.Operator) -> list[str]:
        return [str(to_sympy(c, evaluate=False)) for c in op.coeffs]

    rng = random.Random(3)
    values = [R(1, 2), R(3, 2), 2, 3, R(-1, 2), a, a + 1, b, 2*a, R(1, 3), -a, a - R(1, 2)]
    zz = expr_from_sympy(z)
    for _ in range(30):
        ap = [rng.choice(values) for _ in range(rng.randint(1, 3))]
        bq = [rng.choice(values) for _ in range(rng.randint(1, 3))]
        i, j = rng.randrange(len(ap)), rng.randrange(len(bq))
        assert attempt(lambda: ours(H.UnShiftA(ours_list(ap), ours_list(bq), i, zz))) == attempt(
            lambda: [str(c) for c in sympy_hyperexpand.UnShiftA(ap, bq, i, z)._poly.all_coeffs()]), (ap, bq, i)
        assert attempt(lambda: ours(H.UnShiftB(ours_list(ap), ours_list(bq), j, zz))) == attempt(
            lambda: [str(c) for c in sympy_hyperexpand.UnShiftB(ap, bq, j, z)._poly.all_coeffs()]), (ap, bq, j)
        lists = [[rng.choice(values) for _ in range(rng.randint(1, 2))] for _ in range(4)]
        for name, k in [('MeijerUnShiftA', 2), ('MeijerUnShiftB', 0), ('MeijerUnShiftC', 3), ('MeijerUnShiftD', 1)]:
            idx = rng.randrange(len(lists[k]))
            ours_cls, theirs_cls = getattr(H, name), getattr(sympy_hyperexpand, name)
            assert attempt(lambda: ours(ours_cls(*[ours_list(v) for v in lists], idx, zz))) == attempt(
                lambda: [str(c) for c in theirs_cls(*lists, idx, z)._poly.all_coeffs()]), (name, lists, idx)
        theirs_func, theirs_ops = sympy_hyperexpand.reduce_order(
            sympy_hyperexpand.Hyper_Function(ap + [a + 2, 3], bq + [a, 1]))
        ours_func, ours_ops = H.reduce_order(H.HyperFunction(ours_list(ap + [a + 2, 3]), ours_list(bq + [a, 1])))
        assert str(tuple(to_sympy(x) for x in ours_func.ap)) == str(tuple(theirs_func.ap))
        assert str(tuple(to_sympy(x) for x in ours_func.bq)) == str(tuple(theirs_func.bq))
        assert [[str(to_sympy(c, evaluate=False)) for c in op.coeffs] for op in ours_ops] == \
            [[str(c) for c in op._poly.all_coeffs()] for op in theirs_ops]


# the differences left, from the core: 2**(2*a) is 4**a; arg and the
# imaginary values of erf(I) and of the Catalan sum differ from SymPy's
# (Abs(...) remains); the sign of fresnels(2/sqrt(pi)) is not decided
# (SymPy evaluates it); the value of the FresnelS formula at 1 is a square
# root of a product here; hyper([1/3], [4/3]) does not finish
_KNOWN_DIFFERENT = {('[3/4]', '[3/2, 7/4]', '1'), ('[3/4]', '[3/2, 7/4]', '-1'), ('[1/2, a]', '[3/2, a + 1]', 'z**2/4'), ('[a]', '[a + 1]', 'z**2/4'),
                    ('[1/2, 1/2, 1]', '[3/2, 3/2]', '-1'), ('[1]', '[3/2]', '-1')}
# the basis function Ei(z) - log(z), wrong in SymPy on the negative real axis
# (sympy/sympy#31283, H2): checked by its values in test_sympy_issue_31283
_KNOWN_DIFFERENT |= {('[1, 1]', '[2, 2]', argument) for argument in ('z', '-1', 'z**2/4', '-z')}


def test_hyperexpand_of_hypergeometric_functions_matches_sympy() -> None:
    from sympy_extras.simplify.hyperexpand import _hyperexpand
    a, b, z = sympy.symbols('a b z')
    cases = [([R(1, 2), 1], [R(3, 2)]), ([1, 1], [2]), ([], []), ([a], []), ([R(1, 2), R(1, 2)], [R(3, 2)]),
             ([a, a + R(1, 2)], [2*a]), ([3, 3], [4]), ([1], [b]), ([a], [2*a]), ([2], [3]), ([], [R(1, 2)]),
             ([], [b]), ([1, 1], [2, 2]), ([R(1, 2)], [R(3, 2), R(3, 2)]), ([R(3, 4)], [R(3, 2), R(7, 4)]),
             ([a, -a], [R(1, 2)]), ([R(1, 2), R(1, 2)], [1]), ([R(-1, 2), R(1, 2)], [1]),
             ([R(1, 2), a], [R(3, 2), a + 1]), ([a], [a + 1]), ([-2, a], [b]), ([-1, -2], [-3]),
             ([1, 1, 1], [2, 2]), ([2, 3], [5]), ([a, b], [a + 1]), ([1, 2, 3], [4, 5]), ([1], [R(3, 2)]),
             ([R(1, 2), R(1, 2), 1], [R(3, 2), R(3, 2)]), ([], [2])]
    for ap, bq in cases:
        for x in [z, sympy.Integer(1), sympy.Integer(-1), z**2/4, -z]:
            if (str(ap), str(bq), str(x)) in _KNOWN_DIFFERENT:
                continue
            want = str(sympy_hyperexpand._hyperexpand(sympy_hyperexpand.Hyper_Function(ap, bq), x))
            func = HyperFunction([expr_from_sympy(sympy.sympify(v)) for v in ap],
                                 [expr_from_sympy(sympy.sympify(v)) for v in bq])
            assert str(to_sympy(_hyperexpand(func, expr_from_sympy(x)), evaluate=False)) == want, (ap, bq, x)


def test_meijerg_expansions_match_sympy() -> None:
    from sympy import meijerg
    from sympy_extras.simplify.hyperexpand import hyperexpand
    a, b, z = sympy.symbols('a b z')
    cases = [meijerg([1], [], [], [], z), meijerg([], [1], [0], [], z), meijerg([], [], [0], [], z),
             meijerg([], [], [R(1, 2)], [0], z), meijerg([], [], [0], [R(1, 2)], z), meijerg([], [], [a], [-a], z),
             meijerg([], [], [a], [a + R(1, 2)], z), meijerg([1, 1], [], [], [0], z), meijerg([], [], [1, 1], [0, 0], z),
             meijerg([], [], [a], [], z), meijerg([], [], [0, R(1, 2)], [], z), meijerg([], [], [R(1, 2), 0], [], z**2/4),
             meijerg([], [], [a, b], [], z), meijerg([], [1], [a, b], [], z), meijerg([1 - a], [], [0], [-a], z),
             meijerg([a], [], [b], [], z), meijerg([], [a], [b], [], z),
             meijerg([], [R(1, 2)], [0], [], z),
             meijerg([a], [a], [b], [b], z), meijerg([R(1, 2)], [1], [0, 0], [], z)]
    for e in cases:
        assert str(to_sympy(hyperexpand(expr_from_sympy(e)), evaluate=False)) == str(sympy.hyperexpand(e)), e
    # G^{2,0}_{0,2} with lower parameters differing by an integer (they were in the list above):
    # SymPy keeps the function, the table here has the formula in besselk
    # (test_sympy_issues_second_pass.test_hyperexpand_of_the_g_function_of_besselk_of_integer_order)
    for e in [meijerg([], [], [0, 0], [], z), meijerg([], [], [-R(1, 2), R(1, 2)], [], z)]:
        assert sympy.hyperexpand(e) == e
        ours = to_sympy(hyperexpand(expr_from_sympy(e)))
        assert not ours.has(meijerg) and ours.has(sympy.besselk), e
        assert abs(sympy.N(ours.subs(z, R(7, 10)) - e.subs(z, R(7, 10)), 20)) < 1e-15, e


def test_divergent_meijerg_at_one_is_not_zero() -> None:
    # SymPy's _meijergexpand tests (re(nu) < -1) is not False, which always
    # holds, so G(1) = meijerg(((), (a,)), ((0,), ()), 1) = (1 - z)**(a - 1)/gamma(a)
    # at z = 1 was 0 also for a = 1/2 and a = -1/2, where it diverges
    from sympy_extras.core import Integer, Rational
    from sympy_extras.functions.special.hyper import MeijerG, meijerg
    from sympy_extras.simplify.hyperexpand import hyperexpand
    for a in (Rational(1, 2), Rational(-1, 2)):
        assert isinstance(hyperexpand(meijerg([], [a], [Integer(0)], [], Integer(1))), MeijerG), a
    # re(nu) < -1: the value at z = 1 is the limit 0
    for a in (Integer(2), Rational(3, 2)):
        assert hyperexpand(meijerg([], [a], [Integer(0)], [], Integer(1))) == 0, a


def test_residue_matches_sympy() -> None:
    from sympy import I, cos, exp, gamma, pi, sin
    from sympy_extras.series import residue
    x, a, z = sympy.symbols('x a z')
    cases = [(1/x, 0), (exp(x)/x**3, 0), (1/sin(x)**2, 0), (gamma(x), -2), (gamma(x), 0), (1/(x**2 + 1), I),
             (gamma(x)*gamma(a - x)*z**x, -1), (gamma(x)**2*z**x, -1), (cos(x)/x**4, 0), (1/(x*(x - 1)), 1),
             (gamma(-x)*z**x, 2), (x/(x - 2)**2, 2), (sympy.cot(x), pi), (1/(exp(x) - 1), 0), (gamma(x + a)*z**x, -a)]
    from sympy_extras.core import Symbol
    ox = Symbol('x')
    for e, p in cases:
        got = residue(expr_from_sympy(e), ox, expr_from_sympy(sympy.sympify(p)))
        # (compared expanded: the residue of gamma(x)**2*z**x at -1 is grouped as (2 - 2*EulerGamma)/z since
        # the series of exp(c + w*log(z)) with a constant c of unknown finiteness expands it directly)
        assert sympy.expand(to_sympy(got)) == sympy.expand(sympy.residue(e, x, p)), (e, p)


def test_instantiated_parameters_are_evaluated() -> None:
    # the bug: the symbolic formulas were instantiated with the core's
    # xreplace, which does not evaluate, so that HyperRep_power2(a, z) at
    # a = nu/2 + 1/2 had the parameter nu/2 + 1/2 - 1/2 (not nu/2), no
    # origin was found and 2F1(nu/2 + 1/2, nu/2 + 1; nu + 1; -w) stayed
    # unexpanded (SymPy expands it)
    from sympy_extras.core import Rational, Symbol
    from sympy_extras.functions import hyper
    from sympy_extras.functions.special.hyper import Hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    nu, w = Symbol('nu', positive=True), Symbol('w', positive=True)
    found = FormulaCollection().lookup_origin(HyperFunction([nu / 2 + Rational(1, 2), nu / 2 + 1], [nu + 1]))
    assert found is not None
    assert set(found.func.ap) == {nu / 2, nu / 2 + Rational(1, 2)}
    e = hyper([nu / 2 + Rational(1, 2), nu / 2 + 1], [nu + 1], -w)
    expanded = hyperexpand(e)
    assert not expanded.has(Hyper)
    from sympy_extras._numeric_sympy import sympy_expr
    theirs = sympy.hyperexpand(sympy_expr(e))
    snu, sw = sympy.Symbol('nu', positive=True), sympy.Symbol('w', positive=True)
    ours = sympy_expr(expanded).subs(snu, R(1, 3)).subs(sw, R(1, 2))
    assert abs(complex(ours.evalf(30)) - complex(theirs.subs(snu, R(1, 3)).subs(sw, R(1, 2)).evalf(30))) < 1e-20


def test_the_parameters_of_an_instantiated_formula_are_evaluated() -> None:
    from sympy_extras._timeout import attempt
    from sympy_extras.core import Rational, Symbol
    from sympy_extras.functions import hyper
    from sympy_extras.functions.special.gamma_functions import LowerGamma
    from sympy_extras.simplify.hyperexpand import hyperexpand
    z = Symbol('z')
    # the formula of 1F1(a; a + 1; z) at a = 1/3 had the parameter 1/3 + 1
    # unevaluated (the core's xreplace does not evaluate), and devise_plan
    # shifted it towards 4/3 forever: hyperexpand did not return
    for a in (Rational(1, 3), Rational(4, 3)):
        found = attempt(lambda: hyperexpand(hyper((a,), (a + 1,), z)), 60, native=True)
        assert found is not None and found.has(LowerGamma), a


def test_build_hypergeometric_formula_over_a_fraction_field_matches_sympy() -> None:
    # issue #75: the polynomial of the formula has coefficients in ZZ(y, z)
    # (the parameters of cos(x**y)/x**y in meijerint): CoercionFailed before
    # the fraction fields of the typed Poly
    from sympy_extras.simplify.hyperexpand import build_hypergeometric_formula
    y = sympy.Symbol('y')
    cases: list[tuple[list[sympy.Expr], list[sympy.Expr]]] = [
        ([R(-1, 2) + 1/(2*y)], [R(1, 2), R(1, 2) + 1/(2*y)]), ([1/y, sympy.Integer(2)], [1 + 1/(y + 1)])]
    for ap, bq in cases:
        theirs = sympy_hyperexpand.build_hypergeometric_formula(sympy_hyperexpand.Hyper_Function(ap, bq))
        ours = build_hypergeometric_formula(HyperFunction([expr_from_sympy(a) for a in ap],
                                                          [expr_from_sympy(b) for b in bq]))
        mine = [to_sympy(e) for e in ours.M]
        ours_z = [s for e in mine for s in e.free_symbols if isinstance(s, sympy.Dummy) and s.name == 'z']
        want = [e.subs(theirs.z, ours_z[0]) if ours_z else e for e in theirs.M]
        assert all(sympy.cancel(u - v) == 0 for u, v in zip(mine, want)), (ap, bq)
        assert len(mine) == len(want) and [str(e) for e in theirs.B] == _strs(ours.B)


def test_2f2_with_the_exponential_integral_on_the_negative_axis() -> None:
    # the bug: hyperexpand(hyper((1, 1), (2, 2), a)) for a real or a
    # negative symbol a was (Ei(a) - log(a) - EulerGamma)/a, the formula of
    # the table taken on the negative axis, where Ei is real and log(a)
    # has I*pi: off by I*pi/a for a < 0 (SymPy 1.14 has the same). The
    # function is entire: (Ei(a) - log(Abs(a)) - EulerGamma)/a on the line
    import mpmath
    from sympy_extras.core import Integer as _Integer, Rational as _Rational, Symbol as _Symbol
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special.hyper import hyper as _hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand as _hyperexpand
    a = _Symbol('a', real=True)
    m = _Symbol('m', negative=True)
    q = _Symbol('q', positive=True)
    for symbol, values in ((a, (_Integer(-2), _Rational(-1, 3), _Rational(1, 2), _Integer(3))),
                           (m, (_Integer(-2), _Rational(-1, 3))), (q, (_Rational(1, 2), _Integer(3)))):
        closed = _hyperexpand(_hyper((1, 1), (2, 2), symbol))
        assert not closed.has(_hyper((1, 1), (2, 2), symbol))
        for value in values:
            found = numeric_value(closed.subs(symbol, value), 100)
            expected = mpmath.hyp2f2(1, 1, 2, 2, mpmath.mpf(value.p) / value.q)
            assert found is not None and abs(complex(found) - complex(expected)) < 1e-12, (symbol, value, found)


def test_values_at_one_with_infinite_logarithms() -> None:
    # 3F2(1/2, 1/2, 3, 1; 3/2, 3/2, 4; 1) had -3*log(2)/25 instead of -6*log(2)/25, as in SymPy 1.14: at z = 1 the
    # terms log(1 - z) and log(1 - sqrt(z)) were cancelled, whose difference tends to -log(2); the others were nan
    import mpmath
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special.hyper import Hyper, hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    half, one = Rational(1, 2), Integer(1)
    for ap, bq in (([half, half, 3*one, one], [3*half, 3*half, 4*one]), ([half, 3*one, one], [3*half, 4*one]),
                   ([one, 2*one, half/2], [4*one, 5*half/2]), ([one, 3*half, half/2], [7*half, 5*half/2])):
        found = hyperexpand(hyper(ap, bq, 1))
        assert not found.has(Hyper)
        with mpmath.workdps(30):
            value = numeric_value(found, 100)
            assert value is not None, found
            want = mpmath.hyper([mpmath.mpf(str(a.n(30))) for a in ap], [mpmath.mpf(str(b.n(30))) for b in bq], 1)
            assert abs(mpmath.mpc(value) - want) < 1e-20, found


def test_argument_which_is_not_a_symbol_is_expanded_on_its_principal_sheet() -> None:
    # hyper((1,), (a,), x**2) was x**(2 - 2*a)*(a - 1)*exp(x**2)*lowergamma(a - 1, x**2) (SymPy's too): the symbols of
    # the argument were polar, the power on the sheet 2*arg(x); -5.06... at x = -1, a = 1/2, where the series is 5.06...
    import mpmath
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special.hyper import hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    x, a = Symbol('x'), Symbol('a')
    expanded = hyperexpand(hyper([Integer(1)], [a], x**2))
    for xv, av in ((Integer(-1), Rational(1, 2)), (Rational(-3, 4), Rational(-2, 3)), (Integer(2), Rational(5, 2))):
        value = numeric_value(expanded.subs({x: xv, a: av}), 100)
        assert value is not None
        expected = mpmath.hyp1f1(1, mpmath.mpf(av.p)/av.q, (mpmath.mpf(xv.p)/xv.q)**2)
        assert abs(value - expected) < 1e-12, (xv, av)
    # the expansions which agree with the whole one keep their form
    assert str(hyperexpand(hyper([Rational(1, 2), Integer(1)], [Rational(3, 2)], -x**2))) == 'atan(x)/x'


def test_absolute_value_of_a_real_argument_is_on_the_principal_sheet() -> None:
    # hyper((), (8,), x**2) of a real x was 5040*besseli(7, 2*Abs(x))/x**7: sqrt(x**2) became Abs(x), the power
    # (x**2)**(-7/2) x**(-7), on the sheet of x; -1.627... at x = -2, where the series is 1.627...
    import mpmath
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special.hyper import hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    x, n = Symbol('x', real=True), Symbol('n', negative=True)
    for s in (x, n):
        for b in (Integer(8), Integer(5), Rational(7, 2)):
            expanded = hyperexpand(hyper([], [b], s**2))
            for sv in (Integer(-2), Rational(-19, 7)):
                value = numeric_value(expanded.subs(s, sv), 100)
                assert value is not None
                expected = mpmath.hyp0f1(mpmath.mpf(b.p)/b.q, (mpmath.mpf(sv.p)/sv.q)**2)
                assert abs(value - expected) < 1e-12*abs(expected), (s, b, sv)


def test_parameter_made_by_rational_with_denominator_one() -> None:
    # hyper([Rational(-3, 1), 1], [Rational(2, 1)], z) failed the assertion
    # of _int: Rational(-3, 1) was not an Integer instance
    from sympy_extras.core import Rational, Symbol, Integer
    from sympy_extras.functions.special.hyper import hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    z = Symbol('z')
    result = hyperexpand(hyper([Rational(-3, 1), Integer(1)], [Rational(2, 1)], z))
    # the terminating series 1 - 3*z/2 + z**2 - z**3/4
    for value in [Rational(1, 3), Integer(-2)]:
        got = result.subs(z, value)
        assert got == 1 - Rational(3, 2)*value + value**2 - value**3/4


def test_sympy_23494_decimal_parameters_keep_the_branch() -> None:
    # hyperexpand(-meijerg(((1.5,), (1,)), ((0, 0), ()), x**2*exp_polar(I*pi)))
    # was a hyper function of 1/x**2 continued outside the unit disc, of the
    # wrong sign at x = 1/2 (-3.197 - 11.137*I for 3.197 - 11.137*I): the
    # formula for 3/2 is not found for 1.5, and the Slater expansion with
    # hyper functions left keeps its condition, so the G-function stays
    from sympy_extras.core import Float, I, Integer, Rational, Symbol, pi
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import exp_polar, meijerg
    from sympy_extras.simplify.hyperexpand import hyperexpand
    x = Symbol('x')
    expanded = hyperexpand(-meijerg([Float(1.5)], [Integer(1)], [Integer(0), Integer(0)], [],
                                    x**2*exp_polar(I*pi)))
    # (the value of the G-function, mpmath's at x**2*exp_polar(I*pi))
    value = numeric_value(expanded.subs(x, Rational(1, 2)), 60)
    assert value is not None
    assert abs(value - complex(3.19702813586035, -11.1366559936634)) < 1e-10


def test_hyperexpand_series_with_a_pole() -> None:
    # sympy/sympy#30708: a lower parameter -m which no upper parameter -n, n <= m, gets ahead of divides a
    # coefficient by zero: the series is undefined (DLMF 16.2.ii), 1 at z = 0; SymPy's (and our) expansion was oo.
    # With n = m the series ends at z**m (SymPy's convention), and its numerical value agrees
    from sympy_extras.core import Rational, Symbol
    from sympy_extras.core.evalf import evalf
    from sympy_extras.functions import hyper
    from sympy_extras.functions.special.hyper import Hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    z = Symbol('z')
    for ap, bq in (([-2], [-1]), ([1], [-1]), ([-3], [-1]), ([-2, 1], [-1, 3])):
        assert isinstance(hyperexpand(hyper(ap, bq, z)), Hyper), (ap, bq)
    assert hyperexpand(hyper([-1], [-1], z)) == 1 + z
    assert hyperexpand(hyper([-1], [-2], z)) == 1 + z/2
    assert hyperexpand(hyper([-2], [-2], z)) == 1 + z + z**2/2
    assert evalf(hyper([-1], [-1], Rational(1, 2))) == evalf(Rational(3, 2))


def test_no_plan_leaves_the_function_unexpanded() -> None:
    # the planner raised ValueError('Non-suitable parameters.') out of
    # hyperexpand (SymPy 1.14 too) for this function, whose lower parameter d
    # is known to be 0 (the summation code built it); it now stays as it is
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.functions import hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    d = Symbol('d', zero=True)
    h = hyper([Integer(1), d + 1, d + 1], [d, d + 2, d + 2], Integer(1))
    assert hyperexpand(h) == h
