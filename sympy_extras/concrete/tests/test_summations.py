"""summation (Sum.doit) against SymPy (the oracle)."""
from __future__ import annotations

import sympy
from sympy import KroneckerDelta, Piecewise, Rational as R, binomial, exp, factorial, oo, sin

from sympy_extras.concrete.summations import summation
from sympy_extras.interop import to_sympy
from sympy_extras.interop import expr_from_sympy, from_sympy
from sympy_extras.core.symbol import Symbol
from sympy_extras.core.expr import Expr

i = sympy.Symbol('i', integer=True)
k = sympy.Symbol('k', integer=True)
n = sympy.Symbol('n', integer=True)
m = sympy.Symbol('m', integer=True, positive=True)
x, y = sympy.symbols('x y')
j = sympy.Symbol('j')

CASES = [(i**2, (i, 1, n)), (i**3, (i, 0, n)), (x**i, (i, 0, n)), (2**i, (i, 1, n)), (1/(i*(i + 1)), (i, 1, n)),
         (i, (i, 1, 4)), (1/i**2, (i, 1, oo)), (1/i, (i, 1, n)), (1/i**3, (i, 1, n)), (binomial(n, i), (i, 0, n)),
         (i*binomial(n, i), (i, 0, n)), (x**i/factorial(i), (i, 0, oo)), (i*x**i, (i, 0, n)), (1/(i**2 - 1), (i, 2, n)),
         (sin(i), (i, 0, 3)), (i**2 + 3*i + 1, (i, 0, m)), (y, (i, 1, n)), (i*j, (i, 1, n)),
         (Piecewise((i, i < 5), (0, True)), (i, 0, 10)), (KroneckerDelta(i, k), (i, 0, n)),
         (1/((i + 1)*(i + 2)), (i, 0, oo)), (R(1, 2)**i, (i, 0, oo)), (factorial(i), (i, 0, n)), (i**4, (i, 1, n)),
         (1/i**2, (i, 1, n)), ((-1)**i/i, (i, 1, oo)), (exp(i), (i, 0, n)), (i/(i + 1), (i, 0, 5)), (x, (i, n, n)),
         (i, (i, 5, 3)), (i, (i, 1, 0)), (i**2, (i, -n, n)), (1/(2*i + 1), (i, 0, n)), (j**i, (i, 1, n)),
         (i*(i - 1)*binomial(n, i), (i, 0, n)), (binomial(m, i)*binomial(m, m - i), (i, 0, m)), (i**R(1, 2), (i, 1, n)),
         (1/i**(x + 1), (i, 1, oo)), (1/(i + 1)**2, (i, 0, oo))]


def same(ours: object, theirs: object) -> bool:
    """The same result as SymPy's, or one which differs by the form of a condition on the integer
    ``n`` only: the convergence statement of a hypergeometric series with an integer parameter is by
    the cases of its radius here (sympy/sympy#31275, V104 and V105: a series which ends converges
    everywhere, one which divides by zero nowhere) and simplified (``n > -1`` for SymPy's
    ``(n > 0) | ((n <= 0) & (n > -1))``); the values at the integers are compared then. Where the
    series of the tail divides by zero (``n <= -2`` in ``hyper((1,), (n + 2,), x)``) the sum is left
    alone here: SymPy's formula for ``Sum(x**i/factorial(i), (i, 0, n))`` is ``exp(x)`` at
    ``n = -2``, where the sum is ``-x**(-1)/factorial(-1) = 0``. The numbers are compared where SymPy
    leaves the sum alone (``Sum(1/(2*i + 1), (i, 0, n))``, which has polygamma functions here), and
    at the integers where only SymPy's condition leaves a sum (``n = 1`` for ``i**2*binomial(n, i)``,
    whose tail vanishes for every ``n >= 0``). Below the first undefined term of a reversed range
    the sum stays here (known bugs, batch 29): at ``n = -1`` and ``n = 0`` its terms (``-1/0`` for
    ``1/(i*(i + 1))`` from 1) are compared with SymPy's closed form there, ``zoo``."""
    if str(ours) == str(theirs):
        return True
    if isinstance(ours, sympy.Expr) and isinstance(theirs, sympy.Expr) and not ours.has(sympy.Sum) \
            and not theirs.has(sympy.Sum) and ours.free_symbols == theirs.free_symbols == {m}:
        # (the closed forms of the hypergeometric method are written with factorials and binomials here
        # (concrete.presentation, summation round SD): binomial(2*m, m) for SymPy's gamma(2*m + 1)/gamma(m + 1)**2;
        # the values at the positive integers m are compared)
        return all(ours.subs(m, value) == theirs.subs(m, value) for value in range(1, 8))
    if isinstance(theirs, sympy.Sum) and [s.name for s in theirs.free_symbols] == ['n']:
        [size] = theirs.free_symbols
        return all(abs(sympy.N(sympy.sympify(ours).subs(size, value) - theirs.subs(size, value).doit(), 30)) < 1e-25
                   for value in range(-3, 7))
    for value in range(-3, 4):
        mine, other = sympy.sympify(ours).subs(n, value), sympy.sympify(theirs).subs(n, value)
        if other.has(sympy.Sum) and not mine.has(sympy.Sum):
            other = other.doit()
        if mine.has(sympy.Sum) and other.has(sympy.Sum):
            # (one sum here for the sums of the terms there)
            mine, other = mine.doit(), other.doit()
        elif mine.has(sympy.Sum) and value > -2:
            mine = mine.doit()
        if str(mine) != str(other) and not (value <= -2 and mine.has(sympy.Sum) and not other.has(sympy.Sum)):
            return False
    return True


def test_summation_matches_sympy() -> None:
    for f, lim in CASES:
        v, a, b = lim
        var = from_sympy(v)
        assert isinstance(var, Symbol)
        ours = summation(expr_from_sympy(f), (var, expr_from_sympy(sympy.sympify(a)), expr_from_sympy(sympy.sympify(b))))
        if f.has(sympy.KroneckerDelta) and sympy.sympify(b).free_symbols:
            # SymPy drops the reversed range of a delta sum (sympy/sympy#31252):
            # compared with its sums over numeric ranges
            pairs = [(nv, kv) for nv in range(-3, 4) for kv in range(-3, 4)]
            for nv, kv in pairs:
                values: dict[sympy.Basic | complex, sympy.Basic | complex] = {n: nv, k: kv}
                expected = sympy.summation(f.subs(values), (v, a, sympy.sympify(b).subs(values)))
                assert to_sympy(ours).subs(values) == expected, (f, lim, values)
            continue
        assert same(to_sympy(ours, evaluate=False), sympy.summation(f, lim)), (f, lim)


def test_sum_doit_matches_sympy() -> None:
    for f, lim in CASES[:12]:
        s = sympy.Sum(f, lim)
        assert same(to_sympy(expr_from_sympy(s).doit(), evaluate=False), s.doit()), s


def test_hypergeometric_sums_match_sympy() -> None:
    # eval_sum_hyper: the sum as an expanded hypergeometric function on its
    # condition of convergence
    from sympy import rf
    from sympy.concrete.summations import eval_sum_hyper as sympy_eval_sum_hyper
    from sympy_extras.concrete.summations import eval_sum_hyper
    from sympy_extras.core import Eq
    from sympy_extras.functions.elementary.piecewise import Piecewise as NativePiecewise, piecewise
    a = sympy.Symbol('a')
    cases = [(x**i/factorial(i), (i, 0, oo)), (R(1, 2)**i, (i, 0, oo)), ((-1)**i/(2*i + 1), (i, 0, oo)),
             (x**i*i, (i, 0, oo)), (x**(2*i)/factorial(2*i), (i, 0, oo)), (rf(a, i)*x**i/factorial(i), (i, 0, oo)),
             (binomial(n, i)**2, (i, 0, n)), (1/factorial(i), (i, 1, oo)), (x**i/factorial(i), (i, 2, oo)),
             (x**i/(i + 1), (i, 0, oo)), (binomial(2*i, i)*x**i, (i, 0, oo)), (2**i/factorial(i), (i, -oo, 0)),
             (x**i/factorial(i), (i, 0, n)), (1/2**i, (i, 3, oo)), (x**i, (i, -oo, oo)), (1/factorial(i)**2, (i, 0, oo))]
    for f, (v, lo, hi) in cases:
        var = from_sympy(v)
        assert isinstance(var, Symbol)
        limits = (var, expr_from_sympy(sympy.sympify(lo)), expr_from_sympy(sympy.sympify(hi)))
        ours = eval_sum_hyper(expr_from_sympy(f), limits)
        theirs = sympy_eval_sum_hyper(f, (v, lo, hi))
        assert (ours is None) == (theirs is None), f
        if f == x**i/factorial(i) and hi == n:
            # SymPy's closed form is exp(x) at n = -1, where the sum is empty: ours has the case (0, Eq(n, -1))
            # before it (test_exponential_partial_sum_where_it_is_empty)
            assert ours is not None and same(to_sympy(ours.args[1].args[0], evaluate=False), theirs), f
            continue
        if ours is not None:
            assert same(to_sympy(ours, evaluate=False), theirs), f
        total = summation(expr_from_sympy(f), limits)
        if isinstance(total, NativePiecewise) and total.args[0].cond == Eq(expr_from_sympy(x), 0):
            # SymPy's is nan at x = 0: ours has the case of the sum there before it
            assert total.args[0].expr == (1 if lo == 0 else 0), f
            total = piecewise(*[(pair.expr, pair.cond) for pair in total.args[1:]])
        assert same(to_sympy(total, evaluate=False), sympy.summation(f, (v, lo, hi))), f


def test_convergence_statement_matches_sympy() -> None:
    from sympy_extras.functions.special.hyper import Hyper
    a, z = sympy.symbols('a z')
    for h in [sympy.hyper([1, 1], [2], z), sympy.hyper([a], [], z), sympy.hyper([a, 1], [3], z), sympy.hyper([], [1], z),
              sympy.hyper([1, 2, 3], [], z), sympy.hyper([1, 2], [3], 2*z), sympy.hyper([-n, -n, 1], [1, 1], 1)]:
        ours = expr_from_sympy(h)
        if not isinstance(ours, Hyper):
            continue
        c = ours.convergence_statement
        assert same(c if isinstance(c, bool) else to_sympy(c, evaluate=False), h.convergence_statement), h
    # the cases of an integer parameter, simplified
    native_n = from_sympy(n)
    assert isinstance(native_n, Symbol)
    square = Hyper([-native_n, -native_n], [1], 1)
    assert str(square.convergence_statement) == 'n > -1/2'
    assert Hyper([-1, 1, 2], [-4], expr_from_sympy(z)).convergence_statement is True


def test_residue_sums_match_sympy() -> None:
    # eval_sum_residue; the Catalan sum is left out (the hypergeometric step
    # before it has a known difference in hyperexpand)
    from sympy.concrete.summations import eval_sum_residue as sympy_eval_sum_residue
    from sympy_extras.concrete.summations import eval_sum_residue
    cases = [(1/(i**2 + 1), (i, 0, oo)), (1/(i**2 + 1), (i, -oo, oo)), ((-1)**i/(i**2 + 1), (i, -oo, oo)),
             (1/(i**2 + 4), (i, 1, oo)), (1/(i**4 + 1), (i, -oo, oo)), (1/((i + 1)**2 + 1), (i, 0, oo)),
             (1/(i**2 - R(1, 4)), (i, 1, oo)), (1/(i**2 + i + 1), (i, -oo, oo)), (1/(i**2 + 1)**2, (i, -oo, oo)),
             (1/(4*i**2 + 1), (i, 0, oo)), (i**2/(i**4 + 4), (i, 1, oo)), (1/(i**3 + 2), (i, 1, oo)),
             (1/(i**2 + 2), (i, 3, oo)), (1/((i - 2)**2 + 1), (i, 5, oo)), ((-1)**i/(i**2 + 1), (i, 2, oo))]
    for f, (v, lo, hi) in cases:
        var = from_sympy(v)
        assert isinstance(var, Symbol)
        limits = (var, expr_from_sympy(sympy.sympify(lo)), expr_from_sympy(sympy.sympify(hi)))
        ours = eval_sum_residue(expr_from_sympy(f), limits)
        theirs = sympy_eval_sum_residue(f, (v, sympy.sympify(lo), sympy.sympify(hi)))
        assert (None if ours is None else str(to_sympy(ours, evaluate=False))) == (None if theirs is None else str(theirs))
        whole = sympy.summation(f, (v, lo, hi))
        summed = to_sympy(summation(expr_from_sympy(f), limits), evaluate=False)
        if whole.has(sympy.I):
            # (summation round, task SA: SymPy's residues at the complex poles keep I, as
            # tan(sqrt(2)*pi*(1 - I)/2) for 1/(i**4 + 1); summation writes them in real functions, the
            # same number)
            assert not summed.has(sympy.I) and abs(sympy.N(summed - whole, 30)) < 1e-25, (f, summed)
        elif isinstance(whole, sympy.Sum) and not summed.has(sympy.Sum):
            # (summation round, task SA: SymPy leaves 1/(i**3 + 2) unevaluated; summation gives the
            # polygamma functions at its three poles)
            assert summed.has(sympy.polygamma) and abs(complex(sympy.N(summed - whole.evalf(30), 30))) < 1e-20, (f, summed)
        else:
            assert str(summed) == str(whole)


def test_residue_sums_at_crootof_poles() -> None:
    # the poles which are CRootOf are taken natively by the residue of a
    # pole at an algebraic point (they went to SymPy's eval_sum_residue,
    # which returns None here: the is_integer of its real CRootOf is None)
    import mpmath
    import pathlib
    from sympy_extras.concrete.summations import eval_sum_residue
    import sympy_extras.concrete as concrete
    i = sympy.Symbol('i')
    f = 1/(i**3 + i + 1)
    var = from_sympy(i)
    assert isinstance(var, Symbol)
    limits = (var, expr_from_sympy(-oo), expr_from_sympy(oo))
    ours = eval_sum_residue(expr_from_sympy(f), limits)
    assert ours is not None and ours.has(expr_from_sympy(sympy.CRootOf(i**3 + i + 1, 0)))
    with mpmath.workdps(30):
        # the tail beyond |k| = N is about 1/N**2: odd terms cancel
        partial = sum(mpmath.mpf(1)/(k**3 + k + 1) for k in range(-20000, 20001))
    assert abs(complex(ours.evalf(25)) - complex(partial)) < 1e-8
    # the poles of a double factor and the alternating sums
    f2 = 1/(i**3 + i + 1)**2
    ours2 = eval_sum_residue(expr_from_sympy(f2), limits)
    assert ours2 is not None
    with mpmath.workdps(30):
        partial2 = sum(mpmath.mpf(1)/(k**3 + k + 1)**2 for k in range(-2000, 2001))
    assert abs(complex(ours2.evalf(25)) - complex(partial2)) < 1e-12
    # SymPy's sum of 1/(i**4 + i + 1) over the integers is 0 (its series at a
    # CRootOf): the sum is positive, about 2.4920
    f3 = 1/(i**4 + i + 1)
    ours3 = eval_sum_residue(expr_from_sympy(f3), limits)
    assert ours3 is not None
    with mpmath.workdps(30):
        partial3 = sum(mpmath.mpf(1)/(k**4 + k + 1) for k in range(-2000, 2001))
    assert abs(complex(ours3.evalf(25)) - complex(partial3)) < 1e-9
    for path in pathlib.Path(concrete.__file__).parent.glob('*.py'):
        source = path.read_text()
        assert 'getattr(' not in source and 'import_module(' not in source, path


def test_residue_sums_over_ex() -> None:
    # coefficients our Poly does not take: the closed forms of ex_roots
    # (SymPy raises NotImplementedError: sorted roots not supported over EX)
    from sympy_extras.concrete.summations import eval_sum_residue
    i = sympy.Symbol('i', integer=True)
    var = from_sympy(i)
    assert isinstance(var, Symbol)
    for f, exact in ((1/(i**2 + sympy.pi), sympy.sqrt(sympy.pi)*sympy.coth(sympy.pi**R(3, 2))),
                     (1/(i**2 + sympy.sqrt(2)), sympy.pi/2**R(1, 4)*sympy.coth(sympy.pi*2**R(1, 4)))):
        ours = eval_sum_residue(expr_from_sympy(f), (var, expr_from_sympy(-oo), expr_from_sympy(oo)))
        assert ours is not None
        assert abs(sympy.N(to_sympy(ours) - exact, 30)) < 1e-25


def test_geometric_sum_with_ratio_one() -> None:
    # the bug: the sum of (-1)**(2*k) was nan, the geometric formula
    # (q**a - q**(b + 1))/(1 - q) at q = (-1)**2 = 1: the case Eq(q, 1) was
    # the unevaluated Eq(1, 1), which Piecewise drops as SymPy does for
    # Eq(1, 1, evaluate=False), where SymPy's Eq evaluates to True
    kk, nn = Symbol('k'), Symbol('n')
    from sympy_extras.core.numbers import Integer
    term = Integer(-1)**(2*kk)
    assert summation(term, (kk, 0, nn)) == nn + 1
    assert str(to_sympy(summation(term, (kk, 0, nn)))) == str(sympy.summation((-1)**(2*k), (k, 0, n)))


def test_gosper_certificate_poles_get_cases() -> None:
    # the bug (issue #75): Sum((-1)**j*(k - 2*j)**3*binomial(k, j), (j, 0, k))
    # was 0 for every k, but it is 2 at k = 1 and 48 at k = 3: the Gosper
    # certificates of the terms of the expanded summand (-j/k for
    # (-1)**j*binomial(k, j)) have poles at small k, where the telescoped
    # value does not hold (SymPy's Sum.doit gives 0 too)
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.add import add
    from sympy_extras.core.numbers import Integer
    from sympy_extras.functions.combinatorial.factorials import binomial as nbinomial
    jj = Symbol('j', integer=True, nonnegative=True)
    for positive in (False, True):
        kk = Symbol('k', integer=True, positive=True) if positive else Symbol('k', integer=True, nonnegative=True)
        for sign in (1, -1):
            for base in (kk - 2*jj, jj):
                for power in range(5):
                    term = Integer(sign)**jj * base**power * nbinomial(kk, jj)
                    value = Sum(term, (jj, 0, kk)).doit()
                    for kv in range(int(positive), 13):
                        direct = add(*[term.subs(kk, kv).subs(jj, jv) for jv in range(kv + 1)])
                        assert (value.subs(kk, Integer(kv)).doit() - direct).expand() == 0, (term, kv, value)
    kk = Symbol('k', integer=True, nonnegative=True)
    value = Sum((-1)**jj*(kk - 2*jj)**3*nbinomial(kk, jj), (jj, 0, kk)).doit()
    assert str(value) == 'Piecewise((2, Eq(k, 1)), (48, Eq(k, 3)), (0, True))'


def test_reversed_infinite_sums_follow_karr_convention() -> None:
    # sympy/sympy#31275, V46: a sum over (x, a, b) with a > b is minus the
    # sum over (x, b + 1, a - 1); SymPy forgets the sign when a is oo
    # (Sum(1/(x**2 + 1), (x, oo, 0)).doit() is positive there)
    import mpmath
    from sympy_extras.core import Integer, Rational as Rat, oo as inf, pi
    from sympy_extras.functions import exp as exp_, factorial as factorial_, log, tanh, zeta
    from sympy_extras.functions.elementary.piecewise import Piecewise as NativePiecewise
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.concrete.summations import eval_sum_residue
    t, c, s = Symbol('t'), Symbol('c'), Symbol('s')
    assert summation(1/(t**2 + 1), (t, inf, Integer(0))) == Rat(1, 2) - pi/(2*tanh(pi))
    assert Sum(1/(t**2 + 1), (t, inf, Integer(0))).doit() == Rat(1, 2) - pi/(2*tanh(pi))
    forward = mpmath.nsum(lambda v: 1/(v**2 + 1), [1, mpmath.inf])
    assert abs(complex((Rat(1, 2) - pi/(2*tanh(pi))).evalf()) + complex(forward)) < 1e-12
    assert (summation(c**t/factorial_(t), (t, inf, Integer(0))) - (1 - exp_(c))).expand() == 0
    assert summation(Integer(-1)**t/t, (t, inf, Integer(0))) == log(2)
    assert summation(Rat(1, 2)**t, (t, inf, Integer(-1))) == -2
    assert summation(1/t, (t, inf, Integer(0))) == -inf
    assert summation(Integer(-1)**t/(2*t + 1), (t, inf, Integer(-1))) == -pi/4
    # line 151 of SymPy's test, which pins sin(c): minus the sine series
    from sympy_extras.functions import sin as sin_
    sine_terms = Integer(-1)**t*c**(2*t + 1)/factorial_(2*t + 1)
    assert summation(sine_terms, (t, inf, Integer(-1))) == -sin_(c)
    assert Sum(sine_terms, (t, inf, Integer(-1))).doit() == -sin_(c)
    reversed_zeta = summation(1/t**s, (t, inf, Integer(0)))
    assert isinstance(reversed_zeta, NativePiecewise) and reversed_zeta.args[0].expr == -zeta(s)
    assert eval_sum_residue(1/(t**2 + 1), (t, inf, Integer(-1))) == -Rat(1, 2) - pi/(2*tanh(pi))
    # the finite sums, right before: -(2 + 3 + 4)
    assert summation(t, (t, Integer(5), Integer(1))) == -9
    assert summation(t, (t, Integer(5), Integer(4))) == 0


def test_exponential_partial_sum_where_it_is_empty() -> None:
    # Sum(x**i/factorial(i), (i, 0, n)).doit() was exp(x) at n = -1 (SymPy's too): the closed form of the series
    # from n + 1 on, hyper((1,), (n + 2,), x) expanded for a generic parameter, (n + 1)*x**(-n - 1)*exp(x)*
    # lowergamma(n + 1, x), is 0 there, not exp(x). The sum from 0 to -1 is empty (Karr's convention, which the
    # sums with numbers as bounds follow): the value 0 is a case
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Eq, Rational
    from sympy_extras.functions import factorial
    from sympy_extras.functions.elementary.piecewise import Piecewise
    x = Symbol('x')
    n, i = Symbol('n', integer=True), Symbol('i', integer=True)
    for term in (x**i/factorial(i), 1/factorial(i), x**i/factorial(i + 1), 2**i/factorial(i)):
        closed = Sum(term, (i, 0, n)).doit()
        assert isinstance(closed, Piecewise), term
        for top in (-3, -2, -1, 0, 1, 2, 4):
            direct = Sum(term, (i, 0, top)).doit()
            difference = (closed.subs(n, top).doit() - direct).subs(x, Rational(7, 10))
            assert abs(complex(difference.evalf(30))) < 1e-20, (term, top)
    assert Sum(x**i/factorial(i), (i, 0, -1)).doit() == 0 and Sum(x**i/factorial(i + 1), (i, 0, -2)).doit() == -1/x
    assert Sum(x**i/factorial(i), (i, 0, n)).doit().subs(n, -1) == 0
    # (the sum from 0 to -2 is -1/x, undefined at x = 0; it is a case, where the closed form has 0 times the pole
    # lowergamma(0, x), or the last one after the cases at x = 0)
    at_end = Sum(x**i/factorial(i + 1), (i, 0, n)).doit().subs(n, -2)
    assert (at_end.args[-1].expr if isinstance(at_end, Piecewise) else at_end) == -1/x
    assert at_end.subs(x, 3) == -Rational(1, 3)
    # no case where the upper bound cannot be below the lower one, nor where the closed form is right
    m = Symbol('m', integer=True, nonnegative=True)
    assert not Sum(x**i/factorial(i), (i, 0, m)).doit().has(Eq(m, -1))
    assert Sum(x**i/factorial(i), (i, 0, m)).doit().subs(m, 2).subs(x, 3).doit().expand() == Rational(17, 2)


def test_a_term_which_is_zero_over_zero_makes_the_sum_undefined() -> None:
    # Sum((-1)**k*k*binomial(n, k)/(k + z), (k, 0, n)).doit() was -1 at z = 0 for n >= 1 (the limit z -> 0), where
    # the first term is 0/0: the closed form had no case there because the term at k = 0 was computed with the
    # index substituted first, 0*binomial(n, 0)/z = 0
    from fractions import Fraction
    from math import comb
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.numbers import ComplexInfinity, NaN
    from sympy_extras.functions import binomial as binomial_
    kk, nn, z = Symbol('k', integer=True, nonnegative=True), Symbol('n', integer=True, nonnegative=True), Symbol('z')
    closed = Sum((-1)**kk*kk*binomial_(nn, kk)/(kk + z), (kk, 0, nn)).doit()
    for top in range(4):
        at = closed.subs(z, 0).subs(nn, Integer(top))
        assert at.has(Sum, NaN, ComplexInfinity), (top, at)
    for value in (Fraction(1, 3), Fraction(2), Fraction(-5, 2)):
        for top in range(6):
            direct = sum(Fraction((-1)**j*j*comb(top, j))/(j + value) for j in range(top + 1))
            at = closed.subs(z, Rational(value.numerator, value.denominator)).subs(nn, Integer(top))
            assert at == Rational(direct.numerator, direct.denominator), (value, top, at)


def test_alternating_binomial_sum_at_a_negative_integer_top() -> None:
    # the sum of (-1)**k*binomial(z, k) from 0 to n, (-1)**n*(z - n)*binomial(z, n)/z, was zoo*(-1)**n*(-n - 4) at
    # z = -4 for a plain n: binomial(-4, n) was zoo for a symbol n
    from fractions import Fraction
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.numbers import zoo
    from sympy_extras.functions import binomial as binomial_
    kk, nn, z = Symbol('k', integer=True, nonnegative=True), Symbol('n'), Symbol('z')
    closed = Sum((-1)**kk*binomial_(z, kk), (kk, 0, nn)).doit()
    for top in (-4, -1, -6):
        at = closed.subs(z, Integer(top))
        assert not at.has(zoo)
        for last in range(6):
            terms = [Fraction(1)]
            for t in range(last):
                terms.append(terms[-1]*(top - t)/(t + 1))
            direct = sum((-1)**j*v for j, v in enumerate(terms))
            assert at.subs(nn, Integer(last)) == Rational(direct.numerator, direct.denominator), (top, last)


def test_divergent_partial_fractions_with_symbolic_coefficients_are_not_added() -> None:
    # the bug: the sum of (a + n)/((n + 1)**2*(n + 5/2)) from 1, convergent, was summed as its partial fractions
    # A/(n + 1) + B/(n + 1)**2 - A/(n + 5/2) one by one, and the infinities with the coefficients in a did not
    # cancel: oo*(10/9 - 4*a/9) + (-1 + pi**2/6)*(2*a/3 - 2/3) + oo*(8*a/9 - 20/9) (SymPy has the same)
    import mpmath
    from sympy_extras.core import Rational
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.numbers import ComplexInfinity, Infinity, NegativeInfinity
    from sympy_extras.core.numbers import oo as oo_
    n, a = Symbol('n', integer=True), Symbol('a', positive=True)
    found = summation((a + n)/((n + 1)**2*(n + Rational(5, 2))), (n, 1, oo_))
    assert not found.has(Infinity, NegativeInfinity, ComplexInfinity)
    for value in (Rational(1, 2), Rational(2), Rational(7)):
        reference = mpmath.nsum(lambda k: (mpmath.mpf(value.p)/value.q + k)/((k + 1)**2*(k + mpmath.mpf(5)/2)),
                                [1, mpmath.inf])
        got = numeric_value(found.subs(a, value), 100)
        assert got is not None and abs(got - reference) < 1e-12, value
    # a divergent one is no sum of infinities with coefficients either (oo*(2 - a) + oo*(a - 1) before)
    divergent = summation((a + n)/((n + 1)*(n + 2)), (n, 1, oo_))
    assert not (divergent.has(Infinity) and divergent.free_symbols)


def test_geometric_sum_of_negative_powers_at_a_zero_base() -> None:
    # the bug: the sum of a**(-k) from 0 to n, (1 - a**(-n - 1))/(1 - 1/a), was 0 at a = 0, n = 0 (the parameter
    # substituted first), where the sum is its one term 0**0 = 1; the same for c/a**k from 0 to n - 1 at n = 1
    from sympy_extras.core import Integer
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    for term, high, last, value in ((a**(-kk), nn, 0, 1), (-3/a**kk, nn - 1, 1, -3), ((a + 2)/a**kk, nn, 0, 2)):
        closed = summation(term, (kk, Integer(0), high))
        assert closed.subs({a: Integer(0), nn: Integer(last)}) == value
        assert closed.subs(a, Integer(0)).subs(nn, Integer(last)) == value
        assert closed.subs(nn, Integer(last)).subs(a, Integer(0)) == value


def test_closed_forms_with_zoo_are_left_unevaluated() -> None:
    # the bug: the sum of 1/(k*(k - 1)) from 1 to n was zoo - 1/n, also at n = 0 (the empty sum, 0); that of
    # (2*a)**k*(2 - 3*k) from -1 to n had the branch -2*0**(n + 1) - 3*Sum(...) + zoo at a = 0, zoo also at the
    # empty sum n = -2
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.numbers import ComplexInfinity, NaN
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    for term, low in ((1/(kk*(kk - 1)), 1), (1/((kk + 1)*(kk + 3)), -1)):
        closed = summation(term, (kk, Integer(low), nn))
        assert not closed.has(ComplexInfinity, NaN)
        assert closed.subs(nn, Integer(low - 1)).doit() == 0
        assert closed.subs(nn, Integer(low + 3)).has(Sum)
    closed = summation((2*a)**kk*(2 - 3*kk), (kk, Integer(-1), nn))
    assert not closed.has(ComplexInfinity, NaN)
    assert closed.subs({a: Integer(0), nn: Integer(-2)}).doit() == 0
    assert closed.subs({a: Integer(1), nn: Integer(2)}) == Rational(-27, 2)


def test_hypergeometric_sum_with_a_binomial_below_the_range() -> None:
    # the bug: the sum of binomial(n, k)**2/2**k from 0 to n - 1 was hyper((-n, -n), (1,), 1/2) - binomial(n,
    # n)**2/2**n for every integer n but -1, -2 (the series of the tail from n, by the ratio of its terms, skips
    # the pole of that ratio at k = -1): 104 at n = -3, where the sum is 0 (Karr's convention: minus the terms
    # from -3 to -1, which are 0); k**2*binomial(n, k)/2**k gave 8/81 there
    from fractions import Fraction
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import binomial as binomial_
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    for term in (binomial_(nn, kk)**2/2**kk, kk**2*binomial_(nn, kk)/2**kk, a**kk*(a + kk)*binomial_(nn, kk)):
        closed = summation(term, (kk, Integer(0), nn - 1))
        for last in range(-5, 5):
            at = closed.subs({nn: Integer(last), a: Rational(-1, 2)})
            if at.has(Sum):
                continue
            direct = Fraction(0)
            low, high, sign = (0, last - 1, 1) if last >= 0 else (last, -1, -1)
            for index in range(low, high + 1):
                value = term.subs({nn: Integer(last), a: Rational(-1, 2)}).subs(kk, Integer(index))
                assert isinstance(value, Rational)
                direct += Fraction(int(value.p), int(value.q))
            got = numeric_value(at, 60)
            assert got is not None and abs(got - sign*direct) < 1e-12, (term, last, at)


def test_gosper_sum_at_the_empty_range() -> None:
    # the bug: the sum of (-1)**k*binomial(n, k)/(k + 2) from 0 to n - 1, telescoped by its Gosper certificate
    # (with a pole at k = -1), was -((-1)**n*n*binomial(n, n - 1) + (-1)**n*binomial(n, n - 1) - n)/(n*(n + 1)*(n
    # + 2)), nan at n = 0, the empty sum; that of (-1)**k*binomial(n, k)/(k + 1) from 1 to n - 1 was nan at n = 0,
    # where it is -1 by Karr's convention
    from sympy_extras.core import Integer, Rational
    from sympy_extras.functions import binomial as binomial_
    kk, nn = Symbol('k', integer=True), Symbol('n', integer=True)
    closed = summation((-1)**kk*binomial_(nn, kk)/(kk + 2), (kk, Integer(0), nn - 1))
    assert closed.subs(nn, Integer(0)) == 0
    assert closed.subs(nn, Integer(2)) == Rational(1, 2) - Rational(2, 3)
    closed = summation((-1)**kk*binomial_(nn, kk)/(kk + 1), (kk, Integer(1), nn - 1))
    assert closed.subs(nn, Integer(0)) == -1
    assert closed.subs(nn, Integer(3)) == -Rational(3, 2) + 1


def test_hypergeometric_series_which_ends_at_a_zero_of_the_term() -> None:
    # the bug: the series of (k - 10)/((k - 1)*k*(k + 2)) from 2 by the ratio of its terms ends at the zero k = 10,
    # and the sum to oo was -76/55 (the terms from 2 to 9) instead of -4/3; that of (k/2 - 5)/((k - 1)*k*(k + 2))
    # was -38/55 instead of -2/3, and (k - 3)*x**k/factorial(k) from 0 lost the terms from k = 4 on
    import mpmath
    from sympy_extras.core import Integer, Rational, oo as oo_
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import factorial as factorial_
    kk, x = Symbol('k', integer=True), Symbol('x')
    assert summation((kk - 10)/((kk - 1)*kk*(kk + 2)), (kk, Integer(2), oo_)) == Rational(-4, 3)
    assert summation((kk/2 - 5)/((kk - 1)*kk*(kk + 2)), (kk, Integer(2), oo_)) == Rational(-2, 3)
    found = summation((kk - 3)*x**kk/factorial_(kk), (kk, Integer(0), oo_))
    for value in (Rational(1, 2), Integer(2), Integer(-3)):
        got = numeric_value(found.subs(x, value), 60)
        reference = (mpmath.mpf(value.p)/value.q - 3)*mpmath.exp(mpmath.mpf(value.p)/value.q)
        assert got is not None and abs(got - reference) < 1e-12, (value, found)


def test_infinite_sum_with_a_quotient_of_gamma_functions_at_their_poles() -> None:
    # the bug: the sum of binomial(a, k)/2**k from 2 to oo had the factor gamma(a + 1)/gamma(a - 1), undefined at
    # every negative integer a, where the series converges (43/54 at a = -3)
    import mpmath
    from sympy_extras.core import Integer, oo as oo_
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import binomial as binomial_
    kk, a = Symbol('k', integer=True), Symbol('a')
    found = summation(binomial_(a, kk)/2**kk, (kk, Integer(2), oo_))
    for value in (-1, -2, -3, 3):
        got = numeric_value(found.subs(a, Integer(value)), 60)
        reference = mpmath.nsum(lambda j: mpmath.binomial(value, j)/2**j, [2, mpmath.inf])
        assert got is not None and abs(got - reference) < 1e-12, (value, found)


def test_hypergeometric_series_with_a_zero_of_the_term_at_a_parameter_value() -> None:
    # the bug: the sum of (k*(a - 2) + 5/4)/((a + k)*(k + 2)*(a + k + 1)) from 0 to oo, a hypergeometric series by
    # the ratio of the terms, was 10/21 at a = 3/4, where the term is 0 at k = 1 and the series ends there, instead
    # of 0.2295907547...
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Integer, Rational, oo as oo_
    from sympy_extras.core.evalf import numeric_value
    kk, a = Symbol('k', integer=True), Symbol('a')
    term = (kk*(a - 2) + Rational(5, 4))/((a + kk)*(kk + 2)*(a + kk + 1))
    found = summation(term, (kk, Integer(0), oo_))
    for value in (Rational(3, 4), Rational(1, 3), Integer(3), Rational(11, 8)):
        at = found.subs(a, value)
        if value == Rational(3, 4) and at.has(Sum):
            continue  # (left unevaluated there)
        got = numeric_value(at, 60)
        v = mpmath.mpf(value.p)/value.q
        reference = mpmath.nsum(lambda j: (j*(v - 2) + mpmath.mpf(5)/4)/((v + j)*(j + 2)*(v + j + 1)), [0, mpmath.inf])
        assert got is not None and abs(got - reference) < 1e-12, (value, at)


def test_sum_by_divergent_lerchphi_functions() -> None:
    # the bug: the sum of 1/(k**2 - a**2) from 1 to oo was (lerchphi(1, 1, 1 - a) - lerchphi(1, 1, a + 1))/(2*a)
    # (over a**2 - 1), two divergent series, with no value at any a (2 at a = -1/2)
    import mpmath
    from sympy_extras.core import Integer, Rational, oo as oo_
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special.zeta_functions import LerchPhi
    kk, a = Symbol('k', integer=True), Symbol('a')
    found = summation(1/(kk**2 - a**2), (kk, Integer(1), oo_))
    assert not found.has(LerchPhi)
    for value in (Rational(-1, 2), Rational(1, 3), Rational(7, 2)):
        got = numeric_value(found.subs(a, value), 60)
        v = mpmath.mpf(value.p)/value.q
        reference = mpmath.nsum(lambda j: 1/(j**2 - v**2), [1, mpmath.inf])
        assert got is not None and abs(got - reference) < 1e-12, (value, found)


def test_finite_hypergeometric_sum_before_a_pole_of_the_term() -> None:
    # the bug: the sum of 2**k*k**2*binomial(n, k)/RisingFactorial(a + 1, k) from 0 to n - 1 (the series from 0
    # and from n by the ratio of the terms, which passes the pole k = -a - 1 of that ratio) was 1.7293... at a = -2,
    # n = 1, where the sum is its one term 0 (the terms from k = 2 on divide by RisingFactorial(-1, k) = 0)
    from sympy_extras.core import Integer, Rational, add
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import binomial as binomial_, rf
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    term = 2**kk*kk**2*binomial_(nn, kk)/rf(a + 1, kk)
    closed = summation(term, (kk, Integer(0), nn - 1))
    assert closed.subs({a: Integer(-2), nn: Integer(1)}).doit() == 0
    for value in (Rational(1, 2), Integer(3)):
        for last in range(1, 5):
            direct = add(*[term.subs({a: value, nn: Integer(last)}).subs(kk, Integer(j)) for j in range(last)])
            got = numeric_value(closed.subs({a: value, nn: Integer(last)}), 60)
            reference = numeric_value(direct, 60)
            assert got is not None and reference is not None and abs(got - reference) < 1e-12, (value, last)


def test_finite_hypergeometric_sum_with_a_lower_parameter_which_cancels() -> None:
    # the bug: the sum of 2**k*binomial(n, k)/RisingFactorial(a + 1, k) from 1 to n has the term
    # hyper((-n,), (a + 1,), -2), which at a = -2, n = 1 is hyper((-1,), (-1,), -2), the parameters cancelled
    # (exp(-2)) where the series of the sum ends; it was exp(-2) - 1 instead of -2. Likewise
    # k*binomial(n, k)/(2**k*RisingFactorial(a + 1, k)) from 0 to n was -exp(-1/2)/2 instead of -1/2
    from sympy_extras.core import Integer, Rational, add
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import binomial as binomial_, rf
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    for term, low, value in ((2**kk*binomial_(nn, kk)/rf(a + 1, kk), 1, -2),
                             (kk*binomial_(nn, kk)/(2**kk*rf(a + 1, kk)), 0, Rational(-1, 2))):
        closed = summation(term, (kk, Integer(low), nn))
        assert closed.subs({a: Integer(-2), nn: Integer(1)}).doit() == value
        for last in range(4):
            direct = add(*[term.subs({a: Rational(1, 3), nn: Integer(last)}).subs(kk, Integer(j))
                           for j in range(low, last + 1)])
            got = numeric_value(closed.subs({a: Rational(1, 3), nn: Integer(last)}), 60)
            reference = numeric_value(direct, 60)
            assert got is not None and reference is not None and abs(got - reference) < 1e-12, (term, last)


def test_infinite_sum_with_a_zero_of_a_polynomial_factor_at_a_parameter_value() -> None:
    # the bug: the sum of (a/2)**k*(a + k*(a - 2) + 2) from 1 to oo was 5/4 at a = 1, where the term is 0 at
    # k = 3 and the series by the ratio of the terms ends there; the sum is 1 (the factor (a/2)**k hid the zero)
    from sympy_extras.core import Integer, Rational, oo as oo_
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.evalf import numeric_value
    kk, a = Symbol('k', integer=True), Symbol('a')
    found = summation((a/2)**kk*(a + kk*(a - 2) + 2), (kk, Integer(1), oo_))
    for value, expected in ((Integer(1), 1.0), (Rational(1, 2), 1/6), (Integer(-1), 1/3)):
        got = found.subs(a, value)
        if got.has(Sum):
            got = got.doit()
        number = numeric_value(got, 60)
        assert number is not None and abs(number - expected) < 1e-12, (value, got)


def test_infinite_sum_without_polar_numbers_on_the_principal_sheet() -> None:
    # the bug: the sum of 1/((a + k)*factorial(k)) from 0 to oo was exp(-I*pi*a)*lowergamma(a, exp_polar(I*pi)),
    # which has no numerical value; exp_polar(I*pi) is -1 on the principal sheet of lowergamma
    import mpmath
    from sympy_extras.core import Integer, Rational, oo as oo_
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import factorial as factorial_
    from sympy_extras.functions.elementary.exponential import ExpPolar
    kk, a = Symbol('k', integer=True), Symbol('a')
    found = summation(1/((a + kk)*factorial_(kk)), (kk, Integer(0), oo_))
    assert not found.has(ExpPolar), found
    for value in (Rational(5, 2), Rational(-1, 3), Integer(2)):
        expected = mpmath.nsum(lambda j: 1/((mpmath.mpf(value.p)/value.q + j)*mpmath.factorial(j)), [0, mpmath.inf])
        number = numeric_value(found.subs(a, value), 60)
        assert number is not None and abs(number - complex(expected)) < 1e-12, (value, number)


def test_finite_sum_at_a_pole_of_lowergamma() -> None:
    # the bug: the sum of 1/RisingFactorial(a, k) from 0 to n has the term E*(a - 1)*lowergamma(a - 1, 1), 0 at
    # a = 1 (lowergamma(0, 1) was left, and taken for finite), where the sum is that of 1/factorial(k): the value
    # was wrong at a = 1 for every n
    from fractions import Fraction
    from sympy_extras.core import Integer
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import rf
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    found = summation(1/rf(a, kk), (kk, Integer(0), nn))
    for last in range(6):
        expected = sum((Fraction(1, 1)/Fraction(int(sympy.factorial(j))) for j in range(last + 1)), Fraction(0))
        for at in (found.subs(a, Integer(1)).subs(nn, Integer(last)), found.subs(nn, Integer(last)).subs(a, Integer(1))):
            number = numeric_value(at, 60)
            assert number is not None and abs(number - float(expected)) < 1e-12, (last, at)


def test_finite_sum_at_a_point_of_the_parameter_and_the_limit() -> None:
    # the bug: the sum of (-1)**k*binomial(n, k)/binomial(a + k, k) from 2 to n + 1 was
    # (a + 2)*binomial(n, 2)/((a + n)*binomial(a + 2, 2)), -1 at a = 0, n = 0 (the parameter substituted first),
    # where the sum is empty
    from sympy_extras.core import Integer
    from sympy_extras.functions import binomial as binomial_
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    found = summation((-1)**kk*binomial_(nn, kk)/binomial_(a + kk, kk), (kk, Integer(2), nn + 1))
    assert found.subs(a, Integer(0)).subs(nn, Integer(0)) == 0
    assert found.subs(nn, Integer(0)).subs(a, Integer(0)) == 0


def test_finite_sum_at_every_pole_of_the_gosper_closed_form() -> None:
    # the bug: the sum of k*binomial(a, k)/binomial(n, k) from 1 to n has a closed form with the denominator
    # (a - n - 2)*(a - n - 1); only the first solution, a = n + 1, got a case (SymPy's rule), and the value was nan
    # on a = n + 2 (12 at a = 3, n = 1)
    from sympy_extras.core import Integer, add
    from sympy_extras.functions import binomial as binomial_
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    for term in (kk*binomial_(a, kk)/binomial_(nn, kk), (a + kk)*binomial_(a, kk)/binomial_(nn, kk)):
        found = summation(term, (kk, Integer(1), nn))
        for last in range(1, 5):
            for value in (last + 1, last + 2, last + 3):
                at = found.subs({a: Integer(value), nn: Integer(last)}).doit()
                direct = add(*[term.subs({a: Integer(value), nn: Integer(last)}).subs(kk, Integer(j))
                               for j in range(1, last + 1)])
                assert at == direct, (term, value, last, at)


def test_finite_sum_at_a_zero_base_with_a_negative_exponent_at_the_point() -> None:
    # the bug: the sum of k*(k - 1)*(-a)**k*binomial(n, k) from -1 to 2*n was
    # -a*n*(1 - a)**(n - 2)*(1 - a*n) + a*n*(1 - a)**(n - 1), nan at a = 1, n = 1 (0*0**(-1)), where the sum is 0:
    # n = 1 is the range of four terms, and the exponent n - 2 is negative there only
    from sympy_extras.core import ComplexInfinity, Integer, NaN, add
    from sympy_extras.functions import binomial as binomial_
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    term = kk*(kk - 1)*(-a)**kk*binomial_(nn, kk)
    found = summation(term, (kk, Integer(-1), 2*nn))
    for value in (Integer(1), Integer(2), Integer(-1)):
        for last in range(0, 4):
            direct = add(*[term.subs(kk, Integer(j)).subs({a: value, nn: Integer(last)}) for j in range(-1, 2*last + 1)])
            for at in (found.subs(a, value).subs(nn, Integer(last)), found.subs(nn, Integer(last)).subs(a, value)):
                assert not at.has(NaN, ComplexInfinity) and at.doit() == direct, (value, last, at)


def test_empty_sum_whose_term_has_a_pole_at_a_parameter_value() -> None:
    # the bug: the sum of a**k*(a - 4*k**2 - 5*k/3 - 1) from -1 to n, a sum of Piecewise with an unevaluated sum
    # in a branch, was nan at a = 0, n = -2, where the sum is empty (0); the term at k = -1 is 1/0 there
    from sympy_extras.core import ComplexInfinity, Integer, NaN, Rational
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    for term in (a**kk*(a - 4*kk**2 - Rational(5, 3)*kk - 1), (a/2)**kk*(a + kk*(a - 5) - 3)):
        found = summation(term, (kk, Integer(-1), nn))
        for at in (found.subs(a, Integer(0)).subs(nn, Integer(-2)), found.subs(nn, Integer(-2)).subs(a, Integer(0))):
            assert not at.has(NaN, ComplexInfinity) and at.doit() == 0, (term, at)


def _direct_sum(term: Expr, kk: Symbol, low: int, last: int) -> Expr:
    """The sum of ``term`` from ``low`` to ``last`` term by term, Karr's convention below the empty range."""
    from sympy_extras.core import Integer, add
    if last >= low - 1:
        return add(*[term.subs(kk, Integer(j)) for j in range(low, last + 1)])
    return -add(*[term.subs(kk, Integer(j)) for j in range(last + 1, low)])


def test_telescoping_sums_with_rising_factorials_and_signs_are_fast() -> None:
    # the bug: the sum of -k*rf(a, k)/k! + (k + 1)*rf(a, k + 1)/(k + 1)! from 0 to n took minutes (its expanded terms
    # summed one by one as hypergeometric series, the leading zeros of rf(0, k) shifted one at a time with combsimp),
    # those of (-1)**k*(2*k + 2*a + 1)/((k + a)*(k + a + 1)) (which telescopes) and of (-1)**k*(2*k + a + 1)/((k + a)*
    # (k + a + 1)) (which does not: lerchphi(-1, 1, x) evaluated by mpmath's lerchphi in the checks) 20 to 90 seconds
    from sympy_extras._numeric import reliable_complex
    from sympy_extras._timeout import clock
    from sympy_extras.core import ComplexInfinity, Integer, NaN, Rational
    from sympy_extras.functions import factorial as factorial_, rf
    from sympy_extras.settings import settings
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    terms = [-kk*rf(a, kk)/factorial_(kk) + (kk + 1)*rf(a, kk + 1)/factorial_(kk + 1),
             (-1)**kk*(2*kk + 2*a + 1)/((kk + a)*(kk + a + 1)),
             (-1)**kk*(2*kk + a + 1)/((kk + a)*(kk + a + 1)),
             (-1)**(kk + 1)/(kk + 1 + a) - (-1)**kk/(kk + a)]
    for term in terms:
        start = clock()
        found = summation(term, (kk, Integer(0), nn))
        assert clock() - start < 20*settings.time_scale, term
        for value in (Rational(1, 3), Rational(-7, 2)):
            at_a = term.subs(a, value)
            for last in range(-4, 6):
                direct = _direct_sum(at_a, kk, 0, last)
                at = found.subs(a, value).subs(nn, Integer(last)).doit()
                if direct.has(NaN, ComplexInfinity):
                    continue
                difference = reliable_complex(at - direct, 25)
                assert difference is not None and abs(difference) < 1e-15, (term, value, last, at, direct)


def test_hypergeometric_series_whose_term_vanishes_at_every_integer() -> None:
    # the bug: _eval_sum_hyper shifted the term -k*rf(0, k)/k! (0 at every integer, which simplify does not see)
    # by one and simplified it again, without end
    from sympy_extras._timeout import clock
    from sympy_extras.concrete.summations import _eval_sum_hyper
    from sympy_extras.core import Integer
    from sympy_extras.functions import factorial as factorial_, rf
    from sympy_extras.settings import settings
    kk = Symbol('k', integer=True)
    start = clock()
    found = _eval_sum_hyper(-kk*rf(Integer(0), kk)/factorial_(kk), kk, Integer(0))
    assert clock() - start < 20*settings.time_scale
    assert found is None or found[0] == 0


def test_sum_at_a_zero_base_over_the_reversed_half_line() -> None:
    # the bug: the sum of -5/(2*a**k) from 1 to n - 1 had the value 5/2 at a = 0 for n = 0, ..., -3 only (cases at
    # single points) and was nan for n <= -4, where by Karr's convention it is -(-5/2*0**0) = 5/2: the terms of the
    # reversed range k = n, ..., 0 are 0**(-k), defined
    from fractions import Fraction
    from sympy_extras.core import ComplexInfinity, Integer, NaN, Rational
    kk, nn, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    term = -Rational(5, 2)/a**kk
    found = summation(term, (kk, Integer(1), nn - 1))
    for last in range(-12, 2):
        direct = Integer(0) if last == 1 else Rational(5, 2)
        at = found.subs(a, Integer(0)).subs(nn, Integer(last))
        assert at == direct, (last, at)
    # (the direct sums of the reversed ranges: the term at a = 0 is 0 for k < 0 and -5/2 at k = 0)
    for last in range(-6, 1):
        reflected = -sum((Fraction(-5, 2) if j == 0 else Fraction(0)) for j in range(last, 1))
        assert found.subs(a, Integer(0)).subs(nn, Integer(last)) == Rational(reflected.numerator, reflected.denominator)
    # at a = 0 and n >= 2 the term 1/0 is summed: no value
    assert found.subs(a, Integer(0)).subs(nn, Integer(3)).has(NaN, ComplexInfinity)


def test_no_geometric_sum_with_a_zero_or_infinite_base() -> None:
    # the geometric formula gave 0 for the sums of zoo**k (zoo), zoo**(k - n)
    # and 0**(n - k) (both 1: one term is 1, the others 0) over 0 <= k <= n,
    # found with the binomial mean of sympy/sympy#2787 at p = 1
    from sympy_extras.core import Integer, zoo
    n = Symbol('n', positive=True, integer=True)
    k = Symbol('k', nonnegative=True, integer=True)
    for term in [zoo**k, zoo**(k - n), Integer(0)**(n - k)]:
        assert summation(term, (k, 0, n)) != 0
    assert summation(zoo**(k - 3), (k, 0, 3)) == 1
    assert summation(Integer(2)**k, (k, 0, n)) == 2**(n + 1) - 1


def test_summand_equal_to_one_after_powsimp() -> None:
    # c**(k**2/2 + k/2)/c**(k*(k + 1)/2) is 1: the geometric-sum match left
    # c1 unbound and raised KeyError (SymPy gives n)
    c, k, n = Symbol('c'), Symbol('k', integer=True), Symbol('n', integer=True)
    summand = c**(k**2/2 + k/2)/c**(k*(k + 1)/2)
    assert summation(summand, (k, 0, n - 1)) == n


def test_nested_sum_whose_hypergeometric_has_no_plan() -> None:
    # the inner sum's closed form needs hyper((1, d+1, d+1), (d, d+2, d+2), 1),
    # which hyperexpand cannot reach: the outer sum over the single k = 0
    # (where the summand is 0) raised ValueError (SymPy 1.14 too)
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import factorial
    j, k = Symbol('j', integer=True), Symbol('k', integer=True)
    inner = Sum(j*factorial(j)/factorial(j + 1)**2, (j, 0, k - 1))
    assert Sum(k*inner/(k + 1), (k, 0, 0)).doit() == 0
    value = Sum(k*inner/(k + 1), (k, 0, 2)).doit()
    # k = 1: 1/2*0 = 0; k = 2: 2/3*(0 + 1/4) = 1/6
    assert abs(complex(value.evalf(30)) - 1/6) < 1e-20


def test_numeric_sum_of_inner_sums_is_added_term_by_term() -> None:
    # the inner sum was evaluated for a symbolic k first, its closed form
    # (a hypergeometric tail at 1) then taken at k = 0, 1: the value 1 was a
    # combination of E, Ei(1) and hyper((1, 2), (3, 3), 1)
    from sympy_extras.core import Symbol as Symbol_
    from sympy_extras.functions import factorial as factorial_
    from sympy_extras.concrete.expr_with_limits import Product as Product_, Sum as Sum_
    j_, k_ = Symbol_('j', integer=True), Symbol_('k', integer=True)
    assert Sum_(Sum_(factorial_(j_)/factorial_(j_ + 1)**2, (j_, 0, k_ - 1)), (k_, 0, 1)).doit() == 1
    assert Sum_(Sum_(j_, (j_, 0, k_)), (k_, 0, 3)).doit() == 10
    assert Sum_(Product_(j_ + 1, (j_, 0, k_ - 1)), (k_, 0, 4)).doit() == 1 + 1 + 2 + 6 + 24
