"""Sum and Product on the typed core against SymPy (the oracle): the
construction, the bound variables (free symbols, substitution), the
evaluation and factor_terms."""
from __future__ import annotations

import sympy

from sympy_extras.concrete.expr_with_limits import Product, Sum, product_, sum_
from sympy_extras.interop import to_sympy
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.expr import Expr
from sympy_extras.interop import expr_from_sympy, from_sympy
from sympy_extras.core.symbol import Symbol

i, j, k, n, m, x = sympy.symbols('i j k n m x')


def _s(e: Expr) -> str:
    return str(to_sympy(e, evaluate=False))


def _sym(s: sympy.Symbol) -> Symbol:
    r = from_sympy(s)
    assert isinstance(r, Symbol)
    return r


CASES = [sympy.Sum(x**i, (i, 0, n)), sympy.Sum(i*j, (i, 0, j), (j, 0, n)), sympy.Product(i, (i, 1, n)),
         sympy.Sum(1/i**2, (i, 1, sympy.oo)), sympy.Product(x + i, (i, 1, m)), sympy.Sum(sympy.binomial(n, i), (i, 0, n)),
         sympy.Sum(sympy.Piecewise((i, i < n), (0, True)), (i, 0, m)), sympy.Sum(i*x + x, (i, 0, n), (j, 0, m))]


def test_construction_and_bound_variables_match_sympy() -> None:
    for e in CASES:
        ours = expr_from_sympy(e)
        assert isinstance(ours, (Sum, Product)) and _s(ours) == str(e)
        assert {str(s) for s in ours.free_symbols} == {str(s) for s in e.free_symbols}, e
        for old, new in [(i, k), (n, 3), (x, 2*k), (j, n), (m, n + 1)]:
            assert _s(ours.subs(_sym(old), expr_from_sympy(new))) == str(e.subs(old, new)), (e, old, new)
    f = expr_from_sympy(sympy.Sum(i*j, (i, 0, j)))
    assert _s(sum_(f, (_sym(j), 0, _sym(n)))) == str(sympy.Sum(sympy.Sum(i*j, (i, 0, j)), (j, 0, n)))
    assert _s(product_(expr_from_sympy(i), (_sym(i), 1, _sym(n)))) == 'Product(i, (i, 1, n))'


def test_doit_and_factor_terms_match_sympy() -> None:
    for e in CASES:
        ours = expr_from_sympy(e)
        assert _s(ours.doit()) == str(e.doit()), e
        assert _s(factor_terms(ours)) == str(sympy.factor_terms(e)), e
    for e in [2*sympy.Sum(x*i + x, (i, 0, n)) + 2*x, sympy.Sum(x + i, (i, 0, n))]:
        assert _s(factor_terms(expr_from_sympy(e))) == str(sympy.factor_terms(e)), e


def test_simplify_of_sums_matches_sympy() -> None:
    from sympy_extras.simplify.simplify import simplify
    for e in [sympy.Sum(x*i, (i, 0, n)) + sympy.Sum(x*i, (i, n + 1, m)), sympy.Sum(i, (i, 0, n)) - sympy.Sum(i, (i, 0, n)),
              2*sympy.Sum(sympy.sin(x)**2 + sympy.cos(x)**2, (i, 0, n)),
              sympy.Product(i, (i, 1, n))*sympy.Product(i, (i, n + 1, m)), sympy.Sum(i**2, (i, 0, n)).doit()]:
        assert _s(simplify(expr_from_sympy(e))) == str(sympy.simplify(e)), e


def test_random_simplify_of_sums_and_products_matches_sympy() -> None:
    # sum_simplify, product_simplify and the _eval_simplify of the nodes are
    # native; with and without doit
    import random
    from sympy import Product as SP, Sum as SS, cos, oo, sin
    from sympy_extras.simplify.simplify import simplify
    rng = random.Random(3)
    fs = [x*i, i**2, sin(x)**2 + cos(x)**2, x, 2*i + x, i*j, 1/i**2, x**i, (x + 1)*i, 0*i + 3]
    lims = [(i, 0, n), (i, 1, n), (i, n + 1, m), (i, 0, m), (i, 1, oo)]
    for _ in range(25):
        k = rng.random()
        a = SS(rng.choice(fs), rng.choice(lims)) if k < 0.7 else SP(rng.choice(fs[:6]) + 1, rng.choice(lims[:4]))
        b = SS(rng.choice(fs), rng.choice(lims)) if k < 0.7 else SP(rng.choice(fs[:6]) + 1, rng.choice(lims[:4]))
        c = rng.choice([1, 2, x, -1])
        e = a + c*b if k < 0.7 else a*b**rng.choice([1, 1, 2])
        for doit in (True, False):
            assert _s(_without_point_cases(simplify(expr_from_sympy(e), doit=doit))) \
                == str(sympy.simplify(e, doit=doit)), (e, doit)


def _without_point_cases(e: Expr) -> Expr:
    """``e`` with its ``Piecewise`` of the cases of isolated values of the
    parameters (conditions ``Eq(j, 0)``), which SymPy's products do not
    have, as their last branch: the product of ``i*j + 1`` from 0 to ``n``
    is 1 at ``j = 0``, where SymPy's ``j**(n + 1)*RisingFactorial(1/j, n +
    1)`` is undefined."""
    from sympy_extras.core.basic import Basic
    from sympy_extras.core.logic import And, true
    from sympy_extras.core.relational import Equality
    from sympy_extras.functions.elementary.piecewise import Piecewise

    def point(c: object) -> bool:
        return isinstance(c, Equality) or (isinstance(c, And) and all(isinstance(a, Equality) for a in c.args))
    rule: dict[Basic, Basic] = {node: node.args[-1].expr for node in e.atoms(Piecewise) if isinstance(node, Piecewise)
            and node.args[-1].cond == true and all(point(pair.cond) for pair in node.args[:-1])}
    if not rule:
        return e
    replaced = e.xreplace(rule)
    assert isinstance(replaced, Expr)
    return replaced


def test_expand_splits_sums_as_sympy() -> None:
    from sympy_extras.core.function import expand
    for e in [sympy.Sum(3, (i, n + 1, m)) + 2*sympy.Sum(i*(x + 1), (i, n + 1, m)), sympy.Sum(i*(x + 1), (i, 0, n)),
              sympy.Sum(x**i + 1, (i, 0, sympy.oo))]:
        assert _s(expand(expr_from_sympy(e))) == str(sympy.expand(e)), e


def test_unevaluated_limits_are_evaluated() -> None:
    # a sum whose upper limit is the unevaluated -1 + 1 (as xreplace builds
    # it from Sum(..., (k, 0, n - 1)) at n = 1): doit left it unevaluated,
    # and its numerical value summed 1/k! far past the limit, e = 2.718...
    # instead of 1; the same for a product
    from sympy_extras.core import Add, Integer
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import RisingFactorial, factorial
    kk = Symbol('k')
    zero = Add(Integer(-1), Integer(1))
    s = Sum(RisingFactorial(kk + 1, -kk), (kk, Integer(0), zero))
    assert s.doit() == 1
    value = numeric_value(Sum(1/factorial(kk), (kk, Integer(0), zero)), 60)
    assert value is not None and abs(value - 1) < 1e-15
    three = Add(Integer(2), Integer(1))
    value = numeric_value(Sum(1/factorial(kk), (kk, Integer(0), three)), 60)
    assert value is not None and abs(value - sympy.Rational(8, 3)) < 1e-15
    assert Product(RisingFactorial(kk + 1, -kk), (kk, Integer(0), zero)).doit() == 1
