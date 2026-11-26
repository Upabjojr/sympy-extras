r"""A second sweep of sympy/sympy#30844 for the LaTeX printer: the items
(and the snippets of the comments of the issue) which
``test_latex_issue_30844.py`` does not assert, each with the item it
belongs to and what SymPy prints.
"""
from __future__ import annotations

from sympy_extras.core import (And, Derivative, Eq, Float, Function, Implies, Mul, Ne, Not, Or, Pow, Symbol, Tuple,
    Xor)
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.limits import Limit
from sympy_extras.core.order import Order
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.functions.combinatorial.numbers import UDivisorSigma
from sympy_extras.functions.elementary.complexes import Adjoint, Transpose
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.delta_functions import Heaviside
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.polys.polytools import Poly
from sympy_extras.printing import latex
from sympy_extras.sets.fancysets import Naturals
from sympy_extras.sets.sets import Complement, FiniteSet, Intersection, Interval, ProductSet, Reals, Union

x, y, z, n, k, a, p, q, r = (Symbol(name) for name in 'xyznkapqr')
f = Function('f')
X, Y, Z = Interval(0, 1), Interval(2, 3), FiniteSet(5)


# ---------------------------------------------------------------------
# crashes and invalid TeX

def test_empty_matrices_of_every_shape() -> None:
    # sympy/sympy#30844, "latex(Array([])), Array([], (0, 2)), Array([], (2, 0)) -> IndexError": the shapes
    # with one side empty (the 0x0 one is in test_wide_and_empty_matrices)
    assert latex(ExprMatrix(0, 2, [])) == r'\left[\begin{matrix}\end{matrix}\right]'
    assert latex(ExprMatrix(2, 0, [])) == r'\left[\begin{matrix}\\\end{matrix}\right]'


def test_a_base_with_scripts_or_a_body_is_bracketed_under_a_power() -> None:
    # sympy/sympy#30844, the exp= keyword (TypeError for every base with a printer of its own) and the double
    # superscripts (A^{a}^{2} for a base whose name has a superscript): the bases of this package which are
    # operators with a body, or which end with a script
    assert latex(Pow(Limit(f(x), x, 0), 2)) == r'\left(\lim_{x \to 0^+} f{\left(x \right)}\right)^{2}'
    assert latex(Pow(Sum(k, (k, 1, n)), 2)) == r'\left(\sum_{k=1}^{n} k\right)^{2}'
    assert latex(Pow(Product(k, (k, 1, n)), 2)) == r'\left(\prod_{k=1}^{n} k\right)^{2}'
    assert latex(Pow(Derivative(f(x), x), 2)) == r'\left(\frac{d}{d x} f{\left(x \right)}\right)^{2}'
    assert latex(Pow(Heaviside(x), 2)) == r'\left(\theta\left(x\right)\right)^{2}'
    assert latex(Pow(Order(x), 2)) == r'\left(O\left(x\right)\right)^{2}'
    assert latex(Pow(AccumBounds(0, 1), 2)) == r'\left\langle 0, 1\right\rangle^{2}'
    # Operator('A^a')**2 -> A^{a}^{2}: a noncommutative symbol stands for the operator here
    A = Symbol('A^a', commutative=False)
    assert latex(Pow(A, 2)) == r'\left(A^{a}\right)^{2}'
    # RaisingOp('a')**2 -> a^{\dagger}^{2}: the adjoint and the transpose as bases, and a power under them
    B = Symbol('B', commutative=False)
    assert latex(Pow(Adjoint(B), 2)) == r'\left(B^{\dagger}\right)^{2}'
    assert latex(Pow(Transpose(B), 2)) == r'\left(B^{T}\right)^{2}'
    assert latex(Adjoint(Pow(B, 2))) == r'\left(B^{2}\right)^{\dagger}'
    # Operator(x + y)**2 -> x + y^{2}, Dagger(Operator(x + y)) -> x + y^{\dagger}: a sum under the dagger
    assert latex(Adjoint(x + y)) == r'\left(x + y\right)^{\dagger}'
    assert latex(Transpose(x + y)) == r'\left(x + y\right)^{T}'
    for base in (Limit(f(x), x, 0), Sum(k, (k, 1, n)), Derivative(f(x), x), A, Adjoint(B), Symbol('x^i_j')):
        text = latex(Pow(base, 2))
        assert text.endswith(r'\right)^{2}') and '}^{2}^' not in text, text


def test_derivative_of_a_symbolic_order() -> None:
    # sympy/sympy#30844 (pretty: Derivative(f(x), (x, n**2)) shows d**n**2, a str() in the picture): the LaTeX
    # of the same order, braced as one exponent
    assert latex(Derivative(f(x), (x, n**2))) == r'\frac{d^{n^{2}}}{d x^{n^{2}}} f{\left(x \right)}'
    assert latex(Derivative(f(x), (x, n + 1))) == r'\frac{d^{n + 1}}{d x^{n + 1}} f{\left(x \right)}'


# ---------------------------------------------------------------------
# wrong precedence, wrong value

def test_a_negative_product_inside_a_product_as_written_in_the_issue() -> None:
    # sympy/sympy#30844: M(2, M(-y, z)) -> 2 - y z; M(x, M(-y, z)) -> x - y z (a difference)
    assert latex(Mul(2, Mul(-y, z))) == r'2 \left(- y\right) z'
    assert latex(Mul(x, Mul(-y, z))) == r'x \left(- y\right) z'
    assert latex(Mul(2, Mul(-1, y, z))) == r'2 \left(- y z\right)'


def test_numbers_side_by_side_are_separated() -> None:
    # sympy/sympy#30844: MatMul(2, 3, A) -> 2 3 A (no \cdot, reads 23 A); the same factors in a product of
    # expressions
    assert latex(Mul(2, 3, x)) == r'2 \cdot 3 x'
    assert latex(Mul(x, 2, 3)) == r'x \cdot 2 \cdot 3'
    assert latex(Mul(2, Float(1.5))) == r'2 \cdot 1.5'
    assert latex(Mul(2, Pow(3, x))) == r'2 \cdot 3^{x}'


def test_udivisor_sigma_subscript() -> None:
    # sympy/sympy#30844: divisor_sigma(n, k + 1) -> \sigma_k + 1\left(n\right), divisor_sigma(n, 10) ->
    # \sigma_10, "udivisor_sigma same"
    assert latex(UDivisorSigma(n, k + 1)) == r'\sigma^*_{k + 1}\left(n\right)'
    assert latex(UDivisorSigma(n, 10)) == r'\sigma^*_{10}\left(n\right)'


def test_not_of_an_equation_and_nested_connectives() -> None:
    # sympy/sympy#30844, second comment: latex(Eq(Not(x), y)) == latex(Not(Eq(x, y), evaluate=False)), both
    # \neg x = y. Here the first tree cannot be built (the sides of a relation are expressions) and the second
    # one has its brackets
    assert latex(Not(Eq(x, y))) == r'\neg \left(x = y\right)'
    assert latex(Not(Ne(x, y))) == r'\neg \left(x \neq y\right)'
    assert latex(Not(Xor(p, q))) == r'\neg \left(p \veebar q\right)'
    # the connectives inside each other (Eq(And(p, q), Or(p, q)) -> p \wedge q = p \vee q is of this kind)
    assert latex(And(Or(p, q), r)) == r'r \wedge \left(p \vee q\right)'
    assert latex(Or(And(p, q), r)) == r'r \vee \left(p \wedge q\right)'
    assert latex(Implies(Implies(p, q), r)) == r'\left(p \Rightarrow q\right) \Rightarrow r'
    assert latex(Implies(p, Implies(q, r))) == r'p \Rightarrow \left(q \Rightarrow r\right)'


def test_a_piecewise_side_of_a_relation_is_bracketed() -> None:
    # sympy/sympy#30844, root cause 3 (the sides of a relation are never bracketed): the one side of this
    # package which is a block
    assert latex(Eq(Piecewise((x, x > 0), (y, True)), 1)) == \
        r'\left(\begin{cases} x & \text{for}\: x > 0 \\y & \text{otherwise} \end{cases}\right) = 1'


def test_set_operations_bracket_their_operands() -> None:
    # sympy/sympy#30844 (listed for the pretty printer): Complement(X, Complement(Y, Z)) prints like
    # (X \ Y) \ Z, ProductSet(Complement(X, Y), Z) as X \ Y x Z, ProductSet(U, U) as X u Y^2; second comment:
    # Complement(Reals, Complement(Naturals, {x})) -> R \ N \ {x}
    assert latex(Complement(X, Complement(Y, Z))) == \
        r'\left[0, 1\right] \setminus \left(\left[2, 3\right] \setminus \left\{5\right\}\right)'
    assert latex(Complement(Reals, Complement(Naturals, FiniteSet(x)))) == \
        r'\mathbb{R} \setminus \left(\mathbb{N} \setminus \left\{x\right\}\right)'
    assert latex(Complement(Complement(Reals, Naturals), FiniteSet(x))) == \
        r'\left(\mathbb{R} \setminus \mathbb{N}\right) \setminus \left\{x\right\}'
    assert latex(ProductSet(Complement(X, Y), Z)) == \
        r'\left(\left[0, 1\right] \setminus \left[2, 3\right]\right) \times \left\{5\right\}'
    assert latex(ProductSet(Union(X, Y), Union(X, Y))) == r'\left(\left[0, 1\right] \cup \left[2, 3\right]\right)^{2}'
    assert latex(Intersection(X, Union(Y, Z))) == \
        r'\left[0, 1\right] \cap \left(\left[2, 3\right] \cup \left\{5\right\}\right)'
    assert latex(Union(X, Intersection(Y, Z))) == \
        r'\left[0, 1\right] \cup \left(\left[2, 3\right] \cap \left\{5\right\}\right)'


# ---------------------------------------------------------------------
# settings ignored, lower severity

def test_decimal_comma_in_sets_and_tuples() -> None:
    # sympy/sympy#30844: with decimal_separator='comma' the separator of the elements is switched to ';' in
    # tuples, lists and sets only; the containers themselves, next to the interval and the arguments of
    # test_decimal_comma_switches_every_separator
    half, more = Float(1.5), Float(2.5)
    assert latex(FiniteSet(half, more), decimal_separator='comma') == r'\left\{1{,}5; 2{,}5\right\}'
    assert latex((half, more), decimal_separator='comma') == r'\left( 1{,}5; \  2{,}5\right)'
    assert latex(Tuple(half, more), decimal_separator='comma') == r'\left( 1{,}5; \  2{,}5\right)'
    assert latex(ExprMatrix(1, 2, [half, more]), decimal_separator='comma') == \
        r'\left[\begin{matrix}1{,}5 & 2{,}5\end{matrix}\right]'


def test_every_ported_domain_of_a_polynomial_has_its_symbol() -> None:
    # sympy/sympy#30844, the monospace fallbacks (domain=\mathtt{\text{QQ<sqrt(2)>}}, \mathtt{\text{ZZ\_I}}): the
    # domains which a Poly of this package can have (ZZ[a] is in test_domains_of_polynomials)
    assert latex(Poly(x**2/2 + 1, x)) == \
        r'\operatorname{Poly}{\left( \frac{1}{2} x^{2} + 1, x, domain=\mathbb{Q} \right)}'
    assert latex(Poly(x**2/2 + a, x)) == \
        r'\operatorname{Poly}{\left( \frac{1}{2} x^{2} + a, x, domain=\mathbb{Q}\left[a\right] \right)}'
    assert latex(Poly(x**2/a + 1, x)) == \
        r'\operatorname{Poly}{\left( \frac{1}{a} x^{2} + 1, x, domain=\mathbb{Z}\left(a\right) \right)}'
    # a coefficient which is a sum is bracketed (PolyElement: v - (-t + 1)/t, the sign of the constant term)
    assert latex(Poly((a + 1)*x**2 + (1 - a), x)) == (r'\operatorname{Poly}{\left( \left(a + 1\right) x^{2} + '
                                                      r'\left(1 - a\right), x, domain=\mathbb{Z}\left[a\right] \right)}')
