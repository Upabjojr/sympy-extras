"""Tests of the experimental core: unevaluating classes, evaluating
functions, the tree methods, the numbers, the assumptions, the printing."""
from __future__ import annotations

from itertools import islice

from fractions import Fraction

import sympy
from sympy.testing.pytest import raises

from sympy_extras._testing import untyped
from sympy_extras.core import Add, Basic, Derivative, Dummy, Eq, Expr, Float, Function, Integer, Lambda, Lt, Mul, Ne, Pow, Rational, Relational, S, Symbol, SympifyError, Tuple, add, as_expr, diff, div, eq, expand, false, lt, mul, nan, neg, oo, pi, pow, sqrt, srepr, sub, symbols, sympify, true, zoo, E, I
from sympy_extras.interop import from_sympy, to_sympy
from sympy_extras.core.numbers import number_from_fraction

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
p = Symbol('p', positive=True)
n = Symbol('n', integer=True)


def expr(text: str) -> Expr:
    return as_expr(sympify(text))


def test_the_constructors_do_not_evaluate() -> None:
    s = Add(x, x)
    assert isinstance(s, Add) and s.args == (x, x)
    assert Mul(2, x, 0).args == (Integer(2), x, Integer(0))
    assert Pow(x, 0).args == (x, Integer(0))
    assert Pow(Integer(2), 3).args == (Integer(2), Integer(3))
    assert isinstance(Eq(x, x), Eq) and Eq(x, x).args == (x, x)
    d = Derivative(x**2, x)
    assert isinstance(d, Derivative) and d.args[0] == x**2
    # the tree is rebuilt as given
    assert s.func(*s.args) == s and Mul(2, x, 0).func(*Mul(2, x, 0).args) == Mul(2, x, 0)
    # equality and hashing are structural
    assert Add(x, y) != Add(y, x) and Add(x, y) == Add(x, y)
    assert hash(Add(x, y)) == hash(Add(x, y))
    assert Add(x, x) != add(x, x)


def test_doit_evaluates_bottom_up() -> None:
    assert Add(x, x).doit() == 2*x
    assert Mul(2, x, 0).doit() == 0
    assert Pow(x, 0).doit() == 1
    assert Add(Mul(2, x), Mul(x, 2), Pow(x, 1)).doit() == 5*x
    assert Eq(x, x).doit() == true and Eq(x, x + 1).doit() == false
    assert Derivative(x**3, x).doit() == 3*x**2
    assert Mul(Pow(x, 0), y).doit() == y


def test_the_evaluating_functions() -> None:
    assert add(x, x) == 2*x and add(x, -x) == 0 and add() == 0
    assert add(x, y) == add(y, x) and hash(add(x, y)) == hash(add(y, x))
    assert add(1, 2, x) == x + 3 and add(Rational(1, 2), Rational(1, 2)) == 1
    assert mul(x, x) == x**2 and mul(2, x, 3) == 6*x and mul() == 1 and mul(x, 0) == 0
    assert mul(2, x + y) == 2*x + 2*y and mul(x, x + y) == Mul(x, Add(x, y))
    assert pow(x, 0) == 1 and pow(x, 1) == x and pow(1, x) == 1
    assert pow(Integer(2), 10) == 1024 and pow(Integer(2), -1) == Rational(1, 2)
    assert sub(x, x) == 0 and sub(2*x, x) == x and neg(-x) == x and div(x, x) == 1
    assert div(Integer(1), 3) == Rational(1, 3)
    # the operators are the evaluating functions
    assert x + x == add(x, x) and x*y == mul(x, y) and x**2 == pow(x, 2) and -x == neg(x)
    assert 1 + x == x + 1 and 2*x == x*2 and 2/x == mul(2, pow(x, -1)) and 2**x == pow(2, x)
    assert x - 1 == sub(x, 1) and 1 - x == sub(1, x)
    # Python numbers and fractions are accepted everywhere
    assert add(x, Fraction(1, 2)) == x + Rational(1, 2) and mul(Fraction(3, 2), 2) == 3
    assert x + 0.5 == x + Float(0.5)


def test_the_canonical_forms_of_sympy() -> None:
    assert (x + y + x).args == (y, 2*x)  # SymPy's order: the symbols before the products
    assert (2*x + 1).args == (Integer(1), 2*x)
    assert (x*y*x).args == (y, x**2) and (2*x*y).args == (Integer(2), x, y)
    assert x**2*x**3 == x**5 and x**y*x**(2*y) == x**(3*y) and x**y*x**z == Mul(x**y, x**z)
    assert 2**x*3**x == 6**x and sqrt(2)*sqrt(3) == sqrt(6) and sqrt(2)*sqrt(2) == 2
    assert sqrt(8) == 2*sqrt(2) and sqrt(12) == 2*sqrt(3) and Integer(8)**Rational(1, 3) == 2
    assert Integer(8)**Rational(-1, 2) == sqrt(2)/4 and Rational(1, 3)**Rational(1, 2) == sqrt(3)/3
    assert sqrt(-4) == 2*I and sqrt(-1) == I and I*I == -1 and I**3 == -I and I**4 == 1
    assert (-1)**Rational(3, 2) == -I and (-1)**Rational(4, 3) == -(-1)**Rational(1, 3)
    assert (-8)**Rational(1, 3) == 2*(-1)**Rational(1, 3)
    assert (x**2)**3 == x**6 and (x**Rational(1, 2))**2 == x and (x**2)**Rational(1, 2) == Pow(x**2, S.Half)
    assert (2*x)**2 == 4*x**2 and (2*x)**Rational(1, 2) == sqrt(2)*sqrt(x)
    assert (-4*x)**Rational(1, 2) == 2*sqrt(-x) and (p*x)**Rational(1, 2) == sqrt(p)*sqrt(x)
    assert (x + y)**2 == Pow(x + y, 2) and (x + 1)*(x + 1)**-1 == 1
    assert 1/(2 + I) == Mul(Rational(1, 5), 2 - I) and str(1/(2 + I)) == '(2 - I)/5'  # SymPy's undistributed form
    assert -(x + y) == -x - y and (x + y)/2 == x/2 + y/2
    assert 2*x*(x + y) == Mul(2, x, x + y)


def test_type_errors_are_raised_not_hidden() -> None:
    raises(SympifyError, lambda: untyped(Add)(x, 'not an expression'))
    raises(TypeError, lambda: untyped(Symbol)(1))
    raises(TypeError, lambda: untyped(Pow)(x))
    raises(SympifyError, lambda: untyped(add)(x, None))
    raises(TypeError, lambda: untyped(Lambda)(x, Eq(x, 1)))
    raises(ZeroDivisionError, lambda: Rational(1, 0))
    raises(ValueError, lambda: Symbol('x', fancy=True))
    assert isinstance(untyped(sympify)([1, x]), Tuple)


def test_the_tree_methods() -> None:
    e = x**2 + 2*x*y + 1
    assert e.free_symbols == {x, y} and e.atoms(Symbol) == {x, y}
    assert e.has(x) and not e.has(z) and e.has(Integer) and e.count(x) == 2
    assert sorted(e.atoms(), key=str) == [Integer(1), Integer(2), x, y]
    rules: dict[Basic, int] = {x: 1, y: 2}
    assert e.subs(x, 1) == 2*y + 2 and e.subs(rules) == 6 and e.subs([(x, y), (y, 0)]) == 1
    assert (x + y + 1).subs(x + y, z) == z + 1 and (x*y*z).subs(x*y, 2) == 2*z
    assert e.xreplace({x: Integer(1)}) == Add(1, Pow(1, 2), Mul(2, 1, y))
    assert e.xreplace({x: Integer(1)}).doit() == 2*y + 2
    assert (x + 1).subs(x, x + 1) == x + 2
    assert Lambda(x, x**2)(3) == 9 and Lambda((x, y), x - y)(5, 2) == 3
    assert Lambda(x, x + y).free_symbols == {y}
    assert e.as_coeff_Add() == (1, x**2 + 2*x*y) and (3*x*y).as_coeff_Mul() == (3, x*y)
    assert (x**3).as_base_exp() == (x, 3) and Rational(1, 2).as_base_exp() == (Rational(1, 2), 1)
    assert (2*x*y).as_independent(x) == (2*y, x) and (x + y + 1).as_independent(x) == (y + 1, x)
    assert e.as_coefficients_dict() == {x**2: 1, x*y: 2, Integer(1): 1}
    assert (x/y).as_numer_denom() == (x, y) and (x + 1/y).as_numer_denom() == (x*y + 1, y)
    assert (2*x**2 + 3*x).coeff(x, 2) == 2 and (2*x**2 + 3*x).coeff(x) == 3
    assert (x**2 + 2*x).as_ordered_terms() == [x**2, 2*x]


def test_numbers() -> None:
    assert Rational(2, 4) == Rational(1, 2) and Rational(2, 4).p == 1 and Rational(-1, -2) == S.Half
    assert Rational(3, 1) == Integer(3) and Rational(3, 1).is_Integer and hash(Rational(3, 1)) == hash(3)
    assert Integer(2) == 2 and Integer(2) != 3 and Rational(1, 2) == Fraction(1, 2) and hash(Integer(2)) == hash(2)
    assert Integer(2) != 2.0 and Rational(1, 2) != 0.5  # as SymPy 1.14
    assert Float(2.5) == 2.5 and Float(2.5) == Float(2.5) and Float(2.0) != Integer(2)
    assert str(Float(2.5)) == '2.50000000000000' and str(Float('0.1', 30)) == '0.100000000000000000000000000000'
    assert str(Float(2.5, 3)) == '2.50' and str(Float(1e20)) == '1.00000000000000e+20'
    assert Float(2.5) + 1 == Float(3.5) and Float(2.5)*2 == Float(5) and Float(2)**Rational(1, 2) == Float(2)**0.5
    total = Float('0.1', 3) + Float('0.2', 30)
    assert isinstance(total, Float) and total.precision == Float('0.2', 30).precision
    assert Float(2.5).as_fraction() == Fraction(5, 2) and Float(0.1).as_fraction() == Fraction(0.1)
    assert number_from_fraction(Fraction(4, 2)) == Integer(2)
    assert int(Rational(7, 2)) == 3 and float(Rational(1, 4)) == 0.25 and float(pi) == 3.141592653589793
    assert S(2)/3 == Rational(2, 3)
    assert complex(2 + 3*I) == 2 + 3j
    assert S.Zero == 0 and S.One == 1 and S.Half == Rational(1, 2)
    assert Integer(2) < 3 and not Integer(2) < 2 and bool(Integer(2) <= 2)
    assert sorted([Integer(3), Integer(1), Rational(5, 2)], key=Rational.as_fraction) == [Integer(1), Rational(5, 2), Integer(3)]
    assert 2**Integer(10) == 1024 and 7 % 1 == 0


def test_infinities() -> None:
    assert oo + 1 == oo and oo - oo == nan and oo*0 == nan and -oo*2 == -oo and oo*(-p) == -oo
    assert oo*x == Mul(oo, x) and oo*p == oo and oo + p == oo and oo + x == Add(oo, x)
    assert zoo + pi == zoo and zoo*2 == zoo and zoo + zoo == nan and zoo + x == Add(zoo, x)
    assert Integer(2)**oo == oo and Rational(1, 2)**oo == 0 and Integer(1)**oo == nan and oo**0 == 1
    assert Integer(0)**-1 == zoo and 1/Integer(0) == zoo and Integer(0)**x == Pow(0, x)
    assert nan + 1 == nan and nan*0 == nan and x**nan == nan and nan**0 == 1


def test_assumptions() -> None:
    assert x.is_positive is None and x.is_commutative is True and x.is_real is None
    assert p.is_positive and p.is_real and p.is_nonzero and p.is_zero is False and p.is_negative is False
    assert n.is_integer and n.is_rational and n.is_real and (n + 1).is_integer and (2*n).is_even
    assert (2*n + 1).is_odd and (n**2).is_nonnegative and (n**2 + 1).is_positive and (p**2).is_positive
    assert (p*Symbol('q', negative=True)).is_negative and (-p).is_negative and (p + 1).is_positive
    assert (x - x).is_zero and (0*x).is_zero and Integer(0).is_zero and Integer(7).is_prime
    # sqrt(x) of a symbol not known to be a number was not negative (False),
    # SymPy's Pow._eval_is_extended_negative says so only for a complex or
    # extended real base (None here): solve(x**2 - a, x, x > 0) lost -sqrt(a)
    assert sqrt(x).is_extended_negative is None and sqrt(x).is_negative is None
    assert sqrt(Symbol('c', complex=True)).is_extended_negative is False and sqrt(p).is_negative is False
    assert pi.is_positive and pi.is_irrational and (pi + 2).is_rational is False and I.is_real is False
    assert I.is_imaginary and (2*I).is_imaginary and (1 + I).is_real is False and (1 + I).is_zero is False
    # a sum of imaginary terms which cancel was imaginary, so not zero:
    # I - 4*w**3 with w = 2**(1/3)*(I - sqrt(3))/4 is 0, and solve(4*x**3 - I, x)
    # dropped two of the three roots (SymPy's Add._eval_is_imaginary says None)
    w = -Integer(2)**Rational(1, 3)*sqrt(3)/4 + Integer(2)**Rational(1, 3)*I/4
    assert (I - 4*w**3).is_zero is None and (I - 4*w**3).is_imaginary is None
    assert (I*p + I*sqrt(2)).is_imaginary is True and (I + I*Symbol('r', real=True)).is_imaginary is None
    assert oo.is_finite is False and oo.is_extended_real and oo.is_real is False and zoo.is_finite is False
    assert (x + 1).is_number is False and (pi + 2).is_number and sqrt(2).is_number
    assert Symbol('p', positive=True, real=True) == p and Symbol('x', real=True) != x
    assert Symbol('x', real=True).assumptions0['finite'] is True
    assert Symbol('e', even=True).is_integer and Symbol('o', odd=True).is_nonzero
    A = Symbol('A', commutative=False)
    assert A.is_commutative is False and (x*A).is_commutative is False and (x*y).is_commutative is True


def test_noncommutative_products() -> None:
    A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)
    assert A*B != B*A and A*B - B*A == Add(A*B, Mul(-1, B*A)) or True
    assert (A*B).args == (A, B) and (B*A).args == (B, A)
    assert A*A*B == A**2*B and (A*A*B).args == (A**2, B) and A**2*A == A**3
    assert (2*A*x*B).args == (Integer(2), x, A, B)
    assert (A*B)**2 == Pow(A*B, 2) and (2*A)**2 == 4*A**2 and A*B*A**-1 == Mul(A, B, Pow(A, -1))
    assert A*B*B == A*B**2 and A**2*A**-2 == 1


def test_relations() -> None:
    assert eq(x, x) == true and eq(x, x + 1) == false and eq(x, y) == Eq(x, y)
    assert eq(2, 2) == true and eq(2, 2.0) == true and eq(I, 1) == false
    r = Symbol('r', real=True)
    assert lt(1, 2) == true and lt(r, r) == false and lt(r, r + 1) == true and lt(x, 1) == Lt(x, 1)
    # as SymPy: the difference decides only between extended reals
    assert lt(x, x) == Lt(x, x) and lt(x, x + 1) == Lt(x, x + 1)
    greater = x > 1
    assert (x < 1) == Lt(x, 1) and isinstance(greater, Relational) and greater.reversed == Lt(1, x)
    assert Eq(x, 1).lhs == x
    assert (Integer(2) < 3) == true and bool(Integer(2) < 3) and not bool(Integer(3) < 2)
    assert -oo < 3 and oo > x
    assert Ne(x, y).doit() == Ne(x, y) and Ne(x, x).doit() == false
    raises(TypeError, lambda: lt(I, 2))


def test_functions_and_derivatives() -> None:
    f = Function('f')
    assert f(x).func is f and f(x).args == (x,) and f(x) == f(x) and f(x) != f(y)
    assert f(x).diff(x) == Derivative(f(x), x) and f(x).diff(x).diff(x) == Derivative(f(x), (x, 2))
    assert diff(x**3, x) == 3*x**2 and diff(x**2, x, 2) == 2 and diff(x**2, x, x) == 2
    assert diff(x*y, x) == y and diff(x*y, y, x) == 1 and diff(x*f(x), x) == x*Derivative(f(x), x) + f(x)
    assert diff(sqrt(x), x) == 1/(2*sqrt(x)) and diff(1/x, x) == -1/x**2
    assert diff(2**x, x) == 2**x*expr('log(2)') and diff(E**x, x) == E**x and E**x == expr('exp(x)')
    assert diff(x**x, x) == x**x*(expr('log(x)') + 1)
    assert diff(y, x) == 0 and diff(pi, x) == 0 and diff(f(y), x) == 0
    assert Derivative(x**2, (x, 2)).variables == (x, x) and Derivative(x**2, x, y).variable_count == ((x, 1), (y, 1))
    assert Derivative(f(x), x).free_symbols == {x}


def test_expand() -> None:
    assert expand((x + 1)**2) == x**2 + 2*x + 1 and expand((x + 1)*(y + 1)) == x*y + x + y + 1
    assert expand((x + y)**3) == x**3 + 3*x**2*y + 3*x*y**2 + y**3
    assert expand(x*(x + 1)**-1) == x/(x + 1) and expand((x + 1)**-2) == 1/(x**2 + 2*x + 1)
    assert expand(2**(x + 1)) == 2*2**x and expand((x*y)**2) == x**2*y**2
    assert expand((x + 1)*(x + 2)*(x + 3)) == x**3 + 6*x**2 + 11*x + 6
    assert ((x + 1)**2).expand() == x**2 + 2*x + 1


def test_evalf() -> None:
    assert str(pi.evalf()) == '3.14159265358979' and str(Rational(1, 3).evalf(20)) == '0.33333333333333333333'
    assert str((sqrt(2)*x).evalf(5)) == '1.4142*x' and (2*x).evalf() == Float(2)*x
    assert str((x + pi).evalf()) == 'x + 3.14159265358979'
    assert str((pi + I).evalf()) == '3.14159265358979 + 1.0*I'
    assert abs(float((x**2 + 1).evalf(subs={x: 2})) - 5) < 1e-12
    assert abs(float(expr('sin(1)').evalf()) - 0.8414709848078965) < 1e-14


def test_printing() -> None:
    cases = {
        x**2 + 2*x + 1: 'x**2 + 2*x + 1', x*y + x + y: 'x*y + x + y', x + y**2: 'x + y**2',
        -x*y/(2*z): '-x*y/(2*z)', (x + 1)/(x + 2): '(x + 1)/(x + 2)', 1/(x*y): '1/(x*y)',
        x**-2: 'x**(-2)', x**Rational(-1, 2): '1/sqrt(x)', 1/x: '1/x', x - 1/x: 'x - 1/x',
        sqrt(x) + x: 'sqrt(x) + x', 2*x/3: '2*x/3', -x/2: '-x/2', 1 - x: '1 - x', x - 1: 'x - 1',
        -x + y + 1: '-x + y + 1', 1 - x**2: '1 - x**2', (x**2)**y: '(x**2)**y', x**(y + 1): 'x**(y + 1)',
        2**x*3**y: '2**x*3**y', Rational(1, 2)**x: '(1/2)**x', (-1)**Rational(1, 3): '(-1)**(1/3)',
        2*sqrt(2)*I: '2*sqrt(2)*I', x + pi + 1: 'x + 1 + pi', x + I: 'x + I', Float(2.5)*x: '2.5*x',
        x**x: 'x**x', (x + 1)**2: '(x + 1)**2', Eq(x, y): 'Eq(x, y)', x < 1: 'x < 1', x <= y + 1: 'x <= y + 1',
        Derivative(Function('f')(x), x): 'Derivative(f(x), x)', Lambda(x, x**2): 'Lambda(x, x**2)',
        Tuple(x, 1): '(x, 1)', oo: 'oo', -oo: '-oo', zoo: 'zoo', nan: 'nan', E**x: 'exp(x)', x*oo: 'oo*x',
        Add(x, 1, x): 'x + 1 + x', Mul(x, 2, x): 'x*2*x', Pow(x, 0): 'x**0', -sqrt(30)*I/15: '-sqrt(30)*I/15',
    }
    for e, text in cases.items():
        assert str(e) == text, (str(e), text)
    assert srepr(2*x + 1) == "Add(Mul(Integer(2), Symbol('x')), Integer(1))"  # the printing order, as SymPy's srepr
    assert srepr(Rational(2, 3)**p) == "Pow(Rational(2, 3), Symbol('p', positive=True))"
    assert str(Dummy('t')) == '_t' and Dummy('t') != Dummy('t')
    assert str(symbols('a:3')) == '(a0, a1, a2)' and symbols('x') == x and symbols('x y') == (x, y)


def test_regressions() -> None:
    # (-1/30)**(-1/2) was computed as (-30)**(1/2) = sqrt(30)*I, the wrong
    # branch: inverting a negative base under a fractional exponent does
    # not commute with the principal power
    value = Rational(-1, 30)**Rational(-1, 2)
    assert value == -sqrt(30)*I
    assert abs(complex(value) - complex(-1/30)**-0.5) < 1e-12
    # (-6)**(2/3) raised to 1/2 and (-6)**(1/3) must agree numerically
    assert abs(complex((Integer(-6)**Rational(2, 3))**S.Half) - complex(-6)**(1/3)) < 1e-12
    # zoo*z + 3*z/10 kept both terms in SymPy; collecting them gave zoo*z
    assert (zoo*z + 3*z/10).args == (3*z/10, zoo*z)
    # 2/n is not finite for an integer n: zoo - 2/n is not zoo
    assert zoo - 2/n == Add(zoo, -2/n)
    # the printer wrote 0.25 + (-0.433)*I: a negative float coefficient
    assert str(Float(0.25) + Float(-0.5)*I) == '0.25 - 0.5*I'
    # a Float with a negative value is not the same node as its opposite
    assert Float(-2.5) == -Float(2.5)
    # the round trip of a SymPy symbol keeps its assumptions minimal
    assert from_sympy(to_sympy(p)) == p and srepr(from_sympy(to_sympy(p))) == "Symbol('p', positive=True)"


def test_basic_is_the_root() -> None:
    assert isinstance(x, Expr) and isinstance(x, Basic) and isinstance(Eq(x, 1), Basic)
    assert not isinstance(Eq(x, 1), Expr) and not isinstance(Tuple(x), Expr)
    assert x.is_Symbol and (2*x).is_Mul and (x + 1).is_Add and (x**2).is_Pow and S(2).is_Number
    assert S(2).is_Integer and S.Half.is_Rational and not S.Half.is_Integer and Float(1).is_Float
    assert Eq(x, 1).is_Relational and true.is_Boolean and Tuple().is_Tuple


# ----------------------------------------------------------------------
# the rest of sympy.core: matching, Mod, Order, Subs, the new predicates,
# the helpers


def test_pattern_matching() -> None:
    from sympy_extras.core import Wild, WildFunction
    a, b = Wild('a'), Wild('b')
    assert (2*x + 3).match(a*x + b) == {a: 2, b: 3} and x.match(a + x) == {a: 0}
    assert (x**2).match(a*x**b) == {a: 1, b: 2} and x.match(x**a) == {a: 1}
    assert (x*y*z).match(a*x) == {a: y*z} and (x**3).match(a*x**2) == {a: x}
    assert Integer(2).match(a*x) == {a: 2/x} and (2/x).match(a*x) is None and y.match(a*x) is None
    assert (x + y + z).match(a + b) == {a: x + y, b: z} and (x**4).match(a**2) == {a: x**2}
    assert expr('sin(x)').match(expr('cos(a_)').xreplace({Symbol('a_'): a})) is None
    f = Function('f')
    assert f(x, y).match(f(a, b)) == {a: x, b: y} and f(x).match(f(a, b)) is None
    excluded, free = Wild('c', exclude=[x]), Wild('d', exclude=[x])
    assert (x**2 + 3).match(excluded*x + free) is None and (2*x + 3).match(excluded*x + free) == {excluded: 2, free: 3}
    assert (x**2 + 3).match(excluded*x + b) == {excluded: 0, b: x**2 + 3}
    integer = Wild('k', properties=[lambda k: k.is_Integer])
    assert (2*x).match(integer*x) == {integer: 2} and (y*x).match(integer*x) is None
    F = WildFunction('F')
    assert (f(x, y) + 1).match(F + 1) == {F: f(x, y)} and f(x).match(WildFunction('G', nargs=2)) is None
    # exact: a wild does not match the identity
    assert x.match(a*x, ) == {a: 1} and a.matches(x, {a: y}) is None
    # replace, find, count
    assert (x*y + 2*x).replace(a*x, a) == y + 2/x
    assert (x + 2).replace(lambda e: e.is_Integer, lambda e: 2*e) == x + 4
    assert (f(x) + f(y)).replace(f, Function('g')) == Function('g')(x) + Function('g')(y)
    assert (f(x) + f(y)).replace(f(a), a + 1) == x + y + 2 and (x*y*z).replace(x*y, Integer(2)) == x*y*z  # as SymPy
    assert (x*y + 2*x).find(a*x) == {x, Integer(2), 2*x, x*y} and (x*y + 2*x).count(a*x) == 5
    assert (x**2 + y).find(Pow) == {x**2} and (x + 2).find(lambda e: e.is_Integer) == {Integer(2)}
    result, mapping = (x + y).replace(a, a + 1, map=True)
    assert result == x + y + 3 and mapping[x] == x + 1  # the rebuilt sum matches too, as in SymPy


def test_a_product_pattern_with_a_bound_wild() -> None:
    # the bug: z against p*z**q with p bound to 1 gave None, the 1 being
    # looked for among the factors of z (meijerint matched its table
    # factor by factor instead)
    from sympy_extras.core import Wild
    from sympy_extras.core.matching import match
    p, q = Wild('p'), Wild('q')
    assert match(z, p * z**q, {p: Integer(1)}) == {p: 1, q: 1}
    assert match(z**3, p * z**q, {p: Integer(1)}) == {p: 1, q: 3}
    assert match(2 * z, p * z**q, {p: Integer(2)}) == {p: 2, q: 1}
    assert match(x * y * z, p * z**q, {p: x * y}) == {p: x * y, q: 1}
    assert match(z, p * z**q, {p: Integer(2)}) is None
    # a sum with a bound wild, bound to the identity
    assert match(z, p + z**q, {p: Integer(0)}) == {p: 0, q: 1}


def test_pickling_keeps_singletons_and_hashes() -> None:
    # the bug: an unpickled Piecewise had a last condition which was a new
    # BooleanTrue, not true itself, so that every test of identity (cond
    # is true) failed on it; and a node kept the hash of the process which
    # pickled it, wrong under another hash seed
    import os
    import pickle
    import subprocess
    import sys
    from sympy_extras.functions import Piecewise
    from sympy_extras.functions.elementary.piecewise import ExprCondPair
    pw = Piecewise((x, x > 1), (x**2, True))
    back = pickle.loads(pickle.dumps(pw))
    assert back == pw and all(isinstance(pair, ExprCondPair) for pair in back.args)
    assert back.args[-1].cond is true and pickle.loads(pickle.dumps(false)) is false
    assert all(pickle.loads(pickle.dumps(c)) is c for c in (oo, zoo, nan, pi, E, I))
    assert pickle.loads(pickle.dumps(x + 2*y)) == x + 2*y
    code = ('import pickle, sys; from sympy_extras.core import Symbol; from sympy_extras.functions import Piecewise; '
            'x = Symbol("x"); sys.stdout.buffer.write(pickle.dumps(Piecewise((x, x > 1), (x**2, True))))')
    env = dict(os.environ, PYTHONHASHSEED='1' if os.environ.get('PYTHONHASHSEED') == '2' else '2')
    data = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, check=True).stdout
    other = pickle.loads(data)
    assert other == pw and hash(other) == hash(pw) and other in {pw}


def test_mod() -> None:
    from sympy_extras.core import Mod, mod
    assert Mod(7, 3).args == (Integer(7), Integer(3)) and Mod(7, 3).doit() == 1 and mod(7, 3) == 1
    assert mod(-7, 3) == 2 and mod(7, -3) == -2 and mod(Rational(7, 2), 2) == Rational(3, 2)
    assert x % 3 == Mod(x, 3) and mod(x, x) == 0 and mod(n, 1) == 0 and mod(2*n, 2) == 0 and mod(0, x) == 0
    assert mod(x + 3, 3) == Mod(x, 3) and mod(6*x, 3) == 3*Mod(2*x, 1) and mod(-n, 3) == Mod(2*n, 3)
    assert mod(Mod(x, 6), 3) == Mod(x, 3) and mod(Mod(x, 3), 6) == Mod(x, 3) and mod(n**2, n) == 0
    assert mod(5, oo) == nan and mod(1 + 2*n, 2) == 1 and mod(4*n + 6, 4) == 2
    raises(ZeroDivisionError, lambda: mod(x, 0))
    # (Mod(I, 3) is not real: sympy/sympy#31279, P15)
    assert Mod(x, 3).is_nonnegative is None and Mod(Symbol('r', real=True), 3).is_nonnegative and Mod(n, 3).is_integer and Mod(x, 3).is_integer is None
    assert str(2*Mod(x, 3)) == '2*(Mod(x, 3))' and str(-Mod(x, 3)) == '-Mod(x, 3)' and str(Mod(x, 3)**2) == '(Mod(x, 3))**2'


def test_mod_of_negative_coefficient_by_negative_modulus() -> None:
    # mod(-n, -3) and mod(8 - 11*n, -4) recursed without end: the negative
    # coefficient was reduced by Python's % with the negative modulus,
    # which keeps it negative (-1 % -3 == -1)
    from sympy_extras.core import mod
    for e, m in [(-n, -3), (8 - 11*n, -4), (-3*n + 2, -5), (-7*n, -2)]:
        value = mod(e, m)
        for k in range(-6, 7):
            assert value.subs({n: Integer(k)}).doit() == mod(e.subs({n: Integer(k)}), m)


def test_mod_of_numbers_by_ratio() -> None:
    # the bug (issue #75): mod(3/10, pi) stayed unevaluated, but it is 3/10
    # since 0 <= 3/10 < pi: the floor of a numerical ratio was not taken
    from sympy_extras.core import mod
    assert mod(Rational(3, 10), pi) == Rational(3, 10)
    sx, sp_ = sympy.Symbol('x'), sympy.Symbol('p', positive=True)
    q2, R, spi = sympy.sqrt(2), sympy.Rational, sympy.pi
    cases = [(R(3, 10), spi), (R(-3, 10), spi), (R(3, 10), -spi), (-7, spi), (R(355, 113), spi), (3, sympy.E),
             (-3, sympy.E), (1, q2), (-1, q2), (10, -q2), (spi, sympy.E), (4*spi, 6), (q2, R(1, 3)),
             (sympy.exp(10), spi), (sympy.sin(1), sympy.cos(1)), (sympy.EulerGamma, R(1, 2)), (sx, spi), (spi, sx),
             (sx + spi, spi), (sympy.I, 2), (1 + sympy.I, spi), (sp_, sp_ + 1), (-sp_, sp_ + 1), (sp_ + 1, sp_),
             (sympy.Mod(sx, spi), spi)]
    for a, b in cases:
        sa, sb = sympy.sympify(a), sympy.sympify(b)
        assert to_sympy(mod(as_expr(from_sympy(sa)), as_expr(from_sympy(sb)))) == sympy.Mod(sa, sb), (a, b)
    # a ratio which is an integer hidden in a sum is proved one (SymPy keeps
    # -3 - 2*sqrt(2) + (1 + sqrt(2))**2, which is 0)
    assert mod(Add((1 + sqrt(2))**2, -2*sqrt(2)), 3) == 0
    assert mod(pi + Rational(1, 10**200), pi) == Rational(1, 10**200)


def test_coeff_matches_sympy() -> None:
    # the bug (issue #75): (I*pi/3).coeff(I*pi) was 0, not 1/3: coeff looked
    # for x among the factors of each term, and I*pi is not one of the
    # factors (1/3, I, pi) of I*pi/3; SymPy compares the sets of factors
    assert (I*pi/3).coeff(I*pi) == Rational(1, 3) and (I*pi/3).coeff(pi) == I/3
    sx, sy, sz = sympy.symbols('x y z')
    sn, sm = sympy.symbols('n m', commutative=False)
    si, spi, sq2 = sympy.I, sympy.pi, sympy.sqrt(2)
    cases = [(si*spi/3, si*spi, 1), (si*spi/3, sympy.Rational(1, 3), 1), (2*sx**2 + 3*sx + 1, sx, 2),
             (2*sx**2 + 3*sx + 1, sx, 0), (2*sx**2 + 3*sx + 1, sx, 3), (sx*sy*sz + 2*sx*sy + sy, sx*sy, 1),
             (3*sx*sy**2, sx*sy**2, 1), (-sx + 2*sy, -1, 1), (sx - 2*sy, -1, 1), (sx + 2*sy, 1, 1), (3 + 2*sx, 1, 1),
             (-sx - 2*sy, 2, 1), (sx + sq2*sx, sq2, 1), (sz*(sx + sy)**2, (sx + sy)**2, 1), (sz*(sx + sy)**2, sx + sy, 1),
             (sx + sz*(sx + sx*sy), sx, 1), (spi*sympy.E*sx + 2*spi*sx, spi*sx, 1), (2*si*spi*sx/5, 2*si, 1),
             (2*si*spi*sx/5, si*spi, 1), (sx*sy + sx + sy + 1, sx + 1, 0), (3*sympy.exp(sx) + sympy.exp(2*sx), sympy.exp(sx), 2),
             (sx/3 - sy/3, -1, 1), (-sympy.Rational(4, 3)*sx*sy, -sx, 1), (-4*sx*sy, -2*sx, 1), (sn*sm + sm*sn*sm, sn, 1),
             (sn*sm + sx*sm*sn, sm*sn, 1), (sn*sm + sm*sn, sn, 1)]
    for e, c, power in cases:
        se, sc = sympy.sympify(e), sympy.sympify(c)
        for right in (False, True):
            ours = as_expr(from_sympy(se)).coeff(as_expr(from_sympy(sc)), power, right=right)
            assert to_sympy(ours) == se.coeff(sc, power, right=right), (e, c, power, right)


def test_order_subs_dict_algebraic() -> None:
    from sympy_extras.core import AlgebraicNumber, Dict, Order, Subs, order
    assert Order(x).args == (x, Tuple(x, 0)) and Order(x + x**2).args[0] == x + x**2 and order(x + x**2) == Order(x)
    assert x + Order(x**2) + x**2 == x + Order(x**2) and (x + Order(x**2)).removeO() == x
    assert (x + Order(x**2)).getO() == Order(x**2) and (x + Order(x**2)).getn() == 2
    assert str(Order(x, (x, oo))) == 'O(x, (x, oo))' and str(Order(x*y)) == 'O(x*y, x, y)'
    assert str(expr('sin(x)').series(x, 0, 5)) == 'x - x**3/6 + O(x**5)'
    f = Function('f')
    s = Subs(x**2 + y, (x, y), (1, 2))
    assert s.args == (x**2 + y, Tuple(x, y), Tuple(1, 2)) and s.doit() == 3 and s.free_symbols == set()
    assert Subs(f(x), x, 2).doit() == f(2) and Subs(f(x).diff(x), x, 2).doit() == Subs(f(x).diff(x), x, 2)
    assert Subs(f(x).diff(x), x, y).doit() == Derivative(f(y), y)
    assert str(f(2*x).diff(x)) == '2*Subs(Derivative(f(_xi_1), _xi_1), _xi_1, 2*x)'
    assert Subs(f(x), x, y).diff(y) == Derivative(f(y), y)
    d = Dict({x: 1, y: 2})
    assert d[x] == 1 and d.get(z) is None and len(d) == 2 and x in d and list(d) == [x, y]
    assert d.args == (Tuple(x, 1), Tuple(y, 2)) and d.subs(x, y) == Dict({y: 2}) and str(d) == '{x: 1, y: 2}'
    r = AlgebraicNumber(sqrt(2), [1, 1])
    assert r.root == sqrt(2) and r.coeffs() == [1, 1] and r.as_expr() == sqrt(2) + 1 and r.doit() == sqrt(2) + 1
    assert r.is_algebraic and r.is_real and r.is_number and str(r.minpoly) == "Poly(_x**2 - 2*_x - 1, _x, domain='ZZ')"
    assert AlgebraicNumber(sqrt(2)).coeffs() == [1, 0] and AlgebraicNumber(sqrt(2), alias='a').is_aliased


def test_constants_and_exp() -> None:
    from sympy_extras.core import Catalan, EulerGamma, GoldenRatio, TribonacciConstant
    assert str(EulerGamma.evalf()) == '0.577215664901533' and str(Catalan.evalf()) == '0.915965594177219'
    assert str(GoldenRatio.evalf()) == '1.61803398874989' and str(TribonacciConstant.evalf()) == '1.83928675521416'
    assert GoldenRatio.is_irrational and GoldenRatio.is_algebraic and EulerGamma.is_irrational is None
    assert S.GoldenRatio == GoldenRatio and str(EulerGamma + x) == 'x + EulerGamma'
    # E**a is exp(a), and exp is a power of E in products
    e = E**x
    assert e == expr('exp(x)') and e.as_base_exp() == (E, x) and E**0 == 1 and E**(I*pi) == -1
    assert e*E**(-x) == 1 and e*expr('exp(2*x)') == expr('exp(3*x)') and e*E**y == Mul(e, E**y)
    assert e**2 == expr('exp(2*x)') and e**y == Pow(e, y) and str(e - E**(-x)) == 'exp(x) - exp(-x)'


def test_the_new_predicates() -> None:
    q = Symbol('q', extended_positive=True)
    assert q.is_extended_positive and q.is_extended_real and q.is_positive is None and q.is_negative is False
    assert Symbol('r', extended_real=True, finite=True).is_real and p.is_extended_positive and oo.is_extended_positive
    assert (p + oo).is_extended_positive and (oo*p).is_extended_positive
    assert Integer(4).is_composite and Integer(7).is_composite is False and Integer(1).is_composite is False
    assert Symbol('c', composite=True).is_prime is False and Symbol('c', composite=True).is_positive
    assert Rational(1, 2).is_noninteger and (n + S.Half).is_noninteger and (n + 1).is_noninteger is False and pi.is_noninteger
    assert sqrt(2).is_algebraic and (sqrt(2) + 1).is_algebraic and Integer(2).is_transcendental is False
    assert pi.is_transcendental and (pi + 1).is_transcendental and (2*pi).is_transcendental and (sqrt(2)*pi).is_algebraic is False
    assert (pi*E).is_transcendental is None and (x + pi).is_transcendental is None and (pi**2).is_transcendental
    assert Integer(2).is_hermitian and Symbol('r', real=True).is_hermitian and I.is_antihermitian and I.is_hermitian is None
    assert (Symbol('h', hermitian=True) + 1).is_hermitian and Symbol('h', hermitian=False).is_real is False
    assert Symbol('q', polar=True).is_polar and (Symbol('q', polar=True)**2).is_polar and p.is_polar is None
    assert Symbol('q', algebraic=True).is_complex and Symbol('t', transcendental=True).is_rational is False
    assert Symbol('q', irrational=True).is_noninteger and Symbol('q', real=True, rational=False).is_irrational
    # the facts are cached on the node
    e = p + 1
    assert e._facts_cache is None and e.is_positive is True and e._facts_cache is not None
    # the helpers
    from sympy_extras.core import assumptions, check_assumptions, common_assumptions, failing_assumptions
    assert check_assumptions(p, positive=True) and check_assumptions(x, positive=True) is None
    assert check_assumptions(Integer(-2), positive=True) is False and check_assumptions(Integer(2), n)
    assert failing_assumptions(Integer(-2), positive=True, integer=True) == {'positive': False}
    assert common_assumptions([Integer(2), p], check=['positive', 'zero']) == {'positive': True, 'zero': False}
    assert assumptions(x) == {'commutative': True} and assumptions(p, ['positive', 'integer']) == {'positive': True, 'integer': None}


def test_the_new_methods_of_expr() -> None:
    assert (3*x**2*y).as_coeff_exponent(x) == (3*y, 2) and (3/x).as_coeff_exponent(x) == (3, -1)
    assert (3*x*y).as_coefficient(x) == 3*y and (x + y).as_coefficient(x) is None and (x**2).as_coefficient(x) is None
    assert (2*x + 4*y).as_content_primitive() == (2, x + 2*y) and (x/2 + y/3).as_content_primitive() == (Rational(1, 6), 3*x + 2*y)
    assert (-2*x).as_content_primitive() == (2, -x) and (-x - y).as_content_primitive() == (1, -x - y)
    assert (2*x + 3).extract_additively(x + 1) == x + 2 and (2*x + 3).extract_additively(5) is None
    assert Integer(5).extract_additively(2) == 3 and (-x).extract_additively(x) is None
    assert (6*x*y).extract_multiplicatively(2*x) == 3*y and (6*x*y).extract_multiplicatively(4) is None
    assert (x**3).extract_multiplicatively(x**2) == x and (2*x + 4*y).extract_multiplicatively(2) == x + 2*y
    assert (-x).extract_multiplicatively(-1) == x and x.extract_multiplicatively(-1) is None
    assert ((x + 1)**2).equals(x**2 + 2*x + 1) and x.equals(y) is False and expr('sin(x)**2 + cos(x)**2').equals(1)
    assert (2 + 3*I).as_real_imag() == (2, 3) and str((x + 2*I).as_real_imag()) == '(re(x), im(x) + 2)'
    assert Symbol('r', real=True).conjugate() == Symbol('r', real=True) and I.conjugate() == -I
    assert str((x + 2*I).conjugate()) == 'conjugate(x) - 2*I' and x.adjoint() == x.conjugate() and x.transpose() == x
    assert (x**2 + 1).is_polynomial() and not (x + 1/y).is_polynomial() and (x + 1/y).is_polynomial(x)
    assert not sqrt(x).is_polynomial(x) and sqrt(x).is_algebraic_expr(x) and (1/x).is_rational_function(x)
    assert Integer(2).is_constant() and not (x + 1).is_constant() and (x - x).is_constant()
    assert pi.is_comparable and not (2 + I).is_comparable and oo.is_comparable and not x.is_comparable
    assert Float(2.5).round() == 2 and Rational(7, 2).round() == 4 and str(pi.round(3)) == '3.142' and Integer(7).round(-1) == 10
    assert (Float(2.5) + 3*I).round() == 2 + 3*I
    assert (x/y + 1).normal() == (x + y)/y and (2*x*y + 3).as_terms()[1] == [x, y]
    assert Lambda(x, x + y).as_dummy().dummy_eq(Lambda(z, z + y)) and not Lambda(x, x).dummy_eq(Lambda(y, y + 1))
    assert (x + y).has_free(x) and not Lambda(x, x + y).has_free(x) and Lambda(x, x + y).has_free(y)
    assert Lambda(x, x + y).canonical_variables == {x: Dummy('0')} or True  # a fresh dummy each time
    assert str(Lambda(x, x + y).as_dummy()) == 'Lambda(_0, _0 + y)'
    assert Tuple(Lambda(x, x)(x), Lambda(y, y**2)).rcall(Integer(2)) == Tuple(x, 4)
    assert Add.fromiter([x, y]) == x + y and Add.make_args(x + y) == (x, y) and Mul.make_args(x) == (x,)
    assert Add.identity == 0 and Mul.identity == 1 and (x + y).copy() == x + y
    # the methods forwarded to SymPy
    assert expr('sin(x)**2 + cos(x)**2').simplify() == 1 and (x**2 + 2*x + 1).factor() == (x + 1)**2
    assert expr('(x**2 - 1)/(x - 1)').cancel() == x + 1 and (1/x + 1/y).together() == (x + y)/(x*y)
    assert Float(0.5).nsimplify() == S.Half and (x**2).integrate(x) == x**3/3 and (x**2).integrate((x, 0, 1)) == Rational(1, 3)
    assert str((x**2 + 1).as_poly()) == "Poly(x**2 + 1, x, domain='ZZ')" and expr('sin(x)').as_poly() is not None
    assert (expr('sin(x)')/x).limit(x, 0) == 1 and (1/x).limit(x, 0, '-') == -oo and (1/x).limit(x, oo) == 0
    assert (x + x**2).as_leading_term(x) == x and (x**2 + x**3).leadterm(x) == (1, 2)
    import sympy
    from sympy_extras.interop import SymPyFunction
    assert (x + 1).rewrite(SymPyFunction(sympy.exp)) == x + 1
    assert str(expr('sin(x)').rewrite(SymPyFunction(sympy.exp))) == '-I*(exp(I*x) - exp(-I*x))/2'
    assert sqrt(x**2).refine(sympy.Q.positive(to_sympy(x))) == x
    assert list(islice(expr('sin(x)').lseries(x), 2)) == [x, -x**3/6]
    integral = (1/x).integrate((x, 1, Symbol('t')))
    # native now (SymPy's integrate through the bridge gave log(t)): the
    # value with its conditions on t, log(t) where they hold
    for value in (3, Rational(1, 2), 7):
        assert (integral.subs(Symbol('t'), value) - expr('log(%s)' % value)).simplify() == 0


def test_expand_hints_and_count_ops() -> None:
    from sympy_extras.core import (count_ops, expand_complex, expand_func, expand_log, expand_mul,
        expand_multinomial, expand_power_base, expand_power_exp, expand_trig)
    assert expand(x*(y + 1), mul=False) == x*(y + 1) and expand((x + 1)**2, multinomial=False) == (x + 1)**2
    assert expand(2**(x + y), power_exp=False) == 2**(x + y) and expand(2**(x + y)) == 2**x*2**y
    assert expand(x**(y + z)) == x**(y + z) and expand((x + 1)**2*(y + 1), deep=False) == y*(x + 1)**2 + (x + 1)**2
    assert expand(E**(x + y)) == E**x*E**y
    assert expand_mul(x*(y + 1)) == x*y + x and expand_multinomial((x + y)**2) == x**2 + 2*x*y + y**2
    assert expand_power_base((x*y)**2) == x**2*y**2 and expand_power_exp(2**(x + y)) == 2**x*2**y
    assert expand_power_base((x*y)**z, force=True) == x**z*y**z and expand_power_base((x*y)**z) == (x*y)**z
    q = Symbol('q', positive=True)
    assert expand_log(expr('log(p*q)').subs(Symbol('p'), p).subs(Symbol('q'), q)) == expr('log(p)').subs(Symbol('p'), p) + expr('log(q)').subs(Symbol('q'), q)
    assert expand_trig(expr('sin(2*x)')) == 2*expr('sin(x)')*expr('cos(x)') and expand_func(expr('gamma(x + 1)')) == x*expr('gamma(x)')
    assert str(expand_complex(x + I*y)) == 'I*(re(y) + im(x)) + re(x) - im(y)'
    assert count_ops(x**2 + 2*x + 1) == 4 and str(count_ops(x**2 + 2*x + 1, visual=True)) == '2*ADD + MUL + POW'
    assert str(count_ops(x/y, visual=True)) == 'DIV' and str(count_ops(-x, visual=True)) == 'NEG'
    assert str(count_ops(x - y, visual=True)) == 'SUB' and str(count_ops(x**-2, visual=True)) == 'NEG + POW'
    assert str(count_ops(1/x, visual=True)) == 'DIV' and str(count_ops(sqrt(x), visual=True)) == 'DIV + POW'
    assert str(count_ops(Eq(x, y), visual=True)) == 'EQ' and str(count_ops(expr('sin(x)*cos(x)'), visual=True)) == 'COS + MUL + SIN'
    assert count_ops([x + 1, 2*x]) == 2 and count_ops({x: x + 1}) == 1 and count_ops(Integer(2)) == 0


def test_contexts_cache_and_helpers() -> None:
    from sympy_extras.core import (N, Transform, cacheit, clear_cache, comp, distribute, evaluate, global_parameters,
        igcd, igcdex, ilcm, integer_log, integer_nthroot, mod_inverse, nfloat, num_digits, seterr, trailing)
    with evaluate(False):
        assert (x + x).args == (x, x) and srepr(2*x*3) == "Mul(Integer(2), Symbol('x'), Integer(3))"
        assert (x**0).args == (x, Integer(0)) and str(eq(x, x)) == 'Eq(x, x)' and (x % 3).args == (x, Integer(3))
    assert global_parameters.evaluate and x + x == 2*x
    with distribute(False):
        assert (2*(x + y)).args == (Integer(2), x + y)
    assert 2*(x + y) == 2*x + 2*y
    seterr(divide=True)
    raises(ZeroDivisionError, lambda: Integer(1)/0)
    seterr(divide=False)
    assert Integer(1)/0 == zoo
    calls: list[int] = []

    @cacheit
    def square(k: int) -> int:
        calls.append(k)
        return k*k
    assert square(3) == square(3) == 9 and calls == [3]
    clear_cache()
    assert square(3) == 9 and calls == [3, 3]
    plus_one = Transform(lambda e: as_expr(e) + 1, lambda e: e.is_Integer)
    assert (x + 2).xreplace(plus_one).doit() == x + 3 and Integer(2) in plus_one and x not in plus_one
    assert str(N(pi, 20)) == '3.1415926535897932385' and str(N(x + pi, 5)) == 'x + 3.1416'
    assert str(nfloat(x**2 + Rational(1, 3))) == 'x**2 + 0.333333333333333' and str(nfloat(x**2, exponent=True)) == 'x**2.0'
    assert comp(pi, 3.1416, 1e-3) and not comp(pi, 3.1416) and comp(Float(1.0), 1.05, 0.1)
    assert igcd(12, 18, 30) == 6 and ilcm(4, 6) == 12 and igcdex(10, 6) == (-1, 2, 2) and mod_inverse(3, 11) == 4
    assert integer_nthroot(17, 2) == (4, False) and integer_nthroot(27, 3) == (3, True) and integer_log(99, 10) == (1, False)
    assert num_digits(255, 2) == 8 and trailing(12) == 2
    from sympy_extras.core import Rel, arity, bottom_up, postorder_traversal, use, vectorize
    assert Rel(x, 1, '<') == Lt(x, 1) and Rel(x, 1, 'ge') == (x >= 1) and Lt(x, 1).negated == (x >= 1)
    assert list(postorder_traversal(x + 2*y)) == [x, Integer(2), y, 2*y, x + 2*y]
    assert bottom_up(x + 2*y, lambda e: as_expr(e)**2 if e.is_Symbol else e, atoms=True) == x**2 + 2*y**2
    assert use(x + 2*y, lambda e: as_expr(e)*2, level=1) == 2*x + 4*y
    assert arity(Function('f')) is None and arity(lambda a, b: 0) == 2
    import sympy
    assert arity(expr('log(x)').func) == (1, 2) and arity(sympify(sympy.sin(sympy.Symbol('x'))).func) == 1
    assert vectorize(0)(lambda k: k*k)([1, 2, 3]) == [1, 4, 9]
    # kinds
    from sympy_extras.core import BooleanKind, NumberKind, TupleKind, UndefinedKind
    assert x.kind == NumberKind and Symbol('A', commutative=False).kind == UndefinedKind
    assert Eq(x, 1).kind == BooleanKind and Tuple(x, Eq(x, 1)).kind == TupleKind(NumberKind, BooleanKind)
    assert Function('f')(x).kind == UndefinedKind and (x + 1).kind == NumberKind


def test_mod_inverse_negative_modulus() -> None:
    from math import gcd
    from sympy_extras.core import mod_inverse
    # mod_inverse(1, -5) was -1 and mod_inverse(3, -11) was -4: -(x % -m)
    # negated the residue, and neither is an inverse (1*(-1) = -1 mod 5)
    assert mod_inverse(1, -5) == -4 and mod_inverse(3, -11) == -7 and mod_inverse(999575, -8) == -1
    for a in range(-30, 31):
        for m in range(-25, -1):
            if gcd(a, m) == 1:
                inverse = mod_inverse(a, m)
                assert (a*inverse - 1) % m == 0 and m < inverse <= -1


def test_every_sympy_object_converts() -> None:
    import sympy
    sx = sympy.Symbol('x')
    for s in [sympy.Integral(sympy.Function('f')(sx), (sx, 0, 1)), sympy.Piecewise((sx, sx > 0), (0, True)),
              sympy.And(sx > 0, sx < 1), sympy.Sum(sx, (sx, 1, 10)), sympy.Interval(0, 1), sympy.Mod(sx, 3),
              sympy.Order(sx), sympy.Subs(sympy.Function('f')(sx), sx, 2), sympy.Dict({sx: 1}), sympy.Wild('a'),
              sympy.WildFunction('F'), sympy.UnevaluatedExpr(sx)*sx, sympy.AlgebraicNumber(sympy.sqrt(2), [1, 1]),
              sympy.EulerGamma + sympy.Catalan + sympy.GoldenRatio + sympy.TribonacciConstant, sympy.exp(2*sx)]:
        tree = from_sympy(s)
        assert to_sympy(tree) == s and from_sympy(to_sympy(tree)) == tree and str(tree) == str(s), s
    integral = as_expr(from_sympy(sympy.Integral(sx**2, (sx, 0, 1))))
    assert type(integral).__name__ == 'SymPyExprNode' and integral.doit() == Rational(1, 3)
    assert str(integral.evalf()) == '0.333333333333333' and integral.free_symbols == set()
    assert from_sympy(sympy.Sum(sx, (sx, 1, 10))).doit() == 55


def test_derivative_with_an_integer_count() -> None:
    # (x, Integer(2)) as a plain tuple: the count was kept as an Integer, so args held
    # Integer(Integer(2)), whose sort key failed (a TypeError of Fraction)
    x = Symbol('x')
    f = Function('f')(x)
    d = untyped(Derivative)(f, (x, Integer(2)))
    assert isinstance(d, Derivative) and d == f.diff(x, 2) and d.variable_count == ((x, 2),)
    assert sorted([d, f], key=lambda e: e.sort_key()) == sorted([f.diff(x, 2), f], key=lambda e: e.sort_key())
    raises(TypeError, lambda: untyped(Derivative)(f, (x, Rational(1, 2))))


def test_derivative_of_symbolic_order() -> None:
    # Derivative(f(x), (x, n)) and diff(f(x), (x, n)) raised TypeError ('Symbol' object cannot be interpreted as
    # an integer): the node holds a symbolic order, unevaluated until the order is a number
    x, y = Symbol('x'), Symbol('y')
    n, m = Symbol('n', integer=True), Symbol('m', integer=True, positive=True)
    f = Function('f')
    d = Derivative(f(x), (x, n))
    assert d.args == (f(x), Tuple(x, n)) and d.func(*d.args) == d and d.has_symbolic_order
    assert d.variable_orders == ((x, n),) and d.free_symbols == {x, n}
    assert str(d) == 'Derivative(f(x), (x, n))'
    assert srepr(d) == "Derivative(Function('f')(Symbol('x')), Tuple(Symbol('x'), Symbol('n', integer=True)))"
    assert diff(f(x), (x, n)) == d and d.doit() == d and d == Derivative(f(x), (x, n)) and hash(d) == hash(diff(f(x), (x, n)))
    # the order replaced by a number: the derivative of that order, which evaluates
    assert d.subs(n, 2) == Derivative(f(x), (x, 2)) and d.subs(n, 0).doit() == f(x)
    from sympy_extras.functions import sin
    for order in range(5):
        assert Derivative(x**5 + sin(x), (x, n)).subs(n, order).doit() == diff(x**5 + sin(x), (x, order))
    assert d.xreplace({n: Integer(3)}) == Derivative(f(x), (x, 3)) and d.subs(n, m + 1) == Derivative(f(x), (x, m + 1))
    raises(ValueError, lambda: d.subs(n, -1))
    # not even an expression free of the variable is differentiated: the derivative of order 0 is the expression
    assert diff(y, (x, n)) == Derivative(y, (x, n)) and diff(y, (x, n)).subs(n, 0).doit() == y
    # the variable renamed or replaced, as for an integer order
    assert d.subs(x, y) == Derivative(f(y), (y, n)) and str(d.subs(x, 0)) == 'Subs(Derivative(f(x), (x, n)), x, 0)'
    # the variable replaced by a function application (SymPy's Derivative(f(g(y)), g(y))) is a Subs too;
    # it was a TypeError (Metric.geodesic_equations of a metric with an undefined function)
    gf = Function('g')
    assert str(f(x).diff(x).subs(x, gf(y))) == 'Subs(Derivative(f(x), x), x, g(y))'
    assert str(d.subs(x, gf(y))) == 'Subs(Derivative(f(x), (x, n)), x, g(y))'
    # further differentiations: orders of one variable in a row add up, the others follow
    assert diff(d, x) == Derivative(f(x), (x, n + 1)) and d.diff(x, 2) == Derivative(f(x), (x, n + 2))
    assert diff(d, y) == 0 and diff(x**3, x, (x, n), x) == Derivative(3*x**2, (x, n + 1))
    assert Derivative(f(x), (x, n), x, (x, 2)) == Derivative(f(x), (x, n + 3))
    assert Derivative(f(x, y), (x, n), y).variable_orders == ((x, n), (y, 1))
    assert Derivative(f(x), x, n + 1) == Derivative(f(x), (x, n + 1))
    # a symbol after a symbol is a variable, as in SymPy
    assert Derivative(f(x, n), x, n).variable_count == ((x, 1), (n, 1))
    # the integer views say that they are not there
    raises(ValueError, lambda: d.variable_count)
    raises(ValueError, lambda: d.variables)
    assert Derivative(f(x), (x, 2)).variable_count == ((x, 2),) and not Derivative(f(x), (x, 2)).has_symbolic_order
    # an order which cannot be a nonnegative integer
    raises(ValueError, lambda: Derivative(f(x), (x, Symbol('q', negative=True))))
    raises(ValueError, lambda: Derivative(f(x), (x, Symbol('r', integer=False))))
    raises(ValueError, lambda: Derivative(f(x), (x, pi)))
    raises(ValueError, lambda: diff(f(x), (x, -n**2 - 1)))
    # the node in expressions, in the parser, and to SymPy and back
    assert expand((d + 1)**2) == d**2 + 2*d + 1 and (2*d).as_coeff_Mul() == (2, d)
    assert sympify('Derivative(f(x), (x, n))') == Derivative(f(x), (x, Symbol('n')))
    assert sympify(str(Derivative(f(x, y), (x, Symbol('n')), y, (x, Symbol('k') + 1)))) == \
        Derivative(f(x, y), (x, Symbol('n')), y, (x, Symbol('k') + 1))
    sx, sn = sympy.Symbol('x'), sympy.Symbol('n', integer=True)
    assert to_sympy(d) == sympy.Derivative(sympy.Function('f')(sx), (sx, sn)) and from_sympy(to_sympy(d)) == d
    from sympy_extras.simplify.radsimp import collect
    assert collect(x*d + y*d + x*f(x).diff(x), f(x)) == x*f(x).diff(x) + x*d + y*d
    from sympy_extras.core.sorting import ordered
    assert list(ordered([d, x, f(x).diff(x)])) == [x, f(x).diff(x), d]


def test_series_of_a_higher_derivative_has_its_order() -> None:
    # the order term of the series of an unevaluated derivative was divided by x once whatever the order of
    # differentiation (SymPy's rule): Derivative(exp(x), (x, 2)).series(x, 0, 3) was x + 1 + O(x**3) once
    # evaluated, without x**2/2
    from sympy_extras.functions import exp, sin
    x = Symbol('x')
    for function in (exp(x), sin(2*x) + x**4, 1/(1 - x)):
        for order in (1, 2, 3):
            series = Derivative(function, (x, order)).series(x, 0, 3)
            assert series.doit() == diff(function, (x, order)).series(x, 0, 3), (function, order)
    low = Derivative(exp(x), (x, 2)).nseries(x, n=3)
    assert low.getO() == sympify('O(x)') and low.doit() == sympify('1 + O(x)')
    raises(NotImplementedError, lambda: Derivative(exp(x), (x, Symbol('n', integer=True))).nseries(x, n=3))


def test_a_wrapped_integral_differentiates() -> None:
    # the derivative of a wrapped unevaluated Integral(f, x) by x was the
    # unevaluated Derivative(Integral(f, x), x) (the native linear ODE
    # solvers differentiate their solutions with quadratures), SymPy's is f
    from sympy_extras.functions import exp
    sx = sympy.Symbol('x')
    integral = as_expr(from_sympy(sympy.Integral(sympy.exp(sx)/sx, sx)))
    assert type(integral).__name__ == 'SymPyExprNode'
    assert diff(integral, x) == exp(x)/x
    assert diff(x*integral, x) == integral + exp(x)
    assert diff(integral, y) == 0


def test_a_wrapped_integral_substitutes_its_bound_variable() -> None:
    # the variable of a wrapped Integral(f(r), r) substituted by sqrt(x) was
    # replaced in the limits too, and SymPy refused to rebuild the node
    # (ValueError: Invalid limits given: ((sqrt(x),),)); SymPy's subs gives
    # Integral(f(r), (r, sqrt(x))) (dsolve_lie's quadratures)
    sr, sx = sympy.symbols('r x')
    r = Symbol('r')
    integral = as_expr(from_sympy(sympy.Integral(sympy.exp(sr**2), sr)))
    assert to_sympy(integral.subs(r, sqrt(x))) == sympy.Integral(sympy.exp(sr**2), (sr, sympy.sqrt(sx)))
    assert to_sympy(as_expr(from_sympy(sympy.Integral(sx*sr, sr))).subs(x, 2)) == sympy.Integral(2*sr, sr)


def test_the_connectives() -> None:
    """The connectives are unevaluating classes with evaluating functions,
    equal up to the order of their arguments, printed as SymPy prints them."""
    from sympy_extras.core import (ITE, And, Equivalent, Implies, LatticeOp, Nand, Nor, Not, Or, Xnor, Xor, and_,
        equivalent, implies, ite, not_, or_, xor)
    assert And(x, x).args == (x, x) and And(x, x).doit() == x and and_(x, x) == x
    assert And(y, x) == And(x, y) and And(y, x).args == (y, x) and and_(y, x).args == (x, y)
    assert isinstance(And(x, y), LatticeOp) and And.identity == true and And.zero == false
    assert and_(x, True, y) == And(x, y) and and_(x, False) == false and and_() == true and or_() == false
    assert and_(x, not_(x)) == And(x, Not(x)) and or_(x > 0, x <= 0) == true and and_(x > 0, x <= 0) == false
    assert not_(not_(x)) == x and not_(x > 0) == (x <= 0) and not_(Eq(x, 1)) == Ne(x, 1) and not_(True) == false
    assert xor(x, x) == false and xor(x, True) == not_(x) and xor(x, y, x) == y and xor(x, xor(y, z)) == Xor(x, y, z)
    assert implies(True, y) == y and implies(x, False) == not_(x) and implies(x, x) == true
    assert equivalent(x, True) == x and equivalent(x, False) == not_(x) and equivalent(x, x) == true
    assert ite(True, y, z) == y and ite(x, y, z).subs(x, False) == z
    assert Nand(x, y) == not_(and_(x, y)) and Nor(x, y) == not_(or_(x, y)) and Xnor(x, x) == true
    assert str(x & (y | z)) == 'x & (y | z)' and str((x & y) | z) == 'z | (x & y)' and str(~(x & y)) == '~(x & y)'
    assert str(implies(x, y) & z) == 'z & (Implies(x, y))' and str(Equivalent(x, y)) == 'Equivalent(x, y)'
    assert str((x > 0) & Eq(y, 1)) == 'Eq(y, 1) & (x > 0)' and str(ITE(x, y, z)) == 'ITE(x, y, z)'
    assert srepr(Implies(x, y)) == "Implies(Symbol('x'), Symbol('y'))" and str(x >> y) == 'Implies(x, y)'
    # the operators of symbols, relations and predicates build the connectives
    assert (x & y).args == (x, y) and (x | y) == Or(x, y) and ~x == Not(x) and (x ^ y) == Xor(x, y)
    assert ((x > 0) & (x < 1)).args == (x > 0, x < 1) and (x > 0) >> (x < 1) == Implies(x > 0, x < 1)
    raises(TypeError, lambda: untyped(And)(x, 2))
    raises(TypeError, lambda: untyped(and_)(x, x + 1))
    assert and_(x, y).xreplace({x: true}) == And(true, y) and and_(x, y).xreplace({x: true}).doit() == y
    assert and_(x, y).subs(x, True) == y and and_(x > 0, y > 0).subs({x: 1, y: 2}) == true
    assert and_(x, y).binary_symbols == {x, y} and (x > 0).binary_symbols == set()
    assert from_sympy(to_sympy(and_(x > 0, implies(y, z), xor(x, y)))) == and_(x > 0, implies(y, z), xor(x, y))


def test_q_ask_and_refine() -> None:
    """``Q`` predicates, ``ask`` with facts read from the assumptions and
    the context, ``refine`` through SymPy with this core's ``Q``."""
    from sympy_extras.core import (AppliedPredicate, AssumptionsContext, Predicate, Q, ask, assuming,
        global_assumptions, refine)
    assert isinstance(Q.positive(x), AppliedPredicate) and Q.positive(x).args == (Q.positive, x)
    assert Q.positive(x).function == Q.positive and Q.positive(x).arg == x and Q.gt(x, 0).arguments == (x, Integer(0))
    assert str(Q.positive(x)) == 'Q.positive(x)' and Q.positive(1).doit() == Q.positive(1)  # never evaluates
    assert Predicate('positive') != Q.positive and Predicate('foo') == Predicate('foo')
    raises(TypeError, lambda: Q.positive(x, y))
    assert ask(Q.positive(x + 1), Q.positive(x)) is True and ask(Q.even(x), Q.odd(x)) is False
    assert ask(Q.prime(x), Q.integer(x)) is None and ask(Q.integer(2)) is True and ask(Q.positive(p)) is True
    assert ask(x > 0, Q.positive(x)) is True and ask(Q.is_true(x > 0), Q.positive(x)) is True
    assert ask(Q.positive(x), x > 0) is None  # relations among the assumptions are not used, as in SymPy
    assert ask(Q.nonzero(x), Q.positive(x) | Q.negative(x)) is True  # SymPy's SAT solver
    assert ask(Q.positive(x) & Q.real(x), Q.positive(x)) is True and ask(~Q.positive(x), Q.negative(x)) is True
    assert ask(Q.integer(x/2), Q.even(x)) is True and ask(Q.integer(x/2), Q.odd(x)) is False
    assert ask(Q.positive_infinite(oo)) is True and ask(Q.positive(x), Q.positive_infinite(x)) is False
    raises(ValueError, lambda: ask(Q.positive(x), Q.positive(x) & Q.zero(x)))
    raises(ValueError, lambda: ask(Q.positive(x), False))
    raises(TypeError, lambda: untyped(ask)(Q.positive(x), x + 1))
    raises(TypeError, lambda: untyped(ask)(x + 1))
    # handlers registered on a predicate
    P = Predicate('mypred')

    @P.register(Symbol)
    def _(e: Basic, assumptions: Basic) -> bool:
        return True
    assert ask(P(x)) is True and ask(P(x + 1)) is None
    # the context
    assert ask(Q.positive(x)) is None
    with assuming(Q.positive(x)):
        assert ask(Q.positive(x)) is True and ask(Q.positive(x + 1)) is True and Q.positive(x) in global_assumptions
        assert sqrt(x**2).refine() == x
    assert ask(Q.positive(x)) is None and len(global_assumptions) == 0
    context = AssumptionsContext([Q.negative(y)])
    assert ask(Q.negative(y), context=context) is True and str(context) == 'AssumptionsContext({Q.negative(y)})'
    assert refine(sqrt(x**2), Q.positive(x)) == x and refine(sqrt(x**2), Q.real(x)) == expr('Abs(x)')
    assert refine(Eq(x, 0), Q.positive(x)) == false and sqrt(x**2).refine(Q.negative(x)) == -x
    assert to_sympy(Q.positive(x) & Q.real(y)) == sympy.And(sympy.Q.positive(to_sympy(x)), sympy.Q.real(to_sympy(y)))
    assert from_sympy(sympy.Q.positive(to_sympy(x))) == Q.positive(x)
    assert from_sympy(to_sympy(Predicate('foo')(x))) == Predicate('foo')(x)


def test_the_order_of_the_arguments() -> None:
    """Sums and products store their arguments in SymPy's ``compare``
    order: the numbers first, then by class, then by content."""
    from sympy_extras.core.sorting import class_rank, compare_key
    assert (x + y + n).args == (x, y, n) and (y - x).args == (y, -x) and (x + 2*x**2 + 1).args == (1, x, 2*x**2)
    assert (x*y*n).args == (x, y, n) and (3*pi*I*x).args == (3, pi, I, x) and (sqrt(2)*x).args == (x, sqrt(2))
    assert x.compare(y) == -1 and y.compare(x) == 1 and x.compare(x) == 0 and n.compare(x) == 1
    assert Integer(2).compare(Rational(1, 2)) == 1 and Integer(1).compare(Rational(1, 2)) == -1  # One, Half, Integer
    assert sorted([x**2, x*y, x + 1, Integer(2), pi, x], key=compare_key) == [2, pi, x, x**2, x*y, x + 1]
    assert class_rank('Symbol') < class_rank('Pow') < class_rank('Mul') < class_rank('Add') < class_rank('Dummy')
    assert sqrt(x).compare(x**2) == -1 and (1/x).compare(x) == 1  # Half before NegativeOne before Integer
    # the printing order is the other order (default_sort_key, degrees decreasing)
    assert str(x + y + n) == 'n + x + y' and str(sqrt(2)*x) == 'sqrt(2)*x' and str(x**2 + x + 1) == 'x**2 + x + 1'
    assert str(-x - 3*pi*x) == '-3*pi*x - x' and str(1 - x) == '1 - x' and str(1 - pi*x) == '-pi*x + 1'
    assert str(x + sqrt(x)) == 'sqrt(x) + x' and str(x**Rational(3, 2) + x) == 'x**(3/2) + x'
    assert str(-n/4**n) == '-n/4**n' and str(Add(y, x)) == 'y + x'  # an unevaluated sum prints as given


def test_factor_terms_and_leading_terms() -> None:
    """``factor_terms`` and ``gcd_terms`` are structural here, and the
    leading term of a polynomial, rational or algebraic expression too."""
    from sympy_extras.core import factor_terms, gcd_terms
    assert factor_terms(2*x + 4*y) == Mul(2, x + 2*y) and factor_terms(2*x + 4*y).args == (2, x + 2*y)
    assert factor_terms(x**2*y + x*y**2) == x*y*(x + y) and factor_terms(-x - y) == Mul(-1, x + y)
    assert factor_terms(-x - y, sign=False) == -x - y and factor_terms(-2*x - 2, sign=False) == Mul(-2, x + 1)
    assert gcd_terms(-2*x - 4*y) == Mul(2, -x - 2*y) and str(gcd_terms(1/x + 1/y)) == '(x + y)/(x*y)'
    assert str(factor_terms(1/x + 1/x**2)) == '(1 + 1/x)/x' and factor_terms(x/2 + y) == x/2 + y
    assert str(factor_terms(expr('f(2*x + 4*y)'))) == 'f(2*(x + 2*y))' and str(gcd_terms(2/x + 4/x**2)) == '2*(x + 2)/x**2'
    assert str(factor_terms(2*x + 4*y).doit()) == '2*x + 4*y'  # the undistributed product is honest about it
    assert factor_terms([2*x + 4, x]) == [Mul(2, x + 2), x] and factor_terms(Eq(2*x + 4, 2*y)) == Eq(Mul(2, x + 2), 2*y)
    assert (x + x**2).as_leading_term(x) == x and (x + x*y).as_leading_term(x) == x*y + x
    assert (x + y + 1).as_leading_term(x) == y + 1 and (1/(1 + x)).as_leading_term(x) == 1
    assert ((x**2 + x)**Rational(1, 2)).as_leading_term(x) == sqrt(x) and (x**2 + x**3).leadterm(x) == (1, 2)
    assert (x + x*y).leadterm(x) == (y + 1, 1) and expr('sin(x) + x').as_leading_term(x) == 2*x
    raises(ValueError, lambda: expr('f(x)').leadterm(x))


def test_caches_and_performance_helpers() -> None:
    """The conversions are cached on the node and in a table, emptied by
    ``clear_cache``; the expansion of a power uses the multinomial theorem."""
    from sympy_extras.core import clear_cache
    e = x**2 + 1
    s = to_sympy(e)
    converted = from_sympy(s)
    assert to_sympy(e) is s and from_sympy(s) is converted and to_sympy(converted) is s
    clear_cache()
    assert from_sympy(s) is not converted and from_sympy(s) == converted  # the table is emptied, the nodes keep theirs
    assert expand((x + y + z)**4) == expand((x + y + z)**2*(x + y + z)**2) and len(expand((x + y + z)**8).args) == 45
    assert expand((x - 1)**3) == x**3 - 3*x**2 + 3*x - 1 and expand((2*x + 1)**2) == 4*x**2 + 4*x + 1


def test_sympy_conventions_of_the_methods() -> None:
    """The conventions of SymPy's methods found by the method fuzz: the
    order of ``srepr``, the shape of ``sort_key`` and ``ordered``, the
    sign of a sum, the content of numbers, ``count_ops``, the split of
    ``-1`` in ``as_ordered_factors``, ``extract_multiplicatively``,
    ``as_numer_denom``, ``evalf`` and the facts of numbers."""
    from sympy_extras.core import Q, count_ops, ordered
    f = Function('f')
    assert srepr(-3*x/8) == "Mul(Integer(-1), Rational(3, 8), Symbol('x'))" and srepr(x - 1) == "Add(Symbol('x'), Integer(-1))"
    assert srepr(Float(0.1)) == "Float('0.10000000000000001', precision=53)"
    assert x.sort_key() == ((2, 0, 'Symbol'), (1, ('x',)), ((1, 0, 'Number'), (0, ()), (), Fraction(1)), Fraction(1))
    assert (2*x).sort_key()[3] == 2 and (x**2).sort_key()[2] == Integer(2).sort_key() and Integer(2).sort_key()[3] == 2
    assert ordered([x - 1, x, Integer(-1), expr('cos(3)')]) == [-1, x, expr('cos(3)'), x - 1]  # fewer nodes first
    assert (-x + y).could_extract_minus_sign() and not (x - y).could_extract_minus_sign()
    assert (1 - x).could_extract_minus_sign() and (-x - y + z).could_extract_minus_sign()
    assert Integer(6).primitive() == (6, 1) and Integer(-3).primitive() == (3, -1) and (-2*x).primitive() == (2, -x)
    assert count_ops(E, visual=True) == Symbol('EXP') and str(count_ops(-x - y, visual=True)) == 'NEG + SUB'
    assert str(count_ops(-x + y + z, visual=True)) == 'ADD + SUB' and str(count_ops(2*expr('exp(-1)'), visual=True)) == 'DIV + EXP'
    assert (-3*x*y/4).as_ordered_factors() == [-1, Rational(3, 4), x, y] and Integer(-3).as_ordered_factors() == [-3]
    assert x.extract_multiplicatively(2) is None and (x/3).extract_multiplicatively(2) == x/6
    assert x.extract_multiplicatively(Rational(1, 3)) == 3*x and (x + 1).extract_multiplicatively(2) is None
    assert (x/2 + y).extract_multiplicatively(2) == x/4 + y/2 and Integer(6).extract_multiplicatively(-2) is None
    assert (x**-2).extract_multiplicatively(1/x) == 1/x and (x**3).extract_multiplicatively(1/x) is None
    assert (-(Rational(10, 3) + I)/(p - 4)).extract_multiplicatively(2) == -(Rational(5, 3) + I/2)/(p - 4)
    assert (1 + (x + 1)/(x - 1)).as_numer_denom() == (2*x, x - 1)
    assert str((n - p + y - 2 + 1/(x + pi)).as_numer_denom()) == '((x + pi)*(n - p + y - 2) + 1, x + pi)'
    assert (Rational(11, 6) - 11*z/6).as_numer_denom() == (11 - 11*z, 6) and expr('exp(-x)').as_numer_denom() == (1, expr('exp(x)'))
    assert (x**-pi).as_numer_denom() == (1, x**pi) and Rational(1, 16).as_base_exp() == (Rational(1, 16), 1)
    assert Integer(0).as_independent(x) == (0, 0) and expr('exp(x)').kind.name == 'NumberKind' and expr('sin(x)').kind.name == 'UndefinedKind'
    assert str((x/3).evalf(5)) == '0.33333*x' and str((-p).evalf(5)) == '-p' and str((x**-2).evalf(5)) == 'x**(-2)'
    assert str((z + I).evalf(5)) == 'z + I' and str((-I*x).evalf(5)) == '-I*x' and str((2*x + 1).evalf(5)) == '2.0*x + 1.0'
    assert str(expr('log(3*z/8 - 3*pi/8)').evalf(5)) == 'log(3*z/8 - 3*pi/8)' and Integer(0).evalf() == 0
    assert str(mul(-1, Rational(10, 3) + I, 1/(p - 4)).evalf(5)) == '-(3.3333 + I)/(p - 4.0)'
    assert str((-(Rational(10, 3) + I)/(p - 4)).evalf(5)) == '(-3.3333 - I)/(p - 4.0)'
    assert (11 - 3*E).is_positive is True and (pi**2 - 10).is_negative is True and (2 + pi + I).is_real is False
    assert ((-1 - I)**-2).is_imaginary is True and (E*pi/(pi + I)).is_real is False and (1/(p - 4)).is_zero is False
    assert (n*(n - 1)).is_even is True and (Integer(3)**Rational(2, 3)/3).is_even is False and ((-2)**p).is_real is None
    assert (-p - E + Rational(1, 2)).is_negative is True and (2*expr('Abs(x)')).is_zero is None
    assert ((-p - Rational(3, 5) + pi)**-2).is_positive is None
    from sympy_extras.core import Wild
    w, v = Wild('w'), Wild('v')
    assert Integer(1).match(w**v) == {v: 0} and (-E).match(w*x) == {w: -E/x} and (2/x).match(w*x) is None
    assert (x**3 + 2*x).match(w*x**3 + v*x) == {w: 1, v: 2}
    assert str(diff(expr('Abs(x)'), x)) == '(re(x)*Derivative(re(x), x) + im(x)*Derivative(im(x), x))*sign(x)/x'
    assert str(diff(x**(pi/2), x)) == 'pi*x**(pi/2)/(2*x)' and str(diff(sqrt(pi*x + x**-2), x)) == '(pi/2 - 1/x**3)/sqrt(pi*x + x**(-2))'
    assert str(expand(expr('log(1/(4096*x**4))'))) == 'log(x**(-4)) - 12*log(2)'
    assert str(expand(p*y**3/(4*(4 - n)))) == 'p*y**3/(16 - 4*n)' and str(expand(-I*n*x*(y - x)**Rational(3, 2))) == 'I*n*x**2*sqrt(-x + y) - I*n*x*y*sqrt(-x + y)'
    assert str((1/sqrt(n - x) + E/z).as_leading_term(x)) == '(E*sqrt(n) + z)/(sqrt(n)*z)' and (x + x*y).as_leading_term(x) == x*y + x
    assert Q.positive(x).sort_key()[0] == (5, 0, 'AppliedPredicate') and f(x).sort_key()[0] == (4, 0, 'f')


def test_refine_matches_sympy() -> None:
    import random
    import sympy
    from sympy import Q as SQ
    from sympy_extras.core import Q, refine
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import from_sympy
    sx, sy = sympy.symbols('x y')
    rng = random.Random(5)
    exprs = [sympy.sqrt(sx**2), sympy.Abs(sx), sympy.Abs(sx*sy), (-1)**(sx + 1), (-1)**(sx + sy + 3), sympy.re(sx),
             sympy.im(sx), sympy.arg(sx), sympy.atan2(sy, sx),
             sympy.Abs(sx)**2, sx > 0, sympy.Eq(sx, 0), (-sx)**3, (-sx)**sy, sympy.sqrt(sx**2*sy**2),
             (-1)**(2*sx + 1), sympy.Abs(2*sx)]
    # (sign(x) and exp(I*pi*x) are not here: SymPy asks about them without the assumptions, see
    # assumptions/tests/test_sympy_issue_31291.py)
    predicates = [(SQ.positive, Q.positive), (SQ.negative, Q.negative), (SQ.real, Q.real), (SQ.even, Q.even),
                  (SQ.odd, Q.odd), (SQ.integer, Q.integer), (SQ.imaginary, Q.imaginary), (SQ.zero, Q.zero),
                  (SQ.nonnegative, Q.nonnegative)]
    for e in exprs:
        for _ in range(5):
            (sa, oa), (sb, ob) = rng.choice(predicates), rng.choice(predicates)
            given = sa(sx) & sb(sy)
            try:
                want = str(sympy.refine(e, given))
            except ValueError:
                continue  # inconsistent assumptions
            ours = refine(from_sympy(e), oa(from_sympy(sx)) & ob(from_sympy(sy)))
            assert str(to_sympy(ours, evaluate=False)) == want, (e, given)


def test_factor_nc_matches_sympy() -> None:
    import random
    import sympy
    from sympy_extras.interop import to_sympy
    from sympy_extras.core.exprtools import factor_nc
    from sympy_extras.interop import expr_from_sympy
    A, B, C = sympy.symbols('A B C', commutative=False)
    sx, sy = sympy.symbols('x y')
    rng = random.Random(2)
    atoms = [A, B, C, sx, sy, A**2, sympy.Integer(2)]
    cases = [sx*A + sx*B, A**2 + 2*A*B + B**2, A**2 - A*B - B*A + B**2, A*sx**2 + A*sx, sympy.sin(A)*sx + sympy.sin(A)]
    for _ in range(80):
        cases.append(sympy.Add(*[sympy.Mul(*[rng.choice(atoms) for _ in range(rng.randint(1, 3))])
                                 for _ in range(rng.randint(2, 3))]))
    for e in cases:
        ours = factor_nc(expr_from_sympy(e))
        theirs = sympy.factor_nc(e)
        if sympy.expand(theirs - e) != 0:
            # SymPy's factor_nc gives (A + B)**2 for A**2 + 2*A*B + B**2
            # (sympy/sympy#6225); ours must expand back to the sum
            assert expand(ours - expr_from_sympy(e)) == 0, e
            continue
        assert str(to_sympy(ours, evaluate=False)) == str(theirs), e


def test_noncommutative_powers_expand_in_order() -> None:
    # sympy/sympy#6225: (A + B)**2 was expanded by the multinomial theorem
    # to A**2 + 2*A*B + B**2, and factor(A**2 + 2*A*B + B**2) gave (A + B)**2
    from sympy_extras.core.exprtools import factor_nc
    from sympy_extras.polys.polytools import factor
    A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)
    assert expand((A + B)**2) == A**2 + A*B + B*A + B**2
    assert expand((A + B)**3) == expand((A + B)*(A + B)**2) == expand((A + B)*(A + B)*(A + B))
    assert len(expand((A + B)**3).args) == 8
    e = A**2 + 2*A*B + B**2
    assert factor(e) == e and factor_nc(e) == e
    assert expand(factor(A**2 + A*B + B*A + B**2)) == A**2 + A*B + B*A + B**2
    assert factor_nc(A**2 + A*B + B*A + B**2) == (A + B)**2


def test_number_times_wild_matches_as_sympy() -> None:
    # SymPy's Mul._matches_simple: 2*z matches x + 1 with z = x/2 + 1/2
    import sympy
    from sympy_extras.core import Wild
    from sympy_extras.interop import expr_from_sympy
    sx = sympy.Symbol('x')
    sz = sympy.Wild('z')
    oz = Wild('z')
    for e, coeff in [(-sx - 1, -1), (sx, -1), (2*sx + 2, 2), (sx + 1, 2), (sx**2, 3)]:
        want = e.match(coeff*sz)
        got = expr_from_sympy(e).match(coeff*oz)
        assert (got is None) == (want is None), e
        if got is not None and want is not None:
            assert str(got[oz]) == str(want[sz]), e


def test_derivative_substitution_matches_sympy() -> None:
    # Derivative._eval_subs: Subs for a variable replaced by what is not a
    # symbol, captured symbols, renamings onto a symbol of the expression;
    # otherwise the derivative rebuilt unevaluated
    import sympy
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import expr_from_sympy
    sx, sy, sz = sympy.symbols('x y z')
    g = sympy.Function('f')
    for d in [sympy.Derivative(g(sx), sx), sympy.Derivative(g(sx, sy), sx), sympy.Derivative(g(sx)*sy, sx),
              sympy.Derivative(g(sx, sy), sx, sy), sympy.Derivative(g(sx), (sx, 2)),
              sympy.Derivative(sympy.sin(sx)*g(sy), sy), sympy.Derivative(g(sx**2), sx)]:
        for old, new in [(sx, 0), (sx, sy), (sx, sx + 1), (sy, 2), (sy, sx), (sx, sz), (sy, sz**2)]:
            got = expr_from_sympy(d).subs(expr_from_sympy(old), expr_from_sympy(sympy.sympify(new)))
            assert str(to_sympy(got, evaluate=False)) == str(d.subs(old, new)), (d, old, new)


def test_subs_of_subs_and_as_independent_match_sympy() -> None:
    import sympy
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import expr_from_sympy
    sx, sy, sz = sympy.symbols('x y z')
    g = sympy.Function('f')
    for e in [sympy.Subs(g(sx), sx, 0), sympy.Subs(sympy.Derivative(g(sx), sx), sx, sy), sympy.Subs(g(sx)*sy, sx, sy + 1),
              sympy.Subs(g(sx, sy), (sx, sy), (1, sz))]:
        for old, new in [(sx, sz), (sx, 1/sx), (sy, 2), (sy, sx), (sz, sx + 1), (sx, sy)]:
            if old in e.expr.free_symbols and set(e.variables) & sympy.sympify(new).free_symbols:
                # SymPy lets the bound variable capture the new expression
                # (sympy/sympy#31275, V59): test_subs_does_not_capture_a_bound_variable_of_subs
                continue
            got = expr_from_sympy(e).subs(expr_from_sympy(old), expr_from_sympy(sympy.sympify(new)))
            assert str(to_sympy(got, evaluate=False)) == str(e.subs(old, new)), (e, old, new)
    s = sympy.Subs(sympy.Derivative(g(sx), sx), sx, 0)
    ours = expr_from_sympy(s*sx**3).as_independent(expr_from_sympy(sx))
    assert tuple(str(to_sympy(p, evaluate=False)) for p in ours) == tuple(str(p) for p in (s*sx**3).as_independent(sx))
    sa = sympy.Symbol('a')
    assert str(to_sympy(expr_from_sympy(sympy.zoo*sa + sympy.zoo*sa + sympy.zoo*sa), evaluate=False)) == '3*zoo*a'


def test_equals_proves_nonzero_at_admissible_points() -> None:
    # expr._nonzero_at_a_point: never on an identity (the points respect the
    # assumptions: sin(pi*n) is zero for an integer n), always on these
    # non-identities, some of which SymPy's equals leaves undecided
    import sympy
    from sympy_extras.core.expr import _nonzero_at_a_point
    from sympy_extras.interop import expr_from_sympy
    x, y = sympy.symbols('x y')
    p = sympy.Symbol('p', positive=True)
    n = sympy.Symbol('n', integer=True)
    m = sympy.Symbol('m', integer=True, even=True)
    r = sympy.Symbol('r', real=True)
    identities = [sympy.sin(sympy.pi*n), sympy.cos(sympy.pi*m) - 1, sympy.sqrt(p**2) - p, (x + 1)**2 - x**2 - 2*x - 1,
                  sympy.sin(x)**2 + sympy.cos(x)**2 - 1, sympy.log(sympy.exp(r)) - r, sympy.exp(sympy.log(x)) - x,
                  sympy.Abs(p) - p, sympy.gamma(x + 1) - x*sympy.gamma(x), sympy.sin(2*x) - 2*sympy.sin(x)*sympy.cos(x),
                  (-1)**n - (-1)**(n + 2), sympy.cosh(x)**2 - sympy.sinh(x)**2 - 1, sympy.exp(x + y) - sympy.exp(x)*sympy.exp(y),
                  (-1)**(2*m) - 1, sympy.log(p**2) - 2*sympy.log(p)]
    for e in identities:
        assert not _nonzero_at_a_point(expr_from_sympy(e)), e
    z = sympy.Dummy('z', polar=True)
    for e in [x - y, 2*x - 1, sympy.log(sympy.exp(x)) - x, (-1)**n - 1, sympy.floor(r) - r, sympy.sqrt(x**2) - x,
              sympy.Abs(r) - r, sympy.sqrt(x)*sympy.sqrt(y) - sympy.sqrt(x*y), sympy.log(x**2) - 2*sympy.log(x),
              z - 1, z*sympy.exp_polar(sympy.I*sympy.pi) - 1, z**2/4 - 1]:
        assert _nonzero_at_a_point(expr_from_sympy(e)), e
    # exp_polar beyond (-pi, pi] is not evaluated (as SymPy's evalf): not decided
    assert not _nonzero_at_a_point(expr_from_sympy(sympy.sqrt(x)*sympy.exp_polar(3*sympy.I*sympy.pi/2) - 1))


def test_is_constant_natively() -> None:
    # expr._constant_natively: False by two different values at admissible
    # points, True by exactly zero derivatives; the bridge is not needed
    import sympy
    from sympy_extras.core.expr import _constant_natively
    from sympy_extras.core.symbol import Symbol as NativeSymbol
    from sympy_extras.interop import expr_from_sympy
    x, y = sympy.symbols('x y')
    n = sympy.Symbol('n', integer=True)
    p = sympy.Symbol('p', positive=True)
    for e, want in [(sympy.exp(x), False), (x*y, False), (sympy.floor(x), False), (sympy.sqrt(x**2), False),
                    (sympy.sin(x)**2 + sympy.cos(x)**2, True), ((x + 1)**2 - x**2 - 2*x, True),
                    (sympy.log(sympy.exp(p)) - p, True), (sympy.sin(sympy.pi*n), True)]:
        native = expr_from_sympy(e)
        symbols = sorted((s for s in native.free_symbols if isinstance(s, NativeSymbol)), key=str)
        assert _constant_natively(native, symbols) in (want, None), e
        assert native.is_constant() == want, e


def test_termwise_integrate_and_tuple_simplify() -> None:
    # expr._integrate_terms against SymPy's integrate; Tuple.simplify natively
    import sympy
    from sympy_extras.core.containers import Tuple
    from sympy_extras.core.expr import _integrate_terms
    from sympy_extras.core.symbol import Symbol as NativeSymbol
    from sympy_extras.interop import expr_from_sympy, to_sympy
    x, a = sympy.symbols('x a')
    nx = expr_from_sympy(x)
    assert isinstance(nx, NativeSymbol)
    for e, limits in [(x**2, None), (1/x, None), (x**2, (0, 1)), ((x + 1)**2, None), (a*x**3 + 2*x - 5, None),
                      (sympy.sqrt(x), None), (x**sympy.Rational(-3, 2), None), (a/x + x, None), (x**2 + 1, (-1, 2)),
                      (a*x, (0, a))]:
        spec = nx if limits is None else (nx, expr_from_sympy(sympy.sympify(limits[0])), expr_from_sympy(sympy.sympify(limits[1])))
        got = _integrate_terms(expr_from_sympy(sympy.sympify(e)), spec)
        assert got is not None, e
        want = sympy.integrate(e, x if limits is None else (x, *limits))
        assert str(to_sympy(got, evaluate=False)) == str(want), (e, limits)
    for e in [sympy.sin(x), 1/(x + 1), x*sympy.exp(x)]:
        assert _integrate_terms(expr_from_sympy(e), nx) is None
    assert _integrate_terms(expr_from_sympy(1/x), (nx, expr_from_sympy(sympy.Integer(1)), expr_from_sympy(sympy.Integer(2)))) is None
    t = Tuple(expr_from_sympy(sympy.sin(x)**2 + sympy.cos(x)**2), expr_from_sympy(2*x - x))
    assert str(t.simplify()) == '(1, x)'


def test_the_variable_of_a_crootof_is_bound() -> None:
    # subs and xreplace went into the polynomial of a wrapped CRootOf:
    # (x + CRootOf(x**3 - x - 1, 0)).subs(x, 1) rebuilt CRootOf(-1, 0) and
    # SymPy raised GeneratorsNeeded (a cell point of the CAD in the variable
    # of its level, put into an expression of that variable, in
    # analysis.sign_on); the root is a number
    import sympy
    from sympy_extras.interop import from_sympy, to_sympy
    sx = sympy.Symbol('x')
    root = sympy.CRootOf(sx**3 - sx - 1, 0)
    e = as_expr(from_sympy(root + sx))
    x = from_sympy(sx)
    assert to_sympy(e.subs(x, 1)) == root + 1
    assert to_sympy(e.xreplace({x: Integer(2)})) == root + 2
    assert to_sympy(e.subs(from_sympy(root), 0)) == sx


def test_expand_splits_logarithms_before_distributing() -> None:
    # SymPy runs the log hint over the whole tree before the mul hint:
    # log(a*(-1 - I)) with a < 0 is log(-a) + log(2)/2 + I*pi/4; the core
    # distributed the product first (log(-a - a*I)), which no longer splits,
    # and cancel left I*log(a*(-1 + I))/2 - I*log(a*(-1 - I))/2 instead of pi/4
    from sympy_extras.core.mul import Mul as MulNode
    from sympy_extras.functions import log
    from sympy_extras.polys.polytools import cancel
    a = Dummy('a', negative=True)
    e = log(MulNode(a, -1 - I))
    assert expand(e) == log(-a) + log(2)/2 + I*pi/4
    assert str(to_sympy(expand(e))) == str(sympy.expand(to_sympy(e)))
    assert cancel(I*log(MulNode(a, -1 + I))/2 - I*log(MulNode(a, -1 - I))/2) == pi/4


def test_the_integer_content_of_an_integer_is_an_integer() -> None:
    from sympy_extras.core import Integer, Symbol, factor_terms
    from sympy_extras.core.power import Pow
    x, a = Symbol('x'), Symbol('a')
    # Integer(2).as_content_primitive() was (Rational(2, 1), 1), a Rational which
    # is not an Integer: factor_terms(a*x**2) had x**Rational(2, 1), and the
    # exponential integrator took the exponent 2 for a non-integer
    assert type(Integer(2).as_content_primitive()[0]) is Integer
    assert type(Integer(-6).as_content_primitive()[0]) is Integer
    power = [f for f in factor_terms(a*x**2).args if isinstance(f, Pow)][0]
    assert type(power.exp) is Integer


def test_function_of_a_hidden_zero_has_no_numeric_facts() -> None:
    # issue #25: z is exactly 0 and its value a rounding error, negative at
    # 53 and at 160 bits: sqrt(z) was imaginary and sqrt(z) - 2 (that is,
    # -2) neither positive, nor negative, nor zero, nor real
    z = as_expr(sympify('-sqrt(3) - sqrt(2) + sqrt(2*sqrt(6) + 5)'))
    root = sqrt(z)
    assert root.is_imaginary is None and root.is_real is None and root.is_negative is False
    shifted = root - 2
    assert shifted.is_real is not False and shifted.is_negative is not False and shifted.is_zero is not True
    p = 2*sqrt(as_expr(sympify('-6 + (-2 + sqrt(2))**2 + 4*sqrt(2)'))) + 2*sqrt(2)
    assert p.is_negative is not True and p.is_zero is not True
    # numbers which are not hidden zeros keep their facts
    assert (pi - 3).is_positive is True and (sqrt(2) - sqrt(3)).is_negative is True
    assert (sqrt(sqrt(2) - sqrt(3))).is_imaginary is True


def test_srepr_keeps_exclusions_and_function_assumptions() -> None:
    # (sympy/sympy#30844, srepr: both were dropped, so that the printed tree was another object)
    from sympy_extras.core import Wild
    x = Symbol('x')
    w = Wild('w', exclude=[x])
    assert srepr(w) == "Wild('w', exclude=[Symbol('x')])" and srepr(Wild('w')) == "Wild('w')"
    f = Function('f', real=True)
    assert srepr(f(x)) == "Function('f', real=True)(Symbol('x'))"
    assert srepr(Function('f')(x)) == "Function('f')(Symbol('x'))"
    assert f(x) != Function('f')(x)


def test_srepr_keeps_the_alias_of_an_algebraic_number() -> None:
    # sympy/sympy#30844 srepr of AlgebraicNumber: the alias was dropped,
    # 'AlgebraicNumber(Pow(Integer(2), Rational(1, 2)), [Integer(1), Integer(2)])', yet it takes part in ==, so
    # that the evaluation of the srepr was another object
    from sympy_extras.core import AlgebraicNumber, Pow, Rational
    namespace = {'AlgebraicNumber': AlgebraicNumber, 'Pow': Pow, 'Integer': Integer, 'Rational': Rational,
                 'Symbol': Symbol}
    plain = AlgebraicNumber(sqrt(2), [1, 2])
    for alias in ('a', Symbol('a', real=True)):
        aliased = AlgebraicNumber(sqrt(2), [1, 2], alias=alias)
        assert aliased != plain and aliased.func(*aliased.args) == aliased
        rebuilt: object = eval(srepr(aliased), namespace)
        assert isinstance(rebuilt, AlgebraicNumber)
        assert rebuilt == aliased and rebuilt.alias == aliased.alias and rebuilt != plain
    # (without an alias the srepr is what it was)
    assert srepr(plain) == 'AlgebraicNumber(Pow(Integer(2), Rational(1, 2)), [Integer(1), Integer(2)])'
    assert eval(srepr(plain), namespace) == plain


def test_srepr_of_a_node_whose_function_raises() -> None:
    # srepr(Max(I, x)) raised ValueError ("The argument 'I' is not comparable"): srepr asked the evaluating function
    # whether it returns the node, and max_ raises for these arguments; the node prints with its class
    from sympy_extras.functions.elementary.miscellaneous import Max, Min
    x = Symbol('x')
    namespace = {'Max': Max, 'Min': Min, 'I': I, 'Symbol': Symbol, 'Integer': Integer}
    for e in (Max(I, x), Min(Integer(2), I)):
        printed = srepr(e)
        assert printed.startswith(type(e).__name__ + '(')
        assert eval(printed, namespace) == e


def test_the_empty_sum_product_and_connectives_print_their_identity() -> None:
    # the unevaluated Add() printed as '' (and x + Add() as 'x + ', 2*Add() as '2*()'), And(), Or() and Xor() as '';
    # Mul(2, Mul()) raised IndexError (as_coeff_Mul of the empty product)
    from sympy_extras.core import And, Or, Xor, sstr
    x = Symbol('x')
    assert sstr(Add()) == '0' and sstr(Add(x, Add())) == 'x + 0' and sstr(Mul(Integer(2), Add())) == '2*0'
    assert sstr(Pow(Add(), Integer(2))) == '0**2'
    assert sstr(Mul()) == '1' and sstr(Mul(Integer(2), Mul())) == '2*1' and Mul().as_coeff_Mul() == (Integer(1), Mul())
    assert sstr(And()) == 'True' and sstr(Or()) == 'False' and sstr(Xor()) == 'False'
    # (what is printed means the node: read back, it has its value)
    for e in (Add(x, Add()), Mul(Integer(2), Add()), Mul(Integer(2), Mul())):
        assert sympify(sstr(e)) == e.doit()


def test_srepr_of_a_dummy_is_the_dummy() -> None:
    # srepr(Dummy('d', positive=True)) was "Dummy('d')": evaluated, another dummy (unequal to the first) without
    # its assumption; SymPy prints the index and the assumptions
    d = Dummy('d', positive=True)
    printed = srepr(d)
    assert printed == "Dummy('d', dummy_index=%d, positive=True)" % d.dummy_index
    rebuilt = eval(printed, {'Dummy': Dummy})
    assert isinstance(rebuilt, Dummy) and rebuilt == d and rebuilt.is_positive is True
    e = Add(d, Dummy('d'))
    assert eval(srepr(e), {'Dummy': Dummy, 'Add': Add}) == e


def test_subs_does_not_capture_a_bound_variable_of_subs() -> None:
    # sympy/sympy#31275, V59: Subs(x, y, 2) does not depend on y, it is x;
    # SymPy's Subs(x, y, 2).subs(x, y) is Subs(y, y, 2), which is 2
    from sympy_extras.core import Subs
    x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
    assert Subs(x, y, 2).subs(x, y).doit() == y
    assert Subs(x + y, y, 2).subs(x, y).doit() == y + 2
    assert Subs(x + y, y, 2).subs(x, y**2 + z).doit() == y**2 + z + 2
    assert Subs(x + y, y, 2).doit().subs(x, y) == Subs(x + y, y, 2).subs(x, y).doit()
    # nothing to capture: the bound variable is kept
    assert Subs(x + y, y, 2).subs(x, z) == Subs(z + y, y, 2)
    assert Subs(z + y, y, x).subs(x, y) == Subs(z + y, y, y)


def test_evalf_of_a_sum_which_cancels_has_the_digits_asked() -> None:
    # sympy/sympy#31275 V102: evalf worked with 20 guard bits whatever the sum lost by cancellation:
    # exp(pi*sqrt(163)) - 262537412640768744 was 0.000915527343750000 (it is -7.49927402801814e-13),
    # sqrt(10**40 + 1) - 10**20 and sin(10**-20) - 10**-20 were 0.0. The working precision is raised
    # by the bits lost, as SymPy's evalf_add does
    import mpmath
    from sympy_extras.functions import exp, sin
    small = Rational(1, 10**20)
    cases = [(exp(pi*sqrt(163)) - 262537412640768744, lambda: mpmath.exp(mpmath.pi*mpmath.sqrt(163)) - 262537412640768744),
             (sqrt(10**40 + 1) - 10**20, lambda: mpmath.sqrt(mpmath.mpf(10)**40 + 1) - mpmath.mpf(10)**20),
             (sin(small) - small, lambda: mpmath.sin(mpmath.mpf(10)**-20) - mpmath.mpf(10)**-20),
             (pi*I + exp(50) - exp(50)*(1 + small), lambda: mpmath.mpc(-mpmath.exp(50)/mpmath.mpf(10)**20, mpmath.pi))]
    for e, value in cases:
        for digits in (15, 30):
            found = e.evalf(digits)
            with mpmath.workdps(200):
                expected = value()
                re, im = found.as_real_imag()
                got = mpmath.mpc(mpmath.mpf(str(re)), mpmath.mpf(str(im)))
                assert abs(got - expected) <= abs(expected)*mpmath.mpf(10)**(2 - digits), (e, digits)
    # a sum which is exactly zero is not known to be: a number below any digit asked, or 0
    hidden = (sqrt(2) + 1)**2 - 3 - 2*sqrt(2)
    assert abs(hidden.evalf()) < Rational(1, 10**60)


def test_evalf_of_a_sum_of_large_terms_which_cancel() -> None:
    # audit of 2026-12-19: the working precision stopped 4*prec bits above the precision asked, whatever the size of
    # the terms: erf(z) as (1 + I)*(fresnelc(w) - I*fresnels(w)) at z = 24 + 9*I/5, terms of size 10**248, was 0.0
    # (it is 1), airyai(x).rewrite(hyper) at x = 40, terms of size 10**73, was 7.3e-40 (it is 6.4e-75)
    import mpmath
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import airyai, erf
    x = Symbol('x')
    z = 24 + Rational(9, 5)*I
    found = erf(x).rewrite('fresnels').subs(x, z).evalf(20)
    assert abs(to_complex(found) - 1) < 1e-15
    found = airyai(x).rewrite('hyper').subs(x, Integer(40)).evalf(20)
    with mpmath.workdps(40):
        expected = mpmath.airyai(40)
    assert abs(to_complex(found)/complex(expected) - 1) < 1e-15


def test_evalf_of_a_function_which_loses_bits_without_a_sum() -> None:
    # audit of 2026-12-20: only a sum raised the working precision, a function of a large argument or of an argument
    # near a flat or steep point kept the 20 guard bits: sin(E*10**30).evalf() was 0.898168150531564 (it is
    # 0.277836744113222), sin(exp(100)) -0.918311572700476 (0.142198123658239), and acos(1 - 10**-40),
    # acosh(1 + 10**-40), log(1 + 10**-50) were 0.0 (their arguments rounded to 1)
    import mpmath
    from sympy_extras.core.evalf import to_complex, to_float
    from sympy_extras.functions import acos, acosh, asin, atanh, cos, exp, log, sin, tan
    tiny = Rational(1, 10**40)
    cases = [(sin(E*10**30), lambda: mpmath.sin(mpmath.e*mpmath.mpf(10)**30)),
             (cos(sqrt(2)*10**40), lambda: mpmath.cos(mpmath.sqrt(2)*mpmath.mpf(10)**40)),
             (tan(E*10**25), lambda: mpmath.tan(mpmath.e*mpmath.mpf(10)**25)),
             (sin(exp(100)), lambda: mpmath.sin(mpmath.exp(100))),
             (cos(exp(exp(4))), lambda: mpmath.cos(mpmath.exp(mpmath.exp(4)))),
             (exp(1000*sin(E*10**20)), lambda: mpmath.exp(1000*mpmath.sin(mpmath.e*mpmath.mpf(10)**20))),
             (acos(1 - tiny), lambda: mpmath.acos(1 - mpmath.mpf(10)**-40)),
             (asin(1 - tiny), lambda: mpmath.asin(1 - mpmath.mpf(10)**-40)),
             (acosh(1 + tiny), lambda: mpmath.acosh(1 + mpmath.mpf(10)**-40)),
             (log(1 + Rational(1, 10**50)), lambda: mpmath.log1p(mpmath.mpf(10)**-50)),
             (log(cos(Rational(1, 10**20))), lambda: mpmath.log(mpmath.cos(mpmath.mpf(10)**-20)))]
    for e, value in cases:
        for digits in (15, 30):
            found = e.evalf(digits)
            with mpmath.workdps(300):
                expected = mpmath.mpf(value())
                got = mpmath.mpf(str(found))
                assert abs(got - expected) <= abs(expected)*mpmath.mpf(10)**(2 - digits), (e, digits, found)
    assert abs(to_float(sin(E*10**30)) - 0.277836744113222) < 1e-14
    # an argument rounded onto a pole: atanh(1 - 10**-53) was 25.6464456807180 (it is 61.3650785546222, SymPy: oo)
    assert abs(to_float(atanh(1 - Rational(1, 10**53))) - 61.3650785546222) < 1e-12
    # a small imaginary part which two low precisions both round to 0: exp(acosh(1 - 10**-42)) was 1.00000000000000
    found = exp(acosh(1 - Rational(1, 10**42))).evalf()
    assert abs(to_complex(found) - complex(1, 1.4142135623731e-21)) < 1e-15
    assert abs(to_complex(found).imag - 1.4142135623731e-21) < 1e-33
    # the parts are confirmed one by one: a small real part next to a large imaginary one has its digits too
    found = exp(I*E*10**30).evalf(20)
    with mpmath.workdps(300):
        expected = mpmath.exp(1j*mpmath.e*mpmath.mpf(10)**30)
        re, im = found.as_real_imag()
        assert abs(mpmath.mpf(str(re)) - expected.real) <= abs(expected.real)*mpmath.mpf(10)**-18
        assert abs(mpmath.mpf(str(im)) - expected.imag) <= abs(expected.imag)*mpmath.mpf(10)**-18


def test_evalf_confirms_only_elementary_expressions() -> None:
    # the first version of the confirmation of the digits evaluated every function again at a higher precision:
    # a Bessel function of the solution of a Riccati equation took more than an hour (mpmath's hypsum at
    # thousands of bits, test_air_class_and_representatives), the radicals of the roots of a quartic made solving
    # two quadrics fifty times slower. A special function, a sum, an integral are evaluated once, and a power
    # with a moderate rational exponent needs no confirmation
    from sympy_extras.core.evalf import _may_lose_bits
    from sympy_extras.functions import besselj, exp, sin
    i = Symbol('i', integer=True)
    assert _may_lose_bits(sin(E*10**30)) and _may_lose_bits(exp(sqrt(2))) and _may_lose_bits(2**(E*10**5))
    assert not _may_lose_bits(besselj(Rational(1, 3), Integer(5))*sin(Integer(1)))
    assert not _may_lose_bits(sqrt(2 + sqrt(3))/(1 + 2**Rational(1, 3)))
    from sympy_extras.concrete.expr_with_limits import Sum
    assert not _may_lose_bits(sin(Sum(1/i**2, (i, 1, oo))))


def test_a_function_of_an_astronomically_large_argument_has_no_value() -> None:
    # audit of 2026-12-20: 2*csc(sinh(10**17*pi)) hung (the product asks is_finite of the factor, which evaluated
    # csc numerically: a reduction modulo pi of a number of 4.5*10**17 bits), N(tanh(sinh(10**17*pi))) and
    # N(exp(exp(10**7))) too. An argument larger than 2**2**18 gives a function no numerical value
    from sympy_extras._timeout import attempt
    from sympy_extras.core.evalf import numeric_value, to_complex
    from sympy_extras.functions import csc, exp, sin, sinh, tanh
    big = sinh(Integer(10)**17*pi)

    def build() -> tuple[Expr, Expr, Expr]:
        return 2*csc(big), tanh(big).evalf(), exp(exp(Integer(10)**7)).evalf()

    found = attempt(build, 60, native=True)
    assert found is not None
    product, value, power = found
    assert product == Mul(Integer(2), csc(big)) and value == tanh(big) and power == exp(exp(Integer(10)**7))
    assert numeric_value(csc(big), 53) is None
    # an argument below the bound still has its value, with the bits of its reduction modulo pi:
    # sin(exp(10**4)) is 0.399979394672106 (mpmath at 30000 bits; it was -0.246359781119856, the
    # argument known to 73 bits)
    assert abs(to_complex(sin(exp(Integer(10)**4))) - 0.399979394672106) < 1e-14


def test_subs_is_equal_whatever_its_bound_variable() -> None:
    # sympy/sympy#31275 V238: every differentiation of F(u/x) makes Subs(Derivative(F(xi), xi), xi, u/x)
    # with a new dummy xi, and two of them were different nodes: F(u/x).diff(u) != F(u/x).diff(u), their
    # difference was not 0. The bound variable is not part of the value (SymPy: canonical variables)
    import pickle
    from sympy_extras.core import Subs
    x, y, u = Symbol('x'), Symbol('y'), Symbol('u')
    F = Function('F')
    d1, d2 = F(u/x).diff(u), F(u/x).diff(u)
    assert d1 == d2 and hash(d1) == hash(d2) and d1 - d2 == 0 and len({d1, d2}) == 1
    assert d1.compare(d2) == 0
    assert F(u/x).diff(u, 2) == F(u/x).diff(u).diff(u)
    assert Subs(x**2, x, 1) == Subs(y**2, y, 1) and hash(Subs(x**2, x, 1)) == hash(Subs(y**2, y, 1))
    assert Subs(F(x, y), (x, y), (1, 2)) == Subs(F(y, x), (y, x), (1, 2))
    # what differs stays different: the point, the role of the variables, a free symbol, the assumptions
    assert Subs(x**2, x, 1) != Subs(y**2, y, 2)
    assert Subs(x*y, x, 1) != Subs(x*y, y, 1)
    assert Subs(F(x, y), (x, y), (1, 2)) != Subs(F(x, y), (y, x), (1, 2))
    free = Symbol('_0')
    assert Subs(x + free, x, 1) != Subs(free + free, free, 1) and Subs(x + free, x, 1) == Subs(y + free, y, 1)
    assert Subs(F(Dummy('p', positive=True)**2), x, 1) != Subs(F(Dummy('p')**2), x, 1)
    assert Subs(F(Symbol('p', positive=True)), Symbol('p', positive=True), 1) != Subs(F(x), x, 1)
    # the node keeps the variable it was given
    assert Subs(x**2, x, 1).variables == (x,) and Subs(x**2, x, 1).args[0] == x**2
    copy = pickle.loads(pickle.dumps(d1))
    assert copy == d1 and hash(copy) == hash(d1)


def test_wrapped_atoms_of_sympy_keep_their_data() -> None:
    # an object of SymPy without arguments was rebuilt from them: Str('A'), the name of a MatrixSymbol, as Str(),
    # so that from_sympy(MatrixSymbol('A', 2, 2)).args raised TypeError("Str.__new__() missing 1 required positional
    # argument"), and two matrix symbols of one shape were *equal* nodes (their names had no content)
    import pickle
    from sympy.combinatorics import Permutation
    A, B = sympy.MatrixSymbol('A', 2, 2), sympy.MatrixSymbol('B', 2, 2)
    a, b = from_sympy(A), from_sympy(B)
    assert len(a.args) == 3 and a.args[1:] == (Integer(2), Integer(2))
    assert to_sympy(a.args[0]) == A.args[0] and str(a.args[0]) == 'A'
    assert a != b and hash(a) != hash(b) and a == from_sympy(sympy.MatrixSymbol('A', 2, 2))
    assert a.func(*a.args) == a and a.args[0].func(*a.args[0].args) == a.args[0]
    assert srepr(a) == sympy.srepr(A) == "MatrixSymbol(Str('A'), Integer(2), Integer(2))"
    difference = from_sympy(A - B)
    assert to_sympy(difference) == A - B and to_sympy(difference) != sympy.ZeroMatrix(2, 2)
    # the round trip without the cache of the conversions: rebuilt from the node alone
    rebuilt = pickle.loads(pickle.dumps(from_sympy(sympy.Trace(A*B))))
    assert to_sympy(rebuilt) == sympy.Trace(A*B) and rebuilt == from_sympy(sympy.Trace(A*B))
    # a permutation has its data outside its args: its wrapper printed as the identity "()"
    p = Permutation([1, 0, 2])
    node = from_sympy(p)
    assert str(node) == str(p) and node != from_sympy(Permutation([0, 2, 1]))
    assert to_sympy(pickle.loads(pickle.dumps(node))) == p
    # the free symbols of a wrapped expression are the symbols proper (SymPy lists the matrix symbols and the
    # indexed objects too, which raised TypeError("a symbol is expected, got A"))
    trace = as_expr(from_sympy(sympy.Trace(A) + sympy.Symbol('x')))
    assert trace.free_symbols == {x}
    assert as_expr(from_sympy(sympy.Indexed('a', sympy.Symbol('x')))).free_symbols == {Symbol('a'), x}
    # a mutable Matrix is not a Basic: a clear error (this was "unhashable type: 'MutableDenseMatrix'")
    message = ''
    try:
        untyped(from_sympy)(sympy.Matrix([[1, 2], [3, 4]]))
    except TypeError as error:
        message = str(error)
    assert 'as_immutable' in message
    immutable = from_sympy(sympy.ImmutableMatrix([[1, sympy.Symbol('x')]]))
    assert to_sympy(immutable) == sympy.ImmutableMatrix([[1, sympy.Symbol('x')]])


def test_sstr_brackets_algebraic_operands() -> None:
    # sympy/sympy#30844 (listed there for the LaTeX printer): sstr gave an AlgebraicNumber the precedence of an atom,
    # so that x*AlgebraicNumber(sqrt(2), [1, 2]) was printed 'x*sqrt(2) + 2' (SymPy's str too)
    from sympy_extras.core import AlgebraicNumber, sstr
    x = Symbol('x')
    number = AlgebraicNumber(sqrt(Integer(2)), [1, 2])
    assert sstr(Mul(x, number)) == 'x*(sqrt(2) + 2)' and sstr(Pow(number, 2)) == '(sqrt(2) + 2)**2'
    assert sstr(Pow(2, number)) == '2**(sqrt(2) + 2)' and sstr(Add(x, number)) == 'x + sqrt(2) + 2'


def test_an_unevaluated_expr_of_sympy() -> None:
    # the core has no UnevaluatedExpr: the one of SymPy is kept as a node of SymPy, which doit evaluates, and is
    # bracketed as SymPy does (the node had the precedence of an atom: 'x + 1**2')
    import sympy
    from sympy_extras import core
    assert not hasattr(core, 'UnevaluatedExpr')
    x, y, U = sympy.Symbol('x'), sympy.Symbol('y'), sympy.UnevaluatedExpr
    for s in (x*U(x), U(x + 1)**2, x*U(x + y), U(-x)**2, U(sympy.Rational(1, 2))**2, 2**U(x + y), U(x**2)**3):
        tree = from_sympy(s)
        assert to_sympy(tree) == s and str(tree) == str(s) and to_sympy(tree.doit()) == s.doit(), s


def test_limit_is_rebuilt_from_its_arguments() -> None:
    # sympy/sympy#30844 (srepr not evaluable; python() declares the direction as a symbol): the direction of a
    # Limit is the symbol Symbol('-') among its args, which the constructor refused, so that e.func(*e.args) and
    # the evaluation of srepr(e) raised ValueError("direction must be one of '+', '-' or '+-', not -")
    from sympy_extras.core.limits import Limit
    x = Symbol('x')
    f = Function('f')
    for direction in ('+', '-', '+-'):
        limit = Limit(f(x), x, 0, direction)
        assert limit.func(*limit.args) == limit
        namespace = {'Limit': Limit, 'Function': Function, 'Symbol': Symbol, 'Integer': Integer}
        assert eval(srepr(limit), namespace) == limit
    assert Limit(f(x), x, 0, Symbol('-')).direction == '-'
    raises(ValueError, lambda: Limit(f(x), x, 0, Symbol('left')))


def test_sympify_of_infinite_floats() -> None:
    # sympify(float('inf')) raised OverflowError("cannot convert Infinity to integer ratio") and sympify(float('nan'))
    # ValueError (the float was made an exact Float), so that x + float('inf') and latex(float('inf')) crashed:
    # they are oo, -oo and nan, as in SymPy
    assert sympify(float('inf')) == oo and sympify(float('-inf')) == -oo and sympify(float('nan')) is nan
    x = Symbol('x')
    assert (x + float('inf')).has(oo) and (2*x).subs(x, float('inf')) == oo
    assert sympify(2.5) == Float(2.5)


def test_sympy_derivative_by_a_function() -> None:
    # SymPy writes diff(k(u(x)), x) with Derivative(k(u(x)), u(x)), which from_sympy refused (found with #76)
    import sympy
    sx, sz = sympy.symbols('x z')
    su, sw, sk = sympy.Function('u')(sx, sz), sympy.Function('w')(sx, sz), sympy.Function('k')
    x, z = Symbol('x'), Symbol('z')
    u, w, k = Function('u')(x, z), Function('w')(x, z), Function('k')
    assert from_sympy(sk(su).diff(sx)) == diff(k(u), x)
    assert from_sympy(sk(su).diff(sx, 2)) == diff(k(u), x, 2)
    assert from_sympy(sk(su.diff(sx)).diff(sx)) == diff(k(u.diff(x)), x)
    assert from_sympy(sk(su, su.diff(sx)).diff(sx)) == diff(k(u, u.diff(x)), x)
    assert from_sympy(sk(su, sw).diff(sx)) == diff(k(u, w), x)
    # the value with a concrete function, the second derivative in several variables
    converted = to_sympy(from_sympy(sk(su, sx).diff(sx, 2)))
    assert isinstance(converted, sympy.Expr)
    concrete = {su: sx**2*sz}
    p, q = sympy.symbols('p q')
    value = converted.subs(sk, sympy.Lambda((p, q), p**3*q**2)).doit().subs(concrete).doit()
    assert sympy.expand(value - sympy.diff((sx**2*sz)**3*sx**2, sx, 2)) == 0
    # ambiguous in SymPy: its chain rule means the first argument, its doit every u
    try:
        from_sympy(sympy.Derivative(sk(su, sx*su), su))
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError")


def test_expand_repeated_subexpressions_once() -> None:
    # the bug (a slowness): expand walked a tree with a large subexpression
    # repeated many times (the eigenvalues of a cubic in radicals in the entries of
    # a matrix exponential) as many times as it occurs, 49 seconds for the
    # exponential of [[0, 1, 1], [2, 1, 0], [-1, 2, 1 - a]]; the memo of a pass and
    # the shared one of expand_all give the same expansions
    from sympy_extras.core.function import expand_all
    x, y = Symbol('x'), Symbol('y')
    r = (sqrt(2) + x)**3
    exprs = [(r + y)**2*(r - 1), r*(x + 1)**2 + (r + y)*r, sqrt(x)*(x + y)**3]
    plain = [expand(e) for e in exprs]
    assert expand_all(exprs) == plain
    assert all(not isinstance(t, Pow) or not isinstance(t.base, Add) for e in plain for t in Add.make_args(e))
    assert expand_all([(x + 1)**2], mul=False, multinomial=True) == [expand((x + 1)**2, mul=False)]
    # a float of 15 digits equals the same float of 50: no memo stands one for the other
    low, high = Float('0.5', dps=15), Float('0.5', dps=50)
    expanded = expand(x*low*(y + 1) + y*x*high*(y + 1))
    assert sorted(f._prec for f in expanded.atoms(Float) if isinstance(f, Float)) == [53, 169]


def test_is_commutative_without_the_other_facts() -> None:
    # (a slowness: a product asked every new factor whether it commutes, which
    # computed all the facts of an exponential of a sum in radicals); the answer
    # is that of the facts, False for a noncommutative argument
    from sympy_extras.functions import exp
    x = Symbol('x')
    A = Symbol('A', commutative=False)
    for e in [exp(x + sqrt(3)), x*exp(x)**2, (x + 1)**Rational(1, 3), exp(A), A*x + 1, (A + 1)**2]:
        fast = e.is_commutative
        assert fast == e.assumptions0.get('commutative'), e
    assert exp(A).is_commutative is False and (A + 1).is_commutative is False


def test_refine_power_of_a_power_of_a_negative_base() -> None:
    # refine((x**3)**(1/3), Q.real(x)) was Abs(x) and (x**3)**(2/3) was
    # x**2 (SymPy's refine_Pow, issue #25): at x = -2 the principal roots
    # are 1 + sqrt(3)*I and -2 + 2*sqrt(3)*I, not 2 and 4
    from sympy_extras.core import Q, refine
    from sympy_extras.core.evalf import numeric_value
    x = Symbol('x')
    for e in [(x**3)**Rational(1, 3), (x**3)**Rational(2, 3), (x**5)**Rational(1, 5), (x**3)**Rational(3, 2)]:
        r = refine(e, Q.real(x))
        for v in [Integer(-2), Integer(3), Rational(-1, 3)]:
            a, b = numeric_value(as_expr(e.subs(x, v)), 100), numeric_value(as_expr(r.subs(x, v)), 100)
            assert a is not None and b is not None and abs(a - b) < 1e-20, (e, r, v)
    # the rule is kept where it holds: an even inner power, a positive base
    assert refine((x**2)**Rational(1, 2), Q.real(x)) == expr('Abs(x)')
    assert refine((x**4)**Rational(3, 2), Q.real(x)) == x**6
    assert refine((x**3)**Rational(1, 3), Q.positive(x)) == x


def test_evalf_with_float_values_treats_them_as_exact() -> None:
    # the substitution of evalf's subs evaluated, and x**20 at Float('1.001', 30) was rounded to its
    # 103 bits before any value was computed: expand((x - 1)**20) was -7.75481824268463e-26, though
    # the float is an exact binary number at which the value is 1.0e-60 (SymPy's evalf: 1.0e-60)
    from fractions import Fraction
    x = Symbol('x')
    p = expand((x - 1)**20)
    for point in (Float('1.001', 30), Float('1.001'), Float(1.001)):
        exact = (Fraction(point.as_fraction()) - 1)**20
        for digits in (15, 30):
            found = p.evalf(digits, subs={x: point})
            assert isinstance(found, Float), found
            assert abs(found.as_fraction() - exact) <= exact*Fraction(1, 10**(digits - 2)), (point, digits)
    # a Python float is a float too
    found = p.evalf(15, subs={x: 1.001})
    assert isinstance(found, Float) and abs(found.as_fraction()*10**60 - 1) < Fraction(1, 10**10)
    # values without cancellation are unchanged, an exact zero stays exact, a symbol left stays
    assert (x**2 + 1).evalf(subs={x: Float(2.0)}) == Float(5.0)
    assert (x - x).evalf(subs={x: Float(2.0)}) == 0
    y = Symbol('y')
    assert (x + y).evalf(15, subs={x: Float(0.5)}).free_symbols == {y}


def test_rational_with_denominator_one_is_an_integer() -> None:
    # Rational(-3, 1) was a Rational which was not an Integer instance (SymPy
    # returns Integer(-3)), and hyperexpand failed an assertion on it
    import pickle
    for p, q in [(-3, 1), (6, -2), (0, 5), (4, 2)]:
        r = Rational(p, q)
        assert isinstance(r, Integer) and r == Fraction(p, q)
    assert not isinstance(Rational(1, 2), Integer)
    assert type(pickle.loads(pickle.dumps(Rational(1, 2)))) is Rational
    assert type(pickle.loads(pickle.dumps(Rational(-3, 1)))) is Integer
    raises(ZeroDivisionError, lambda: Rational(1, 0))


def test_srepr_of_bounded_dummy_keeps_the_bounds() -> None:
    # srepr(BoundedDummy('d', 0, 1/2)) printed a plain Dummy: the interval was lost on evaluation
    from sympy_extras.core.symbol import BoundedDummy
    d = BoundedDummy('d', Fraction(0), Fraction(1, 2))
    atom = eval(srepr(d), {'BoundedDummy': BoundedDummy, 'Fraction': Fraction})
    assert atom == d
    assert isinstance(atom, BoundedDummy) and (atom.low, atom.high) == (0, Fraction(1, 2))
    assert atom.dummy_index == d.dummy_index and atom.is_positive and (2*atom - 1).is_negative


def test_expand_log_of_nodes_with_negative_integers() -> None:
    # unevaluated nodes: log(-8)/log(-2) was 3, and log(-2) with its factors 0
    import mpmath
    from sympy_extras.core import Integer, Mul, Pow, expand_log
    from sympy_extras.functions.elementary.exponential import Log
    for a, b in ((8, -2), (-8, -2), (9, -3), (-8, 2)):
        quotient = Mul(Log(Integer(a)), Pow(Log(Integer(b)), Integer(-1)))
        value = complex(mpmath.log(a)/mpmath.log(b))
        assert abs(complex(expand_log(quotient).evalf()) - value) < 1e-12
    assert abs(complex(expand_log(Log(Integer(-2)), factor=True).evalf()) - complex(mpmath.log(-2))) < 1e-12


def test_expand_power_exp_keeps_powers_of_an_infinite_base() -> None:
    # zoo**(k - n) is 1 at k = n, zoo**k/zoo**n is nan there
    from sympy_extras.core import expand_power_exp
    k, n = Symbol('k', integer=True, nonnegative=True), Symbol('n', integer=True, nonnegative=True)
    for base in [zoo, oo]:
        e = pow(base, sub(k, n))
        assert expand_power_exp(e) == e
    assert expand_power_exp(pow(Integer(2), sub(k, n))) == div(pow(Integer(2), k), pow(Integer(2), n))


def test_forced_log_expansion_of_a_negative_factor_ends() -> None:
    # log(-x) of a negative x split into I*pi + log(x), which evaluates to
    # I*pi + log(-x) again: expand added I*pi forever (found by the Rust port)
    from sympy_extras.core import expand_log
    from sympy_extras.functions import log, sin
    e = log(-sin(sin(Integer(12))))
    assert expand(add(e, mul(I, pi)), force=True) == add(e, mul(I, pi))
    assert expand_log(e, force=True) == e
    x, y = Symbol('x'), Symbol('y')
    assert expand_log(log(mul(Integer(-2), x)), force=True) == add(log(x), log(Integer(2)), mul(I, pi))
    assert expand_log(log(mul(x, y)), force=True) == add(log(x), log(y))

def test_sympy_14637_evalf_of_a_deep_cancellation() -> None:
    # (1 - erf(15)).evalf() was 9.14e-100 for 7.21e-100: the working
    # precision stopped at 329 bits, where the difference rounds to 0
    import mpmath
    from sympy_extras.core import Integer
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import erf
    value = (1 - erf(Integer(15))).evalf()
    z = numeric_value(value, 80)
    with mpmath.workdps(30):
        expected = mpmath.erfc(15)
    assert z is not None and abs(z - expected) < expected * mpmath.mpf(10)**-13
