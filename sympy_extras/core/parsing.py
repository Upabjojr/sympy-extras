"""The parser of ``sympify`` for strings: arithmetic expressions in Python's
syntax, as SymPy's ``parse_expr`` reads them with its standard
transformations.

Numbers are integers or decimals (``Integer``, ``Float``; ``1/2`` is the
quotient of two integers, ``Rational(1, 2)``), imaginary literals, each one
number (``2j`` is ``2*I``, so that ``1/2j`` is ``-I/2``), and repeated
decimals (``0.[3]`` is ``1/3``, ``1.2[34]`` is ``611/495``, one rational
also without evaluation); names are the constants
(``pi``, ``E``, ``I``, ``oo``, ...), the functions (``sin(x)``,
``log(x, 2)``, ``besselj(n, x)``: SymPy's names) and otherwise symbols, or
undefined functions when called (``f(x)``), except the other names which
SymPy calls (``Eq(x, y)``, ``O(x)``, ``S(1)``, ``diff(x**2, x)``) and the names of the Booleans and of the sets (``true``,
``Reals``), which are outside the grammar. Python's builtin functions are
symbols as names (``id``, ``sum``) and, called, what ``parse_expr`` makes
of them: ``abs(x)`` is ``Abs(x)``, ``max`` and ``min`` are ``Max`` and
``Min``, ``pow(x, y)`` is ``x**y``; the others (``round(x)``, ``len(x)``)
are outside the grammar. A call may say ``evaluate=True`` or
``evaluate=False``, which decides for that call (``sin(0,
evaluate=False)`` is the node ``sin(0)``; within ``evaluate(False)`` no
function evaluates). The operators are ``+``,
``-``, ``*``, ``/``, ``%`` (``Mod``), ``//`` (``floor`` of the quotient, as
SymPy's ``Expr.__floordiv__``), ``**`` (right associative, binding tighter than a
unary sign: ``-x**2`` is ``-(x**2)``), with parentheses and calls; without
evaluation a chain ``x + y + z`` or ``x*y/z`` is one ``Add`` or ``Mul`` and a
group in parentheses stays one term. The
unevaluated nodes ``Integral``, ``Sum``, ``Product``, ``Limit`` and
``Derivative`` are read with SymPy's argument forms (``(x, 0, 1)``,
``x, 2``, ``(x, 2)``, ``dir='-'``) as far as the native nodes have them: an
integral in several variables is the nested integrals and ``(x, a)`` of an
integral, the antiderivative at ``a``, is ``Subs(Integral(f, x), x, a)``; a
symbolic order of differentiation, a sum or a product without bounds
(SymPy refuses them too) and a variable which is not a symbol are outside
the grammar.
Boolean formulas are read by :func:`parse_boolean`, which ``sympify`` asks
when the text is no expression: the connectives ``~``, ``&``, ``^``,
``|`` (``y ^ x`` is ``Xor(y, x)``, as it prints and as ``parse_expr``
reads it; ``sympy.sympify`` reads the power there), one comparison
``<``, ``<=``, ``>``, ``>=``, the constants ``true`` and ``false`` and the
calls ``And``, ``Or``, ``Not``, ``Xor``, ``Implies``, ``Equivalent``,
``Eq``, ``Ne``, ``Lt``, ``Le``, ``Gt``, ``Ge``, ``ITE``; the conditions of
``Piecewise((e1, c1), (e2, c2), ...)`` too.
Anything else is :class:`ParseUnsupported`: ``sympify`` then asks the
registered bridge, if any.

Examples
========

>>> from sympy_extras.core.parsing import parse
>>> parse('x**2 + 1'), parse('sin(x)**2 + cos(x)**2'), parse('(x**2 - 1)/(x - 1)')
(x**2 + 1, sin(x)**2 + cos(x)**2, (x**2 - 1)/(x - 1))
>>> parse('2/3 + 0.5'), parse('-x**2'), parse('2**-1'), parse('f(2*x + 4*y)'), parse('log(8, 2)')
(1.16666666666667, -x**2, 1/2, f(2*x + 4*y), 3)
>>> parse('x + x', evaluate=False)
x + x
>>> parse('Integral(x**2, (x, 0, 1))'), parse('Sum(1/k**2, (k, 1, oo))'), parse('Derivative(f(x), x, 2)')
(Integral(x**2, (x, 0, 1)), Sum(k**(-2), (k, 1, oo)), Derivative(f(x), (x, 2)))
>>> parse("Limit(1/x, x, 0, dir='-')"), parse('Integral(x*y, x, (y, 0, 1))')
(Limit(1/x, x, 0, dir='-'), Integral(Integral(x*y, x), (y, 0, 1)))
>>> parse('1/2j'), parse('0.[3]'), parse('(x + x) % y', evaluate=False), parse('7 // 2'), parse('abs(x)')
(-I/2, 1/3, Mod(x + x, y), 3, Abs(x))
"""
from __future__ import annotations

import importlib
import inspect
import re
from dataclasses import dataclass
from typing import Callable, Optional, Union

from ._foreign_names import SYMPY_CALLABLE_NAMES, SYMPY_CONSTANT_NAMES
from .basic import Basic
from .expr import Expr
from .logic import Boolean
# imported by sympify inside its function (the core is loaded by then)
from .function import DefinedFunction
from .symbol import Symbol

__all__ = ['parse', 'parse_boolean', 'ParseUnsupported']


class ParseUnsupported(ValueError):
    """The text is outside the grammar of the native parser."""


# a number is one token: a repeated decimal (0.2[1]), or an integer or a decimal with an optional
# imaginary suffix (2j, 2.5j: 1/2j is 1/(2*I), sympy/sympy#32051 PS1)
_TOKEN = re.compile(r'\s*(?:(?P<number>(?:\d+\.\d*|\.\d*)\[\d+\]'
                    r'|(?:\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|\d+)[jJ]?)'
                    r'|(?P<name>[A-Za-z_][A-Za-z_0-9]*)'
                    r"""|(?P<string>'[^'\\]*'|"[^"\\]*")"""
                    r'|(?P<op>\*\*|//|<=|>=|[-+*/%(),=\[\]<>&|^~]))')

#: a token: its kind ('number', 'name', 'string', 'op', 'end') and its text
Token = tuple[str, str]

#: the unevaluated nodes read with SymPy's argument forms
_NODE_NAMES = frozenset({'Integral', 'Sum', 'Product', 'Limit', 'Derivative'})

#: Python's builtin functions (``types.BuiltinFunctionType`` in ``builtins``, Python 3.10-3.12), which
#: SymPy's ``parse_expr`` puts in its namespace: called, they are not undefined functions of those names
#: (``abs(x)`` is ``Abs(x)``; sympy/sympy#32051 PS26); as names alone they are symbols
_PYTHON_BUILTINS = frozenset({
    'abs', 'aiter', 'all', 'anext', 'any', 'ascii', 'bin', 'breakpoint', 'callable', 'chr', 'compile', 'delattr',
    'dir', 'divmod', 'eval', 'exec', 'format', 'getattr', 'globals', 'hasattr', 'hash', 'hex', 'id', 'input',
    'isinstance', 'issubclass', 'iter', 'len', 'locals', 'max', 'min', 'next', 'oct', 'open', 'ord', 'pow', 'print',
    'repr', 'round', 'setattr', 'sorted', 'sum', 'vars'})

#: the builtins which name a function of the core (``parse_expr`` binds ``max`` and ``min`` to
#: ``Max`` and ``Min``, and Python's ``abs`` calls ``Abs``)
_BUILTIN_FUNCTIONS: dict[str, str] = {'abs': 'Abs', 'max': 'Max', 'min': 'Min'}


@dataclass(frozen=True)
class _Argument:
    """An argument of ``Integral``, ``Sum``, ``Product``, ``Limit`` or
    ``Derivative``: an expression (one item), a tuple or a list of
    expressions (``grouped``), or a string (``Limit``'s direction), with
    the name of its keyword if it has one."""

    items: tuple[Expr, ...]
    grouped: bool
    string: Optional[str]
    keyword: Optional[str]


def _tokens(text: str) -> list[Token]:
    out: list[Token] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        m = _TOKEN.match(stripped, position)
        if m is None or m.end() == position:
            raise ParseUnsupported('cannot parse %r at %d' % (text, position))
        kind = m.lastgroup
        assert kind is not None
        out.append((kind, m.group(kind)))
        position = m.end()
    out.append(('end', ''))
    return out


class _Parser:
    """Recursive descent over the tokens, building the core's expressions."""

    def __init__(self, text: str, evaluate: bool) -> None:
        self.tokens = _tokens(text)
        self.position = 0
        self.evaluate = evaluate
        self.text = text

    def peek(self) -> Token:
        return self.tokens[self.position]

    def take(self) -> Token:
        token = self.tokens[self.position]
        self.position += 1
        return token

    def expect(self, op: str) -> None:
        kind, value = self.take()
        if kind != 'op' or value != op:
            raise ParseUnsupported('expected %r in %r' % (op, self.text))

    def parse(self) -> Expr:
        e = self.sum()
        if self.peek()[0] != 'end':
            raise ParseUnsupported('unexpected %r in %r' % (self.peek()[1], self.text))
        return e

    def sum(self) -> Expr:
        terms = [self.product()]
        while self.peek() in (('op', '+'), ('op', '-')):
            op = self.take()[1]
            right = self.product()
            terms.append(right if op == '+' else self.negate(right))
        return self.add(*terms)

    def product(self) -> Expr:
        factors = [self.unary()]
        while self.peek() in (('op', '*'), ('op', '/'), ('op', '%'), ('op', '//')):
            op = self.take()[1]
            right = self.unary()
            if op == '*':
                factors.append(right)
            elif op == '/':
                factors.append(self.power_of(right, -1))
            else:
                # % and // bind as * and / do, from the left: x*y % z is (x*y) % z; their operands are
                # read as the rest (without evaluation (x + x) % y is Mod(x + x, y), sympy/sympy#32051 PS11)
                left = self.mul(*factors)
                factors = [self.modulo(left, right) if op == '%' else self.floor_quotient(left, right)]
        return self.mul(*factors)

    def unary(self) -> Expr:
        if self.peek() == ('op', '-'):
            self.take()
            return self.negate(self.unary())
        if self.peek() == ('op', '+'):
            self.take()
            return self.unary()
        return self.power()

    def power(self) -> Expr:
        base = self.call()
        if self.peek() == ('op', '**'):
            self.take()
            return self.pow(base, self.unary())
        return base

    def call(self) -> Expr:
        kind, value = self.take()
        if kind == 'number':
            return self.number(value)
        if kind == 'op' and value == '(':
            e = self.sum()
            self.expect(')')
            return e
        if kind != 'name':
            raise ParseUnsupported('unexpected %r in %r' % (value, self.text))
        if self.peek() == ('op', '(') and value == 'Piecewise':
            return self.piecewise_node()
        if self.peek() == ('op', '(') and value in _NODE_NAMES:
            self.take()
            arguments: list[_Argument] = []
            if self.peek() != ('op', ')'):
                arguments.append(self.argument())
                while self.peek() == ('op', ','):
                    self.take()
                    arguments.append(self.argument())
            self.expect(')')
            try:
                return self.node(value, arguments)
            except ParseUnsupported:
                raise
            except (TypeError, ValueError, NotImplementedError) as error:
                # what the constructors refuse (a limit at a point depending
                # on the variable, a negative order, ...)
                raise ParseUnsupported('%s in %r' % (error, self.text)) from None
        if self.peek() == ('op', '('):
            self.take()
            args: list[Expr] = []
            evaluate: Optional[bool] = None
            if self.peek() != ('op', ')'):
                while True:
                    if self.peek() == ('name', 'evaluate') and self.tokens[self.position + 1] == ('op', '='):
                        evaluate = self.evaluate_keyword()
                    elif evaluate is not None:
                        raise ParseUnsupported('an argument after evaluate= in %r' % (self.text,))
                    else:
                        args.append(self.sum())
                    if self.peek() != ('op', ','):
                        break
                    self.take()
            self.expect(')')
            return self.function(value, args, self.evaluate if evaluate is None else evaluate, evaluate is not None)
        return self.name(value)

    def evaluate_keyword(self) -> bool:
        """The value of ``evaluate=True`` or ``evaluate=False`` in a call:
        the caller's choice for that call (``sin(0, evaluate=False)`` is
        the node, also without evaluation; sympy/sympy#32051 PS17)."""
        self.take()
        self.take()
        kind, value = self.take()
        if kind != 'name' or value not in ('True', 'False'):
            raise ParseUnsupported('evaluate=%s in %r' % (value, self.text))
        return value == 'True'

    # -- Piecewise: pairs of an expression and a Boolean formula

    def condition(self) -> Boolean:
        """A Boolean formula at the current position (that of a pair of a
        ``Piecewise``), read by the parser of the formulas."""
        from .logic import to_boolean
        sub = _BooleanParser(self.text, self.evaluate)
        sub.position = self.position
        found = sub.comparison()
        self.position = sub.position
        try:
            return to_boolean(found)
        except TypeError:
            raise ParseUnsupported('the condition %s in %r' % (found, self.text)) from None

    def piecewise_node(self) -> Expr:
        """``Piecewise((e1, c1), (e2, c2), ...)`` as ``str`` prints it."""
        from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
        self.expect('(')
        pairs: list[tuple[Expr, Boolean]] = []
        while True:
            self.expect('(')
            e = self.sum()
            self.expect(',')
            pairs.append((e, self.condition()))
            self.expect(')')
            if self.peek() != ('op', ','):
                break
            self.take()
        self.expect(')')
        try:
            return piecewise(*pairs) if self.evaluate else Piecewise(*pairs)
        except (TypeError, ValueError) as error:
            raise ParseUnsupported('%s in %r' % (error, self.text)) from None

    # -- the arguments of Integral, Sum, Product, Limit and Derivative

    def argument(self) -> _Argument:
        keyword: Optional[str] = None
        if self.peek()[0] == 'name' and self.tokens[self.position + 1] == ('op', '='):
            keyword = self.take()[1]
            self.take()
        kind, value = self.peek()
        if kind == 'string':
            self.take()
            return _Argument((), False, value[1:-1], keyword)
        if kind == 'op' and value in ('(', '['):
            group = self.group()
            if group is not None:
                return _Argument(group, True, None, keyword)
        return _Argument((self.sum(),), False, None, keyword)

    def group(self) -> Optional[tuple[Expr, ...]]:
        """The items of a tuple or of a list which is a whole argument;
        ``None``, with nothing consumed, for a parenthesised expression."""
        start = self.position
        close = ')' if self.take()[1] == '(' else ']'
        items: list[Expr] = []
        commas = 0
        while self.peek() != ('op', close):
            items.append(self.sum())
            if self.peek() != ('op', ','):
                break
            self.take()
            commas += 1
        self.expect(close)
        whole = self.peek() in (('op', ','), ('op', ')'))
        if whole and (commas > 0 or close == ']'):
            return tuple(items)
        self.position = start
        return None

    def node(self, name: str, arguments: list[_Argument]) -> Expr:
        if not arguments or arguments[0].grouped or arguments[0].string is not None \
                or arguments[0].keyword is not None:
            raise ParseUnsupported('%s(...) in %r' % (name, self.text))
        expr = arguments[0].items[0]
        rest = arguments[1:]
        if name == 'Limit':
            return self.limit_node(expr, rest)
        if any(a.string is not None or a.keyword is not None for a in rest):
            raise ParseUnsupported('%s(...) in %r' % (name, self.text))
        if name == 'Integral':
            return self.integral_node(expr, rest)
        if name == 'Derivative':
            return self.derivative_node(expr, rest)
        return self.sum_node(name, expr, rest)

    def the_symbol(self, e: Expr) -> Symbol:
        if not isinstance(e, Symbol):
            raise ParseUnsupported('%s is not a symbol in %r' % (e, self.text))
        return e

    def the_free_symbol(self, e: Expr) -> Symbol:
        # SymPy's: without variables, the only free symbol of the expression
        free = e.free_symbols
        if len(free) != 1:
            raise ParseUnsupported('the variable of %s is not given in %r' % (e, self.text))
        return next(iter(free))

    def limit_node(self, expr: Expr, rest: list[_Argument]) -> Expr:
        from .limits import Limit
        direction = '+'
        if len(rest) == 3 and rest[2].string is not None and rest[2].keyword in (None, 'dir'):
            direction = rest[2].string
            rest = rest[:2]
        if len(rest) != 2 or any(a.grouped or a.string is not None or a.keyword is not None for a in rest):
            raise ParseUnsupported('Limit(...) in %r' % (self.text,))
        return Limit(expr, self.the_symbol(rest[0].items[0]), rest[1].items[0], direction)

    def integral_node(self, expr: Expr, rest: list[_Argument]) -> Expr:
        integral = importlib.import_module('sympy_extras.integrals.integral')
        build: Callable[..., Basic] = integral.Integral
        if not rest:
            return as_expr_checked(build(expr, self.the_free_symbol(expr)), self.text)
        result = expr
        for a in rest:
            # SymPy's Integral(f, x, y) integrates over x first: the nested
            # integrals (the native node has one variable)
            if len(a.items) == 1:
                result = as_expr_checked(build(result, self.the_symbol(a.items[0])), self.text)
            elif len(a.items) == 3:
                result = as_expr_checked(build(result, self.the_symbol(a.items[0]), a.items[1], a.items[2]),
                                         self.text)
            elif len(a.items) == 2:
                # (x, a), the antiderivative at a: the substitution in the
                # indefinite integral (the native node has not this form)
                from .function import Subs
                variable = self.the_symbol(a.items[0])
                result = Subs(as_expr_checked(build(result, variable), self.text), variable, a.items[1])
            else:
                raise ParseUnsupported('the limit %s of an integral in %r' % (a.items, self.text))
        return result

    def sum_node(self, name: str, expr: Expr, rest: list[_Argument]) -> Expr:
        limits = importlib.import_module('sympy_extras.concrete.expr_with_limits')
        build: Callable[..., Basic]
        if name == 'Sum':
            build = limits.sum_ if self.evaluate else limits.Sum
        else:
            build = limits.product_ if self.evaluate else limits.Product
        triples: list[tuple[Symbol, Expr, Expr]] = []
        for a in rest:
            if not a.grouped or len(a.items) != 3:
                raise ParseUnsupported('%s requires values for lower and upper bounds in %r' % (name, self.text))
            triples.append((self.the_symbol(a.items[0]), a.items[1], a.items[2]))
        if not triples:
            raise ParseUnsupported('%s requires limits in %r' % (name, self.text))
        return as_expr_checked(build(expr, *triples), self.text)

    def derivative_node(self, expr: Expr, rest: list[_Argument]) -> Expr:
        from .function import Derivative
        from .numbers import Integer
        counts: list[tuple[Symbol, Expr]] = []
        after_symbol = False
        for a in rest:
            if a.grouped:
                if len(a.items) != 2:
                    raise ParseUnsupported('the variable %s of a derivative in %r' % (a.items, self.text))
                # (x, 2), or a symbolic order (x, n)
                counts.append((self.the_symbol(a.items[0]), a.items[1]))
                after_symbol = False
            elif isinstance(a.items[0], Integer):
                if not after_symbol:
                    raise ParseUnsupported('the order %s must follow a variable in %r' % (a.items[0], self.text))
                counts[-1] = (counts[-1][0], a.items[0])
                after_symbol = False
            else:
                counts.append((self.the_symbol(a.items[0]), Integer(1)))
                after_symbol = True
        if not rest:
            counts.append((self.the_free_symbol(expr), Integer(1)))
        if self.evaluate:
            # SymPy's constructor: the orders 0 dropped, the derivative of a
            # derivative merged
            counts = [c for c in counts if c[1] != 0]
            if isinstance(expr, Derivative):
                counts = list(expr.variable_orders) + counts
                expr = expr.expr
            if not counts:
                return expr
        try:
            return Derivative(expr, *counts)
        except (TypeError, ValueError) as error:
            # an order which is not a nonnegative integer
            raise ParseUnsupported('%s in %r' % (error, self.text))

    # -- the leaves and the nodes

    def number(self, text: str) -> Expr:
        from fractions import Fraction

        from .numbers import Float, I, Integer, number_from_fraction
        if text[-1] in 'jJ':
            # an imaginary literal is one number, 2*I as parse_expr writes it: 1/2j is 1/(2*I) = -I/2 and
            # 2j**2 is -4 (sympy/sympy#32051 PS1: SymPy read 1/2*I and 2*I**2)
            return self.mul(self.number(text[:-1]), I)
        if text[-1] == ']':
            # a repeated decimal pre.post[repetend], an exact number: 0.[3] is 1/3, 1.5[0] is 3/2 (SymPy
            # raised TypeError for a repetend of zeros, PS15) and one number also without evaluation
            # (SymPy's was the unevaluated sum 0 + 0 + 1/3, PS31)
            decimal, repetend = text[:-1].split('[')
            pre, post = decimal.split('.')
            scale = 10**len(post)
            value = Fraction(int(pre or '0')) + Fraction(int(post or '0'), scale) \
                + Fraction(int(repetend), scale*(10**len(repetend) - 1))
            return number_from_fraction(value)
        if text.isdigit():
            return Integer(int(text))
        return Float(text)

    def name(self, text: str) -> Expr:
        from .numbers import Catalan, E, EulerGamma, GoldenRatio, I, TribonacciConstant, nan, oo, pi, zoo
        constants: dict[str, Expr] = {'pi': pi, 'E': E, 'I': I, 'oo': oo, 'zoo': zoo, 'nan': nan,
                                      'EulerGamma': EulerGamma, 'Catalan': Catalan, 'GoldenRatio': GoldenRatio,
                                      'TribonacciConstant': TribonacciConstant}
        found = constants.get(text)
        if found is None and text in SYMPY_CONSTANT_NAMES:
            raise ParseUnsupported('%s in %r' % (text, self.text))  # true, Reals: not symbols of that name
        return found if found is not None else Symbol(text)

    def function(self, text: str, args: list[Expr], evaluate: bool, keyword: bool = False) -> Expr:
        """The call of ``text`` on ``args``, evaluated or not (``keyword``:
        the call says ``evaluate=``, which only SymPy's functions take)."""
        from .function import Function
        from .numbers import Integer, Rational
        if text in _PYTHON_BUILTINS:
            if keyword:
                raise ParseUnsupported('%s(..., evaluate=...) in %r' % (text, self.text))
            if text == 'pow' and len(args) == 2:
                return self.pow(args[0], args[1])
            if text not in _BUILTIN_FUNCTIONS:
                # round(x), len(x), sum(x), id(x): Python's functions, not undefined functions
                # named so (sympy/sympy#32051 PS26); the bridge, if any, has Python's meaning
                raise ParseUnsupported('%s(...) in %r' % (text, self.text))
            text = _BUILTIN_FUNCTIONS[text]
        if text in ('Rational', 'Integer'):
            if keyword or not all(isinstance(a, Integer) for a in args) \
                    or not 1 <= len(args) <= (2 if text == 'Rational' else 1):
                raise ParseUnsupported('%s of %s in %r' % (text, args, self.text))
            p, q = int(args[0]), (int(args[1]) if len(args) == 2 else 1)
            return Rational(p, q) if q != 1 else Integer(p)
        if text == 'Mod' and len(args) == 2:
            # Mod is an Application of the core, not a DefinedFunction: without
            # this it would be read as an undefined function named Mod
            return self.modulo(args[0], args[1], evaluate)
        if not evaluate:
            # the roots are functions which build powers: unevaluated ones here
            from .power import Pow
            if text == 'sqrt' and len(args) == 1:
                return Pow(args[0], Rational(1, 2))
            if text == 'cbrt' and len(args) == 1:
                return Pow(args[0], Rational(1, 3))
            if text == 'root' and len(args) == 2 and isinstance(args[1], Integer) and int(args[1]) != 0:
                return Pow(args[0], Rational(1, int(args[1])))
        f = _function_of(text, evaluate, len(args))
        if f is None:
            if text in SYMPY_CALLABLE_NAMES or keyword:
                # Eq(x, y), Derivative(f(x), x), O(x), S(1), diff(x**2, x): a class or
                # a function of SymPy which this parser has not, not an undefined
                # function of that name
                raise ParseUnsupported('%s(...) in %r' % (text, self.text))
            return as_expr_checked(Function(text)(*args), self.text)
        try:
            inspect.signature(f).bind(*args)
        except TypeError:
            # sin(x, 2), identity_function(x): a wrong number of arguments
            # (issue #78; a TypeError raised inside f is not caught)
            raise ParseUnsupported('%s with %d arguments in %r' % (text, len(args), self.text)) from None
        except ValueError:
            pass  # no signature to check
        return as_expr_checked(f(*args), self.text)

    def add(self, *terms: Expr) -> Expr:
        """The sum of ``terms``; without evaluation one node for a chain
        ``x + y + z`` (as SymPy's ``parse_expr`` builds it: the binary nodes
        nested 500 deep made the printer recurse too deep, sympy/sympy#32051
        PS16), a group in parentheses stays one term."""
        from .add import Add, add
        if len(terms) == 1:
            return terms[0]
        if not self.evaluate:
            return Add(*terms)
        e = terms[0]
        for t in terms[1:]:
            e = add(e, t)
        return e

    def mul(self, *factors: Expr) -> Expr:
        """The product of ``factors``, as :meth:`add` for the sums."""
        from .mul import Mul, mul
        if len(factors) == 1:
            return factors[0]
        if not self.evaluate:
            return Mul(*factors)
        e = factors[0]
        for f in factors[1:]:
            e = mul(e, f)
        return e

    def modulo(self, a: Expr, b: Expr, evaluate: Optional[bool] = None) -> Expr:
        from .mod import Mod, mod
        if not (self.evaluate if evaluate is None else evaluate):
            return Mod(a, b)
        try:
            return mod(a, b)
        except ZeroDivisionError:
            # Mod(x, 0), x % 0: Python's error, which escaped sympify
            raise ParseUnsupported('modulo by zero in %r' % (self.text,)) from None

    def floor_quotient(self, a: Expr, b: Expr) -> Expr:
        """``a // b``: the floor of the quotient, as SymPy's ``Expr.__floordiv__``."""
        from sympy_extras.functions.elementary.integers import Floor, floor
        quotient = self.mul(a, self.power_of(b, -1))
        return floor(quotient) if self.evaluate else Floor(quotient)

    def negate(self, a: Expr) -> Expr:
        from .numbers import Integer, Number
        if not self.evaluate and isinstance(a, Number):
            return -a
        return self.mul(Integer(-1), a)

    def pow(self, a: Expr, b: Expr) -> Expr:
        from .power import Pow, pow
        return pow(a, b) if self.evaluate else Pow(a, b)

    def power_of(self, a: Expr, n: int) -> Expr:
        from .numbers import Integer
        return self.pow(a, Integer(n))


def as_expr_checked(b: Basic, text: str) -> Expr:
    if not isinstance(b, Expr):
        raise ParseUnsupported('%r is not an expression' % (text,))
    return b


#: a function of the core by SymPy's name
NamedFunction = Callable[..., Basic]


def _function_of(name: str, evaluate: bool, count: int) -> Optional[NamedFunction]:
    """The evaluating function of that name (``sympy_extras.functions``,
    then the classes' ``apply``), or the class itself without evaluation;
    ``None`` for an unknown name (an undefined function)."""
    import sympy_extras.functions as functions
    classes = _classes_by_name()
    cls = classes.get(name)
    if not evaluate and cls is not None and (cls.variadic or count in cls.nargs):
        return cls
    candidate: Union[object, None] = vars(functions).get(name)
    if callable(candidate) and not (isinstance(candidate, type) and issubclass(candidate, DefinedFunction)):
        return candidate
    if cls is not None:
        return cls.apply
    return None


_CLASSES: dict[str, type[DefinedFunction]] = {}


def _classes_by_name() -> dict[str, type[DefinedFunction]]:
    if not _CLASSES:
        importlib.import_module('sympy_extras.functions')  # the classes register by being defined
        # (the table is filled at once: another thread parsing meanwhile
        # found it not empty and took the half of it for the whole)
        found: dict[str, type[DefinedFunction]] = {}

        def walk(c: type) -> None:
            subclasses: list[type] = c.__subclasses__()
            for s in subclasses:
                if issubclass(s, DefinedFunction) and s.function_name != 'f':
                    found.setdefault(s.function_name, s)
                walk(s)
        walk(DefinedFunction)
        _CLASSES.update(found)
    return _CLASSES


def parse(text: str, evaluate: bool = True) -> Expr:
    """The expression of ``text`` (``ParseUnsupported`` outside the grammar)."""
    return _Parser(text, evaluate).parse()


#: the constants and the calls of the Boolean formulas
_TRUTH_NAMES = frozenset({'true', 'True', 'false', 'False'})
_BOOLEAN_CALLS = frozenset({'And', 'Or', 'Not', 'Xor', 'Implies', 'Equivalent', 'ITE', 'Eq', 'Ne', 'Lt', 'Le', 'Gt',
                            'Ge'})
_ARITHMETIC = frozenset({'+', '-', '*', '/', '**'})
_COMPARISONS: dict[str, str] = {'<': 'Lt', '<=': 'Le', '>': 'Gt', '>=': 'Ge'}


class _BooleanParser(_Parser):
    """The Boolean formulas above the expressions, with Python's
    precedence of the operators: one comparison ``<``, ``<=``, ``>``,
    ``>=`` of two expressions, then ``|``, then ``^``, then ``&``, then
    ``~``; a formula in parentheses, the constants ``true`` and
    ``false`` and the calls ``And``, ``Or``, ``Not``, ``Xor``,
    ``Implies``, ``Equivalent``, ``Eq``, ``Ne``, ``Lt``, ``Le``, ``Gt``,
    ``Ge`` are operands. A symbol is a Boolean variable where an operator
    asks for one."""

    def formula(self) -> Boolean:
        found = self.comparison()
        if self.peek()[0] != 'end':
            raise ParseUnsupported('unexpected %r in %r' % (self.peek()[1], self.text))
        if not isinstance(found, Boolean):
            # an expression alone is read by the parser of the expressions
            raise ParseUnsupported('no Boolean formula in %r' % (self.text,))
        return found

    def connective(self, name: str, items: list[Basic]) -> Boolean:
        from .logic import And, Not, Or, Xor, and_, not_, or_, to_boolean, xor
        try:
            operands = [to_boolean(item) for item in items]
            if name == 'Not':
                return not_(operands[0]) if self.evaluate else Not(operands[0])
            if name == 'And':
                return and_(*operands) if self.evaluate else And(*operands)
            if name == 'Or':
                return or_(*operands) if self.evaluate else Or(*operands)
            return xor(*operands) if self.evaluate else Xor(*operands)
        except (TypeError, ValueError) as error:
            # what is no Boolean: 2 ^ 3 (SymPy refuses it too)
            raise ParseUnsupported('%s in %r' % (error, self.text)) from None

    def chain(self, op: str, name: str, operand: Callable[[], Basic]) -> Basic:
        items = [operand()]
        while self.peek() == ('op', op):
            self.take()
            items.append(operand())
        return items[0] if len(items) == 1 else self.connective(name, items)

    def disjunction(self) -> Basic:
        return self.chain('|', 'Or', self.exclusive)

    def exclusive(self) -> Basic:
        return self.chain('^', 'Xor', self.conjunction)

    def conjunction(self) -> Basic:
        return self.chain('&', 'And', self.negation)

    def negation(self) -> Basic:
        if self.peek() == ('op', '~'):
            self.take()
            return self.connective('Not', [self.negation()])
        return self.operand()

    def comparison(self) -> Basic:
        """A formula, or the comparison of two expressions: the
        comparisons bind less than the connectives in Python (``x < y &
        z`` compares ``x`` with ``y & z``, which SymPy refuses too), so
        that a relation under a connective is in parentheses, as it is
        printed."""
        left = self.disjunction()
        kind, op = self.peek()
        if kind != 'op' or op not in _COMPARISONS:
            return left
        self.take()
        right = self.disjunction()
        if not isinstance(left, Expr) or not isinstance(right, Expr) or self.peek()[1] in _COMPARISONS:
            # a formula compared, or a chain of comparisons
            raise ParseUnsupported('a comparison in %r' % (self.text,))
        return self.relation(_COMPARISONS[op], left, right)

    def relation(self, name: str, left: Expr, right: Expr) -> Boolean:
        from .relational import Eq, Ge, Gt, Le, Lt, Ne, eq, ge, gt, le, lt, ne
        evaluating: dict[str, Callable[[Expr, Expr], Boolean]] = {'Eq': eq, 'Ne': ne, 'Lt': lt, 'Le': le, 'Gt': gt,
                                                                  'Ge': ge}
        classes: dict[str, Callable[[Expr, Expr], Boolean]] = {'Eq': Eq, 'Ne': Ne, 'Lt': Lt, 'Le': Le, 'Gt': Gt, 'Ge': Ge}
        try:
            return evaluating[name](left, right) if self.evaluate else classes[name](left, right)
        except (TypeError, ValueError) as error:
            # an order of numbers which are not real: I < 1
            raise ParseUnsupported('%s in %r' % (error, self.text)) from None

    def operand(self) -> Basic:
        from .logic import false, true
        kind, value = self.peek()
        following = self.tokens[self.position + 1] if kind != 'end' else ('end', '')
        if kind == 'name' and value in _TRUTH_NAMES and following != ('op', '('):
            self.take()
            return true if value in ('true', 'True') else false
        if kind == 'name' and value in _BOOLEAN_CALLS and following == ('op', '('):
            self.take()
            self.take()
            arguments: list[Basic] = []
            if self.peek() != ('op', ')'):
                arguments.append(self.comparison())
                while self.peek() == ('op', ','):
                    self.take()
                    arguments.append(self.comparison())
            self.expect(')')
            return self.called(value, arguments)
        if kind == 'op' and value == '(':
            # a formula in parentheses; an expression in parentheses is a factor of a larger one
            start = self.position
            self.take()
            inner: Optional[Basic] = None
            try:
                inner = self.comparison()
                self.expect(')')
            except ParseUnsupported:
                inner = None
            if isinstance(inner, Boolean):
                if self.peek()[0] == 'op' and self.peek()[1] in _ARITHMETIC:
                    raise ParseUnsupported('arithmetic on a formula in %r' % (self.text,))
                return inner
            self.position = start
        return self.sum()

    def called(self, name: str, arguments: list[Basic]) -> Boolean:
        from .logic import ITE, Equivalent, Implies, equivalent, implies, ite, to_boolean
        if name in ('And', 'Or', 'Xor') or (name == 'Not' and len(arguments) == 1):
            return self.connective(name, arguments)
        if name in ('Eq', 'Ne', 'Lt', 'Le', 'Gt', 'Ge') and len(arguments) == 2:
            left, right = arguments
            if isinstance(left, Expr) and isinstance(right, Expr):
                return self.relation(name, left, right)
        try:
            operands = [to_boolean(item) for item in arguments]
            if name == 'Implies' and len(operands) == 2:
                return implies(operands[0], operands[1]) if self.evaluate else Implies(operands[0], operands[1])
            if name == 'ITE' and len(operands) == 3:
                return ite(*operands) if self.evaluate else ITE(*operands)
            if name == 'Equivalent' and operands:
                return equivalent(*operands) if self.evaluate else Equivalent(*operands)
        except (TypeError, ValueError) as error:
            raise ParseUnsupported('%s in %r' % (error, self.text)) from None
        raise ParseUnsupported('%s(...) in %r' % (name, self.text))


def parse_boolean(text: str, evaluate: bool = True) -> Boolean:
    """The Boolean formula of ``text``: the connectives ``~``, ``&``,
    ``^``, ``|`` as the printers write them, comparisons, the constants
    and the calls of the connectives and of the relations
    (``ParseUnsupported`` outside the grammar, and for an expression
    which is no formula). ``^`` is the exclusive or, as SymPy's
    ``parse_expr`` reads it (``sympy.sympify`` reads the power).

    >>> from sympy_extras.core.parsing import parse_boolean
    >>> parse_boolean('y ^ x'), parse_boolean('y ^ x', evaluate=False), parse_boolean('Implies(a, b & c)')
    (x ^ y, y ^ x, Implies(a, b & c))
    """
    return _BooleanParser(text, evaluate).formula()
