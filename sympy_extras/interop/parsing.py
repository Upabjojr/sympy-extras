"""SymPy's ``parse_expr`` as the bridge's parser of ``sympify``: what the
native parser (:mod:`sympy_extras.core.parsing`) does not read.

The standard transformations of ``parse_expr`` are used, with these
changes (sympy/sympy#32051):

- an imaginary literal is one number: ``2j!`` is ``factorial(2*I)``
  (``auto_number`` wrote ``2*I`` without parentheses, so that a neighbouring
  ``!``, ``**`` or ``/`` took ``I`` alone: ``2*factorial(I)``; PS1);
- the operand of a postfix ``!`` is the primary before it, with its
  calls, subscripts and attributes, and never a keyword: ``not pi!`` is
  ``not factorial(pi)`` (SymPy: ``factorial(False)``, PS5) and ``f(x)!``,
  ``x.subs(x, 3)!``, ``S.Half!``, ``[3][0]!`` are factorials (SymPy: errors,
  PS18);
- a ``lambda`` with a second ``:`` (a dict or a slice in its body, a nested
  lambda) is refused: ``lambda_notation`` turned every ``:`` into ``,``, so
  that ``{1: x}`` was the set ``{1, x}`` (PS2);
- the text must be one expression, also without evaluation (SymPy's
  ``evaluateFalse`` took the value of the first statement: ``x[0] = 5`` was
  ``5``, ``x + x; y`` was ``x + x``, PS27);
- without evaluation, a power, sum or product of SymPy's scalar classes
  with a matrix argument is refused (``MatrixSymbol('A', 2, 2)**2`` was the
  scalar ``Pow``, not ``MatPow``, PS12).

Examples
========

>>> from sympy_extras.interop.parsing import parse_with_sympy
>>> parse_with_sympy('2j!', True), parse_with_sympy('Symbol("x").subs(x, 3)!', True)
(factorial(2*I), 6)
"""
from __future__ import annotations

import keyword
from tokenize import ERRORTOKEN, NAME, NUMBER, OP, STRING, untokenize

import sympy
from sympy.core.basic import Basic as SymPyBasic
from sympy.matrices.expressions.matexpr import MatrixExpr
from sympy.matrices.matrixbase import MatrixBase
from sympy.parsing.sympy_parser import (auto_number, auto_symbol, lambda_notation, parse_expr,
    repeated_decimals)

__all__ = ['parse_with_sympy']

#: a token of Python's tokenizer, as the transformations of ``parse_expr`` see it
Token = tuple[int, str]
#: the names of ``parse_expr`` (its ``local_dict`` and ``global_dict``)
Names = dict[str, object]

_CLOSING: dict[str, str] = {')': '(', ']': '[', '}': '{'}


def _lambda_signature(tokens: list[Token], local_dict: Names, global_dict: Names) -> list[Token]:
    """A ``lambda`` with one ``:`` only (``lambda_notation`` makes every
    ``:`` a comma: a dict in the body became a set)."""
    if tokens and tokens[0] == (NAME, 'lambda') and sum(1 for t in tokens if t == (OP, ':')) > 1:
        raise SyntaxError('a lambda with a dict, a slice or a lambda in its body')
    return tokens


def _imaginary_literals(tokens: list[Token], local_dict: Names, global_dict: Names) -> list[Token]:
    """``2j`` in parentheses, so that ``auto_number``'s ``2*I`` is one
    operand (run before ``auto_number``)."""
    result: list[Token] = []
    for token in tokens:
        if token[0] == NUMBER and token[1][-1] in 'jJ':
            result.extend([(OP, '('), token, (OP, ')')])
        else:
            result.append(token)
    return result


def _is_atom_name(token: Token) -> bool:
    return token[0] == NAME and (not keyword.iskeyword(token[1]) or token[1] in ('True', 'False', 'None'))


def _opening(tokens: list[Token], close: int) -> int:
    """The index of the bracket which the one at ``close`` closes."""
    depth = 0
    for j in range(close, -1, -1):
        kind, value = tokens[j]
        if kind == OP and value in _CLOSING:
            depth += 1
        elif kind == OP and value in ('(', '[', '{'):
            depth -= 1
            if depth == 0:
                return j
    raise SyntaxError('unbalanced brackets before !')


def _operand_start(tokens: list[Token]) -> int:
    """Where the operand of a ``!`` at the end of ``tokens`` begins: the
    primary (a name, a number, a string, a bracketed group) with its
    trailers (calls, subscripts, attributes)."""
    i = len(tokens) - 1
    while True:
        if i < 0:
            raise SyntaxError('! without an operand')
        kind, value = tokens[i]
        if kind == OP and value in _CLOSING:
            j = _opening(tokens, i)
            before = tokens[j - 1] if j > 0 else (OP, '')
            if value != '}' and (_is_atom_name(before) or before[0] == STRING
                                 or (before[0] == OP and before[1] in _CLOSING)):
                i = j - 1  # a call or a subscript of what precedes
                continue
            start = j
        elif _is_atom_name(tokens[i]) or kind in (NUMBER, STRING):
            start = i
        else:
            # an operator or a keyword: 'not !' has no operand
            raise SyntaxError('! without an operand')
        if start > 0 and tokens[start - 1] == (OP, '.'):
            i = start - 2  # an attribute of what precedes
            continue
        return start


def _factorial_notation(tokens: list[Token], local_dict: Names, global_dict: Names) -> list[Token]:
    """``x!`` and ``x!!``: ``factorial`` and ``factorial2`` of the primary
    before them (run after ``auto_symbol`` and ``auto_number``)."""
    result: list[Token] = []
    bangs = 0
    for kind, value in tokens:
        if value == '!' and kind in (OP, ERRORTOKEN):
            bangs += 1
            continue
        if bangs:
            if bangs > 2:
                raise SyntaxError('more than two ! in a row')
            start = _operand_start(result)
            name = 'factorial' if bangs == 1 else 'factorial2'
            result = result[:start] + [(NAME, name), (OP, '(')] + result[start:] + [(OP, ')')]
            bangs = 0
        result.append((OP if kind == ERRORTOKEN else kind, value))
    return result


def _single_expression(tokens: list[Token], local_dict: Names, global_dict: Names) -> list[Token]:
    """The transformed text compiles as one expression (``evaluate=False``
    parses statements and takes the value of the first one)."""
    compile(untokenize(tokens), '<string>', 'eval')
    return tokens


_TRANSFORMATIONS = (_lambda_signature, lambda_notation, auto_symbol, repeated_decimals, _imaginary_literals,
                    auto_number, _factorial_notation, _single_expression)


def _scalar_node_of_matrices(e: SymPyBasic) -> bool:
    """Whether a ``Pow``, ``Add`` or ``Mul`` (SymPy's scalar classes) in
    ``e`` has a matrix argument."""
    for node in sympy.preorder_traversal(e):
        if type(node) in (sympy.Pow, sympy.Add, sympy.Mul) \
                and any(isinstance(a, (MatrixExpr, MatrixBase)) for a in node.args):
            return True
    return False


def parse_with_sympy(text: str, evaluate: bool) -> SymPyBasic:
    """The SymPy object of ``text`` read by ``parse_expr`` with the
    corrected standard transformations (``SyntaxError``, ``ValueError``
    and the errors of the evaluated code when there is none)."""
    parsed = parse_expr(text, transformations=_TRANSFORMATIONS, evaluate=evaluate)
    if not isinstance(parsed, SymPyBasic):
        raise ValueError("cannot parse %r" % (text,))
    if not evaluate and _scalar_node_of_matrices(parsed):
        raise ValueError("a scalar power, sum or product of matrices in %r" % (text,))
    return parsed
