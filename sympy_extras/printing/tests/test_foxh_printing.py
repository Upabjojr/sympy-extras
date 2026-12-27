"""Pretty and LaTeX printing of the Fox H-function (the rules were missing
when the node was added: both printers fell back to the constructor
form, and the coverage tests listed ``FoxH`` without a rule)."""

from __future__ import annotations

from sympy_extras.core import Rational, Symbol
from sympy_extras.functions.special.foxh import FoxH
from sympy_extras.printing.latex import latex
from sympy_extras.printing.pretty import pretty

z = Symbol('z')
H = FoxH([(1, Rational(1, 2))], [], [(0, 1), (Rational(1, 3), 2)], [], z)


def test_pretty_fox_h_function() -> None:
    assert pretty(H, use_unicode=False) == (
        '| |2, 1 /    (1, 1/2)        |  \\\n'
        '|-|     |                    | z|\n'
        '| |1, 2 \\(0, 1), (1/3, 2)    |  /')
    assert pretty(H, use_unicode=True) == (
        '\u2502 \u25022, 1 \u239b    (1, 1/2)        \u2502  \u239e\n'
        '\u251c\u2500\u2524     \u239c                    \u2502 z\u239f\n'
        '\u2502 \u25021, 2 \u239d(0, 1), (1/3, 2)    \u2502  \u23a0')


def test_latex_fox_h_function() -> None:
    assert latex(H) == (
        r'{H_{1, 2}^{2, 1}\left(\begin{matrix} \left(1, \frac{1}{2}\right) &  \\'
        r'\left(0, 1\right), \left(\frac{1}{3}, 2\right) &  \end{matrix} \middle| {z} \right)}')
