# An experimental core: unevaluating classes, evaluating functions

`sympy_extras.core` is a proposal for a replacement of `sympy.core` written
from scratch. It keeps the names, the methods and the evaluated forms of
SymPy's core, and changes one thing: **the classes build the node they are
asked for and nothing else**, while **the evaluation of SymPy's constructors
is done by functions** of the same name in lower case.

```python
>>> from sympy_extras.core import Symbol, Add, Mul, Pow, add, mul, pow
>>> x = Symbol('x')
>>> Add(x, x)            # a node with the arguments (x, x)
x + x
>>> Add(x, x).args
(x, x)
>>> add(x, x)            # SymPy's Add(x, x)
2*x
>>> x + x                # the operators call the functions
2*x
>>> Mul(2, x, 0), mul(2, x, 0), Pow(x, 0), pow(x, 0)
(2*x*0, 0, x**0, 1)
>>> Add(x, Mul(2, x)).doit()   # doit rebuilds the tree with the functions
3*x

```

This is the rule already followed by `sympy.matrices.expressions`
(`MatAdd(A, A)` is not `2*A`) and by every class of this package (AGENTS.md,
rule 7): a constructor whose return type is the class can be typed, a
constructor which returns a different object in trivial cases cannot. The
whole package is checked by mypy in strict mode, with no `Any`, no `cast`
and no `# type: ignore`: `Add.args` is a `tuple[Expr, ...]`, `Pow.base` an
`Expr`, `Rational.p` an `int`, `symbols` a `tuple[Symbol, ...]` or a
`Symbol` (SymPy's convention, kept; a typed caller uses `Symbol` for one).

## What is the same as `sympy.core`

Everything a user of SymPy's core relies on keeps its name and its meaning:

| `sympy.core` | here | notes |
| --- | --- | --- |
| `Basic`, `Atom`, `Expr`, `AtomicExpr` | the same | `args`, `func`, `atoms`, `free_symbols`, `has`, `count`, `xreplace`, `subs`, `doit`, `sort_key`, `compare`, the `is_Add`/`is_Mul`/... flags |
| `Symbol`, `Dummy`, `symbols` | the same | assumptions as keywords; `Symbol('x', positive=True) != Symbol('x')` |
| `Integer`, `Rational`, `Float`, `pi`, `E`, `I`, `oo`, `zoo`, `nan`, `S` | the same | `Rational(2, 4)` is `1/2` (a representation, not an evaluation); `Float` keeps its binary value and precision |
| `Add`, `Mul`, `Pow` | unevaluating classes + `add`, `mul`, `pow` | also `sub`, `div`, `neg`, `sqrt`, `cbrt`, `root` |
| `Mod` | unevaluating class + `mod` | `x % 3` calls `mod`; SymPy's reductions (`Mod(2*n, 2)` is `0`, `Mod(x + 3, 3)` is `Mod(x, 3)`) |
| `Function('f')`, `AppliedUndef`, `Lambda`, `Derivative`, `Subs`, `diff`, `expand`, `expand_*`, `count_ops`, `nfloat`, `arity`, `FunctionClass` | the same | `Function` is a factory function, the base class of applications is `Application`, the base class of function objects is `FunctionClass`; `f(2*x).diff(x)` gives the `Subs` SymPy gives |
| `Order` (`O`) | unevaluating class + `order` | sums and products with an order term are evaluated by SymPy; `series`, `removeO`, `getO`, `getn` |
| `Wild`, `WildFunction`, `match`, `matches`, `replace`, `find`, `count` | the same | a backtracking matcher with SymPy's conventions (sums and products as multisets, solving for a lone wild) |
| `Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge` (and the long names), `Rel` | unevaluating classes + `eq`, `ne`, `lt`, `le`, `gt`, `ge` | `x < 1` calls `lt`; `canonical`, `negated`, `reversed` |
| `S.true`, `S.false` | `true`, `false` | atoms with a truth value |
| `And`, `Or`, `Not`, `Xor`, `Implies`, `Equivalent`, `ITE`, `Nand`, `Nor`, `Xnor`, `LatticeOp`, `BooleanFunction` | unevaluating classes + `and_`, `or_`, `not_`, `xor`, `implies`, `equivalent`, `ite` | the operators `&`, `\|`, `~`, `^`, `>>`, `<<` of symbols, relations and predicates call the functions; `And(y, x) == And(x, y)`; the printing (`z & (x \| y)`, `~(x & y)`, `Implies(x, y)`) is SymPy's |
| `Q`, `ask`, `Predicate`, `AppliedPredicate`, `AssumptionsContext`, `global_assumptions`, `assuming`, `refine` | the same | `Q.positive(x)` never evaluates; `ask` reads conjunctive assumptions as facts and answers by the old assumptions, the rest is asked to SymPy's solver; handlers with `Q.positive.register(cls)`; `refine` is SymPy's with this `Q` |
| `EulerGamma`, `Catalan`, `GoldenRatio`, `TribonacciConstant`, `AlgebraicNumber`, `Dict`, `RealNumber` | the same | `AlgebraicNumber` reduces the coefficients modulo the minimal polynomial of the root, in its `args` too (SymPy's `args` keep them as given, and equal numbers are not equal) |
| `sympify`, `SympifyError`, `Tuple`, `evalf`, `N`, `comp`, `seterr`, `default_sort_key`, `ordered` | the same | strings are read by the native parser (`core.parsing`, with and without evaluation: arithmetic with `%` and `//`, imaginary literals, repeated decimals, the functions, and the nodes `Integral`, `Sum`, `Product`, `Limit`, `Derivative` with SymPy's argument forms); what is outside its grammar goes to SymPy's parser when the bridge is loaded (`interop.parsing`, the standard transformations with the corrections of sympy/sympy#32051) |
| the `is_*` assumptions | all of SymPy's predicates: the ones above and `extended_positive`, ..., `extended_nonzero`, `hermitian`, `antihermitian`, `algebraic`, `transcendental`, `composite`, `noninteger`, `polar` | a table of implications and structural rules on sums, products and powers; the facts of a node are cached on the node; `assumptions`, `check_assumptions`, `failing_assumptions`, `common_assumptions` |
| the methods of `Expr` | the same: `as_coeff_Mul`, `as_base_exp`, `as_independent`, `as_coeff_exponent`, `as_coefficient`, `as_content_primitive`, `extract_additively`, `extract_multiplicatively`, `equals`, `as_real_imag`, `conjugate`, `adjoint`, `transpose`, `as_terms`, `round`, `is_polynomial`, `is_rational_function`, `is_algebraic_expr`, `is_constant`, `is_comparable`, `as_dummy`, `dummy_eq`, `has_free`, `rcall`, `as_leading_term`, `leadterm`, `removeO`, `getO`, `getn`, ... | the structural ones are written here (the leading term of a polynomial, rational or algebraic expression too); `series`, `nseries`, `lseries`, `aseries`, `limit`, `simplify`, `factor`, `cancel`, `apart`, `collect`, `together`, `powsimp`, `radsimp`, `ratsimp`, `trigsimp`, `nsimplify`, `integrate`, `as_poly`, `invert`, `rewrite` and the leading term of a function convert to SymPy, call it and convert back; `fps` and `fourier_series` are native (`sympy_extras.series.formal`, `fourier`), SymPy's only for wrapped foreign nodes |
| `evaluate`, `distribute`, `global_parameters`, `cacheit`, `clear_cache`, `Transform`, the kinds, `preorder_traversal`, `postorder_traversal`, `bottom_up`, `use`, `iterargs`, `iterfreeargs`, `igcd`, `ilcm`, `igcdex`, `mod_inverse`, `integer_nthroot`, `integer_log`, `num_digits`, `trailing`, `factor_terms`, `gcd_terms`, `factor_nc`, `vectorize`, `var`, `greeks`, `call_highest_priority`, `_op_priority`, the exceptions | the same | `with evaluate(False): x + x` gives `Add(x, x)`; `cacheit` keeps the signature of the function; `factor_terms` and `gcd_terms` are ported from SymPy's `exprtools` (`Factors`, `Term`, the radicals of `as_content_primitive`); `factor_nc` goes through SymPy |
| `Basic.compare`, the order of `args` | the same | sums and products store their arguments in the order of SymPy's `compare` (the numbers, then by class, then by content: `(x + y + n).args` is `(x, y, n)` for an integer `n`), `sort_key` is the order of `default_sort_key` |
| `str`, `srepr` | the same notation | `x**2 + 2*x + 1`, `-x*y/(2*z)`, `sqrt(x)`, `1/x`, `Eq(x, y)`, `x < 1`, `O(x**2)`, `Subs(f(x), x, 2)`, `2*(Mod(x, 3))`, `a_` |

The evaluated forms are SymPy's: `add`, `mul` and `pow` flatten, collect
the terms with the same non-numerical part (`x**y*x**(2*y)` is
`x**(3*y)`, `x**y*x**z` stays), multiply numerical bases with the same
exponent (`sqrt(2)*sqrt(3)` is `sqrt(6)`), distribute a number alone over
a sum (`2*(x + y)`), extract perfect powers (`sqrt(12)` is `2*sqrt(3)`,
`(-8)**(1/3)` is `2*(-1)**(1/3)`), rationalise (`(1/3)**(1/2)` is
`sqrt(3)/3`), reduce powers of `-1` and `I`, keep noncommutative factors in
order, and absorb into the infinities what SymPy absorbs (`oo + p` is `oo`
for a real `p`, `zoo*(1 + I)` is `zoo`). The test
`core/tests/test_core_known.py` checks them against SymPy on a table of
known forms and on random expressions, including derivatives, expansions,
substitutions and numerical values.

```python
>>> from sympy_extras.core import sqrt, Rational, I, oo, Symbol, S
>>> x, y = Symbol('x'), Symbol('y')
>>> sqrt(8), sqrt(2)*sqrt(6), Rational(1, 3)**S.Half, (-8)**Rational(1, 3), (-4)**S.Half
(2*sqrt(2), 2*sqrt(3), sqrt(3)/3, 2*(-1)**(1/3), 2*I)
>>> 2**x*3**x, x**y*x**(2*y), (2*x)**2, (4*x)**S.Half, -(x + y), x*(x + y)
(6**x, x**(3*y), 4*x**2, 2*sqrt(x), -x - y, x*(x + y))
>>> A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)
>>> A*B - B*A, A*A*B, (A*B)**2
(A*B - B*A, A**2*B, (A*B)**2)
>>> oo + x, oo + Symbol('p', positive=True), oo - oo, 1/S.Zero
(x + oo, oo, nan, zoo)

```

```python
>>> from sympy_extras.core import Wild, Mod, Order, Function, evaluate, count_ops, Symbol, sympify, S, sqrt
>>> x, y, n = Symbol('x'), Symbol('y'), Symbol('n', integer=True)
>>> a, b = Wild('a'), Wild('b')
>>> (2*x + 3).match(a*x + b) == {a: 2, b: 3}, (x*y + 2*x).replace(a*x, a)
(True, y + 2/x)
>>> x % 3, Mod(x, 3).args, (2*n) % 2, Mod(7, 3).doit(), (x + 3) % 3
(Mod(x, 3), (x, 3), 0, 1, Mod(x, 3))
>>> sympify('sin(x)').series(x, 0, 5), (x + Order(x**2)).removeO(), Order(x + x**2).doit()
(x - x**3/6 + O(x**5), x, O(x))
>>> f = Function('f')
>>> f(2*x).diff(x), (sympify('sin(x)**2 + cos(x)**2')).simplify(), (x**2 + 2*x + 1).factor()
(2*Subs(Derivative(f(_xi_1), _xi_1), _xi_1, 2*x), 1, (x + 1)**2)
>>> with evaluate(False):
...     e = x + x
>>> e.args, (n**2 + 1).is_positive, (n + S.Half).is_noninteger, sqrt(2).is_algebraic, count_ops(x**2 + 2*x + 1, visual=True)
((x, x), True, True, True, 2*ADD + MUL + POW)

```

## Where it differs

* **The classes never evaluate.** `Add(x, x)` is `x + x`; `Pow(x, 0)` is
  `x**0`; `Eq(x, x)` is a relation, not `True`. SymPy's `evaluate=False`
  flag does not exist, it is the default; `expr.doit()` is the opposite.
  `xreplace` is purely structural (it rebuilds with the constructors), while
  `subs` evaluates the nodes it rebuilds, as SymPy's `subs` does:

  ```python
  >>> from sympy_extras.core import Symbol, Integer
  >>> x, y = Symbol('x'), Symbol('y')
  >>> (x + y).xreplace({x: Integer(2)}).args, (x + y).subs(x, 2)
  ((2, y), y + 2)

  ```

* **`Rational(2, 1)` is a `Rational` instance**, equal to `Integer(2)`, with
  the same hash; the evaluating functions always return an `Integer` for an
  integral value. `Integer(2) == 2`, `Rational(1, 2) == Fraction(1, 2)`,
  `hash(Integer(2)) == hash(2)`, and, as in SymPy 1.14, `Float(2.0)` is not
  `Integer(2)`.
* **Two symbols with the same name and the same closure of assumptions are
  equal**, as in SymPy; the closure is computed by the implications of
  `core/assumptions.py` and `assumptions0` shows it.
* **`Function('f')` returns an `UndefinedFunction` object**, not a class
  (SymPy makes a class per name); `f(x)` is an `AppliedUndef`, whose `func`
  is `f`. The functions of SymPy which have no class here are reached
  through `SymPyFunction` of `sympy_extras.interop` (`sin`, `exp`, `log`,
  `gamma`, ... have native classes in `sympy_extras.functions`; the
  example wraps SymPy's `sin` to show the wrapper):
  `SymPyFunction(sympy.sin)(x)` is an unevaluated node, `doit`, `diff`,
  `evalf` and the assumptions of such a node go through SymPy. This is also
  how `from_sympy` represents them, so that the round trip is exact.

  ```python
  >>> import sympy
>>> from sympy_extras.core import Symbol, diff, sympify
>>> from sympy_extras.interop import SymPyFunction
  >>> x = Symbol('x')
  >>> sin = SymPyFunction(sympy.sin)
  >>> sin(0), sin(0).doit(), diff(sin(x**2), x), sympify('x*exp(x)').diff(x)
  (sin(0), 0, 2*x*cos(x**2), x*exp(x) + exp(x))

  ```

* **`diff` of an undefined function stays a `Derivative`** (SymPy writes
  `Subs(Derivative(f(_xi), _xi), _xi, 2*x)` for `f(2*x)`; there is no `Subs`
  here).
* **`Float` holds its value as a dyadic rational with its precision in bits**
  (what a binary float is); mpmath is used for printing and for the
  transcendental operations. `Float(2.5)` prints `2.50000000000000` alone
  and `2.5` inside an expression, as SymPy's printer does.
* **`E**x` is `exp(x)`**, as in SymPy: `pow(E, a)` is SymPy's `exp(a)`
  (an `AppliedSymPyFunction`), whose `as_base_exp` is `(E, a)`, so that
  products collect exponentials as SymPy does (`exp(x)*exp(-x)` is `1`,
  `exp(x)*exp(2*x)` is `exp(3*x)`, `exp(x)*exp(y)` stays).
* **Every object of SymPy converts.** What has a class here is converted to
  it; a function of SymPy becomes an `AppliedSymPyFunction`; anything else
  (`Integral`, `Sum`, `Piecewise`, `And`, a set, ...) becomes a generic
  `SymPyExprNode` or `SymPyNode` which keeps the class of SymPy and the
  converted arguments, prints as SymPy prints it, and whose `doit` and
  assumptions are SymPy's. The methods of `Expr` which are algorithms of
  other packages of SymPy (`series`, `limit`, `simplify`, `factor`,
  `integrate`, `as_poly`, ...) are forwarded this way, in one line each.
* **Pattern matching** follows SymPy's conventions, with structural matches
  searched before solved ones: `(2*x + 3).match(a*x + b)` is `{a: 2, b: 3}`,
  `x.match(a + x)` is `{a: 0}`, `(x**3).match(a*x**2)` is `{a: x}`,
  `S(2).match(a*x)` is `{a: 2/x}`, `(2/x).match(a*x)` is `None`,
  `(x**3).match(x**a*x**b)` is `{a: 0, b: 3}`. In the few ambiguous cases
  where SymPy's search order gives an odd binding
  (`(x**2 + 2*x).match(a*x**2 + b*x)` is `{a: 2/x, b: x}` in SymPy), the
  natural one is found here (`{a: 1, b: 2}`); reproducing that order would
  mean reproducing SymPy's algorithm. SymPy's test on a solved binding is
  applied (the value must not have more operations than the subject:
  `(-E).match(a*x)` is `{a: -E/x}`, `(2/x).match(a*x)` is `None`), and
  `S(1).match(a**b)` is `{b: 0}` with `a` free, as in SymPy.
* **The conventions of the methods are SymPy's**, found by comparing
  dozens of methods on random expressions: `srepr` lists the arguments in
  the printing order and splits `-1` from a coefficient (`as_ordered_factors`
  does too); `sort_key` has SymPy's shape and `ordered` sorts by the number
  of nodes first; `could_extract_minus_sign` of a sum counts the negative
  terms and breaks a tie by the sort key (`1 - x` and `-x + y` do, `x - y`
  does not); `Integer(6).primitive()` is `(6, 1)`; `count_ops` counts `E`
  as `EXP` and a sum of negative terms as `NEG + SUB`; `evalf` keeps an
  integer exponent, a coefficient `-1`, `I` and a function of a symbolic
  argument (`-p + 2*pi*x` becomes `-p + 6.28*x`); `extract_multiplicatively`
  divides an integer coefficient only by a divisor and a fraction by any
  rational; `as_numer_denom` sums the terms with the same denominator first;
  `exp` has `NumberKind` and `sin` has `UndefinedKind`; the derivative of a
  function of SymPy is SymPy's (`Abs(x)` gives its `re`/`im` form) and the
  derivative of a power keeps `x**(pi/2)/x` apart; `expand` applies the
  `log` hint by default and writes `p/(2*(x - y))` as `p/(2*x - 2*y)`.
  The facts of a numerical sum, product or power are decided numerically at
  two precisions as SymPy decides them (`11 - 3*E` is positive,
  `(-1 - I)**-2` is imaginary); here a few more facts are known than in
  SymPy (`p + cos(4) + 3` is not zero, `(-E)**-2 + Abs(n)` is positive),
  and `equals(0)` answers `False` where SymPy answers `None`.
* **The logic and the new assumptions.** `And`, `Or`, `Not`, `Xor`,
  `Implies`, `Equivalent` and `ITE` are unevaluating classes (`And` and
  `Or` derive from `LatticeOp`: equal up to the order of the arguments)
  with the evaluating functions `and_`, `or_`, `not_`, `xor`, `implies`,
  `equivalent`, `ite`, which give what SymPy's constructors give;
  `Q.positive(x)` is an `AppliedPredicate` which never evaluates;
  `ask(proposition, assumptions)` reads a conjunction of applied predicates
  as facts about their arguments (closed under the implications, checked
  for consistency), replaces the arguments by dummies carrying those facts
  and answers with the old assumptions: `ask(Q.positive(x + 1), Q.positive(x))`
  is `(_x + 1).is_positive`. The handlers registered on a predicate are
  consulted first; what stays unanswered (and every question under
  non-conjunctive assumptions such as `Q.positive(x) | Q.negative(x)`) is
  asked to SymPy's `ask`, so that the answers are SymPy's. `refine` is
  SymPy's, with this `Q`. Unlike SymPy, the facts of a symbol with
  assumptions are used under any assumptions, an inconsistency among the
  assumptions about any argument of the proposition raises (SymPy ignores
  the ones about other expressions, and its message differs in the cases
  its solver finds). As in SymPy, `x & ~x` and `Q.positive(x) & ~Q.positive(x)`
  are kept, while a relation and its negation give `false`.
* **Small differences**: SymPy's occasional nested products
  (`3*sqrt(10)*(-I**(3/2))/40`) come out flat; `factor_terms(2*x + 4*y)` is
  the undistributed product `Mul(2, x + 2*y)` here as in SymPy, which `doit`
  distributes (SymPy's `Mul` would too); the variable of a `Subs` made by
  `diff` is the one SymPy makes when its cache is empty (SymPy returns the
  first equal `Subs` it built, with whatever dummy it had).
* **Not included**: the `FactKB` machinery (the implications are a plain
  table) and the SAT solver of `sympy.assumptions` (SymPy's is called).

## Converting to and from SymPy

`to_sympy(expr)` builds the SymPy expression (evaluated by SymPy's
constructors, or with `evaluate=False` to keep the structure) and
`from_sympy(expr)` builds the tree of a SymPy expression; `sympify` accepts
SymPy objects and strings. The rest of SymPy stays usable on the converted
expressions.

```python
>>> import sympy
>>> from sympy_extras.core import Symbol, Add, srepr
>>> from sympy_extras.interop import to_sympy, from_sympy
>>> x = Symbol('x')
>>> to_sympy(x**2 + 1).is_polynomial(), sympy.integrate(to_sympy(x**2), to_sympy(x))
(True, x**3/3)
>>> to_sympy(Add(x, x)), to_sympy(Add(x, x), evaluate=False)
(2*x, x + x)
>>> t = from_sympy(sympy.Symbol('p', positive=True)**2 + sympy.sin(sympy.Symbol('x')))
>>> t, t.is_real
(p**2 + sin(x), None)
>>> srepr(t)
Add(Pow(Symbol('p', positive=True), Integer(2)), sin(Symbol('x')))

```

### The bridge serves foreign objects only

`sympy_extras.core.bridge` is the interface through which the core asks a
foreign system (SymPy, registered by `import sympy_extras.interop`). Every
operation of the core is native; the bridge is asked only about the
**wrapped foreign objects** (SymPy objects wrapped in nodes, applied SymPy
functions), whose rules only SymPy knows:

| bridge method | asked by | for |
|---|---|---|
| `is_foreign`, `from_foreign`, `parse` | `sympify`, `refine` | a SymPy object, a string outside the native grammar |
| `numeric` | `numeric_value` | a foreign number node |
| `ask`, `equals_zero`, `is_constant`, `minimal_polynomial`, `meromorphic` | `ask`, `Expr.equals`, `Expr.is_constant`, the reliable values, `is_meromorphic` | expressions with foreign nodes |
| `nseries`, `rewrite_node`, `rewrite_named_node`, `expand_func_node` | the series, `rewrite`, the tractable rewrites, `expand_func` | a foreign node's rule |
| `solve_first`, `simplify`, `factor_foreign_integrals`, `integrate`, `invert`, `fps`, `fourier_series` | `Order`, `simplify`, `Expr.integrate`, `Expr.invert`, `Expr.fps`, `Expr.fourier_series` | expressions with foreign nodes |

A native node without a native rule is decided natively as SymPy decides a
node without a rule (unchanged, `None`, `NotImplementedError`).
`core/tests/test_independence.py` runs each feature with no bridge
registered, and `core/tests/test_bridge_foreign_only.py` checks that the
native nodes never reach it.

## Functions of the core

The functions of SymPy were wrapped (`SymPyFunction(sympy.sin)`), their
evaluation run by SymPy. They are being replaced by typed classes in
`sympy_extras.functions`, on the base class
`sympy_extras.core.function.DefinedFunction`: the class (`Exp`, `Log`)
builds the unevaluated node, the classmethod `eval` holds the evaluation
rules, `apply` (what the lower case `exp`, `log` call) evaluates, `fdiff`
gives the partial derivatives (the core's `diff` applies the chain rule),
`numeric` the value with mpmath, and `_eval_facts` the assumptions. The
conversion maps `sympy.exp` and `sympy.log` to `Exp` and `Log` in both
directions, and `E**x` builds `exp(x)` natively.

The classes never evaluate and the functions do (`Sin(0)` is the node
`sin(0)`, `sin(0)` is `0`), and the nodes are immutable: the attributes
set by the constructors are `Final`, so mypy rejects any later
assignment (a runtime check in `__setattr__` cost 30-80 % of the speed
of the core and was not kept).

The trigonometric and hyperbolic families (`Sin`, `Cos`, `Tan`, `Cot`,
`Sec`, `Csc`, `Sinh`, `Cosh`, `Tanh`, `Coth`, `Sech`, `Csch` with `sin`,
..., `csch`) are ported from SymPy's `trigonometric.py` and
`hyperbolic.py`: symmetry, the exchange `sin(I*x) = I*sinh(x)` and back,
the exact values at rational multiples of `pi` (SymPy's reductions,
product formulas, Chebyshev values and half-angle roots), the multiples
of `pi` and `I*pi` peeled off sums, the reciprocal functions through
their partners, derivatives, facts. On 2904 values (rational multiples
of `pi` with denominators up to 30, imaginary arguments, shifted sums)
the results are SymPy's character for character, compared without
letting SymPy re-evaluate them. The inverse functions (`Asin`, `Acos`,
`Atan`, `Acot`, `Asec`, `Acsc`, `Asinh`, `Acosh`, `Atanh`, `Acoth`,
`Asech`, `Acsch` with `asin`, ..., `acsch`) are ported with SymPy's
tables of known values and the compositions with the direct functions
(`asin(sin(3)) = pi - 3`, reduced into the principal range): on 3744
values the results are SymPy's except the three where SymPy answers with
`AccumBounds` (`atan(zoo)`, `atanh(zoo)`, `asech(zoo)`), not ported yet,
like `sin(oo)`.

The complex parts (`Re`, `Im`, `Abs`, `Sign`, `Arg`, `Conjugate`,
`Atan2` with `re`, `im`, `abs_`, `sign`, `arg`, `conjugate`, `atan2`;
Python's `abs()` of a core expression calls `abs_`) are ported from
SymPy's `complexes.py`, together with the complex expansion
`as_real_imag` and the conjugation of every class of the core (SymPy's
`as_real_imag` and `_eval_conjugate` methods of `Expr`, `Add`, `Mul`,
`Pow`, `Symbol` and of the ported functions): `Expr.as_real_imag`,
`Expr.conjugate` and `abs()` no longer go through SymPy. The functions
which are not holomorphic (`re`, `im`, `Abs`, `arg`, `conjugate`) have
their own derivative (`DefinedFunction._eval_derivative`). The results
are SymPy's on the compared values; what is left: `Abs` applies only
`Abs(-z) = Abs(z)` of SymPy's `signsimp`, the `Heaviside` and
`Piecewise` answers of `atan2` are ported where they evaluate, and the
complex expansion of `(-p)**(1 + I*r)` differs because the core's
`expand` does not split `(-p)**(I*r)` as SymPy's does. The comparison
also brought two of SymPy's arithmetic rules into the core: a sum with
exactly one infinite term is infinite, and zero times an infinite
factor is `nan`.

The integer parts (`Floor`, `Ceiling`, `Frac` with `floor`, `ceiling`,
`frac`) are ported from SymPy's `integers.py`: numbers and number
symbols (`floor(pi) = 3`, the numerical value decided at two
precisions), integer terms of a sum taken out, imaginary arguments, and
the bounds decided from signs (`floor(p/(p + 1)) = 0`). The `//`
operator of the core uses them. `frac(oo)` stays unevaluated, because
SymPy's answer is `AccumBounds(0, 1)`, which is not ported.

`Min` and `Max` (the nodes, with any number of arguments kept as given)
and `min_`, `max_` (evaluating) are ported from SymPy's
`miscellaneous.py`: flattening, identity and zero, the removal of
redundant arguments, common arguments factored, and arguments whose
order is decided from the facts of their difference reduced to the
extreme one. `DefinedFunction.variadic` marks such functions. The
derivative is SymPy's, with `Heaviside`.
One rule is deliberately stricter than SymPy's: `Max(0, x)` is not
claimed finite and nonnegative from its argument `0`, since `x` may be
`oo`; the "one argument suffices" facts need all arguments finite.

`Piecewise` (the node, its pairs kept as given) and `piecewise`
(evaluating) are ported from SymPy's `piecewise.py` with `ExprCondPair`:
false conditions and the pairs after a true one dropped, a single true
pair giving its expression, relations made canonical with the
coefficient divided out (`-2*x + 1 < 0` is `x > 1/2`), repeated and
redundant conditions removed, nested `Piecewise` with the same
condition collapsed, successive pairs with the same expression merged.
Substitution re-evaluates; the derivative and the conjugate act on the
expressions. For it the core's relations gained
SymPy's `canonical` and `reversedsign`, and the comparisons `lt`, `le`,
`gt`, `ge` are now decided from the facts of the difference
(`gt(p, 0)` is `true` for a positive `p`) and for an extended real
against `oo` or `-oo`; `ge(k, 1)` for a positive integer `k` is `true`
through the sign of `k - 1` (SymPy's `_monotonic_sign` for an integer
plus a constant).

The combinatorial functions `Factorial`, `Binomial`, `RisingFactorial`,
`FallingFactorial` with `factorial`, `binomial`, `rf`, `ff` are ported
from SymPy's `factorials.py` (in `sympy_extras.functions.combinatorial`):
exact integer values, `factorial(-1) = zoo`, the special cases of
`binomial`, the product formula for a numerical `n` and integer `k`,
and `rf`, `ff` expanded for integer `k`. SymPy's answers through `gamma`
(`binomial(5, 1/2) = 512/(63*pi)`) and the derivatives with `polygamma`
use the gamma functions below.

The gamma functions (`Gamma`, `LogGamma`, `PolyGamma`, `DiGamma`,
`TriGamma` with `gamma`, `loggamma`, `polygamma`, `digamma`, `trigamma`,
in `sympy_extras.functions.special`) are ported from SymPy's
`gamma_functions.py`: `gamma` at the integers and half-integers,
`loggamma` at the integers and positive half-integers, `polygamma(0, n)`
with the exact harmonic number, `polygamma(n, z)` for odd `n` at the
integers and `1/2` with the exact `zeta` at even arguments
(`trigamma(2) = pi**2/6 - 1`). `lowergamma`, `uppergamma` and the
series are not ported. Every ported function of floats is now evaluated
numerically at their precision (`sin(0.5) = 0.479425538604203`), as
SymPy's `Function.__new__` does.

`DiracDelta` and `Heaviside` (with the evaluating `dirac_delta` and
`heaviside`) are ported from SymPy's `delta_functions.py`: zero delta at
a nonzero argument, the sign of a negative coefficient taken out with
`(-1)**k`, the step decided from the sign of its argument, `H0 = 1/2` by
default and not printed, non-real arguments refused. With them `sign`,
`Min` and `Max` have SymPy's derivatives (`2*DiracDelta(r)`,
`Heaviside(x - r)`). The expansion of the delta of a polynomial and the
rewrites are not ported.

The zeta functions (`Zeta`, `DirichletEta`, `PolyLog` with `zeta`,
`dirichlet_eta`, `polylog`) are ported from SymPy's `zeta_functions.py`,
with the Bernoulli numbers (SymPy's `B_1 = 1/2`) and polynomials and the
harmonic numbers they need: `zeta` at the nonpositive and even
integers, the Hurwitz zeta at positive integers, `dirichlet_eta`
through `zeta`, `polylog` at `0`, `1`, `-1`, the dilogarithm table and
`s = 0, -1`. With them `polygamma(n, z)` has all of SymPy's values at the
integers and `1/2`, and `polygamma(0, p/q)` (q <= 6) is expanded by
Gauss' digamma theorem. A function without its own partial derivative
now differentiates as SymPy's `Function.fdiff` does (`Derivative(f(x),
x)`, or `Subs` for a compound argument). Not ported: the polar
arguments of `polylog`. Not SymPy's: `polylog(s, w)` and `lerchphi(w, s,
a)` have their expansion where `w` tends to 1
(`lerch_expansion_at_one`: the singular term `gamma(1 - s)*(-log(w))**(s
- 1)` leads for `re(s) < 1`, the value `zeta(s, a)` only for `re(s) > 1`),
and `zeta(s, a)` its Laurent series at the pole `s = 1`; the limits and
series there use them (`limit(polylog(1/2, x), x, 1, '-')` is `oo`, not
`zeta(1/2)`).

The error functions (`Erf`, `Erfc`, `Erfi`, `Erfinv`, `Erfcinv` with
`erf`, `erfc`, `erfi`, `erfinv`, `erfcinv`) are ported from SymPy's
`error_functions.py`: the values at `0` and the infinities, the
compositions with the inverses, the odd symmetries, derivatives,
conjugates, SymPy's complex parts and facts. One deliberate difference:
`erfcinv` of a float is evaluated, where SymPy, without it in mpmath,
leaves the node. `could_extract_minus_sign` now counts an extended
negative coefficient, as SymPy's `_coeff_isneg` does (`-oo*I`). Not
ported: `erf2`, `erf2inv`, the Fresnel, exponential and trigonometric
integrals.

`LambertW` (with `lambertw`, in `exponential.py`) is ported with its
special values on the branches 0 and -1, the pole of the other branches
at 0, the derivative, facts and mpmath values; `root`, `cbrt` and
`real_root` (functions, as in SymPy, in `miscellaneous.py`) build the
powers, `real_root(x, n)` SymPy's `Piecewise`, and `real_root(e)`
replaces the odd roots of negative numbers by their real values.

`beta` (`Beta`, in `special/beta_functions.py`) and the Catalan numbers
`catalan` (`Catalan`, in `combinatorial/numbers.py`; not the constant
`Catalan` of the core) are ported from SymPy: `beta(x)` is `beta(x, x)`,
numbers follow SymPy's `doit` rules (`beta(2, 3) = 1/12` through
`catalan`), `catalan(n)` is the gamma quotient at the nonnegative
integers and negative non-integers, with derivatives, facts and mpmath
values. `fibonacci` (and the Fibonacci polynomials), `lucas`, `harmonic`
(exact at the integers, through the Bernoulli polynomials for a
nonpositive integer order, the limits at `oo`) and `bernoulli` (numbers
with SymPy's `B_1 = 1/2`, and polynomials), `euler`, `bell`, `genocchi`
(numbers and polynomials, the Genocchi facts) and `partition` are in the
same module. Not ported: `betainc`, the incomplete Bell polynomials (a
tuple argument), `andre`, `tribonacci`, `motzkin` and the other numbers
of SymPy's `numbers.py`. `subfactorial` and `factorial2` (with their facts) are in
`factorials.py`, `sinc` in `trigonometric.py` and `Rem` (`rem`, the
remainder with the sign of the dividend) in `miscellaneous.py`. A float
operation whose result is zero now gives the exact `0`, as SymPy's
`Float._new` does (`0*2.5` and `2.5 - 2.5` are `0`).

The number-theoretic functions `totient`, `reduced_totient`,
`divisor_sigma`, `udivisor_sigma`, `primenu`, `primeomega`, `mobius`,
`primepi`, `legendre_symbol`, `jacobi_symbol` and `kronecker_symbol`
(classes `Totient`, ..., `KroneckerSymbol`, in `numbers.py`) are ported
from SymPy on the typed `sympy_extras.ntheory`, with SymPy's refusals
and class facts; SymPy's aliases `ln`, `E1`, `Eijk` and `Id`
(`identity_function`) are provided too.

The smaller special functions `erf2`, `erf2inv` (in `error_functions.py`),
`betainc`, `betainc_regularized` (in `beta_functions.py`), `lerchphi`,
`riemann_xi`, `stieltjes` (in `zeta_functions.py`) and `multigamma` (in
`gamma_functions.py`) are ported with SymPy's values, derivatives and
facts; `multigamma` of a symbolic order stays a node (SymPy's answer is a
`Product`). Also `hn1`, `hn2` and `marcumq` (in `bessel.py`), the
Chebyshev roots and `jacobi_normalized` (functions, in `polynomials.py`),
and `tribonacci`, `motzkin` (the Motzkin number `M_n`; SymPy's
`motzkin(n)` is `M_(n - 1)`) and `andre` (in `numbers.py`).

The polar numbers are ported from SymPy: `exp_polar` (`ExpPolar`, in
`exponential.py`: it never evaluates, its powers are `exp_polar(z*b)`
through the new `Expr._eval_power_node` hook, products collect it with
the base `exp_polar(1)` as SymPy's `as_base_exp` makes them), and in
`complexes.py` `polar_lift`, `periodic_argument`, `unbranched_argument`,
`principal_branch`, `polarify` and `unpolarify` (with SymPy's
`unbranched` flag, now on `DefinedFunction` and set on the 35 functions
SymPy marks). One API difference: `polarify` always returns the pair
(expression, substitution map), the map empty without `subs`, where
SymPy returns the expression alone. The polar numbers are decided
natively: `equals` of a difference with polar parts takes SymPy's steps
(`exp_polar(0) - 1` is not taken for zero, as in SymPy), `exp_polar(z)`
of a number with `-pi < im(z) <= pi` has the sign and the value of
`exp(z)`, and `periodic_argument` and `principal_branch` have numerical
values. The helpers of the Gruntz algorithm, SymPy's `_erfs`, `_eis`,
`_besseli` and `_besselk`, are the nodes `Erfs`, `Eis`, `BesselIs` and
`BesselKs`, with their asymptotic series, so that the tractable rewrites
of the error, exponential and Bessel functions are native. `adjoint` and `transpose` (`Adjoint`, `Transpose`, in
`complexes.py`) follow SymPy's rules, the products of noncommutative
factors reversed; the conjugate of a noncommutative argument is now
noncommutative too (it claimed commutativity). `piecewise_fold` brings
the `Piecewise` of sums, products and functions to the top, combining
pieces with the same conditions, in SymPy's three `evaluate` modes;
`piecewise_exclusive` and `piecewise_simplify` wait for the simplification
of conditions. The B-spline bases `bspline_basis` and `bspline_basis_set`
(in `special/bsplines.py`), Appell's `appellf1` (`AppellF1`, in
`hyper.py`) and the spherical Bessel zeros `jn_zeros` (in `bessel.py`)
are ported too; `interpolating_spline` needs SymPy's `linsolve` and is
not. `sqrt` and `Id` are exported under SymPy's names, and SymPy's
deprecated `carmichael` wrapper is replaced by what it wraps:
`is_carmichael`, `find_carmichael_numbers_in_range` and
`find_first_n_carmichaels` in `sympy_extras.ntheory`. Of the names of
`sympy.functions`, only `interpolating_spline` (it needs `linsolve`) and
`piecewise_exclusive` (it needs the simplification of conditions) are not
ported.

The incomplete gamma functions (`LowerGamma`, `UpperGamma` with
`lowergamma`, `uppergamma`) and the exponential integrals (`Expint`,
`EiNode` with `expint`, `Ei`) are ported from SymPy: the special values
at the integer and half-integer orders (through `erf`, `erfc`, `exp`,
`factorial`, `expint`, `Ei`), `expint` at the nonpositive integer and
half-integer orders through `uppergamma`, `Ei` at `0` and the
infinities, the derivatives in the argument, conjugates, mpmath values.
The branch factors of SymPy's polar arguments (`exp_polar`) do not exist
in the core, and the derivatives in the order (SymPy's, with `meijerg`)
stay `Derivative`.

Two core rules came with them: a product whose combined power changes
its base is flattened again (`sqrt(I)*sqrt(I)*I` is `-1`, not `I*I`), and
the sign of a numerical function value is decided by evaluating it, as
SymPy does (`sin(1)` is positive, `zoo*expint(2, 0)` is `zoo`).

The trigonometric and logarithmic integrals (`Si`, `Ci`, `Shi`, `Chi`,
`li`, `Li`; the classes are `SiNode`, ..., `OffsetLiNode` since the
functions keep SymPy's names) are ported from SymPy's
`error_functions.py`: the values at zero and the infinities, `I` and
`-1` taken out of the arguments of `Si` and `Shi` (`Si(I*x) =
I*Shi(x)`), the derivatives, `li`'s conjugate off its branch cut and
mpmath values.

The Bessel functions (`BesselJ`, `BesselY`, `BesselI`, `BesselK` with
`besselj`, `bessely`, `besseli`, `besselk`, in `special/bessel.py`) are
ported from SymPy: the values at zero by the order and at the
infinities, the minus signs of the argument and of an integer order,
`I` taken out of the argument for an integer order (`besselj(n, I*x) =
I**n*besseli(n, x)`), the derivative by the recurrence, conjugates,
facts and mpmath values. Hankel, spherical and Airy functions and the
polar branch factors are not ported. The comparison brought SymPy's
rule for the power of an infinite product into the core
(`(-oo*I)**(1/2) = oo*sqrt(-I)`, `0` for a negative exponent); the one
accepted difference is `besseli(I, -oo) = (-1)**I*oo`, where the core
decides `(-1)**I = exp(-pi) > 0` and gives `oo`.

The Fresnel integrals (`FresnelS`, `FresnelC` with `fresnels`,
`fresnelc`, in `error_functions.py`) and the elliptic integrals
(`EllipticK`, `EllipticF`, `EllipticE`, `EllipticPi` with `elliptic_k`,
`elliptic_f`, `elliptic_e`, `elliptic_pi`, in
`special/elliptic_integrals.py`) are ported from SymPy with their
special values, symmetries, derivatives (built in SymPy's left-to-right
order, so that `4*(1 - m)` distributes as in SymPy), conjugates and mpmath
values. The comparison brought two more of SymPy's rules for infinities
into the core: a two-term sum `a + I*b` with an infinite part is `0` to a
negative power and `zoo` to a positive one (`Add._eval_power`), and zero
times a single sum is distributed first, so `0*(a + zoo)` is `nan`. The
accepted difference: `zoo` absorbs a numerical value the core knows to be
finite by evaluation (`elliptic_e(-1)`), where SymPy keeps the sum.

`bessel.py` also has the Hankel functions (`hankel1`, `hankel2`, with no
values of their own, as in SymPy), the spherical Bessel functions (`jn`,
`yn`) and the Airy functions (`airyai`, `airybi`, `airyaiprime`,
`airybiprime`, with their values at `0` and the infinities, derivatives
and SymPy's complex parts); the classes are `Hankel1`, `Hankel2`,
`SphericalJ`, `SphericalY`, `AiryAi`, `AiryBi`, `AiryAiPrime`,
`AiryBiPrime`.

The orthogonal polynomials (`Legendre`, `ChebyshevT`, `ChebyshevU`,
`Hermite`, `Laguerre`, `AssocLaguerre` with `legendre`, `chebyshevt`,
`chebyshevu`, `hermite`, `laguerre`, `assoc_laguerre`, in
`special/polynomials.py`) are ported from SymPy: a numerical order gives
the polynomial from its three-term recurrence, written as SymPy's
`Poly.as_expr` writes it; negative orders are reflected; a symbolic
order takes out `-x` and evaluates at `0`, `1` and `oo`; derivatives and
conjugates; `jacobi` (built from the binomial sum, its coefficients
expanded polynomials in `a`, `b`, and SymPy's reductions to the other
families), `gegenbauer`, `assoc_legendre` (built in a dummy and
substituted, as SymPy does) and `hermite_prob`. Not ported:
the derivatives in the parameters (SymPy's `Sum`). The comparison brought three core rules from SymPy: the powers
of zero with a symbolic exponent (`0**(a/2)` is `0**a`, `0**(-a/2)` is
`zoo**a`, `Zero._eval_power`), negative numerical bases grouped under an
integer symbolic exponent (`(-1)**m*2**m` is `(-2)**m`), and the sign of
an integer plus a constant.

The spherical harmonics (`Ynm`, `Znm`, `Ynm_c`; classes `YnmNode`,
`ZnmNode`) and the tensor functions (`KroneckerDelta`, `LeviCivita`;
classes `KroneckerDeltaNode`, `LeviCivitaNode`) are ported from SymPy:
the minus signs of the harmonics' arguments, their derivatives and
conjugates; the delta decided from the difference of its indices and
put in canonical order, the Levi-Civita symbol of integers. Not ported:
the optional index range of `KroneckerDelta` (a `Tuple` argument, which
the core's functions, taking expressions, cannot hold), the Fermi level
assumptions and the trigonometric expansion of `Ynm`.

The Mathieu functions (`mathieus`, `mathieuc`, `mathieusprime`,
`mathieucprime`) and the singularity functions (`SingularityFunction`,
class `SingularityFunctionNode`) are ported from SymPy: the
trigonometric limits at `q = 0`, the parities, derivatives and
conjugates; the values of `<x - a>**n` left and right of the offset and
at it, the refused arguments and the derivative lowering the exponent.
The Mathieu functions have no numerical values (neither SymPy nor mpmath
has them). The comparison brought `Infinity._eval_power` for symbolic
exponents into the core (`oo**p = oo` for positive `p`).

The generalised hypergeometric function and the Meijer G-function
(`Hyper`, `MeijerG` with `hyper`, `meijerg`, in `special/hyper.py`) are
ported from SymPy as expression nodes of their own, since their
parameters are lists (the `Tuple` arguments of SymPy): `hyper` cancels
the parameters common to the top and the bottom and orders them,
`meijerg` orders its four lists and refuses infinite parameters and an
`a_i - b_j` that is a positive integer; both differentiate in the
argument (a parameter depending on the variable gives `Derivative`) and
have mpmath values; `hyper` has its radius of convergence. With them
`jacobi` at `x = 0` is SymPy's. For such nodes `Expr` has two hooks,
`_numeric_node` (numerical value) and `_eval_derivative_node`
(derivative). Not ported: `hyperexpand`, the series,
`convergence_statement`, `appellf1`.

The exponential family is the first one, ported from SymPy's
`sympy/functions/elementary/exponential.py` (with the `PORTED FROM SYMPY`
notice): the special values, `exp(log(x))`, the multiples of `pi*I`, a
single log factor in a product, sums split term by term; `log` of
rational numbers, of negative numbers, of multiples of `I`, of `exp` of
a real argument, `log(x, b)` with the powers of an integer base taken
out; the derivatives; the facts (real, positive, zero, finite, rational
and algebraic, the last by Lindemann–Weierstrass). The rules which need
`logcombine`, `re`/`im` or `AccumBounds` are not ported yet and leave the
node unevaluated (the module docstring lists them).

```python
>>> from sympy_extras.core import Symbol, Rational, I, pi
>>> from sympy_extras.functions import exp, log, Exp, sin, cos, Sin, sinh
>>> x = Symbol('x')
>>> exp(2*log(x)), exp(Rational(7, 3)*pi*I), log(-3), log(24, 2)
(x**2, exp(I*pi/3), log(3) + I*pi, log(3)/log(2) + 3)
>>> Sin(0), sin(0), cos(pi/5), sin(x + pi), sin(I*x)
(sin(0), 0, 1/4 + sqrt(5)/4, -sin(x), I*sinh(x))
>>> Exp(x).diff(x), (x*log(x)).diff(x)
(exp(x), log(x) + 1)

```

## Functions without their variable

`D(f)` is the derivative of the function `f` as a function, written `f'`,
where SymPy needs `Lambda(x, Derivative(f(x), x))` and a variable which
plays no part. A `PureFunction` (`sympy_extras/core/purefunction.py`) is a
function of one variable as a value; `pure` makes one of an undefined
function, a function of the library (`sin`), a `Lambda` of one variable, a
callable on expressions or a constant. The functions add, multiply, divide
and raise to powers pointwise (`f + g`, `2*f`, `f**2`, also on plain
`Function('f')` objects), compose with `@` (`(f @ g)(x) = f(g(x))`) and are
called on a value: `D(f)(x)` is `Derivative(f(x), x)`.

```python
>>> from sympy_extras.core import D, Function, Symbol, pure
>>> from sympy_extras.functions import sin
>>> f, g = Function('f'), Function('g')
>>> D(f) + D(g), D(f + g), D(f) + g
(f' + g', f' + g', f' + g)
>>> D(f + g) == D(f) + D(g), D(f + g, evaluate=False)
(True, (f + g)')
>>> D(f @ g), D(f*g), D(pure(sin)), D(f, 4)
(f'∘g*g', f*g' + f'*g, cos, f^(4))
>>> (D(f) + g)(Symbol('x'))
g(x) + Derivative(f(x), x)

```

The variable is not gone but hidden: a pure function keeps its value at a
private dummy symbol, so its arithmetic, its derivatives (the product and
chain rules, `sin' = cos`) and its canonical form are those of the
expressions, and two pure functions are equal when their values are.
`D(f + g)` evaluates to `f' + g'` as `diff` does; `D(..., evaluate=False)`
keeps `(f + g)'` as `Derivative` does, until `doit()`. The printed form is
point-free: `id` is the identity, `∘` the composition (binding tighter than
the product: `f'∘g*g'` is `(f'∘g)*g'`), `·` the slot of a function of
several arguments (`besselj(2, ·)`); a value with no point-free form (an
integral in the variable) is printed as a `Lambda`. Only functions of one
variable are pure functions: the partial derivatives of `f(x, y)` keep
their variables.

## Layout

```
sympy_extras/core/
    basic.py         Basic, Atom: the tree, equality, hashing, traversal, xreplace, subs, doit, match, replace, find, as_dummy
    expr.py          Expr: the operators (calling add, mul, pow, mod, lt, ...), the decompositions, the is_* queries,
                     the methods forwarded to SymPy
    sorting.py       the two orders: compare (the arguments of sums and products) and sort_key (default_sort_key, ordered)
    numbers.py       Integer, Rational, Float, the infinities, pi, E, EulerGamma, Catalan, GoldenRatio,
                     TribonacciConstant, I, AlgebraicNumber; number_add, number_mul, comp, seterr
    symbol.py        Symbol, Dummy, Wild, symbols, var
    matching.py      the matcher behind Basic.match
    assumptions.py   the implications of the assumptions, the structural rules, the cache of facts, is_number,
                     check_assumptions, failing_assumptions, common_assumptions
    operations.py    AssocOp, the base of Add and Mul; LatticeOp, the base of And and Or
    add.py           Add and add
    mul.py           Mul and mul, div, neg, prod
    power.py         Pow and pow, sqrt, cbrt, root; the powers of numbers
    mod.py           Mod and mod
    order.py         Order and order
    function.py      FunctionClass, Function, AppliedUndef, SymPyFunction, WildFunction, Lambda, Derivative, Subs,
                     diff, expand and the expand_* hints, count_ops, nfloat, arity; the arithmetic of the
                     functions as values (f + g, 2*f, f @ g are pure functions)
    purefunction.py  PureFunction, pure, D: functions of one variable without the variable (f', (f + g)', f∘g)
    relational.py    Eq, Ne, Lt, Le, Gt, Ge, Rel and eq, ne, lt, le, gt, ge
    logic.py         Boolean, true, false, And, Or, Not, Xor, Implies, Equivalent, ITE and and_, or_, not_, xor,
                     implies, equivalent, ite, Nand, Nor, Xnor
    assume.py        Predicate, AppliedPredicate, AssumptionsContext, global_assumptions, assuming
    ask.py           Q (AssumptionKeys) and ask
    refine.py        refine (SymPy's, with this Q)
    containers.py    Tuple, Dict
    singleton.py     S
    sympify.py       sympify
    printing.py      sstr, srepr, the printing order of the terms and factors (ordered_terms, printed_terms,
                     printed_factors: what the LaTeX and the pretty printer use too)
    evalf.py         evalf, N, float(), complex()
    interop.py       to_sympy, from_sympy, through_sympy, the generic wrappers SymPyNode/SymPyExprNode
    parameters.py    global_parameters, evaluate, distribute
    cache.py         cacheit, clear_cache
    kind.py          NumberKind, BooleanKind, UndefinedKind, TupleKind
    rules.py         Transform
    traversal.py     postorder_traversal, bottom_up, use, iterargs, iterfreeargs
    intfunc.py       igcd, ilcm, igcdex, mod_inverse, integer_nthroot, integer_log, num_digits, trailing
    exprtools.py     factor_terms, gcd_terms, decompose_power, Factors, Term (ported from SymPy), factor_nc (through SymPy)
    decorators.py    call_highest_priority
    multidimensional.py  vectorize
    random.py        random_complex_number, verify_numerically, test_derivative_numerically
    coreerrors.py    the exceptions
    alphabets.py     greeks
    tests/           test_core.py (the design, regressions), test_core_known.py (against SymPy)
```

## Performance

Measured against `sympy.core` (SymPy 1.14, one process, the script
`bench_core.py` of the session which wrote this; times in seconds):

| operation | `sympy.core` | here | ratio |
| --- | --- | --- | --- |
| a sum of 300 terms built term by term | 0.150 | 0.180 | 1.2 |
| a product of 200 factors | 0.027 | 0.039 | 1.4 |
| `expand((x + y + z)**8)` | 0.0020 | 0.0035 | 1.7 |
| `diff` of a 21-term polynomial, 10 times | 0.024 | 0.024 | 1.0 |
| `subs` of 20 different values in that polynomial | 0.038 | 0.019 | 0.5 |
| `is_positive` of 200 fresh expressions | 0.009 | 0.022 | 2.4 |
| `match` of `a*x**2 + b*x`, 200 times | 0.90 | 0.54 | 0.6 |
| 300 random expressions of depth 4 (the fuzz recipe) | 0.042 | 0.070 | 1.7 |
| `series` of `sin(x)*exp(x)`, 5 times (through SymPy) | 0.215 | 0.208 | 1.0 |
| `str` of an 84-term polynomial, 5 times | 0.017 | 0.045 | 2.6 |
| `factor_terms(2*x*y + 4*x*z + 6*x + i)`, 200 times | 0.123 | 0.101 | 0.8 |
| `as_leading_term` of a cubic, 200 times | 0.26 | 0.05 | 0.2 |
| `ask(Q.positive(x**2 + i), Q.real(x))`, 50 times | 0.84 | 0.009 | 0.01 |

The arithmetic is within a factor of two of SymPy's on everything but the
facts and the printing (a sum keeps the terms it does not change, a power
of a sum is expanded by the multinomial theorem, the closure of the facts
is read from a table of the consequences of each fact, the hash of a
number, the facts, the `compare` key and the SymPy form of a node are
computed once and cached on it, the hot paths import nothing); the
structural algorithms written here are faster than SymPy's, which pay for
their generality; the methods forwarded to SymPy cost one conversion of
the result (`from_sympy` keeps a table of what it converted, emptied by
`clear_cache`). What remains slower is the generic machinery of a Python
tree without SymPy's global cache of every constructor call.

## Open points

* The structural rules of the assumptions are a sound subset of SymPy's;
  a question they do not answer gives `None` where SymPy may know (`ask`
  then asks SymPy, the `is_*` properties do not).
* The methods forwarded to SymPy (`series`, `simplify`, `integrate`, the
  leading term of a function, `refine`, the SAT part of `ask`) are the
  algorithms of the other packages of SymPy; a core which replaced
  `sympy.core` would have those packages work on its own tree.
* `Mod(n*(n + 1)*(n + 2), 3)` and the like are not reduced, as in SymPy
  (only the modulus 2 is).
