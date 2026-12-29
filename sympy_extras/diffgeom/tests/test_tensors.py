"""Tensors on a metric: the identities of the Ricci calculus (metric
compatibility, the Ricci identity, both Bianchi identities, Leibniz),
and the curvature scalars against the methods of Metric."""
from __future__ import annotations

import pytest

from sympy_extras.core import Function, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.diffgeom import Metric
from sympy_extras.diffgeom.tensors import Tensor, einstein_tensor, metric_tensor, ricci_tensor, riemann_tensor
from sympy_extras.functions import exp, sin
from sympy_extras.simplify.normalform import normal_form

t, r, theta, phi, m, x, y, z = (Symbol(n) for n in ['t', 'r', 'theta', 'phi', 'm', 'x', 'y', 'z'])


def _schwarzschild() -> Metric:
    f = 1 - 2*m/r
    return Metric([[-f, 0, 0, 0], [0, 1/f, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2*sin(theta)**2]], [t, r, theta, phi])


def _generic() -> Metric:
    rows: list[list[Expr]] = [[1 + x**2, x*y, Integer(0)], [x*y, Integer(2), y], [Integer(0), y, 1 + z**2]]
    return Metric(rows, [x, y, z])


def test_metric_compatibility_and_index_gymnastics() -> None:
    for metric in (_schwarzschild(), _generic()):
        g = metric_tensor(metric)
        assert g.covariant_derivative().is_zero
        assert g.with_positions('uu').covariant_derivative().is_zero
        n = metric.dimension
        delta = g.raise_index(0)
        assert delta.components == tuple(Integer(1) if i == j else Integer(0) for i in range(n) for j in range(n))
        # compared by their difference: the entries given (2*m/r - 1) are not in the form of the results
        assert g.trace() == n and (g.with_positions('uu').lower_index(0).lower_index(1) - g).is_zero
    metric = _generic()
    T = Tensor(metric, [x, y*z, Integer(1), x*y, Integer(0), z, y, x + z, z**2], 'ud')
    assert T.lower_index(0).raise_index(0) == T and T.with_positions('du').with_positions('ud') == T
    assert T.transpose(0, 1).transpose(0, 1) == T and T.transpose(0, 1).positions == 'du'
    # the trace does not depend on which index is up
    assert normal_form(T.trace() - T.with_positions('du').trace()) == 0 == normal_form(T.trace() - T.with_positions('dd').trace())


def test_curvature_tensors_agree_with_the_metric() -> None:
    metric = _schwarzschild()
    R = riemann_tensor(metric)
    assert R.contract(0, 2) == ricci_tensor(metric) and ricci_tensor(metric).is_zero
    # the Kretschmann scalar as a full contraction
    lowered, raised = R.with_positions('dddd'), R.with_positions('uuuu')
    product = lowered*raised
    for _ in range(4):
        product = product.contract(0, product.rank//2)
    assert product.scalar() == metric.kretschmann() == 48*m**2/r**6
    generic = _generic()
    Ric = ricci_tensor(generic)
    assert normal_form(Ric.trace() - generic.ricci_scalar()) == 0
    G = einstein_tensor(generic)
    assert (Ric - metric_tensor(generic).scale(generic.ricci_scalar()/2)) == G


def test_ricci_identity() -> None:
    # (nabla_c nabla_d - nabla_d nabla_c) V^a = R^a_bcd V^b fixes the sign and the order of the indices
    metric = _generic()
    V = Tensor(metric, [x*y, z + x, y**2], 'u')
    second = V.covariant_derivative().covariant_derivative()           # V^a ;d ;c with the positions 'udd' (a, d, c)
    commutator = second.transpose(1, 2) - second                       # (a, c, d): V^a;c;d... minus the other order
    expected = (riemann_tensor(metric)*V).contract(1, 4)               # R^a_bcd V^b -> (a, c, d)
    assert (commutator - expected).is_zero
    # for a covector: (nabla_c nabla_d - nabla_d nabla_c) w_b = -R^a_bcd w_a
    w = Tensor(metric, [y, x*z, Integer(1)], 'd')
    second = w.covariant_derivative().covariant_derivative()
    commutator = second.transpose(1, 2) - second
    expected = (riemann_tensor(metric)*w).contract(0, 4)
    assert (commutator + expected).is_zero


def test_bianchi_identities() -> None:
    metric = _generic()
    G = einstein_tensor(metric)
    assert G.divergence(0).is_zero and G.divergence(1).is_zero
    # the second identity: R^a_b[cd;e] = 0 (on a surface without symmetry, to keep the 2**5 components cheap)
    surface = Metric([[1 + x**2, x*y], [x*y, 2 + y**4]], [x, y])
    D = riemann_tensor(surface).covariant_derivative()                 # (a, b, c, d, e)
    cyclic = D + D.transpose(2, 3).transpose(3, 4) + D.transpose(3, 4).transpose(2, 3)
    assert cyclic.is_zero and not D.is_zero
    # with matter: the Robertson-Walker metric, whose Einstein tensor is not zero
    a = Function('a')(t)
    frw = Metric([[-1, 0, 0, 0], [0, a**2, 0, 0], [0, 0, a**2, 0], [0, 0, 0, a**2]], [t, x, y, z])
    E = einstein_tensor(frw)
    assert not E.is_zero and E.divergence(0).is_zero


def test_leibniz_and_parts() -> None:
    metric = Metric([[1, 0], [0, sin(theta)**2]], [theta, phi])
    V = Tensor(metric, [phi*theta, sin(theta)], 'u')
    w = Tensor(metric, [theta**2, phi], 'd')
    left = (V*w).covariant_derivative()                                # (a, b, c)
    right = V.covariant_derivative()*w                                 # (a, c, b)
    assert (left - right.transpose(1, 2) - V*w.covariant_derivative()).is_zero
    # a scalar: the derivative of the contraction is the contraction of the derivative
    scalar = (V*w).contract(0, 1)
    assert scalar.rank == 0 and scalar.covariant_derivative().components == (scalar.scalar().diff(theta), scalar.scalar().diff(phi))
    assert (left.contract(0, 1) - scalar.covariant_derivative()).is_zero
    S = Tensor(metric, [theta, phi, Integer(1), theta*phi], 'dd')
    assert S.symmetrize(0, 1) + S.antisymmetrize(0, 1) == S
    assert S.antisymmetrize(0, 1).transpose(0, 1) == -S.antisymmetrize(0, 1)
    # the Killing field of the rotations, and one which is not
    assert Tensor(metric, [0, 1], 'u').lower_index(0).covariant_derivative().symmetrize(0, 1).is_zero
    assert not Tensor(metric, [1, 0], 'u').lower_index(0).covariant_derivative().symmetrize(0, 1).is_zero


def test_rejections() -> None:
    metric = Metric([[1, 0], [0, 1]], [x, y])
    T = Tensor(metric, [1, 2, 3, 4], 'ud')
    with pytest.raises(ValueError):
        Tensor(metric, [1, 2, 3], 'ud')
    with pytest.raises(ValueError):
        Tensor(metric, [1, 2], 'x')
    with pytest.raises(ValueError):
        T.with_positions('dd').contract(0, 1)
    with pytest.raises(ValueError):
        T.symmetrize(0, 1)
    with pytest.raises(ValueError):
        T + Tensor(metric, [1, 2, 3, 4], 'dd')
    with pytest.raises(IndexError):
        T[0, 5]
    with pytest.raises(ValueError):
        T.scalar()
    with pytest.raises(ValueError):
        Tensor(metric, [1, 2], 'u').trace()
    assert T[1, 0] == 3 and T.scale(2).components == (2, 4, 6, 8) and (-T)[0, 0] == -1


def test_vanishing_tensors_with_exponentials_of_sums() -> None:
    # the metric with exp(-x*z - 2/3): its covariant derivative and the divergence of its Einstein
    # tensor had components exp(-x*z - 2/3)*exp(x*z + 2/3) - 1 left unreduced, and is_zero was False
    metric = Metric([[exp(-x*z - Rational(2, 3)), 0, 0], [0, Rational(1, 2), 0], [0, 0, exp(Rational(2, 3))]], [x, y, z])
    assert metric_tensor(metric).covariant_derivative().is_zero
    assert einstein_tensor(metric).divergence(0).is_zero
    assert metric.christoffel(0, 0, 0) == -z/2 and metric.christoffel(0, 0, 2) == -x/2


def test_divergence_of_a_dyadic_sympy_32050() -> None:
    # sympy/sympy#32050 VC6: sympy.vector dropped the derivatives of the base vectors in the divergence of
    # e_theta e_theta and e_phi e_phi; physical components (-1/r, +-cot(theta)/r, 0), found from the
    # Cartesian 3x3 matrices (d_a T_ab at (0.7, -0.4, 1.1): (-0.733236, +-1.00041, 0)); coordinate
    # components divide the theta component by r once more
    from sympy_extras.functions import cos
    spherical = Metric([[1, 0, 0], [0, r**2, 0], [0, 0, r**2*sin(theta)**2]], [r, theta, phi])
    zero = Integer(0)
    theta_theta = Tensor(spherical, [zero]*4 + [1/r**2] + [zero]*4, 'uu')
    assert theta_theta.divergence(0).components == (-1/r, cos(theta)/(r**2*sin(theta)), 0)
    phi_phi = Tensor(spherical, [zero]*8 + [1/(r**2*sin(theta)**2)], 'uu')
    assert phi_phi.divergence(0).components == (-1/r, -cos(theta)/(r**2*sin(theta)), 0)
    # VC20: the product with the zero tensor keeps the positions; VC19: no division by a tensor
    d = Tensor(spherical, [zero, Integer(1)] + [zero]*7, 'ud')
    product = (d*Tensor(spherical, [zero]*9, 'ud')).contract(1, 2)
    assert product.positions == 'ud' and product.is_zero and d + Tensor(spherical, [zero]*9, 'ud') == d


def test_indices_out_of_range_sympy_32077() -> None:
    # sympy/sympy#32077 TI3 (tensorcontraction with a negative axis returned an array of the wrong shape):
    # contract(0, -1) of a tensor of rank 2 kept the index -1 as a free index and gave the rank 1 tensor
    # (a + d, a + d) instead of the scalar a + d; indices count from 0, as in raise_index and T[i, j]
    a, b, c, d = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('d')
    metric = Metric([[1, 0], [0, 1]], [x, y])
    T = Tensor(metric, [a, b, c, d], 'ud')
    for i, j in [(0, -1), (-2, 1), (0, 2), (2, 0)]:
        with pytest.raises(IndexError):
            T.contract(i, j)
        with pytest.raises(IndexError):
            T.transpose(i, j)
    with pytest.raises(IndexError):
        Tensor(metric, [a, b, c, d], 'uu').symmetrize(0, -1)
    with pytest.raises(IndexError):
        T.divergence(-1)
    assert T.contract(0, 1).components == (a + d,) and T.contract(1, 0).positions == ''
    assert T.transpose(1, 0).components == (a, c, b, d) and T.transpose(1, 0).positions == 'du'


def test_components_of_index_gymnastics_sympy_32077() -> None:
    # sympy/sympy#32077 TB1, TB3, TB4, TB15 (wrong slots in SymPy's replace_with_arrays and
    # PartialDerivative), here by components; expected values by hand: g*M, M*g, diff of the components
    a, b, c, d = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('d')
    minkowski = Metric([[1, 0], [0, -1]], [x, y])
    flat = Metric([[1, 0], [0, 1]], [x, y])
    H = Tensor(minkowski, [a, b, c, d], 'uu')
    assert H.lower_index(0).components == (a, b, -c, -d) and H.lower_index(1).components == (a, -b, c, -d)
    t = [Symbol('t%d' % k) for k in range(8)]
    T3 = Tensor(flat, t, 'uuu')
    moved = T3.transpose(0, 1).transpose(1, 2)
    assert all(moved[j, k, i] == T3[i, j, k] for i in range(2) for j in range(2) for k in range(2))
    # TB3: d_j H^{ij} = (y, 2*y), d_j H^{ji} = (y + 1, 2*y + 1)
    H2 = Tensor(flat, [x*y, x, y, x + y**2], 'uu')
    assert H2.covariant_derivative().contract(1, 2).components == (y, 2*y) == H2.divergence(1).components
    assert H2.covariant_derivative().contract(0, 2).components == (y + 1, 2*y + 1) == H2.divergence(0).components
    # TB4: d^j A^i in the Minkowski metric: the column of d/dy changes sign
    A = Tensor(minkowski, [x*y, y**2], 'u')
    assert A.covariant_derivative().raise_index(1).components == (y, -x, 0, -2*y)
    # TB15: the gradient of a scalar; d^j A^i = J*g**-1 with g = [[1, 2], [2, -1]], g**-1 = [[1, 2], [2, -1]]/5
    assert Tensor(flat, [x**2*y], '').covariant_derivative().components == (2*x*y, x**2)
    g12 = Metric([[1, 2], [2, -1]], [x, y])
    A12 = Tensor(g12, [x*y, y**2], 'u')
    assert A12.covariant_derivative().raise_index(1).components == ((y + 2*x)/5, (2*y - x)/5, 4*y/5, -2*y/5)
