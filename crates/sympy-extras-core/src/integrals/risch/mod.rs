//! The Risch algorithm, ported from `sympy_extras.integrals.risch`.

pub mod algebraic;
pub mod algebraic_exponential;
pub mod algebraic_primitive;
pub mod algebraic_solutions;
pub mod arcs;
pub mod cancellation;
pub mod cde;
pub mod constants;
pub mod error_functions;
pub mod higher_polylogarithms;
pub mod hyperbolic;
pub mod logarithmic_integrals;
pub mod logderivative;
pub mod mixed_exponential;
pub mod mixed_primitive;
pub mod nonlinear;
pub mod parametric;
pub mod polylogarithms;
pub mod polymatrix;
pub mod prde;
pub mod primitive_fractions;
pub mod radical_tower;
pub mod rationaltools;
pub mod ratsols;
pub mod rde;
pub mod riccati;
#[allow(clippy::module_inception)]
pub mod risch;
pub mod specials;
pub mod tower;
