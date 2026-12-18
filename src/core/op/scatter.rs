use smallvec::smallvec;

use crate::graph::Opcode;
use crate::{Element, Recordable, Shape, Tensor};

use super::{Cotangents, Operation, Reads, binary};

/// The rows of a gradient scatter-added into a table by a one-hot
/// selection, with operands `[gradient, selection]`:
/// [`Gather`](super::Gather)'s adjoint, [`Recordable::scatter`] as a
/// node. The result's row count is the selection's vocabulary — its
/// second axis — so the operation carries no parameters.
///
/// It exists as an opcode because `gather`'s derivative rule speaks
/// `scatter`, so recorded gradients of embedding lookups need it on
/// the tape. The compact form is deliberate: composing the same map
/// as `matmul(transpose(selection), gradient)` is exact mathematics
/// but densifies the one-hot at embedding scale. The gradient of the
/// scattered operand is the incoming gradient gathered back by the
/// same selection — the pair is adjoint in both directions — and the
/// selection is data, not a differentiable dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Scatter;

impl Scatter {
    /// Returns the opcode the IR view prints for this operation.
    pub(crate) fn opcode(&self) -> Opcode {
        Opcode::Scatter
    }

    /// Returns the arity: two operands.
    pub(crate) fn arity(&self) -> usize {
        2
    }

    /// Returns the read set of the derivative rule below.
    /// It reads the selection payload (the gather needs its indices);
    /// the gradient contributes nothing.
    pub(crate) fn reads(&self) -> Reads {
        Reads {
            operands: [false, true],
            output: false,
        }
    }

    /// Infers the result shape `[vocab, ...gradient.shape[1..]]`,
    /// requiring the selection to be rank 2 with one row per gradient
    /// row.
    pub(crate) fn infer_shape(&self, operands: &[Shape]) -> Shape {
        let (gradient, selection) = binary(operands);
        assert!(
            gradient.rank() >= 1,
            "scatter needs a gradient with a leading selection axis, got {gradient}"
        );
        assert_eq!(
            selection.rank(),
            2,
            "scatter selection must be rank 2 [count, vocab], got {selection}"
        );
        assert_eq!(
            selection.axes()[0],
            gradient.axes()[0],
            "scatter gradient rows {} disagree with the selection count {}",
            gradient.axes()[0],
            selection.axes()[0]
        );
        Shape::new(std::iter::once(selection.axes()[1]).chain(gradient.axes()[1..].iter().copied()))
    }
}

impl Scatter {
    pub(crate) fn forward<E: Element>(&self, operands: &[&Tensor<E>]) -> Tensor<E> {
        let (&gradient, &selection) = binary(operands);
        gradient.scatter(selection)
    }
}

impl<Rule: Recordable> Operation<Rule> for Scatter {
    fn backward(&self, operands: &[&Rule], _output: &Rule, gradient: &Rule) -> Cotangents<Rule> {
        let (_, &selection) = binary(operands);
        smallvec![Some(gradient.gather(selection)), None]
    }
}

#[cfg(test)]
#[path = "tests/scatter_tests.rs"]
mod tests;
