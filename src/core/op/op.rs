use static_assertions::assert_impl_all;

use crate::graph::Opcode;
use crate::{Element, MapOperation, Recordable, Shape, Tensor};

use super::{
    Add, Broadcast, BroadcastAlong, Cotangents, Div, Fold, Gather, Input, Leaf, LogSoftmax,
    LogSumExp, Map, MatMul, Maximum, Mul, Narrow, Neg, Operation, Pad, Parameter, Permute, Powf,
    Reads, Reshape, Scatter, SlotId, Step, Sub, Sum, SumAlong, Unfold,
};

// Entry-time thread-safety contract; the anchor rationale is documented
// in `network.rs`.
assert_impl_all!(Op<f64>: Send, Sync);

/// The differentiable operation that produced a value, together with the
/// operation's parameters.
///
/// It is a statically sized closed set: each variant owns exactly its
/// parameters (a leaf's payload, a parameter's slot, a reduction's
/// axis), while the node's operand links live beside the node in the
/// tape's operands column and reach every method as a positional slice.
///
/// Each operation answers for itself in its own file: its opcode,
/// arity, read set, shape rule, forward computation, and derivative
/// rule. The methods below forward to the operation the variant holds,
/// and `whichever` writes that forwarding as one plain `match` per
/// method, with no boxing and no vtable, so a variant added later is
/// forwarded with no edit here, and a payload that lacks a method fails
/// to compile. The arms written by hand are the sources' (`Leaf`,
/// `Parameter`, `Input`), which are supplied rather than computed and
/// have no operation to forward to, and every arm of `forward`, whose
/// sources need arguments no operation takes.
///
/// The constructors below are the vocabulary's one spelling, so the
/// `From` impls `whichever` would add beside them are turned off.
#[whichever::dispatch(from = false)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Op<Data> {
    Leaf(Leaf<Data>),
    Parameter(Parameter),
    Input(Input),
    Add(Add),
    Sub(Sub),
    Mul(Mul),
    Div(Div),
    Neg(Neg),
    Map(Map),
    MatMul(MatMul),
    Sum(Sum),
    SumAlong(SumAlong),
    Broadcast(Broadcast),
    BroadcastAlong(BroadcastAlong),
    Reshape(Reshape),
    Permute(Permute),
    Narrow(Narrow),
    Pad(Pad),
    Unfold(Unfold),
    Fold(Fold),
    Gather(Gather),
    Scatter(Scatter),
    LogSoftmax(LogSoftmax),
    LogSumExp(LogSumExp),
    Powf(Powf),
    Maximum(Maximum),
    Step(Step),
}

impl<Data> Op<Data> {
    /// Creates a leaf op holding `data`.
    pub(crate) fn leaf(data: Data) -> Self {
        Op::Leaf(Leaf(data))
    }

    /// Creates a parameter op referencing `slot`.
    pub(crate) fn parameter(slot: SlotId) -> Self {
        Op::Parameter(Parameter(slot))
    }

    /// Creates an input op referencing `slot`.
    pub(crate) fn input(slot: SlotId) -> Self {
        Op::Input(Input(slot))
    }

    /// Creates the sum of the `[left, right]` operands.
    pub(crate) fn add() -> Self {
        Op::Add(Add)
    }

    /// Creates the difference of the `[left, right]` operands.
    pub(crate) fn sub() -> Self {
        Op::Sub(Sub)
    }

    /// Creates the product of the `[left, right]` operands.
    pub(crate) fn mul() -> Self {
        Op::Mul(Mul)
    }

    /// Creates the quotient of the `[left, right]` operands.
    pub(crate) fn div() -> Self {
        Op::Div(Div)
    }

    /// Creates the negation of the single operand.
    pub(crate) fn neg() -> Self {
        Op::Neg(Neg)
    }

    /// Creates the unary elementwise transcendental `op` of the single
    /// operand.
    pub(crate) fn map(op: MapOperation) -> Self {
        Op::Map(Map { op })
    }

    /// Creates the matrix product of the `[left, right]` operands.
    pub(crate) fn matmul() -> Self {
        Op::MatMul(MatMul)
    }

    /// Creates the sum of every value in the single operand.
    pub(crate) fn sum() -> Self {
        Op::Sum(Sum)
    }

    /// Creates the sum of the single operand along `axis`.
    pub(crate) fn sum_along(axis: usize) -> Self {
        Op::SumAlong(SumAlong { axis })
    }

    /// Creates the explicit broadcast of the single-value operand
    /// across `shape`.
    pub(crate) fn broadcast(shape: Shape) -> Self {
        Op::Broadcast(Broadcast { shape })
    }

    /// Creates the explicit repetition of the single operand along a
    /// new axis of `extent` inserted at `axis`.
    pub(crate) fn broadcast_along(axis: usize, extent: usize) -> Self {
        Op::BroadcastAlong(BroadcastAlong { axis, extent })
    }

    /// Creates the reshape of the single operand to `shape`.
    pub(crate) fn reshape(shape: Shape) -> Self {
        Op::Reshape(Reshape { shape })
    }

    /// Creates the permutation of the single operand's axes by `order`.
    pub(crate) fn permute(order: impl IntoIterator<Item = usize>) -> Self {
        Op::Permute(Permute {
            order: order.into_iter().collect(),
        })
    }

    /// Creates the window of `len` elements from `start` along `axis` of
    /// the single operand.
    pub(crate) fn narrow(axis: usize, start: usize, len: usize) -> Self {
        Op::Narrow(Narrow { axis, start, len })
    }

    /// Creates the single operand placed at `start ..` along `axis`
    /// inside zeros of `full_extent`.
    pub(crate) fn pad(axis: usize, start: usize, full_extent: usize) -> Self {
        Op::Pad(Pad {
            axis,
            start,
            full_extent,
        })
    }

    /// Creates the sliding windows of the single operand along `axis`:
    /// `size` elements every `dilation` steps, one window every `step`.
    pub(crate) fn unfold(axis: usize, size: usize, step: usize, dilation: usize) -> Self {
        Op::Unfold(Unfold {
            axis,
            size,
            step,
            dilation,
        })
    }

    /// Creates the row gather over the `[table, selection]` operands: the
    /// table's rows picked by the one-hot selection.
    pub(crate) fn gather() -> Self {
        Op::Gather(Gather)
    }

    /// Creates the log-softmax of the single operand along `axis`.
    pub(crate) fn log_softmax(axis: usize) -> Self {
        Op::LogSoftmax(LogSoftmax { axis })
    }

    /// Creates the fused log-sum-exp of the operand along `axis`.
    pub(crate) fn log_sum_exp(axis: usize) -> Self {
        Op::LogSumExp(LogSumExp { axis })
    }

    /// Creates the Heaviside step of `[operand, threshold]`.
    pub(crate) fn step() -> Self {
        Op::Step(Step)
    }

    /// Creates the fold of the operand's `(count, size)` pair at
    /// `axis` back onto an axis of `extent`.
    pub(crate) fn fold(
        axis: usize,
        size: usize,
        step: usize,
        dilation: usize,
        extent: usize,
    ) -> Self {
        Op::Fold(Fold {
            axis,
            size,
            step,
            dilation,
            extent,
        })
    }

    /// Creates the scatter-add of `[gradient, selection]` into the
    /// selection's vocabulary rows.
    pub(crate) fn scatter() -> Self {
        Op::Scatter(Scatter)
    }

    /// Creates the elementwise power of the `[base, exponent]` operands.
    pub(crate) fn powf() -> Self {
        Op::Powf(Powf)
    }

    /// Creates the elementwise maximum of the `[left, right]` operands.
    pub(crate) fn maximum() -> Self {
        Op::Maximum(Maximum)
    }
}

/// What a node is, read at record time without touching a payload.
#[whichever::dispatch]
impl<Data> Op<Data> {
    /// Returns the public opcode of this op: the payload-free
    /// snapshot the IR view prints, one variant per variant here.
    ///
    /// An operation with fields builds its opcode from an exhaustive
    /// destructure, so a field added later does not compile until the
    /// opcode accounts for it.
    #[dispatch(*)]
    pub(crate) fn opcode(&self) -> Opcode {
        match self {
            Self::Leaf(_) => Opcode::Leaf,
            Self::Parameter(_) => Opcode::Parameter,
            Self::Input(_) => Opcode::Input,
        }
    }

    /// Returns the number of operand links this op expects.
    ///
    /// Sources have none; recording asserts every node's operand list
    /// against this count at the single append site.
    #[dispatch(*)]
    pub(crate) fn arity(&self) -> usize {
        match self {
            Self::Leaf(_) | Self::Parameter(_) | Self::Input(_) => 0,
        }
    }

    /// Returns which payload values this op's derivative rule
    /// reads: the read contract behind training-plan liveness.
    /// Sources have no rule and retain nothing.
    #[dispatch(*)]
    pub(crate) fn reads(&self) -> Reads {
        match self {
            Self::Leaf(_) | Self::Parameter(_) | Self::Input(_) => Reads::NOTHING,
        }
    }
}

/// What the engine computes. Computing a payload is engine business,
/// not part of any rule, so `forward` works over the one payload the
/// graph has, `Tensor<E>`, through each operation's inherent method.
/// `infer_shape` sits beside it because a leaf's shape is its tensor's.
#[whichever::dispatch]
impl<E: Element> Op<Tensor<E>> {
    /// Infers the shape of this op's result from its `operands`'
    /// positional shapes, panicking on incompatibility.
    ///
    /// It is the shape-level mirror of `forward`: the same fold over the
    /// tape, run once per node at record time instead of once per run.
    #[dispatch(*)]
    pub(crate) fn infer_shape(&self, operands: &[Shape]) -> Shape {
        match self {
            Self::Leaf(leaf) => leaf.infer_shape(),
            Self::Parameter(_) => {
                unreachable!("parameter shapes are recorded by `record_parameter`")
            }
            Self::Input(_) => {
                unreachable!("input shapes are recorded by `record_input`")
            }
        }
    }

    /// Computes this node's payload from its `operands`' payloads
    /// (gathered positionally by the engine), or supplies it: a leaf's
    /// embedded payload, a parameter's entry in the run's `parameters`
    /// slots, or an input's entry in the run's `inputs` slots.
    ///
    /// It is the one method written out by hand. A forwarded method hands
    /// every argument on, but an operation's `forward` takes only its
    /// operands: the run's slots are for the sources. Forwarding through
    /// a second method that drops them costs the run loop a second
    /// dispatch per node, 4 to 5 percent on dispatch-bound graphs, so
    /// the `match` stays whole.
    pub(crate) fn forward(
        &self,
        operands: &[&Tensor<E>],
        parameters: &[Tensor<E>],
        inputs: &[Tensor<E>],
    ) -> Tensor<E> {
        match self {
            Self::Leaf(leaf) => leaf.0.clone(),
            Self::Parameter(parameter) => parameters[parameter.0.index()].clone(),
            Self::Input(input) => inputs[input.0.index()].clone(),
            Self::Add(add) => add.forward(operands),
            Self::Sub(sub) => sub.forward(operands),
            Self::Mul(mul) => mul.forward(operands),
            Self::Div(div) => div.forward(operands),
            Self::Neg(neg) => neg.forward(operands),
            Self::Map(map) => map.forward(operands),
            Self::MatMul(matmul) => matmul.forward(operands),
            Self::Sum(sum) => sum.forward(operands),
            Self::SumAlong(sum_along) => sum_along.forward(operands),
            Self::Broadcast(broadcast) => broadcast.forward(operands),
            Self::BroadcastAlong(broadcast_along) => broadcast_along.forward(operands),
            Self::Reshape(reshape) => reshape.forward(operands),
            Self::Permute(permute) => permute.forward(operands),
            Self::Narrow(narrow) => narrow.forward(operands),
            Self::Pad(pad) => pad.forward(operands),
            Self::Unfold(unfold) => unfold.forward(operands),
            Self::Fold(fold) => fold.forward(operands),
            Self::Gather(gather) => gather.forward(operands),
            Self::Scatter(scatter) => scatter.forward(operands),
            Self::LogSoftmax(log_softmax) => log_softmax.forward(operands),
            Self::LogSumExp(log_sum_exp) => log_sum_exp.forward(operands),
            Self::Powf(powf) => powf.forward(operands),
            Self::Maximum(maximum) => maximum.forward(operands),
            Self::Step(step) => step.forward(operands),
        }
    }
}

/// The derivative rule, forwarded to each operation's [`Operation`] impl.
#[whichever::dispatch]
impl<Data> Op<Data> {
    /// Computes one cotangent per operand, given this node's computed
    /// `output` payload and its own `gradient`; empty for leaves,
    /// parameters, and inputs, where gradients stop and get read out.
    /// The engine accumulates the returned cotangents into its gradient
    /// buffer.
    ///
    /// The rule payload is a separate parameter from the tape's own
    /// `Data` because the rules are pure trait polymorphism: the engine
    /// applies them over payload buffers, and `differentiate` applies
    /// the very same rules over recording `Trace`
    /// handles — one source of derivative truth, two interpretations.
    #[dispatch(*)]
    pub(crate) fn backward<Rule: Recordable>(
        &self,
        operands: &[&Rule],
        output: &Rule,
        gradient: &Rule,
    ) -> Cotangents<Rule> {
        match self {
            Self::Leaf(_) | Self::Parameter(_) | Self::Input(_) => Cotangents::new(),
        }
    }
}

#[cfg(test)]
#[path = "tests/op_tests.rs"]
mod tests;
