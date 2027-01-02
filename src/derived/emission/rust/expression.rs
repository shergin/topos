use crate::MapOperation;

use super::view::{View, Walk};

/// An elementwise operation of one operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Unary {
    /// Negation.
    Neg,
    /// One transcendental of the map vocabulary, read exactly or as
    /// the `Portable` posture reads it.
    Map(MapOperation, Reading),
}

/// How emitted code computes a map: the plan's numerics posture, as
/// the one place it reaches the text. There are two readings for
/// three postures, because emitted code offers nothing to the
/// backend chain: a `Fast` plan writes the portable reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Reading {
    /// The element's exact method: the interpreter's bits.
    Exact,
    /// The element's `fast` reading, within the envelope of the exact
    /// method and the same in every build: what a `Portable` run
    /// computes.
    Fast,
}

impl Reading {
    /// Returns the name of the posture whose runs this reading
    /// computes, as the emitted function states it beside the plan's
    /// fingerprint.
    pub(super) fn posture(self) -> &'static str {
        match self {
            Reading::Exact => "Exact",
            Reading::Fast => "Portable",
        }
    }

    /// Renders the method call that applies `operation`, without its
    /// receiver.
    ///
    /// The exact reading calls the element's own method. The fast
    /// reading names the operation to the element's
    /// [`fast`](crate::Elementary::fast) hook for every operation,
    /// not only the ones an element accelerates today: the hook
    /// answers exactly where it has no kernel, so the text stays the
    /// portable reading whatever kernels an element later grows.
    pub(super) fn call(self, operation: MapOperation) -> String {
        match self {
            Reading::Fast => format!("fast(topos::MapOperation::{operation:?})"),
            Reading::Exact => {
                let method = match operation {
                    MapOperation::Exp => "exp",
                    MapOperation::Ln => "ln",
                    MapOperation::Sqrt => "sqrt",
                    MapOperation::Tanh => "tanh",
                    MapOperation::Sin => "sin",
                    MapOperation::Cos => "cos",
                    MapOperation::Log1p => "log1p",
                    MapOperation::Expm1 => "expm1",
                    MapOperation::Erf => "erf",
                    MapOperation::ErfDerivative => "erf_derivative",
                };
                format!("{method}()")
            }
        }
    }
}

/// An elementwise operation of two operands, in recorded order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Powf,
    Maximum,
    Step,
}

/// What one scheduled value is in emitted code: a view to read, or
/// elementwise arithmetic over other expressions that no statement
/// has computed yet.
///
/// Elementwise operations commute with every position: the element at
/// a position depends on its operands at that position alone. So a
/// chain of them needs one loop, not one loop and one buffer per
/// node, and the emitter keeps such a chain as a tree until a
/// consumer needs the values in a buffer. The loop it then writes
/// applies the recorded operations to each element in the recorded
/// order, which is why the fused form computes the interpreter's
/// bits: nothing is reassociated, because nothing is accumulated.
#[derive(Debug, Clone)]
pub(super) enum Expression {
    /// The elements of a view, as they stand.
    Read(View),
    /// A unary operation of a deferred operand.
    Unary(Unary, Box<Expression>),
    /// A binary operation of deferred operands.
    Binary(Binary, Box<Expression>, Box<Expression>),
}

impl Expression {
    /// Returns the view this expression reads, or `None` when it
    /// still has arithmetic to do.
    pub(super) fn as_view(&self) -> Option<&View> {
        match self {
            Expression::Read(view) => Some(view),
            _ => None,
        }
    }

    /// Calls `visit` with every view this expression reads.
    pub(super) fn each_view(&self, visit: &mut impl FnMut(&View)) {
        match self {
            Expression::Read(view) => visit(view),
            Expression::Unary(_, operand) => operand.each_view(visit),
            Expression::Binary(_, left, right) => {
                left.each_view(visit);
                right.each_view(visit);
            }
        }
    }

    /// Returns whether the element of this expression changes with a
    /// step along `axis`: some view it reads moves along that axis.
    pub(super) fn advances(&self, axis: usize) -> bool {
        match self {
            Expression::Read(view) => view.advances(axis),
            Expression::Unary(_, operand) => operand.advances(axis),
            Expression::Binary(_, left, right) => left.advances(axis) || right.advances(axis),
        }
    }

    /// Returns the walk a loop computing this expression needs: flat
    /// when every view it reads does, nested otherwise.
    pub(super) fn walk(&self) -> Walk {
        if self.walks_flat() {
            Walk::Flat
        } else {
            Walk::Nested
        }
    }

    /// Returns whether a flat loop can read every view of this
    /// expression.
    fn walks_flat(&self) -> bool {
        match self {
            Expression::Read(view) => view.walks_flat(),
            Expression::Unary(_, operand) => operand.walks_flat(),
            Expression::Binary(_, left, right) => left.walks_flat() && right.walks_flat(),
        }
    }

    /// Renders the element of this expression at the position of a
    /// loop of `walk`.
    pub(super) fn render(&self, walk: Walk) -> String {
        self.rendered(walk).text
    }

    /// Renders the element as the receiver of a method call:
    /// parenthesized unless it binds as tightly as a path.
    pub(super) fn receiver(&self, walk: Walk) -> String {
        self.rendered(walk).grouped()
    }

    /// Renders this expression with the fact a consumer needs to
    /// embed it: whether the text binds as tightly as a path.
    ///
    /// Every element is of a type parameter bounded by
    /// [`Element`](crate::Element), so a method call here can only
    /// resolve to the element contract: the scalar kernels the
    /// interpreter itself applies. A concrete `f32` would capture the
    /// standard library's inherent `tanh` instead and answer the
    /// platform's bits.
    fn rendered(&self, walk: Walk) -> Rendered {
        match self {
            Expression::Read(view) => Rendered::tight(view.element(walk)),
            Expression::Unary(Unary::Neg, operand) => {
                let operand = operand.rendered(walk);
                Rendered::loose(format!("-{}", operand.grouped()))
            }
            Expression::Unary(Unary::Map(operation, reading), operand) => {
                let operand = operand.rendered(walk);
                Rendered::tight(format!(
                    "{}.{}",
                    operand.grouped(),
                    reading.call(*operation)
                ))
            }
            Expression::Binary(operation, left, right) => {
                let left = left.rendered(walk);
                let right = right.rendered(walk);
                let infix = |operator: &str| {
                    Rendered::loose(format!("{} {operator} {}", left.grouped(), right.grouped()))
                };
                match operation {
                    Binary::Add => infix("+"),
                    Binary::Sub => infix("-"),
                    Binary::Mul => infix("*"),
                    Binary::Div => infix("/"),
                    // The exponent is taken by value and the other two
                    // right operands by reference, as the element
                    // contract declares them.
                    Binary::Powf => {
                        Rendered::tight(format!("{}.powf({})", left.grouped(), right.text))
                    }
                    Binary::Maximum => {
                        Rendered::tight(format!("{}.maximum(&{})", left.grouped(), right.grouped()))
                    }
                    Binary::Step => {
                        Rendered::tight(format!("{}.step(&{})", left.grouped(), right.grouped()))
                    }
                }
            }
        }
    }
}

/// One rendered expression and how it binds.
struct Rendered {
    text: String,
    /// Whether the text can take a method call or stand as an operand
    /// without parentheses: an index or a method call does, an infix
    /// or prefix operation does not.
    tight: bool,
}

impl Rendered {
    fn tight(text: String) -> Self {
        Self { text, tight: true }
    }

    fn loose(text: String) -> Self {
        Self { text, tight: false }
    }

    /// Returns the text, parenthesized unless it binds tightly.
    ///
    /// Floating-point arithmetic is not associative, so the grouping
    /// of the recorded tree is spelled out everywhere rather than
    /// left to operator precedence.
    fn grouped(&self) -> String {
        if self.tight {
            self.text.clone()
        } else {
            format!("({})", self.text)
        }
    }
}

#[cfg(test)]
#[path = "tests/expression_tests.rs"]
mod tests;
