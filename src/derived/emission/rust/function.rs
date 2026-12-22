use std::fmt::Write;

use crate::payload::Layout;
use crate::{Element, EmitError, Node, Opcode, Plan, Shape};

use super::expression::{Binary, Expression, Unary};
use super::view::{View, Walk};

/// The running state of one emission: what every scheduled node is in
/// the code written so far, and that code.
struct Emitter {
    /// Per plan index, the expression a consumer of the node embeds;
    /// `None` until the node is reached, and forever for nodes the
    /// schedule skips.
    values: Vec<Option<Expression>>,
    /// Per plan index, whether the node may stay an unevaluated
    /// expression: exactly one consumer reads it, that consumer can
    /// compute it in passing, and the caller did not declare it a
    /// result.
    deferrable: Vec<bool>,
    /// The function's arguments after the sources, in schedule order.
    arguments: Vec<String>,
    /// The documentation line of each argument.
    argument_notes: Vec<String>,
    body: String,
    /// Whether the last body line was a statement rather than a node
    /// comment, so comment groups are set off by a blank line.
    after_statement: bool,
}

impl Emitter {
    /// Writes one statement line, indented `depth` levels inside the
    /// function body.
    fn line(&mut self, depth: usize, rendered: &str) {
        let indent = 4 * (depth + 1);
        writeln!(self.body, "{:indent$}{rendered}", "").expect("writing to a string cannot fail");
        self.after_statement = true;
    }

    /// Writes one node's spec line as a comment: the emitted body is
    /// the plan's own listing, with code under the nodes that need
    /// any.
    fn comment(&mut self, node: &Node) {
        if self.after_statement {
            self.body.push('\n');
        }
        writeln!(self.body, "    // {}", node.spec_line())
            .expect("writing to a string cannot fail");
        self.after_statement = false;
    }

    /// Returns the expression of an already lowered operand.
    fn operand(&self, node: &Node, position: usize) -> &Expression {
        let index = node.operands()[position].id.index();
        self.values[index]
            .as_ref()
            .expect("operands precede their consumers in plan order")
    }

    /// Returns the view of an operand a kernel or a layout operation
    /// reads. Such a consumer is not elementwise, so the operand was
    /// never deferred.
    fn operand_view(&self, node: &Node, position: usize) -> &View {
        self.operand(node, position)
            .as_view()
            .expect("an operand read through its layout is materialized")
    }

    /// Opens one loop per `(axis, extent)` pair, outermost first, and
    /// returns the depth of the innermost body.
    fn open(&mut self, looped: &[(usize, usize)]) -> usize {
        for (depth, (axis, extent)) in looped.iter().enumerate() {
            self.line(depth, &format!("for index_{axis} in 0..{extent} {{"));
        }
        looped.len()
    }

    /// Closes the loops opened down to `depth`.
    fn close(&mut self, depth: usize) {
        for level in (0..depth).rev() {
            self.line(level, "}");
        }
    }

    /// Writes the loop that computes `expression` into a fresh array
    /// named for node `index`, and returns the array's view.
    ///
    /// A flat loop serves when every operand reads in buffer order or
    /// reads one element; otherwise the loop nests one level per axis
    /// of extent above one and every operand spells its own strides.
    fn materialize(&mut self, index: usize, expression: &Expression, shape: &Shape) -> View {
        let name = format!("value_{index}");
        let volume = shape.volume();
        let output = View::owned(name.clone(), shape.clone());
        if volume == 1 {
            let element = expression.render(Walk::First);
            self.line(0, &format!("let {name} = [{element}];"));
            return output;
        }
        self.line(0, &format!("let mut {name} = [E::zero(); {volume}];"));
        let walk = expression.walk();
        let assignment = format!("{} = {};", output.element(walk), expression.render(walk));
        if walk == Walk::Flat {
            self.line(0, &format!("for index in 0..{volume} {{"));
            self.line(1, &assignment);
            self.line(0, "}");
        } else {
            let depth = self.open(&looped(shape));
            self.line(depth, &assignment);
            self.close(depth);
        }
        output
    }

    /// Writes the product of two operands into an array named for node
    /// `index`: one call of the reference kernel per position of the
    /// leading axes, in the interpreter's batch order. A rank-2
    /// product has no leading axes and is the one call.
    ///
    /// Each batch position names one matrix of each operand and of
    /// the output. Narrowing a view's trailing two axes to their
    /// first element leaves a view whose position is where that
    /// matrix starts, so the loop nest hands the kernel three slices
    /// and the matrix strides, and a strided operand is passed as it
    /// stands.
    fn multiply(&mut self, index: usize, left: &View, right: &View, shape: &Shape) -> View {
        let rank = shape.rank();
        let corner =
            |view: &View| view.relaid(view.layout().narrow(rank - 2, 0, 1).narrow(rank - 1, 0, 1));
        let operand = |view: &View| {
            let strides = view.layout().strides();
            format!(
                "{}, [{}, {}],",
                corner(view).slice_from(Walk::Nested),
                strides[rank - 2],
                strides[rank - 1]
            )
        };
        let name = format!("value_{index}");
        let output = View::owned(name.clone(), shape.clone());
        let (rows, columns) = (shape.axes()[rank - 2], shape.axes()[rank - 1]);
        let inner = left.layout().shape().axes()[rank - 1];
        let batch = looped(&Shape::new(shape.axes()[..rank - 2].iter().copied()));
        let product = if batch.is_empty() {
            format!("&mut {name},")
        } else {
            format!(
                "&mut {name}[{}..][..{}],",
                corner(&output).position(Walk::Nested),
                rows * columns
            )
        };
        self.line(
            0,
            &format!("let mut {name} = [E::zero(); {}];", shape.volume()),
        );
        let depth = self.open(&batch);
        self.line(depth, "topos::reference::multiply_into(");
        self.line(depth + 1, "&topos::GemmTask::new(");
        self.line(depth + 2, &operand(left));
        self.line(depth + 2, &operand(right));
        self.line(depth + 2, &format!("{rows}, {inner}, {columns},"));
        self.line(depth + 1, "),");
        self.line(depth + 1, &product);
        self.line(depth, ");");
        self.close(depth);
        output
    }

    /// Writes the sum of every element of `operand`, which walks
    /// flat, into a one-element array named for node `index`.
    ///
    /// The elements are folded in logical order from the first, in
    /// the element's accumulator type, and demoted once: the order
    /// and the precision of the interpreter's own sum. A sum is where
    /// reassociation would enter, so the loop is written to leave the
    /// compiler nothing to reorder.
    fn sum(&mut self, index: usize, operand: &Expression, source: &Shape) -> View {
        let name = format!("value_{index}");
        let volume = source.volume();
        let seed = operand.receiver(Walk::First);
        self.line(0, &format!("let {name} = {{"));
        if volume == 1 {
            self.line(1, &format!("let total = {seed}.promote();"));
        } else {
            self.line(1, &format!("let mut total = {seed}.promote();"));
            self.line(1, &format!("for index in 1..{volume} {{"));
            let term = operand.receiver(Walk::Flat);
            self.line(2, &format!("total = total + {term}.promote();"));
            self.line(1, "}");
        }
        self.line(1, "[E::demote(total)]");
        self.line(0, "};");
        View::owned(name, Shape::scalar())
    }

    /// Writes the sum of `operand` along `axis` into an array named
    /// for node `index`, shaped `shape`: the operand's shape, `source`,
    /// with that axis removed.
    ///
    /// Every output element owns one accumulator, folded along the
    /// axis in ascending order from its first term, as the
    /// interpreter folds it. The reduced axis is the innermost loop
    /// and the operand may still be a deferred expression, so a
    /// reduction of elementwise arithmetic is one loop nest with no
    /// buffer between them.
    fn sum_along(
        &mut self,
        index: usize,
        operand: &Expression,
        source: &Shape,
        axis: usize,
        shape: &Shape,
    ) -> View {
        let name = format!("value_{index}");
        let output = View::owned(name.clone(), shape.clone());
        // The output as the loops below address it: through the
        // operand's axes, with the reduced axis moving nothing.
        let target = output.relaid(output.layout().broadcast_along(axis, source));
        self.line(
            0,
            &format!("let mut {name} = [E::zero(); {}];", shape.volume()),
        );
        let kept: Vec<(usize, usize)> = looped(source)
            .into_iter()
            .filter(|&(position, _)| position != axis)
            .collect();
        let depth = self.open(&kept);
        let extent = source.axes()[axis];
        let seed = operand.receiver(Walk::Seed(axis));
        if extent == 1 {
            self.line(depth, &format!("let total = {seed}.promote();"));
        } else {
            self.line(depth, &format!("let mut total = {seed}.promote();"));
            self.line(depth, &format!("for index_{axis} in 1..{extent} {{"));
            let term = operand.receiver(Walk::Nested);
            self.line(depth + 1, &format!("total = total + {term}.promote();"));
            self.line(depth, "}");
        }
        self.line(
            depth,
            &format!("{} = E::demote(total);", target.element(Walk::Nested)),
        );
        self.close(depth);
        output
    }

    /// Writes the fused log-sum-exp of the view `operand` along
    /// `axis` into an array named for node `index`: the reduced form
    /// when `normalized` is false, shaped as `source` without the
    /// axis, and the log-softmax when it is true, shaped as `source`.
    ///
    /// The statements are the interpreter's formula spelled per lane,
    /// in its order: the lane's maximum folded from its first
    /// element, the exponentials of the shifted lane summed in the
    /// accumulator type and demoted once, and the logarithm of that
    /// sum. The reduced form adds the maximum back; the normalized
    /// form subtracts the logarithm from every shifted element.
    fn log_sum_exp(
        &mut self,
        index: usize,
        operand: &View,
        source: &Shape,
        axis: usize,
        shape: &Shape,
        normalized: bool,
    ) -> View {
        let name = format!("value_{index}");
        let output = View::owned(name.clone(), shape.clone());
        self.line(
            0,
            &format!("let mut {name} = [E::zero(); {}];", shape.volume()),
        );
        let kept: Vec<(usize, usize)> = looped(source)
            .into_iter()
            .filter(|&(position, _)| position != axis)
            .collect();
        let depth = self.open(&kept);
        let extent = source.axes()[axis];
        let first = operand.element(Walk::Seed(axis));
        let element = operand.element(Walk::Nested);
        if extent == 1 {
            self.line(depth, &format!("let peak = {first};"));
            self.line(
                depth,
                &format!("let total = ({first} - peak).exp().promote();"),
            );
        } else {
            self.line(depth, &format!("let mut peak = {first};"));
            self.line(depth, &format!("for index_{axis} in 1..{extent} {{"));
            self.line(depth + 1, &format!("peak = peak.maximum(&{element});"));
            self.line(depth, "}");
            self.line(
                depth,
                &format!("let mut total = ({first} - peak).exp().promote();"),
            );
            self.line(depth, &format!("for index_{axis} in 1..{extent} {{"));
            self.line(
                depth + 1,
                &format!("total = total + ({element} - peak).exp().promote();"),
            );
            self.line(depth, "}");
        }
        if normalized {
            self.line(depth, "let normalizer = E::demote(total).ln();");
            let assignment = format!(
                "{} = ({element} - peak) - normalizer;",
                output.element(Walk::Nested)
            );
            if extent == 1 {
                self.line(depth, &assignment);
            } else {
                self.line(depth, &format!("for index_{axis} in 0..{extent} {{"));
                self.line(depth + 1, &assignment);
                self.line(depth, "}");
            }
        } else {
            let target = output.relaid(output.layout().broadcast_along(axis, source));
            self.line(
                depth,
                &format!(
                    "{} = peak + E::demote(total).ln();",
                    target.element(Walk::Nested)
                ),
            );
        }
        self.close(depth);
        output
    }

    /// Writes `operand`, shaped `source`, into zeros of `shape` at
    /// `start` along `axis`, as an array named for node `index`.
    ///
    /// The window of the output the operand lands in is a narrowed
    /// view of it, so one loop nest over the operand's shape fills
    /// it; everything outside the window keeps the zero the array
    /// starts with.
    fn pad(
        &mut self,
        index: usize,
        operand: &Expression,
        source: &Shape,
        axis: usize,
        start: usize,
        shape: &Shape,
    ) -> View {
        let name = format!("value_{index}");
        let output = View::owned(name.clone(), shape.clone());
        let window = output.relaid(output.layout().narrow(axis, start, source.axes()[axis]));
        self.line(
            0,
            &format!("let mut {name} = [E::zero(); {}];", shape.volume()),
        );
        let depth = self.open(&looped(source));
        self.line(
            depth,
            &format!(
                "{} = {};",
                window.element(Walk::Nested),
                operand.render(Walk::Nested)
            ),
        );
        self.close(depth);
        output
    }
}

/// Returns the `(axis, extent)` pairs of `shape` a loop nest walks:
/// every axis of extent above one.
fn looped(shape: &Shape) -> Vec<(usize, usize)> {
    shape
        .axes()
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, extent)| extent > 1)
        .collect()
}

/// Returns whether `opcode` computes each element from its operands'
/// elements at the same position and nothing else.
fn elementwise(opcode: &Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Neg
            | Opcode::Map { .. }
            | Opcode::Powf
            | Opcode::Maximum
            | Opcode::Step
    )
}

/// Returns whether `opcode` can compute a deferred operand in
/// passing: an elementwise operation embeds it in its own loop, a sum
/// folds it term by term, and a pad stores it element by element.
fn fuses(opcode: &Opcode) -> bool {
    elementwise(opcode)
        || matches!(
            opcode,
            Opcode::Sum | Opcode::SumAlong { .. } | Opcode::Pad { .. }
        )
}

/// Returns whether `name` can name a Rust function: an ASCII letter
/// or underscore, then ASCII letters, digits, and underscores.
fn is_identifier(name: &str) -> bool {
    let mut characters = name.chars();
    let leads = characters
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_');
    leads && characters.all(|character| character.is_ascii_alphanumeric() || character == '_')
}

impl<E: Element> Plan<E> {
    /// Writes this plan as one Rust function named `name`: the
    /// schedule as straight-line code, for the compiler already
    /// building the caller's crate.
    ///
    /// The function takes the plan's packed [`Sources`](crate::Sources)
    /// and one fixed-size array per scheduled input, in schedule
    /// order, and returns the declared results
    /// ([`Plan::results`]: the entry's roots, then its observes) as
    /// fixed-size arrays in row-major order — one array, or a tuple
    /// when the entry declared several. It is generic over the
    /// element, so the text depends on the plan's structure alone,
    /// and a call allocates nothing: every value it materializes is
    /// an array on the stack. The one exception is the kernel's own:
    /// a matrix product whose right operand's rows sit more than
    /// 4 KiB apart, over a thousand `f32` columns, streams through a
    /// row of accumulators that
    /// [`multiply_into`](crate::reference::multiply_into) allocates.
    ///
    /// The text is a reading of the plan, not a second compiler:
    ///
    /// - A layout operation — a broadcast, a permutation, a narrowed
    ///   window, a reshape, sliding windows — writes no code. The
    ///   emitter runs the interpreter's own layout algebra and the
    ///   loops that follow index through the result.
    /// - A chain of elementwise operations writes one loop, applying
    ///   the recorded operations to each element in recorded order
    ///   through the element contract, the same scalar kernels the
    ///   interpreter applies.
    /// - A matrix product is one call of
    ///   [`reference::multiply_into`](crate::reference::multiply_into),
    ///   the interpreter's own kernel, over the operands' strides; a
    ///   batched product is that call once per batch position.
    /// - A sum folds its terms in the interpreter's order, with one
    ///   accumulator per output element, and computes elementwise
    ///   operands in passing. The fused log-sum-exp and log-softmax
    ///   are the interpreter's formula, spelled per lane.
    ///
    /// Nothing reorders a sum, so the function computes the bits of
    /// [`Network::forward`](crate::Network::forward) — under either
    /// numerics posture: `Fast` permits a faster kernel and requires
    /// none, and emitted code offers no work to the backend chain.
    ///
    /// The function states the plan's [`Fingerprint`](crate::Fingerprint)
    /// and reads its sources through [`Sources::of`](crate::Sources::of),
    /// so sources packed from a plan of another structure are refused
    /// rather than misread. The output is the item alone, with paths
    /// spelled from `topos::`, so it can be written to a file of its
    /// own, included, or pasted; it carries `#[rustfmt::skip]` and
    /// allows the style lints, because its formatting is the
    /// emitter's.
    ///
    /// Every materialized value is a stack array, so a call's stack
    /// use is at most the summed volume of the scheduled nodes, and
    /// less wherever a chain fuses or a layout operation writes
    /// nothing. That suits the small models the function exists for,
    /// and is the limit on larger ones.
    ///
    /// # Errors
    /// [`EmitError::Unsupported`] names the first scheduled operation
    /// this emission does not lower yet. Everything a dense,
    /// convolutional, or attention network evaluates lowers, and so
    /// does a dense network's loss with its recorded gradient. Three
    /// operations do not: `Fold`, which is the adjoint of sliding
    /// windows, and the lookups `Gather` and `Scatter`.
    ///
    /// # Panics
    /// Panics if `name` is not an ASCII Rust identifier.
    pub fn emit_rust(&self, name: &str) -> Result<String, EmitError> {
        assert!(is_identifier(name), "`{name}` cannot name a Rust function");
        let results: Vec<usize> = self
            .results()
            .iter()
            .map(|symbol| symbol.id.index())
            .collect();

        // Deferral: a node stays an expression when its one consumer
        // can compute it in passing. Two readers would compute it
        // twice, a kernel needs it in a buffer, and a result has to
        // exist to be returned.
        let mut readers = vec![0usize; self.len()];
        let mut deferrable = vec![true; self.len()];
        for node in self.nodes() {
            let fuses = fuses(node.opcode());
            for operand in node.operands() {
                let index = operand.id.index();
                readers[index] += 1;
                deferrable[index] &= fuses;
            }
        }
        for (index, deferrable_node) in deferrable.iter_mut().enumerate() {
            *deferrable_node &= readers[index] == 1 && !results.contains(&index);
        }

        let mut emitter = Emitter {
            values: vec![None; self.len()],
            deferrable,
            arguments: Vec::new(),
            argument_notes: Vec::new(),
            body: String::new(),
            after_statement: false,
        };
        let mut spans = self.source_spans().into_iter();
        let mut reads_sources = false;

        for node in self.nodes() {
            let index = node.symbol().id.index();
            let shape = node.shape();
            let volume = shape.volume();
            emitter.comment(&node);

            let unary = |emitter: &Emitter, operation: Unary| {
                Expression::Unary(operation, Box::new(emitter.operand(&node, 0).clone()))
            };
            let binary = |emitter: &Emitter, operation: Binary| {
                Expression::Binary(
                    operation,
                    Box::new(emitter.operand(&node, 0).clone()),
                    Box::new(emitter.operand(&node, 1).clone()),
                )
            };
            let unsupported = || EmitError::Unsupported {
                node: index,
                operation: node.name(),
            };

            let expression = match node.opcode() {
                Opcode::Input => {
                    let argument = format!("input_{index}");
                    emitter
                        .arguments
                        .push(format!("{argument}: &[E; {volume}]"));
                    emitter
                        .argument_notes
                        .push(format!("`{argument}`: node {index}, shaped `{shape}`."));
                    Expression::Read(View::borrowed(argument, Layout::contiguous(shape.clone())))
                }
                Opcode::Parameter | Opcode::Leaf => {
                    let span = spans.next().expect("every bound source has a span");
                    debug_assert_eq!(span.node, index);
                    let kind = if *node.opcode() == Opcode::Parameter {
                        "parameter"
                    } else {
                        "leaf"
                    };
                    let source = format!("{kind}_{index}");
                    emitter.line(
                        0,
                        &format!(
                            "let {source} = &sources[{}..{}];",
                            span.start,
                            span.start + span.len
                        ),
                    );
                    reads_sources = true;
                    // A leaf stored as a constant packs one element and
                    // reads as that element spread across its shape.
                    let layout = if span.len == volume {
                        Layout::contiguous(shape.clone())
                    } else {
                        Layout::contiguous(Shape::scalar()).broadcast(shape.clone())
                    };
                    Expression::Read(View::borrowed(source, layout))
                }
                Opcode::Add => binary(&emitter, Binary::Add),
                Opcode::Sub => binary(&emitter, Binary::Sub),
                Opcode::Mul => binary(&emitter, Binary::Mul),
                Opcode::Div => binary(&emitter, Binary::Div),
                Opcode::Powf => binary(&emitter, Binary::Powf),
                Opcode::Maximum => binary(&emitter, Binary::Maximum),
                Opcode::Step => binary(&emitter, Binary::Step),
                Opcode::Neg => unary(&emitter, Unary::Neg),
                Opcode::Map { operation } => unary(&emitter, Unary::Map(*operation)),
                Opcode::Broadcast { shape } => {
                    let view = emitter.operand_view(&node, 0);
                    Expression::Read(view.relaid(view.layout().broadcast(shape.clone())))
                }
                Opcode::BroadcastAlong { axis, .. } => {
                    let view = emitter.operand_view(&node, 0);
                    Expression::Read(view.relaid(view.layout().broadcast_along(*axis, shape)))
                }
                Opcode::Permute { order } => {
                    let view = emitter.operand_view(&node, 0);
                    Expression::Read(view.relaid(view.layout().permute(order)))
                }
                Opcode::Narrow { axis, start, len } => {
                    let view = emitter.operand_view(&node, 0);
                    Expression::Read(view.relaid(view.layout().narrow(*axis, *start, *len)))
                }
                Opcode::Reshape { shape } => {
                    let view = emitter.operand_view(&node, 0).clone();
                    match view.layout().reshape(shape.clone()) {
                        Some(layout) => Expression::Read(view.relaid(layout)),
                        // A strided view has no strides for the new
                        // shape, so its elements are first copied out
                        // in logical order, as the interpreter does.
                        None => {
                            let source = view.layout().shape().clone();
                            emitter.materialize(index, &Expression::Read(view), &source);
                            Expression::Read(View::owned(format!("value_{index}"), shape.clone()))
                        }
                    }
                }
                Opcode::MatMul => {
                    let left = emitter.operand_view(&node, 0).clone();
                    let right = emitter.operand_view(&node, 1).clone();
                    Expression::Read(emitter.multiply(index, &left, &right, shape))
                }
                Opcode::Sum => {
                    let operand_index = node.operands()[0].id.index();
                    let source = self.shapes()[operand_index].clone();
                    // A sum folds in logical order with one
                    // accumulator, which a flat loop spells directly.
                    // An operand read through strides is first laid
                    // out in that order, and later readers share the
                    // copy.
                    if emitter.operand(&node, 0).walk() != Walk::Flat {
                        let strided = emitter.operand(&node, 0).clone();
                        let copied = emitter.materialize(operand_index, &strided, &source);
                        emitter.values[operand_index] = Some(Expression::Read(copied));
                    }
                    let operand = emitter.operand(&node, 0).clone();
                    Expression::Read(emitter.sum(index, &operand, &source))
                }
                Opcode::SumAlong { axis } => {
                    let operand_index = node.operands()[0].id.index();
                    let source = self.shapes()[operand_index].clone();
                    let operand = emitter.operand(&node, 0).clone();
                    Expression::Read(emitter.sum_along(index, &operand, &source, *axis, shape))
                }
                Opcode::Unfold {
                    axis,
                    size,
                    step,
                    dilation,
                } => {
                    let view = emitter.operand_view(&node, 0);
                    Expression::Read(
                        view.relaid(view.layout().unfold(*axis, *size, *step, *dilation)),
                    )
                }
                Opcode::Pad { axis, start, .. } => {
                    let operand_index = node.operands()[0].id.index();
                    let source = self.shapes()[operand_index].clone();
                    let operand = emitter.operand(&node, 0).clone();
                    Expression::Read(emitter.pad(index, &operand, &source, *axis, *start, shape))
                }
                Opcode::LogSumExp { axis } | Opcode::LogSoftmax { axis } => {
                    let operand_index = node.operands()[0].id.index();
                    let source = self.shapes()[operand_index].clone();
                    let operand = emitter.operand_view(&node, 0).clone();
                    let normalized = matches!(node.opcode(), Opcode::LogSoftmax { .. });
                    Expression::Read(
                        emitter.log_sum_exp(index, &operand, &source, *axis, shape, normalized),
                    )
                }
                Opcode::Fold { .. } | Opcode::Gather | Opcode::Scatter => return Err(unsupported()),
            };

            let settled = if expression.as_view().is_none() && !emitter.deferrable[index] {
                Expression::Read(emitter.materialize(index, &expression, shape))
            } else {
                expression
            };
            emitter.values[index] = Some(settled);
        }

        // Results in declared order. A result that is still a view —
        // a source returned as it stands, a window of another value —
        // is copied into an array of its own shape.
        let mut returned: Vec<String> = Vec::new();
        let mut return_types: Vec<String> = Vec::new();
        let mut return_notes: Vec<String> = Vec::new();
        for &index in &results {
            let shape = self.shapes()[index].clone();
            let expression = emitter.values[index]
                .clone()
                .expect("results are scheduled");
            let view = expression.as_view().expect("results are never deferred");
            let array = match view.whole() {
                Some(array) => array.to_string(),
                None => {
                    if emitter.after_statement {
                        emitter.body.push('\n');
                    }
                    emitter.line(
                        0,
                        &format!("// Result {index} is a view: its elements are copied out."),
                    );
                    let copied = emitter.materialize(index, &expression, &shape);
                    copied
                        .whole()
                        .expect("a materialized value is whole")
                        .to_string()
                }
            };
            returned.push(array);
            return_types.push(format!("[E; {}]", shape.volume()));
            return_notes.push(format!("node {index}, shaped `{shape}`"));
        }

        let fingerprint = self.fingerprint();
        let grouped = |items: &[String]| match items {
            [single] => single.clone(),
            several => format!("({})", several.join(", ")),
        };
        let mut text = String::new();
        let mut put = |line: &str| {
            text.push_str(line);
            text.push('\n');
        };
        put(&format!(
            "/// Computes the plan `{fingerprint}`, as written by `Plan::emit_rust`."
        ));
        put("///");
        put("/// Emit it again instead of editing it.");
        put("///");
        put("/// # Parameters");
        put("/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.");
        for note in &emitter.argument_notes {
            put(&format!("/// - {note}"));
        }
        put("///");
        put("/// # Returns");
        match return_notes.as_slice() {
            [] => put("/// Nothing: the plan declares no results."),
            [single] => put(&format!("/// The values of {single}, in row-major order.")),
            several => {
                put("/// In row-major order, the values of:");
                for note in several {
                    put(&format!("/// - {note}"));
                }
            }
        }
        put("#[rustfmt::skip]");
        put("#[allow(clippy::all)]");
        put(&format!("pub fn {name}<E: topos::Element + Copy>("));
        put("    sources: &topos::Sources<E>,");
        for argument in &emitter.arguments {
            put(&format!("    {argument},"));
        }
        put(&format!(") -> {} {{", grouped(&return_types)));
        let bits = format!("{fingerprint}");
        let stamp = format!(
            "sources.of(topos::Fingerprint::new(0x{}_{}_{}_{}));",
            &bits[0..4],
            &bits[4..8],
            &bits[8..12],
            &bits[12..16]
        );
        if reads_sources {
            put(&format!("    let sources = {stamp}"));
        } else {
            put(&format!("    let _ = {stamp}"));
        }
        put("");
        text.push_str(&emitter.body);
        if !emitter.body.is_empty() {
            text.push('\n');
        }
        text.push_str(&format!("    {}\n", grouped(&returned)));
        text.push_str("}\n");
        Ok(text)
    }
}

#[cfg(test)]
#[path = "tests/function_tests.rs"]
mod tests;
