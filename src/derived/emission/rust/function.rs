use std::fmt::Write;

use crate::payload::Layout;
use crate::{Element, EmitError, MapOperation, Node, Numerics, Opcode, Plan, Shape, Symbol};

use super::expression::{Binary, Expression, Reading, Unary};
use super::view::{View, Walk};

/// The row indices of a source that lookups read as a selection.
#[derive(Debug, Clone)]
struct Selection {
    /// One index per row, as a view of the argument or of the packed
    /// index block.
    rows: View,
    /// Whether the caller supplies the indices with each call. Those
    /// are whatever was passed; a leaf's were checked against the
    /// vocabulary when the selection was built.
    fed: bool,
    /// The statement binding a leaf's span of the index block, until
    /// the first lookup that reads a row through it has written it.
    /// A lookup whose target has one row, or one row repeated, reads
    /// none, and a binding nothing reads would be an unused variable
    /// in the caller's build.
    binding: Option<String>,
}

/// The running state of one emission: what every scheduled node is in
/// the code written so far, and that code.
struct Emitter {
    /// Per plan index, the expression a consumer of the node embeds;
    /// `None` until the node is reached, and forever for nodes the
    /// schedule skips.
    values: Vec<Option<Expression>>,
    /// Per plan index, the row indices of a source that lookups read
    /// as a selection.
    selections: Vec<Option<Selection>>,
    /// Whether some statement written so far reads the packed index
    /// block.
    reads_indices: bool,
    /// How the function computes its maps: the plan's posture.
    reading: Reading,
    /// Per plan index, whether the node may stay an unevaluated
    /// expression: exactly one consumer reads it, that consumer can
    /// compute it in passing, and the caller did not declare it a
    /// result.
    deferrable: Vec<bool>,
    /// The function's arguments after the sources, as the schedule
    /// reaches their inputs. [`Emitter::signature`] puts them in the
    /// order the caller declared.
    arguments: Vec<Argument>,
    body: String,
    /// Whether the last body line was a statement rather than a node
    /// comment, so comment groups are set off by a blank line.
    after_statement: bool,
}

/// One argument of an emitted function: the array a scheduled input
/// is handed in.
struct Argument {
    /// The plan index of the input.
    node: usize,
    /// The argument as the signature spells it, name and type.
    declaration: String,
    /// The argument's line of the function's documentation.
    note: String,
    /// The statement binding a name the caller chose to the `input_N`
    /// the body reads. The body is then the same text whatever the
    /// arguments are called, and a caller's name can never meet a
    /// local the emitter writes.
    binding: Option<String>,
}

impl Emitter {
    /// Declares the argument of input `index`, typed `kind`, and
    /// returns the name the body reads it by.
    ///
    /// The signature spells the caller's `name` when there is one and
    /// `input_N` otherwise; `note` completes the argument's
    /// documentation line.
    fn argument(&mut self, index: usize, name: Option<&str>, kind: &str, note: &str) -> String {
        let read = format!("input_{index}");
        let spelled = name.unwrap_or(&read);
        self.arguments.push(Argument {
            node: index,
            declaration: format!("{spelled}: {kind}"),
            note: format!("`{spelled}`: node {index}, {note}"),
            binding: name.map(|_| format!("let {read} = {spelled};")),
        });
        read
    }

    /// Returns the arguments in the order the signature lists them:
    /// the inputs the caller declared, in the order of `declared`,
    /// then the rest as the schedule reaches them.
    ///
    /// The order is declared for the same reason the result order is:
    /// a call site is positional, and two arguments of one shape that
    /// trade places still compile.
    fn signature(&self, declared: &[usize]) -> Vec<&Argument> {
        let named = declared.iter().map(|&node| {
            self.arguments
                .iter()
                .find(|argument| argument.node == node)
                .expect("every scheduled input declares its argument")
        });
        let rest = self
            .arguments
            .iter()
            .filter(|argument| !declared.contains(&argument.node));
        named.chain(rest).collect()
    }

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

    /// Opens one loop per `(axis, extent)` pair at `base` depth,
    /// outermost first, and returns the depth of the innermost body.
    fn open(&mut self, base: usize, looped: &[(usize, usize)]) -> usize {
        for (level, (axis, extent)) in looped.iter().enumerate() {
            self.line(base + level, &format!("for index_{axis} in 0..{extent} {{"));
        }
        base + looped.len()
    }

    /// Closes the loops opened from `base` down to `depth`.
    fn close(&mut self, base: usize, depth: usize) {
        for level in (base..depth).rev() {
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
            let depth = self.open(0, &looped(shape));
            self.line(depth, &assignment);
            self.close(0, depth);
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
        let depth = self.open(0, &batch);
        self.line(depth, "topos::reference::multiply_into(");
        self.line(depth + 1, "&topos::GemmTask::new(");
        self.line(depth + 2, &operand(left));
        self.line(depth + 2, &operand(right));
        self.line(depth + 2, &format!("{rows}, {inner}, {columns},"));
        self.line(depth + 1, "),");
        self.line(depth + 1, &product);
        self.line(depth, ");");
        self.close(0, depth);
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
        let depth = self.open(0, &kept);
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
        self.close(0, depth);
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
        let depth = self.open(0, &kept);
        let extent = source.axes()[axis];
        let first = operand.element(Walk::Seed(axis));
        let element = operand.element(Walk::Nested);
        // The formula's own two maps follow the plan's posture like
        // any recorded map: a `Portable` or `Fast` run of the plan
        // offers them to the chain as well.
        let exp = self.reading.call(MapOperation::Exp);
        let ln = self.reading.call(MapOperation::Ln);
        if extent == 1 {
            self.line(depth, &format!("let peak = {first};"));
            self.line(
                depth,
                &format!("let total = ({first} - peak).{exp}.promote();"),
            );
        } else {
            self.line(depth, &format!("let mut peak = {first};"));
            self.line(depth, &format!("for index_{axis} in 1..{extent} {{"));
            self.line(depth + 1, &format!("peak = peak.maximum(&{element});"));
            self.line(depth, "}");
            self.line(
                depth,
                &format!("let mut total = ({first} - peak).{exp}.promote();"),
            );
            self.line(depth, &format!("for index_{axis} in 1..{extent} {{"));
            self.line(
                depth + 1,
                &format!("total = total + ({element} - peak).{exp}.promote();"),
            );
            self.line(depth, "}");
        }
        if normalized {
            self.line(depth, &format!("let normalizer = E::demote(total).{ln};"));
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
                    "{} = peak + E::demote(total).{ln};",
                    target.element(Walk::Nested)
                ),
            );
        }
        self.close(0, depth);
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
        let depth = self.open(0, &looped(source));
        self.line(
            depth,
            &format!(
                "{} = {};",
                window.element(Walk::Nested),
                operand.render(Walk::Nested)
            ),
        );
        self.close(0, depth);
        output
    }

    /// Returns the selection at plan index `index` for a lookup that
    /// indexes `target` with the selected row, writing the
    /// selection's pending binding first if this lookup will read a
    /// row through it.
    fn selected(&mut self, index: usize, target: &View) -> Selection {
        let selection = self.selections[index]
            .as_mut()
            .expect("a lookup's selection was lowered as one");
        let pending = if selection.fed || target.advances(0) {
            selection.binding.take()
        } else {
            None
        };
        let selection = selection.clone();
        if let Some(binding) = pending {
            self.line(0, &binding);
            self.reads_indices = true;
        }
        selection
    }

    /// Opens the loop over the rows a lookup selects, at `base`
    /// depth, and binds the selected row as the local `row` when the
    /// `target` the lookup indexes with it moves along its first
    /// axis; returns the depth of the body. `indexed` says whether
    /// the body reads the loop's own index, which decides whether the
    /// loop names it.
    ///
    /// A fed selection is whatever the caller passed, so each of its
    /// rows is checked against the vocabulary first: a lookup reads
    /// its table through a layout, and an index past the vocabulary
    /// could land inside the buffer on another row.
    fn select(
        &mut self,
        base: usize,
        selection: &Selection,
        target: &View,
        indexed: bool,
    ) -> usize {
        let count = selection.rows.layout().shape().axes()[0];
        let binds = selection.fed || target.advances(0);
        let depth = if count > 1 {
            let index = if binds || indexed { "index_0" } else { "_" };
            self.line(base, &format!("for {index} in 0..{count} {{"));
            base + 1
        } else {
            base
        };
        if binds {
            self.line(
                depth,
                &format!("let row = {};", selection.rows.element(Walk::Nested)),
            );
        }
        if selection.fed {
            let vocabulary = target.layout().shape().axes()[0];
            self.line(
                depth,
                &format!(
                    "assert!(row < {vocabulary}, \"a selection index is outside the vocabulary\");"
                ),
            );
        }
        depth
    }

    /// Writes the rows of the view `table` that `selection` names
    /// into an array named for node `index`: row `i` of the output is
    /// the table's row `selection[i]`.
    fn gather(&mut self, index: usize, table: &View, selection: usize, shape: &Shape) -> View {
        let selection = &self.selected(selection, table);
        let name = format!("value_{index}");
        let output = View::owned(name.clone(), shape.clone());
        let trailing: Vec<(usize, usize)> = looped(shape)
            .into_iter()
            .filter(|&(axis, _)| axis != 0)
            .collect();
        self.line(
            0,
            &format!("let mut {name} = [E::zero(); {}];", shape.volume()),
        );
        let rows = self.select(0, selection, table, true);
        let depth = self.open(rows, &trailing);
        self.line(
            depth,
            &format!(
                "{} = {};",
                output.element(Walk::Nested),
                table.element(Walk::Through(0, "row"))
            ),
        );
        self.close(0, depth);
        output
    }

    /// Writes the rows of `operand`, shaped `source`, scatter-added by
    /// `selection` into an array named for node `index`: row
    /// `selection[i]` of the output accumulates row `i` of the
    /// operand.
    ///
    /// Every output element owns one accumulator that starts from
    /// zero in the accumulator type and takes its rows in selection
    /// order, demoted once at the end, as the interpreter scatters.
    /// Each operand element is read once, so a deferred operand is
    /// computed in passing.
    fn scatter(
        &mut self,
        index: usize,
        operand: &Expression,
        source: &Shape,
        selection: usize,
        shape: &Shape,
    ) -> View {
        let name = format!("value_{index}");
        let totals = View::owned("totals".to_string(), shape.clone());
        let selection = &self.selected(selection, &totals);
        let trailing: Vec<(usize, usize)> = looped(source)
            .into_iter()
            .filter(|&(axis, _)| axis != 0)
            .collect();
        self.line(0, &format!("let {name} = {{"));
        self.line(
            1,
            &format!(
                "let mut totals: [E::Accumulator; {}] = \
                 std::array::from_fn(|_| E::zero().promote());",
                shape.volume()
            ),
        );
        let rows = self.select(1, selection, &totals, operand.advances(0));
        let depth = self.open(rows, &trailing);
        self.line(
            depth,
            &format!(
                "let slot = &mut totals[{}];",
                totals.position(Walk::Through(0, "row"))
            ),
        );
        self.line(
            depth,
            &format!(
                "*slot = slot.clone() + {}.promote();",
                operand.receiver(Walk::Nested)
            ),
        );
        self.close(1, depth);
        self.line(1, "totals.map(E::demote)");
        self.line(0, "};");
        View::owned(name, shape.clone())
    }

    /// Writes the windows of `operand`, shaped `source` with a
    /// `(count, size)` pair at `axis`, folded back onto an axis of the
    /// output into an array named for node `index`: the adjoint of
    /// sliding windows.
    ///
    /// The statements are the interpreter's fold, position by
    /// position: each output position sums, in window-element order
    /// from zero in the accumulator type, the window elements that
    /// were read from it. Window `w` read the position as its element
    /// `k` exactly when `w * step + k * dilation` is the position, so
    /// the loop over `k` derives the one window that can match and
    /// skips the rest.
    fn fold(
        &mut self,
        index: usize,
        operand: &Expression,
        source: &Shape,
        window: (usize, usize, usize),
        shape: &Shape,
    ) -> View {
        let (axis, step, dilation) = window;
        let (count, size) = (source.axes()[axis], source.axes()[axis + 1]);
        let name = format!("value_{index}");
        let output = View::owned(name.clone(), shape.clone());
        // The output as the loops below address it: through the
        // operand's axes, with the size axis moving nothing.
        let widened = Shape::new(
            shape.axes()[..=axis]
                .iter()
                .copied()
                .chain([size])
                .chain(shape.axes()[axis + 1..].iter().copied()),
        );
        let target = output.relaid(output.layout().broadcast_along(axis + 1, &widened));
        let (position, element) = (format!("index_{axis}"), format!("index_{}", axis + 1));
        let (outer, inner): (Vec<_>, Vec<_>) = looped(source)
            .into_iter()
            .filter(|&(position, _)| position != axis && position != axis + 1)
            .partition(|&(position, _)| position < axis);

        self.line(
            0,
            &format!("let mut {name} = [E::zero(); {}];", shape.volume()),
        );
        let folded = self.open(0, &outer);
        self.line(
            folded,
            &format!("for {position} in 0..{} {{", shape.axes()[axis]),
        );
        let depth = self.open(folded + 1, &inner);
        self.line(depth, "let mut total = E::zero().promote();");
        self.line(depth, &format!("for {element} in 0..{size} {{"));
        let reach = match dilation {
            1 => element.clone(),
            _ => format!("{element} * {dilation}"),
        };
        self.line(depth + 1, &format!("let reach = {reach};"));
        self.line(depth + 1, &format!("if reach > {position} {{"));
        self.line(depth + 2, "break;");
        self.line(depth + 1, "}");
        self.line(depth + 1, &format!("let rest = {position} - reach;"));
        if step > 1 {
            self.line(depth + 1, &format!("if rest % {step} != 0 {{"));
            self.line(depth + 2, "continue;");
            self.line(depth + 1, "}");
            self.line(depth + 1, &format!("let window = rest / {step};"));
        } else {
            self.line(depth + 1, "let window = rest;");
        }
        self.line(depth + 1, &format!("if window >= {count} {{"));
        self.line(depth + 2, "continue;");
        self.line(depth + 1, "}");
        self.line(
            depth + 1,
            &format!(
                "total = total + {}.promote();",
                operand.receiver(Walk::Through(axis, "window"))
            ),
        );
        self.line(depth, "}");
        self.line(
            depth,
            &format!("{} = E::demote(total);", target.element(Walk::Nested)),
        );
        self.close(folded + 1, depth);
        self.line(folded, "}");
        self.close(0, folded);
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
/// passing, because it reads each of the operand's elements at most
/// once: an elementwise operation embeds it in its own loop, a sum
/// folds it term by term, a pad stores it element by element, and a
/// scatter or a fold adds each element into one accumulator.
fn fuses(opcode: &Opcode) -> bool {
    elementwise(opcode)
        || matches!(
            opcode,
            Opcode::Sum
                | Opcode::SumAlong { .. }
                | Opcode::Pad { .. }
                | Opcode::Scatter
                | Opcode::Fold { .. }
        )
}

/// The words Rust reserves in some edition, strict and reserved
/// alike. None of them can name a function or an argument.
const KEYWORDS: &[&str] = &[
    "Self", "abstract", "as", "async", "await", "become", "box", "break", "const", "continue",
    "crate", "do", "dyn", "else", "enum", "extern", "false", "final", "fn", "for", "gen", "if",
    "impl", "in", "let", "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub",
    "ref", "return", "self", "static", "struct", "super", "trait", "true", "try", "type", "typeof",
    "unsafe", "unsized", "use", "virtual", "where", "while", "yield",
];

/// Returns whether `name` is spelled as a Rust identifier: an ASCII
/// letter or underscore, then ASCII letters, digits, and underscores.
fn is_identifier(name: &str) -> bool {
    let mut characters = name.chars();
    let leads = characters
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_');
    leads && characters.all(|character| character.is_ascii_alphanumeric() || character == '_')
}

/// Returns whether `name` can name a Rust function or argument: an
/// identifier that is neither a keyword nor the lone underscore,
/// which binds nothing.
fn is_name(name: &str) -> bool {
    is_identifier(name) && name != "_" && !KEYWORDS.contains(&name)
}

/// Returns whether `name` has the form `input_N`, which the emitter
/// keeps for the arguments it names itself.
fn is_generated_argument(name: &str) -> bool {
    name.strip_prefix("input_").is_some_and(|number| {
        !number.is_empty() && number.bytes().all(|digit| digit.is_ascii_digit())
    })
}

/// Returns whether `name` can name an argument of an emitted
/// function: a name in lower snake case that the emitter does not
/// keep for itself.
///
/// An uppercase name could match a constant, a unit struct, or an
/// enum variant in scope where the function is included, and Rust
/// would then read it as a pattern, not as a binding.
fn is_argument_name(name: &str) -> bool {
    is_name(name)
        && !name.bytes().any(|byte| byte.is_ascii_uppercase())
        && name != "sources"
        && !is_generated_argument(name)
}

impl<E: Element> Plan<E> {
    /// Returns, per plan index, the name the caller gave the argument
    /// of that input, and the plan indices of the named inputs in the
    /// order the caller listed them.
    ///
    /// # Panics
    /// Panics as [`Plan::emit_rust`] documents for its `arguments`.
    fn argument_names<'argument>(
        &self,
        arguments: impl IntoIterator<Item = (Symbol, &'argument str)>,
    ) -> (Vec<Option<&'argument str>>, Vec<usize>) {
        let mut names = vec![None; self.len()];
        let mut declared = Vec::new();
        for (symbol, name) in arguments {
            let node = self.node(symbol);
            let index = symbol.id.index();
            assert!(
                self.wanted()[index] && *node.opcode() == Opcode::Input,
                "`{name}` names node {index}, which is not an input this plan schedules"
            );
            assert!(
                is_argument_name(name),
                "`{name}` cannot name an argument of an emitted function"
            );
            assert!(
                names[index].is_none(),
                "the input at node {index} is named twice"
            );
            assert!(!names.contains(&Some(name)), "`{name}` names two arguments");
            names[index] = Some(name);
            declared.push(index);
        }
        (names, declared)
    }

    /// Writes this plan as one Rust function named `name`: the
    /// schedule as straight-line code, for the compiler already
    /// building the caller's crate.
    ///
    /// The function takes the plan's packed [`Sources`](crate::Sources)
    /// and one fixed-size array per scheduled input, in the order
    /// `arguments` declares — of elements, or of row indices for an
    /// input that lookups read as a selection — and returns the
    /// declared results ([`Plan::results`]: the entry's roots, then
    /// its observes) as fixed-size arrays in row-major order — one
    /// array, or a tuple when the entry declared several. It is
    /// generic over the element, so the text depends on the plan's
    /// structure, its numerics posture, and that declared order alone,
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
    ///   are the interpreter's formula, spelled per lane, and a fold
    ///   of sliding windows is the interpreter's, position by
    ///   position.
    /// - A lookup reads its selection as row indices and never as a
    ///   one-hot matrix: a gather copies the selected rows, and a
    ///   scatter adds rows into one accumulator per output element in
    ///   selection order.
    ///
    /// Nothing reorders a sum, so what the function computes follows
    /// from the plan's numerics posture alone, and only its maps can
    /// tell the readings apart. From an
    /// [`Exact`](crate::Numerics::Exact) plan every map is the
    /// element's exact method and the function computes the bits of
    /// [`Network::forward`](crate::Network::forward). From a
    /// [`Portable`](crate::Numerics::Portable) plan every map is the
    /// element's [`fast`](crate::Elementary::fast) reading: `exp`
    /// and `tanh` vectorize inside the function's own loops, within
    /// two units in the last place of the exact result, and the
    /// function computes the bits of that plan's own runs, in every
    /// build. A function with no `exp` or `tanh` still computes the
    /// interpreter's bits.
    ///
    /// Emitted code offers no work to the backend chain under any
    /// posture, so there are two readings and not three: a
    /// [`Fast`](crate::Numerics::Fast) plan writes the same function
    /// as a `Portable` one. An emitted function never depends on the
    /// compiled features or the machine.
    ///
    /// The function states the plan's [`Fingerprint`](crate::Fingerprint)
    /// and reads its sources through [`Sources::of`](crate::Sources::of),
    /// so sources packed from a plan of another structure are refused
    /// rather than misread. Its first line also names the posture it
    /// computes under, `Exact` or `Portable`: the fingerprint is
    /// structural, so the two together say what the function
    /// computes. The output is the item alone, with paths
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
    /// # Parameters
    /// - `name`: The name of the function.
    /// - `arguments`: The function's arguments after `sources`, by
    ///   name and in order: each pair gives a scheduled input and the
    ///   name its argument takes in the signature, in lower snake
    ///   case, and the signature lists them in the order of this
    ///   list. An input left out is called `input_N`, after its node
    ///   number, and follows the named ones in schedule order. The
    ///   order is declared because a call is positional: two
    ///   arguments of one shape that trade places still compile, so
    ///   naming every input is what makes a signature the caller's
    ///   and not the tape's. The list changes the signature alone:
    ///   the function binds each name to `input_N` on its first
    ///   lines, so the body is the same text whatever the arguments
    ///   are called and however they are ordered.
    ///
    /// # Errors
    /// Every operation lowers, and two shapes of lookup do not:
    /// [`EmitError::SelectionSource`] when a `Gather` or `Scatter`
    /// takes its selection from a node that is neither a scheduled
    /// input nor a leaf, and [`EmitError::SelectionElements`] when an
    /// input is read both as a selection and for its elements.
    ///
    /// # Panics
    /// Panics if `name` is not an ASCII Rust identifier, is a keyword,
    /// or is `_`. Panics if a symbol in `arguments` belongs to another
    /// network or does not name an input this plan schedules; if a
    /// name there is not an ASCII Rust identifier in lower case, is a
    /// keyword, is `_` or `sources`, or has the form `input_N`; or if
    /// an input or a name appears twice.
    pub fn emit_rust<'argument>(
        &self,
        name: &str,
        arguments: impl IntoIterator<Item = (Symbol, &'argument str)>,
    ) -> Result<String, EmitError> {
        assert!(is_name(name), "`{name}` cannot name a Rust function");
        let (names, declared) = self.argument_names(arguments);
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
            selections: vec![None; self.len()],
            reads_indices: false,
            // Emitted code offers no work to the backend chain, so a
            // `Fast` plan has nothing beyond the portable reading to
            // write.
            reading: match self.numerics() {
                Numerics::Exact => Reading::Exact,
                Numerics::Portable | Numerics::Fast => Reading::Fast,
            },
            deferrable,
            arguments: Vec::new(),
            body: String::new(),
            after_statement: false,
        };
        let readings = self.readings();
        let mut spans = self.source_spans().into_iter();
        let mut selection_spans = self.selection_spans().into_iter();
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
            let expression = match node.opcode() {
                // An input that lookups read is an argument of row
                // indices, one per row of the selection, and never the
                // one-hot matrix. Reading the same input for its
                // elements as well would take a second argument that
                // the caller has to keep in step with the first.
                Opcode::Input if readings.indices(index) => {
                    if readings.elements(index) {
                        return Err(EmitError::SelectionElements { node: index });
                    }
                    let count = shape.axes()[0];
                    let argument = emitter.argument(
                        index,
                        names[index],
                        &format!("&[usize; {count}]"),
                        &format!("the row indices of a selection shaped `{shape}`."),
                    );
                    emitter.selections[index] = Some(Selection {
                        rows: View::borrowed(argument, Layout::contiguous(Shape::new([count]))),
                        fed: true,
                        binding: None,
                    });
                    continue;
                }
                Opcode::Input => {
                    let argument = emitter.argument(
                        index,
                        names[index],
                        &format!("&[E; {volume}]"),
                        &format!("shaped `{shape}`."),
                    );
                    Expression::Read(View::borrowed(argument, Layout::contiguous(shape.clone())))
                }
                Opcode::Parameter | Opcode::Leaf => {
                    // A leaf that lookups read contributes its row
                    // indices to the index block, and elements only
                    // if something else computes with it. The first
                    // lookup to read a row through it binds its span.
                    if *node.opcode() == Opcode::Leaf && readings.indices(index) {
                        let span = selection_spans
                            .next()
                            .expect("every selection leaf has a span");
                        debug_assert_eq!(span.node, index);
                        let selection = format!("selection_{index}");
                        let binding = format!(
                            "let {selection} = &indices[{}..{}];",
                            span.start,
                            span.start + span.len
                        );
                        emitter.selections[index] = Some(Selection {
                            rows: View::borrowed(
                                selection,
                                Layout::contiguous(Shape::new([span.len])),
                            ),
                            fed: false,
                            binding: Some(binding),
                        });
                        if !readings.elements(index) {
                            continue;
                        }
                    }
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
                Opcode::Map { operation } => {
                    unary(&emitter, Unary::Map(*operation, emitter.reading))
                }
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
                Opcode::Fold {
                    axis,
                    step,
                    dilation,
                    ..
                } => {
                    let operand_index = node.operands()[0].id.index();
                    let source = self.shapes()[operand_index].clone();
                    let operand = emitter.operand(&node, 0).clone();
                    let window = (*axis, *step, *dilation);
                    Expression::Read(emitter.fold(index, &operand, &source, window, shape))
                }
                // A lookup reads its selection as row indices, which
                // only a scheduled input or leaf can supply.
                Opcode::Gather => {
                    let table = emitter.operand_view(&node, 0).clone();
                    let selection = node.operands()[1].id.index();
                    if emitter.selections[selection].is_none() {
                        return Err(EmitError::SelectionSource {
                            node: index,
                            selection,
                        });
                    }
                    Expression::Read(emitter.gather(index, &table, selection, shape))
                }
                Opcode::Scatter => {
                    let operand_index = node.operands()[0].id.index();
                    let source = self.shapes()[operand_index].clone();
                    let operand = emitter.operand(&node, 0).clone();
                    let selection = node.operands()[1].id.index();
                    if emitter.selections[selection].is_none() {
                        return Err(EmitError::SelectionSource {
                            node: index,
                            selection,
                        });
                    }
                    Expression::Read(emitter.scatter(index, &operand, &source, selection, shape))
                }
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
            "/// Computes the plan `{fingerprint}` under `Numerics::{}`, as written by \
             `Plan::emit_rust`.",
            emitter.reading.posture(),
        ));
        put("///");
        put("/// Emit it again instead of editing it.");
        put("///");
        put("/// # Parameters");
        put("/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.");
        let signature = emitter.signature(&declared);
        for argument in &signature {
            put(&format!("/// - {}", argument.note));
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
        for argument in &signature {
            put(&format!("    {},", argument.declaration));
        }
        put(&format!(") -> {} {{", grouped(&return_types)));
        // Named arguments are bound before anything else is, so no
        // later statement can shadow one first.
        for binding in signature
            .iter()
            .filter_map(|argument| argument.binding.as_ref())
        {
            put(&format!("    {binding}"));
        }
        let bits = format!("{fingerprint}");
        let stamp = format!(
            "sources.of(topos::Fingerprint::new(0x{}_{}_{}_{}));",
            &bits[0..4],
            &bits[4..8],
            &bits[8..12],
            &bits[12..16]
        );
        if emitter.reads_indices {
            put(&format!(
                "    let indices = sources.indices(topos::Fingerprint::new(0x{}_{}_{}_{}));",
                &bits[0..4],
                &bits[4..8],
                &bits[8..12],
                &bits[12..16]
            ));
        }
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
