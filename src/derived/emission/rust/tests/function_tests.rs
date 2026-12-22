use crate::{Element, EmitError, Network, Numerics, Plan, Symbol, Tape, Tensor};

/// Returns how many lines of `text` contain `fragment`.
fn lines_containing(text: &str, fragment: &str) -> usize {
    text.lines().filter(|line| line.contains(fragment)).count()
}

/// Returns how many loops `text` opens.
fn loops(text: &str) -> usize {
    text.lines()
        .filter(|line| line.trim_start().starts_with("for "))
        .count()
}

/// Returns the emitted text of `plan` under the name `forward`, after
/// checking that it declares no needless `mut`.
fn emitted<E: Element>(plan: &Plan<E>) -> String {
    let text = plan.emit_rust("forward").expect("the plan emits");
    assert_every_mutable_binding_is_written(&text);
    text
}

/// Asserts that every `let mut` binding of `text` is written again
/// further down: assigned, stored through by index, or lent mutably.
fn assert_every_mutable_binding_is_written(text: &str) {
    let lines: Vec<&str> = text.lines().collect();
    for (number, line) in lines.iter().enumerate() {
        let Some(rest) = line.trim_start().strip_prefix("let mut ") else {
            continue;
        };
        let name: String = rest
            .chars()
            .take_while(|&character| character.is_ascii_alphanumeric() || character == '_')
            .collect();
        let assigned = format!("{name} = ");
        let stored = format!("{name}[");
        let lent = [format!("&mut {name},"), format!("&mut {name}[")];
        let written = lines[number + 1..].iter().any(|later| {
            let later = later.trim_start();
            later.starts_with(&assigned)
                || later.starts_with(&stored)
                || lent.iter().any(|loan| later.contains(loan.as_str()))
        });
        assert!(
            written,
            "`let mut {name}` is never written again in:\n{text}"
        );
    }
}

/// Returns the digits of the fingerprint `text` states, without the
/// underscores that group them.
fn stamped_bits(text: &str) -> u64 {
    let marker = "topos::Fingerprint::new(0x";
    let start = text.find(marker).expect("the text states a fingerprint") + marker.len();
    let end = start + text[start..].find(')').expect("the stamp closes");
    let digits: String = text[start..end]
        .chars()
        .filter(|&character| character != '_')
        .collect();
    u64::from_str_radix(&digits, 16).expect("the stamp is hexadecimal")
}

/// Records `tanh(x matmul w + broadcast b) * leaf` over `E`, a plan
/// using every lowered kind of node, and returns its root.
fn layered<E: Element>(tape: &Tape<E>) -> Symbol {
    let input = tape.input(Tensor::new([2, 3], vec![E::zero(); 6]));
    let weights = tape.parameter(Tensor::new([3, 4], vec![E::zero(); 12]));
    let bias = tape.parameter(Tensor::new([4], vec![E::zero(); 4]));
    let scale = tape.leaf(Tensor::new([2, 4], vec![E::zero(); 8]));
    let hidden = input.matmul(weights);
    let activated = (hidden + bias.broadcast_along_like(0, hidden)).tanh();
    (activated * scale).symbol()
}

#[test]
fn the_signature_takes_the_sources_then_each_input_in_schedule_order() {
    let tape: Tape<f64> = Tape::new();
    let first = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let weights = tape.parameter(Tensor::new([3, 2], [0.0; 6]));
    let second = tape.input(Tensor::new([2, 2], [0.0; 4]));
    let root = (first.matmul(weights) + second).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains(
        "pub fn forward<E: topos::Element + Copy>(\n    \
         sources: &topos::Sources<E>,\n    \
         input_0: &[E; 6],\n    \
         input_2: &[E; 4],\n\
         ) -> [E; 4] {\n"
    ));
}

#[test]
fn several_results_return_a_tuple_in_declared_order() {
    let tape: Tape<f64> = Tape::new();
    let input = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let doubled = input + input;
    let root = (doubled.narrow(1, 0, 2) * doubled.narrow(1, 1, 2)).symbol();
    let doubled = doubled.symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).observe([doubled]).lower());
    assert!(text.contains(") -> ([E; 4], [E; 6]) {\n"));
    assert!(text.ends_with("    (value_4, value_1)\n}\n"));
}

#[test]
fn an_entry_without_results_returns_the_unit() {
    let tape: Tape<f64> = Tape::new();
    let input = tape.input(Tensor::new([2], [0.0; 2]));
    let _ = input + input;
    let network = tape.into_network();
    let plan = network.entry(std::iter::empty::<Symbol>()).lower();
    let text = emitted(&plan);
    assert!(text.contains(") -> () {\n"));
    assert!(text.ends_with("\n    ()\n}\n"));
    assert!(text.contains("/// Nothing: the plan declares no results."));
}

#[test]
fn the_text_states_the_plan_fingerprint() {
    let tape: Tape<f64> = Tape::new();
    let root = layered(&tape);
    let network = tape.into_network();
    let plan = network.entry([root]).lower();
    let text = emitted(&plan);
    assert_eq!(stamped_bits(&text), plan.fingerprint().bits());
    assert!(text.contains("    let sources = sources.of(topos::Fingerprint::new(0x"));
}

#[test]
fn a_plan_with_only_inputs_discards_the_checked_sources() {
    let tape: Tape<f64> = Tape::new();
    let input = tape.input(Tensor::new([2], [0.0; 2]));
    let root = (input * input).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower();
    let text = emitted(&plan);
    assert_eq!(stamped_bits(&text), plan.fingerprint().bits());
    assert!(text.contains("    let _ = sources.of(topos::Fingerprint::new(0x"));
    assert!(!text.contains("let sources ="));
}

#[test]
fn the_function_carries_the_formatting_attributes() {
    let tape: Tape<f64> = Tape::new();
    let root = layered(&tape);
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains("#[rustfmt::skip]\n"));
    assert!(text.contains("#[allow(clippy::all)]\n"));
}

#[test]
fn every_scheduled_node_is_listed_and_no_other() {
    let tape: Tape<f64> = Tape::new();
    let root = layered(&tape);
    let input = tape.input(Tensor::new([2], [0.0; 2]));
    let unreached = (input * input).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower();
    let text = emitted(&plan);
    let mut listed = 0;
    for node in plan.nodes() {
        assert!(text.contains(&format!("    // {}\n", node.spec_line())));
        listed += 1;
    }
    assert_eq!(lines_containing(&text, "    //   "), listed);
    assert!(!text.contains(&plan.node(unreached).spec_line()));
}

#[test]
fn a_chain_of_single_readers_writes_one_loop() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let y = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let z = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let root = ((x + y) * z).tanh().symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert_eq!(loops(&text), 1);
    assert_eq!(lines_containing(&text, "let mut value_"), 1);
    assert!(text.contains(
        "        value_5[index] = ((input_0[index] + input_1[index]) * input_2[index]).tanh();\n"
    ));
    assert!(!text.contains("value_3"));
    assert!(!text.contains("value_4"));
}

#[test]
fn a_value_read_twice_is_materialized() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let y = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let sum = x + y;
    let root = (sum * sum).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert_eq!(loops(&text), 2);
    assert_eq!(lines_containing(&text, "let mut value_"), 2);
    assert!(text.contains("value_3[index] = value_2[index] * value_2[index];"));
}

#[test]
fn an_observed_intermediate_is_materialized() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let y = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let sum = x + y;
    let root = sum.tanh().symbol();
    let sum = sum.symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).observe([sum]).lower());
    assert_eq!(loops(&text), 2);
    assert!(text.contains("value_3[index] = value_2[index].tanh();"));
    assert!(text.ends_with("    (value_3, value_2)\n}\n"));
}

#[test]
fn layout_operations_write_no_statements() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let bias = tape.input(Tensor::new([2], [0.0; 2]));
    // Node 2 is shaped `[3, 2]` with strides `[1, 3]`, node 3 its rows
    // from 1 at offset 1, and node 4 the bias repeated down the rows.
    let window = x.permute([1, 0]).narrow(0, 1, 2);
    let root = (window + bias.broadcast_along_like(0, window)).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert_eq!(loops(&text), 2);
    assert_eq!(lines_containing(&text, "let "), 2);
    assert!(text.contains(
        "    for index_0 in 0..2 {\n        \
         for index_1 in 0..2 {\n            \
         value_5[index_0 * 2 + index_1] = input_0[1 + index_0 + index_1 * 3] + input_1[index_1];\n"
    ));
}

#[test]
fn a_constant_leaf_reads_its_one_element_in_a_flat_loop() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let constant = tape.leaf(Tensor::filled([2, 3], 0.5));
    let root = (x + constant).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains("    let leaf_1 = &sources[0..1];\n"));
    assert!(text.contains(
        "    for index in 0..6 {\n        value_2[index] = input_0[index] + leaf_1[0];\n"
    ));
}

#[test]
fn a_bias_broadcast_across_rows_reads_in_a_nested_loop() {
    let tape: Tape<f64> = Tape::new();
    let root = layered(&tape);
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains("    for index_0 in 0..2 {\n        for index_1 in 0..4 {\n"));
    assert!(text.contains("parameter_2[index_1]"));
    assert!(!text.contains("for index in"));
}

#[test]
fn a_contiguous_product_passes_row_major_strides() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let weights = tape.parameter(Tensor::new([3, 5], [0.0; 15]));
    let root = x.matmul(weights).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains(
        "    let mut value_2 = [E::zero(); 10];\n    \
         topos::reference::multiply_into(\n        \
         &topos::GemmTask::new(\n            \
         input_0, [3, 1],\n            \
         parameter_1, [5, 1],\n            \
         2, 3, 5,\n        \
         ),\n        \
         &mut value_2,\n    \
         );\n"
    ));
}

#[test]
fn a_transposed_left_operand_passes_swapped_strides() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([3, 2], [0.0; 6]));
    let weights = tape.parameter(Tensor::new([3, 5], [0.0; 15]));
    let root = x.transpose().matmul(weights).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains("            input_0, [1, 2],\n"));
    assert!(text.contains("            parameter_1, [5, 1],\n"));
    assert!(text.contains("            2, 3, 5,\n"));
}

#[test]
fn a_transposed_right_operand_passes_swapped_strides() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let weights = tape.parameter(Tensor::new([5, 3], [0.0; 15]));
    let root = x.matmul(weights.transpose()).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains("            input_0, [3, 1],\n"));
    assert!(text.contains("            parameter_1, [1, 3],\n"));
    assert!(text.contains("            2, 3, 5,\n"));
}

#[test]
fn a_narrowed_operand_passes_a_slice_from_its_offset() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([4, 3], [0.0; 12]));
    let weights = tape.parameter(Tensor::new([3, 2], [0.0; 6]));
    let doubled = x + x;
    let root = doubled.narrow(0, 2, 2).matmul(weights).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains("            &value_2[6..], [3, 1],\n"));
    assert!(text.contains("            parameter_1, [2, 1],\n"));
    assert!(text.contains("            2, 3, 2,\n"));
}

#[test]
fn a_view_returned_as_a_result_is_copied_out() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let root = x.transpose().symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains("    // Result 1 is a view: its elements are copied out.\n"));
    assert!(text.contains("value_1[index_0 * 2 + index_1] = input_0[index_0 + index_1 * 3];"));
    assert!(text.ends_with("    value_1\n}\n"));
}

#[test]
fn a_narrowed_prefix_returned_as_a_result_is_copied() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([4, 3], [0.0; 12]));
    let root = (x + x).narrow(0, 0, 2).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([root]).lower());
    assert!(text.contains(") -> [E; 6] {\n"));
    assert!(text.contains("    // Result 2 is a view: its elements are copied out.\n"));
    assert!(text.contains("    let mut value_2 = [E::zero(); 6];\n"));
    assert!(text.contains("value_2[index] = value_1[index];"));
    assert!(text.ends_with("    value_2\n}\n"));
}

/// Returns the error emitting the plan of `root` reports.
fn unsupported(network: &Network<f64>, root: Symbol) -> EmitError {
    network
        .entry([root])
        .lower()
        .emit_rust("forward")
        .expect_err("the plan does not lower")
}

#[test]
fn a_scheduled_fold_is_unsupported() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 5], [0.0; 10]));
    let root = x.unfold(1, 3, 1, 1).fold(1, 3, 1, 1, 5).symbol();
    let network = tape.into_network();
    let error = unsupported(&network, root);
    assert_eq!(
        error,
        EmitError::Unsupported {
            node: 2,
            operation: "Fold",
        }
    );
    assert_eq!(
        error.to_string(),
        "node 2 records Fold, which this emission does not lower yet"
    );
}

#[test]
fn a_scheduled_gather_is_unsupported() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    assert_eq!(
        unsupported(&network, root),
        EmitError::Unsupported {
            node: 2,
            operation: "Gather",
        }
    );
}

#[test]
fn a_scheduled_scatter_is_unsupported() {
    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = rows.scatter(selection).symbol();
    let network = tape.into_network();
    assert_eq!(
        unsupported(&network, root),
        EmitError::Unsupported {
            node: 2,
            operation: "Scatter",
        }
    );
}

#[test]
fn the_text_does_not_depend_on_the_element_type() {
    let single: Tape<f32> = Tape::new();
    let single_root = layered(&single);
    let single = single.into_network();
    let double: Tape<f64> = Tape::new();
    let double_root = layered(&double);
    let double = double.into_network();
    assert_eq!(
        emitted(&single.entry([single_root]).lower()),
        emitted(&double.entry([double_root]).lower())
    );
}

#[test]
fn the_text_does_not_depend_on_backward_or_numerics() {
    let tape: Tape<f64> = Tape::new();
    let root = layered(&tape);
    let network = tape.into_network();
    let plain = emitted(&network.entry([root]).lower());
    let backward = emitted(&network.entry([root]).backward().lower());
    let exact = emitted(&network.entry([root]).numerics(Numerics::Exact).lower());
    let fast = emitted(&network.entry([root]).numerics(Numerics::Fast).lower());
    assert_eq!(plain, backward);
    assert_eq!(plain, exact);
    assert_eq!(plain, fast);
}

/// Returns a small plan to emit under unusable names.
fn small_plan() -> Plan<f64> {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2], [0.0; 2]));
    let root = (x * x).symbol();
    tape.into_network().entry([root]).lower()
}

#[test]
#[should_panic(expected = "`9lives` cannot name a Rust function")]
fn a_name_starting_with_a_digit_is_refused() {
    let _ = small_plan().emit_rust("9lives");
}

#[test]
#[should_panic(expected = "`has space` cannot name a Rust function")]
fn a_name_with_a_space_is_refused() {
    let _ = small_plan().emit_rust("has space");
}

#[test]
#[should_panic(expected = "`` cannot name a Rust function")]
fn an_empty_name_is_refused() {
    let _ = small_plan().emit_rust("");
}

/// Returns the emitted text of the plan of `root` alone.
fn emitted_root(network: &Network<f64>, root: Symbol) -> String {
    emitted(&network.entry([root]).lower())
}

#[test]
fn a_sum_of_a_flat_operand_is_one_block() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let root = x.sum().symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains(
        "    let value_1 = {\n        \
         let mut total = input_0[0].promote();\n        \
         for index in 1..6 {\n            \
         total = total + input_0[index].promote();\n        \
         }\n        \
         [E::demote(total)]\n    \
         };\n"
    ));
    assert!(text.ends_with("    value_1\n}\n"));
}

#[test]
fn a_sum_of_one_element_needs_no_loop() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([1, 1], [0.0]));
    let root = x.sum().symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains("        let total = input_0[0].promote();\n"));
    assert!(!text.contains("let mut"));
    assert_eq!(loops(&text), 0);
}

#[test]
fn a_sum_of_elementwise_arithmetic_is_one_loop() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let y = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let root = (x * y).sum().symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert_eq!(loops(&text), 1);
    assert!(!text.contains("value_2"));
    assert!(text.contains("let mut total = (input_0[0] * input_1[0]).promote();"));
    assert!(text.contains("total = total + (input_0[index] * input_1[index]).promote();"));
}

#[test]
fn a_sum_of_a_strided_value_copies_it_once_for_every_reader() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let permuted = x.permute([1, 0]);
    let total = permuted.sum().symbol();
    let later = permuted.tanh().symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([total]).observe([later]).lower());
    assert_eq!(lines_containing(&text, "let mut value_1 "), 1);
    assert!(text.contains("value_1[index_0 * 2 + index_1] = input_0[index_0 + index_1 * 3];"));
    assert!(text.contains("let mut total = value_1[0].promote();"));
    assert!(text.contains("total = total + value_1[index].promote();"));
    assert!(text.contains("value_3[index] = value_1[index].tanh();"));
    // The copy (two loops), the sum, and the tangent.
    assert_eq!(loops(&text), 4);
    assert!(text.ends_with("    (value_2, value_3)\n}\n"));
}

/// Returns the text of `x.sum_along(axis)` over an input shaped `axes`.
fn summed_along<const RANK: usize>(axes: [usize; RANK], axis: usize) -> String {
    let tape: Tape<f64> = Tape::new();
    let volume = axes.iter().product();
    let x = tape.input(Tensor::new(axes, vec![0.0; volume]));
    let root = x.sum_along(axis).symbol();
    let network = tape.into_network();
    emitted_root(&network, root)
}

#[test]
fn a_sum_along_the_first_axis_keeps_the_others_as_outer_loops() {
    // The input `[2, 3, 4]` strides `[12, 4, 1]`; the output `[3, 4]`
    // strides `[4, 1]`.
    let text = summed_along([2, 3, 4], 0);
    assert!(text.contains(
        "    let mut value_1 = [E::zero(); 12];\n    \
         for index_1 in 0..3 {\n        \
         for index_2 in 0..4 {\n            \
         let mut total = input_0[index_1 * 4 + index_2].promote();\n            \
         for index_0 in 1..2 {\n                \
         total = total + input_0[index_0 * 12 + index_1 * 4 + index_2].promote();\n            \
         }\n            \
         value_1[index_1 * 4 + index_2] = E::demote(total);\n        \
         }\n    \
         }\n"
    ));
}

#[test]
fn a_sum_along_a_middle_axis_reduces_innermost() {
    let text = summed_along([2, 3, 4], 1);
    assert!(text.contains("let mut total = input_0[index_0 * 12 + index_2].promote();"));
    assert!(text.contains("            for index_1 in 1..3 {\n"));
    assert!(
        text.contains("total = total + input_0[index_0 * 12 + index_1 * 4 + index_2].promote();")
    );
    assert!(text.contains("value_1[index_0 * 4 + index_2] = E::demote(total);"));
}

#[test]
fn a_sum_along_the_last_axis_reduces_innermost() {
    let text = summed_along([2, 3, 4], 2);
    assert!(text.contains("let mut total = input_0[index_0 * 12 + index_1 * 4].promote();"));
    assert!(text.contains("            for index_2 in 1..4 {\n"));
    assert!(
        text.contains("total = total + input_0[index_0 * 12 + index_1 * 4 + index_2].promote();")
    );
    assert!(text.contains("value_1[index_0 * 3 + index_1] = E::demote(total);"));
}

#[test]
fn a_sum_along_an_axis_of_extent_one_needs_no_accumulating_loop() {
    let text = summed_along([2, 1, 3], 1);
    assert!(text.contains("let total = input_0[index_0 * 3 + index_2].promote();"));
    assert!(!text.contains("let mut total"));
    assert!(!text.contains("for index_1"));
    assert!(text.contains("value_1[index_0 * 3 + index_2] = E::demote(total);"));
}

#[test]
fn a_sum_along_of_elementwise_arithmetic_needs_no_intermediate() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let root = (x * x).sum_along(1).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(!text.contains("value_1"));
    assert_eq!(lines_containing(&text, "let mut value_"), 1);
    assert!(text.contains(
        "total = total + (input_0[index_0 * 3 + index_1] * input_0[index_0 * 3 + index_1]).promote();"
    ));
}

#[test]
fn a_pad_writes_its_operand_into_a_window_of_zeros() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let root = (x + x).pad(1, 1, 5).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert_eq!(lines_containing(&text, "let mut value_"), 1);
    assert!(!text.contains("value_1"));
    assert!(text.contains(
        "    let mut value_2 = [E::zero(); 10];\n    \
         for index_0 in 0..2 {\n        \
         for index_1 in 0..3 {\n            \
         value_2[1 + index_0 * 5 + index_1] = \
         input_0[index_0 * 3 + index_1] + input_0[index_0 * 3 + index_1];\n"
    ));
    assert_eq!(loops(&text), 2);
}

#[test]
fn sliding_windows_write_no_statement() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 5], [0.0; 10]));
    // The windows are shaped `[2, 3, 3]` with strides `[5, 1, 1]`.
    let root = x.unfold(1, 3, 1, 1).tanh().symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert_eq!(lines_containing(&text, "let "), 2);
    assert_eq!(loops(&text), 3);
    assert!(text.contains(
        "value_2[index_0 * 9 + index_1 * 3 + index_2] = input_0[index_0 * 5 + index_1 + index_2].tanh();"
    ));
}

/// Returns the text of `x matmul w` for inputs shaped `left` and
/// parameters shaped `right`.
fn batched<const RANK: usize>(left: [usize; RANK], right: [usize; RANK]) -> String {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new(left, vec![0.0; left.iter().product()]));
    let weights = tape.parameter(Tensor::new(right, vec![0.0; right.iter().product()]));
    let root = x.matmul(weights).symbol();
    let network = tape.into_network();
    emitted_root(&network, root)
}

#[test]
fn a_rank_three_product_calls_the_kernel_once_per_batch_position() {
    let text = batched([2, 3, 4], [2, 4, 5]);
    assert!(text.contains(
        "    let mut value_2 = [E::zero(); 30];\n    \
         for index_0 in 0..2 {\n        \
         topos::reference::multiply_into(\n            \
         &topos::GemmTask::new(\n                \
         &input_0[index_0 * 12..], [4, 1],\n                \
         &parameter_1[index_0 * 20..], [5, 1],\n                \
         3, 4, 5,\n            \
         ),\n            \
         &mut value_2[index_0 * 15..][..15],\n        \
         );\n    \
         }\n"
    ));
}

#[test]
fn a_rank_four_product_nests_a_loop_per_batch_axis() {
    let text = batched([2, 3, 2, 2], [2, 3, 2, 2]);
    assert!(text.contains("    for index_0 in 0..2 {\n        for index_1 in 0..3 {\n"));
    assert!(text.contains("&input_0[index_0 * 12 + index_1 * 4..], [2, 1],"));
    assert!(text.contains("&parameter_1[index_0 * 12 + index_1 * 4..], [2, 1],"));
    assert!(text.contains("&mut value_2[index_0 * 12 + index_1 * 4..][..4],"));
    assert_eq!(
        lines_containing(&text, "topos::reference::multiply_into("),
        1
    );
}

#[test]
fn a_batch_axis_of_extent_one_opens_no_loop() {
    let text = batched([2, 1, 3, 4], [2, 1, 4, 5]);
    assert_eq!(loops(&text), 1);
    assert!(!text.contains("index_1"));
    assert!(text.contains("&input_0[index_0 * 12..], [4, 1],"));
    assert!(text.contains("&parameter_1[index_0 * 20..], [5, 1],"));
    assert!(text.contains("&mut value_2[index_0 * 15..][..15],"));

    let single = batched([1, 3, 4], [1, 4, 5]);
    assert_eq!(loops(&single), 0);
    assert!(single.contains("            input_0, [4, 1],\n"));
    assert!(single.contains("            parameter_1, [5, 1],\n"));
}

/// Returns the text of the fused log-sum-exp (`normalized` false) or
/// log-softmax (`normalized` true) of an input shaped `axes` along `axis`.
fn log_sum_exp<const RANK: usize>(axes: [usize; RANK], axis: usize, normalized: bool) -> String {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new(axes, vec![0.0; axes.iter().product()]));
    let root = if normalized {
        x.log_softmax(axis)
    } else {
        x.logsumexp(axis)
    };
    let root = root.symbol();
    let network = tape.into_network();
    emitted_root(&network, root)
}

#[test]
fn a_log_softmax_folds_the_peak_the_total_then_normalizes_each_element() {
    let text = log_sum_exp([2, 3], 1, true);
    assert!(text.contains(
        "    let mut value_1 = [E::zero(); 6];\n    \
         for index_0 in 0..2 {\n        \
         let mut peak = input_0[index_0 * 3];\n        \
         for index_1 in 1..3 {\n            \
         peak = peak.maximum(&input_0[index_0 * 3 + index_1]);\n        \
         }\n        \
         let mut total = (input_0[index_0 * 3] - peak).exp().promote();\n        \
         for index_1 in 1..3 {\n            \
         total = total + (input_0[index_0 * 3 + index_1] - peak).exp().promote();\n        \
         }\n        \
         let normalizer = E::demote(total).ln();\n        \
         for index_1 in 0..3 {\n            \
         value_1[index_0 * 3 + index_1] = (input_0[index_0 * 3 + index_1] - peak) - normalizer;\n        \
         }\n    \
         }\n"
    ));
}

#[test]
fn a_log_sum_exp_adds_the_peak_back_per_lane() {
    let text = log_sum_exp([2, 3], 1, false);
    assert!(text.contains("    let mut value_1 = [E::zero(); 2];\n"));
    assert!(text.contains("        let mut peak = input_0[index_0 * 3];\n"));
    assert!(text.contains("        value_1[index_0] = peak + E::demote(total).ln();\n"));
    assert!(!text.contains("normalizer"));
    assert_eq!(loops(&text), 3);
}

#[test]
fn a_log_sum_exp_along_the_first_axis_seeds_each_column() {
    let text = log_sum_exp([3, 2], 0, false);
    assert!(text.contains("    for index_1 in 0..2 {\n        let mut peak = input_0[index_1];\n"));
    assert!(text.contains("peak = peak.maximum(&input_0[index_0 * 2 + index_1]);"));
    assert!(text.contains("value_1[index_1] = peak + E::demote(total).ln();"));
}

#[test]
fn a_fused_reduction_over_an_axis_of_extent_one_has_no_loop_over_it() {
    let normalized = log_sum_exp([2, 1], 1, true);
    assert!(normalized.contains("        let peak = input_0[index_0];\n"));
    assert!(
        normalized.contains("        let total = (input_0[index_0] - peak).exp().promote();\n")
    );
    assert!(
        normalized.contains("        value_1[index_0] = (input_0[index_0] - peak) - normalizer;\n")
    );
    assert!(!normalized.contains("let mut peak"));
    assert!(!normalized.contains("let mut total"));
    assert_eq!(loops(&normalized), 1);

    let reduced = log_sum_exp([2, 1], 1, false);
    assert!(reduced.contains("        value_1[index_0] = peak + E::demote(total).ln();\n"));
    assert!(!reduced.contains("let mut peak"));
    assert_eq!(loops(&reduced), 1);
}

#[test]
fn the_mutability_check_rejects_a_needless_mut() {
    let result = std::panic::catch_unwind(|| {
        assert_every_mutable_binding_is_written(
            "let mut value_1 = [E::zero(); 2];\nvalue_10[0] = x;\n",
        );
    });
    assert!(result.is_err());
    assert_every_mutable_binding_is_written("let mut total = a;\ntotal = total + b;\n");
}
