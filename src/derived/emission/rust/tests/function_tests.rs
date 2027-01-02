use crate::{Element, EmitError, MapOperation, Network, Numerics, Plan, Symbol, Tape, Tensor};

use super::super::slots::OWN_LIMIT;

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
    let text = plan.emit_rust("forward", []).expect("the plan emits");
    assert_every_mutable_binding_is_written(&text);
    assert_every_loop_index_is_read(&text);
    assert_every_binding_is_read(&text);
    text
}

/// Asserts that every immutable named `let` binding of `text`, at any
/// depth, is named again in a later code line.
fn assert_every_binding_is_read(text: &str) {
    let lines: Vec<&str> = text.lines().collect();
    for (number, line) in lines.iter().enumerate() {
        let Some(rest) = line.trim_start().strip_prefix("let ") else {
            continue;
        };
        if rest.starts_with("mut ") || rest.starts_with("_ ") {
            continue;
        }
        let name: String = rest
            .chars()
            .take_while(|&character| character.is_ascii_alphanumeric() || character == '_')
            .collect();
        let read = lines[number + 1..]
            .iter()
            .filter(|later| !later.trim_start().starts_with("//"))
            .any(|later| names(later, &name));
        assert!(read, "`let {name}` is never read in:\n{text}");
    }
}

/// Returns whether `line` names `name` as a whole identifier.
fn names(line: &str, name: &str) -> bool {
    line.split(|character: char| !character.is_ascii_alphanumeric() && character != '_')
        .any(|word| word == name)
}

/// Asserts that every name a loop of `text` binds is read inside its
/// loop: the lines after the header, up to the brace that closes it at
/// the header's indentation.
fn assert_every_loop_index_is_read(text: &str) {
    let lines: Vec<&str> = text.lines().collect();
    for (number, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed.strip_prefix("for ") else {
            continue;
        };
        // A loop binds one name, or a pair in parentheses.
        let (pattern, _) = rest.split_once(" in ").expect("a loop names its index");
        if pattern == "_" {
            continue;
        }
        let indent = line.len() - trimmed.len();
        let closing = format!("{:indent$}}}", "");
        let body = lines[number + 1..]
            .iter()
            .take_while(|later| **later != closing);
        let body: Vec<&&str> = body
            .filter(|later| !later.trim_start().starts_with("//"))
            .collect();
        for name in pattern.trim_matches(['(', ')']).split(", ") {
            let read = body.iter().any(|later| names(later, name));
            assert!(read, "the loop index `{name}` is never read in:\n{text}");
        }
    }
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
        let lent = [
            format!("&mut {name},"),
            format!("&mut {name}["),
            format!("&mut {name};"),
            format!("{name}.first_chunk_mut::<"),
        ];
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(
        &network
            .entry([root])
            .observe([doubled])
            .lower(Numerics::Fast),
    );
    assert!(text.contains(") -> ([E; 4], [E; 6]) {\n"));
    assert!(text.ends_with("    (value_4, value_1)\n}\n"));
}

#[test]
fn an_entry_without_results_returns_the_unit() {
    let tape: Tape<f64> = Tape::new();
    let input = tape.input(Tensor::new([2], [0.0; 2]));
    let _ = input + input;
    let network = tape.into_network();
    let plan = network
        .entry(std::iter::empty::<Symbol>())
        .lower(Numerics::Fast);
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
    let plan = network.entry([root]).lower(Numerics::Fast);
    let text = emitted(&plan);
    assert_eq!(stamped_bits(&text), plan.fingerprint().bits());
    assert!(text.contains("    let sources = sources.of(topos::Fingerprint::new(0x"));
}

/// Returns `text`, written from a `Portable` or a `Fast` plan, with
/// its first line naming `Numerics::Exact` instead.
fn headed_exact(text: &str) -> String {
    let (header, body) = text.split_once('\n').expect("the text has a first line");
    assert!(header.contains("`Numerics::Portable`"), "{header}");
    let header = header.replace("`Numerics::Portable`", "`Numerics::Exact`");
    format!("{header}\n{body}")
}

#[test]
fn the_first_line_names_the_posture_the_function_computes_under() {
    // A `Fast` plan writes the portable function.
    let tape: Tape<f64> = Tape::new();
    let root = layered(&tape);
    let network = tape.into_network();
    for (numerics, stated) in [
        (Numerics::Exact, "Exact"),
        (Numerics::Portable, "Portable"),
        (Numerics::Fast, "Portable"),
    ] {
        let plan = network.entry([root]).lower(numerics);
        let expected = format!(
            "/// Computes the plan `{}` under `Numerics::{stated}`, as written by \
             `Plan::emit_rust`.",
            plan.fingerprint()
        );
        assert_eq!(emitted(&plan).lines().next(), Some(expected.as_str()));
    }
}

#[test]
fn a_plan_with_only_inputs_discards_the_checked_sources() {
    let tape: Tape<f64> = Tape::new();
    let input = tape.input(Tensor::new([2], [0.0; 2]));
    let root = (input * input).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let plan = network.entry([root]).lower(Numerics::Fast);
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
    let text = emitted_exact(&network, root);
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(&network.entry([root]).observe([sum]).lower(Numerics::Exact));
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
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
    let text = emitted(&network.entry([root]).lower(Numerics::Fast));
    assert!(text.contains(") -> [E; 6] {\n"));
    assert!(text.contains("    // Result 2 is a view: its elements are copied out.\n"));
    assert!(text.contains("    let mut value_2 = [E::zero(); 6];\n"));
    assert!(text.contains("value_2[index] = value_1[index];"));
    assert!(text.ends_with("    value_2\n}\n"));
}

/// Returns the error emitting the plan of `roots` reports.
fn refused<const COUNT: usize>(network: &Network<f64>, roots: [Symbol; COUNT]) -> EmitError {
    network
        .entry(roots)
        .lower(Numerics::Fast)
        .emit_rust("forward", [])
        .expect_err("the plan does not lower")
}

#[test]
fn a_gather_through_a_computed_selection_is_refused() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let ones = tape.leaf(Tensor::filled([2, 4], 1.0));
    // Node 3 is the selection times one: a dense matrix of the
    // selection's shape, which no index block can carry.
    let root = table.gather(selection * ones).symbol();
    let network = tape.into_network();
    let error = refused(&network, [root]);
    assert_eq!(
        error,
        EmitError::SelectionSource {
            node: 4,
            selection: 3,
        }
    );
    assert_eq!(
        error.to_string(),
        "node 4 looks rows up through node 3, which is neither an input nor a leaf; \
         Rust emission reads a selection's row indices from one of those"
    );
}

#[test]
fn a_scatter_through_a_computed_selection_is_refused() {
    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = rows.scatter(selection.reshape([2, 4])).symbol();
    let network = tape.into_network();
    assert_eq!(
        refused(&network, [root]),
        EmitError::SelectionSource {
            node: 3,
            selection: 2,
        }
    );
}

#[test]
fn a_lookup_through_a_parameter_selection_is_refused() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.parameter(Tensor::selection([1, 3], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    assert_eq!(
        refused(&network, [root]),
        EmitError::SelectionSource {
            node: 2,
            selection: 1,
        }
    );
}

#[test]
fn an_input_read_as_a_selection_and_for_its_elements_is_refused() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let gathered = table.gather(selection).symbol();
    let doubled = (selection + selection).symbol();
    let network = tape.into_network();
    let error = refused(&network, [gathered, doubled]);
    assert_eq!(error, EmitError::SelectionElements { node: 1 });
    assert_eq!(
        error.to_string(),
        "node 1 is an input read both as a selection and for its elements; \
         Rust emission takes a selection input as row indices alone"
    );
}

#[test]
fn an_input_selection_that_is_also_a_result_is_refused() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let gathered = table.gather(selection).symbol();
    let selection = selection.symbol();
    let network = tape.into_network();
    assert_eq!(
        refused(&network, [gathered, selection]),
        EmitError::SelectionElements { node: 1 }
    );
}

#[test]
fn the_text_does_not_depend_on_the_element_type() {
    for numerics in [Numerics::Exact, Numerics::Portable, Numerics::Fast] {
        let single: Tape<f32> = Tape::new();
        let single_root = layered(&single);
        let single = single.into_network();
        let double: Tape<f64> = Tape::new();
        let double_root = layered(&double);
        let double = double.into_network();
        assert_eq!(
            emitted(&single.entry([single_root]).lower(numerics)),
            emitted(&double.entry([double_root]).lower(numerics))
        );
    }
}

#[test]
fn the_text_does_not_depend_on_backward() {
    let tape: Tape<f64> = Tape::new();
    let root = layered(&tape);
    let network = tape.into_network();
    for numerics in [Numerics::Exact, Numerics::Portable, Numerics::Fast] {
        let plain = emitted(&network.entry([root]).lower(numerics));
        let backward = emitted(&network.entry([root]).backward().lower(numerics));
        assert_eq!(plain, backward);
    }
}

#[test]
fn a_plan_without_maps_differs_only_in_the_posture_it_states() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let weights = tape.parameter(Tensor::new([3, 4], [0.0; 12]));
    let bias = tape.parameter(Tensor::new([4], [0.0; 4]));
    let hidden = x.matmul(weights);
    let root = (hidden + bias.broadcast_along_like(0, hidden))
        .relu()
        .sum_along(1)
        .symbol();
    let network = tape.into_network();
    let exact = emitted(&network.entry([root]).lower(Numerics::Exact));
    for numerics in [Numerics::Portable, Numerics::Fast] {
        let text = emitted(&network.entry([root]).lower(numerics));
        assert_eq!(headed_exact(&text), exact, "{numerics:?}");
    }
    assert!(!exact.contains("fast("));
}

/// Returns the variant name the fast reading of `operation` spells and
/// the exact method it stands for; exhaustive over the map vocabulary.
fn exact_method(operation: MapOperation) -> (&'static str, &'static str) {
    match operation {
        MapOperation::Exp => ("Exp", "exp"),
        MapOperation::Ln => ("Ln", "ln"),
        MapOperation::Sqrt => ("Sqrt", "sqrt"),
        MapOperation::Tanh => ("Tanh", "tanh"),
        MapOperation::Sin => ("Sin", "sin"),
        MapOperation::Cos => ("Cos", "cos"),
        MapOperation::Log1p => ("Log1p", "log1p"),
        MapOperation::Expm1 => ("Expm1", "expm1"),
        MapOperation::Erf => ("Erf", "erf"),
        MapOperation::ErfDerivative => ("ErfDerivative", "erf_derivative"),
    }
}

#[test]
fn the_postures_differ_exactly_in_their_header_and_map_calls() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let mapped = x.tanh().exp().ln() + x.sin() * x.cos() + x.sqrt() + x.log1p() - x.expm1();
    let root = (mapped.erf() + mapped).log_softmax(1).symbol();
    let network = tape.into_network();
    let exact = emitted(&network.entry([root]).lower(Numerics::Exact));
    let fast = emitted(&network.entry([root]).lower(Numerics::Fast));
    let portable = emitted(&network.entry([root]).lower(Numerics::Portable));
    assert_eq!(portable, fast);
    assert_ne!(exact, fast);
    assert!(!exact.contains("fast("));
    let operations = [
        MapOperation::Exp,
        MapOperation::Ln,
        MapOperation::Sqrt,
        MapOperation::Tanh,
        MapOperation::Sin,
        MapOperation::Cos,
        MapOperation::Log1p,
        MapOperation::Expm1,
        MapOperation::Erf,
        MapOperation::ErfDerivative,
    ];
    let mut translated = headed_exact(&fast);
    for operation in operations {
        let (variant, method) = exact_method(operation);
        translated = translated.replace(
            &format!("fast(topos::MapOperation::{variant})"),
            &format!("{method}()"),
        );
    }
    assert_eq!(translated, exact);
    for variant in [
        "Tanh", "Exp", "Ln", "Sin", "Cos", "Sqrt", "Log1p", "Expm1", "Erf",
    ] {
        assert!(fast.contains(&format!("fast(topos::MapOperation::{variant})")));
    }
}

#[test]
fn a_fast_plan_calls_the_fast_reading_inside_its_one_loop() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let y = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let z = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let root = ((x + y) * z).tanh().symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert_eq!(loops(&text), 1);
    assert_eq!(lines_containing(&text, "let mut value_"), 1);
    assert!(text.contains(
        "    for index in 0..6 {\n        \
         value_5[index] = ((input_0[index] + input_1[index]) * input_2[index])\
         .fast(topos::MapOperation::Tanh);\n    \
         }\n"
    ));
    assert!(!text.contains(".tanh()"));
}

#[test]
fn a_fast_log_softmax_spells_both_maps_through_the_fast_reading() {
    let text = log_sum_exp_under([2, 3], 1, true, Numerics::Fast);
    assert!(text.contains(
        "        let mut total = (input_0[index_0 * 3] - peak).fast(topos::MapOperation::Exp).promote();\n"
    ));
    assert!(text.contains(
        "total = total + (input_0[index_0 * 3 + index_1] - peak).fast(topos::MapOperation::Exp).promote();"
    ));
    assert!(
        text.contains("        let normalizer = E::demote(total).fast(topos::MapOperation::Ln);\n")
    );
    assert!(!text.contains(".exp()"));
    assert!(!text.contains(".ln()"));
}

#[test]
fn a_fast_log_sum_exp_spells_both_maps_through_the_fast_reading() {
    let text = log_sum_exp_under([2, 3], 1, false, Numerics::Fast);
    assert!(
        text.contains("(input_0[index_0 * 3] - peak).fast(topos::MapOperation::Exp).promote()")
    );
    assert!(text.contains(
        "        value_1[index_0] = peak + E::demote(total).fast(topos::MapOperation::Ln);\n"
    ));
    let single = log_sum_exp_under([2, 1], 1, false, Numerics::Fast);
    assert!(single.contains(
        "        let total = (input_0[index_0] - peak).fast(topos::MapOperation::Exp).promote();\n"
    ));
    assert!(!single.contains(".exp()"));
}

#[test]
fn an_exact_log_sum_exp_family_spells_the_exact_methods() {
    for normalized in [false, true] {
        let text = log_sum_exp_under([2, 3], 1, normalized, Numerics::Exact);
        assert!(text.contains("- peak).exp().promote()"));
        assert!(text.contains("E::demote(total).ln()"));
        assert!(!text.contains("fast("));
    }
}

/// Returns a small plan to emit under unusable names.
fn small_plan() -> Plan<f64> {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2], [0.0; 2]));
    let root = (x * x).symbol();
    tape.into_network().entry([root]).lower(Numerics::Fast)
}

#[test]
#[should_panic(expected = "`9lives` cannot name a Rust function")]
fn a_name_starting_with_a_digit_is_refused() {
    let _ = small_plan().emit_rust("9lives", []);
}

#[test]
#[should_panic(expected = "`has space` cannot name a Rust function")]
fn a_name_with_a_space_is_refused() {
    let _ = small_plan().emit_rust("has space", []);
}

#[test]
#[should_panic(expected = "`` cannot name a Rust function")]
fn an_empty_name_is_refused() {
    let _ = small_plan().emit_rust("", []);
}

/// Returns the emitted text of the plan of `root` alone.
fn emitted_root(network: &Network<f64>, root: Symbol) -> String {
    emitted(&network.entry([root]).lower(Numerics::Fast))
}

/// Returns the emitted text of the plan of `root` alone under
/// `Numerics::Exact`, whose maps are the element's exact methods.
fn emitted_exact(network: &Network<f64>, root: Symbol) -> String {
    emitted(&network.entry([root]).lower(Numerics::Exact))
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
    let text = emitted(
        &network
            .entry([total])
            .observe([later])
            .lower(Numerics::Exact),
    );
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
    let text = emitted_exact(&network, root);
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
/// log-softmax (`normalized` true) of an input shaped `axes` along
/// `axis`, under `Numerics::Exact`.
fn log_sum_exp<const RANK: usize>(axes: [usize; RANK], axis: usize, normalized: bool) -> String {
    log_sum_exp_under(axes, axis, normalized, Numerics::Exact)
}

/// Returns the text of [`log_sum_exp`] under `numerics`.
fn log_sum_exp_under<const RANK: usize>(
    axes: [usize; RANK],
    axis: usize,
    normalized: bool,
    numerics: Numerics,
) -> String {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new(axes, vec![0.0; axes.iter().product()]));
    let root = if normalized {
        x.log_softmax(axis)
    } else {
        x.logsumexp(axis)
    };
    let root = root.symbol();
    let network = tape.into_network();
    emitted(&network.entry([root]).lower(numerics))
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

#[test]
fn a_selection_input_is_an_argument_of_row_indices() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains("    input_1: &[usize; 2],\n"));
    assert!(
        text.contains("/// - `input_1`: node 1, the row indices of a selection shaped `[2, 4]`.\n")
    );
    assert!(!text.contains("sources.indices("));
    assert!(!text.contains("selection_1"));
}

#[test]
fn a_selection_leaf_reads_the_index_block() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([2, 0], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
    let text = emitted(&plan);
    assert!(text.contains("    let selection_1 = &indices[0..2];\n"));
    assert!(!text.contains("leaf_1"));
    let indices = text
        .find("    let indices = sources.indices(topos::Fingerprint::new(0x")
        .expect("the text reads the index block");
    let sources = text
        .find("    let sources = sources.of(topos::Fingerprint::new(0x")
        .expect("the text reads the element block");
    assert!(indices < sources);
    let stamp = &text[indices..];
    assert_eq!(stamped_bits(stamp), plan.fingerprint().bits());
    assert_eq!(lines_containing(&text, "sources.indices("), 1);
}

#[test]
fn a_selection_leaf_without_element_sources_discards_the_element_block() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.input(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([2, 0], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains("    let indices = sources.indices(topos::Fingerprint::new(0x"));
    assert!(text.contains("    let _ = sources.of(topos::Fingerprint::new(0x"));
    assert!(!text.contains("let sources ="));
}

#[test]
fn a_leaf_read_both_ways_gets_both_bindings() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([2, 0], 4, 1.0));
    let gathered = table.gather(selection).symbol();
    let doubled = (selection + selection).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([gathered, doubled]).lower(Numerics::Fast));
    // The element binding sits under the leaf, the index binding under
    // the lookup that first reads a row through it.
    let leaf = text.find("    //    1  Leaf").expect("the leaf is listed");
    let gather = text
        .find("    //    2  Gather")
        .expect("the gather is listed");
    let elements = text
        .find("    let leaf_1 = &sources[12..20];\n")
        .expect("the leaf's elements are bound");
    let indices = text
        .find("    let selection_1 = &indices[0..2];\n")
        .expect("the leaf's indices are bound");
    assert!(leaf < elements && elements < gather && gather < indices);
    assert!(text.contains("value_3[index] = leaf_1[index] + leaf_1[index];"));
    assert!(text.contains("let row = selection_1[index_0];"));
}

/// Returns the byte offset of the comment line listing node `index`.
fn listing(text: &str, index: usize) -> usize {
    text.find(&format!("    // {index:4}  "))
        .expect("the node is listed")
}

#[test]
fn a_selection_leaf_is_bound_once_before_its_first_lookup() {
    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let selection = tape.leaf(Tensor::selection([2, 0], 4, 1.0));
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let scattered = rows.scatter(selection).symbol();
    let gathered = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([scattered, gathered]).lower(Numerics::Fast));
    assert_eq!(lines_containing(&text, "let selection_1 = "), 1);
    // At function scope, under the scatter's listing and before its
    // block, so that the later gather sees it too.
    assert!(text.contains(
        "    //    3  Scatter        0, 1               [4, 3]\n    \
         let selection_1 = &indices[0..2];\n    \
         let value_3 = {\n"
    ));
    assert!(listing(&text, 1) < listing(&text, 3));
    assert!(text.contains("        let row = selection_1[index_0];\n            for index_1"));
    assert_eq!(
        lines_containing(&text, "let row = selection_1[index_0];"),
        2
    );
}

#[test]
fn a_selection_leaf_no_lookup_reads_a_row_through_is_never_bound() {
    let tape: Tape<f64> = Tape::new();
    let line = tape.parameter(Tensor::new([3], [0.0; 3]));
    let reference = tape.input(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([2, 0], 4, 1.0));
    let root = line
        .broadcast_along_like(0, reference)
        .gather(selection)
        .symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(!text.contains("selection_2"));
    assert!(!text.contains("let indices"));
    assert!(!text.contains("indices["));
    assert!(!text.contains("sources.indices("));
}

#[test]
fn a_selection_leaf_is_bound_before_the_first_lookup_that_reads_a_row() {
    let tape: Tape<f64> = Tape::new();
    let line = tape.parameter(Tensor::new([3], [0.0; 3]));
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([2, 0], 4, 1.0));
    let repeated = line
        .broadcast_along_like(0, table)
        .gather(selection)
        .symbol();
    let looked_up = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([repeated, looked_up]).lower(Numerics::Fast));
    // Node 3 broadcasts, node 4 gathers through it without a row, and
    // node 5 gathers through the table with one.
    let binding = text
        .find("    let selection_2 = &indices[0..2];\n")
        .expect("the selection is bound");
    assert_eq!(lines_containing(&text, "let selection_2 = "), 1);
    assert!(listing(&text, 4) < binding);
    assert!(listing(&text, 5) < binding);
    assert!(text.contains("    let indices = sources.indices(topos::Fingerprint::new(0x"));
}

#[test]
fn a_fed_selection_needs_no_binding() {
    let tape: Tape<f64> = Tape::new();
    let line = tape.parameter(Tensor::new([3], [0.0; 3]));
    let reference = tape.input(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([2, 0], 4, 1.0));
    let root = line
        .broadcast_along_like(0, reference)
        .gather(selection)
        .symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains("    input_2: &[usize; 2],\n"));
    assert!(text.contains("        let row = input_2[index_0];\n"));
    assert!(text.contains("assert!(row < 4, \"a selection index is outside the vocabulary\");"));
    assert!(!text.contains("let indices"));
}

#[test]
fn the_binding_check_rejects_an_unread_binding() {
    let unread = "    let selection_1 = &indices[0..2];\n    let x = 1;\n    x\n";
    assert!(std::panic::catch_unwind(|| assert_every_binding_is_read(unread)).is_err());
    assert_every_binding_is_read("    let _ = a;\n    let mut b = 1;\n    let c = 2;\n    c\n");
}

#[test]
fn a_gather_of_several_rows_loops_over_the_selection() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains(
        "    let mut value_2 = [E::zero(); 6];\n    \
         for index_0 in 0..2 {\n        \
         let row = input_1[index_0];\n        \
         assert!(row < 4, \"a selection index is outside the vocabulary\");\n        \
         for index_1 in 0..3 {\n            \
         value_2[index_0 * 3 + index_1] = parameter_0[row * 3 + index_1];\n        \
         }\n    \
         }\n"
    ));
}

#[test]
fn a_gather_of_one_row_opens_no_row_loop() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([2], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains(
        "    let row = selection_1[0];\n    \
         for index_1 in 0..3 {\n        \
         value_2[index_1] = parameter_0[row * 3 + index_1];\n"
    ));
    assert!(!text.contains("index_0"));
    assert!(!text.contains("assert!"));
}

#[test]
fn a_gather_from_a_rank_three_table_loops_over_both_trailing_axes() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 2, 3], [0.0; 24]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert_eq!(loops(&text), 3);
    assert!(text.contains(
        "value_2[index_0 * 6 + index_1 * 3 + index_2] = parameter_0[row * 6 + index_1 * 3 + index_2];"
    ));
}

#[test]
fn a_gather_from_a_narrowed_table_spells_its_offset() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = table.narrow(1, 1, 2).gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains("value_3[index_0 * 2 + index_1] = parameter_0[1 + row * 3 + index_1];"));
}

#[test]
fn a_gather_from_a_transposed_table_spells_its_strides() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([3, 4], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = table.transpose().gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains("value_3[index_0 * 3 + index_1] = parameter_0[row + index_1 * 4];"));
}

#[test]
fn a_scatter_accumulates_a_deferred_operand_into_one_block() {
    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = (rows * rows).scatter(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains(
        "    let value_3 = {\n        \
         let mut totals: [E::Accumulator; 12] = std::array::from_fn(|_| E::zero().promote());\n        \
         for index_0 in 0..2 {\n            \
         let row = input_1[index_0];\n            \
         assert!(row < 4, \"a selection index is outside the vocabulary\");\n            \
         for index_1 in 0..3 {\n                \
         let total = &mut totals[row * 3 + index_1];\n                \
         *total = total.clone() + (input_0[index_0 * 3 + index_1] * input_0[index_0 * 3 + index_1]).promote();\n            \
         }\n        \
         }\n        \
         totals.map(E::demote)\n    \
         };\n"
    ));
    assert!(!text.contains("value_2"));
    assert!(text.ends_with("    value_3\n}\n"));
}

#[test]
fn a_scatter_of_one_row_opens_no_row_loop() {
    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(Tensor::new([1, 3], [0.0; 3]));
    let selection = tape.leaf(Tensor::selection([2], 4, 1.0));
    let root = rows.scatter(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains("        let row = selection_1[0];\n"));
    assert!(text.contains("            let total = &mut totals[row * 3 + index_1];\n"));
    assert!(text.contains("            *total = total.clone() + input_0[index_1].promote();\n"));
    assert!(!text.contains("index_0"));
}

/// Returns the text of `x.unfold(..).tanh().fold(..)` over an input
/// shaped `axes`, windowed along `axis` by `size`, `step`, and
/// `dilation`, under `Numerics::Exact`.
fn folded<const RANK: usize>(
    axes: [usize; RANK],
    axis: usize,
    size: usize,
    step: usize,
    dilation: usize,
) -> String {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new(axes, vec![0.0; axes.iter().product()]));
    let extent = axes[axis];
    let root = x
        .unfold(axis, size, step, dilation)
        .tanh()
        .fold(axis, size, step, dilation, extent)
        .symbol();
    let network = tape.into_network();
    emitted_exact(&network, root)
}

#[test]
fn a_fold_with_unit_step_and_dilation_takes_the_rest_as_the_window() {
    // Three windows of three over five positions: the windows view is
    // shaped `[3, 3]` with strides `[1, 1]`.
    let text = folded([5], 0, 3, 1, 1);
    assert!(text.contains(
        "    let mut value_3 = [E::zero(); 5];\n    \
         for index_0 in 0..5 {\n        \
         let mut total = E::zero().promote();\n        \
         for index_1 in 0..3 {\n            \
         let reach = index_1;\n            \
         if reach > index_0 {\n                \
         break;\n            \
         }\n            \
         let rest = index_0 - reach;\n            \
         let window = rest;\n            \
         if window >= 3 {\n                \
         continue;\n            \
         }\n            \
         total = total + input_0[window + index_1].tanh().promote();\n        \
         }\n        \
         value_3[index_0] = E::demote(total);\n    \
         }\n"
    ));
    assert!(!text.contains('%'));
    assert!(!text.contains("value_2"));
}

#[test]
fn a_fold_with_a_step_tests_the_remainder() {
    // Three windows of three, two apart, over seven positions.
    let text = folded([7], 0, 3, 2, 1);
    assert!(text.contains(
        "            let rest = index_0 - reach;\n            \
         if rest % 2 != 0 {\n                \
         continue;\n            \
         }\n            \
         let window = rest / 2;\n            \
         if window >= 3 {\n"
    ));
    assert!(text.contains("total = total + input_0[window * 2 + index_1].tanh().promote();"));
}

#[test]
fn a_fold_with_a_dilation_scales_the_reach() {
    // One window of three elements, three apart, over seven positions.
    let text = folded([7], 0, 3, 1, 3);
    assert!(text.contains("            let reach = index_1 * 3;\n"));
    assert!(text.contains("            if window >= 1 {\n"));
    assert!(text.contains("total = total + input_0[index_1 * 3].tanh().promote();"));
}

#[test]
fn a_fold_between_outer_and_inner_axes_nests_its_position_loop() {
    // The windows view of `[2, 7, 3]` (strides `[21, 3, 1]`) along
    // axis 1 is `[2, 2, 3, 3]` with strides `[21, 6, 6, 1]`.
    let text = folded([2, 7, 3], 1, 3, 2, 2);
    assert!(text.contains(
        "    let mut value_3 = [E::zero(); 42];\n    \
         for index_0 in 0..2 {\n        \
         for index_1 in 0..7 {\n            \
         for index_3 in 0..3 {\n                \
         let mut total = E::zero().promote();\n                \
         for index_2 in 0..3 {\n                    \
         let reach = index_2 * 2;\n"
    ));
    assert!(text.contains(
        "total = total + input_0[index_0 * 21 + window * 6 + index_2 * 6 + index_3].tanh().promote();"
    ));
    assert!(text.contains(
        "                value_3[index_0 * 21 + index_1 * 3 + index_3] = E::demote(total);\n"
    ));
}

#[test]
fn a_fold_onto_an_extent_of_one_still_writes_its_position_loop() {
    let text = folded([2, 1], 1, 1, 1, 1);
    assert!(text.contains("        for index_1 in 0..1 {\n"));
    assert!(text.contains("            for index_2 in 0..1 {\n"));
    assert!(text.contains("            value_3[index_0] = E::demote(total);\n"));
}

/// Returns how many code lines of `text` bind `row`, and how many
/// other code lines name it as a whole identifier.
fn row_uses(text: &str) -> (usize, usize) {
    let code = text
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"));
    let names_row = |line: &str| {
        line.split(|character: char| !character.is_ascii_alphanumeric() && character != '_')
            .any(|word| word == "row")
    };
    let (bindings, reads): (Vec<&str>, Vec<&str>) = code
        .filter(|line| names_row(line))
        .partition(|line| line.contains("let row = "));
    (bindings.len(), reads.len())
}

#[test]
fn a_gather_through_a_leaf_selection_binds_the_row_without_a_check() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([2, 0], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains(
        "    for index_0 in 0..2 {\n        \
         let row = selection_1[index_0];\n        \
         for index_1 in 0..3 {\n"
    ));
    assert!(!text.contains("assert!"));
}

#[test]
fn a_gather_through_an_input_selection_checks_the_row() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([2, 0], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert!(text.contains(
        "        let row = input_1[index_0];\n        \
         assert!(row < 4, \"a selection index is outside the vocabulary\");\n"
    ));
}

#[test]
fn a_gather_through_a_leaf_from_a_one_row_table_binds_no_row() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([1, 3], [0.0; 3]));
    let selection = tape.leaf(Tensor::selection([0, 0], 1, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert_eq!(row_uses(&text), (0, 0));
    assert!(!text.contains("assert!"));
    assert!(text.contains("value_2[index_0 * 3 + index_1] = parameter_0[index_1];"));
}

#[test]
fn a_gather_through_a_leaf_from_a_broadcast_table_binds_no_row() {
    let tape: Tape<f64> = Tape::new();
    let line = tape.parameter(Tensor::new([3], [0.0; 3]));
    let reference = tape.input(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([2, 0], 4, 1.0));
    let root = line
        .broadcast_along_like(0, reference)
        .gather(selection)
        .symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert_eq!(row_uses(&text), (0, 0));
    assert!(text.contains("= parameter_0[index_1];"));
}

#[test]
fn a_gather_through_an_input_into_a_one_row_table_still_checks_the_row() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([1, 3], [0.0; 3]));
    let selection = tape.input(Tensor::selection([0, 0], 1, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert_eq!(row_uses(&text), (1, 1));
    assert!(text.contains("assert!(row < 1, \"a selection index is outside the vocabulary\");"));
}

#[test]
fn a_scatter_through_a_leaf_into_one_row_binds_no_row() {
    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let selection = tape.leaf(Tensor::selection([0, 0], 1, 1.0));
    let root = rows.scatter(selection).symbol();
    let network = tape.into_network();
    let text = emitted_root(&network, root);
    assert_eq!(row_uses(&text), (0, 0));
    assert!(!text.contains("assert!"));
    assert!(text.contains("let total = &mut totals[index_1];"));
    assert!(text.contains("*total = total.clone() + input_0[index_0 * 3 + index_1].promote();"));
}

/// Returns the text of a scatter of `operand` rows shaped `[2, 3]`
/// into a vocabulary of one, through a `[0, 0]` selection that is a
/// leaf, or an input when `fed`; the operand is a broadcast line when
/// `degenerate`, and an input of its own otherwise.
fn scattered_into_one_row(degenerate: bool, fed: bool) -> String {
    let tape: Tape<f64> = Tape::new();
    let line = tape.input(Tensor::new([3], [0.0; 3]));
    let reference = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let selection = if fed {
        tape.input(Tensor::selection([0, 0], 1, 1.0))
    } else {
        tape.leaf(Tensor::selection([0, 0], 1, 1.0))
    };
    let operand = if degenerate {
        line.broadcast_along_like(0, reference)
    } else {
        reference + line.broadcast_along_like(0, reference)
    };
    let root = operand.scatter(selection).symbol();
    let network = tape.into_network();
    emitted_root(&network, root)
}

/// Returns whether some code line of `text` names `name`.
fn code_names(text: &str, name: &str) -> bool {
    text.lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .any(|line| names(line, name))
}

#[test]
fn a_scatter_whose_body_reads_no_row_index_loops_anonymously() {
    let text = scattered_into_one_row(true, false);
    assert!(text.contains("        for _ in 0..2 {\n"));
    assert!(!code_names(&text, "index_0"));
    assert!(!code_names(&text, "row"));
}

#[test]
fn a_scatter_whose_operand_moves_along_the_rows_names_the_row_index() {
    let text = scattered_into_one_row(false, false);
    assert!(text.contains("        for index_0 in 0..2 {\n"));
    assert!(!text.contains("for _ in"));
    assert!(text.contains("input_1[index_0 * 3 + index_1]"));
}

#[test]
fn a_scatter_through_a_fed_selection_names_the_row_index() {
    let text = scattered_into_one_row(true, true);
    assert!(text.contains(
        "        for index_0 in 0..2 {\n            \
         let row = input_2[index_0];\n"
    ));
    assert!(!text.contains("for _ in"));
}

#[test]
fn the_loop_index_check_rejects_an_unread_index() {
    let unread = "    for index_0 in 0..2 {\n        x[index_1] = y;\n    }\n    z[index_0] = w;\n";
    assert!(std::panic::catch_unwind(|| assert_every_loop_index_is_read(unread)).is_err());
    assert_every_loop_index_is_read("    for _ in 0..2 {\n    }\n");
    assert_every_loop_index_is_read("    for index in 0..2 {\n        x[index] = y;\n    }\n");
}

/// Records `x matmul w + y` with the inputs `x` at node 0 and `y` at
/// node 2, and returns its plan with the symbols of `x`, `w`, `y`, and
/// the root.
fn two_input_plan() -> (Plan<f64>, [Symbol; 4]) {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let weights = tape.parameter(Tensor::new([3, 2], [0.0; 6]));
    let y = tape.input(Tensor::new([2, 2], [0.0; 4]));
    let root = x.matmul(weights) + y;
    let symbols = [x.symbol(), weights.symbol(), y.symbol(), root.symbol()];
    let network = tape.into_network();
    (network.entry([symbols[3]]).lower(Numerics::Fast), symbols)
}

/// Returns the emitted text of `plan` under the name `forward`, with
/// `arguments` naming its arguments.
fn emitted_with<E: Element>(plan: &Plan<E>, arguments: &[(Symbol, &str)]) -> String {
    let text = plan
        .emit_rust("forward", arguments.iter().copied())
        .expect("the plan emits");
    assert_every_binding_is_read(&text);
    text
}

/// Returns `text` from the first line that reads the packed sources:
/// everything after the signature and the argument bindings.
fn body(text: &str) -> &str {
    let start = text
        .find("    let sources = sources.of(")
        .expect("the function reads its sources");
    &text[start..]
}

#[test]
fn a_named_argument_is_documented_signed_and_bound_first() {
    let (plan, [x, _, y, _]) = two_input_plan();
    let text = emitted_with(&plan, &[(x, "bid"), (y, "ask")]);
    assert!(text.contains(
        "/// - `bid`: node 0, shaped `[2, 3]`.\n\
         /// - `ask`: node 2, shaped `[2, 2]`.\n"
    ));
    assert!(text.contains(
        "    sources: &topos::Sources<E>,\n    \
         bid: &[E; 6],\n    \
         ask: &[E; 4],\n\
         ) -> [E; 4] {\n    \
         let input_0 = bid;\n    \
         let input_2 = ask;\n    \
         let sources = sources.of("
    ));
}

/// Records `(x matmul w) * y + z` with the inputs `x` at node 0, `y`
/// at node 2, and `z` at node 3, the last two of one shape, and
/// returns its plan with the symbols of the inputs.
fn three_input_plan() -> (Plan<f64>, [Symbol; 3]) {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let weights = tape.parameter(Tensor::new([3, 2], [0.0; 6]));
    let y = tape.input(Tensor::new([2, 2], [0.0; 4]));
    let z = tape.input(Tensor::new([2, 2], [0.0; 4]));
    let root = (x.matmul(weights) * y + z).symbol();
    let symbols = [x.symbol(), y.symbol(), z.symbol()];
    let plan = tape.into_network().entry([root]).lower(Numerics::Fast);
    (plan, symbols)
}

/// Returns the names of the arguments of `text` after the sources, in
/// the order of its signature, after checking that the documentation
/// lists the same names in the same order.
fn signature_names(text: &str) -> Vec<&str> {
    let signed: Vec<&str> = text
        .lines()
        .skip_while(|line| !line.starts_with("    sources: "))
        .skip(1)
        .take_while(|line| !line.starts_with(") -> "))
        .map(|line| line.trim_start().split(':').next().expect("a name"))
        .collect();
    let documented: Vec<&str> = text
        .lines()
        .skip_while(|line| !line.starts_with("/// - `sources`"))
        .skip(1)
        .take_while(|line| line.starts_with("/// - "))
        .map(|line| line.split('`').nth(1).expect("a quoted name"))
        .collect();
    assert_eq!(signed, documented, "in:\n{text}");
    signed
}

/// Returns the statements of `text` that bind a named argument to the
/// `input_N` the body reads.
fn argument_bindings(text: &str) -> Vec<&str> {
    text.lines()
        .skip_while(|line| !line.starts_with(") -> "))
        .skip(1)
        .take_while(|line| line.starts_with("    let input_"))
        .map(str::trim_start)
        .collect()
}

#[test]
fn an_empty_list_leaves_the_arguments_in_schedule_order() {
    let (plan, _) = three_input_plan();
    let text = emitted(&plan);
    assert_eq!(signature_names(&text), ["input_0", "input_2", "input_3"]);
    assert!(argument_bindings(&text).is_empty());
}

#[test]
fn the_order_of_the_list_orders_the_arguments() {
    let (plan, [x, y, z]) = three_input_plan();
    let text = emitted_with(&plan, &[(z, "ask"), (x, "size"), (y, "bid")]);
    assert!(text.contains(
        "/// - `ask`: node 3, shaped `[2, 2]`.\n\
         /// - `size`: node 0, shaped `[2, 3]`.\n\
         /// - `bid`: node 2, shaped `[2, 2]`.\n"
    ));
    assert!(text.contains(
        "    sources: &topos::Sources<E>,\n    \
         ask: &[E; 4],\n    \
         size: &[E; 6],\n    \
         bid: &[E; 4],\n\
         ) -> [E; 4] {\n    \
         let input_3 = ask;\n    \
         let input_0 = size;\n    \
         let input_2 = bid;\n    \
         let sources = sources.of("
    ));
}

#[test]
fn inputs_left_out_follow_the_named_ones_in_schedule_order() {
    let (plan, [x, y, z]) = three_input_plan();

    let text = emitted_with(&plan, &[(z, "ask")]);
    assert_eq!(signature_names(&text), ["ask", "input_0", "input_2"]);
    assert_eq!(argument_bindings(&text), ["let input_3 = ask;"]);

    let text = emitted_with(&plan, &[(y, "bid")]);
    assert_eq!(signature_names(&text), ["bid", "input_0", "input_3"]);
    assert_eq!(argument_bindings(&text), ["let input_2 = bid;"]);

    let text = emitted_with(&plan, &[(z, "ask"), (x, "size")]);
    assert_eq!(signature_names(&text), ["ask", "size", "input_2"]);
    assert_eq!(
        argument_bindings(&text),
        ["let input_3 = ask;", "let input_0 = size;"]
    );
}

#[test]
fn reordering_the_list_leaves_the_body_alone() {
    let (plan, [x, y, z]) = three_input_plan();
    let (size, bid, ask) = ((x, "size"), (y, "bid"), (z, "ask"));
    let plain = emitted(&plan);
    for arguments in [
        [size, bid, ask],
        [size, ask, bid],
        [bid, size, ask],
        [bid, ask, size],
        [ask, size, bid],
        [ask, bid, size],
    ] {
        let text = emitted_with(&plan, &arguments);
        assert_eq!(signature_names(&text), arguments.map(|(_, name)| name));
        assert_eq!(body(&text), body(&plain));
    }
}

#[test]
fn names_change_the_signature_alone() {
    let (plan, [x, _, y, _]) = two_input_plan();
    let plain = emitted(&plan);
    let named = emitted_with(&plan, &[(x, "bid"), (y, "ask")]);
    assert_ne!(plain, named);
    assert_eq!(body(&plain), body(&named));

    // Undoing the names where they are spelled gives the plain text
    // back, so nothing else moved.
    let undone = named
        .replace("    let input_0 = bid;\n    let input_2 = ask;\n", "")
        .replace("`bid`", "`input_0`")
        .replace("`ask`", "`input_2`")
        .replace("    bid: ", "    input_0: ")
        .replace("    ask: ", "    input_2: ");
    assert_eq!(undone, plain);
    assert!(plain.contains(") -> [E; 4] {\n    let sources = sources.of("));
}

#[test]
fn a_selection_input_takes_a_name() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = table.gather(selection).symbol();
    let selection = selection.symbol();
    let plan = tape.into_network().entry([root]).lower(Numerics::Fast);
    let text = emitted_with(&plan, &[(selection, "tokens")]);
    assert!(
        text.contains("/// - `tokens`: node 1, the row indices of a selection shaped `[2, 4]`.\n")
    );
    assert!(text.contains(
        "    tokens: &[usize; 2],\n\
         ) -> [E; 6] {\n    \
         let input_1 = tokens;\n    \
         let sources = sources.of("
    ));
    assert_eq!(body(&text), body(&emitted(&plan)));
}

#[test]
fn a_selection_input_is_ordered_by_the_list() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let offsets = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let root = (table.gather(selection) + offsets).symbol();
    let (selection, offsets) = (selection.symbol(), offsets.symbol());
    let plan = tape.into_network().entry([root]).lower(Numerics::Fast);
    let plain = emitted(&plan);
    assert_eq!(signature_names(&plain), ["input_1", "input_2"]);

    let text = emitted_with(&plan, &[(offsets, "offsets"), (selection, "tokens")]);
    assert_eq!(signature_names(&text), ["offsets", "tokens"]);
    assert!(text.contains(
        "    offsets: &[E; 6],\n    \
         tokens: &[usize; 2],\n\
         ) -> [E; 6] {\n    \
         let input_2 = offsets;\n    \
         let input_1 = tokens;\n    \
         let sources = sources.of("
    ));
    assert_eq!(body(&text), body(&plain));
}

#[test]
#[should_panic(expected = "`match` cannot name a Rust function")]
fn a_keyword_as_the_function_name_is_refused() {
    let _ = small_plan().emit_rust("match", []);
}

#[test]
#[should_panic(expected = "`_` cannot name a Rust function")]
fn an_underscore_as_the_function_name_is_refused() {
    let _ = small_plan().emit_rust("_", []);
}

/// Emits a plan of two inputs with its first input named `name`.
fn name_the_first_input(name: &str) {
    let (plan, [x, ..]) = two_input_plan();
    let _ = plan.emit_rust("forward", [(x, name)]);
}

#[test]
#[should_panic(expected = "`has space` cannot name an argument of an emitted function")]
fn an_argument_name_that_is_no_identifier_is_refused() {
    name_the_first_input("has space");
}

#[test]
#[should_panic(expected = "`type` cannot name an argument of an emitted function")]
fn a_keyword_as_an_argument_name_is_refused() {
    name_the_first_input("type");
}

#[test]
#[should_panic(expected = "`_` cannot name an argument of an emitted function")]
fn an_underscore_as_an_argument_name_is_refused() {
    name_the_first_input("_");
}

#[test]
#[should_panic(expected = "`None` cannot name an argument of an emitted function")]
fn an_uppercase_argument_name_is_refused() {
    // In argument position Rust would read `None` as a pattern for the
    // enum variant, and the emitted function would not compile.
    name_the_first_input("None");
}

#[test]
#[should_panic(expected = "`sources` cannot name an argument of an emitted function")]
fn the_name_of_the_sources_argument_is_refused() {
    name_the_first_input("sources");
}

#[test]
#[should_panic(expected = "`input_2` cannot name an argument of an emitted function")]
fn a_generated_argument_name_is_refused() {
    name_the_first_input("input_2");
}

#[test]
fn a_name_that_only_resembles_a_generated_one_is_accepted() {
    let (plan, [x, ..]) = two_input_plan();
    for name in ["input_", "input_price", "input_2x", "my_input_2"] {
        let text = emitted_with(&plan, &[(x, name)]);
        assert!(text.contains(&format!("    {name}: &[E; 6],\n")));
    }
}

#[test]
#[should_panic(expected = "symbol belongs to a different network")]
fn a_symbol_of_another_network_is_refused() {
    let (plan, _) = two_input_plan();
    let (_, [foreign, ..]) = two_input_plan();
    let _ = plan.emit_rust("forward", [(foreign, "bid")]);
}

#[test]
#[should_panic(expected = "`bid` names node 1, which is not an input this plan schedules")]
fn naming_a_parameter_is_refused() {
    let (plan, [_, weights, ..]) = two_input_plan();
    let _ = plan.emit_rust("forward", [(weights, "bid")]);
}

#[test]
#[should_panic(expected = "`bid` names node 4, which is not an input this plan schedules")]
fn naming_a_computed_node_is_refused() {
    let (plan, [.., root]) = two_input_plan();
    let _ = plan.emit_rust("forward", [(root, "bid")]);
}

#[test]
#[should_panic(expected = "`bid` names node 1, which is not an input this plan schedules")]
fn naming_a_leaf_is_refused() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2], [0.0; 2]));
    let leaf = tape.leaf(Tensor::new([2], [0.0; 2]));
    let (root, leaf) = ((x * leaf).symbol(), leaf.symbol());
    let plan = tape.into_network().entry([root]).lower(Numerics::Fast);
    let _ = plan.emit_rust("forward", [(leaf, "bid")]);
}

#[test]
#[should_panic(expected = "`bid` names node 1, which is not an input this plan schedules")]
fn naming_an_unscheduled_input_is_refused() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2], [0.0; 2]));
    let unread = tape.input(Tensor::new([2], [0.0; 2])).symbol();
    let root = (x * x).symbol();
    let plan = tape.into_network().entry([root]).lower(Numerics::Fast);
    let _ = plan.emit_rust("forward", [(unread, "bid")]);
}

#[test]
#[should_panic(expected = "the input at node 0 is named twice")]
fn naming_an_input_twice_is_refused() {
    let (plan, [x, ..]) = two_input_plan();
    let _ = plan.emit_rust("forward", [(x, "bid"), (x, "ask")]);
}

#[test]
#[should_panic(expected = "`bid` names two arguments")]
fn a_name_given_to_two_inputs_is_refused() {
    let (plan, [x, _, y, _]) = two_input_plan();
    let _ = plan.emit_rust("forward", [(x, "bid"), (y, "bid")]);
}

#[test]
fn a_given_value_is_an_argument_and_nothing_upstream_of_it_is_written() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let first = tape.parameter(Tensor::new([3, 4], [0.0; 12]));
    let second = tape.parameter(Tensor::new([4, 5], [0.0; 20]));
    let hidden = x.matmul(first).tanh();
    let output = hidden.matmul(second).symbol();
    let hidden = hidden.symbol();
    let network = tape.into_network();
    let slice = network
        .entry([output])
        .given([hidden])
        .lower(Numerics::Exact);
    let text = emitted_with(&slice, &[(hidden, "hidden")]);

    assert!(text.contains("/// - `hidden`: node 4, shaped `[2, 4]`.\n"));
    assert!(text.contains(
        "    sources: &topos::Sources<E>,\n    \
         hidden: &[E; 8],\n\
         ) -> [E; 10] {\n    \
         let input_4 = hidden;\n"
    ));
    for node in slice.nodes() {
        assert!(text.contains(&format!("    // {}\n", node.spec_line())));
    }
    // The input, the first weights, and the first product are upstream
    // of the given.
    for node in network
        .nodes()
        .filter(|node| [0, 1, 3].contains(&node.symbol().index()))
    {
        assert!(!text.contains(&node.spec_line()));
    }
    assert!(!text.contains("tanh"));
    assert!(!text.contains("input_0"));
}

#[test]
fn a_given_value_is_ordered_by_the_list() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let weights = tape.parameter(Tensor::new([3, 2], [0.0; 6]));
    let hidden = x.tanh();
    let mask = tape.input(Tensor::new([2, 2], [0.0; 4]));
    let output = (hidden.matmul(weights) + mask).symbol();
    let (hidden, mask) = (hidden.symbol(), mask.symbol());
    let slice = tape
        .into_network()
        .entry([output])
        .given([hidden])
        .lower(Numerics::Exact);
    let plain = emitted(&slice);
    assert_eq!(signature_names(&plain), ["input_2", "input_3"]);

    let text = emitted_with(&slice, &[(mask, "mask"), (hidden, "hidden")]);
    assert_eq!(signature_names(&text), ["mask", "hidden"]);
    assert_eq!(
        argument_bindings(&text),
        ["let input_3 = mask;", "let input_2 = hidden;"]
    );
    assert_eq!(body(&text), body(&plain));
}

#[test]
fn a_slice_emits_the_text_of_the_same_function_recorded_over_an_input() {
    // The run suite proves functions over recorded inputs bit for bit,
    // so equal text carries that proof to a slice.
    let head = |tape: &Tape<f64>, cut: bool| {
        let weights = tape.parameter(Tensor::new([3, 4], [0.5; 12]));
        let x = tape.input(Tensor::new([2, 3], [0.0; 6]));
        let hidden = if cut {
            x.exp()
        } else {
            tape.input(Tensor::new([2, 3], [0.0; 6]))
        };
        let output = (hidden.matmul(weights).tanh() + hidden.matmul(weights)).symbol();
        (hidden.symbol(), output)
    };
    for numerics in [Numerics::Exact, Numerics::Portable] {
        let tape = Tape::new();
        let (hidden, output) = head(&tape, true);
        let network = tape.into_network();
        let slice = network.entry([output]).given([hidden]).lower(numerics);

        let tape = Tape::new();
        let (input, output) = head(&tape, false);
        let network = tape.into_network();
        let recorded = network.entry([output]).lower(numerics);

        assert_eq!(
            emitted_with(&slice, &[(hidden, "hidden")]),
            emitted_with(&recorded, &[(input, "hidden")])
        );
    }
}

/// The volume of the smallest value that lives in a slot.
const SHARED: usize = OWN_LIMIT + 1;

/// Returns the plan indices of the tenants `text` binds to slot
/// `slot`, in order.
fn tenants(text: &str, slot: usize) -> Vec<usize> {
    let whole = format!("&mut slot_{slot};");
    let part = format!("slot_{slot}.first_chunk_mut::<");
    text.lines()
        .filter_map(|line| line.strip_prefix("    let value_")?.split_once(" = "))
        .filter(|(_, bound)| *bound == whole || bound.starts_with(&part))
        .map(|(node, _)| node.parse().expect("a value is named for its node"))
        .collect()
}

/// Returns the number of slots `text` declares.
fn slots(text: &str) -> usize {
    lines_containing(text, "    let mut slot_")
}

/// Returns the slot that `text` binds the value of node `index` to.
fn slot_of(text: &str, index: usize) -> usize {
    (0..slots(text))
        .find(|&slot| tenants(text, slot).contains(&index))
        .expect("the value is a tenant")
}

/// Returns the text of the sum of `x matmul w` for an input of `rows`
/// rows and one column: the product is node 2 and holds `rows`
/// elements.
fn summed_product(rows: usize) -> String {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([rows, 1], vec![0.0; rows]));
    let weights = tape.parameter(Tensor::new([1, 1], [0.0]));
    let root = x.matmul(weights).sum().symbol();
    emitted_root(&tape.into_network(), root)
}

/// Returns the text of the sum of `x matmul w matmul w matmul w
/// matmul w` for an input of `rows` rows and one column: the products
/// are nodes 2 to 5 and hold `rows` elements each.
fn product_chain(rows: usize) -> String {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([rows, 1], vec![0.0; rows]));
    let weights = tape.parameter(Tensor::new([1, 1], [0.0]));
    let products = x
        .matmul(weights)
        .matmul(weights)
        .matmul(weights)
        .matmul(weights);
    let root = products.sum().symbol();
    emitted_root(&tape.into_network(), root)
}

#[test]
fn a_value_at_the_limit_keeps_its_own_array() {
    let text = summed_product(OWN_LIMIT);
    assert!(text.contains(&format!(
        "    let mut value_2 = [E::zero(); {OWN_LIMIT}];\n"
    )));
    assert!(!text.contains("slot_"));
}

#[test]
fn a_value_over_the_limit_is_a_tenant() {
    let text = summed_product(SHARED);
    assert!(text.contains(&format!("    let mut slot_0 = [E::zero(); {SHARED}];\n")));
    assert!(text.contains("    let value_2 = &mut slot_0;\n"));
    assert!(!text.contains("let mut value_2"));
}

#[test]
fn a_large_result_is_never_a_tenant() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([SHARED, 1], vec![0.0; SHARED]));
    let weights = tape.parameter(Tensor::new([1, 1], [0.0]));
    let root = x.matmul(weights).symbol();
    let text = emitted_root(&tape.into_network(), root);
    assert!(text.contains(&format!("    let mut value_2 = [E::zero(); {SHARED}];\n")));
    assert!(!text.contains("slot_"));
}

#[test]
fn a_large_value_a_result_reshapes_is_returned_as_it_stands() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([SHARED, 1], vec![0.0; SHARED]));
    let weights = tape.parameter(Tensor::new([1, 1], [0.0]));
    let root = x.matmul(weights).reshape([SHARED]).symbol();
    let text = emitted_root(&tape.into_network(), root);
    assert!(text.contains(&format!("    let mut value_2 = [E::zero(); {SHARED}];\n")));
    assert!(!text.contains("slot_"));
    assert!(!text.contains("is a view: its elements are copied out"));
    assert!(text.ends_with("    value_2\n}\n"));
}

#[test]
fn a_chain_of_large_products_takes_turns_in_two_slots() {
    let text = product_chain(SHARED);
    assert_eq!(slots(&text), 2);
    assert_eq!(tenants(&text, 0), [2, 4]);
    assert_eq!(tenants(&text, 1), [3, 5]);
}

#[test]
fn the_slots_are_declared_between_the_sources_and_the_first_node() {
    let text = product_chain(SHARED);
    let stamp = text.find("sources.of(").expect("the sources are read");
    let first = text.find("let mut slot_0").expect("slot 0 is declared");
    let last = text.find("let mut slot_1").expect("slot 1 is declared");
    assert!(stamp < first);
    assert!(first < last);
    assert!(last < listing(&text, 0));
}

#[test]
fn a_tenant_smaller_than_its_slot_borrows_its_first_elements() {
    // Node 4 is twice as large as the products after it. Node 6 takes
    // its slot, and node 5, live beside it, opens one of its own size.
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([SHARED, 1], vec![0.0; SHARED]));
    let widening = tape.parameter(Tensor::new([1, 2], [0.0; 2]));
    let narrowing = tape.parameter(Tensor::new([2, 1], [0.0; 2]));
    let weights = tape.parameter(Tensor::new([1, 1], [0.0]));
    let wide = x.matmul(widening);
    let root = wide.matmul(narrowing).matmul(weights).sum().symbol();
    let text = emitted_root(&tape.into_network(), root);
    assert!(text.contains(&format!(
        "    let mut slot_0 = [E::zero(); {}];\n    let mut slot_1 = [E::zero(); {SHARED}];\n",
        2 * SHARED
    )));
    assert!(text.contains("    let value_4 = &mut slot_0;\n"));
    assert!(text.contains("    let value_5 = &mut slot_1;\n"));
    assert!(text.contains(&format!(
        "    let value_6 = slot_0.first_chunk_mut::<{SHARED}>()\
         .expect(\"the slot holds the value\");\n"
    )));
}

#[test]
fn a_kernel_takes_a_tenant_by_its_bare_name() {
    let text = product_chain(SHARED);
    assert!(text.contains("            value_2, [1, 1],\n"));
    assert!(text.contains("        ),\n        value_3,\n    );\n"));
    assert!(!text.contains("&value_"));
    assert!(!text.contains("&mut value_"));
}

#[test]
fn a_kernel_borrows_an_array_of_its_own() {
    let text = product_chain(OWN_LIMIT);
    assert!(text.contains("            &value_2, [1, 1],\n"));
    assert!(text.contains("        ),\n        &mut value_3,\n    );\n"));
}

/// Returns the text of the sum of one element padded with zeros to
/// `extent` elements, as node 1.
fn summed_pad(extent: usize) -> String {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([1], [0.0]));
    let root = x.pad(0, 0, extent).sum().symbol();
    emitted_root(&tape.into_network(), root)
}

#[test]
fn a_padded_tenant_is_cleared_where_it_is_bound() {
    let text = summed_pad(SHARED);
    assert!(text.contains(
        "    let value_1 = &mut slot_0;\n    \
         value_1.fill(E::zero());\n    \
         value_1[0] = input_0[0];\n"
    ));
}

#[test]
fn a_padded_array_of_its_own_is_not_cleared_again() {
    let text = summed_pad(OWN_LIMIT);
    assert!(text.contains(&format!(
        "    let mut value_1 = [E::zero(); {OWN_LIMIT}];\n    value_1[0] = input_0[0];\n"
    )));
    assert!(!text.contains(".fill("));
}

#[test]
fn only_a_padded_tenant_is_cleared() {
    assert!(!product_chain(SHARED).contains(".fill("));
}

#[test]
fn a_tenant_a_result_views_keeps_its_slot_to_the_end() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([SHARED, 2], vec![0.0; 2 * SHARED]));
    let weights = tape.parameter(Tensor::new([2, 2], [0.0; 4]));
    let product = x.matmul(weights);
    let transposed = product.transpose().symbol();
    let later = product.matmul(weights).matmul(weights).matmul(weights);
    let total = later.sum().symbol();
    let network = tape.into_network();
    let text = emitted(&network.entry([transposed, total]).lower(Numerics::Fast));
    let copy = text
        .find("    // Result 3 is a view: its elements are copied out.\n")
        .expect("the transpose is copied out");
    assert!(copy > listing(&text, 7));
    assert!(text[copy..].contains("= value_2[index_0 + index_1 * 2];"));
    assert!(text.ends_with("    (value_3, value_7)\n}\n"));
    assert_eq!(tenants(&text, slot_of(&text, 2)), [2]);
    // The products after it do share, so the slot was worth taking.
    assert_eq!(slot_of(&text, 4), slot_of(&text, 6));
}

#[test]
fn a_tenant_read_by_a_deferred_chain_is_live_until_the_chain_is_consumed() {
    // Node 3 reads node 2 and writes no statement. The loop of node 8
    // computes it, after the three products in between.
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([SHARED, 1], vec![0.0; SHARED]));
    let weights = tape.parameter(Tensor::new([1, 1], [0.0]));
    let deferred = x.matmul(weights).tanh();
    let later = x.matmul(weights).matmul(weights).matmul(weights);
    let root = (deferred + later).sum().symbol();
    let text = emitted_exact(&tape.into_network(), root);
    assert!(
        text[listing(&text, 8)..]
            .contains("total = total + (value_2[index].tanh() + value_6[index]).promote();")
    );
    assert_eq!(tenants(&text, slot_of(&text, 2)), [2]);
    assert_eq!(slot_of(&text, 4), slot_of(&text, 6));
}

#[test]
fn a_scattered_tenant_takes_the_totals_at_the_end_of_a_bare_block() {
    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(Tensor::new([2, SHARED], vec![0.0; 2 * SHARED]));
    let selection = tape.leaf(Tensor::selection([1, 3], 4, 1.0));
    let root = rows.scatter(selection).sum().symbol();
    let text = emitted_root(&tape.into_network(), root);
    let volume = 4 * SHARED;
    assert!(text.contains(&format!(
        "    let selection_1 = &indices[0..2];\n    \
         let value_2 = &mut slot_0;\n    \
         {{\n        \
         let mut totals: [E::Accumulator; {volume}] = \
         std::array::from_fn(|_| E::zero().promote());\n"
    )));
    assert!(text.contains(
        "        for (element, total) in value_2.iter_mut().zip(&totals) {\n            \
         *element = E::demote(total.clone());\n        \
         }\n    \
         }\n"
    ));
    assert!(!text.contains("totals.map(E::demote)"));
    assert!(text.contains(&format!(
        " A scatter holds up to {volume} accumulators as well while it runs.\n"
    )));
}

/// Returns the line of the documentation of `text` that states what a
/// call keeps on its stack.
fn footprint(text: &str) -> &str {
    text.lines()
        .find_map(|line| line.strip_prefix("/// A call keeps "))
        .expect("the text states its footprint")
}

#[test]
fn a_function_without_arrays_states_an_empty_footprint() {
    let tape: Tape<f64> = Tape::new();
    let _ = tape.input(Tensor::new([2], [0.0; 2]));
    let network = tape.into_network();
    let plan = network
        .entry(std::iter::empty::<Symbol>())
        .lower(Numerics::Fast);
    assert_eq!(footprint(&emitted(&plan)), "no array on its stack.");
}

#[test]
fn the_footprint_counts_the_elements_of_own_arrays() {
    let doubled = |extent: usize| {
        let tape: Tape<f64> = Tape::new();
        let x = tape.input(Tensor::new([extent], vec![0.0; extent]));
        let root = (x + x).symbol();
        emitted_root(&tape.into_network(), root)
    };
    assert_eq!(footprint(&doubled(1)), "1 element in arrays on its stack.");
    assert_eq!(footprint(&doubled(2)), "2 elements in arrays on its stack.");
}

#[test]
fn the_footprint_counts_the_slots_and_what_they_hold() {
    // The sum is one more element, in an array of its own.
    assert_eq!(
        footprint(&summed_product(SHARED)),
        format!(
            "{} elements in arrays on its stack, \
             {SHARED} of them in 1 slot that values share in turn.",
            SHARED + 1
        )
    );
    assert_eq!(
        footprint(&product_chain(SHARED)),
        format!(
            "{} elements in arrays on its stack, \
             {} of them in 2 slots that values share in turn.",
            2 * SHARED + 1,
            2 * SHARED
        )
    );
}

#[test]
fn the_footprint_counts_the_accumulators_of_the_largest_scatter() {
    let scattered = |vocabularies: &[usize]| {
        let tape: Tape<f64> = Tape::new();
        let rows = tape.input(Tensor::new([1, 1], [0.0]));
        let roots: Vec<Symbol> = vocabularies
            .iter()
            .map(|&vocabulary| {
                let selection = tape.leaf(Tensor::selection([0], vocabulary, 1.0));
                rows.scatter(selection).symbol()
            })
            .collect();
        emitted(&tape.into_network().entry(roots).lower(Numerics::Fast))
    };
    assert_eq!(
        footprint(&scattered(&[1])),
        "1 element in arrays on its stack. A scatter holds up to 1 accumulator as well while it runs."
    );
    assert_eq!(
        footprint(&scattered(&[2, 5, 3])),
        "10 elements in arrays on its stack. \
         A scatter holds up to 5 accumulators as well while it runs."
    );
}

#[test]
fn the_mutability_check_accepts_a_slot_a_value_borrows() {
    assert_every_mutable_binding_is_written(
        "let mut slot_0 = [E::zero(); 2];\nlet value_1 = &mut slot_0;\n",
    );
    assert_every_mutable_binding_is_written(
        "let mut slot_0 = [E::zero(); 2];\nlet value_1 = slot_0.first_chunk_mut::<1>();\n",
    );
}

#[test]
fn the_loop_index_check_reads_both_names_of_a_pair() {
    let unread = "    for (element, total) in pairs {\n        *element = x;\n    }\n";
    assert!(std::panic::catch_unwind(|| assert_every_loop_index_is_read(unread)).is_err());
    assert_every_loop_index_is_read(
        "    for (element, total) in pairs {\n        *element = total;\n    }\n",
    );
}
