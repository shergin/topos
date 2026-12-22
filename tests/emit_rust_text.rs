//! The text half of the Rust emission suite: every case's emitted
//! function is checked in under `tests/emitted/` and reviewed like
//! `describe` output, and this target holds the emitter to it.
//!
//! The checked-in files are read at run time rather than included, so
//! this target compiles before they exist. Setting `TOPOS_BLESS`
//! writes them instead of comparing; `emit_rust_run` then compiles
//! them and proves their results bitwise against the interpreter.

#[path = "emit_rust/cases.rs"]
mod cases;

use std::env;
use std::fs;
use std::path::PathBuf;

use topos::{EmitError, Network, Symbol, Tape, Tensor};

use cases::{Case, Literal};

/// Every case, by the name of its emitted function and file.
fn catalog<E: Literal>() -> Vec<(&'static str, Case<E>)> {
    vec![
        ("mlp_relu", cases::mlp_relu()),
        ("mlp_tanh_batch", cases::mlp_tanh_batch()),
        ("elementwise", cases::elementwise()),
        ("views", cases::views()),
        ("inputs_only", cases::inputs_only()),
        ("scalars", cases::scalars()),
        ("wide", cases::wide()),
        ("training", cases::training()),
        ("reductions", cases::reductions()),
        ("convolution", cases::convolution()),
        ("convolution_strided", cases::convolution_strided()),
        ("batched", cases::batched()),
        ("heads", cases::heads()),
    ]
}

/// Returns the path of the checked-in file for the function `name`.
fn emitted_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("emitted")
        .join(format!("{name}.rs"))
}

#[test]
fn emitted_text_matches_the_checked_in_files() {
    let bless = env::var_os("TOPOS_BLESS").is_some();
    let mut stale = Vec::new();
    for (name, case) in catalog::<f64>() {
        let text = case
            .plan()
            .emit_rust(name)
            .unwrap_or_else(|error| panic!("{name}: the plan does not emit: {error}"));
        let path = emitted_path(name);
        if bless {
            fs::create_dir_all(path.parent().expect("the path has a directory"))
                .expect("the emitted directory can be created");
            fs::write(&path, &text).expect("the emitted file can be written");
            continue;
        }
        let checked_in = fs::read_to_string(&path).unwrap_or_default();
        if checked_in != text {
            stale.push(path.display().to_string());
        }
    }
    assert!(
        stale.is_empty(),
        "the emitted text differs from the checked-in files {stale:?}; review the change \
         and bless it with `TOPOS_BLESS=1 cargo test --test emit_rust_text`"
    );
}

#[test]
fn emitted_text_is_independent_of_the_element() {
    for ((name, narrow), (_, wide)) in catalog::<f32>().into_iter().zip(catalog::<f64>()) {
        let narrow = narrow.plan().emit_rust(name).expect("the f32 plan emits");
        let wide = wide.plan().emit_rust(name).expect("the f64 plan emits");
        assert_eq!(
            narrow, wide,
            "{name}: the f32 and f64 plans emit different text"
        );
    }
}

#[test]
fn emitted_text_is_independent_of_the_numerics_posture() {
    for (name, case) in catalog::<f64>() {
        let fast = case.plan().emit_rust(name).expect("the plan emits");
        let exact = case
            .exact_plan()
            .emit_rust(name)
            .expect("the exact plan emits");
        assert_eq!(fast, exact, "{name}: the numerics posture changed the text");
    }
}

#[test]
fn recorded_gradients_are_returned() {
    for (name, case) in catalog::<f64>() {
        let Some(loss) = case.loss else {
            assert!(
                case.gradients.is_empty(),
                "{name}: gradients without a loss"
            );
            continue;
        };
        let text = case.plan().emit_rust(name).expect("the plan emits");
        let results = case.results();
        assert!(results.contains(&loss), "{name}: the loss is not returned");
        for &(_, gradient) in &case.gradients {
            assert!(
                results.contains(&gradient),
                "{name}: a gradient is not returned"
            );
            let line = format!("/// - node {}, shaped", gradient.index());
            assert!(text.contains(&line), "{name}: no returned `{line}`");
        }
    }
}

#[test]
fn emitted_signature_follows_the_entry() {
    for (name, case) in catalog::<f64>() {
        let text = case.plan().emit_rust(name).expect("the plan emits");
        let volume = |symbol| case.network.node(symbol).shape().volume();
        for &input in &case.inputs {
            let argument = format!("input_{}: &[E; {}],", input.index(), volume(input));
            assert!(text.contains(&argument), "{name}: no argument `{argument}`");
        }
        let arrays: Vec<String> = case
            .results()
            .into_iter()
            .map(|symbol| format!("[E; {}]", volume(symbol)))
            .collect();
        let returned = match arrays.as_slice() {
            [single] => single.clone(),
            several => format!("({})", several.join(", ")),
        };
        let signature_end = format!(") -> {returned} {{");
        assert!(
            text.contains(&signature_end),
            "{name}: the function does not return `{returned}`"
        );
    }
}

#[test]
fn emitted_text_follows_the_function_name() {
    let case = cases::scalars::<f64>();
    let plan = case.plan();
    let first = plan.emit_rust("first").expect("the plan emits");
    let second = plan.emit_rust("second").expect("the plan emits");
    assert!(first.contains("pub fn first<"));
    assert_eq!(first.replace("pub fn first<", "pub fn second<"), second);
}

/// Asserts that the plan over `results` refuses to emit at `node`,
/// naming the operation `network` records there.
fn assert_unsupported(network: &Network<f64>, results: &[Symbol], node: Symbol) {
    let plan = network.entry(results.iter().copied()).lower();
    let error = plan
        .emit_rust("unsupported")
        .expect_err("the plan records an operation Rust emission does not lower");
    let expected = network.node(node).name();
    let EmitError::Unsupported {
        node: index,
        operation,
    } = error
    else {
        panic!("{expected} is refused as unsupported, not {error:?}");
    };
    assert_eq!(index, node.index(), "{expected}: the refused node");
    assert_eq!(operation, expected);
}

#[test]
fn fold_gather_and_scatter_are_unsupported() {
    let tape: Tape<f64> = Tape::new();
    let signal = tape.input(cases::ramp::<f64>(&[2, 6], 1, 4.0));
    let folded = signal.unfold(1, 3, 3, 1).fold(1, 3, 3, 1, 6);
    let folded = folded.symbol();
    let network = tape.into_network();
    assert_unsupported(&network, &[folded], folded);

    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(cases::ramp::<f64>(&[4, 3], 2, 4.0));
    let selection = tape.input(Tensor::selection([0, 2], 4, 1.0));
    let gathered = table.gather(selection).symbol();
    let network = tape.into_network();
    assert_unsupported(&network, &[gathered], gathered);

    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(cases::ramp::<f64>(&[2, 3], 3, 4.0));
    let selection = tape.input(Tensor::selection([3, 1], 4, 1.0));
    let scattered = rows.scatter(selection).symbol();
    let network = tape.into_network();
    assert_unsupported(&network, &[scattered], scattered);
}

#[test]
#[should_panic(expected = "cannot name a Rust function")]
fn a_function_name_must_be_an_identifier() {
    let case = cases::scalars::<f64>();
    let _ = case.plan().emit_rust("not an identifier");
}
