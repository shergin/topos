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

use topos::{EmitError, Tape, Tensor};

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

#[test]
fn a_reduction_is_unsupported() {
    let tape: Tape<f64> = Tape::new();
    let input = tape.input(Tensor::new([2, 3], [1.0, -2.0, 3.0, -4.0, 5.0, -6.0]));
    let total = (input * input).sum();
    let total = total.symbol();
    let network = tape.into_network();
    let plan = network.entry([total]).lower();
    let error = plan
        .emit_rust("total")
        .expect_err("a reduction does not lower to Rust");
    let EmitError::Unsupported { node, operation } = error else {
        panic!("a reduction is refused as unsupported, not {error:?}");
    };
    assert_eq!(node, 2, "the sum is the third node");
    assert_eq!(operation, network.node(total).name());
}

#[test]
#[should_panic(expected = "cannot name a Rust function")]
fn a_function_name_must_be_an_identifier() {
    let case = cases::scalars::<f64>();
    let _ = case.plan().emit_rust("not an identifier");
}
