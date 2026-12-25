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
#[path = "emit_rust/products.rs"]
mod products;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use topos::{EmitError, MapOperation, Network, Numerics, Opcode, OutDirError, Plan, Symbol, Tape};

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
        ("embedding", cases::embedding()),
        ("lookups", cases::lookups()),
        ("folds", cases::folds()),
        ("degenerate", cases::degenerate()),
        ("degenerate_lookups", cases::degenerate_lookups()),
        ("named", cases::named()),
    ]
}

/// Returns the names the function of the case `name` gives its
/// arguments. Every case but `named` keeps the generated ones.
fn arguments<E: Literal>(name: &str, case: &Case<E>) -> Vec<(Symbol, &'static str)> {
    if name != "named" {
        return Vec::new();
    }
    case.inputs
        .iter()
        .copied()
        .zip(["indices", "total"])
        .collect()
}

/// Returns the path of the checked-in file for the function `name`.
fn emitted_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("emitted")
        .join(format!("{name}.rs"))
}

/// Returns whether `case` records a map: an elementwise
/// transcendental, or a `log_softmax` or `logsumexp`, which `softmax`
/// composes. Only these tell the two emitted readings apart.
fn has_maps<E: Literal>(case: &Case<E>) -> bool {
    case.exact_plan().nodes().any(|node| {
        matches!(
            node.opcode(),
            Opcode::Map { .. } | Opcode::LogSoftmax { .. } | Opcode::LogSumExp { .. }
        )
    })
}

/// Returns the name of the function emitted from the `Portable` plan
/// of the case `name`.
fn portable_name(name: &str) -> String {
    format!("{name}_portable")
}

/// Returns the checked-in functions of `case`: its `Exact` text under
/// `name`, and, for a case with maps, its `Portable` text under
/// `name_portable`.
fn emitted_files<E: Literal>(name: &str, case: &Case<E>) -> Vec<(String, String)> {
    let emit = |plan: Plan<E>, function: &str| {
        plan.emit_rust(function, arguments(name, case))
            .unwrap_or_else(|error| panic!("{function}: the plan does not emit: {error}"))
    };
    let mut files = vec![(name.to_string(), emit(case.exact_plan(), name))];
    if has_maps(case) {
        let portable = portable_name(name);
        let text = emit(case.portable_plan(), &portable);
        files.push((portable, text));
    }
    files
}

/// Returns `text`, written from a `Portable` plan, with its first line
/// naming `Numerics::Exact` instead.
fn headed_exact(text: &str) -> String {
    let (header, body) = text.split_once('\n').expect("the text has a first line");
    assert!(header.contains("`Numerics::Portable`"), "{header}");
    let header = header.replace("`Numerics::Portable`", "`Numerics::Exact`");
    format!("{header}\n{body}")
}

/// Returns `text` with every `fast` reading of a map spelled as the
/// element's exact method.
fn exact_spelling(text: &str) -> String {
    [
        (MapOperation::Exp, "exp"),
        (MapOperation::Ln, "ln"),
        (MapOperation::Sqrt, "sqrt"),
        (MapOperation::Tanh, "tanh"),
        (MapOperation::Sin, "sin"),
        (MapOperation::Cos, "cos"),
        (MapOperation::Log1p, "log1p"),
        (MapOperation::Expm1, "expm1"),
        (MapOperation::Erf, "erf"),
        (MapOperation::ErfDerivative, "erf_derivative"),
    ]
    .into_iter()
    .fold(text.to_string(), |text, (operation, method)| {
        text.replace(
            &format!("fast(topos::MapOperation::{operation:?})"),
            &format!("{method}()"),
        )
    })
}

#[test]
fn emitted_text_matches_the_checked_in_files() {
    let bless = env::var_os("TOPOS_BLESS").is_some();
    let mut stale = Vec::new();
    for (name, case) in catalog::<f64>() {
        for (file, text) in emitted_files(name, &case) {
            let path = emitted_path(&file);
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
    }
    assert!(
        stale.is_empty(),
        "the emitted text differs from the checked-in files {stale:?}; review the change \
         and bless it with `TOPOS_BLESS=1 cargo test --test emit_rust_text`"
    );
}

#[test]
fn no_portable_file_is_checked_in_for_a_case_without_maps() {
    for (name, case) in catalog::<f64>() {
        if has_maps(&case) {
            continue;
        }
        let path = emitted_path(&portable_name(name));
        assert!(!path.exists(), "{name} has no maps, yet {path:?} exists");
    }
}

#[test]
fn emitted_text_is_independent_of_the_element() {
    for ((name, narrow), (_, wide)) in catalog::<f32>().into_iter().zip(catalog::<f64>()) {
        let narrow = emitted_files(name, &narrow);
        let wide = emitted_files(name, &wide);
        assert_eq!(
            narrow.len(),
            wide.len(),
            "{name}: the element changed the files"
        );
        for ((file, narrow), (_, wide)) in narrow.iter().zip(&wide) {
            assert_eq!(
                narrow, wide,
                "{file}: the f32 and f64 plans emit different text"
            );
        }
    }
}

#[test]
fn a_case_without_maps_differs_only_in_the_posture_it_states() {
    for (name, case) in catalog::<f64>() {
        if has_maps(&case) {
            continue;
        }
        let exact = case
            .exact_plan()
            .emit_rust(name, arguments(name, &case))
            .expect("the exact plan emits");
        let portable = case
            .portable_plan()
            .emit_rust(name, arguments(name, &case))
            .expect("the portable plan emits");
        assert_eq!(
            headed_exact(&portable),
            exact,
            "{name}: the posture changed more than the first line of a text without maps"
        );
    }
}

#[test]
fn a_portable_text_is_the_exact_text_with_its_header_and_fast_maps() {
    for (name, case) in catalog::<f64>() {
        if !has_maps(&case) {
            continue;
        }
        let exact = case
            .exact_plan()
            .emit_rust(name, arguments(name, &case))
            .expect("the exact plan emits");
        let portable = case
            .portable_plan()
            .emit_rust(name, arguments(name, &case))
            .expect("the portable plan emits");
        let portable = headed_exact(&portable);
        assert_ne!(
            portable, exact,
            "{name}: a case with maps reads alike in both readings"
        );
        assert!(
            !exact.contains("fast("),
            "{name}: the exact text reads a map fast"
        );
        assert_eq!(
            exact_spelling(&portable),
            exact,
            "{name}: the portable text differs from the exact one beyond its header and maps"
        );
    }
}

/// Returns the lines of `text`, written from a `Fast` plan, as a
/// `Portable` one spells them: another posture in the header, and each
/// offered product as the plain kernel call.
fn portable_spelling(text: &str) -> String {
    let mut lines = Vec::new();
    let mut task: Option<Vec<String>> = None;
    for line in text.lines() {
        let trimmed = line.trim_start();
        let indent = &line[..line.len() - trimmed.len()];
        if trimmed == "let task = || topos::GemmTask::new(" {
            task = Some(vec![
                format!("{indent}topos::reference::multiply_into("),
                format!("{indent}    &topos::GemmTask::new("),
            ]);
            continue;
        }
        let Some(call) = &mut task else {
            lines.push(line.replace("`Numerics::Fast`", "`Numerics::Portable`"));
            continue;
        };
        if trimmed == "}" {
            lines.append(call);
            task = None;
        } else if trimmed == ");" {
            call.push(format!("{indent}    ),"));
        } else if let Some(rest) = trimmed.strip_prefix("topos::reference::multiply_into(&task(), ")
        {
            let outer = &indent[4..];
            let product = rest.strip_suffix(");").expect("the call is one line");
            call.push(format!("{outer}    {product},"));
            call.push(format!("{outer});"));
        } else if !trimmed.starts_with("if !task().offer(topos::Numerics::Fast, ") {
            call.push(format!("    {line}"));
        }
    }
    lines.push(String::new());
    lines.join("\n")
}

#[test]
fn a_fast_plan_differs_from_a_portable_one_in_its_header_and_products() {
    for (name, case) in catalog::<f64>() {
        let emit = |numerics| {
            case.plan(numerics)
                .emit_rust(name, arguments(name, &case))
                .expect("the plan emits")
        };
        assert_eq!(
            portable_spelling(&emit(Numerics::Fast)),
            emit(Numerics::Portable),
            "{name}"
        );
    }
}

#[test]
fn the_fast_text_is_current() {
    const PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/products_fast.rs"
    );
    let (network, input, root) = products::record();
    let text = network
        .entry([root])
        .lower(Numerics::Fast)
        .emit_rust("products_fast", [(input, "input")])
        .expect("the plan emits");
    if env::var_os("TOPOS_BLESS").is_some() {
        fs::write(PATH, &text).expect("the file is writable");
    }
    assert!(
        fs::read_to_string(PATH).unwrap_or_default() == text,
        "{PATH} is stale; rewrite it with `TOPOS_BLESS=1`"
    );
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
        let text = case
            .exact_plan()
            .emit_rust(name, arguments(name, &case))
            .expect("the plan emits");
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
        let text = case
            .exact_plan()
            .emit_rust(name, arguments(name, &case))
            .expect("the plan emits");
        let volume = |symbol| case.network.node(symbol).shape().volume();
        for &input in &case.inputs {
            let argument_name = arguments(name, &case)
                .into_iter()
                .find(|&(symbol, _)| symbol == input)
                .map_or(format!("input_{}", input.index()), |(_, name)| {
                    name.to_string()
                });
            let argument = if case.selections.contains(&input) {
                let rows = case.network.node(input).shape().axes()[0];
                format!("{argument_name}: &[usize; {rows}],")
            } else {
                format!("{argument_name}: &[E; {}],", volume(input))
            };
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
    let plan = case.exact_plan();
    let first = plan.emit_rust("first", []).expect("the plan emits");
    let second = plan.emit_rust("second", []).expect("the plan emits");
    assert!(first.contains("pub fn first<"));
    assert_eq!(first.replace("pub fn first<", "pub fn second<"), second);
}

/// Returns why the plan over `results` refuses to emit.
fn refusal(network: &Network<f64>, results: &[Symbol]) -> EmitError {
    network
        .entry(results.iter().copied())
        .lower(Numerics::Fast)
        .emit_rust("refused", [])
        .expect_err("the plan has a shape Rust emission refuses")
}

#[test]
fn a_lookup_over_a_computed_selection_is_refused() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(cases::ramp::<f64>(&[4, 3], 1, 4.0));
    let selection = tape.leaf(cases::selection::<f64>(&[3, 0, 2], 4));
    let narrowed = selection.narrow(0, 1, 2);
    let gathered = table.gather(narrowed);
    let (narrowed, gathered) = (narrowed.symbol(), gathered.symbol());
    let network = tape.into_network();
    assert_eq!(
        refusal(&network, &[gathered]),
        EmitError::SelectionSource {
            node: gathered.index(),
            selection: narrowed.index(),
        }
    );

    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(cases::ramp::<f64>(&[2, 3], 2, 4.0));
    let selection = tape.leaf(cases::selection::<f64>(&[3, 0, 2], 4));
    let narrowed = selection.narrow(0, 1, 2);
    let scattered = rows.scatter(narrowed);
    let (narrowed, scattered) = (narrowed.symbol(), scattered.symbol());
    let network = tape.into_network();
    assert_eq!(
        refusal(&network, &[scattered]),
        EmitError::SelectionSource {
            node: scattered.index(),
            selection: narrowed.index(),
        }
    );
}

#[test]
fn an_input_read_as_a_selection_and_for_its_elements_is_refused() {
    let tape: Tape<f64> = Tape::new();
    let tokens = tape.input(cases::selection::<f64>(&[1, 3], 4));
    let table = tape.parameter(cases::ramp::<f64>(&[4, 3], 1, 4.0));
    let gathered = table.gather(tokens);
    let dense = tokens.matmul(table);
    let results = [gathered.symbol(), dense.symbol()];
    let tokens = tokens.symbol();
    let network = tape.into_network();
    assert_eq!(
        refusal(&network, &results),
        EmitError::SelectionElements {
            node: tokens.index(),
        }
    );
}

#[test]
#[should_panic(expected = "cannot name a Rust function")]
fn a_function_name_must_be_an_identifier() {
    let case = cases::scalars::<f64>();
    let _ = case.exact_plan().emit_rust("not an identifier", []);
}

#[test]
fn a_plan_that_does_not_lower_is_refused_before_out_dir_is_read() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(cases::ramp::<f64>(&[4, 3], 1, 4.0));
    let selection = tape.leaf(cases::selection::<f64>(&[3, 0, 2], 4));
    let gathered = table.gather(selection.narrow(0, 1, 2)).symbol();
    let network = tape.into_network();
    let error = network
        .entry([gathered])
        .lower(Numerics::Fast)
        .emit_rust_to_out_dir("refused", [])
        .expect_err("the plan has a shape Rust emission refuses");
    assert!(
        matches!(error, OutDirError::Emit(EmitError::SelectionSource { .. })),
        "{error:?}"
    );
}

#[test]
fn writing_outside_a_build_script_is_refused() {
    // Cargo sets `OUT_DIR` for a test only when its package has a
    // build script, and this one has none. When the shell that started
    // Cargo exports one anyway, the test runs again without it in a
    // process of its own, since this process shares its environment
    // with other tests.
    if env::var_os("OUT_DIR").is_some() {
        let executable = env::current_exe().expect("the test knows its executable");
        let status = Command::new(executable)
            .args(["--exact", "writing_outside_a_build_script_is_refused"])
            .env_remove("OUT_DIR")
            .status()
            .expect("the test executable runs");
        assert!(status.success());
        return;
    }
    let case = cases::scalars::<f64>();
    let error = case
        .exact_plan()
        .emit_rust_to_out_dir("scalars", [])
        .expect_err("`OUT_DIR` is not set for this test");
    assert!(matches!(error, OutDirError::Unset), "{error:?}");
}
