//! Writes GPT-2's one-token decode step as three Rust functions, which
//! `src/main.rs` includes: `enter`, `block`, and `logits`. The model
//! has twelve blocks of one structure, so one `block` serves them all.
//! The two functions with matrix products are written twice, under
//! `Portable` and, as `block_fast` and `logits_fast`, under `Fast`.
//! Only the structure matters here: the checkpoint is never read at
//! build time.

#[allow(dead_code)]
#[path = "../gpt2/decode.rs"]
mod decode;
#[allow(dead_code)]
#[path = "../gpt2/model.rs"]
mod model;
// The build script leaves the model tree itself unread.
#[allow(dead_code)]
#[path = "src/step.rs"]
mod step;
#[allow(dead_code)]
#[path = "../gpt2/weights.rs"]
mod weights;

use topos::Numerics;

fn main() {
    // The shared model files sit outside this package, where Cargo
    // does not look for changes by itself.
    for path in [
        "../gpt2/decode.rs",
        "../gpt2/model.rs",
        "../gpt2/weights.rs",
        "src/step.rs",
        "build.rs",
    ] {
        println!("cargo::rerun-if-changed={path}");
    }
    let step = step::Step::record();
    let inputs = &step.inputs;
    let expectation = "the plan lowers to Rust and `OUT_DIR` is writable";
    step.entry_plan()
        .emit_rust_to_out_dir(
            "enter",
            [
                (inputs.token_row, "token_row"),
                (inputs.position, "position"),
            ],
        )
        .expect(expectation);
    for (numerics, block, logits) in [
        (Numerics::Portable, "block", "logits"),
        (Numerics::Fast, "block_fast", "logits_fast"),
    ] {
        step.layer_plan(0, numerics)
            .emit_rust_to_out_dir(
                block,
                [
                    (inputs.stream, "stream"),
                    (inputs.keys, "keys"),
                    (inputs.values, "values"),
                    (inputs.position, "position"),
                    (inputs.mask, "mask"),
                ],
            )
            .expect(expectation);
        step.logits_plan(numerics)
            .emit_rust_to_out_dir(logits, [(inputs.stream, "stream")])
            .expect(expectation);
    }
}
