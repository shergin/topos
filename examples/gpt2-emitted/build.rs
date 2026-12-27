//! Writes GPT-2's one-token decode step as three Rust functions, which
//! `src/main.rs` includes: `enter`, `block`, and `logits`. Each is a
//! slice of one recording. The model has twelve blocks of one
//! structure, so one `block`, written from the first, serves them all.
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
    let decoder = &step.decoder;
    let cache = &decoder.caches[0];
    let expectation = "the plan lowers to Rust and `OUT_DIR` is writable";
    step.entry_plan()
        .emit_rust_to_out_dir(
            "enter",
            [
                (decoder.token_row, "token_row"),
                (decoder.position, "position"),
            ],
        )
        .expect(expectation);
    // The list also sets the order of the arguments. `keys` and
    // `values` have one type, so a call that swapped them would still
    // compile.
    step.layer_plan(0)
        .emit_rust_to_out_dir(
            "block",
            [
                (decoder.streams[0], "stream"),
                (cache.keys, "keys"),
                (cache.values, "values"),
                (decoder.mask, "mask"),
            ],
        )
        .expect(expectation);
    step.logits_plan()
        .emit_rust_to_out_dir("logits", [(step.last_stream(), "stream")])
        .expect(expectation);
}
