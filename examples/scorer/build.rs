//! Writes the model in `src/model.rs` out as a Rust function named
//! `score`, which `src/main.rs` includes.

// The build script reads the serving half of the model only.
#[allow(dead_code)]
#[path = "src/model.rs"]
mod model;

fn main() {
    let model = model::record();
    model
        .serving_plan()
        .emit_rust_to_out_dir("score", [(model.features, "features")])
        .expect("a perceptron lowers to Rust and `OUT_DIR` is writable");
}
