//! Writes the model in `src/model.rs` out as three Rust functions,
//! which `src/main.rs` includes: `slow`, `fast`, and `whole`. All
//! three are cut from one recording.

#[path = "src/model.rs"]
mod model;

fn main() {
    let model = model::record();
    let expectation = "a perceptron lowers to Rust and `OUT_DIR` is writable";
    model
        .slow_plan()
        .emit_rust_to_out_dir("slow", [(model.slow_features, "slow_features")])
        .expect(expectation);
    // The list also sets the order of the arguments: what changes
    // rarely comes first, in `fast` as in `whole`.
    model
        .fast_plan()
        .emit_rust_to_out_dir(
            "fast",
            [
                (model.context, "context"),
                (model.event_features, "event_features"),
            ],
        )
        .expect(expectation);
    model
        .whole_plan()
        .emit_rust_to_out_dir(
            "whole",
            [
                (model.slow_features, "slow_features"),
                (model.event_features, "event_features"),
            ],
        )
        .expect(expectation);
}
