//! The `Fast` half of the Rust emission suite: a function emitted from
//! a `Fast` plan offers its matrix products to the backends the build
//! compiled in, so it is held to an envelope around the reference bits
//! and to the backend that serves it, not to fixed bits.
//!
//! `tests/emit_rust_text.rs` pins the function's text and rewrites it
//! under `TOPOS_BLESS=1`.

use topos::compiler::{Formula, Service};
use topos::{Backend, Numerics, Tensor};

use products::{ramp, record};

#[path = "emit_rust/products.rs"]
mod products;

/// Compiled from the checked-in text; a warning in it is an error.
#[deny(warnings)]
mod emitted {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/products_fast.rs"
    ));
}

#[test]
fn a_fast_function_reaches_the_backends_a_fast_run_reaches() {
    let (network, input, root) = record();
    let plan = network.entry([root]).lower(Numerics::Fast);
    let parameters = network.parameters();
    let sources = plan.sources(&parameters);
    let features: [f32; 256] = ramp(256).try_into().expect("the lengths agree");

    let (answer, services) = Backend::tallied(|| emitted::products_fast(&sources, &features));
    let feed = || [(input, Tensor::new([4, 64], features.to_vec()))];
    let (_, run_services) = Backend::tallied(|| plan.forward(&parameters, feed()));
    let gemms = |services: Vec<Service>| {
        services
            .into_iter()
            .filter(|service| service.formula == Formula::Gemm)
            .collect::<Vec<_>>()
    };
    assert_eq!(gemms(services), gemms(run_services));

    let exact = network.forward(&parameters, feed());
    for (answer, exact) in answer.iter().zip(exact.of(root).iter()) {
        assert!((answer - exact).abs() < 1e-4, "{answer} {exact}");
    }
}
