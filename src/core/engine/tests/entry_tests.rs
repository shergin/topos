use crate::{Backend, Entry, Numerics, Tape, Tensor};

#[test]
fn interpret_evaluates_the_declared_closure_and_nothing_else() {
    // Two twins on one tape: interpreting the training entry skips the
    // sampling twin entirely, and a read of the dropped twin is loud.
    let tape: Tape<f64> = Tape::new();
    let weight = tape.parameter(2.0_f64);
    let training = (weight * weight).symbol();
    let sampling = (weight * 3.0).symbol();
    let weight = weight.symbol();
    let network = tape.into_network();
    let parameters = network.parameters();

    let run = network.entry([training]).interpret(&parameters, []);
    assert_eq!(run.of(training).scalar(), 4.0);

    let full = network.forward(&parameters, []);
    assert_eq!(full.of(sampling).scalar(), 6.0);
    assert_eq!(run.of(training).scalar(), full.of(training).scalar());
    assert_eq!(run.backward(training).of(weight).scalar(), 4.0);
}

#[test]
#[should_panic(expected = "not computed by this target-sliced run")]
fn reads_outside_the_entry_are_rejected() {
    let tape: Tape<f64> = Tape::new();
    let weight = tape.parameter(2.0_f64);
    let training = (weight * weight).symbol();
    let sampling = (weight * 3.0).symbol();
    let network = tape.into_network();
    let run = network
        .entry([training])
        .interpret(&network.parameters(), []);
    run.of(sampling);
}

#[test]
fn lower_matches_the_detached_compile() {
    let tape: Tape<f64> = Tape::new();
    let weight = tape.parameter(1.5_f64);
    let loss = (weight * weight).sum().symbol();
    let weight = weight.symbol();
    let network = tape.into_network();
    let parameters = network.parameters();

    let bound = network.entry([loss]).backward().lower(Numerics::Fast);
    let detached = network.compile(Entry::roots([loss]).backward(), Numerics::Fast);
    let bound_run = bound.forward(&parameters, []);
    let detached_run = detached.forward(&parameters, []);
    assert_eq!(bound_run.of(loss).scalar(), detached_run.of(loss).scalar());
    assert_eq!(
        bound_run.backward(loss).of(weight).scalar(),
        detached_run.backward(loss).of(weight).scalar()
    );
}

#[test]
fn a_detached_entry_survives_a_reopen() {
    let tape: Tape<f64> = Tape::new();
    let weight = tape.parameter(1.0_f64);
    let loss = (weight * weight).symbol();
    let network = tape.into_network();
    let entry = network.entry([loss]).into_entry();

    // Reopen, extend, reseal: the stored entry still lowers over the
    // grown spec's prefix.
    let tape = network.into_tape();
    let _late = tape.resolve(loss) * 2.0;
    let network = tape.into_network();
    let plan = network.compile(entry, Numerics::Fast);
    let run = plan.forward(&network.parameters(), []);
    assert_eq!(run.of(loss).scalar(), 1.0);
}

#[test]
fn interpret_answers_the_oracle_bits_and_consults_no_backend() {
    // The interpreter takes no posture and must stay exact even
    // inside a `Fast` scope. The product and the maps are
    // above the CPU backends' size thresholds, and the vector
    // kernels serve at any size, so a posture leaking into
    // `interpret` shows up both in the bits and in the tally.
    let payload = |rows: usize, columns: usize, seed: usize| {
        let elements: Vec<f32> = (0..rows * columns)
            .map(|index| ((index * 7919 + seed) % 2003) as f32 / 1001.5 - 1.0)
            .collect();
        Tensor::new([rows, columns], elements)
    };
    let tape: Tape<f32> = Tape::new();
    let inputs = tape.leaf(payload(64, 48, 1));
    let weights = tape.parameter(payload(48, 32, 2));
    let activated = inputs.matmul(weights).tanh();
    let exponentials = activated.exp();
    let log_probabilities = activated.log_softmax(1);
    let loss = (log_probabilities * exponentials).sum();
    let results = [
        activated.symbol(),
        exponentials.symbol(),
        log_probabilities.symbol(),
        loss.symbol(),
    ];
    let network = tape.into_network();
    let parameters = network.parameters();

    let oracle = network.forward(&parameters, []);
    let (run, services) = Backend::tallied(|| {
        Numerics::Fast.scope(|| network.entry(results).interpret(&parameters, []))
    });

    for symbol in results {
        let bits = |tensor: &Tensor<f32>| -> Vec<u32> {
            tensor.iter().map(|element| element.to_bits()).collect()
        };
        assert_eq!(bits(run.of(symbol)), bits(oracle.of(symbol)));
    }
    assert!(!services.is_empty());
    for service in &services {
        assert!(
            service.backend.is_none(),
            "a backend served the interpreter: {service:?}"
        );
    }
}
