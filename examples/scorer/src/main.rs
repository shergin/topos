//! Trains a small model in Rust, ships it as an ordinary Rust
//! function, and checks that a replay gives the same answers, bit for
//! bit, on every machine.
//!
//! The model is a scoring network: it reads 16 numbers, the features
//! of one request, and answers one number, the score. The program
//! trains it, packs the trained weights once, serves requests through
//! a function the build script wrote, computes every request again
//! through the plan, and compares a digest of all the scores with a
//! number pinned in this file.
//!
//! Two files carry the pattern:
//!
//! - `src/model.rs` defines the model, once, and the plan that serves
//!   it, with the `Portable` posture that fixes its bits.
//! - `build.rs` compiles that same file, records the model, and writes
//!   that plan out with `Plan::emit_rust_to_out_dir`. This file
//!   includes the result with `topos::include_emitted!`.
//!
//! Change a layer width in `src/model.rs` and the next `cargo run`
//! writes and compiles the new function, with no step to remember. Only
//! the pinned digest then needs a new value.
//!
//! The pattern has constraints:
//!
//! - The model file is compiled twice, into the build script and into
//!   this program, so it may use only `std`, `topos`, and crates also
//!   listed under `[build-dependencies]`.
//! - The structure of the model is fixed at build time. The weights are
//!   not: they are packed at run time, so retraining needs no rebuild.
//! - The generated file lives under `target/` and not in git, so a
//!   model change leaves no generated code to review.
//!   `examples/emit_rust.rs` makes the other trade: its generated file
//!   is checked in, and regenerating it is an explicit step.
//!
//! Run with:
//!
//! ```sh
//! cargo run --release -p topos-example-scorer
//! ```
//!
//! Sample output, abridged (Apple M1 Pro; the times vary by machine and
//! nothing else does):
//!
//! ```text
//! == 1. train ==
//!
//! after   0 steps: loss 0.448328
//! after 100 steps: loss 0.004163
//! ...
//! after 500 steps: loss 0.001321
//!
//! == 3. serve ==
//!
//! request 0: score -0.16209836, wanted -0.20486124
//! request 1: score  0.13236986, wanted  0.17992987
//! ...
//!
//! == 4. replay ==
//!
//!     served here         0x4795814b1e76c659
//!     pinned in source    0x4795814b1e76c659
//!
//! == 5. time a call ==
//!
//!     `Plan::forward`        2599 ns
//!     emitted `score`         160 ns
//! ```

mod model;

/// The function the build script wrote, kept in a module of its own
/// so its name cannot clash with this file's.
mod emitted {
    topos::include_emitted!("score");
}

use std::hint::black_box;
use std::time::{Duration, Instant};

use topos::{Parameters, Tensor};

use model::{BATCH_LEN, FEATURE_LEN, Model, SIZES};

/// How many training steps are taken, each over the whole data set.
const STEP_COUNT: usize = 500;

/// How many steps pass between two printed losses.
const CHECKPOINT: usize = 100;

/// How far one training step moves the weights.
const LEARNING_RATE: f32 = 0.25;

/// The seed of the training samples.
const TRAINING_SEED: u64 = 1;

/// The seed of the requests, which training never sees.
const REQUEST_SEED: u64 = 2;

/// How many requests are served and replayed.
const REQUEST_COUNT: usize = 1000;

/// How many served scores are printed.
const PRINTED_COUNT: usize = 4;

/// The digest of the bits of every served score, the same in every
/// build and on every machine. A change to the model, the training, or
/// the crate's own arithmetic changes it, and is then a decision to
/// record here.
const PINNED_DIGEST: u64 = 0x4795_814b_1e76_c659;

/// How long each timing loop runs before it starts measuring.
const WARM_UP: Duration = Duration::from_millis(300);

/// How long one timed batch of calls should last at least.
const BATCH_TARGET: Duration = Duration::from_millis(2);

/// How many timed batches each measurement takes the median over.
const BATCH_COUNT: usize = 101;

/// A deterministic stream of numbers: a 64-bit linear congruential
/// generator, enough to scatter samples and nothing more.
struct Generator(u64);

impl Generator {
    /// Returns the next number, between -1 and 1. Its 24 bits fit an
    /// `f32` exactly, so nothing here rounds.
    fn number(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / 8_388_608.0 - 1.0
    }

    /// Returns the features of one sample or request.
    fn features(&mut self) -> [f32; FEATURE_LEN] {
        std::array::from_fn(|_| self.number())
    }
}

/// Returns the answer the model should learn for `features`: a
/// weighted sum of them, bent by a cubic.
///
/// It uses only additions, subtractions, and multiplications, which
/// every machine rounds the same way; `f32::sin` and its kind come
/// from the platform and may not.
fn wanted(features: &[f32; FEATURE_LEN]) -> f32 {
    let sum: f32 = features
        .iter()
        .enumerate()
        .map(|(index, feature)| (index % 5) as f32 * 0.125 * feature - 0.25 * feature)
        .sum();
    sum - 0.25 * sum * sum * sum
}

fn main() {
    let model = model::record();

    banner("1. train");
    let parameters = train(&model);

    banner("2. pack the weights");
    let plan = model.serving_plan();
    let sources = plan.sources(&parameters);
    println!("A plan is the schedule a run follows: which operations, in which order.");
    println!(
        "This one computes the score of one request in {} steps. It was made with",
        plan.nodes().count()
    );
    println!("the `Portable` posture. A posture says how far a result may depart from");
    println!("the plain reference arithmetic; `Portable` allows the crate's own fast");
    println!("`tanh`, and still promises the same bits in every build and on every");
    println!("machine. `src/model.rs` chooses it once, for this program and for the");
    println!("build script, so the two cannot disagree.\n");
    println!(
        "The trained weights were copied once into one block of {} numbers,",
        sources.of(plan.fingerprint()).len()
    );
    println!("stamped with a hash of the plan's structure. Retraining means packing");
    println!("again, not building again.");

    banner("3. serve");
    println!("The build script wrote the same plan as a Rust function, and this program");
    println!(
        "was compiled with it. {REQUEST_COUNT} requests the training never saw, one call each:\n"
    );
    let mut generator = Generator(REQUEST_SEED);
    let requests: Vec<[f32; FEATURE_LEN]> =
        (0..REQUEST_COUNT).map(|_| generator.features()).collect();
    let scores: Vec<f32> = requests
        .iter()
        .map(|features| {
            let [score] = emitted::score(&sources, features);
            score
        })
        .collect();
    for (index, (features, score)) in requests.iter().zip(&scores).take(PRINTED_COUNT).enumerate() {
        println!(
            "request {index}: score {score:>11.8}, wanted {:>11.8}",
            wanted(features)
        );
    }

    banner("4. replay");
    for (index, (features, score)) in requests.iter().zip(&scores).enumerate() {
        let input = Tensor::new([1, FEATURE_LEN], features.to_vec());
        let run = plan.forward(&parameters, [(model.features, input)]);
        let replayed = run.of(model.score).to_vec()[0];
        assert_eq!(
            score.to_bits(),
            replayed.to_bits(),
            "request {index}: the function answered {score}, the replay {replayed}"
        );
    }
    println!(
        "All {REQUEST_COUNT} requests were computed again by `Plan::forward`, which walks the"
    );
    println!("plan step by step instead of calling the compiled function. Every score");
    println!("came back with identical bits.\n");
    let digest = digest(&scores);
    println!("The digest, one 64-bit number computed from the bits of all the scores:\n");
    println!("    served here         {digest:#018x}");
    println!("    pinned in source    {PINNED_DIGEST:#018x}\n");
    assert_eq!(
        digest, PINNED_DIGEST,
        "the served scores differ from the ones this example was published with"
    );
    println!("They match. One flipped bit in one score would change the digest, so this");
    println!(
        "build trained the model and served all {REQUEST_COUNT} scores to the same bits as the"
    );
    println!("build the pinned number was taken from. `Portable` promises that on every");
    println!("machine, and the project's CI checks it by running this program on x86");
    println!("Linux and on Apple Silicon against the same number.");

    banner("5. time a call");
    let features = requests[0];
    let function_time = nanoseconds_per_call(|| {
        black_box(emitted::score(black_box(&sources), black_box(&features)));
    });
    let plan_time = nanoseconds_per_call(|| {
        let input = Tensor::new([1, FEATURE_LEN], black_box(&features).to_vec());
        let run = plan.forward(black_box(&parameters), [(model.features, input)]);
        black_box(run.of(model.score).iter().next());
    });
    println!("On this machine, in this build, the median time of one call:\n");
    println!("    `Plan::forward`     {plan_time:>7.0} ns");
    println!("    emitted `score`     {function_time:>7.0} ns\n");
    println!("The bits are the same everywhere; the times are not.");
}

/// Trains the model and returns the trained weights.
///
/// Every run here is `Network::forward`, which is always exact, and
/// the arithmetic of the update happens outside any `Numerics` scope,
/// which is exact too. The weights are therefore the same bits in
/// every build and on every machine.
fn train(model: &Model) -> Parameters<f32> {
    let mut generator = Generator(TRAINING_SEED);
    let samples: Vec<[f32; FEATURE_LEN]> = (0..BATCH_LEN).map(|_| generator.features()).collect();
    let targets: Vec<f32> = samples.iter().map(wanted).collect();
    let batch = Tensor::new([BATCH_LEN, FEATURE_LEN], samples.concat());
    let targets = Tensor::new([BATCH_LEN, 1], targets);

    println!("The model {SIZES:?} reads {FEATURE_LEN} numbers, the features of one request,");
    println!("and answers one number, the score. It learns from {BATCH_LEN} samples whose right");
    println!("answers are known. The loss is how wrong it is on them: the mean of the");
    println!("squared errors. Each step moves every weight a little in the direction");
    println!("that lowers it.\n");

    let learning_rate = Tensor::from(LEARNING_RATE);
    let mut parameters = model.network.parameters();
    let mut checkpoint_loss = f32::INFINITY;
    for step in 0..=STEP_COUNT {
        let run = model.network.forward(
            &parameters,
            [
                (model.batch, batch.clone()),
                (model.targets, targets.clone()),
            ],
        );
        if step % CHECKPOINT == 0 {
            let loss = run.of(model.loss).scalar();
            println!("after {step:>3} steps: loss {loss:.6}");
            assert!(
                loss < checkpoint_loss,
                "the loss did not fall: {checkpoint_loss} before, {loss} after {step} steps"
            );
            checkpoint_loss = loss;
        }
        if step == STEP_COUNT {
            break;
        }
        let gradients = run.backward(model.loss).parameters(&parameters);
        parameters = parameters.step(&gradients, |weight, gradient| {
            weight.clone() - gradient.clone() * learning_rate.broadcast_like(gradient)
        });
    }
    parameters
}

/// Returns the FNV-1a hash of the bits of `scores`, in order.
fn digest(scores: &[f32]) -> u64 {
    scores
        .iter()
        .flat_map(|score| score.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// Prints a section heading.
fn banner(title: &str) {
    println!("\n== {title} ==\n");
}

/// Returns the time one call of `call` takes, in nanoseconds: the
/// median over [`BATCH_COUNT`] batches of the mean call time in a
/// batch.
///
/// A batch runs long enough that the clock's resolution does not
/// matter, and the median keeps a batch interrupted by the operating
/// system from moving the figure.
fn nanoseconds_per_call(mut call: impl FnMut()) -> f64 {
    let started = Instant::now();
    while started.elapsed() < WARM_UP {
        call();
    }
    let mut time_batch = |batch_len: usize| {
        let started = Instant::now();
        for _ in 0..batch_len {
            call();
        }
        started.elapsed()
    };
    let mut batch_len = 1;
    while time_batch(batch_len) < BATCH_TARGET {
        batch_len *= 2;
    }
    let mut means: Vec<f64> = (0..BATCH_COUNT)
        .map(|_| time_batch(batch_len).as_secs_f64() * 1e9 / batch_len as f64)
        .collect();
    means.sort_by(f64::total_cmp);
    means[BATCH_COUNT / 2]
}
