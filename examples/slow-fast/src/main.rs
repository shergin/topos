//! Runs one model on two clocks: the part that reads slowly changing
//! numbers runs rarely, the part that reads each event runs on every
//! event, and together they give the same bits as the uncut model.
//!
//! Think of a price or a risk score computed again on every market
//! event. Some of the numbers it reads change about once a second,
//! others with each event. Computing the slow part again on every
//! event spends most of the time budget on an answer that has not
//! changed.
//!
//! The usual fix is to write two models and keep them in step by hand.
//! Here the model is written and recorded once, in `src/model.rs`, and
//! three plans are cut from that one recording:
//!
//! - `slow`: `entry([context])`, from the slow features to the
//!   context, a row of 64 numbers in the middle of the model;
//! - `fast`: `entry([score]).given([context])`, from a context and the
//!   event features to the score. `Entry::given` makes the plan start
//!   at the context: each run is handed it and computes only what
//!   follows;
//! - `whole`: `entry([score])`, the uncut model. A service would not
//!   call it. It is the reference the two halves must add up to.
//!
//! `build.rs` writes each plan out as a Rust function, and this file
//! includes the three with `topos::include_emitted!`. The program then
//! checks every event of a stream, bit for bit, and fails if one
//! differs. The times it prints are reported and never checked.
//!
//! Two things are left to the caller:
//!
//! - The program owns the context, so it decides when to compute it
//!   again. `fast` cannot tell an old context from a current one.
//! - The halves share one set of weights. When the weights change, pack
//!   the `Sources` of both and compute the context again.
//!
//! The weights are random and the model is not trained: the example is
//! about structure and time, and neither depends on what the weights
//! are. `examples/scorer` shows training and serving together.
//!
//! Run with:
//!
//! ```sh
//! cargo run --release -p topos-example-slow-fast
//! ```
//!
//! Sample output, abridged (Apple M1 Pro; the times vary by machine and
//! nothing else does):
//!
//! ```text
//! == 3. a stream of events ==
//!
//!     event   context from   slow, then fast         whole
//!         0   event      0        0.87035567    0.87035567
//!         1   event      0        1.05413091    1.05413091
//!        99   event      0        0.83151466    0.83151466
//!       100   event    100        0.79344237    0.79344237
//!
//! == 4. time a call ==
//!
//!              compiled function   `Plan::forward`
//!     whole                 1326              5111
//!     slow                  1151                 -
//!     fast                   167              2694
//! ```

mod model;

/// The functions the build script wrote, kept in a module of their own
/// so their names cannot clash with this file's.
mod emitted {
    topos::include_emitted!("slow");
    topos::include_emitted!("fast");
    topos::include_emitted!("whole");
}

use std::hint::black_box;
use std::time::{Duration, Instant};

use topos::{Opcode, Parameters, Plan, Sources, Symbol, Tensor};

use model::{CONTEXT_LEN, EVENT_LEN, FAST_SIZES, Model, SLOW_LEN, SLOW_SIZES};

/// The text of the emitted `fast`, to print its signature from.
const FAST_TEXT: &str = include_str!(concat!(env!("OUT_DIR"), "/fast.rs"));

/// Everything a call on the hot path may read: the weights, a context,
/// and the event features.
type HotPath = fn(&Sources<f32>, &[f32; CONTEXT_LEN], &[f32; EVENT_LEN]) -> [f32; 1];

/// The emitted `fast`, held to that type: this line stops compiling if
/// the function ever asks for more.
const FAST: HotPath = emitted::fast;

/// The seed of the stream of events.
const STREAM_SEED: u64 = 1;

/// How many events the stream has.
const EVENT_COUNT: usize = 1000;

/// How many events pass between two changes of the slow features.
const REFRESH_INTERVAL: usize = 100;

/// Which events are printed: the first two, and the two on either side
/// of the first refresh.
const PRINTED_EVENTS: [usize; 4] = [0, 1, REFRESH_INTERVAL - 1, REFRESH_INTERVAL];

/// How long each timing loop runs before it starts measuring.
const WARM_UP: Duration = Duration::from_millis(300);

/// How long one timed batch of calls should last at least.
const BATCH_TARGET: Duration = Duration::from_millis(2);

/// How many timed batches each measurement takes the median over.
const BATCH_COUNT: usize = 101;

/// A deterministic stream of numbers: a 64-bit linear congruential
/// generator, enough to scatter features and nothing more.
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

    /// Returns the next `LEN` numbers.
    fn features<const LEN: usize>(&mut self) -> [f32; LEN] {
        std::array::from_fn(|_| self.number())
    }
}

/// The three plans and the weights packed for each: what a function
/// call reads, and what `Plan::forward` reads.
struct Cuts {
    parameters: Parameters<f32>,
    slow_plan: Plan<f32>,
    fast_plan: Plan<f32>,
    whole_plan: Plan<f32>,
    slow_sources: Sources<f32>,
    fast_sources: Sources<f32>,
    whole_sources: Sources<f32>,
}

impl Cuts {
    fn new(model: &Model) -> Self {
        let parameters = model.network.parameters();
        let (slow_plan, fast_plan, whole_plan) =
            (model.slow_plan(), model.fast_plan(), model.whole_plan());
        Self {
            slow_sources: slow_plan.sources(&parameters),
            fast_sources: fast_plan.sources(&parameters),
            whole_sources: whole_plan.sources(&parameters),
            parameters,
            slow_plan,
            fast_plan,
            whole_plan,
        }
    }
}

fn main() {
    let model = model::record();
    let cuts = Cuts::new(&model);

    banner("1. one model, two clocks");
    println!("The model reads two sets of numbers and answers one number, the score:\n");
    println!("    {SLOW_LEN} slow features      change once every {REFRESH_INTERVAL} events");
    println!("    {EVENT_LEN:>2} event features     change on every event\n");
    println!("The slow features go through layers of widths {SLOW_SIZES:?}. What comes");
    println!(
        "out is the context: {CONTEXT_LEN} numbers that hold everything the rest of the model"
    );
    println!("needs to know about the slow features. The context and the event features");
    println!("then go through layers of widths {FAST_SIZES:?} to the score.\n");
    println!("The weights are random. Nothing here is trained, so the scores mean");
    println!("nothing; the example is about how the model is cut and what a call costs.");

    banner("2. three functions from one recording");
    describe_cuts(&model, &cuts);

    banner("3. a stream of events");
    run_stream(&model, &cuts);

    banner("4. time a call");
    time_calls(&model, &cuts);
}

/// Prints what each function computes, and checks that `fast` depends
/// on the slow features through the context alone.
fn describe_cuts(model: &Model, cuts: &Cuts) {
    let [slow_count, fast_count, whole_count] =
        [&cuts.slow_plan, &cuts.fast_plan, &cuts.whole_plan].map(|plan| plan.nodes().count());
    println!("The model was recorded once, as a list of steps. The build script cut three");
    println!("functions from that list, and this program was compiled with them:\n");
    println!("    slow     slow features -> context              {slow_count:>2} steps");
    println!("    fast     context, event features -> score      {fast_count:>2} steps");
    println!("    whole    slow and event features -> score      {whole_count:>2} steps\n");
    assert_eq!(
        slow_count + fast_count,
        whole_count + 1,
        "the halves share a step other than the context"
    );
    println!("The halves have one step in common, the context: `slow` computes it and");
    println!("`fast` is handed it. No other step is in both, and none is missing.\n");

    assert_eq!(cuts.fast_plan.givens(), [model.context]);
    // A plan lists a given as an input, because that is what it is to
    // the plan. The recorded inputs are the ones left without it.
    let recorded_inputs: Vec<Symbol> = cuts
        .fast_plan
        .nodes()
        .filter(|node| *node.opcode() == Opcode::Input)
        .map(|node| node.symbol())
        .filter(|symbol| !cuts.fast_plan.givens().contains(symbol))
        .collect();
    assert_eq!(recorded_inputs, [model.event_features]);
    let signature = FAST_TEXT
        .lines()
        .skip_while(|line| !line.starts_with("pub fn fast"))
        .take_while(|line| !line.starts_with("    let "));
    println!("This is the signature of the generated `fast`:\n");
    for line in signature {
        println!("    {}", line.trim_end_matches(" {"));
    }
    println!("\n`sources` is the block of weights. The slow features are not an argument,");
    println!("so `fast` has no way to read them.");
}

/// Scores every event through the halves and through the whole model,
/// and panics at the first bit that differs.
fn run_stream(model: &Model, cuts: &Cuts) {
    println!(
        "{EVENT_COUNT} events arrive. At every {REFRESH_INTERVAL}th the slow features change and `slow`"
    );
    println!("computes a new context; in between, `fast` reuses the last one. `whole`");
    println!("computes each score again from the features themselves:\n");
    println!("    event   context from   slow, then fast         whole");

    let mut generator = Generator(STREAM_SEED);
    let mut slow_features = [0.0; SLOW_LEN];
    let mut context = [0.0; CONTEXT_LEN];
    for event in 0..EVENT_COUNT {
        if event % REFRESH_INTERVAL == 0 {
            slow_features = generator.features();
            context = emitted::slow(&cuts.slow_sources, &slow_features);
            let run = cuts.slow_plan.forward(
                &cuts.parameters,
                [(model.slow_features, row(&slow_features))],
            );
            assert_same_bits(&context, run.of(model.context), "slow", event);
        }
        let event_features = generator.features();
        let score = FAST(&cuts.fast_sources, &context, &event_features);
        let reference = emitted::whole(&cuts.whole_sources, &slow_features, &event_features);
        if PRINTED_EVENTS.contains(&event) {
            println!(
                "    {event:>5}   event {:>6}   {:>15.8}   {:>11.8}",
                event - event % REFRESH_INTERVAL,
                score[0],
                reference[0]
            );
        }
        assert_eq!(
            score[0].to_bits(),
            reference[0].to_bits(),
            "event {event}: the halves answered {}, the whole model {}",
            score[0],
            reference[0]
        );

        let run = cuts.fast_plan.forward(
            &cuts.parameters,
            [
                (model.context, row(&context)),
                (model.event_features, row(&event_features)),
            ],
        );
        assert_same_bits(&score, run.of(model.score), "fast", event);
        let run = cuts.whole_plan.forward(
            &cuts.parameters,
            [
                (model.slow_features, row(&slow_features)),
                (model.event_features, row(&event_features)),
            ],
        );
        assert_same_bits(&reference, run.of(model.score), "whole", event);
    }

    println!("\nAll {EVENT_COUNT} pairs of scores have the same bits: not close, but the same");
    println!("number down to the last binary digit. So the two halves are not an");
    println!("approximation of the model. They are the model, run in two parts, and a");
    println!("score served by the halves can be checked later against the whole.\n");
    println!("Every call was also repeated with `Plan::forward`, which walks the steps");
    println!("one by one instead of calling a compiled function. Those bits match too.");
}

/// Times each function, and the plans behind `whole` and `fast`, on one
/// event. It reports and checks nothing.
fn time_calls(model: &Model, cuts: &Cuts) {
    let mut generator = Generator(STREAM_SEED);
    let slow_features: [f32; SLOW_LEN] = generator.features();
    let event_features: [f32; EVENT_LEN] = generator.features();
    let context = emitted::slow(&cuts.slow_sources, &slow_features);

    let whole_time = nanoseconds_per_call(|| {
        black_box(emitted::whole(
            black_box(&cuts.whole_sources),
            black_box(&slow_features),
            black_box(&event_features),
        ));
    });
    let slow_time = nanoseconds_per_call(|| {
        black_box(emitted::slow(
            black_box(&cuts.slow_sources),
            black_box(&slow_features),
        ));
    });
    let fast_time = nanoseconds_per_call(|| {
        black_box(FAST(
            black_box(&cuts.fast_sources),
            black_box(&context),
            black_box(&event_features),
        ));
    });
    let whole_plan_time = nanoseconds_per_call(|| {
        let feeds = [
            (model.slow_features, row(black_box(&slow_features))),
            (model.event_features, row(black_box(&event_features))),
        ];
        let run = cuts.whole_plan.forward(black_box(&cuts.parameters), feeds);
        black_box(run.of(model.score).iter().next());
    });
    let fast_plan_time = nanoseconds_per_call(|| {
        let feeds = [
            (model.context, row(black_box(&context))),
            (model.event_features, row(black_box(&event_features))),
        ];
        let run = cuts.fast_plan.forward(black_box(&cuts.parameters), feeds);
        black_box(run.of(model.score).iter().next());
    });

    println!("On this machine, in this build, the median time of one call, in");
    println!("nanoseconds:\n");
    println!("             compiled function   `Plan::forward`");
    println!("    whole    {whole_time:>17.0}   {whole_plan_time:>15.0}");
    println!("    slow     {slow_time:>17.0}                 -");
    println!("    fast     {fast_time:>17.0}   {fast_plan_time:>15.0}\n");
    println!("Without the cut, every event costs {whole_time:.0} ns. With it, an event costs");
    println!(
        "{fast_time:.0} ns, and one event in {REFRESH_INTERVAL} waits another {slow_time:.0} ns for a new"
    );
    println!("context, unless another thread computes it.\n");
    println!("The times vary by machine. The bits do not: the plans were made with the");
    println!("`Portable` posture, a setting that promises the same bits in every build");
    println!("and on every machine.");
}

/// Returns `values` as the one-row matrix a plan is fed.
fn row(values: &[f32]) -> Tensor<f32> {
    Tensor::new([1, values.len()], values.to_vec())
}

/// Panics unless the function `name` and its plan gave the same bits.
fn assert_same_bits(answer: &[f32], replayed: &Tensor<f32>, name: &str, event: usize) {
    let bits =
        |values: &[f32]| -> Vec<u32> { values.iter().map(|value| value.to_bits()).collect() };
    let replayed = replayed.to_vec();
    assert!(
        bits(answer) == bits(&replayed),
        "event {event}: `{name}` answered {answer:?}, its plan {replayed:?}"
    );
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
