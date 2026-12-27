//! Runs GPT-2 (124M) compiled into the program as plain Rust functions,
//! and measures it in tokens per second against the same decode step
//! interpreted by `Plan::forward`.
//!
//! The build script records the one-token decode step of the `gpt2`
//! example once, slices the recording with `Entry::given`, and writes
//! the slices with `Plan::emit_rust`: one function for the way in, one
//! for a transformer block, one for the logits. The twelve blocks
//! differ in their weights and not in their structure, so the block
//! function is called twelve times with twelve packed `Sources`. A
//! block reads its key and value caches and returns the one row to add
//! to each; the caches belong to this program, which stores the rows.
//!
//! Three engines then generate from the same prompt, taking turns token
//! by token so that a change in the machine's load falls on all of them:
//!
//! - the plan under `Portable`, interpreted;
//! - the emitted functions, written under `Portable`. Run one after
//!   another, the slices must add up to the whole step: the same logits
//!   bit for bit, and this is asserted;
//! - the plan under `Fast`, interpreted, which may use the backends
//!   compiled in (`--features accelerate` or `simd`). In a build without
//!   them it computes what `Portable` does.
//!
//! A step's time covers the model and the handover of the key and
//! value caches, and leaves sampling and printing out.
//!
//! Run with:
//!
//! ```sh
//! cargo run --release -p topos-example-gpt2-emitted --features accelerate -- "prompt" 40
//! ```

#[path = "../../gpt2/decode.rs"]
mod decode;
/// The functions the build script wrote.
mod emitted {
    topos::include_emitted!("enter");
    topos::include_emitted!("block");
    topos::include_emitted!("logits");
}
#[allow(dead_code)]
#[path = "../../gpt2/model.rs"]
mod model;
mod step;
#[path = "../../gpt2/tokenizer.rs"]
mod tokenizer;
#[path = "../../gpt2/weights.rs"]
mod weights;

use std::env;
use std::time::{Duration, Instant};

use topos::{Numerics, Parameters, Plan, Sources, Tensor};

use decode::{MASK_LEN, mask_row};
use model::{CONTEXT_LEN, EMBED_DIM, VOCABULARY_LEN, load};
use step::Step;
use tokenizer::Tokenizer;
use weights::{Weights, cached_text};

/// The end-of-text token that opens generation.
const END_OF_TEXT: usize = 50256;

/// How many elements one layer's key or value cache holds.
const CACHE_LEN: usize = CONTEXT_LEN * EMBED_DIM;

type Cache = [f32; CACHE_LEN];

/// One way to run the decode step, holding its own caches.
trait Engine {
    /// Runs `token` at position `at` and returns the logits.
    fn step(&mut self, token: usize, at: usize) -> Vec<f32>;
}

/// One transformer block: its packed weights and its caches, which the
/// emitted function reads and this program owns.
struct Layer {
    sources: Sources<f32>,
    keys: Box<Cache>,
    values: Box<Cache>,
}

/// The functions compiled into this program.
struct Emitted<'model> {
    entry: Sources<f32>,
    layers: Vec<Layer>,
    logits: Sources<f32>,
    table: &'model [f32],
}

impl<'model> Emitted<'model> {
    fn new(step: &Step, parameters: &Parameters<f32>, table: &'model [f32]) -> Self {
        let layers = (0..step.gpt2.layers())
            .map(|layer| Layer {
                sources: step.layer_plan(layer).sources(parameters),
                keys: Box::new([0.0; CACHE_LEN]),
                values: Box::new([0.0; CACHE_LEN]),
            })
            .collect();
        Self {
            entry: step.entry_plan().sources(parameters),
            layers,
            logits: step.logits_plan().sources(parameters),
            table,
        }
    }
}

impl Engine for Emitted<'_> {
    fn step(&mut self, token: usize, at: usize) -> Vec<f32> {
        let row = embedded(self.table, token)
            .try_into()
            .expect("a table row is one embedding");
        let mask = mask_row(at);
        let mut stream = emitted::enter(&self.entry, row, &[at]);
        for layer in &mut self.layers {
            let (output, key, value) =
                emitted::block(&layer.sources, &mask, &layer.keys, &layer.values, &stream);
            store(&mut *layer.keys, at, &key);
            store(&mut *layer.values, at, &value);
            stream = output;
        }
        emitted::logits(&self.logits, &stream).to_vec()
    }
}

/// Writes `row` as row `at` of `cache`.
fn store(cache: &mut [f32], at: usize, row: &[f32]) {
    cache[at * EMBED_DIM..][..EMBED_DIM].copy_from_slice(row);
}

/// A plan walked by the interpreter.
struct Interpreted<'model> {
    step: &'model Step,
    plan: Plan<f32>,
    parameters: &'model Parameters<f32>,
    table: &'model [f32],
    /// Every layer's key cache, then its value cache.
    caches: Vec<[Vec<f32>; 2]>,
}

impl<'model> Interpreted<'model> {
    fn new(
        step: &'model Step,
        numerics: Numerics,
        parameters: &'model Parameters<f32>,
        table: &'model [f32],
    ) -> Self {
        Self {
            step,
            plan: step.whole_plan(numerics),
            parameters,
            table,
            caches: vec![[vec![0.0; CACHE_LEN], vec![0.0; CACHE_LEN]]; step.gpt2.layers()],
        }
    }
}

impl Engine for Interpreted<'_> {
    fn step(&mut self, token: usize, at: usize) -> Vec<f32> {
        let decoder = &self.step.decoder;
        let row = Tensor::new([1, EMBED_DIM], embedded(self.table, token).to_vec());
        let position = Tensor::selection(vec![at], CONTEXT_LEN, 1.0);
        let mask = Tensor::new([1, MASK_LEN], mask_row(at).to_vec());
        let fed = |cache: &Vec<f32>| Tensor::new([CONTEXT_LEN, EMBED_DIM], cache.clone());
        let feeds = decoder
            .caches
            .iter()
            .zip(&self.caches)
            .flat_map(|(symbols, [keys, values])| {
                [(symbols.keys, fed(keys)), (symbols.values, fed(values))]
            })
            .chain([
                (decoder.token_row, row),
                (decoder.position, position),
                (decoder.mask, mask),
            ]);
        let run = self.plan.forward(self.parameters, feeds);
        for (symbols, [keys, values]) in decoder.caches.iter().zip(&mut self.caches) {
            store(keys, at, &run.of(symbols.key).to_vec());
            store(values, at, &run.of(symbols.value).to_vec());
        }
        run.of(decoder.logits).to_vec()
    }
}

/// Returns the embedding of `token`: its row of the token table.
fn embedded(table: &[f32], token: usize) -> &[f32] {
    &table[token * EMBED_DIM..][..EMBED_DIM]
}

/// What one engine produced: every step's logits, the tokens it chose,
/// and the time of every step after the prompt.
struct Outcome {
    logits: Vec<Vec<f32>>,
    tokens: Vec<usize>,
    times: Vec<Duration>,
}

impl Outcome {
    /// Returns the generation speed at the median step, in tokens per
    /// second.
    fn speed(&self) -> f64 {
        1e3 / self.quantile(0.5)
    }

    /// Returns the time of the step at `fraction` of the way from the
    /// fastest to the slowest, in milliseconds.
    fn quantile(&self, fraction: f64) -> f64 {
        let mut times = self.times.clone();
        times.sort();
        let last = (times.len() - 1) as f64;
        times[(last * fraction) as usize].as_secs_f64() * 1e3
    }
}

/// Generates `count` tokens after `prompt` on every engine, the engines
/// taking turns step by step.
///
/// Each always takes its likeliest token, so that engines are compared
/// on the model and not on a sampler.
fn generate<const COUNT: usize>(
    engines: &mut [&mut dyn Engine; COUNT],
    prompt: &[usize],
    count: usize,
) -> [Outcome; COUNT] {
    let mut outcomes = std::array::from_fn(|_| Outcome {
        logits: Vec::new(),
        tokens: Vec::new(),
        times: Vec::new(),
    });
    for at in 0..prompt.len() + count {
        for (engine, outcome) in engines.iter_mut().zip(&mut outcomes) {
            let Some(&token) = prompt.get(at) else {
                let token = likeliest(outcome.logits.last().expect("the prompt is not empty"));
                outcome.tokens.push(token);
                let started = Instant::now();
                let logits = engine.step(token, at);
                outcome.times.push(started.elapsed());
                outcome.logits.push(logits);
                continue;
            };
            outcome.logits.push(engine.step(token, at));
        }
    }
    outcomes
}

/// Returns the token with the largest logit.
fn likeliest(logits: &[f32]) -> usize {
    (0..VOCABULARY_LEN)
        .max_by(|&left, &right| logits[left].total_cmp(&logits[right]))
        .expect("the vocabulary is not empty")
}

/// Returns whether two runs hold the same logits, bit for bit.
fn same_bits(left: &Outcome, right: &Outcome) -> bool {
    let bits = |outcome: &Outcome| -> Vec<u32> {
        outcome
            .logits
            .iter()
            .flatten()
            .map(|logit| logit.to_bits())
            .collect()
    };
    bits(left) == bits(right)
}

fn run(text: &str, count: usize) {
    let tokenizer = Tokenizer::new(&cached_text("vocab.json"), &cached_text("merges.txt"));
    let mut prompt = vec![END_OF_TEXT];
    prompt.extend(tokenizer.encode(text));
    assert!(count > 0, "at least one token has to be generated");
    assert!(
        prompt.len() + count <= CONTEXT_LEN,
        "prompt and generation must fit the {CONTEXT_LEN}-token context"
    );

    let step = Step::record();
    let parameters = load(&step.network.parameters(), &step.gpt2, &Weights::load());
    let table = parameters.of(step.gpt2.embeddings()).to_vec();

    let interpreted = |numerics| Interpreted::new(&step, numerics, &parameters, &table);
    let outcomes = generate(
        &mut [
            &mut interpreted(Numerics::Portable),
            &mut Emitted::new(&step, &parameters, &table),
            &mut interpreted(Numerics::Fast),
        ],
        &prompt,
        count,
    );
    let names = [
        "Portable, interpreted",
        "Portable, emitted",
        "Fast, interpreted",
    ];

    let reference = &outcomes[0];
    println!("{text}{}\n", tokenizer.decode(&reference.tokens));
    assert!(
        same_bits(&outcomes[1], reference),
        "the emitted functions and the interpreted plan disagree"
    );
    println!(
        "{:<22} {:>9} {:>10} {:>8} {:>12} {:>10}",
        "engine", "tokens/s", "median ms", "best ms", "same tokens", "same bits"
    );
    for (name, outcome) in names.iter().zip(&outcomes) {
        println!(
            "{name:<22} {:>9.1} {:>10.1} {:>8.1} {:>12} {:>10}",
            outcome.speed(),
            outcome.quantile(0.5),
            outcome.quantile(0.0),
            outcome.tokens == reference.tokens,
            same_bits(outcome, reference),
        );
    }
}

fn main() {
    let text = env::args()
        .nth(1)
        .unwrap_or_else(|| "The library of this place holds one book".to_string());
    let count = env::args()
        .nth(2)
        .map_or(40, |argument| argument.parse().expect("a token count"));
    run(&text, count);
}
