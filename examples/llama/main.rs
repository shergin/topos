//! Generates text with released Llama-family weights — the whole
//! architecture a module tree recorded on the tape from the existing
//! op surface.
//!
//! The model lives in `model.rs` as ordinary [`Module`]
//! implementations: pre-norm blocks (structs of bias-free projections
//! and `RmsNorm`s around a grouped-query attention module) stacked in
//! a plain `Vec`, with rotary position embeddings as precomputed
//! cosine and sine leaves and the SwiGLU MLP spelling SiLU from the
//! op surface — no new opcodes. The architecture is one and a model
//! is data: a `Family` descriptor picks TinyLlama 1.1B (the default)
//! or Llama 2 7B, and the same structs record either. The tree's
//! `visit` paths mirror the checkpoints' own tensor names, so loading
//! is one `named_restore` over tensors streamed shard by shard. The
//! embedded tokens arrive as a per-run input (the vocabulary lookup is
//! loop-land data preparation, a row copy). Plans at a fixed context
//! serve every generation step, so generating never regrows the tape.
//!
//! One tape records two expressions of the same parameters: the full
//! window, and a one-token decode step whose per-layer key and value
//! caches are per-run inputs. The step returns the rows it adds, and
//! the [`Carry`] that owns the caches stores them. The default `tape`
//! engine generates through the decode plan over f32 and reads the
//! prompt through it too, token by token; `full` re-runs the whole
//! window for every token and is kept as the baseline that `tape` must
//! reproduce. `bf16` decodes with the identical module tree over
//! `Tensor<Bf16>` — the genericity the module tier promises, with the
//! matmuls accumulating in f32 by the payload's contract. At 7B,
//! `bf16` is also the practical engine: it keeps the resident
//! parameters near 13 GB where f32 wants 27.
//!
//! The checkpoint and tokenizer download and cache on first run. Run
//! with:
//! `cargo run --release --features accelerate --example llama -- "prompt" 40 bf16 llama2`

mod decode;
mod family;
mod model;
mod tokenizer;
mod weights;

use std::io::Write;
use std::time::Instant;

use topos::{Bf16, Element, Module, Numerics, Plan, Run, Symbol, Tape, Tensor};

use decode::{Decoder, record_decode};
use family::{Family, LLAMA2_7B, TINYLLAMA};
use model::{Llama, load};
use tokenizer::Tokenizer;
use weights::{Weights, cached_text};

/// The beginning-of-sequence token that opens generation.
const SEQUENCE_START: usize = 1;

/// The end-of-sequence token that closes generation.
const SEQUENCE_END: usize = 2;

/// Which plan runs the generation loop.
enum Engine {
    /// The one-token decode plan.
    Decode,
    /// The full-window plan, kept as the decode plan's baseline.
    Full,
}

/// The recorded sampling expression's feed and read symbols.
struct Sampler {
    stream: Symbol,
    extraction: Symbol,
    logits: Symbol,
}

/// Records the sampling expression over `model`: the embedded window
/// and the extraction row are per-run inputs, and the logits are the
/// untied head over the extracted row.
fn record<E: Element + From<f32> + 'static>(
    tape: &Tape<E>,
    family: Family,
    model: &Llama<E>,
) -> Sampler {
    let embedded = tape.input(Tensor::filled(
        [family.context_len, family.embed_dim],
        E::from(0.0),
    ));
    let extraction = tape.input(Tensor::selection(vec![0], family.context_len, E::from(1.0)));
    let last = model.express(embedded).gather(extraction);
    let logits = model.predict(last);
    Sampler {
        stream: embedded.symbol(),
        extraction: extraction.symbol(),
        logits: logits.symbol(),
    }
}

/// The decode loop's state: every layer's key and value cache, each
/// under the symbol it is fed to, and how many tokens they hold.
///
/// A step reads the caches and returns the rows to add; storing them
/// is this struct's. A feed copies the caches into the run's tensors:
/// for TinyLlama in f32 about 12 MB per step, beside the 4.4 GB of
/// weights the step reads.
struct Carry<E> {
    caches: Vec<(Symbol, Vec<E>)>,
    /// The shape of every cache: the capacity, then a row's width.
    shape: [usize; 2],
    len: usize,
}

impl<E: Element + From<f32> + Copy> Carry<E> {
    /// Returns the empty caches: generation's initial state.
    fn new(decoder: &Decoder) -> Self {
        let shape = [decoder.family.context_len, decoder.family.key_value_dim()];
        let caches = decoder
            .caches
            .iter()
            .flat_map(|layer| [layer.keys, layer.values])
            .map(|symbol| (symbol, vec![E::from(0.0); shape[0] * shape[1]]))
            .collect();
        Self {
            caches,
            shape,
            len: 0,
        }
    }

    /// Returns how many tokens the caches hold, which is the position
    /// of the next one.
    fn len(&self) -> usize {
        self.len
    }

    /// Returns the next step's cache feeds.
    fn feeds(&self) -> impl Iterator<Item = (Symbol, Tensor<E>)> + '_ {
        self.caches
            .iter()
            .map(|(symbol, elements)| (*symbol, Tensor::new(self.shape, elements.clone())))
    }

    /// Stores the rows `run` computed for the next token.
    fn store(&mut self, run: &Run<E>, decoder: &Decoder) {
        let width = self.shape[1];
        for ((_, cache), row) in self.caches.iter_mut().zip(decoder.rows()) {
            cache[self.len * width..][..width].copy_from_slice(&run.of(row).to_vec());
        }
        self.len += 1;
    }
}

/// Advances `state` and returns the next value uniformly in `[0, 1)`.
fn unit(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = (*state >> 11) as f64;
    bits / (1u64 << 53) as f64
}

/// Draws one token from `logits` under temperature and top-k.
fn draw(logits: &[f32], temperature: f64, top: usize, state: &mut u64) -> usize {
    let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(top);
    let peak = ranked[0].1 as f64;
    let weights: Vec<f64> = ranked
        .iter()
        .map(|&(_, logit)| libm::exp((logit as f64 - peak) / temperature))
        .collect();
    let total: f64 = weights.iter().sum();
    let mut remaining = unit(state) * total;
    for (&(id, _), weight) in ranked.iter().zip(&weights) {
        if remaining < *weight {
            return id;
        }
        remaining -= weight;
    }
    ranked[0].0
}

/// Generates up to `count` tokens after the prompt that `window` opens
/// with, reporting timings as `label`. `read` is the engine: it returns
/// the logits of the token that follows the window it is handed.
///
/// The first read covers the whole prompt and is timed apart, so the
/// reported figure is the cost of one more token.
fn generate(
    tokenizer: &Tokenizer,
    mut window: Vec<usize>,
    count: usize,
    label: &str,
    mut read: impl FnMut(&[usize]) -> Vec<f32>,
) {
    let reading = Instant::now();
    let mut logits = read(&window);
    println!(
        "read the {} prompt tokens in {:.1}s",
        window.len(),
        reading.elapsed().as_secs_f64()
    );

    print!("{}", tokenizer.decode(&window[1..]));
    let mut state: u64 = 7;
    let mut generated = 0;
    let mut reads = 0;
    let generation = Instant::now();
    while generated < count {
        let token = draw(&logits, 0.9, 40, &mut state);
        if token == SEQUENCE_END {
            break;
        }
        window.push(token);
        generated += 1;
        print!("{}", tokenizer.piece(token));
        std::io::stdout().flush().expect("stdout flushes");
        // The last token is only printed, so nothing reads it.
        if generated < count {
            logits = read(&window);
            reads += 1;
        }
    }
    let elapsed = generation.elapsed().as_secs_f64();
    println!();
    println!(
        "generated {generated} tokens on the {label} engine in {elapsed:.1}s ({:.0} ms/token)",
        elapsed / reads.max(1) as f64 * 1e3
    );
}

/// Loads `family`'s checkpoint into a module tree of element type
/// `E`, compiles the plan `engine` names, and generates `count` tokens
/// after `prompt`, reporting timings as `label`.
fn run<E>(family: Family, prompt: &str, count: usize, engine: Engine, label: &str)
where
    E: Element + From<f32> + Copy + 'static,
    f32: From<E>,
{
    let loading = Instant::now();
    let tokenizer = Tokenizer::new(&cached_text(&family, "tokenizer.json"));
    let weights = Weights::open(&family);

    // The module tree and both expressions record on one tape; sealing
    // yields the immutable spec, and the named restore builds the
    // parameter state that carries the checkpoint, converting elements
    // at the precision boundary.
    let tape = Tape::new();
    let llama = Llama::<E>::new(&tape, family);
    let sampler = record(&tape, family, &llama);
    let decoder = record_decode(&tape, family, &llama);
    let network = tape.into_network();
    let parameters = load(&network.parameters(), &llama, &weights);
    drop(weights);
    println!(
        "loaded the checkpoint in {:.1}s",
        loading.elapsed().as_secs_f64()
    );

    let Family {
        context_len,
        embed_dim,
        ..
    } = family;
    let mut window = vec![SEQUENCE_START];
    window.extend(tokenizer.encode(prompt));
    assert!(
        window.len() + count <= context_len,
        "prompt and generation must fit the {context_len}-token context"
    );
    assert_eq!(
        tokenizer.decode(&window[1..]),
        prompt,
        "the tokenizer round-trips the prompt"
    );

    let compiling = Instant::now();
    let entry = match engine {
        Engine::Decode => network
            .entry([decoder.logits])
            .observe(decoder.rows().collect::<Vec<Symbol>>()),
        Engine::Full => network.entry([sampler.logits]),
    };
    let plan: Plan<E> = entry.lower(Numerics::Fast);
    println!(
        "recorded {} nodes and compiled the plan in {:.1}s",
        network.len(),
        compiling.elapsed().as_secs_f64()
    );

    // The vocabulary lookup is data preparation: a token embeds as a
    // row copy from the table; position enters inside the plan through
    // the rotary leaves.
    let table = parameters.of(llama.embeddings()).to_vec();
    let embedded = |token: usize| &table[token * embed_dim..(token + 1) * embed_dim];
    let widened =
        |logits: &Tensor<E>| -> Vec<f32> { logits.to_vec().into_iter().map(f32::from).collect() };

    match engine {
        Engine::Decode => {
            let mut carry = Carry::new(&decoder);
            generate(&tokenizer, window, count, label, |window| {
                // The carry already holds every token read before, so
                // this runs once per new one: the whole prompt on the
                // first call, a single token on each later call.
                let mut logits = Vec::new();
                for &token in &window[carry.len()..] {
                    let token_row = Tensor::new([1, embed_dim], embedded(token).to_vec());
                    let token_feeds = decoder.token_feeds(token_row, carry.len());
                    let run = plan.forward(&parameters, carry.feeds().chain(token_feeds));
                    carry.store(&run, &decoder);
                    logits = widened(run.of(decoder.logits));
                }
                logits
            });
        }
        Engine::Full => generate(&tokenizer, window, count, label, |window| {
            let mut stream = vec![E::from(0.0); context_len * embed_dim];
            for (row, &token) in stream.chunks_exact_mut(embed_dim).zip(window) {
                row.copy_from_slice(embedded(token));
            }
            let extraction = Tensor::selection(vec![window.len() - 1], context_len, E::from(1.0));
            let run = plan.forward(
                &parameters,
                [
                    (
                        sampler.stream,
                        Tensor::new([context_len, embed_dim], stream),
                    ),
                    (sampler.extraction, extraction),
                ],
            );
            widened(run.of(sampler.logits))
        }),
    }
}

fn main() {
    let prompt = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "The library of this place holds one book".to_string());
    let count: usize = std::env::args()
        .nth(2)
        .map(|argument| argument.parse().expect("a token count"))
        .unwrap_or(40);
    let engine = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "tape".to_string());
    let member = std::env::args()
        .nth(4)
        .unwrap_or_else(|| "tinyllama".to_string());

    let family = match member.as_str() {
        "tinyllama" => TINYLLAMA,
        "llama2" => LLAMA2_7B,
        other => panic!("unknown model `{other}`; use `tinyllama` or `llama2`"),
    };
    match engine.as_str() {
        "tape" => run::<f32>(family, &prompt, count, Engine::Decode, "tape"),
        "full" => run::<f32>(family, &prompt, count, Engine::Full, "full"),
        "bf16" => run::<Bf16>(family, &prompt, count, Engine::Decode, "bf16"),
        other => panic!("unknown engine `{other}`; use `tape`, `full`, or `bf16`"),
    }
}
