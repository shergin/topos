//! The Llama architecture as a module tree, over the released
//! checkpoints' layout, expressed in topos's composition tier.
//!
//! Every struct here is an ordinary [`Module`] implementation — the
//! blocks are structs of bias-free projections and [`RmsNorm`]s around
//! a grouped-query attention module stacked in a plain `Vec`, and
//! every Llama ingredient records from the public op surface: rotary
//! position embeddings are precomputed cosine and sine leaves rotated
//! by `narrow`/`neg`/`concat`, and the SwiGLU MLP spells SiLU as
//! `x / (1 + exp(-x))`. The tree's `visit` paths mirror the
//! checkpoints' own tensor names (`model.layers.{i}.self_attn.q_proj`,
//! `lm_head`, ...), so loading pretrained weights is one
//! [`named_restore`] over the paths the model announces itself; the
//! adapter shrinks to the leaf spellings and the projection transpose
//! the module tier and the checkpoints disagree on.
//!
//! Beside the full-window `express`, the tree records a one-token
//! decode step: each layer's earlier keys and values are inputs of a
//! fixed capacity, only one stream row flows through the stack, and
//! the step returns the one key row and value row it adds per layer.
//! Storing them is the caller's, so the step stays a pure function and
//! never copies a cache. The two expressions share the same parameters
//! on the same tape, so one `Parameters` value serves both plans.
//!
//! The architecture is one and a model is data: a [`Family`] carries
//! the dimensions, so the same structs record TinyLlama 1.1B and
//! Llama 2 7B. The tree is also generic over the element type: the
//! same structs record the f32 model and the `Bf16` one, which is the
//! genericity the module design promises.

use std::collections::HashMap;
use std::marker::PhantomData;

use topos::checkpoint::named_restore;
use topos::{
    Element, Module, Parameters, Path, RmsNorm, Segment, Symbol, Tape, Tensor, Value, Visitor,
    concat, named_parameters, scaled_dot_product,
};

use crate::family::Family;
use crate::weights::Weights;

/// How many tokens the vocabulary holds, for every family member.
pub const VOCABULARY_LEN: usize = 32000;

/// The rotary base the checkpoints were trained with.
const ROPE_BASE: f64 = 10000.0;

/// A bias-free linear map: one `[inputs, outputs]` parameter recorded
/// as a single matmul. The Llama architecture has no biases anywhere,
/// so `Linear`'s bias term would be a dead add on every projection.
struct Projection<E> {
    weights: Symbol,
    _marker: PhantomData<E>,
}

impl<E: Element + From<f32>> Projection<E> {
    /// Allocates the `[inputs, outputs]` parameter with a placeholder
    /// payload.
    fn new(tape: &Tape<E>, inputs: usize, outputs: usize) -> Self {
        Self {
            weights: tape
                .parameter(Tensor::filled([inputs, outputs], E::from(0.0)))
                .symbol(),
            _marker: PhantomData,
        }
    }
}

impl<E: Element> Module<E> for Projection<E> {
    fn express<'tape>(&self, input: Value<'tape, E>) -> Value<'tape, E> {
        let tape = input.tape();
        input.matmul(tape.resolve(self.weights))
    }

    fn visit(&self, visitor: &mut dyn Visitor) {
        visitor.parameter("weights", self.weights);
    }
}

/// Rotary position embeddings (Su et al., 2021) in the converted
/// checkpoints' rotate-half convention: the cosine and sine tables
/// are `[context, head]` leaves shared by every layer, precomputed
/// because they depend only on position and column — the record-time
/// analog of GPT-2's causal mask.
#[derive(Clone, Copy)]
struct Rope {
    cos: Symbol,
    sin: Symbol,
}

impl Rope {
    fn new<E: Element + From<f32>>(tape: &Tape<E>, family: Family) -> Self {
        let context_len = family.context_len;
        let head_dim = family.head_dim();
        let half = head_dim / 2;
        let mut cosines = Vec::with_capacity(context_len * head_dim);
        let mut sines = Vec::with_capacity(context_len * head_dim);
        for position in 0..context_len {
            for column in 0..head_dim {
                // Column `j` and column `j + half` share the frequency
                // `base^(-2 (j mod half) / head)`, the duplicated-halves
                // layout the rotate-half convention pairs with.
                let exponent = -2.0 * (column % half) as f64 / head_dim as f64;
                let angle = position as f64 * libm::pow(ROPE_BASE, exponent);
                cosines.push(E::from(libm::cos(angle) as f32));
                sines.push(E::from(libm::sin(angle) as f32));
            }
        }
        Self {
            cos: tape
                .leaf(Tensor::new([context_len, head_dim], cosines))
                .symbol(),
            sin: tape
                .leaf(Tensor::new([context_len, head_dim], sines))
                .symbol(),
        }
    }

    /// Returns the rotation of a full window: row `i` of the tables
    /// turns row `i` of the operand.
    fn window<'tape, E: Element>(&self, tape: &'tape Tape<E>) -> Rotation<'tape, E> {
        Rotation {
            cos: tape.resolve(self.cos),
            sin: tape.resolve(self.sin),
        }
    }

    /// Records the rotation of a single row: the one row of each table
    /// that the one-hot `position` gathers.
    fn at<'tape, E: Element>(&self, position: Value<'tape, E>) -> Rotation<'tape, E> {
        let window = self.window(position.tape());
        Rotation {
            cos: window.cos.gather(position),
            sin: window.sin.gather(position),
        }
    }
}

/// The cosine and sine rows that turn one head's rows, matched row for
/// row with the operand.
struct Rotation<'tape, E> {
    cos: Value<'tape, E>,
    sin: Value<'tape, E>,
}

impl<'tape, E: Element> Rotation<'tape, E> {
    /// Records the rotation of one head's `[rows, head]` slice:
    /// `value * cos + rotate_half(value) * sin`, where `rotate_half`
    /// swaps the halves and negates the upper one.
    fn rotate(&self, value: Value<'tape, E>) -> Value<'tape, E> {
        let half = value.shape().axes()[1] / 2;
        let flipped = concat(&[-value.narrow(1, half, half), value.narrow(1, 0, half)], 1);
        value * self.cos + flipped * self.sin
    }
}

/// A block's keys and values, in that order: the caches a decode step
/// reads, or the rows it adds to them.
pub type CachePair<'tape, E> = (Value<'tape, E>, Value<'tape, E>);

/// One decode step's results: the output row, and the key and value
/// rows the step adds to the caches.
struct Decoded<'tape, E> {
    output: Value<'tape, E>,
    key: Value<'tape, E>,
    value: Value<'tape, E>,
}

/// Grouped-query causal self-attention: the query heads read shared
/// key/value heads, every head a rank-2 `narrow` of the separate
/// projections, rotated by [`Rope`] before the scores. Plain
/// multi-head attention is the one-head-per-group special case.
struct Attention<E> {
    family: Family,
    query: Projection<E>,
    key: Projection<E>,
    value: Projection<E>,
    output: Projection<E>,
    rope: Rope,
    mask: Symbol,
    scale: Symbol,
}

impl<E: Element + From<f32>> Attention<E> {
    /// Allocates the projections with placeholder payloads; `rope`,
    /// `mask`, and `scale` are leaves shared by every block.
    fn new(tape: &Tape<E>, family: Family, rope: Rope, mask: Symbol, scale: Symbol) -> Self {
        let key_value_dim = family.key_value_dim();
        Self {
            family,
            query: Projection::new(tape, family.embed_dim, family.embed_dim),
            key: Projection::new(tape, family.embed_dim, key_value_dim),
            value: Projection::new(tape, family.embed_dim, key_value_dim),
            output: Projection::new(tape, family.embed_dim, family.embed_dim),
            rope,
            mask,
            scale,
        }
    }
}

impl<E: Element> Attention<E> {
    /// Records the one-token decode step: the row's query heads attend
    /// over the cached rows and over the row's own key and value, which
    /// are also returned for the caller to store.
    ///
    /// The caches are only read. Each query head scores the cache and
    /// the new row apart and joins the scores, so the softmax runs over
    /// both and nothing the size of a cache is ever built. `mask`
    /// covers the capacity and then the new row. The full-window `mask`
    /// leaf plays no part here.
    ///
    /// Keys are cached already rotated: a key turns by its own position,
    /// which no later step changes, so `rotation` is only ever the new
    /// row's.
    fn express_decode<'tape>(
        &self,
        input: Value<'tape, E>,
        (keys, values): CachePair<'tape, E>,
        rotation: &Rotation<'tape, E>,
        mask: Value<'tape, E>,
    ) -> Decoded<'tape, E> {
        let tape = input.tape();
        let context_len = self.family.context_len;
        let head_dim = self.family.head_dim();
        let scale = tape.resolve(self.scale);
        let of_head =
            |rows: Value<'tape, E>, head: usize| rows.narrow(1, head * head_dim, head_dim);
        let queries = self.query.express(input);
        let unrotated = self.key.express(input);
        let new_value = self.value.express(input);

        let rotated: Vec<Value<'tape, E>> = (0..self.family.key_value_head_count)
            .map(|group| rotation.rotate(of_head(unrotated, group)))
            .collect();
        let new_key = concat(&rotated, 1);

        let heads: Vec<Value<'tape, E>> = (0..self.family.head_count)
            .map(|head| {
                let group = head / self.family.group_size();
                let query = rotation.rotate(of_head(queries, head));
                let cached = query.matmul(of_head(keys, group).transpose());
                let own = query.matmul(rotated[group].transpose());
                let scores = concat(&[cached, own], 1);
                let weights = (scores * scale.broadcast_like(scores) + mask).softmax(1);
                let cached = weights
                    .narrow(1, 0, context_len)
                    .matmul(of_head(values, group));
                let own = weights
                    .narrow(1, context_len, 1)
                    .matmul(of_head(new_value, group));
                cached + own
            })
            .collect();
        Decoded {
            output: self.output.express(concat(&heads, 1)),
            key: new_key,
            value: new_value,
        }
    }
}

impl<E: Element> Module<E> for Attention<E> {
    fn express<'tape>(&self, input: Value<'tape, E>) -> Value<'tape, E> {
        let tape = input.tape();
        let head_dim = self.family.head_dim();
        let mask = tape.resolve(self.mask);
        let scale = tape.resolve(self.scale);
        let rotation = self.rope.window(tape);
        let queries = self.query.express(input);
        let keys = self.key.express(input);
        let values = self.value.express(input);

        // Each key/value head rotates once and serves its whole group
        // of query heads; `scaled_dot_product` records the transpose
        // per query head, an O(1) view either way.
        let keyed: Vec<Value<'tape, E>> = (0..self.family.key_value_head_count)
            .map(|group| rotation.rotate(keys.narrow(1, group * head_dim, head_dim)))
            .collect();

        let heads: Vec<Value<'tape, E>> = (0..self.family.head_count)
            .map(|head| {
                let group = head / self.family.group_size();
                let query = rotation.rotate(queries.narrow(1, head * head_dim, head_dim));
                let value = values.narrow(1, group * head_dim, head_dim);
                scaled_dot_product(query, keyed[group], value, mask, scale)
            })
            .collect();
        self.output.express(concat(&heads, 1))
    }

    fn visit(&self, visitor: &mut dyn Visitor) {
        visitor.enter(Segment::Name("q_proj"));
        self.query.visit(visitor);
        visitor.leave();
        visitor.enter(Segment::Name("k_proj"));
        self.key.visit(visitor);
        visitor.leave();
        visitor.enter(Segment::Name("v_proj"));
        self.value.visit(visitor);
        visitor.leave();
        visitor.enter(Segment::Name("o_proj"));
        self.output.visit(visitor);
        visitor.leave();
    }
}

/// The block's SwiGLU MLP (Shazeer, 2020): the gate's SiLU multiplies
/// the up projection elementwise before the down projection.
struct FeedForward<E> {
    gate: Projection<E>,
    up: Projection<E>,
    down: Projection<E>,
    one: Symbol,
}

impl<E: Element + From<f32>> FeedForward<E> {
    /// Allocates the projections with placeholder payloads; `one` is a
    /// scalar leaf shared by every block.
    fn new(tape: &Tape<E>, family: Family, one: Symbol) -> Self {
        Self {
            gate: Projection::new(tape, family.embed_dim, family.hidden_dim),
            up: Projection::new(tape, family.embed_dim, family.hidden_dim),
            down: Projection::new(tape, family.hidden_dim, family.embed_dim),
            one,
        }
    }
}

impl<E: Element> Module<E> for FeedForward<E> {
    fn express<'tape>(&self, input: Value<'tape, E>) -> Value<'tape, E> {
        let tape = input.tape();
        let one = tape.resolve(self.one);
        let gated = self.gate.express(input);
        // SiLU as `x sigmoid(x)`, spelled `x / (1 + exp(-x))` from the
        // op surface.
        let activated = gated / ((-gated).exp() + one.broadcast_like(gated));
        self.down.express(activated * self.up.express(input))
    }

    fn visit(&self, visitor: &mut dyn Visitor) {
        visitor.enter(Segment::Name("gate_proj"));
        self.gate.visit(visitor);
        visitor.leave();
        visitor.enter(Segment::Name("up_proj"));
        self.up.visit(visitor);
        visitor.leave();
        visitor.enter(Segment::Name("down_proj"));
        self.down.visit(visitor);
        visitor.leave();
    }
}

/// One pre-norm transformer block: attention and the MLP each read
/// their own normalization of the stream and add back into it.
struct Block<E> {
    attention_norm: RmsNorm<E>,
    attention: Attention<E>,
    hidden_norm: RmsNorm<E>,
    feed_forward: FeedForward<E>,
}

impl<E: Element + From<f32>> Block<E> {
    fn new(
        tape: &Tape<E>,
        family: Family,
        rope: Rope,
        mask: Symbol,
        scale: Symbol,
        one: Symbol,
    ) -> Self {
        Self {
            attention_norm: rms_norm(tape, family.embed_dim),
            attention: Attention::new(tape, family, rope, mask, scale),
            hidden_norm: rms_norm(tape, family.embed_dim),
            feed_forward: FeedForward::new(tape, family, one),
        }
    }
}

impl<E: Element> Block<E> {
    /// Records the block's one-token decode step over the stream row:
    /// the same pre-norm wiring as `express`, with attention reading
    /// the layer's caches.
    fn express_decode<'tape>(
        &self,
        input: Value<'tape, E>,
        caches: CachePair<'tape, E>,
        rotation: &Rotation<'tape, E>,
        mask: Value<'tape, E>,
    ) -> Decoded<'tape, E> {
        let normalized = self.attention_norm.express(input);
        let attended = self
            .attention
            .express_decode(normalized, caches, rotation, mask);
        let stream = input + attended.output;
        let lifted = self.feed_forward.express(self.hidden_norm.express(stream));
        Decoded {
            output: stream + lifted,
            ..attended
        }
    }
}

impl<E: Element> Module<E> for Block<E> {
    fn express<'tape>(&self, input: Value<'tape, E>) -> Value<'tape, E> {
        let attended = self.attention.express(self.attention_norm.express(input));
        let stream = input + attended;
        let lifted = self.feed_forward.express(self.hidden_norm.express(stream));
        stream + lifted
    }

    fn visit(&self, visitor: &mut dyn Visitor) {
        visitor.enter(Segment::Name("input_layernorm"));
        self.attention_norm.visit(visitor);
        visitor.leave();
        visitor.enter(Segment::Name("self_attn"));
        self.attention.visit(visitor);
        visitor.leave();
        visitor.enter(Segment::Name("post_attention_layernorm"));
        self.hidden_norm.visit(visitor);
        visitor.leave();
        visitor.enter(Segment::Name("mlp"));
        self.feed_forward.visit(visitor);
        visitor.leave();
    }
}

/// Builds an RMS norm with the conventional placeholder payload and
/// the epsilon the checkpoints were trained with.
fn rms_norm<E: Element + From<f32>>(tape: &Tape<E>, embed_dim: usize) -> RmsNorm<E> {
    RmsNorm::new(
        tape,
        Tensor::filled([embed_dim], E::from(1.0)),
        Tensor::filled([], E::from(1e-5)),
    )
}

/// The whole model: the token table, the block stack, the final norm,
/// and the untied language-model head — Llama has no position table;
/// position enters through [`Rope`] inside every attention.
pub struct Llama<E> {
    embeddings: Symbol,
    rope: Rope,
    blocks: Vec<Block<E>>,
    final_norm: RmsNorm<E>,
    head: Projection<E>,
}

impl<E: Element + From<f32> + 'static> Llama<E> {
    /// Allocates the model's parameters with placeholder payloads, in
    /// visit order.
    ///
    /// Construction order is a contract: the emitted plan's leading
    /// arguments are the parameters in recording order, so recording
    /// them in visit order makes the positional snapshot exactly the
    /// emitted argument list.
    pub fn new(tape: &Tape<E>, family: Family) -> Self {
        let embeddings = tape
            .parameter(Tensor::filled(
                [VOCABULARY_LEN, family.embed_dim],
                E::from(0.0),
            ))
            .symbol();

        // The rotary tables, the causal mask, the head scale, and the
        // SiLU's unit are leaves shared by every block; leaves embed
        // in the plan as constants, so none of them join the argument
        // list.
        let rope = Rope::new(tape, family);
        let context_len = family.context_len;
        let mask_elements: Vec<E> = (0..context_len * context_len)
            .map(|at| {
                if at % context_len <= at / context_len {
                    E::from(0.0)
                } else {
                    E::from(f32::NEG_INFINITY)
                }
            })
            .collect();
        let mask = tape
            .leaf(Tensor::new([context_len, context_len], mask_elements))
            .symbol();
        let scale = tape
            .leaf(Tensor::filled(
                [],
                E::from(1.0 / (family.head_dim() as f32).sqrt()),
            ))
            .symbol();
        let one = tape.leaf(Tensor::filled([], E::from(1.0))).symbol();

        let blocks = (0..family.layer_count)
            .map(|_| Block::new(tape, family, rope, mask, scale, one))
            .collect();
        Self {
            embeddings,
            rope,
            blocks,
            final_norm: rms_norm(tape, family.embed_dim),
            head: Projection::new(tape, family.embed_dim, VOCABULARY_LEN),
        }
    }

    /// Returns the symbol of the `[vocabulary, embed]` token table:
    /// the typed accessor the loop-land embedding lookup reads.
    pub fn embeddings(&self) -> Symbol {
        self.embeddings
    }

    /// Records the untied head over the extracted `[1, embed]` row and
    /// returns the `[1, vocabulary]` logits.
    pub fn predict<'tape>(&self, last: Value<'tape, E>) -> Value<'tape, E> {
        self.head.express(last)
    }
}

impl<E: Element> Llama<E> {
    /// Records the one-token decode step over the embedded `[1, embed]`
    /// row: the block stack over the caches, the final norm, and the
    /// logits of the untied head.
    ///
    /// `caches` pairs each layer's key and value cache inputs in block
    /// order. The position enters as the one-hot row that gathers one
    /// rotation for every layer. It returns the logits and the rows the
    /// step adds to the caches, paired as `caches` is.
    pub fn express_decode<'tape>(
        &self,
        embedded: Value<'tape, E>,
        caches: &[CachePair<'tape, E>],
        position: Value<'tape, E>,
        mask: Value<'tape, E>,
    ) -> (Value<'tape, E>, Vec<CachePair<'tape, E>>) {
        assert_eq!(caches.len(), self.blocks.len(), "one cache pair per block");
        let rotation = self.rope.at(position);
        let mut stream = embedded;
        let mut rows = Vec::with_capacity(caches.len());
        for (block, &pair) in self.blocks.iter().zip(caches) {
            let decoded = block.express_decode(stream, pair, &rotation, mask);
            stream = decoded.output;
            rows.push((decoded.key, decoded.value));
        }
        let logits = self.head.express(self.final_norm.express(stream));
        (logits, rows)
    }
}

impl<E: Element> Module<E> for Llama<E> {
    /// Records the model over the embedded `[context, embed]` window:
    /// the block stack, then the final norm.
    fn express<'tape>(&self, input: Value<'tape, E>) -> Value<'tape, E> {
        let stream = self
            .blocks
            .iter()
            .fold(input, |value, block| block.express(value));
        self.final_norm.express(stream)
    }

    fn visit(&self, visitor: &mut dyn Visitor) {
        visitor.enter(Segment::Name("model"));
        visitor.enter(Segment::Name("embed_tokens"));
        visitor.parameter("weights", self.embeddings);
        visitor.leave();
        visitor.enter(Segment::Name("layers"));
        for (index, block) in self.blocks.iter().enumerate() {
            visitor.enter(Segment::Index(index));
            block.visit(visitor);
            visitor.leave();
        }
        visitor.leave();
        visitor.enter(Segment::Name("norm"));
        self.final_norm.visit(visitor);
        visitor.leave();
        visitor.leave();
        visitor.enter(Segment::Name("lm_head"));
        self.head.visit(visitor);
        visitor.leave();
    }
}

/// Renders `path` as the checkpoints' tensor name. The tree mirrors
/// the released layout, so only the leaf spellings differ: the module
/// tier's `weights` and `scale` are the checkpoints' `weight`.
fn foreign_name(path: &Path) -> String {
    let segments = path.segments();
    let mut name = String::new();
    for (position, segment) in segments.iter().enumerate() {
        if position > 0 {
            name.push('.');
        }
        if position + 1 < segments.len() {
            name.push_str(&segment.to_string());
            continue;
        }
        let leaf = match segment {
            Segment::Name("weights") | Segment::Name("scale") => "weight",
            other => panic!("no checkpoint spelling for the leaf `{other}`"),
        };
        name.push_str(leaf);
    }
    name
}

/// Returns `tensor` with its two axes swapped, elementwise.
fn transposed(tensor: &Tensor<f32>) -> Tensor<f32> {
    let rows = tensor.shape().axes()[0];
    let columns = tensor.shape().axes()[1];
    let elements = tensor.to_vec();
    let mut flipped = vec![0.0; elements.len()];
    for row in 0..rows {
        for column in 0..columns {
            flipped[column * rows + row] = elements[row * columns + column];
        }
    }
    Tensor::new([columns, rows], flipped)
}

/// Returns the state carrying the checkpoint: every parameter of
/// `model`'s tree restored by name, converted into the tree's element
/// type at the precision boundary.
///
/// The iteration is the checkpoint's, not the tree's: [`Weights`]
/// streams tensors shard by shard so only one shard's bytes are ever
/// resident — at 7B the pull-style alternative would hold the whole
/// widened checkpoint next to the restored parameters. Tensors the
/// tree never asked for (the older conversions ship per-layer
/// `rotary_emb.inv_freq` tables) fall out of the map and are skipped.
///
/// The checkpoints store every `nn.Linear` weight as
/// `[outputs, inputs]`; topos's projections multiply as
/// `[inputs, outputs]`, so projection weights transpose once at this
/// boundary. The embedding table is a lookup, not a matmul, and stays
/// as released. A wrong choice here cannot pass silently:
/// [`named_restore`]'s shape validation rejects it.
pub fn load<E: Element + From<f32>>(
    parameters: &Parameters<E>,
    model: &Llama<E>,
    weights: &Weights,
) -> Parameters<E> {
    let mut wanted: HashMap<String, Path> = named_parameters(model)
        .into_iter()
        .map(|(path, _)| (foreign_name(&path), path))
        .collect();
    let mut entries: Vec<(Path, Tensor<E>)> = Vec::with_capacity(wanted.len());
    weights.for_each(|name, released| {
        let Some(path) = wanted.remove(name) else {
            return;
        };
        let payload = if name.ends_with("proj.weight") || name == "lm_head.weight" {
            transposed(&released)
        } else {
            released
        };
        entries.push((path, payload.convert::<E>()));
    });
    named_restore(parameters, model, entries)
}
