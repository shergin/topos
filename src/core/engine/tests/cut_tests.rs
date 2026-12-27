use crate::{
    BatchNorm, Element, Entry, Network, Numerics, Opcode, PatternKind, Plan, Run, Symbol, Tape,
    Tensor, conv2d, max_pool,
};

/// An element the law is checked over: literals enter as `f32`, and
/// results are compared after an exact widening to `f64`.
trait Literal: Element + From<f32> + Into<f64> {}

impl<E: Element + From<f32> + Into<f64>> Literal for E {}

/// One recorded network, the results the law speaks of, and a payload
/// for every input, none of them the recorded default.
struct Recorded<E> {
    network: Network<E>,
    roots: Vec<Symbol>,
    feeds: Vec<(Symbol, Tensor<E>)>,
}

impl<E: Element> Recorded<E> {
    /// Returns every computed node the roots depend on, the computed
    /// roots included.
    fn computed(&self) -> Vec<Symbol> {
        self.network
            .entry(self.roots.iter().copied())
            .lower(Numerics::Exact)
            .nodes()
            .filter(|node| !node.is_source())
            .map(|node| node.symbol())
            .collect()
    }
}

/// Returns a deterministic, sign-varied, non-symmetric tensor of
/// `shape`, exact in `f32` when `denominator` is a power of two.
fn ramp<E: Literal>(shape: &[usize], seed: usize, denominator: f32) -> Tensor<E> {
    let volume: usize = shape.iter().product();
    let elements: Vec<E> = (0..volume)
        .map(|index| {
            let residue = (index * 37 + seed * 101) % 29;
            E::from((residue as f32 - 14.0) / denominator)
        })
        .collect();
    Tensor::new(shape.to_vec(), elements)
}

/// Returns the bits of every element of `tensor`, in logical order.
fn bits<E: Literal>(tensor: &Tensor<E>) -> Vec<u64> {
    tensor
        .iter()
        .map(|element| {
            let wide: f64 = element.into();
            wide.to_bits()
        })
        .collect()
}

/// Returns a contiguous dense tensor of the same elements, whatever
/// storage `tensor` has.
fn rematerialized<E: Element>(tensor: &Tensor<E>) -> Tensor<E> {
    Tensor::new(tensor.shape(), tensor.to_vec())
}

/// Records a two-layer perceptron with exponentials of its hidden
/// activation read by a second path.
fn perceptron<E: Literal>() -> Recorded<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[4, 6], 1, 8.0));
    let first = tape.parameter(ramp::<E>(&[6, 9], 2, 16.0));
    let bias = tape.parameter(ramp::<E>(&[9], 3, 16.0));
    let second = tape.parameter(ramp::<E>(&[9, 3], 4, 16.0));
    let product = input.matmul(first);
    let hidden = (product + bias.broadcast_along_like(0, product)).tanh();
    let output = hidden.exp().matmul(second) - hidden.matmul(second);
    let (input, roots) = (input.symbol(), vec![output.symbol()]);
    Recorded {
        network: tape.into_network(),
        roots,
        feeds: vec![(input, ramp(&[4, 6], 7, 8.0))],
    }
}

/// Records layout operations over strided and contiguous values, read
/// by kernels, maps, and elementwise code.
fn movements<E: Literal>() -> Recorded<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[3, 4], 1, 8.0));
    let weights = tape.parameter(ramp::<E>(&[4, 5], 2, 8.0));
    let transposed = input.matmul(weights).permute([1, 0]);
    let mixed = transposed.matmul(input);
    let window = mixed.narrow(1, 1, 2);
    let mapped = window.tanh();
    let folded = window.reshape([2, 5]).exp();
    let spread = mapped.sum_along(0).broadcast_along(0, 3).exp();
    let padded = folded.pad(1, 2, 8);
    let windows = padded.unfold(1, 3, 2, 1);
    let refolded = (windows * windows).fold(1, 3, 2, 1, 8);
    let roots = vec![
        mapped.permute([1, 0]).matmul(mixed).symbol(),
        spread.symbol(),
        refolded.symbol(),
    ];
    let input = input.symbol();
    Recorded {
        network: tape.into_network(),
        roots,
        feeds: vec![(input, ramp(&[3, 4], 5, 8.0))],
    }
}

/// Records reductions and the fused log-domain heads, over values and
/// over views of them.
fn reductions<E: Literal>() -> Recorded<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[2, 3, 4], 1, 8.0));
    let scale = tape.parameter(ramp::<E>(&[2, 3, 4], 2, 8.0));
    let scaled = input * scale;
    let permuted = scaled.permute([2, 0, 1]);
    let columns = permuted.sum_along(0);
    let rows = scaled.mean_along(2);
    let probabilities = (columns + rows).softmax(1);
    let heads = permuted.logsumexp(1) + permuted.log_softmax(2).sum_along(1);
    let total = (probabilities * rows).sum() + heads.sum();
    let roots = vec![total.symbol(), probabilities.symbol()];
    let input = input.symbol();
    Recorded {
        network: tape.into_network(),
        roots,
        feeds: vec![(input, ramp(&[2, 3, 4], 6, 8.0))],
    }
}

/// Records gathers from a computed table, by a fed selection and by a
/// selection leaf, and a scatter of what they answer.
fn lookups<E: Literal>() -> Recorded<E> {
    let tape: Tape<E> = Tape::new();
    let one = E::from(1.0);
    let tokens = tape.input(Tensor::selection([0, 0, 0], 5, one.clone()));
    let positions = tape.leaf(Tensor::selection([1, 3, 1], 5, one.clone()));
    let table = tape.parameter(ramp::<E>(&[5, 4], 1, 8.0));
    let squashed = table.tanh();
    let embedded = squashed.gather(tokens) + squashed.narrow(1, 0, 4).gather(positions);
    let routed = (embedded * embedded).scatter(positions);
    let roots = vec![embedded.symbol(), routed.symbol()];
    let tokens = tokens.symbol();
    Recorded {
        network: tape.into_network(),
        roots,
        feeds: vec![(tokens, Tensor::selection([4, 0, 2], 5, one))],
    }
}

/// Records computed values the engine holds as one repeated element
/// or as a broadcast view, so that a dense payload changes storage at
/// every cut.
fn repeated<E: Literal>() -> Recorded<E> {
    let tape: Tape<E> = Tape::new();
    let level = tape.input(ramp::<E>(&[], 1, 16.0));
    let third = tape.leaf(Tensor::filled([5, 7], E::from(0.1)));
    let weights = tape.parameter(ramp::<E>(&[7, 5], 2, 16.0));
    let spread = level.broadcast([5, 7]);
    let curved = spread.exp() * third;
    let summed = curved.sum_along(1).broadcast_along(1, 7).tanh();
    let mixed = (curved + summed).matmul(weights).matmul(curved);
    let roots = vec![(mixed * curved).symbol(), curved.sum().symbol()];
    let level = level.symbol();
    Recorded {
        network: tape.into_network(),
        roots,
        feeds: vec![(level, Tensor::filled([], E::from(0.7)))],
    }
}

/// Records an unpadded convolution, a ReLU, and a max pool: a network
/// whose forward plan fuses a windowed product and a window fold.
fn convolution<E: Literal>() -> Recorded<E> {
    let tape: Tape<E> = Tape::new();
    let image = tape.input(ramp::<E>(&[2, 2, 5, 5], 1, 8.0));
    let weights = tape.parameter(ramp::<E>(&[3, 2, 2, 2], 2, 16.0));
    let bias = tape.parameter(ramp::<E>(&[3], 3, 16.0));
    let features = conv2d(image, weights, bias, 1, 0).relu();
    let roots = vec![max_pool(features, 2, 2).symbol()];
    let image = image.symbol();
    Recorded {
        network: tape.into_network(),
        roots,
        feeds: vec![(image, ramp(&[2, 2, 5, 5], 4, 8.0))],
    }
}

/// Records a training-mode batch normalization with its statistics
/// among the results.
fn normalization<E: Literal>() -> Recorded<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[6, 4], 1, 8.0));
    let layer = BatchNorm::new(
        &tape,
        ramp::<E>(&[4], 2, 8.0),
        ramp::<E>(&[4], 3, 8.0),
        Tensor::filled([], E::from(0.125)),
    );
    let normalized = layer.express(input);
    let roots = vec![
        normalized.output.symbol(),
        normalized.mean.symbol(),
        normalized.variance.symbol(),
    ];
    let input = input.symbol();
    Recorded {
        network: tape.into_network(),
        roots,
        feeds: vec![(input, ramp(&[6, 4], 5, 8.0))],
    }
}

/// Records a squared error with its recorded gradients among the
/// roots, so a cut also falls inside the chain rule.
fn training<E: Literal>() -> Recorded<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[4, 6], 1, 8.0));
    let target = tape.input(ramp::<E>(&[4, 3], 2, 8.0));
    let first = tape.parameter(ramp::<E>(&[6, 9], 3, 16.0));
    let second = tape.parameter(ramp::<E>(&[9, 3], 4, 16.0));
    let error = input.matmul(first).tanh().matmul(second) - target;
    let loss = (error * error).sum();
    let adjoints = tape.differentiate(loss, [first, second]);
    let mut roots = vec![loss.symbol()];
    roots.extend(adjoints.gradients());
    let (input, target) = (input.symbol(), target.symbol());
    Recorded {
        network: tape.into_network(),
        roots,
        feeds: vec![
            (input, ramp(&[4, 6], 5, 8.0)),
            (target, ramp(&[4, 3], 6, 8.0)),
        ],
    }
}

/// Returns every network the law is swept over, by name.
fn catalog<E: Literal>() -> Vec<(&'static str, Recorded<E>)> {
    vec![
        ("perceptron", perceptron()),
        ("movements", movements()),
        ("reductions", reductions()),
        ("lookups", lookups()),
        ("repeated", repeated()),
        ("convolution", convolution()),
        ("normalization", normalization()),
        ("training", training()),
    ]
}

/// Asserts the law of [`Entry::given`] for one cut of `recorded`: the
/// entry given `cut`, fed what the whole entry computed there,
/// answers the whole entry's bits.
///
/// Each payload is fed twice, as the run's own tensor and as a dense
/// copy: a clone keeps its storage, and the law is about values.
fn assert_law<E: Literal>(name: &str, recorded: &Recorded<E>, cut: &[Symbol]) {
    let Recorded {
        network,
        roots,
        feeds,
    } = recorded;
    let parameters = network.parameters();
    let whole = network
        .entry(roots.iter().copied())
        .observe(cut.iter().copied());
    let given = network
        .entry(roots.iter().copied())
        .given(cut.iter().copied());

    let oracle = whole.interpret(&parameters, feeds.iter().cloned());
    let portable = whole
        .lower(Numerics::Portable)
        .forward(&parameters, feeds.iter().cloned());
    let exact_plan = given.lower(Numerics::Exact);
    let portable_plan = given.lower(Numerics::Portable);

    for form in ["cloned", "dense"] {
        let prepare = |tensor: &Tensor<E>| match form {
            "dense" => rematerialized(tensor),
            _ => tensor.clone(),
        };
        let handed = |run: &Run<E>| -> Vec<(Symbol, Tensor<E>)> {
            let payloads = cut.iter().map(|&symbol| (symbol, prepare(run.of(symbol))));
            feeds.iter().cloned().chain(payloads).collect()
        };
        let interpreted = given.interpret(&parameters, handed(&oracle));
        let exact = exact_plan.forward(&parameters, handed(&oracle));
        let vectorized = portable_plan.forward(&parameters, handed(&portable));
        for &root in roots {
            let nodes: Vec<usize> = cut.iter().map(|symbol| symbol.index()).collect();
            let context = format!(
                "{name}: node {} given nodes {nodes:?}, {form}",
                root.index()
            );
            assert_eq!(
                bits(interpreted.of(root)),
                bits(oracle.of(root)),
                "interpreted {context}"
            );
            assert_eq!(
                bits(exact.of(root)),
                bits(oracle.of(root)),
                "exact {context}"
            );
            assert_eq!(
                bits(vectorized.of(root)),
                bits(portable.of(root)),
                "portable {context}"
            );
        }
    }
}

/// Sweeps the law over every network of the catalog, cutting at every
/// computed node in turn.
fn sweep_single_cuts<E: Literal>() {
    for (name, recorded) in catalog::<E>() {
        let computed = recorded.computed();
        assert!(computed.len() >= 5, "{name} has too little to cut");
        for cut in computed {
            assert_law(name, &recorded, &[cut]);
        }
    }
}

#[test]
fn the_law_holds_at_every_computed_node_in_f64() {
    sweep_single_cuts::<f64>();
}

#[test]
fn the_law_holds_at_every_computed_node_in_f32() {
    sweep_single_cuts::<f32>();
}

#[test]
fn the_law_holds_for_several_givens() {
    // Any two computed nodes may be given together unless one hides
    // the other, so every pair whose declaration is legal is swept:
    // disjoint branches, and one given upstream of another.
    for (name, recorded) in [
        ("perceptron", perceptron::<f64>()),
        ("training", training()),
    ] {
        let computed = recorded.computed();
        let mut pairs = 0;
        for (position, &earlier) in computed.iter().enumerate() {
            for &later in &computed[position + 1..] {
                let still_reached = recorded
                    .network
                    .entry(recorded.roots.iter().copied())
                    .given([later])
                    .lower(Numerics::Exact)
                    .nodes()
                    .any(|node| node.symbol() == earlier);
                if !still_reached {
                    continue;
                }
                assert_law(name, &recorded, &[earlier, later]);
                assert_law(name, &recorded, &[later, earlier]);
                pairs += 1;
            }
        }
        assert!(pairs > 0, "{name} has no legal pair of givens");
    }
}

/// Records `inner = x * x`, `outer = tanh(inner)`, and
/// `result = outer * inner`, where giving `outer` still leaves a path
/// from the result to `inner`. Returns `[x, inner, outer, result]`.
fn skip_connection() -> (Network<f64>, [Symbol; 4]) {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([3], [1.0, 2.0, 3.0]));
    let inner = x * x;
    let outer = inner.tanh();
    let result = outer * inner;
    let symbols = [x.symbol(), inner.symbol(), outer.symbol(), result.symbol()];
    (tape.into_network(), symbols)
}

#[test]
fn a_given_upstream_of_another_is_read_by_its_own_path() {
    let (network, [_, inner, outer, result]) = skip_connection();
    let plan = network
        .entry([result])
        .given([inner, outer])
        .lower(Numerics::Exact);
    let scheduled: Vec<Symbol> = plan.nodes().map(|node| node.symbol()).collect();
    assert_eq!(scheduled, [inner, outer, result]);
    let run = plan.forward(
        &network.parameters(),
        [
            (outer, Tensor::new([3], [2.0, 3.0, 4.0])),
            (inner, Tensor::new([3], [5.0, 6.0, 7.0])),
        ],
    );
    assert_eq!(run.of(result).to_vec(), [10.0, 18.0, 28.0]);
}

#[test]
fn a_cut_that_does_not_separate_leaves_the_other_path_computed() {
    let (network, [x, inner, outer, result]) = skip_connection();
    let parameters = network.parameters();
    let fed = Tensor::new([3], [0.5, -0.25, 1.5]);
    let whole = network
        .entry([result])
        .observe([outer])
        .interpret(&parameters, [(x, fed.clone())]);

    let plan = network
        .entry([result])
        .given([outer])
        .lower(Numerics::Exact);
    let scheduled: Vec<Symbol> = plan.nodes().map(|node| node.symbol()).collect();
    assert_eq!(scheduled, [x, inner, outer, result]);

    let lawful = plan.forward(
        &parameters,
        [(x, fed.clone()), (outer, whole.of(outer).clone())],
    );
    assert_eq!(bits(lawful.of(result)), bits(whole.of(result)));

    // Another payload replaces `outer` alone: `inner` still follows
    // the input.
    let ones = Tensor::filled([3], 1.0);
    let patched = plan.forward(&parameters, [(x, fed.clone()), (outer, ones)]);
    assert_eq!(patched.of(result).to_vec(), [0.25, 0.0625, 2.25]);
}

/// Returns the kinds of the groups `plan` fuses.
fn fused_kinds(plan: &Plan<f64>) -> Vec<PatternKind> {
    plan.patterns().iter().map(|group| group.kind()).collect()
}

#[test]
fn a_cut_inside_or_at_the_root_of_a_group_unfuses_it() {
    let recorded = convolution::<f64>();
    let Recorded { network, roots, .. } = &recorded;
    let groups = network
        .entry(roots.iter().copied())
        .lower(Numerics::Exact)
        .patterns();
    let kinds: Vec<PatternKind> = groups.iter().map(|group| group.kind()).collect();
    assert!(kinds.contains(&PatternKind::WindowProduct));
    assert!(kinds.contains(&PatternKind::ReduceWindow));

    for group in &groups {
        assert!(group.nodes().len() > 1);
        for &cut in group.nodes() {
            let plan = network
                .entry(roots.iter().copied())
                .given([cut])
                .lower(Numerics::Exact);
            assert!(
                !fused_kinds(&plan).contains(&group.kind()),
                "node {} is cut, yet its {:?} group still fuses",
                cut.index(),
                group.kind()
            );
            assert_law("convolution", &recorded, &[cut]);
        }
    }
}

#[test]
fn a_cut_outside_a_group_leaves_it_fused() {
    // The pool reads the rectified features: given them, the pool
    // still fuses and the convolution is not scheduled at all.
    let tape: Tape<f64> = Tape::new();
    let image = tape.input(ramp::<f64>(&[1, 1, 5, 5], 1, 8.0));
    let weights = tape.parameter(ramp::<f64>(&[2, 1, 2, 2], 2, 16.0));
    let bias = tape.parameter(ramp::<f64>(&[2], 3, 16.0));
    let features = conv2d(image, weights, bias, 1, 0).relu();
    let pooled = max_pool(features, 2, 2).symbol();
    let features = features.symbol();
    let recorded = Recorded {
        network: tape.into_network(),
        roots: vec![pooled],
        feeds: Vec::new(),
    };
    let plan = recorded
        .network
        .entry([pooled])
        .given([features])
        .lower(Numerics::Exact);
    assert_eq!(fused_kinds(&plan), [PatternKind::ReduceWindow]);
    assert_law("pool", &recorded, &[features]);
}

/// A recorded scalar chain and the name of each of its nodes.
struct Chain {
    network: Network<f64>,
    weight: Symbol,
    input: Symbol,
    leaf: Symbol,
    hidden: Symbol,
    square: Symbol,
    result: Symbol,
    unrelated: Symbol,
}

/// Records `hidden = weight * input`, `square = hidden * hidden`, and
/// `result = square + leaf`, beside `unrelated = input * leaf`, at
/// `weight = 2`, `input = 3`, and `leaf = 1`.
fn chain() -> Chain {
    let tape: Tape<f64> = Tape::new();
    let weight = tape.parameter(2.0);
    let input = tape.input(3.0);
    let leaf = tape.leaf(1.0);
    let hidden = weight * input;
    let square = hidden * hidden;
    let result = square + leaf;
    let unrelated = input * leaf;
    let (weight, input, leaf) = (weight.symbol(), input.symbol(), leaf.symbol());
    let (hidden, square) = (hidden.symbol(), square.symbol());
    let (result, unrelated) = (result.symbol(), unrelated.symbol());
    Chain {
        network: tape.into_network(),
        weight,
        input,
        leaf,
        hidden,
        square,
        result,
        unrelated,
    }
}

/// Lowers the entry over `chain`'s result given `given`.
fn lower_given(chain: &Chain, given: &[Symbol]) -> Plan<f64> {
    chain
        .network
        .entry([chain.result])
        .given(given.iter().copied())
        .lower(Numerics::Exact)
}

#[test]
#[should_panic(expected = "the given value at node 3 was not fed")]
fn a_plan_run_must_feed_its_givens() {
    let chain = chain();
    let plan = lower_given(&chain, &[chain.hidden]);
    plan.forward(&chain.network.parameters(), []);
}

#[test]
#[should_panic(expected = "the given value at node 3 was not fed")]
fn an_interpreted_run_must_feed_its_givens() {
    let chain = chain();
    chain
        .network
        .entry([chain.result])
        .given([chain.hidden])
        .interpret(&chain.network.parameters(), []);
}

#[test]
#[should_panic(expected = "the given value at node 6 reaches no declared result")]
fn a_given_of_another_expression_is_refused() {
    let chain = chain();
    lower_given(&chain, &[chain.unrelated]);
}

#[test]
#[should_panic(expected = "the given value at node 3 reaches no declared result")]
fn a_given_hidden_behind_another_is_refused() {
    let chain = chain();
    lower_given(&chain, &[chain.hidden, chain.square]);
}

#[test]
#[should_panic(expected = "the given value at node 3 reaches no declared result")]
fn the_interpreter_refuses_a_hidden_given_too() {
    let chain = chain();
    let payload = Tensor::filled([], 6.0);
    chain
        .network
        .entry([chain.result])
        .given([chain.hidden, chain.square])
        .interpret(
            &chain.network.parameters(),
            [(chain.hidden, payload.clone()), (chain.square, payload)],
        );
}

#[test]
#[should_panic(expected = "node 0 is a parameter and cannot be given")]
fn a_parameter_cannot_be_given() {
    let chain = chain();
    lower_given(&chain, &[chain.weight]);
}

#[test]
#[should_panic(expected = "node 2 is a leaf and cannot be given")]
fn a_leaf_cannot_be_given() {
    let chain = chain();
    lower_given(&chain, &[chain.leaf]);
}

#[test]
#[should_panic(expected = "symbol belongs to a different network")]
fn a_symbol_of_another_network_cannot_be_given() {
    let (one, other) = (chain(), chain());
    lower_given(&one, &[other.hidden]);
}

#[test]
#[should_panic(expected = "given a computed value cannot answer engine `backward`")]
fn a_given_computed_value_and_backward_do_not_lower_together() {
    let chain = chain();
    chain
        .network
        .entry([chain.result])
        .given([chain.hidden])
        .backward()
        .lower(Numerics::Exact);
}

#[test]
#[should_panic(expected = "this run was given a computed value")]
fn an_interpreted_run_given_a_computed_value_refuses_backward() {
    let chain = chain();
    let run = chain
        .network
        .entry([chain.result])
        .given([chain.hidden])
        .interpret(
            &chain.network.parameters(),
            [(chain.hidden, Tensor::filled([], 6.0))],
        );
    run.backward(chain.result);
}

#[test]
#[should_panic(expected = "an interior value is fed once an entry declares it `given`")]
fn a_plan_refuses_an_interior_feed_that_was_not_declared() {
    let chain = chain();
    let plan = lower_given(&chain, &[]);
    plan.forward(
        &chain.network.parameters(),
        [(chain.hidden, Tensor::filled([], 6.0))],
    );
}

#[test]
#[should_panic(expected = "an interior value is fed once an entry declares it `given`")]
fn the_interpreter_refuses_an_interior_feed_that_was_not_declared() {
    let chain = chain();
    chain.network.entry([chain.result]).interpret(
        &chain.network.parameters(),
        [(chain.hidden, Tensor::filled([], 6.0))],
    );
}

#[test]
#[should_panic(expected = "fed payload must match the input's recorded shape")]
fn a_given_payload_is_held_to_the_recorded_shape() {
    let chain = chain();
    let plan = lower_given(&chain, &[chain.hidden]);
    plan.forward(
        &chain.network.parameters(),
        [(chain.hidden, Tensor::filled([2], 6.0))],
    );
}

#[test]
#[should_panic(expected = "the given value at node 1 was not fed")]
fn a_given_input_loses_its_default_in_a_plan() {
    let chain = chain();
    let plan = lower_given(&chain, &[chain.input]);
    plan.forward(&chain.network.parameters(), []);
}

#[test]
#[should_panic(expected = "the given value at node 1 was not fed")]
fn a_given_input_loses_its_default_in_the_interpreter() {
    let chain = chain();
    chain
        .network
        .entry([chain.result])
        .given([chain.input])
        .interpret(&chain.network.parameters(), []);
}

#[test]
fn a_given_input_still_answers_backward() {
    // Nothing is cut, so the reverse scan covers the whole function:
    // `result = (w x)^2 + 1` at `w = 2`, `x = 5`.
    let chain = chain();
    let parameters = chain.network.parameters();
    let entry = chain.network.entry([chain.result]).given([chain.input]);
    let feed = || [(chain.input, Tensor::filled([], 5.0))];
    let interpreted = entry.interpret(&parameters, feed());
    let trained = chain
        .network
        .entry([chain.result])
        .given([chain.input])
        .backward()
        .lower(Numerics::Exact)
        .forward(&parameters, feed());
    for run in [interpreted, trained] {
        assert_eq!(run.of(chain.result).scalar(), 101.0);
        let gradients = run.backward(chain.result);
        assert_eq!(gradients.of(chain.weight).scalar(), 100.0);
        assert_eq!(gradients.of(chain.input).scalar(), 40.0);
    }
}

#[test]
fn recorded_gradients_keep_the_paths_through_a_given() {
    let tape: Tape<f64> = Tape::new();
    let a = tape.parameter(2.0);
    let x = tape.input(3.0);
    let h = a * x;
    let loss = h * h * a;
    let adjoints = tape.differentiate(loss, [a, h]);
    let (by_a, by_h) = (adjoints.of(a.symbol()), adjoints.of(h.symbol()));
    let h = h.symbol();
    let network = tape.into_network();
    let parameters = network.parameters();
    let entry = network.entry([by_a, by_h]).given([h]);
    let plan = entry.lower(Numerics::Exact);
    let answers = |payload: f64| {
        let feeds = [(h, Tensor::filled([], payload))];
        let planned = plan.forward(&parameters, feeds.clone());
        let interpreted = entry.interpret(&parameters, feeds);
        let pair = [planned.of(by_a).scalar(), planned.of(by_h).scalar()];
        assert_eq!(
            pair,
            [interpreted.of(by_a).scalar(), interpreted.of(by_h).scalar()]
        );
        pair
    };

    // Fed what the graph computes, `6`, both are the whole graph's.
    assert_eq!(answers(6.0), [108.0, 24.0]);
    // Fed `10`, the gradient at the cut is exact for the slice,
    // `2 h a`. The one in `a` is not the slice's derivative, which is
    // `h^2 = 100`: `a` is upstream of the given, so its recorded
    // gradient still adds the path through it, `40 * 3`.
    assert_eq!(answers(10.0), [220.0, 40.0]);
}

#[test]
fn givens_keep_declaration_order_and_count_once() {
    let (network, [x, inner, outer, result]) = skip_connection();
    let plan = network
        .entry([result])
        .given([outer, inner, outer])
        .given([inner])
        .lower(Numerics::Exact);
    assert_eq!(plan.givens(), [outer, inner]);
    let run = plan.forward(
        &network.parameters(),
        [
            (inner, Tensor::filled([3], 2.0)),
            (outer, Tensor::filled([3], 3.0)),
        ],
    );
    assert_eq!(run.of(result).to_vec(), [6.0, 6.0, 6.0]);

    let mixed = network
        .entry([result])
        .given([outer, x])
        .lower(Numerics::Exact);
    assert_eq!(mixed.givens(), [outer, x]);
    let whole = network.entry([result]).lower(Numerics::Exact);
    assert!(whole.givens().is_empty());
}

#[test]
fn a_given_root_reads_back_what_was_fed() {
    let chain = chain();
    let parameters = chain.network.parameters();
    let entry = chain.network.entry([chain.hidden]).given([chain.hidden]);
    let plan = entry.lower(Numerics::Exact);
    assert_eq!(plan.nodes().count(), 1);
    let feed = || [(chain.hidden, Tensor::filled([], 42.0))];
    let planned = plan.forward(&parameters, feed());
    let interpreted = entry.interpret(&parameters, feed());
    assert_eq!(planned.of(chain.hidden).scalar(), 42.0);
    assert_eq!(interpreted.of(chain.hidden).scalar(), 42.0);
}

#[test]
fn a_cut_respells_the_node_in_its_own_plan_alone() {
    let chain = chain();
    let recorded = chain.network.describe();
    let plan = lower_given(&chain, &[chain.hidden]);

    let node = plan.node(chain.hidden);
    assert_eq!(*node.opcode(), Opcode::Input);
    assert!(node.operands().is_empty());

    let node = chain.network.node(chain.hidden);
    assert_eq!(*node.opcode(), Opcode::Mul);
    assert_eq!(node.operands(), [chain.weight, chain.input]);
    assert_eq!(chain.network.describe(), recorded);

    // The network and a later plan still compute the node.
    let parameters = chain.network.parameters();
    let whole = lower_given(&chain, &[]).forward(&parameters, []);
    assert_eq!(whole.of(chain.result).scalar(), 37.0);
    let oracle = chain.network.forward(&parameters, []);
    assert_eq!(oracle.of(chain.hidden).scalar(), 6.0);
}

#[test]
fn describe_lists_the_givens_only_when_there_are_some() {
    let (network, [_, inner, outer, result]) = skip_connection();
    let given = network
        .entry([result])
        .given([outer, inner])
        .lower(Numerics::Exact)
        .describe();
    assert!(
        given.lines().any(|line| line == "given: nodes 2, 1"),
        "{given}"
    );
    let whole = network.entry([result]).lower(Numerics::Exact).describe();
    assert!(!whole.contains("given:"), "{whole}");
}

#[test]
fn a_detached_entry_keeps_its_givens() {
    let chain = chain();
    let entry = chain
        .network
        .entry([chain.result])
        .given([chain.hidden])
        .into_entry();
    assert_eq!(entry.given, [chain.hidden]);
    let declared = Entry::roots([chain.result]).given([chain.hidden]);
    assert_eq!(declared.given, entry.given);

    // An input recorded after the entry was stored takes the slot a
    // cut of the shorter network would have used for the given.
    let tape = chain.network.into_tape();
    let late = tape.input(50.0);
    let shifted = tape.resolve(chain.result) + late;
    let (late, shifted) = (late.symbol(), shifted.symbol());
    let network = tape.into_network();
    let parameters = network.parameters();

    let plan = network.compile(entry.clone(), Numerics::Exact);
    assert_eq!(plan.givens(), [chain.hidden]);
    let run = plan.forward(&parameters, [(chain.hidden, Tensor::filled([], 4.0))]);
    assert_eq!(run.of(chain.result).scalar(), 17.0);

    let plan = network.compile(entry.observe([shifted]), Numerics::Exact);
    let feeds = [(chain.hidden, Tensor::filled([], 4.0))];
    let run = plan.forward(&parameters, feeds.clone());
    assert_eq!(run.of(shifted).scalar(), 67.0);
    let [given] = feeds;
    let run = plan.forward(&parameters, [(late, Tensor::filled([], 1.0)), given]);
    assert_eq!(run.of(shifted).scalar(), 18.0);
}

#[test]
fn identical_layers_sliced_from_one_recording_share_a_fingerprint() {
    let tape: Tape<f64> = Tape::new();
    let input = tape.input(ramp::<f64>(&[2, 4], 1, 8.0));
    let layers = [2, 3].map(|seed| {
        let weights = tape.parameter(ramp::<f64>(&[4, 4], seed, 16.0));
        let bias = tape.parameter(ramp::<f64>(&[4], seed + 10, 16.0));
        (weights, bias)
    });
    let mut streams = vec![input.exp()];
    for (weights, bias) in layers {
        let product = streams[streams.len() - 1].matmul(weights);
        streams.push((product + bias.broadcast_along_like(0, product)).tanh());
    }
    let streams: Vec<Symbol> = streams.iter().map(|stream| stream.symbol()).collect();
    let network = tape.into_network();
    let parameters = network.parameters();

    let slices: Vec<Plan<f64>> = streams
        .windows(2)
        .map(|boundary| {
            network
                .entry([boundary[1]])
                .given([boundary[0]])
                .lower(Numerics::Exact)
        })
        .collect();
    let fingerprint = slices[0].fingerprint();
    assert_eq!(slices[1].fingerprint(), fingerprint);
    let prefix = network.entry([streams[1]]).lower(Numerics::Exact);
    assert_ne!(prefix.fingerprint(), fingerprint);

    let packed: Vec<Vec<f64>> = slices
        .iter()
        .map(|slice| slice.sources(&parameters).of(fingerprint).to_vec())
        .collect();
    assert_eq!(packed[0].len(), 4 * 4 + 4);
    assert_eq!(packed[0].len(), packed[1].len());
    assert_ne!(packed[0], packed[1]);
}
