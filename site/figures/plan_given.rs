{
    use topos::{Numerics, Tape, Tensor};

    let tape: Tape<f32> = Tape::new();
    let weights = tape.parameter(Tensor::new([2, 2], [0.5_f32, -0.25, 0.25, 0.4]));
    let input = tape.input(Tensor::new([1, 2], [1.0_f32, 2.0]));
    let hidden = input.matmul(weights).tanh();
    let loss = (hidden * hidden).sum();
    let (hidden, loss) = (hidden.symbol(), loss.symbol());
    let network = tape.into_network();
    let parameters = network.parameters();

    let whole = network.entry([loss]).observe([hidden]).lower(Numerics::Portable);
    let tail = network.entry([loss]).given([hidden]).lower(Numerics::Portable);

    // Fed the value the whole run computed there, the tail answers the same bits.
    let whole_run = whole.forward(&parameters, []);
    let tail_run = tail.forward(&parameters, [(hidden, whole_run.of(hidden).clone())]);
    assert_eq!(tail_run.of(loss).to_vec(), whole_run.of(loss).to_vec());

    show::panels([
        ("observe hidden", show::spec_marked(whole.describe(), [hidden.index()])),
        ("given hidden", show::spec_marked(tail.describe(), [hidden.index()])),
    ])
}
