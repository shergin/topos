/// Computes the plan `a96923163636971b` under `Numerics::Fast`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input`: node 0, shaped `[4, 64]`.
///
/// # Returns
/// The values of node 9, shaped `[4, 1]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn products_fast<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input: &[E; 256],
) -> [E; 4] {
    let input_0 = input;
    let sources = sources.of(topos::Fingerprint::new(0xa969_2316_3636_971b));

    //    0  Input                             [4, 64]
    //    1  Parameter                         [96, 64]
    let parameter_1 = &sources[0..6144];

    //    2  Parameter                         [96, 1]
    let parameter_2 = &sources[6144..6240];

    //    3  Leaf                              []
    let leaf_3 = &sources[6240..6241];

    //    4  Permute        1  order=[1, 0]    [64, 96]
    //    5  MatMul         0, 4               [4, 96]
    let mut value_5 = [E::zero(); 384];
    let task = || topos::GemmTask::new(
        input_0, [64, 1],
        parameter_1, [1, 64],
        4, 64, 96,
    );
    if !task().offer(topos::Numerics::Fast, &mut value_5) {
        topos::reference::multiply_into(&task(), &mut value_5);
    }

    //    6  Broadcast      3  shape=[4, 96]   [4, 96]
    //    7  Mul            5, 6               [4, 96]
    //    8  Tanh           7                  [4, 96]
    let mut value_8 = [E::zero(); 384];
    for index in 0..384 {
        value_8[index] = (value_5[index] * leaf_3[0]).fast(topos::MapOperation::Tanh);
    }

    //    9  MatMul         8, 2               [4, 1]
    let mut value_9 = [E::zero(); 4];
    let task = || topos::GemmTask::new(
        &value_8, [96, 1],
        parameter_2, [1, 1],
        4, 96, 1,
    );
    if !task().offer(topos::Numerics::Fast, &mut value_9) {
        topos::reference::multiply_into(&task(), &mut value_9);
    }

    value_9
}
