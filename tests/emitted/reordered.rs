/// Computes the plan `ffd737164a910122` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 6 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `subtrahend`: node 1, shaped `[2, 3]`.
/// - `minuend`: node 0, shaped `[2, 3]`.
///
/// # Returns
/// The values of node 4, shaped `[2, 3]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn reordered<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    subtrahend: &[E; 6],
    minuend: &[E; 6],
) -> [E; 6] {
    let input_1 = subtrahend;
    let input_0 = minuend;
    let sources = sources.of(topos::Fingerprint::new(0xffd7_3716_4a91_0122));

    //    0  Input                             [2, 3]
    //    1  Input                             [2, 3]
    //    2  Parameter                         [2, 3]
    let parameter_2 = &sources[0..6];

    //    3  Sub            0, 1               [2, 3]
    //    4  Mul            3, 2               [2, 3]
    let mut value_4 = [E::zero(); 6];
    for index in 0..6 {
        value_4[index] = (input_0[index] - input_1[index]) * parameter_2[index];
    }

    value_4
}
