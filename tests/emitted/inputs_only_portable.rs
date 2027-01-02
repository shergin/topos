/// Computes the plan `ab83d91e8d2fa94f` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 10 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[2, 3]`.
/// - `input_1`: node 1, shaped `[3, 2]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 2, shaped `[2, 2]`
/// - node 4, shaped `[2, 3]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn inputs_only_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 6],
    input_1: &[E; 6],
) -> ([E; 4], [E; 6]) {
    let _ = sources.of(topos::Fingerprint::new(0xab83_d91e_8d2f_a94f));

    //    0  Input                             [2, 3]
    //    1  Input                             [3, 2]
    //    2  MatMul         0, 1               [2, 2]
    let mut value_2 = [E::zero(); 4];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [3, 1],
            input_1, [2, 1],
            2, 3, 2,
        ),
        &mut value_2,
    );

    //    3  Exp            0                  [2, 3]
    //    4  Sub            0, 3               [2, 3]
    let mut value_4 = [E::zero(); 6];
    for index in 0..6 {
        value_4[index] = input_0[index] - input_0[index].fast(topos::MapOperation::Exp);
    }

    (value_2, value_4)
}
