/// Computes the plan `8c537752e1ffe1c7` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 36 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[3, 4]`.
/// - `input_5`: node 5, shaped `[3, 6]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 9, shaped `[3, 4]`
/// - node 8, shaped `[3, 4]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn sliced_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 12],
    input_5: &[E; 18],
) -> ([E; 12], [E; 12]) {
    let sources = sources.of(topos::Fingerprint::new(0x8c53_7752_e1ff_e1c7));

    //    0  Input                             [3, 4]
    //    2  Parameter                         [6, 4]
    let parameter_2 = &sources[0..24];

    //    3  Parameter                         [3, 4]
    let parameter_3 = &sources[24..36];

    //    5  Input                             [3, 6]
    //    6  MatMul         5, 2               [3, 4]
    let mut value_6 = [E::zero(); 12];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_5, [6, 1],
            parameter_2, [4, 1],
            3, 6, 4,
        ),
        &mut value_6,
    );

    //    7  Mul            0, 3               [3, 4]
    //    8  Add            6, 7               [3, 4]
    let mut value_8 = [E::zero(); 12];
    for index in 0..12 {
        value_8[index] = value_6[index] + (input_0[index] * parameter_3[index]);
    }

    //    9  Tanh           8                  [3, 4]
    let mut value_9 = [E::zero(); 12];
    for index in 0..12 {
        value_9[index] = value_8[index].fast(topos::MapOperation::Tanh);
    }

    (value_9, value_8)
}
