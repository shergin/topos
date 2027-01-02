/// Computes the plan `838df57fa3f5b884` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 768 elements in arrays on its stack, 576 of them in 3 slots that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[12, 8]`.
///
/// # Returns
/// The values of node 11, shaped `[12, 16]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn slot_deferred<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 96],
) -> [E; 192] {
    let sources = sources.of(topos::Fingerprint::new(0x838d_f57f_a3f5_b884));
    let mut slot_0 = [E::zero(); 192];
    let mut slot_1 = [E::zero(); 192];
    let mut slot_2 = [E::zero(); 192];

    //    0  Input                             [12, 8]
    //    1  Parameter                         [8, 16]
    let parameter_1 = &sources[0..128];

    //    2  Parameter                         [12, 16]
    let parameter_2 = &sources[128..320];

    //    3  Parameter                         [8, 16]
    let parameter_3 = &sources[320..448];

    //    4  Parameter                         [16, 16]
    let parameter_4 = &sources[448..704];

    //    5  MatMul         0, 1               [12, 16]
    let value_5 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [8, 1],
            parameter_1, [16, 1],
            12, 8, 16,
        ),
        value_5,
    );

    //    6  Mul            5, 2               [12, 16]
    //    7  Sub            6, 2               [12, 16]
    //    8  MatMul         0, 3               [12, 16]
    let value_8 = &mut slot_1;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [8, 1],
            parameter_3, [16, 1],
            12, 8, 16,
        ),
        value_8,
    );

    //    9  MatMul         8, 4               [12, 16]
    let value_9 = &mut slot_2;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_8, [16, 1],
            parameter_4, [16, 1],
            12, 16, 16,
        ),
        value_9,
    );

    //   10  MatMul         9, 4               [12, 16]
    let value_10 = &mut slot_1;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_9, [16, 1],
            parameter_4, [16, 1],
            12, 16, 16,
        ),
        value_10,
    );

    //   11  Add            7, 10              [12, 16]
    let mut value_11 = [E::zero(); 192];
    for index in 0..192 {
        value_11[index] = ((value_5[index] * parameter_2[index]) - parameter_2[index]) + value_10[index];
    }

    value_11
}
