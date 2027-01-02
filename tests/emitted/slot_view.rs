/// Computes the plan `6458755d82f837ac` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 804 elements in arrays on its stack, 576 of them in 3 slots that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[12, 8]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 5, shaped `[16, 12]`
/// - node 9, shaped `[12, 3]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn slot_view<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 96],
) -> ([E; 192], [E; 36]) {
    let sources = sources.of(topos::Fingerprint::new(0x6458_755d_82f8_37ac));
    let mut slot_0 = [E::zero(); 192];
    let mut slot_1 = [E::zero(); 192];
    let mut slot_2 = [E::zero(); 192];

    //    0  Input                             [12, 8]
    //    1  Parameter                         [8, 16]
    let parameter_1 = &sources[0..128];

    //    2  Parameter                         [16, 16]
    let parameter_2 = &sources[128..384];

    //    3  Parameter                         [16, 3]
    let parameter_3 = &sources[384..432];

    //    4  MatMul         0, 1               [12, 16]
    let value_4 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [8, 1],
            parameter_1, [16, 1],
            12, 8, 16,
        ),
        value_4,
    );

    //    5  Permute        4  order=[1, 0]    [16, 12]
    //    6  MatMul         4, 2               [12, 16]
    let value_6 = &mut slot_1;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_4, [16, 1],
            parameter_2, [16, 1],
            12, 16, 16,
        ),
        value_6,
    );

    //    7  MatMul         6, 2               [12, 16]
    let value_7 = &mut slot_2;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_6, [16, 1],
            parameter_2, [16, 1],
            12, 16, 16,
        ),
        value_7,
    );

    //    8  MatMul         7, 2               [12, 16]
    let value_8 = &mut slot_1;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_7, [16, 1],
            parameter_2, [16, 1],
            12, 16, 16,
        ),
        value_8,
    );

    //    9  MatMul         8, 3               [12, 3]
    let mut value_9 = [E::zero(); 36];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_8, [16, 1],
            parameter_3, [3, 1],
            12, 16, 3,
        ),
        &mut value_9,
    );

    // Result 5 is a view: its elements are copied out.
    let mut value_5 = [E::zero(); 192];
    for index_0 in 0..16 {
        for index_1 in 0..12 {
            value_5[index_0 * 12 + index_1] = value_4[index_0 + index_1 * 16];
        }
    }

    (value_5, value_9)
}
