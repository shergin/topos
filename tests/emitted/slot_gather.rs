/// Computes the plan `76f21db0da38c9d9` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 588 elements in arrays on its stack, 288 of them in 1 slot that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, the row indices of a selection shaped `[16, 9]`.
///
/// # Returns
/// The values of node 8, shaped `[16, 12]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn slot_gather<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[usize; 16],
) -> [E; 192] {
    let sources = sources.of(topos::Fingerprint::new(0x76f2_1db0_da38_c9d9));
    let mut slot_0 = [E::zero(); 288];

    //    0  Input                             [16, 9]
    //    1  Parameter                         [9, 8]
    let parameter_1 = &sources[0..72];

    //    2  Parameter                         [8, 32]
    let parameter_2 = &sources[72..328];

    //    3  Parameter                         [32, 12]
    let parameter_3 = &sources[328..712];

    //    4  Parameter                         [16, 12]
    let parameter_4 = &sources[712..904];

    //    5  MatMul         1, 2               [9, 32]
    let value_5 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            parameter_1, [8, 1],
            parameter_2, [32, 1],
            9, 8, 32,
        ),
        value_5,
    );

    //    6  MatMul         5, 3               [9, 12]
    let mut value_6 = [E::zero(); 108];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_5, [32, 1],
            parameter_3, [12, 1],
            9, 32, 12,
        ),
        &mut value_6,
    );

    //    7  Gather         6, 0               [16, 12]
    let value_7 = slot_0.first_chunk_mut::<192>().expect("the slot holds the value");
    for index_0 in 0..16 {
        let row = input_0[index_0];
        assert!(row < 9, "a selection index is outside the vocabulary");
        for index_1 in 0..12 {
            value_7[index_0 * 12 + index_1] = value_6[row * 12 + index_1];
        }
    }

    //    8  Sub            7, 4               [16, 12]
    let mut value_8 = [E::zero(); 192];
    for index in 0..192 {
        value_8[index] = value_7[index] - parameter_4[index];
    }

    value_8
}
