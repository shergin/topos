/// Computes the plan `071b134fb139e092` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 720 elements in arrays on its stack, 432 of them in 2 slots that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[12, 8]`.
///
/// # Returns
/// The values of node 7, shaped `[12, 24]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn slot_pad<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 96],
) -> [E; 288] {
    let sources = sources.of(topos::Fingerprint::new(0x071b_134f_b139_e092));
    let mut slot_0 = [E::zero(); 288];
    let mut slot_1 = [E::zero(); 144];

    //    0  Input                             [12, 8]
    //    1  Parameter                         [8, 24]
    let parameter_1 = &sources[0..192];

    //    2  Parameter                         [24, 12]
    let parameter_2 = &sources[192..480];

    //    3  Parameter                         [12, 24]
    let parameter_3 = &sources[480..768];

    //    4  MatMul         0, 1               [12, 24]
    let value_4 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [8, 1],
            parameter_1, [24, 1],
            12, 8, 24,
        ),
        value_4,
    );

    //    5  MatMul         4, 2               [12, 12]
    let value_5 = &mut slot_1;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_4, [24, 1],
            parameter_2, [12, 1],
            12, 24, 12,
        ),
        value_5,
    );

    //    6  Pad            5  axis=1 start=5 full_extent=24 [12, 24]
    let value_6 = &mut slot_0;
    value_6.fill(E::zero());
    for index_0 in 0..12 {
        for index_1 in 0..12 {
            value_6[5 + index_0 * 24 + index_1] = value_5[index_0 * 12 + index_1];
        }
    }

    //    7  Sub            6, 3               [12, 24]
    let mut value_7 = [E::zero(); 288];
    for index in 0..288 {
        value_7[index] = value_6[index] - parameter_3[index];
    }

    value_7
}
