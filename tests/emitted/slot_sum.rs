/// Computes the plan `22e98242feb7dfc7` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 769 elements in arrays on its stack, 576 of them in 3 slots that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[12, 8]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 7, shaped `[]`
/// - node 10, shaped `[16, 12]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn slot_sum<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 96],
) -> ([E; 1], [E; 192]) {
    let sources = sources.of(topos::Fingerprint::new(0x22e9_8242_feb7_dfc7));
    let mut slot_0 = [E::zero(); 192];
    let mut slot_1 = [E::zero(); 192];
    let mut slot_2 = [E::zero(); 192];

    //    0  Input                             [12, 8]
    //    1  Parameter                         [8, 16]
    let parameter_1 = &sources[0..128];

    //    2  Parameter                         [16, 16]
    let parameter_2 = &sources[128..384];

    //    3  MatMul         0, 1               [12, 16]
    let value_3 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [8, 1],
            parameter_1, [16, 1],
            12, 8, 16,
        ),
        value_3,
    );

    //    4  Permute        3  order=[1, 0]    [16, 12]
    //    5  MatMul         2, 4               [16, 12]
    let value_5 = &mut slot_1;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            parameter_2, [16, 1],
            value_3, [1, 16],
            16, 16, 12,
        ),
        value_5,
    );

    //    6  MatMul         2, 5               [16, 12]
    let value_6 = &mut slot_2;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            parameter_2, [16, 1],
            value_5, [12, 1],
            16, 16, 12,
        ),
        value_6,
    );

    //    7  Sum            4                  []
    let value_4 = &mut slot_1;
    for index_0 in 0..16 {
        for index_1 in 0..12 {
            value_4[index_0 * 12 + index_1] = value_3[index_0 + index_1 * 16];
        }
    }
    let value_7 = {
        let mut total = value_4[0].promote();
        for index in 1..192 {
            total = total + value_4[index].promote();
        }
        [E::demote(total)]
    };

    //    8  MatMul         2, 6               [16, 12]
    let value_8 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            parameter_2, [16, 1],
            value_6, [12, 1],
            16, 16, 12,
        ),
        value_8,
    );

    //    9  MatMul         2, 8               [16, 12]
    let value_9 = &mut slot_2;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            parameter_2, [16, 1],
            value_8, [12, 1],
            16, 16, 12,
        ),
        value_9,
    );

    //   10  Sub            4, 9               [16, 12]
    let mut value_10 = [E::zero(); 192];
    for index in 0..192 {
        value_10[index] = value_4[index] - value_9[index];
    }

    (value_7, value_10)
}
