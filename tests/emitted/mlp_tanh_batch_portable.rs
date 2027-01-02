/// Computes the plan `175a6beb15002e73` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 152 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[4, 8]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 11, shaped `[4, 3]`
/// - node 8, shaped `[4, 16]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn mlp_tanh_batch_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 32],
) -> ([E; 12], [E; 64]) {
    let sources = sources.of(topos::Fingerprint::new(0x175a_6beb_1500_2e73));

    //    0  Input                             [4, 8]
    //    1  Parameter                         [8, 16]
    let parameter_1 = &sources[0..128];

    //    2  Parameter                         [16]
    let parameter_2 = &sources[128..144];

    //    3  Parameter                         [16, 3]
    let parameter_3 = &sources[144..192];

    //    4  Parameter                         [3]
    let parameter_4 = &sources[192..195];

    //    5  MatMul         0, 1               [4, 16]
    let mut value_5 = [E::zero(); 64];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [8, 1],
            parameter_1, [16, 1],
            4, 8, 16,
        ),
        &mut value_5,
    );

    //    6  BroadcastAlong 2  axis=0 extent=4 [4, 16]
    //    7  Add            5, 6               [4, 16]
    //    8  Tanh           7                  [4, 16]
    let mut value_8 = [E::zero(); 64];
    for index_0 in 0..4 {
        for index_1 in 0..16 {
            value_8[index_0 * 16 + index_1] = (value_5[index_0 * 16 + index_1] + parameter_2[index_1]).fast(topos::MapOperation::Tanh);
        }
    }

    //    9  MatMul         8, 3               [4, 3]
    let mut value_9 = [E::zero(); 12];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_8, [16, 1],
            parameter_3, [3, 1],
            4, 16, 3,
        ),
        &mut value_9,
    );

    //   10  BroadcastAlong 4  axis=0 extent=4 [4, 3]
    //   11  Add            9, 10              [4, 3]
    let mut value_11 = [E::zero(); 12];
    for index_0 in 0..4 {
        for index_1 in 0..3 {
            value_11[index_0 * 3 + index_1] = value_9[index_0 * 3 + index_1] + parameter_4[index_1];
        }
    }

    (value_11, value_8)
}
