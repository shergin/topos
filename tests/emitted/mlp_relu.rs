/// Computes the plan `a3e70cded339f35e` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 194 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[1, 32]`.
///
/// # Returns
/// The values of node 19, shaped `[1, 1]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn mlp_relu<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 32],
) -> [E; 1] {
    let sources = sources.of(topos::Fingerprint::new(0xa3e7_0cde_d339_f35e));

    //    0  Input                             [1, 32]
    //    1  Parameter                         [32, 64]
    let parameter_1 = &sources[0..2048];

    //    2  Parameter                         [64]
    let parameter_2 = &sources[2048..2112];

    //    3  Parameter                         [64, 32]
    let parameter_3 = &sources[2112..4160];

    //    4  Parameter                         [32]
    let parameter_4 = &sources[4160..4192];

    //    5  Parameter                         [32, 1]
    let parameter_5 = &sources[4192..4224];

    //    6  Parameter                         [1]
    let parameter_6 = &sources[4224..4225];

    //    7  MatMul         0, 1               [1, 64]
    let mut value_7 = [E::zero(); 64];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [32, 1],
            parameter_1, [64, 1],
            1, 32, 64,
        ),
        &mut value_7,
    );

    //    8  BroadcastAlong 2  axis=0 extent=1 [1, 64]
    //    9  Add            7, 8               [1, 64]
    //   10  Leaf                              [1, 64]
    let leaf_10 = &sources[4225..4226];

    //   11  Maximum        9, 10              [1, 64]
    let mut value_11 = [E::zero(); 64];
    for index in 0..64 {
        value_11[index] = (value_7[index] + parameter_2[index]).maximum(&leaf_10[0]);
    }

    //   12  MatMul         11, 3              [1, 32]
    let mut value_12 = [E::zero(); 32];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_11, [64, 1],
            parameter_3, [32, 1],
            1, 64, 32,
        ),
        &mut value_12,
    );

    //   13  BroadcastAlong 4  axis=0 extent=1 [1, 32]
    //   14  Add            12, 13             [1, 32]
    //   15  Leaf                              [1, 32]
    let leaf_15 = &sources[4226..4227];

    //   16  Maximum        14, 15             [1, 32]
    let mut value_16 = [E::zero(); 32];
    for index in 0..32 {
        value_16[index] = (value_12[index] + parameter_4[index]).maximum(&leaf_15[0]);
    }

    //   17  MatMul         16, 5              [1, 1]
    let mut value_17 = [E::zero(); 1];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_16, [32, 1],
            parameter_5, [1, 1],
            1, 32, 1,
        ),
        &mut value_17,
    );

    //   18  BroadcastAlong 6  axis=0 extent=1 [1, 1]
    //   19  Add            17, 18             [1, 1]
    let value_19 = [value_17[0] + parameter_6[0]];

    value_19
}
