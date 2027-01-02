/// Computes the plan `7233609a1ace2110` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 297 elements in arrays on its stack, 162 of them in 1 slot that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[1, 2, 7, 7]`.
///
/// # Returns
/// The values of node 13, shaped `[1, 3, 3, 3]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn convolution_strided<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 98],
) -> [E; 27] {
    let sources = sources.of(topos::Fingerprint::new(0x7233_609a_1ace_2110));
    let mut slot_0 = [E::zero(); 162];

    //    0  Input                             [1, 2, 7, 7]
    //    1  Parameter                         [3, 2, 3, 3]
    let parameter_1 = &sources[0..54];

    //    2  Parameter                         [3]
    let parameter_2 = &sources[54..57];

    //    3  Unfold         0  axis=2 size=3 step=2 dilation=1 [1, 2, 3, 3, 7]
    //    4  Unfold         3  axis=4 size=3 step=2 dilation=1 [1, 2, 3, 3, 3, 3]
    //    5  Permute        4  order=[0, 2, 4, 1, 3, 5] [1, 3, 3, 2, 3, 3]
    //    6  Reshape        5  shape=[9, 18]   [9, 18]
    let value_6 = &mut slot_0;
    for index_1 in 0..3 {
        for index_2 in 0..3 {
            for index_3 in 0..2 {
                for index_4 in 0..3 {
                    for index_5 in 0..3 {
                        value_6[index_1 * 54 + index_2 * 18 + index_3 * 9 + index_4 * 3 + index_5] = input_0[index_1 * 14 + index_2 * 2 + index_3 * 49 + index_4 * 7 + index_5];
                    }
                }
            }
        }
    }

    //    7  Permute        1  order=[1, 2, 3, 0] [2, 3, 3, 3]
    //    8  Reshape        7  shape=[18, 3]   [18, 3]
    let mut value_8 = [E::zero(); 54];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            for index_2 in 0..3 {
                for index_3 in 0..3 {
                    value_8[index_0 * 27 + index_1 * 9 + index_2 * 3 + index_3] = parameter_1[index_0 * 9 + index_1 * 3 + index_2 + index_3 * 18];
                }
            }
        }
    }

    //    9  MatMul         6, 8               [9, 3]
    let mut value_9 = [E::zero(); 27];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_6, [18, 1],
            &value_8, [3, 1],
            9, 18, 3,
        ),
        &mut value_9,
    );

    //   10  BroadcastAlong 2  axis=0 extent=9 [9, 3]
    //   11  Add            9, 10              [9, 3]
    let mut value_11 = [E::zero(); 27];
    for index_0 in 0..9 {
        for index_1 in 0..3 {
            value_11[index_0 * 3 + index_1] = value_9[index_0 * 3 + index_1] + parameter_2[index_1];
        }
    }

    //   12  Reshape        11  shape=[1, 3, 3, 3] [1, 3, 3, 3]
    //   13  Permute        12  order=[0, 3, 1, 2] [1, 3, 3, 3]
    // Result 13 is a view: its elements are copied out.
    let mut value_13 = [E::zero(); 27];
    for index_1 in 0..3 {
        for index_2 in 0..3 {
            for index_3 in 0..3 {
                value_13[index_1 * 9 + index_2 * 3 + index_3] = value_11[index_1 + index_2 * 9 + index_3 * 3];
            }
        }
    }

    value_13
}
