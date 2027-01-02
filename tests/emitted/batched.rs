/// Computes the plan `a326471016794484` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 906 elements in arrays on its stack, 252 of them in 1 slot that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[2, 3, 4, 5]`.
/// - `input_1`: node 1, shaped `[1, 2, 3, 4]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 6, shaped `[2, 3, 4, 5]`
/// - node 7, shaped `[1, 2, 3, 2]`
/// - node 10, shaped `[2, 3, 7, 9]`
/// - node 5, shaped `[2, 3, 4, 6]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn batched<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 120],
    input_1: &[E; 24],
) -> ([E; 120], [E; 12], [E; 378], [E; 144]) {
    let sources = sources.of(topos::Fingerprint::new(0xa326_4710_1679_4484));
    let mut slot_0 = [E::zero(); 252];

    //    0  Input                             [2, 3, 4, 5]
    //    1  Input                             [1, 2, 3, 4]
    //    2  Parameter                         [2, 3, 6, 5]
    let parameter_2 = &sources[0..180];

    //    3  Parameter                         [1, 2, 4, 2]
    let parameter_3 = &sources[180..196];

    //    4  Permute        2  order=[0, 1, 3, 2] [2, 3, 5, 6]
    //    5  MatMul         0, 4               [2, 3, 4, 6]
    let mut value_5 = [E::zero(); 144];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            topos::reference::multiply_into(
                &topos::GemmTask::new(
                    &input_0[index_0 * 60 + index_1 * 20..], [5, 1],
                    &parameter_2[index_0 * 90 + index_1 * 30..], [1, 5],
                    4, 5, 6,
                ),
                &mut value_5[index_0 * 72 + index_1 * 24..][..24],
            );
        }
    }

    //    6  MatMul         5, 2               [2, 3, 4, 5]
    let mut value_6 = [E::zero(); 120];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            topos::reference::multiply_into(
                &topos::GemmTask::new(
                    &value_5[index_0 * 72 + index_1 * 24..], [6, 1],
                    &parameter_2[index_0 * 90 + index_1 * 30..], [5, 1],
                    4, 6, 5,
                ),
                &mut value_6[index_0 * 60 + index_1 * 20..][..20],
            );
        }
    }

    //    7  MatMul         1, 3               [1, 2, 3, 2]
    let mut value_7 = [E::zero(); 12];
    for index_1 in 0..2 {
        topos::reference::multiply_into(
            &topos::GemmTask::new(
                &input_1[index_1 * 12..], [4, 1],
                &parameter_3[index_1 * 8..], [2, 1],
                3, 4, 2,
            ),
            &mut value_7[index_1 * 6..][..6],
        );
    }

    //    8  Mul            5, 5               [2, 3, 4, 6]
    //    9  Pad            8  axis=2 start=1 full_extent=7 [2, 3, 7, 6]
    let value_9 = &mut slot_0;
    value_9.fill(E::zero());
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            for index_2 in 0..4 {
                for index_3 in 0..6 {
                    value_9[6 + index_0 * 126 + index_1 * 42 + index_2 * 6 + index_3] = value_5[index_0 * 72 + index_1 * 24 + index_2 * 6 + index_3] * value_5[index_0 * 72 + index_1 * 24 + index_2 * 6 + index_3];
                }
            }
        }
    }

    //   10  Pad            9  axis=3 start=2 full_extent=9 [2, 3, 7, 9]
    let mut value_10 = [E::zero(); 378];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            for index_2 in 0..7 {
                for index_3 in 0..6 {
                    value_10[2 + index_0 * 189 + index_1 * 63 + index_2 * 9 + index_3] = value_9[index_0 * 126 + index_1 * 42 + index_2 * 6 + index_3];
                }
            }
        }
    }

    (value_6, value_7, value_10, value_5)
}
