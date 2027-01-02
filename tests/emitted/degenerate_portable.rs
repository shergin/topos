/// Computes the plan `c673949b3247da79` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 32 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[2, 3]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 8, shaped `[2, 1]`
/// - node 10, shaped `[2, 3]`
/// - node 11, shaped `[4]`
/// - node 13, shaped `[]`
/// - node 14, shaped `[3, 1]`
/// - node 15, shaped `[1, 1, 2, 2]`
/// - node 17, shaped `[2, 3]`
/// - node 20, shaped `[2, 3]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn degenerate_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 6],
) -> ([E; 2], [E; 6], [E; 4], [E; 1], [E; 3], [E; 4], [E; 6], [E; 6]) {
    let sources = sources.of(topos::Fingerprint::new(0xc673_949b_3247_da79));

    //    0  Input                             [2, 3]
    //    1  Parameter                         [3]
    let parameter_1 = &sources[0..3];

    //    2  Parameter                         [1, 4]
    let parameter_2 = &sources[3..7];

    //    3  Parameter                         [3, 1]
    let parameter_3 = &sources[7..10];

    //    4  Parameter                         [1, 1, 2, 3]
    let parameter_4 = &sources[10..16];

    //    5  Parameter                         [1, 1, 3, 2]
    let parameter_5 = &sources[16..22];

    //    6  Narrow         0  axis=1 start=0 len=1 [2, 1]
    //    7  Unfold         6  axis=1 size=1 step=1 dilation=1 [2, 1, 1]
    //    8  Fold           7  axis=1 size=1 step=1 dilation=1 extent=1 [2, 1]
    let mut value_8 = [E::zero(); 2];
    for index_0 in 0..2 {
        for index_1 in 0..1 {
            let mut total = E::zero().promote();
            for index_2 in 0..1 {
                let reach = index_2;
                if reach > index_1 {
                    break;
                }
                let rest = index_1 - reach;
                let window = rest;
                if window >= 1 {
                    continue;
                }
                total = total + input_0[index_0 * 3].promote();
            }
            value_8[index_0] = E::demote(total);
        }
    }

    //    9  Unfold         0  axis=1 size=1 step=1 dilation=1 [2, 3, 1]
    //   10  Fold           9  axis=1 size=1 step=1 dilation=1 extent=3 [2, 3]
    let mut value_10 = [E::zero(); 6];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            let mut total = E::zero().promote();
            for index_2 in 0..1 {
                let reach = index_2;
                if reach > index_1 {
                    break;
                }
                let rest = index_1 - reach;
                let window = rest;
                if window >= 3 {
                    continue;
                }
                total = total + input_0[index_0 * 3 + window].promote();
            }
            value_10[index_0 * 3 + index_1] = E::demote(total);
        }
    }

    //   11  SumAlong       2  axis=0          [4]
    let mut value_11 = [E::zero(); 4];
    for index_1 in 0..4 {
        let total = parameter_2[index_1].promote();
        value_11[index_1] = E::demote(total);
    }

    //   12  Narrow         1  axis=0 start=1 len=1 [1]
    //   13  Sum            12                 []
    let value_13 = {
        let total = parameter_1[1].promote();
        [E::demote(total)]
    };

    //   14  LogSoftmax     3  axis=1          [3, 1]
    let mut value_14 = [E::zero(); 3];
    for index_0 in 0..3 {
        let peak = parameter_3[index_0];
        let total = (parameter_3[index_0] - peak).fast(topos::MapOperation::Exp).promote();
        let normalizer = E::demote(total).fast(topos::MapOperation::Ln);
        value_14[index_0] = (parameter_3[index_0] - peak) - normalizer;
    }

    //   15  MatMul         4, 5               [1, 1, 2, 2]
    let mut value_15 = [E::zero(); 4];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            parameter_4, [3, 1],
            parameter_5, [2, 1],
            2, 3, 2,
        ),
        &mut value_15,
    );

    //   16  Mul            0, 0               [2, 3]
    //   17  Pad            16  axis=1 start=0 full_extent=3 [2, 3]
    let mut value_17 = [E::zero(); 6];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            value_17[index_0 * 3 + index_1] = input_0[index_0 * 3 + index_1] * input_0[index_0 * 3 + index_1];
        }
    }

    //   18  Reshape        0  shape=[2, 3]    [2, 3]
    //   19  Permute        18  order=[0, 1]   [2, 3]
    //   20  Narrow         19  axis=1 start=0 len=3 [2, 3]
    // Result 20 is a view: its elements are copied out.
    let mut value_20 = [E::zero(); 6];
    for index in 0..6 {
        value_20[index] = input_0[index];
    }

    (value_8, value_10, value_11, value_13, value_14, value_15, value_17, value_20)
}
