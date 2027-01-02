/// Computes the plan `94f627fd12d8cb87` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 265 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[3, 4]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 6, shaped `[3, 5]`
/// - node 7, shaped `[3, 5]`
/// - node 8, shaped `[2, 3, 4]`
/// - node 9, shaped `[3]`
/// - node 11, shaped `[5]`
/// - node 13, shaped `[3, 5]`
/// - node 15, shaped `[3, 1]`
/// - node 23, shaped `[3, 5]`
/// - node 25, shaped `[]`
/// - node 49, shaped `[4, 5]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn heads_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 12],
) -> ([E; 15], [E; 15], [E; 24], [E; 3], [E; 5], [E; 15], [E; 3], [E; 15], [E; 1], [E; 20]) {
    let sources = sources.of(topos::Fingerprint::new(0x94f6_27fd_12d8_cb87));

    //    0  Input                             [3, 4]
    //    1  Parameter                         [4, 5]
    let parameter_1 = &sources[0..20];

    //    2  Leaf                              [2, 3, 4]
    let leaf_2 = &sources[20..44];

    //    3  Leaf                              [3, 3]
    let leaf_3 = &sources[44..53];

    //    4  Parameter                         []
    let parameter_4 = &sources[53..54];

    //    5  MatMul         0, 1               [3, 5]
    let mut value_5 = [E::zero(); 15];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [4, 1],
            parameter_1, [5, 1],
            3, 4, 5,
        ),
        &mut value_5,
    );

    //    6  LogSoftmax     5  axis=1          [3, 5]
    let mut value_6 = [E::zero(); 15];
    for index_0 in 0..3 {
        let mut peak = value_5[index_0 * 5];
        for index_1 in 1..5 {
            peak = peak.maximum(&value_5[index_0 * 5 + index_1]);
        }
        let mut total = (value_5[index_0 * 5] - peak).fast(topos::MapOperation::Exp).promote();
        for index_1 in 1..5 {
            total = total + (value_5[index_0 * 5 + index_1] - peak).fast(topos::MapOperation::Exp).promote();
        }
        let normalizer = E::demote(total).fast(topos::MapOperation::Ln);
        for index_1 in 0..5 {
            value_6[index_0 * 5 + index_1] = (value_5[index_0 * 5 + index_1] - peak) - normalizer;
        }
    }

    //    7  LogSoftmax     5  axis=0          [3, 5]
    let mut value_7 = [E::zero(); 15];
    for index_1 in 0..5 {
        let mut peak = value_5[index_1];
        for index_0 in 1..3 {
            peak = peak.maximum(&value_5[index_0 * 5 + index_1]);
        }
        let mut total = (value_5[index_1] - peak).fast(topos::MapOperation::Exp).promote();
        for index_0 in 1..3 {
            total = total + (value_5[index_0 * 5 + index_1] - peak).fast(topos::MapOperation::Exp).promote();
        }
        let normalizer = E::demote(total).fast(topos::MapOperation::Ln);
        for index_0 in 0..3 {
            value_7[index_0 * 5 + index_1] = (value_5[index_0 * 5 + index_1] - peak) - normalizer;
        }
    }

    //    8  LogSoftmax     2  axis=1          [2, 3, 4]
    let mut value_8 = [E::zero(); 24];
    for index_0 in 0..2 {
        for index_2 in 0..4 {
            let mut peak = leaf_2[index_0 * 12 + index_2];
            for index_1 in 1..3 {
                peak = peak.maximum(&leaf_2[index_0 * 12 + index_1 * 4 + index_2]);
            }
            let mut total = (leaf_2[index_0 * 12 + index_2] - peak).fast(topos::MapOperation::Exp).promote();
            for index_1 in 1..3 {
                total = total + (leaf_2[index_0 * 12 + index_1 * 4 + index_2] - peak).fast(topos::MapOperation::Exp).promote();
            }
            let normalizer = E::demote(total).fast(topos::MapOperation::Ln);
            for index_1 in 0..3 {
                value_8[index_0 * 12 + index_1 * 4 + index_2] = (leaf_2[index_0 * 12 + index_1 * 4 + index_2] - peak) - normalizer;
            }
        }
    }

    //    9  LogSumExp      5  axis=1          [3]
    let mut value_9 = [E::zero(); 3];
    for index_0 in 0..3 {
        let mut peak = value_5[index_0 * 5];
        for index_1 in 1..5 {
            peak = peak.maximum(&value_5[index_0 * 5 + index_1]);
        }
        let mut total = (value_5[index_0 * 5] - peak).fast(topos::MapOperation::Exp).promote();
        for index_1 in 1..5 {
            total = total + (value_5[index_0 * 5 + index_1] - peak).fast(topos::MapOperation::Exp).promote();
        }
        value_9[index_0] = peak + E::demote(total).fast(topos::MapOperation::Ln);
    }

    //   10  Mul            5, 5               [3, 5]
    let mut value_10 = [E::zero(); 15];
    for index in 0..15 {
        value_10[index] = value_5[index] * value_5[index];
    }

    //   11  LogSumExp      10  axis=0         [5]
    let mut value_11 = [E::zero(); 5];
    for index_1 in 0..5 {
        let mut peak = value_10[index_1];
        for index_0 in 1..3 {
            peak = peak.maximum(&value_10[index_0 * 5 + index_1]);
        }
        let mut total = (value_10[index_1] - peak).fast(topos::MapOperation::Exp).promote();
        for index_0 in 1..3 {
            total = total + (value_10[index_0 * 5 + index_1] - peak).fast(topos::MapOperation::Exp).promote();
        }
        value_11[index_1] = peak + E::demote(total).fast(topos::MapOperation::Ln);
    }

    //   12  LogSoftmax     5  axis=1          [3, 5]
    let mut value_12 = [E::zero(); 15];
    for index_0 in 0..3 {
        let mut peak = value_5[index_0 * 5];
        for index_1 in 1..5 {
            peak = peak.maximum(&value_5[index_0 * 5 + index_1]);
        }
        let mut total = (value_5[index_0 * 5] - peak).fast(topos::MapOperation::Exp).promote();
        for index_1 in 1..5 {
            total = total + (value_5[index_0 * 5 + index_1] - peak).fast(topos::MapOperation::Exp).promote();
        }
        let normalizer = E::demote(total).fast(topos::MapOperation::Ln);
        for index_1 in 0..5 {
            value_12[index_0 * 5 + index_1] = (value_5[index_0 * 5 + index_1] - peak) - normalizer;
        }
    }

    //   13  Exp            12                 [3, 5]
    let mut value_13 = [E::zero(); 15];
    for index in 0..15 {
        value_13[index] = value_12[index].fast(topos::MapOperation::Exp);
    }

    //   14  Narrow         5  axis=1 start=2 len=1 [3, 1]
    //   15  LogSoftmax     14  axis=1         [3, 1]
    let mut value_15 = [E::zero(); 3];
    for index_0 in 0..3 {
        let peak = value_5[2 + index_0 * 5];
        let total = (value_5[2 + index_0 * 5] - peak).fast(topos::MapOperation::Exp).promote();
        let normalizer = E::demote(total).fast(topos::MapOperation::Ln);
        value_15[index_0] = (value_5[2 + index_0 * 5] - peak) - normalizer;
    }

    //   16  Permute        5  order=[1, 0]    [5, 3]
    //   17  MatMul         5, 16              [3, 3]
    let mut value_17 = [E::zero(); 9];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_5, [5, 1],
            &value_5, [1, 5],
            3, 5, 3,
        ),
        &mut value_17,
    );

    //   18  Broadcast      4  shape=[3, 3]    [3, 3]
    //   19  Mul            17, 18             [3, 3]
    //   20  Add            19, 3              [3, 3]
    let mut value_20 = [E::zero(); 9];
    for index in 0..9 {
        value_20[index] = (value_17[index] * parameter_4[0]) + leaf_3[index];
    }

    //   21  LogSoftmax     20  axis=1         [3, 3]
    let mut value_21 = [E::zero(); 9];
    for index_0 in 0..3 {
        let mut peak = value_20[index_0 * 3];
        for index_1 in 1..3 {
            peak = peak.maximum(&value_20[index_0 * 3 + index_1]);
        }
        let mut total = (value_20[index_0 * 3] - peak).fast(topos::MapOperation::Exp).promote();
        for index_1 in 1..3 {
            total = total + (value_20[index_0 * 3 + index_1] - peak).fast(topos::MapOperation::Exp).promote();
        }
        let normalizer = E::demote(total).fast(topos::MapOperation::Ln);
        for index_1 in 0..3 {
            value_21[index_0 * 3 + index_1] = (value_20[index_0 * 3 + index_1] - peak) - normalizer;
        }
    }

    //   22  Exp            21                 [3, 3]
    let mut value_22 = [E::zero(); 9];
    for index in 0..9 {
        value_22[index] = value_21[index].fast(topos::MapOperation::Exp);
    }

    //   23  MatMul         22, 5              [3, 5]
    let mut value_23 = [E::zero(); 15];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_22, [3, 1],
            &value_5, [5, 1],
            3, 3, 5,
        ),
        &mut value_23,
    );

    //   24  Mul            6, 6               [3, 5]
    //   25  Sum            24                 []
    let value_25 = {
        let mut total = (value_6[0] * value_6[0]).promote();
        for index in 1..15 {
            total = total + (value_6[index] * value_6[index]).promote();
        }
        [E::demote(total)]
    };

    //   26  Leaf                              []
    let leaf_26 = &sources[54..55];

    //   27  Broadcast      26  shape=[3, 5]   [3, 5]
    //   28  Leaf                              [3, 5]
    let leaf_28 = &sources[55..56];

    //   29  Add            28, 27             [3, 5]
    let mut value_29 = [E::zero(); 15];
    for index in 0..15 {
        value_29[index] = leaf_28[0] + leaf_26[0];
    }

    //   30  Mul            29, 6              [3, 5]
    //   31  Mul            29, 6              [3, 5]
    //   32  Leaf                              [3, 5]
    let leaf_32 = &sources[56..57];

    //   33  Add            32, 30             [3, 5]
    //   34  Add            33, 31             [3, 5]
    let mut value_34 = [E::zero(); 15];
    for index in 0..15 {
        value_34[index] = (leaf_32[0] + (value_29[index] * value_6[index])) + (value_29[index] * value_6[index]);
    }

    //   35  SumAlong       34  axis=1         [3]
    let mut value_35 = [E::zero(); 3];
    for index_0 in 0..3 {
        let mut total = value_34[index_0 * 5].promote();
        for index_1 in 1..5 {
            total = total + value_34[index_0 * 5 + index_1].promote();
        }
        value_35[index_0] = E::demote(total);
    }

    //   36  BroadcastAlong 35  axis=1 extent=5 [3, 5]
    //   37  Exp            6                  [3, 5]
    //   38  Mul            37, 36             [3, 5]
    //   39  Sub            34, 38             [3, 5]
    //   40  Leaf                              [3, 5]
    let leaf_40 = &sources[57..58];

    //   41  Add            40, 39             [3, 5]
    let mut value_41 = [E::zero(); 15];
    for index_0 in 0..3 {
        for index_1 in 0..5 {
            value_41[index_0 * 5 + index_1] = leaf_40[0] + (value_34[index_0 * 5 + index_1] - (value_6[index_0 * 5 + index_1].fast(topos::MapOperation::Exp) * value_35[index_0]));
        }
    }

    //   44  Permute        0  order=[1, 0]    [4, 3]
    //   45  MatMul         44, 41             [4, 5]
    let mut value_45 = [E::zero(); 20];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [1, 4],
            &value_41, [5, 1],
            4, 3, 5,
        ),
        &mut value_45,
    );

    //   48  Leaf                              [4, 5]
    let leaf_48 = &sources[58..59];

    //   49  Add            48, 45             [4, 5]
    let mut value_49 = [E::zero(); 20];
    for index in 0..20 {
        value_49[index] = leaf_48[0] + value_45[index];
    }

    (value_6, value_7, value_8, value_9, value_11, value_13, value_15, value_23, value_25, value_49)
}
