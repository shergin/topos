/// Computes the plan `a29871ecd73be5a3` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 92 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[2, 3, 4]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 4, shaped `[3, 4]`
/// - node 7, shaped `[2, 4]`
/// - node 8, shaped `[2, 3]`
/// - node 9, shaped `[]`
/// - node 11, shaped `[]`
/// - node 13, shaped `[]`
/// - node 15, shaped `[2, 3]`
/// - node 17, shaped `[2, 4]`
/// - node 21, shaped `[2, 3]`
/// - node 23, shaped `[3, 4]`
/// - node 27, shaped `[]`
/// - node 12, shaped `[4, 2, 3]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn reductions_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 24],
) -> ([E; 12], [E; 8], [E; 6], [E; 1], [E; 1], [E; 1], [E; 6], [E; 8], [E; 6], [E; 12], [E; 1], [E; 24]) {
    let sources = sources.of(topos::Fingerprint::new(0xa298_71ec_d73b_e5a3));

    //    0  Input                             [2, 3, 4]
    //    1  Parameter                         [2, 3, 4]
    let parameter_1 = &sources[0..24];

    //    2  Mul            0, 1               [2, 3, 4]
    //    3  Sub            2, 0               [2, 3, 4]
    //    4  SumAlong       3  axis=0          [3, 4]
    let mut value_4 = [E::zero(); 12];
    for index_1 in 0..3 {
        for index_2 in 0..4 {
            let mut total = ((input_0[index_1 * 4 + index_2] * parameter_1[index_1 * 4 + index_2]) - input_0[index_1 * 4 + index_2]).promote();
            for index_0 in 1..2 {
                total = total + ((input_0[index_0 * 12 + index_1 * 4 + index_2] * parameter_1[index_0 * 12 + index_1 * 4 + index_2]) - input_0[index_0 * 12 + index_1 * 4 + index_2]).promote();
            }
            value_4[index_1 * 4 + index_2] = E::demote(total);
        }
    }

    //    5  Add            0, 1               [2, 3, 4]
    //    6  Tanh           5                  [2, 3, 4]
    //    7  SumAlong       6  axis=1          [2, 4]
    let mut value_7 = [E::zero(); 8];
    for index_0 in 0..2 {
        for index_2 in 0..4 {
            let mut total = (input_0[index_0 * 12 + index_2] + parameter_1[index_0 * 12 + index_2]).fast(topos::MapOperation::Tanh).promote();
            for index_1 in 1..3 {
                total = total + (input_0[index_0 * 12 + index_1 * 4 + index_2] + parameter_1[index_0 * 12 + index_1 * 4 + index_2]).fast(topos::MapOperation::Tanh).promote();
            }
            value_7[index_0 * 4 + index_2] = E::demote(total);
        }
    }

    //    8  SumAlong       0  axis=2          [2, 3]
    let mut value_8 = [E::zero(); 6];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            let mut total = input_0[index_0 * 12 + index_1 * 4].promote();
            for index_2 in 1..4 {
                total = total + input_0[index_0 * 12 + index_1 * 4 + index_2].promote();
            }
            value_8[index_0 * 3 + index_1] = E::demote(total);
        }
    }

    //    9  Sum            1                  []
    let value_9 = {
        let mut total = parameter_1[0].promote();
        for index in 1..24 {
            total = total + parameter_1[index].promote();
        }
        [E::demote(total)]
    };

    //   10  Mul            8, 8               [2, 3]
    //   11  Sum            10                 []
    let value_11 = {
        let mut total = (value_8[0] * value_8[0]).promote();
        for index in 1..6 {
            total = total + (value_8[index] * value_8[index]).promote();
        }
        [E::demote(total)]
    };

    //   12  Permute        0  order=[2, 0, 1] [4, 2, 3]
    //   13  Sum            12                 []
    let mut value_12 = [E::zero(); 24];
    for index_0 in 0..4 {
        for index_1 in 0..2 {
            for index_2 in 0..3 {
                value_12[index_0 * 6 + index_1 * 3 + index_2] = input_0[index_0 + index_1 * 12 + index_2 * 4];
            }
        }
    }
    let value_13 = {
        let mut total = value_12[0].promote();
        for index in 1..24 {
            total = total + value_12[index].promote();
        }
        [E::demote(total)]
    };

    //   14  Mul            12, 12             [4, 2, 3]
    //   15  SumAlong       14  axis=0         [2, 3]
    let mut value_15 = [E::zero(); 6];
    for index_1 in 0..2 {
        for index_2 in 0..3 {
            let mut total = (value_12[index_1 * 3 + index_2] * value_12[index_1 * 3 + index_2]).promote();
            for index_0 in 1..4 {
                total = total + (value_12[index_0 * 6 + index_1 * 3 + index_2] * value_12[index_0 * 6 + index_1 * 3 + index_2]).promote();
            }
            value_15[index_1 * 3 + index_2] = E::demote(total);
        }
    }

    //   16  Narrow         0  axis=1 start=1 len=2 [2, 2, 4]
    //   17  SumAlong       16  axis=1         [2, 4]
    let mut value_17 = [E::zero(); 8];
    for index_0 in 0..2 {
        for index_2 in 0..4 {
            let mut total = input_0[4 + index_0 * 12 + index_2].promote();
            for index_1 in 1..2 {
                total = total + input_0[4 + index_0 * 12 + index_1 * 4 + index_2].promote();
            }
            value_17[index_0 * 4 + index_2] = E::demote(total);
        }
    }

    //   18  Mul            0, 0               [2, 3, 4]
    //   19  SumAlong       18  axis=2         [2, 3]
    let mut value_19 = [E::zero(); 6];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            let mut total = (input_0[index_0 * 12 + index_1 * 4] * input_0[index_0 * 12 + index_1 * 4]).promote();
            for index_2 in 1..4 {
                total = total + (input_0[index_0 * 12 + index_1 * 4 + index_2] * input_0[index_0 * 12 + index_1 * 4 + index_2]).promote();
            }
            value_19[index_0 * 3 + index_1] = E::demote(total);
        }
    }

    //   20  Leaf                              [2, 3]
    let leaf_20 = &sources[24..25];

    //   21  Div            19, 20             [2, 3]
    let mut value_21 = [E::zero(); 6];
    for index in 0..6 {
        value_21[index] = value_19[index] / leaf_20[0];
    }

    //   22  Narrow         0  axis=0 start=1 len=1 [1, 3, 4]
    //   23  SumAlong       22  axis=0         [3, 4]
    let mut value_23 = [E::zero(); 12];
    for index_1 in 0..3 {
        for index_2 in 0..4 {
            let total = input_0[12 + index_1 * 4 + index_2].promote();
            value_23[index_1 * 4 + index_2] = E::demote(total);
        }
    }

    //   24  Narrow         0  axis=0 start=1 len=1 [1, 3, 4]
    //   25  Narrow         24  axis=1 start=2 len=1 [1, 1, 4]
    //   26  Narrow         25  axis=2 start=3 len=1 [1, 1, 1]
    //   27  Sum            26                 []
    let value_27 = {
        let total = input_0[23].promote();
        [E::demote(total)]
    };

    (value_4, value_7, value_8, value_9, value_11, value_13, value_15, value_17, value_21, value_23, value_27, value_12)
}
