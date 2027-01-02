/// Computes the plan `1d45401f05ecb01b` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 297 elements in arrays on its stack. A scatter holds up to 35 accumulators as well while it runs.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, the row indices of a selection shaped `[4, 7]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 9, shaped `[4, 3]`
/// - node 11, shaped `[]`
/// - node 44, shaped `[7, 5]`
/// - node 41, shaped `[6, 5]`
/// - node 28, shaped `[5, 3]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn embedding_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[usize; 4],
) -> ([E; 12], [E; 1], [E; 35], [E; 30], [E; 15]) {
    let indices = sources.indices(topos::Fingerprint::new(0x1d45_401f_05ec_b01b));
    let sources = sources.of(topos::Fingerprint::new(0x1d45_401f_05ec_b01b));

    //    0  Input                             [4, 7]
    //    1  Leaf                              [4, 6]
    //    2  Parameter                         [7, 5]
    let parameter_2 = &sources[0..35];

    //    3  Parameter                         [6, 5]
    let parameter_3 = &sources[35..65];

    //    4  Parameter                         [5, 3]
    let parameter_4 = &sources[65..80];

    //    5  Gather         2, 0               [4, 5]
    let mut value_5 = [E::zero(); 20];
    for index_0 in 0..4 {
        let row = input_0[index_0];
        assert!(row < 7, "a selection index is outside the vocabulary");
        for index_1 in 0..5 {
            value_5[index_0 * 5 + index_1] = parameter_2[row * 5 + index_1];
        }
    }

    //    6  Gather         3, 1               [4, 5]
    let selection_1 = &indices[0..4];
    let mut value_6 = [E::zero(); 20];
    for index_0 in 0..4 {
        let row = selection_1[index_0];
        for index_1 in 0..5 {
            value_6[index_0 * 5 + index_1] = parameter_3[row * 5 + index_1];
        }
    }

    //    7  Add            5, 6               [4, 5]
    //    8  Tanh           7                  [4, 5]
    let mut value_8 = [E::zero(); 20];
    for index in 0..20 {
        value_8[index] = (value_5[index] + value_6[index]).fast(topos::MapOperation::Tanh);
    }

    //    9  MatMul         8, 4               [4, 3]
    let mut value_9 = [E::zero(); 12];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_8, [5, 1],
            parameter_4, [3, 1],
            4, 5, 3,
        ),
        &mut value_9,
    );

    //   10  Mul            9, 9               [4, 3]
    //   11  Sum            10                 []
    let value_11 = {
        let mut total = (value_9[0] * value_9[0]).promote();
        for index in 1..12 {
            total = total + (value_9[index] * value_9[index]).promote();
        }
        [E::demote(total)]
    };

    //   12  Leaf                              []
    let leaf_12 = &sources[80..81];

    //   13  Broadcast      12  shape=[4, 3]   [4, 3]
    //   14  Leaf                              [4, 3]
    let leaf_14 = &sources[81..82];

    //   15  Add            14, 13             [4, 3]
    let mut value_15 = [E::zero(); 12];
    for index in 0..12 {
        value_15[index] = leaf_14[0] + leaf_12[0];
    }

    //   16  Mul            15, 9              [4, 3]
    //   17  Mul            15, 9              [4, 3]
    //   18  Leaf                              [4, 3]
    let leaf_18 = &sources[82..83];

    //   19  Add            18, 16             [4, 3]
    //   20  Add            19, 17             [4, 3]
    let mut value_20 = [E::zero(); 12];
    for index in 0..12 {
        value_20[index] = (leaf_18[0] + (value_15[index] * value_9[index])) + (value_15[index] * value_9[index]);
    }

    //   21  Permute        4  order=[1, 0]    [3, 5]
    //   22  MatMul         20, 21             [4, 5]
    let mut value_22 = [E::zero(); 20];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_20, [3, 1],
            parameter_4, [1, 3],
            4, 3, 5,
        ),
        &mut value_22,
    );

    //   23  Permute        8  order=[1, 0]    [5, 4]
    //   24  MatMul         23, 20             [5, 3]
    let mut value_24 = [E::zero(); 15];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_8, [1, 5],
            &value_20, [3, 1],
            5, 4, 3,
        ),
        &mut value_24,
    );

    //   25  Leaf                              [4, 5]
    let leaf_25 = &sources[83..84];

    //   26  Add            25, 22             [4, 5]
    //   27  Leaf                              [5, 3]
    let leaf_27 = &sources[84..85];

    //   28  Add            27, 24             [5, 3]
    let mut value_28 = [E::zero(); 15];
    for index in 0..15 {
        value_28[index] = leaf_27[0] + value_24[index];
    }

    //   29  Leaf                              [4, 5]
    let leaf_29 = &sources[85..86];

    //   30  Mul            8, 8               [4, 5]
    //   31  Sub            29, 30             [4, 5]
    //   32  Mul            26, 31             [4, 5]
    //   33  Leaf                              [4, 5]
    let leaf_33 = &sources[86..87];

    //   34  Add            33, 32             [4, 5]
    let mut value_34 = [E::zero(); 20];
    for index in 0..20 {
        value_34[index] = leaf_33[0] + ((leaf_25[0] + value_22[index]) * (leaf_29[0] - (value_8[index] * value_8[index])));
    }

    //   35  Leaf                              [4, 5]
    let leaf_35 = &sources[87..88];

    //   36  Add            35, 34             [4, 5]
    //   37  Leaf                              [4, 5]
    let leaf_37 = &sources[88..89];

    //   38  Add            37, 34             [4, 5]
    //   39  Scatter        38, 1              [6, 5]
    let value_39 = {
        let mut totals: [E::Accumulator; 30] = std::array::from_fn(|_| E::zero().promote());
        for index_0 in 0..4 {
            let row = selection_1[index_0];
            for index_1 in 0..5 {
                let total = &mut totals[row * 5 + index_1];
                *total = total.clone() + (leaf_37[0] + value_34[index_0 * 5 + index_1]).promote();
            }
        }
        totals.map(E::demote)
    };

    //   40  Leaf                              [6, 5]
    let leaf_40 = &sources[89..90];

    //   41  Add            40, 39             [6, 5]
    let mut value_41 = [E::zero(); 30];
    for index in 0..30 {
        value_41[index] = leaf_40[0] + value_39[index];
    }

    //   42  Scatter        36, 0              [7, 5]
    let value_42 = {
        let mut totals: [E::Accumulator; 35] = std::array::from_fn(|_| E::zero().promote());
        for index_0 in 0..4 {
            let row = input_0[index_0];
            assert!(row < 7, "a selection index is outside the vocabulary");
            for index_1 in 0..5 {
                let total = &mut totals[row * 5 + index_1];
                *total = total.clone() + (leaf_35[0] + value_34[index_0 * 5 + index_1]).promote();
            }
        }
        totals.map(E::demote)
    };

    //   43  Leaf                              [7, 5]
    let leaf_43 = &sources[90..91];

    //   44  Add            43, 42             [7, 5]
    let mut value_44 = [E::zero(); 35];
    for index in 0..35 {
        value_44[index] = leaf_43[0] + value_42[index];
    }

    (value_9, value_11, value_44, value_41, value_28)
}
