/// Computes the plan `74c5f1f0f7826cb9` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 102 elements in arrays on its stack. A scatter holds up to 24 accumulators as well while it runs.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, the row indices of a selection shaped `[1, 4]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 7, shaped `[4, 6]`
/// - node 8, shaped `[1, 6]`
/// - node 10, shaped `[3, 4]`
/// - node 11, shaped `[3, 2, 3]`
/// - node 12, shaped `[3, 6]`
/// - node 14, shaped `[4, 2, 3]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn lookups<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[usize; 1],
) -> ([E; 24], [E; 6], [E; 12], [E; 18], [E; 18], [E; 24]) {
    let indices = sources.indices(topos::Fingerprint::new(0x74c5_f1f0_f782_6cb9));
    let sources = sources.of(topos::Fingerprint::new(0x74c5_f1f0_f782_6cb9));

    //    0  Input                             [1, 4]
    //    1  Leaf                              [3, 4]
    let leaf_1 = &sources[0..12];

    //    2  Parameter                         [4, 6]
    let parameter_2 = &sources[12..36];

    //    3  Parameter                         [4, 2, 3]
    let parameter_3 = &sources[36..60];

    //    4  Narrow         2  axis=0 start=1 len=1 [1, 6]
    //    5  Narrow         2  axis=0 start=2 len=1 [1, 6]
    //    6  Mul            4, 5               [1, 6]
    //    7  Scatter        6, 0               [4, 6]
    let value_7 = {
        let mut totals: [E::Accumulator; 24] = std::array::from_fn(|_| E::zero().promote());
        let row = input_0[0];
        assert!(row < 4, "a selection index is outside the vocabulary");
        for index_1 in 0..6 {
            let total = &mut totals[row * 6 + index_1];
            *total = total.clone() + (parameter_2[6 + index_1] * parameter_2[12 + index_1]).promote();
        }
        totals.map(E::demote)
    };

    //    8  Gather         2, 0               [1, 6]
    let mut value_8 = [E::zero(); 6];
    let row = input_0[0];
    assert!(row < 4, "a selection index is outside the vocabulary");
    for index_1 in 0..6 {
        value_8[index_1] = parameter_2[row * 6 + index_1];
    }

    //    9  Narrow         2  axis=1 start=1 len=4 [4, 4]
    //   10  Gather         9, 1               [3, 4]
    let selection_1 = &indices[0..3];
    let mut value_10 = [E::zero(); 12];
    for index_0 in 0..3 {
        let row = selection_1[index_0];
        for index_1 in 0..4 {
            value_10[index_0 * 4 + index_1] = parameter_2[1 + row * 6 + index_1];
        }
    }

    //   11  Gather         3, 1               [3, 2, 3]
    let mut value_11 = [E::zero(); 18];
    for index_0 in 0..3 {
        let row = selection_1[index_0];
        for index_1 in 0..2 {
            for index_2 in 0..3 {
                value_11[index_0 * 6 + index_1 * 3 + index_2] = parameter_3[row * 6 + index_1 * 3 + index_2];
            }
        }
    }

    //   12  MatMul         1, 2               [3, 6]
    let mut value_12 = [E::zero(); 18];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            leaf_1, [4, 1],
            parameter_2, [6, 1],
            3, 4, 6,
        ),
        &mut value_12,
    );

    //   13  Mul            11, 11             [3, 2, 3]
    //   14  Scatter        13, 1              [4, 2, 3]
    let value_14 = {
        let mut totals: [E::Accumulator; 24] = std::array::from_fn(|_| E::zero().promote());
        for index_0 in 0..3 {
            let row = selection_1[index_0];
            for index_1 in 0..2 {
                for index_2 in 0..3 {
                    let total = &mut totals[row * 6 + index_1 * 3 + index_2];
                    *total = total.clone() + (value_11[index_0 * 6 + index_1 * 3 + index_2] * value_11[index_0 * 6 + index_1 * 3 + index_2]).promote();
                }
            }
        }
        totals.map(E::demote)
    };

    (value_7, value_8, value_10, value_11, value_12, value_14)
}
