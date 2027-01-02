/// Computes the plan `88052a84788a6d83` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 105 elements in arrays on its stack. A scatter holds up to 10 accumulators as well while it runs.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 13, shaped `[1, 3]`
/// - node 14, shaped `[3, 4]`
/// - node 16, shaped `[3, 4]`
/// - node 17, shaped `[1, 4]`
/// - node 18, shaped `[3, 4]`
/// - node 19, shaped `[3, 4]`
/// - node 20, shaped `[2, 4]`
/// - node 21, shaped `[2, 4]`
/// - node 22, shaped `[3, 4]`
/// - node 23, shaped `[5, 2]`
/// - node 24, shaped `[3, 4]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn degenerate_lookups<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
) -> ([E; 3], [E; 12], [E; 12], [E; 4], [E; 12], [E; 12], [E; 8], [E; 8], [E; 12], [E; 10], [E; 12]) {
    let indices = sources.indices(topos::Fingerprint::new(0x8805_2a84_788a_6d83));
    let sources = sources.of(topos::Fingerprint::new(0x8805_2a84_788a_6d83));

    //    0  Parameter                         [3]
    let parameter_0 = &sources[0..3];

    //    1  Parameter                         [1, 4]
    let parameter_1 = &sources[3..7];

    //    2  Parameter                         [4]
    let parameter_2 = &sources[7..11];

    //    3  Parameter                         [5, 4]
    let parameter_3 = &sources[11..31];

    //    4  Parameter                         [3, 2]
    let parameter_4 = &sources[31..37];

    //    5  Leaf                              [2, 1]
    //    6  Leaf                              [3, 1]
    //    7  Leaf                              [3, 5]
    //    8  Leaf                              [1, 5]
    //    9  Leaf                              [3, 5]
    //   10  Leaf                              [2, 5]
    //   11  Leaf                              [3, 5]
    //   12  BroadcastAlong 0  axis=0 extent=2 [2, 3]
    //   13  Scatter        12, 5              [1, 3]
    let value_13 = {
        let mut totals: [E::Accumulator; 3] = std::array::from_fn(|_| E::zero().promote());
        for _ in 0..2 {
            for index_1 in 0..3 {
                let total = &mut totals[index_1];
                *total = total.clone() + parameter_0[index_1].promote();
            }
        }
        totals.map(E::demote)
    };

    //   14  Gather         1, 6               [3, 4]
    let mut value_14 = [E::zero(); 12];
    for index_0 in 0..3 {
        for index_1 in 0..4 {
            value_14[index_0 * 4 + index_1] = parameter_1[index_1];
        }
    }

    //   15  BroadcastAlong 2  axis=0 extent=5 [5, 4]
    //   16  Gather         15, 7              [3, 4]
    let mut value_16 = [E::zero(); 12];
    for index_0 in 0..3 {
        for index_1 in 0..4 {
            value_16[index_0 * 4 + index_1] = parameter_2[index_1];
        }
    }

    //   17  Gather         15, 8              [1, 4]
    let mut value_17 = [E::zero(); 4];
    for index_1 in 0..4 {
        value_17[index_1] = parameter_2[index_1];
    }

    //   18  Gather         15, 9              [3, 4]
    let mut value_18 = [E::zero(); 12];
    for index_0 in 0..3 {
        for index_1 in 0..4 {
            value_18[index_0 * 4 + index_1] = parameter_2[index_1];
        }
    }

    //   19  Gather         3, 9               [3, 4]
    let selection_9 = &indices[9..12];
    let mut value_19 = [E::zero(); 12];
    for index_0 in 0..3 {
        let row = selection_9[index_0];
        for index_1 in 0..4 {
            value_19[index_0 * 4 + index_1] = parameter_3[row * 4 + index_1];
        }
    }

    //   20  Gather         3, 10              [2, 4]
    let selection_10 = &indices[12..14];
    let mut value_20 = [E::zero(); 8];
    for index_0 in 0..2 {
        let row = selection_10[index_0];
        for index_1 in 0..4 {
            value_20[index_0 * 4 + index_1] = parameter_3[row * 4 + index_1];
        }
    }

    //   21  Gather         15, 10             [2, 4]
    let mut value_21 = [E::zero(); 8];
    for index_0 in 0..2 {
        for index_1 in 0..4 {
            value_21[index_0 * 4 + index_1] = parameter_2[index_1];
        }
    }

    //   22  Gather         15, 11             [3, 4]
    let mut value_22 = [E::zero(); 12];
    for index_0 in 0..3 {
        for index_1 in 0..4 {
            value_22[index_0 * 4 + index_1] = parameter_2[index_1];
        }
    }

    //   23  Scatter        4, 11              [5, 2]
    let selection_11 = &indices[14..17];
    let value_23 = {
        let mut totals: [E::Accumulator; 10] = std::array::from_fn(|_| E::zero().promote());
        for index_0 in 0..3 {
            let row = selection_11[index_0];
            for index_1 in 0..2 {
                let total = &mut totals[row * 2 + index_1];
                *total = total.clone() + parameter_4[index_0 * 2 + index_1].promote();
            }
        }
        totals.map(E::demote)
    };

    //   24  Gather         3, 11              [3, 4]
    let mut value_24 = [E::zero(); 12];
    for index_0 in 0..3 {
        let row = selection_11[index_0];
        for index_1 in 0..4 {
            value_24[index_0 * 4 + index_1] = parameter_3[row * 4 + index_1];
        }
    }

    (value_13, value_14, value_16, value_17, value_18, value_19, value_20, value_21, value_22, value_23, value_24)
}
