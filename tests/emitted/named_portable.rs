/// Computes the plan `48fece4a9b82e14b` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 39 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `indices`: node 0, the row indices of a selection shaped `[3, 5]`.
/// - `total`: node 4, shaped `[3, 4]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 11, shaped `[3]`
/// - node 10, shaped `[3, 4]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn named_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    indices: &[usize; 3],
    total: &[E; 12],
) -> ([E; 3], [E; 12]) {
    let input_0 = indices;
    let input_4 = total;
    let indices = sources.indices(topos::Fingerprint::new(0x48fe_ce4a_9b82_e14b));
    let sources = sources.of(topos::Fingerprint::new(0x48fe_ce4a_9b82_e14b));

    //    0  Input                             [3, 5]
    //    1  Leaf                              [3, 3]
    //    2  Parameter                         [5, 4]
    let parameter_2 = &sources[0..20];

    //    3  Parameter                         [3, 4]
    let parameter_3 = &sources[20..32];

    //    4  Input                             [3, 4]
    //    5  Gather         2, 0               [3, 4]
    let mut value_5 = [E::zero(); 12];
    for index_0 in 0..3 {
        let row = input_0[index_0];
        assert!(row < 5, "a selection index is outside the vocabulary");
        for index_1 in 0..4 {
            value_5[index_0 * 4 + index_1] = parameter_2[row * 4 + index_1];
        }
    }

    //    6  Gather         3, 1               [3, 4]
    let selection_1 = &indices[0..3];
    let mut value_6 = [E::zero(); 12];
    for index_0 in 0..3 {
        let row = selection_1[index_0];
        for index_1 in 0..4 {
            value_6[index_0 * 4 + index_1] = parameter_3[row * 4 + index_1];
        }
    }

    //    7  Add            5, 6               [3, 4]
    //    8  Mul            7, 4               [3, 4]
    //    9  Add            8, 4               [3, 4]
    //   10  Tanh           9                  [3, 4]
    let mut value_10 = [E::zero(); 12];
    for index in 0..12 {
        value_10[index] = (((value_5[index] + value_6[index]) * input_4[index]) + input_4[index]).fast(topos::MapOperation::Tanh);
    }

    //   11  SumAlong       10  axis=1         [3]
    let mut value_11 = [E::zero(); 3];
    for index_0 in 0..3 {
        let mut total = value_10[index_0 * 4].promote();
        for index_1 in 1..4 {
            total = total + value_10[index_0 * 4 + index_1].promote();
        }
        value_11[index_0] = E::demote(total);
    }

    (value_11, value_10)
}
