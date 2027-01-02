/// Computes the plan `c5d6f83205324598` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 1104 elements in arrays on its stack, 720 of them in 3 slots that values share in turn. A scatter holds up to 192 accumulators as well while it runs.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, the row indices of a selection shaped `[6, 12]`.
///
/// # Returns
/// The values of node 27, shaped `[12, 16]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn slot_scatter<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[usize; 6],
) -> [E; 192] {
    let sources = sources.of(topos::Fingerprint::new(0xc5d6_f832_0532_4598));
    let mut slot_0 = [E::zero(); 240];
    let mut slot_1 = [E::zero(); 240];
    let mut slot_2 = [E::zero(); 240];

    //    0  Input                             [6, 12]
    //    1  Parameter                         [12, 16]
    let parameter_1 = &sources[0..192];

    //    2  Parameter                         [16, 40]
    let parameter_2 = &sources[192..832];

    //    3  Gather         1, 0               [6, 16]
    let mut value_3 = [E::zero(); 96];
    for index_0 in 0..6 {
        let row = input_0[index_0];
        assert!(row < 12, "a selection index is outside the vocabulary");
        for index_1 in 0..16 {
            value_3[index_0 * 16 + index_1] = parameter_1[row * 16 + index_1];
        }
    }

    //    4  MatMul         3, 2               [6, 40]
    let value_4 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_3, [16, 1],
            parameter_2, [40, 1],
            6, 16, 40,
        ),
        value_4,
    );

    //    7  Leaf                              []
    let leaf_7 = &sources[832..833];

    //    8  Broadcast      7  shape=[6, 40]   [6, 40]
    //    9  Leaf                              [6, 40]
    let leaf_9 = &sources[833..834];

    //   10  Add            9, 8               [6, 40]
    let value_10 = &mut slot_1;
    for index in 0..240 {
        value_10[index] = leaf_9[0] + leaf_7[0];
    }

    //   11  Mul            10, 4              [6, 40]
    //   12  Mul            10, 4              [6, 40]
    //   13  Leaf                              [6, 40]
    let leaf_13 = &sources[834..835];

    //   14  Add            13, 11             [6, 40]
    //   15  Add            14, 12             [6, 40]
    let value_15 = &mut slot_2;
    for index in 0..240 {
        value_15[index] = (leaf_13[0] + (value_10[index] * value_4[index])) + (value_10[index] * value_4[index]);
    }

    //   16  Permute        2  order=[1, 0]    [40, 16]
    //   17  MatMul         15, 16             [6, 16]
    let mut value_17 = [E::zero(); 96];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_15, [40, 1],
            parameter_2, [1, 40],
            6, 40, 16,
        ),
        &mut value_17,
    );

    //   20  Leaf                              [6, 16]
    let leaf_20 = &sources[835..836];

    //   21  Add            20, 17             [6, 16]
    //   24  Scatter        21, 0              [12, 16]
    let value_24 = slot_0.first_chunk_mut::<192>().expect("the slot holds the value");
    {
        let mut totals: [E::Accumulator; 192] = std::array::from_fn(|_| E::zero().promote());
        for index_0 in 0..6 {
            let row = input_0[index_0];
            assert!(row < 12, "a selection index is outside the vocabulary");
            for index_1 in 0..16 {
                let total = &mut totals[row * 16 + index_1];
                *total = total.clone() + (leaf_20[0] + value_17[index_0 * 16 + index_1]).promote();
            }
        }
        for (element, total) in value_24.iter_mut().zip(&totals) {
            *element = E::demote(total.clone());
        }
    }

    //   25  Leaf                              [12, 16]
    let leaf_25 = &sources[836..837];

    //   26  Add            25, 24             [12, 16]
    //   27  Sub            1, 26              [12, 16]
    let mut value_27 = [E::zero(); 192];
    for index in 0..192 {
        value_27[index] = parameter_1[index] - (leaf_25[0] + value_24[index]);
    }

    value_27
}
