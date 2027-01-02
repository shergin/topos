/// Computes the plan `16f38bf8f5b95861` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 768 elements in arrays on its stack, 576 of them in 2 slots that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[12, 8]`.
///
/// # Returns
/// The values of node 9, shaped `[12, 16]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn slot_fold<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 96],
) -> [E; 192] {
    let sources = sources.of(topos::Fingerprint::new(0x16f3_8bf8_f5b9_5861));
    let mut slot_0 = [E::zero(); 384];
    let mut slot_1 = [E::zero(); 192];

    //    0  Input                             [12, 8]
    //    1  Parameter                         [8, 32]
    let parameter_1 = &sources[0..256];

    //    2  Parameter                         [32, 16]
    let parameter_2 = &sources[256..768];

    //    3  Parameter                         [12, 16]
    let parameter_3 = &sources[768..960];

    //    4  MatMul         0, 1               [12, 32]
    let value_4 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [8, 1],
            parameter_1, [32, 1],
            12, 8, 32,
        ),
        value_4,
    );

    //    5  MatMul         4, 2               [12, 16]
    let value_5 = &mut slot_1;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_4, [32, 1],
            parameter_2, [16, 1],
            12, 32, 16,
        ),
        value_5,
    );

    //    6  Unfold         5  axis=1 size=2 step=3 dilation=1 [12, 5, 2]
    //    7  Mul            6, 6               [12, 5, 2]
    //    8  Fold           7  axis=1 size=2 step=3 dilation=1 extent=16 [12, 16]
    let value_8 = slot_0.first_chunk_mut::<192>().expect("the slot holds the value");
    for index_0 in 0..12 {
        for index_1 in 0..16 {
            let mut total = E::zero().promote();
            for index_2 in 0..2 {
                let reach = index_2;
                if reach > index_1 {
                    break;
                }
                let rest = index_1 - reach;
                if rest % 3 != 0 {
                    continue;
                }
                let window = rest / 3;
                if window >= 5 {
                    continue;
                }
                total = total + (value_5[index_0 * 16 + window * 3 + index_2] * value_5[index_0 * 16 + window * 3 + index_2]).promote();
            }
            value_8[index_0 * 16 + index_1] = E::demote(total);
        }
    }

    //    9  Sub            8, 3               [12, 16]
    let mut value_9 = [E::zero(); 192];
    for index in 0..192 {
        value_9[index] = value_8[index] - parameter_3[index];
    }

    value_9
}
