/// Computes the plan `b4a450ee0a269134` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 420 elements in arrays on its stack, 210 of them in 1 slot that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[3, 20]`.
///
/// # Returns
/// The values of node 6, shaped `[3, 70]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn wide_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 60],
) -> [E; 210] {
    let sources = sources.of(topos::Fingerprint::new(0xb4a4_50ee_0a26_9134));
    let mut slot_0 = [E::zero(); 210];

    //    0  Input                             [3, 20]
    //    1  Parameter                         [20, 70]
    let parameter_1 = &sources[0..1400];

    //    2  Parameter                         [70]
    let parameter_2 = &sources[1400..1470];

    //    3  MatMul         0, 1               [3, 70]
    let value_3 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [20, 1],
            parameter_1, [70, 1],
            3, 20, 70,
        ),
        value_3,
    );

    //    4  BroadcastAlong 2  axis=0 extent=3 [3, 70]
    //    5  Add            3, 4               [3, 70]
    //    6  Tanh           5                  [3, 70]
    let mut value_6 = [E::zero(); 210];
    for index_0 in 0..3 {
        for index_1 in 0..70 {
            value_6[index_0 * 70 + index_1] = (value_3[index_0 * 70 + index_1] + parameter_2[index_1]).fast(topos::MapOperation::Tanh);
        }
    }

    value_6
}
