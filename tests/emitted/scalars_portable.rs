/// Computes the plan `5cce197cb98f22be` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 2 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_1`: node 1, shaped `[]`.
/// - `input_2`: node 2, shaped `[]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 7, shaped `[]`
/// - node 5, shaped `[]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn scalars_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_1: &[E; 1],
    input_2: &[E; 1],
) -> ([E; 1], [E; 1]) {
    let sources = sources.of(topos::Fingerprint::new(0x5cce_197c_b98f_22be));

    //    0  Parameter                         []
    let parameter_0 = &sources[0..1];

    //    1  Input                             []
    //    2  Input                             []
    //    3  Leaf                              []
    let leaf_3 = &sources[1..2];

    //    4  Mul            0, 1               []
    //    5  Sub            4, 2               []
    let value_5 = [(parameter_0[0] * input_1[0]) - input_2[0]];

    //    6  Div            5, 3               []
    //    7  Tanh           6                  []
    let value_7 = [(value_5[0] / leaf_3[0]).fast(topos::MapOperation::Tanh)];

    (value_7, value_5)
}
