/// Computes the plan `1ba101ee50dd3aa0` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 72 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[3, 4]`.
/// - `input_1`: node 1, shaped `[3, 4]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 36, shaped `[3, 4]`
/// - node 17, shaped `[3, 4]`
/// - node 27, shaped `[3, 4]`
/// - node 28, shaped `[3, 4]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn elementwise_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 12],
    input_1: &[E; 12],
) -> ([E; 12], [E; 12], [E; 12], [E; 12]) {
    let sources = sources.of(topos::Fingerprint::new(0x1ba1_01ee_50dd_3aa0));

    //    0  Input                             [3, 4]
    //    1  Input                             [3, 4]
    //    2  Parameter                         []
    let parameter_2 = &sources[0..1];

    //    3  Leaf                              [3, 4]
    let leaf_3 = &sources[1..13];

    //    4  Leaf                              [3, 4]
    let leaf_4 = &sources[13..14];

    //    5  Broadcast      2  shape=[3, 4]    [3, 4]
    //    6  Mul            0, 5               [3, 4]
    //    7  Sub            6, 3               [3, 4]
    let mut value_7 = [E::zero(); 12];
    for index in 0..12 {
        value_7[index] = (input_0[index] * parameter_2[0]) - leaf_3[index];
    }

    //    8  Exp            7                  [3, 4]
    //    9  Tanh           7                  [3, 4]
    //   10  Add            9, 4               [3, 4]
    //   11  Div            8, 10              [3, 4]
    //   12  Mul            0, 0               [3, 4]
    let mut value_12 = [E::zero(); 12];
    for index in 0..12 {
        value_12[index] = input_0[index] * input_0[index];
    }

    //   13  Mul            1, 1               [3, 4]
    //   14  Ln             13                 [3, 4]
    //   15  Sqrt           12                 [3, 4]
    //   16  Add            14, 15             [3, 4]
    //   17  Sin            16                 [3, 4]
    let mut value_17 = [E::zero(); 12];
    for index in 0..12 {
        value_17[index] = ((input_1[index] * input_1[index]).fast(topos::MapOperation::Ln) + value_12[index].fast(topos::MapOperation::Sqrt)).fast(topos::MapOperation::Sin);
    }

    //   18  Mul            1, 4               [3, 4]
    //   19  Neg            18                 [3, 4]
    //   20  Log1p          19                 [3, 4]
    //   21  Cos            20                 [3, 4]
    //   22  Expm1          1                  [3, 4]
    //   23  Mul            21, 22             [3, 4]
    //   24  Erf            0                  [3, 4]
    //   25  ErfDerivative  1                  [3, 4]
    //   26  Maximum        24, 25             [3, 4]
    //   27  Powf           12, 1              [3, 4]
    let mut value_27 = [E::zero(); 12];
    for index in 0..12 {
        value_27[index] = value_12[index].powf(input_1[index]);
    }

    //   28  Div            0, 1               [3, 4]
    let mut value_28 = [E::zero(); 12];
    for index in 0..12 {
        value_28[index] = input_0[index] / input_1[index];
    }

    //   29  Add            11, 17             [3, 4]
    //   30  Sub            23, 26             [3, 4]
    //   31  Mul            29, 30             [3, 4]
    //   32  Step           27, 3              [3, 4]
    //   33  Add            31, 32             [3, 4]
    //   34  Leaf                              [3, 4]
    let leaf_34 = &sources[14..15];

    //   35  Maximum        1, 34              [3, 4]
    //   36  Add            33, 35             [3, 4]
    let mut value_36 = [E::zero(); 12];
    for index in 0..12 {
        value_36[index] = ((((value_7[index].fast(topos::MapOperation::Exp) / (value_7[index].fast(topos::MapOperation::Tanh) + leaf_4[0])) + value_17[index]) * (((-(input_1[index] * leaf_4[0])).fast(topos::MapOperation::Log1p).fast(topos::MapOperation::Cos) * input_1[index].fast(topos::MapOperation::Expm1)) - input_0[index].fast(topos::MapOperation::Erf).maximum(&input_1[index].fast(topos::MapOperation::ErfDerivative)))) + value_27[index].step(&leaf_3[index])) + input_1[index].maximum(&leaf_34[0]);
    }

    (value_36, value_17, value_27, value_28)
}
