/// Computes the plan `9587afe446c1225b` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 175 elements in arrays on its stack.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[3, 4]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 18, shaped `[2, 5]`
/// - node 11, shaped `[3, 4]`
/// - node 14, shaped `[5, 5]`
/// - node 16, shaped `[2, 10]`
/// - node 8, shaped `[2, 3]`
/// - node 5, shaped `[5, 3]`
/// - node 19, shaped `[2, 5]`
/// - node 0, shaped `[3, 4]`
/// - node 1, shaped `[4, 5]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn views<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 12],
) -> ([E; 10], [E; 12], [E; 25], [E; 20], [E; 6], [E; 15], [E; 10], [E; 12], [E; 20]) {
    let sources = sources.of(topos::Fingerprint::new(0x9587_afe4_46c1_225b));

    //    0  Input                             [3, 4]
    //    1  Parameter                         [4, 5]
    let parameter_1 = &sources[0..20];

    //    2  Parameter                         [2, 6]
    let parameter_2 = &sources[20..32];

    //    3  Parameter                         [3, 6]
    let parameter_3 = &sources[32..50];

    //    4  MatMul         0, 1               [3, 5]
    let mut value_4 = [E::zero(); 15];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [4, 1],
            parameter_1, [5, 1],
            3, 4, 5,
        ),
        &mut value_4,
    );

    //    5  Permute        4  order=[1, 0]    [5, 3]
    //    6  MatMul         5, 0               [5, 4]
    let mut value_6 = [E::zero(); 20];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_4, [1, 5],
            input_0, [4, 1],
            5, 3, 4,
        ),
        &mut value_6,
    );

    //    7  Permute        3  order=[1, 0]    [6, 3]
    //    8  MatMul         2, 7               [2, 3]
    let mut value_8 = [E::zero(); 6];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            parameter_2, [6, 1],
            parameter_3, [1, 6],
            2, 6, 3,
        ),
        &mut value_8,
    );

    //    9  Narrow         6  axis=0 start=1 len=3 [3, 4]
    //   10  Mul            9, 0               [3, 4]
    //   11  Sub            10, 9              [3, 4]
    let mut value_11 = [E::zero(); 12];
    for index in 0..12 {
        value_11[index] = (value_6[4 + index] * input_0[index]) - value_6[4 + index];
    }

    //   12  Narrow         6  axis=1 start=1 len=2 [5, 2]
    //   13  Narrow         1  axis=0 start=1 len=2 [2, 5]
    //   14  MatMul         12, 13             [5, 5]
    let mut value_14 = [E::zero(); 25];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_6[1..], [4, 1],
            &parameter_1[5..], [5, 1],
            5, 2, 5,
        ),
        &mut value_14,
    );

    //   15  Reshape        6  shape=[2, 10]   [2, 10]
    //   16  Mul            15, 15             [2, 10]
    let mut value_16 = [E::zero(); 20];
    for index in 0..20 {
        value_16[index] = value_6[index] * value_6[index];
    }

    //   17  Reshape        12  shape=[2, 5]   [2, 5]
    let mut value_17 = [E::zero(); 10];
    for index_0 in 0..5 {
        for index_1 in 0..2 {
            value_17[index_0 * 2 + index_1] = value_6[1 + index_0 * 4 + index_1];
        }
    }

    //   18  Mul            17, 17             [2, 5]
    let mut value_18 = [E::zero(); 10];
    for index in 0..10 {
        value_18[index] = value_17[index] * value_17[index];
    }

    //   19  Narrow         4  axis=0 start=0 len=2 [2, 5]
    // Result 5 is a view: its elements are copied out.
    let mut value_5 = [E::zero(); 15];
    for index_0 in 0..5 {
        for index_1 in 0..3 {
            value_5[index_0 * 3 + index_1] = value_4[index_0 + index_1 * 5];
        }
    }

    // Result 19 is a view: its elements are copied out.
    let mut value_19 = [E::zero(); 10];
    for index in 0..10 {
        value_19[index] = value_4[index];
    }

    // Result 0 is a view: its elements are copied out.
    let mut value_0 = [E::zero(); 12];
    for index in 0..12 {
        value_0[index] = input_0[index];
    }

    // Result 1 is a view: its elements are copied out.
    let mut value_1 = [E::zero(); 20];
    for index in 0..20 {
        value_1[index] = parameter_1[index];
    }

    (value_18, value_11, value_14, value_16, value_8, value_5, value_19, value_0, value_1)
}
