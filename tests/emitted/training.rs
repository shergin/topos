/// Computes the plan `75f6c3c680249762` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 835 elements in arrays on its stack, 128 of them in 1 slot that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[4, 8]`.
/// - `input_1`: node 1, shaped `[4, 3]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 16, shaped `[]`
/// - node 69, shaped `[8, 16]`
/// - node 61, shaped `[16]`
/// - node 45, shaped `[16, 3]`
/// - node 37, shaped `[3]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn training<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 32],
    input_1: &[E; 12],
) -> ([E; 1], [E; 128], [E; 16], [E; 48], [E; 3]) {
    let sources = sources.of(topos::Fingerprint::new(0x75f6_c3c6_8024_9762));
    let mut slot_0 = [E::zero(); 128];

    //    0  Input                             [4, 8]
    //    1  Input                             [4, 3]
    //    2  Parameter                         [8, 16]
    let parameter_2 = &sources[0..128];

    //    3  Parameter                         [16]
    let parameter_3 = &sources[128..144];

    //    4  Parameter                         [16, 3]
    let parameter_4 = &sources[144..192];

    //    5  Parameter                         [3]
    let parameter_5 = &sources[192..195];

    //    6  MatMul         0, 2               [4, 16]
    let mut value_6 = [E::zero(); 64];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [8, 1],
            parameter_2, [16, 1],
            4, 8, 16,
        ),
        &mut value_6,
    );

    //    7  BroadcastAlong 3  axis=0 extent=4 [4, 16]
    //    8  Add            6, 7               [4, 16]
    let mut value_8 = [E::zero(); 64];
    for index_0 in 0..4 {
        for index_1 in 0..16 {
            value_8[index_0 * 16 + index_1] = value_6[index_0 * 16 + index_1] + parameter_3[index_1];
        }
    }

    //    9  Leaf                              [4, 16]
    let leaf_9 = &sources[195..196];

    //   10  Maximum        8, 9               [4, 16]
    let mut value_10 = [E::zero(); 64];
    for index in 0..64 {
        value_10[index] = value_8[index].maximum(&leaf_9[0]);
    }

    //   11  MatMul         10, 4              [4, 3]
    let mut value_11 = [E::zero(); 12];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_10, [16, 1],
            parameter_4, [3, 1],
            4, 16, 3,
        ),
        &mut value_11,
    );

    //   12  BroadcastAlong 5  axis=0 extent=4 [4, 3]
    //   13  Add            11, 12             [4, 3]
    //   14  Sub            13, 1              [4, 3]
    let mut value_14 = [E::zero(); 12];
    for index_0 in 0..4 {
        for index_1 in 0..3 {
            value_14[index_0 * 3 + index_1] = (value_11[index_0 * 3 + index_1] + parameter_5[index_1]) - input_1[index_0 * 3 + index_1];
        }
    }

    //   15  Mul            14, 14             [4, 3]
    //   16  Sum            15                 []
    let value_16 = {
        let mut total = (value_14[0] * value_14[0]).promote();
        for index in 1..12 {
            total = total + (value_14[index] * value_14[index]).promote();
        }
        [E::demote(total)]
    };

    //   17  Leaf                              []
    let leaf_17 = &sources[196..197];

    //   18  Broadcast      17  shape=[4, 3]   [4, 3]
    //   19  Leaf                              [4, 3]
    let leaf_19 = &sources[197..198];

    //   20  Add            19, 18             [4, 3]
    let mut value_20 = [E::zero(); 12];
    for index in 0..12 {
        value_20[index] = leaf_19[0] + leaf_17[0];
    }

    //   21  Mul            20, 14             [4, 3]
    //   22  Mul            20, 14             [4, 3]
    //   23  Leaf                              [4, 3]
    let leaf_23 = &sources[198..199];

    //   24  Add            23, 21             [4, 3]
    //   25  Add            24, 22             [4, 3]
    //   27  Leaf                              [4, 3]
    let leaf_27 = &sources[199..200];

    //   28  Add            27, 25             [4, 3]
    let mut value_28 = [E::zero(); 12];
    for index in 0..12 {
        value_28[index] = leaf_27[0] + ((leaf_23[0] + (value_20[index] * value_14[index])) + (value_20[index] * value_14[index]));
    }

    //   31  Leaf                              [4, 3]
    let leaf_31 = &sources[200..201];

    //   32  Add            31, 28             [4, 3]
    let mut value_32 = [E::zero(); 12];
    for index in 0..12 {
        value_32[index] = leaf_31[0] + value_28[index];
    }

    //   33  Leaf                              [4, 3]
    let leaf_33 = &sources[201..202];

    //   34  Add            33, 28             [4, 3]
    //   35  SumAlong       34  axis=0         [3]
    let mut value_35 = [E::zero(); 3];
    for index_1 in 0..3 {
        let mut total = (leaf_33[0] + value_28[index_1]).promote();
        for index_0 in 1..4 {
            total = total + (leaf_33[0] + value_28[index_0 * 3 + index_1]).promote();
        }
        value_35[index_1] = E::demote(total);
    }

    //   36  Leaf                              [3]
    let leaf_36 = &sources[202..203];

    //   37  Add            36, 35             [3]
    let mut value_37 = [E::zero(); 3];
    for index in 0..3 {
        value_37[index] = leaf_36[0] + value_35[index];
    }

    //   38  Permute        4  order=[1, 0]    [3, 16]
    //   39  MatMul         32, 38             [4, 16]
    let mut value_39 = [E::zero(); 64];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_32, [3, 1],
            parameter_4, [1, 3],
            4, 3, 16,
        ),
        &mut value_39,
    );

    //   40  Permute        10  order=[1, 0]   [16, 4]
    //   41  MatMul         40, 32             [16, 3]
    let mut value_41 = [E::zero(); 48];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_10, [1, 16],
            &value_32, [3, 1],
            16, 4, 3,
        ),
        &mut value_41,
    );

    //   42  Leaf                              [4, 16]
    let leaf_42 = &sources[203..204];

    //   43  Add            42, 39             [4, 16]
    //   44  Leaf                              [16, 3]
    let leaf_44 = &sources[204..205];

    //   45  Add            44, 41             [16, 3]
    let mut value_45 = [E::zero(); 48];
    for index in 0..48 {
        value_45[index] = leaf_44[0] + value_41[index];
    }

    //   46  Step           8, 9               [4, 16]
    //   47  Mul            43, 46             [4, 16]
    //   51  Leaf                              [4, 16]
    let leaf_51 = &sources[205..206];

    //   52  Add            51, 47             [4, 16]
    let mut value_52 = [E::zero(); 64];
    for index in 0..64 {
        value_52[index] = leaf_51[0] + ((leaf_42[0] + value_39[index]) * value_8[index].step(&leaf_9[0]));
    }

    //   55  Leaf                              [4, 16]
    let leaf_55 = &sources[206..207];

    //   56  Add            55, 52             [4, 16]
    let mut value_56 = [E::zero(); 64];
    for index in 0..64 {
        value_56[index] = leaf_55[0] + value_52[index];
    }

    //   57  Leaf                              [4, 16]
    let leaf_57 = &sources[207..208];

    //   58  Add            57, 52             [4, 16]
    //   59  SumAlong       58  axis=0         [16]
    let mut value_59 = [E::zero(); 16];
    for index_1 in 0..16 {
        let mut total = (leaf_57[0] + value_52[index_1]).promote();
        for index_0 in 1..4 {
            total = total + (leaf_57[0] + value_52[index_0 * 16 + index_1]).promote();
        }
        value_59[index_1] = E::demote(total);
    }

    //   60  Leaf                              [16]
    let leaf_60 = &sources[208..209];

    //   61  Add            60, 59             [16]
    let mut value_61 = [E::zero(); 16];
    for index in 0..16 {
        value_61[index] = leaf_60[0] + value_59[index];
    }

    //   64  Permute        0  order=[1, 0]    [8, 4]
    //   65  MatMul         64, 56             [8, 16]
    let value_65 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [1, 8],
            &value_56, [16, 1],
            8, 4, 16,
        ),
        value_65,
    );

    //   68  Leaf                              [8, 16]
    let leaf_68 = &sources[209..210];

    //   69  Add            68, 65             [8, 16]
    let mut value_69 = [E::zero(); 128];
    for index in 0..128 {
        value_69[index] = leaf_68[0] + value_65[index];
    }

    (value_16, value_69, value_61, value_45, value_37)
}
