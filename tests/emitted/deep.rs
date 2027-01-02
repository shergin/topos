/// Computes the plan `db50b1dc39bf52b4` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 25344 elements in arrays on its stack, 24576 of them in 2 slots that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[768, 16]`.
///
/// # Returns
/// The values of node 66, shaped `[768, 1]`, in row-major order.
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn deep<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 12288],
) -> [E; 768] {
    let sources = sources.of(topos::Fingerprint::new(0xdb50_b1dc_39bf_52b4));
    let mut slot_0 = [E::zero(); 12288];
    let mut slot_1 = [E::zero(); 12288];

    //    0  Input                             [768, 16]
    //    1  Parameter                         [16, 16]
    let parameter_1 = &sources[0..256];

    //    2  MatMul         0, 1               [768, 16]
    let value_2 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            input_0, [16, 1],
            parameter_1, [16, 1],
            768, 16, 16,
        ),
        value_2,
    );

    //    3  Leaf                              [768, 16]
    let leaf_3 = &sources[256..257];

    //    4  Maximum        2, 3               [768, 16]
    let value_4 = &mut slot_1;
    for index in 0..12288 {
        value_4[index] = value_2[index].maximum(&leaf_3[0]);
    }

    //    5  Parameter                         [16, 16]
    let parameter_5 = &sources[257..513];

    //    6  MatMul         4, 5               [768, 16]
    let value_6 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_4, [16, 1],
            parameter_5, [16, 1],
            768, 16, 16,
        ),
        value_6,
    );

    //    7  Leaf                              [768, 16]
    let leaf_7 = &sources[513..514];

    //    8  Maximum        6, 7               [768, 16]
    let value_8 = &mut slot_1;
    for index in 0..12288 {
        value_8[index] = value_6[index].maximum(&leaf_7[0]);
    }

    //    9  Parameter                         [16, 16]
    let parameter_9 = &sources[514..770];

    //   10  MatMul         8, 9               [768, 16]
    let value_10 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_8, [16, 1],
            parameter_9, [16, 1],
            768, 16, 16,
        ),
        value_10,
    );

    //   11  Leaf                              [768, 16]
    let leaf_11 = &sources[770..771];

    //   12  Maximum        10, 11             [768, 16]
    let value_12 = &mut slot_1;
    for index in 0..12288 {
        value_12[index] = value_10[index].maximum(&leaf_11[0]);
    }

    //   13  Parameter                         [16, 16]
    let parameter_13 = &sources[771..1027];

    //   14  MatMul         12, 13             [768, 16]
    let value_14 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_12, [16, 1],
            parameter_13, [16, 1],
            768, 16, 16,
        ),
        value_14,
    );

    //   15  Leaf                              [768, 16]
    let leaf_15 = &sources[1027..1028];

    //   16  Maximum        14, 15             [768, 16]
    let value_16 = &mut slot_1;
    for index in 0..12288 {
        value_16[index] = value_14[index].maximum(&leaf_15[0]);
    }

    //   17  Parameter                         [16, 16]
    let parameter_17 = &sources[1028..1284];

    //   18  MatMul         16, 17             [768, 16]
    let value_18 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_16, [16, 1],
            parameter_17, [16, 1],
            768, 16, 16,
        ),
        value_18,
    );

    //   19  Leaf                              [768, 16]
    let leaf_19 = &sources[1284..1285];

    //   20  Maximum        18, 19             [768, 16]
    let value_20 = &mut slot_1;
    for index in 0..12288 {
        value_20[index] = value_18[index].maximum(&leaf_19[0]);
    }

    //   21  Parameter                         [16, 16]
    let parameter_21 = &sources[1285..1541];

    //   22  MatMul         20, 21             [768, 16]
    let value_22 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_20, [16, 1],
            parameter_21, [16, 1],
            768, 16, 16,
        ),
        value_22,
    );

    //   23  Leaf                              [768, 16]
    let leaf_23 = &sources[1541..1542];

    //   24  Maximum        22, 23             [768, 16]
    let value_24 = &mut slot_1;
    for index in 0..12288 {
        value_24[index] = value_22[index].maximum(&leaf_23[0]);
    }

    //   25  Parameter                         [16, 16]
    let parameter_25 = &sources[1542..1798];

    //   26  MatMul         24, 25             [768, 16]
    let value_26 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_24, [16, 1],
            parameter_25, [16, 1],
            768, 16, 16,
        ),
        value_26,
    );

    //   27  Leaf                              [768, 16]
    let leaf_27 = &sources[1798..1799];

    //   28  Maximum        26, 27             [768, 16]
    let value_28 = &mut slot_1;
    for index in 0..12288 {
        value_28[index] = value_26[index].maximum(&leaf_27[0]);
    }

    //   29  Parameter                         [16, 16]
    let parameter_29 = &sources[1799..2055];

    //   30  MatMul         28, 29             [768, 16]
    let value_30 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_28, [16, 1],
            parameter_29, [16, 1],
            768, 16, 16,
        ),
        value_30,
    );

    //   31  Leaf                              [768, 16]
    let leaf_31 = &sources[2055..2056];

    //   32  Maximum        30, 31             [768, 16]
    let value_32 = &mut slot_1;
    for index in 0..12288 {
        value_32[index] = value_30[index].maximum(&leaf_31[0]);
    }

    //   33  Parameter                         [16, 16]
    let parameter_33 = &sources[2056..2312];

    //   34  MatMul         32, 33             [768, 16]
    let value_34 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_32, [16, 1],
            parameter_33, [16, 1],
            768, 16, 16,
        ),
        value_34,
    );

    //   35  Leaf                              [768, 16]
    let leaf_35 = &sources[2312..2313];

    //   36  Maximum        34, 35             [768, 16]
    let value_36 = &mut slot_1;
    for index in 0..12288 {
        value_36[index] = value_34[index].maximum(&leaf_35[0]);
    }

    //   37  Parameter                         [16, 16]
    let parameter_37 = &sources[2313..2569];

    //   38  MatMul         36, 37             [768, 16]
    let value_38 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_36, [16, 1],
            parameter_37, [16, 1],
            768, 16, 16,
        ),
        value_38,
    );

    //   39  Leaf                              [768, 16]
    let leaf_39 = &sources[2569..2570];

    //   40  Maximum        38, 39             [768, 16]
    let value_40 = &mut slot_1;
    for index in 0..12288 {
        value_40[index] = value_38[index].maximum(&leaf_39[0]);
    }

    //   41  Parameter                         [16, 16]
    let parameter_41 = &sources[2570..2826];

    //   42  MatMul         40, 41             [768, 16]
    let value_42 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_40, [16, 1],
            parameter_41, [16, 1],
            768, 16, 16,
        ),
        value_42,
    );

    //   43  Leaf                              [768, 16]
    let leaf_43 = &sources[2826..2827];

    //   44  Maximum        42, 43             [768, 16]
    let value_44 = &mut slot_1;
    for index in 0..12288 {
        value_44[index] = value_42[index].maximum(&leaf_43[0]);
    }

    //   45  Parameter                         [16, 16]
    let parameter_45 = &sources[2827..3083];

    //   46  MatMul         44, 45             [768, 16]
    let value_46 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_44, [16, 1],
            parameter_45, [16, 1],
            768, 16, 16,
        ),
        value_46,
    );

    //   47  Leaf                              [768, 16]
    let leaf_47 = &sources[3083..3084];

    //   48  Maximum        46, 47             [768, 16]
    let value_48 = &mut slot_1;
    for index in 0..12288 {
        value_48[index] = value_46[index].maximum(&leaf_47[0]);
    }

    //   49  Parameter                         [16, 16]
    let parameter_49 = &sources[3084..3340];

    //   50  MatMul         48, 49             [768, 16]
    let value_50 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_48, [16, 1],
            parameter_49, [16, 1],
            768, 16, 16,
        ),
        value_50,
    );

    //   51  Leaf                              [768, 16]
    let leaf_51 = &sources[3340..3341];

    //   52  Maximum        50, 51             [768, 16]
    let value_52 = &mut slot_1;
    for index in 0..12288 {
        value_52[index] = value_50[index].maximum(&leaf_51[0]);
    }

    //   53  Parameter                         [16, 16]
    let parameter_53 = &sources[3341..3597];

    //   54  MatMul         52, 53             [768, 16]
    let value_54 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_52, [16, 1],
            parameter_53, [16, 1],
            768, 16, 16,
        ),
        value_54,
    );

    //   55  Leaf                              [768, 16]
    let leaf_55 = &sources[3597..3598];

    //   56  Maximum        54, 55             [768, 16]
    let value_56 = &mut slot_1;
    for index in 0..12288 {
        value_56[index] = value_54[index].maximum(&leaf_55[0]);
    }

    //   57  Parameter                         [16, 16]
    let parameter_57 = &sources[3598..3854];

    //   58  MatMul         56, 57             [768, 16]
    let value_58 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_56, [16, 1],
            parameter_57, [16, 1],
            768, 16, 16,
        ),
        value_58,
    );

    //   59  Leaf                              [768, 16]
    let leaf_59 = &sources[3854..3855];

    //   60  Maximum        58, 59             [768, 16]
    let value_60 = &mut slot_1;
    for index in 0..12288 {
        value_60[index] = value_58[index].maximum(&leaf_59[0]);
    }

    //   61  Parameter                         [16, 16]
    let parameter_61 = &sources[3855..4111];

    //   62  MatMul         60, 61             [768, 16]
    let value_62 = &mut slot_0;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_60, [16, 1],
            parameter_61, [16, 1],
            768, 16, 16,
        ),
        value_62,
    );

    //   63  Leaf                              [768, 16]
    let leaf_63 = &sources[4111..4112];

    //   64  Maximum        62, 63             [768, 16]
    let value_64 = &mut slot_1;
    for index in 0..12288 {
        value_64[index] = value_62[index].maximum(&leaf_63[0]);
    }

    //   65  Parameter                         [16, 1]
    let parameter_65 = &sources[4112..4128];

    //   66  MatMul         64, 65             [768, 1]
    let mut value_66 = [E::zero(); 768];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_64, [16, 1],
            parameter_65, [1, 1],
            768, 16, 1,
        ),
        &mut value_66,
    );

    value_66
}
