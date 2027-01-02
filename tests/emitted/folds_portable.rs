/// Computes the plan `f20bd8429f0ec626` under `Numerics::Portable`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 2994 elements in arrays on its stack, 1893 of them in 4 slots that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[1, 2, 7, 7]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 33, shaped `[]`
/// - node 141, shaped `[1, 2, 7, 7]`
/// - node 143, shaped `[1, 2, 7, 7]`
/// - node 145, shaped `[1, 2, 7, 7]`
/// - node 120, shaped `[3, 2, 3, 3]`
/// - node 106, shaped `[3]`
/// - node 69, shaped `[2, 3, 3, 3]`
/// - node 55, shaped `[2]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn folds_portable<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 98],
) -> ([E; 1], [E; 98], [E; 98], [E; 98], [E; 54], [E; 3], [E; 54], [E; 2]) {
    let sources = sources.of(topos::Fingerprint::new(0xf20b_d842_9f0e_c626));
    let mut slot_0 = [E::zero(); 882];
    let mut slot_1 = [E::zero(); 432];
    let mut slot_2 = [E::zero(); 432];
    let mut slot_3 = [E::zero(); 147];

    //    0  Input                             [1, 2, 7, 7]
    //    1  Parameter                         [3, 2, 3, 3]
    let parameter_1 = &sources[0..54];

    //    2  Parameter                         [3]
    let parameter_2 = &sources[54..57];

    //    3  Parameter                         [2, 3, 3, 3]
    let parameter_3 = &sources[57..111];

    //    4  Parameter                         [2]
    let parameter_4 = &sources[111..113];

    //    5  Pad            0  axis=2 start=1 full_extent=9 [1, 2, 9, 7]
    let value_5 = slot_0.first_chunk_mut::<126>().expect("the slot holds the value");
    value_5.fill(E::zero());
    for index_1 in 0..2 {
        for index_2 in 0..7 {
            for index_3 in 0..7 {
                value_5[7 + index_1 * 63 + index_2 * 7 + index_3] = input_0[index_1 * 49 + index_2 * 7 + index_3];
            }
        }
    }

    //    6  Pad            5  axis=3 start=1 full_extent=9 [1, 2, 9, 9]
    let value_6 = slot_1.first_chunk_mut::<162>().expect("the slot holds the value");
    value_6.fill(E::zero());
    for index_1 in 0..2 {
        for index_2 in 0..9 {
            for index_3 in 0..7 {
                value_6[1 + index_1 * 81 + index_2 * 9 + index_3] = value_5[index_1 * 63 + index_2 * 7 + index_3];
            }
        }
    }

    //    7  Unfold         6  axis=2 size=3 step=1 dilation=1 [1, 2, 7, 3, 9]
    //    8  Unfold         7  axis=4 size=3 step=1 dilation=1 [1, 2, 7, 3, 7, 3]
    //    9  Permute        8  order=[0, 2, 4, 1, 3, 5] [1, 7, 7, 2, 3, 3]
    //   10  Reshape        9  shape=[49, 18]  [49, 18]
    let value_10 = &mut slot_0;
    for index_1 in 0..7 {
        for index_2 in 0..7 {
            for index_3 in 0..2 {
                for index_4 in 0..3 {
                    for index_5 in 0..3 {
                        value_10[index_1 * 126 + index_2 * 18 + index_3 * 9 + index_4 * 3 + index_5] = value_6[index_1 * 9 + index_2 + index_3 * 81 + index_4 * 9 + index_5];
                    }
                }
            }
        }
    }

    //   11  Permute        1  order=[1, 2, 3, 0] [2, 3, 3, 3]
    //   12  Reshape        11  shape=[18, 3]  [18, 3]
    let mut value_12 = [E::zero(); 54];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            for index_2 in 0..3 {
                for index_3 in 0..3 {
                    value_12[index_0 * 27 + index_1 * 9 + index_2 * 3 + index_3] = parameter_1[index_0 * 9 + index_1 * 3 + index_2 + index_3 * 18];
                }
            }
        }
    }

    //   13  MatMul         10, 12             [49, 3]
    let value_13 = slot_1.first_chunk_mut::<147>().expect("the slot holds the value");
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_10, [18, 1],
            &value_12, [3, 1],
            49, 18, 3,
        ),
        value_13,
    );

    //   14  BroadcastAlong 2  axis=0 extent=49 [49, 3]
    //   15  Add            13, 14             [49, 3]
    let value_15 = slot_2.first_chunk_mut::<147>().expect("the slot holds the value");
    for index_0 in 0..49 {
        for index_1 in 0..3 {
            value_15[index_0 * 3 + index_1] = value_13[index_0 * 3 + index_1] + parameter_2[index_1];
        }
    }

    //   16  Reshape        15  shape=[1, 7, 7, 3] [1, 7, 7, 3]
    //   17  Permute        16  order=[0, 3, 1, 2] [1, 3, 7, 7]
    //   18  Tanh           17                 [1, 3, 7, 7]
    let value_18 = &mut slot_3;
    for index_1 in 0..3 {
        for index_2 in 0..7 {
            for index_3 in 0..7 {
                value_18[index_1 * 49 + index_2 * 7 + index_3] = value_15[index_1 + index_2 * 21 + index_3 * 3].fast(topos::MapOperation::Tanh);
            }
        }
    }

    //   19  Pad            18  axis=2 start=1 full_extent=9 [1, 3, 9, 7]
    let value_19 = slot_1.first_chunk_mut::<189>().expect("the slot holds the value");
    value_19.fill(E::zero());
    for index_1 in 0..3 {
        for index_2 in 0..7 {
            for index_3 in 0..7 {
                value_19[7 + index_1 * 63 + index_2 * 7 + index_3] = value_18[index_1 * 49 + index_2 * 7 + index_3];
            }
        }
    }

    //   20  Pad            19  axis=3 start=1 full_extent=9 [1, 3, 9, 9]
    let value_20 = slot_2.first_chunk_mut::<243>().expect("the slot holds the value");
    value_20.fill(E::zero());
    for index_1 in 0..3 {
        for index_2 in 0..9 {
            for index_3 in 0..7 {
                value_20[1 + index_1 * 81 + index_2 * 9 + index_3] = value_19[index_1 * 63 + index_2 * 7 + index_3];
            }
        }
    }

    //   21  Unfold         20  axis=2 size=3 step=2 dilation=1 [1, 3, 4, 3, 9]
    //   22  Unfold         21  axis=4 size=3 step=2 dilation=1 [1, 3, 4, 3, 4, 3]
    //   23  Permute        22  order=[0, 2, 4, 1, 3, 5] [1, 4, 4, 3, 3, 3]
    //   24  Reshape        23  shape=[16, 27] [16, 27]
    let value_24 = &mut slot_1;
    for index_1 in 0..4 {
        for index_2 in 0..4 {
            for index_3 in 0..3 {
                for index_4 in 0..3 {
                    for index_5 in 0..3 {
                        value_24[index_1 * 108 + index_2 * 27 + index_3 * 9 + index_4 * 3 + index_5] = value_20[index_1 * 18 + index_2 * 2 + index_3 * 81 + index_4 * 9 + index_5];
                    }
                }
            }
        }
    }

    //   25  Permute        3  order=[1, 2, 3, 0] [3, 3, 3, 2]
    //   26  Reshape        25  shape=[27, 2]  [27, 2]
    let mut value_26 = [E::zero(); 54];
    for index_0 in 0..3 {
        for index_1 in 0..3 {
            for index_2 in 0..3 {
                for index_3 in 0..2 {
                    value_26[index_0 * 18 + index_1 * 6 + index_2 * 2 + index_3] = parameter_3[index_0 * 9 + index_1 * 3 + index_2 + index_3 * 27];
                }
            }
        }
    }

    //   27  MatMul         24, 26             [16, 2]
    let mut value_27 = [E::zero(); 32];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_24, [27, 1],
            &value_26, [2, 1],
            16, 27, 2,
        ),
        &mut value_27,
    );

    //   28  BroadcastAlong 4  axis=0 extent=16 [16, 2]
    //   29  Add            27, 28             [16, 2]
    let mut value_29 = [E::zero(); 32];
    for index_0 in 0..16 {
        for index_1 in 0..2 {
            value_29[index_0 * 2 + index_1] = value_27[index_0 * 2 + index_1] + parameter_4[index_1];
        }
    }

    //   30  Reshape        29  shape=[1, 4, 4, 2] [1, 4, 4, 2]
    //   31  Permute        30  order=[0, 3, 1, 2] [1, 2, 4, 4]
    //   32  Mul            31, 31             [1, 2, 4, 4]
    //   33  Sum            32                 []
    let mut value_32 = [E::zero(); 32];
    for index_1 in 0..2 {
        for index_2 in 0..4 {
            for index_3 in 0..4 {
                value_32[index_1 * 16 + index_2 * 4 + index_3] = value_29[index_1 + index_2 * 8 + index_3 * 2] * value_29[index_1 + index_2 * 8 + index_3 * 2];
            }
        }
    }
    let value_33 = {
        let mut total = value_32[0].promote();
        for index in 1..32 {
            total = total + value_32[index].promote();
        }
        [E::demote(total)]
    };

    //   34  Leaf                              []
    let leaf_34 = &sources[113..114];

    //   35  Broadcast      34  shape=[1, 2, 4, 4] [1, 2, 4, 4]
    //   36  Leaf                              [1, 2, 4, 4]
    let leaf_36 = &sources[114..115];

    //   37  Add            36, 35             [1, 2, 4, 4]
    let mut value_37 = [E::zero(); 32];
    for index in 0..32 {
        value_37[index] = leaf_36[0] + leaf_34[0];
    }

    //   38  Mul            37, 31             [1, 2, 4, 4]
    //   39  Mul            37, 31             [1, 2, 4, 4]
    //   40  Leaf                              [1, 2, 4, 4]
    let leaf_40 = &sources[115..116];

    //   41  Add            40, 38             [1, 2, 4, 4]
    //   42  Add            41, 39             [1, 2, 4, 4]
    let mut value_42 = [E::zero(); 32];
    for index_1 in 0..2 {
        for index_2 in 0..4 {
            for index_3 in 0..4 {
                value_42[index_1 * 16 + index_2 * 4 + index_3] = (leaf_40[0] + (value_37[index_1 * 16 + index_2 * 4 + index_3] * value_29[index_1 + index_2 * 8 + index_3 * 2])) + (value_37[index_1 * 16 + index_2 * 4 + index_3] * value_29[index_1 + index_2 * 8 + index_3 * 2]);
            }
        }
    }

    //   43  Permute        42  order=[0, 2, 3, 1] [1, 4, 4, 2]
    //   44  Leaf                              [1, 4, 4, 2]
    let leaf_44 = &sources[116..117];

    //   45  Add            44, 43             [1, 4, 4, 2]
    let mut value_45 = [E::zero(); 32];
    for index_1 in 0..4 {
        for index_2 in 0..4 {
            for index_3 in 0..2 {
                value_45[index_1 * 8 + index_2 * 2 + index_3] = leaf_44[0] + value_42[index_1 * 4 + index_2 + index_3 * 16];
            }
        }
    }

    //   46  Reshape        45  shape=[16, 2]  [16, 2]
    //   47  Leaf                              [16, 2]
    let leaf_47 = &sources[117..118];

    //   48  Add            47, 46             [16, 2]
    let mut value_48 = [E::zero(); 32];
    for index in 0..32 {
        value_48[index] = leaf_47[0] + value_45[index];
    }

    //   49  Leaf                              [16, 2]
    let leaf_49 = &sources[118..119];

    //   50  Add            49, 48             [16, 2]
    let mut value_50 = [E::zero(); 32];
    for index in 0..32 {
        value_50[index] = leaf_49[0] + value_48[index];
    }

    //   51  Leaf                              [16, 2]
    let leaf_51 = &sources[119..120];

    //   52  Add            51, 48             [16, 2]
    //   53  SumAlong       52  axis=0         [2]
    let mut value_53 = [E::zero(); 2];
    for index_1 in 0..2 {
        let mut total = (leaf_51[0] + value_48[index_1]).promote();
        for index_0 in 1..16 {
            total = total + (leaf_51[0] + value_48[index_0 * 2 + index_1]).promote();
        }
        value_53[index_1] = E::demote(total);
    }

    //   54  Leaf                              [2]
    let leaf_54 = &sources[120..121];

    //   55  Add            54, 53             [2]
    let mut value_55 = [E::zero(); 2];
    for index in 0..2 {
        value_55[index] = leaf_54[0] + value_53[index];
    }

    //   56  Permute        26  order=[1, 0]   [2, 27]
    //   57  MatMul         50, 56             [16, 27]
    let value_57 = &mut slot_2;
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            &value_50, [2, 1],
            &value_26, [1, 2],
            16, 2, 27,
        ),
        value_57,
    );

    //   58  Permute        24  order=[1, 0]   [27, 16]
    //   59  MatMul         58, 50             [27, 2]
    let mut value_59 = [E::zero(); 54];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_24, [1, 27],
            &value_50, [2, 1],
            27, 16, 2,
        ),
        &mut value_59,
    );

    //   60  Leaf                              [16, 27]
    let leaf_60 = &sources[121..122];

    //   61  Add            60, 57             [16, 27]
    let value_61 = &mut slot_1;
    for index in 0..432 {
        value_61[index] = leaf_60[0] + value_57[index];
    }

    //   62  Leaf                              [27, 2]
    let leaf_62 = &sources[122..123];

    //   63  Add            62, 59             [27, 2]
    let mut value_63 = [E::zero(); 54];
    for index in 0..54 {
        value_63[index] = leaf_62[0] + value_59[index];
    }

    //   64  Reshape        63  shape=[3, 3, 3, 2] [3, 3, 3, 2]
    //   65  Leaf                              [3, 3, 3, 2]
    let leaf_65 = &sources[123..124];

    //   66  Add            65, 64             [3, 3, 3, 2]
    let mut value_66 = [E::zero(); 54];
    for index in 0..54 {
        value_66[index] = leaf_65[0] + value_63[index];
    }

    //   67  Permute        66  order=[3, 0, 1, 2] [2, 3, 3, 3]
    //   68  Leaf                              [2, 3, 3, 3]
    let leaf_68 = &sources[124..125];

    //   69  Add            68, 67             [2, 3, 3, 3]
    let mut value_69 = [E::zero(); 54];
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            for index_2 in 0..3 {
                for index_3 in 0..3 {
                    value_69[index_0 * 27 + index_1 * 9 + index_2 * 3 + index_3] = leaf_68[0] + value_66[index_0 + index_1 * 18 + index_2 * 6 + index_3 * 2];
                }
            }
        }
    }

    //   70  Reshape        61  shape=[1, 4, 4, 3, 3, 3] [1, 4, 4, 3, 3, 3]
    //   71  Leaf                              [1, 4, 4, 3, 3, 3]
    let leaf_71 = &sources[125..126];

    //   72  Add            71, 70             [1, 4, 4, 3, 3, 3]
    let value_72 = &mut slot_2;
    for index in 0..432 {
        value_72[index] = leaf_71[0] + value_61[index];
    }

    //   73  Permute        72  order=[0, 3, 1, 4, 2, 5] [1, 3, 4, 3, 4, 3]
    //   74  Leaf                              [1, 3, 4, 3, 4, 3]
    let leaf_74 = &sources[126..127];

    //   75  Add            74, 73             [1, 3, 4, 3, 4, 3]
    //   76  Fold           75  axis=4 size=3 step=2 dilation=1 extent=9 [1, 3, 4, 3, 9]
    let value_76 = slot_1.first_chunk_mut::<324>().expect("the slot holds the value");
    for index_1 in 0..3 {
        for index_2 in 0..4 {
            for index_3 in 0..3 {
                for index_4 in 0..9 {
                    let mut total = E::zero().promote();
                    for index_5 in 0..3 {
                        let reach = index_5;
                        if reach > index_4 {
                            break;
                        }
                        let rest = index_4 - reach;
                        if rest % 2 != 0 {
                            continue;
                        }
                        let window = rest / 2;
                        if window >= 4 {
                            continue;
                        }
                        total = total + (leaf_74[0] + value_72[index_1 * 9 + index_2 * 108 + index_3 * 3 + window * 27 + index_5]).promote();
                    }
                    value_76[index_1 * 108 + index_2 * 27 + index_3 * 9 + index_4] = E::demote(total);
                }
            }
        }
    }

    //   77  Leaf                              [1, 3, 4, 3, 9]
    let leaf_77 = &sources[127..128];

    //   78  Add            77, 76             [1, 3, 4, 3, 9]
    //   79  Fold           78  axis=2 size=3 step=2 dilation=1 extent=9 [1, 3, 9, 9]
    let value_79 = slot_2.first_chunk_mut::<243>().expect("the slot holds the value");
    for index_1 in 0..3 {
        for index_2 in 0..9 {
            for index_4 in 0..9 {
                let mut total = E::zero().promote();
                for index_3 in 0..3 {
                    let reach = index_3;
                    if reach > index_2 {
                        break;
                    }
                    let rest = index_2 - reach;
                    if rest % 2 != 0 {
                        continue;
                    }
                    let window = rest / 2;
                    if window >= 4 {
                        continue;
                    }
                    total = total + (leaf_77[0] + value_76[index_1 * 108 + window * 27 + index_3 * 9 + index_4]).promote();
                }
                value_79[index_1 * 81 + index_2 * 9 + index_4] = E::demote(total);
            }
        }
    }

    //   80  Leaf                              [1, 3, 9, 9]
    let leaf_80 = &sources[128..129];

    //   81  Add            80, 79             [1, 3, 9, 9]
    let value_81 = slot_1.first_chunk_mut::<243>().expect("the slot holds the value");
    for index in 0..243 {
        value_81[index] = leaf_80[0] + value_79[index];
    }

    //   82  Narrow         81  axis=3 start=1 len=7 [1, 3, 9, 7]
    //   83  Leaf                              [1, 3, 9, 7]
    let leaf_83 = &sources[129..130];

    //   84  Add            83, 82             [1, 3, 9, 7]
    let value_84 = slot_2.first_chunk_mut::<189>().expect("the slot holds the value");
    for index_1 in 0..3 {
        for index_2 in 0..9 {
            for index_3 in 0..7 {
                value_84[index_1 * 63 + index_2 * 7 + index_3] = leaf_83[0] + value_81[1 + index_1 * 81 + index_2 * 9 + index_3];
            }
        }
    }

    //   85  Narrow         84  axis=2 start=1 len=7 [1, 3, 7, 7]
    //   86  Leaf                              [1, 3, 7, 7]
    let leaf_86 = &sources[130..131];

    //   87  Add            86, 85             [1, 3, 7, 7]
    //   88  Leaf                              [1, 3, 7, 7]
    let leaf_88 = &sources[131..132];

    //   89  Mul            18, 18             [1, 3, 7, 7]
    //   90  Sub            88, 89             [1, 3, 7, 7]
    //   91  Mul            87, 90             [1, 3, 7, 7]
    //   92  Leaf                              [1, 3, 7, 7]
    let leaf_92 = &sources[132..133];

    //   93  Add            92, 91             [1, 3, 7, 7]
    let value_93 = slot_1.first_chunk_mut::<147>().expect("the slot holds the value");
    for index_1 in 0..3 {
        for index_2 in 0..7 {
            for index_3 in 0..7 {
                value_93[index_1 * 49 + index_2 * 7 + index_3] = leaf_92[0] + ((leaf_86[0] + value_84[7 + index_1 * 63 + index_2 * 7 + index_3]) * (leaf_88[0] - (value_18[index_1 * 49 + index_2 * 7 + index_3] * value_18[index_1 * 49 + index_2 * 7 + index_3])));
            }
        }
    }

    //   94  Permute        93  order=[0, 2, 3, 1] [1, 7, 7, 3]
    //   95  Leaf                              [1, 7, 7, 3]
    let leaf_95 = &sources[133..134];

    //   96  Add            95, 94             [1, 7, 7, 3]
    let value_96 = slot_2.first_chunk_mut::<147>().expect("the slot holds the value");
    for index_1 in 0..7 {
        for index_2 in 0..7 {
            for index_3 in 0..3 {
                value_96[index_1 * 21 + index_2 * 3 + index_3] = leaf_95[0] + value_93[index_1 * 7 + index_2 + index_3 * 49];
            }
        }
    }

    //   97  Reshape        96  shape=[49, 3]  [49, 3]
    //   98  Leaf                              [49, 3]
    let leaf_98 = &sources[134..135];

    //   99  Add            98, 97             [49, 3]
    let value_99 = slot_1.first_chunk_mut::<147>().expect("the slot holds the value");
    for index in 0..147 {
        value_99[index] = leaf_98[0] + value_96[index];
    }

    //  100  Leaf                              [49, 3]
    let leaf_100 = &sources[135..136];

    //  101  Add            100, 99            [49, 3]
    let value_101 = slot_2.first_chunk_mut::<147>().expect("the slot holds the value");
    for index in 0..147 {
        value_101[index] = leaf_100[0] + value_99[index];
    }

    //  102  Leaf                              [49, 3]
    let leaf_102 = &sources[136..137];

    //  103  Add            102, 99            [49, 3]
    //  104  SumAlong       103  axis=0        [3]
    let mut value_104 = [E::zero(); 3];
    for index_1 in 0..3 {
        let mut total = (leaf_102[0] + value_99[index_1]).promote();
        for index_0 in 1..49 {
            total = total + (leaf_102[0] + value_99[index_0 * 3 + index_1]).promote();
        }
        value_104[index_1] = E::demote(total);
    }

    //  105  Leaf                              [3]
    let leaf_105 = &sources[137..138];

    //  106  Add            105, 104           [3]
    let mut value_106 = [E::zero(); 3];
    for index in 0..3 {
        value_106[index] = leaf_105[0] + value_104[index];
    }

    //  109  Permute        10  order=[1, 0]   [18, 49]
    //  110  MatMul         109, 101           [18, 3]
    let mut value_110 = [E::zero(); 54];
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_10, [1, 18],
            value_101, [3, 1],
            18, 49, 3,
        ),
        &mut value_110,
    );

    //  113  Leaf                              [18, 3]
    let leaf_113 = &sources[138..139];

    //  114  Add            113, 110           [18, 3]
    let mut value_114 = [E::zero(); 54];
    for index in 0..54 {
        value_114[index] = leaf_113[0] + value_110[index];
    }

    //  115  Reshape        114  shape=[2, 3, 3, 3] [2, 3, 3, 3]
    //  116  Leaf                              [2, 3, 3, 3]
    let leaf_116 = &sources[139..140];

    //  117  Add            116, 115           [2, 3, 3, 3]
    let mut value_117 = [E::zero(); 54];
    for index in 0..54 {
        value_117[index] = leaf_116[0] + value_114[index];
    }

    //  118  Permute        117  order=[3, 0, 1, 2] [3, 2, 3, 3]
    //  119  Leaf                              [3, 2, 3, 3]
    let leaf_119 = &sources[140..141];

    //  120  Add            119, 118           [3, 2, 3, 3]
    let mut value_120 = [E::zero(); 54];
    for index_0 in 0..3 {
        for index_1 in 0..2 {
            for index_2 in 0..3 {
                for index_3 in 0..3 {
                    value_120[index_0 * 18 + index_1 * 9 + index_2 * 3 + index_3] = leaf_119[0] + value_117[index_0 + index_1 * 27 + index_2 * 9 + index_3 * 3];
                }
            }
        }
    }

    //  139  Unfold         0  axis=3 size=3 step=2 dilation=1 [1, 2, 7, 3, 3]
    //  140  Mul            139, 139           [1, 2, 7, 3, 3]
    //  141  Fold           140  axis=3 size=3 step=2 dilation=1 extent=7 [1, 2, 7, 7]
    let mut value_141 = [E::zero(); 98];
    for index_1 in 0..2 {
        for index_2 in 0..7 {
            for index_3 in 0..7 {
                let mut total = E::zero().promote();
                for index_4 in 0..3 {
                    let reach = index_4;
                    if reach > index_3 {
                        break;
                    }
                    let rest = index_3 - reach;
                    if rest % 2 != 0 {
                        continue;
                    }
                    let window = rest / 2;
                    if window >= 3 {
                        continue;
                    }
                    total = total + (input_0[index_1 * 49 + index_2 * 7 + window * 2 + index_4] * input_0[index_1 * 49 + index_2 * 7 + window * 2 + index_4]).promote();
                }
                value_141[index_1 * 49 + index_2 * 7 + index_3] = E::demote(total);
            }
        }
    }

    //  142  Unfold         0  axis=2 size=2 step=1 dilation=3 [1, 2, 4, 2, 7]
    //  143  Fold           142  axis=2 size=2 step=1 dilation=3 extent=7 [1, 2, 7, 7]
    let mut value_143 = [E::zero(); 98];
    for index_1 in 0..2 {
        for index_2 in 0..7 {
            for index_4 in 0..7 {
                let mut total = E::zero().promote();
                for index_3 in 0..2 {
                    let reach = index_3 * 3;
                    if reach > index_2 {
                        break;
                    }
                    let rest = index_2 - reach;
                    let window = rest;
                    if window >= 4 {
                        continue;
                    }
                    total = total + input_0[index_1 * 49 + window * 7 + index_3 * 21 + index_4].promote();
                }
                value_143[index_1 * 49 + index_2 * 7 + index_4] = E::demote(total);
            }
        }
    }

    //  144  Unfold         0  axis=3 size=7 step=1 dilation=1 [1, 2, 7, 1, 7]
    //  145  Fold           144  axis=3 size=7 step=1 dilation=1 extent=7 [1, 2, 7, 7]
    let mut value_145 = [E::zero(); 98];
    for index_1 in 0..2 {
        for index_2 in 0..7 {
            for index_3 in 0..7 {
                let mut total = E::zero().promote();
                for index_4 in 0..7 {
                    let reach = index_4;
                    if reach > index_3 {
                        break;
                    }
                    let rest = index_3 - reach;
                    let window = rest;
                    if window >= 1 {
                        continue;
                    }
                    total = total + input_0[index_1 * 49 + index_2 * 7 + index_4].promote();
                }
                value_145[index_1 * 49 + index_2 * 7 + index_3] = E::demote(total);
            }
        }
    }

    (value_33, value_141, value_143, value_145, value_120, value_106, value_69, value_55)
}
