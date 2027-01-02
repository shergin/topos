/// Computes the plan `9fddcfdc06feab2b` under `Numerics::Exact`, as written by `Plan::emit_rust`.
///
/// Emit it again instead of editing it.
///
/// A call keeps 4804 elements in arrays on its stack, 4164 of them in 3 slots that values share in turn.
///
/// # Parameters
/// - `sources`: the plan's packed parameters and leaves, from `Plan::sources`.
/// - `input_0`: node 0, shaped `[2, 3, 8, 8]`.
///
/// # Returns
/// In row-major order, the values of:
/// - node 29, shaped `[2, 4, 4, 4]`
/// - node 17, shaped `[2, 4, 8, 8]`
#[rustfmt::skip]
#[allow(clippy::all)]
pub fn convolution<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    input_0: &[E; 384],
) -> ([E; 128], [E; 512]) {
    let sources = sources.of(topos::Fingerprint::new(0x9fdd_cfdc_06fe_ab2b));
    let mut slot_0 = [E::zero(); 3456];
    let mut slot_1 = [E::zero(); 600];
    let mut slot_2 = [E::zero(); 108];

    //    0  Input                             [2, 3, 8, 8]
    //    1  Parameter                         [4, 3, 3, 3]
    let parameter_1 = &sources[0..108];

    //    2  Parameter                         [4]
    let parameter_2 = &sources[108..112];

    //    3  Pad            0  axis=2 start=1 full_extent=10 [2, 3, 10, 8]
    let value_3 = slot_0.first_chunk_mut::<480>().expect("the slot holds the value");
    value_3.fill(E::zero());
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            for index_2 in 0..8 {
                for index_3 in 0..8 {
                    value_3[8 + index_0 * 240 + index_1 * 80 + index_2 * 8 + index_3] = input_0[index_0 * 192 + index_1 * 64 + index_2 * 8 + index_3];
                }
            }
        }
    }

    //    4  Pad            3  axis=3 start=1 full_extent=10 [2, 3, 10, 10]
    let value_4 = &mut slot_1;
    value_4.fill(E::zero());
    for index_0 in 0..2 {
        for index_1 in 0..3 {
            for index_2 in 0..10 {
                for index_3 in 0..8 {
                    value_4[1 + index_0 * 300 + index_1 * 100 + index_2 * 10 + index_3] = value_3[index_0 * 240 + index_1 * 80 + index_2 * 8 + index_3];
                }
            }
        }
    }

    //    5  Unfold         4  axis=2 size=3 step=1 dilation=1 [2, 3, 8, 3, 10]
    //    6  Unfold         5  axis=4 size=3 step=1 dilation=1 [2, 3, 8, 3, 8, 3]
    //    7  Permute        6  order=[0, 2, 4, 1, 3, 5] [2, 8, 8, 3, 3, 3]
    //    8  Reshape        7  shape=[128, 27] [128, 27]
    let value_8 = &mut slot_0;
    for index_0 in 0..2 {
        for index_1 in 0..8 {
            for index_2 in 0..8 {
                for index_3 in 0..3 {
                    for index_4 in 0..3 {
                        for index_5 in 0..3 {
                            value_8[index_0 * 1728 + index_1 * 216 + index_2 * 27 + index_3 * 9 + index_4 * 3 + index_5] = value_4[index_0 * 300 + index_1 * 10 + index_2 + index_3 * 100 + index_4 * 10 + index_5];
                        }
                    }
                }
            }
        }
    }

    //    9  Permute        1  order=[1, 2, 3, 0] [3, 3, 3, 4]
    //   10  Reshape        9  shape=[27, 4]   [27, 4]
    let value_10 = &mut slot_2;
    for index_0 in 0..3 {
        for index_1 in 0..3 {
            for index_2 in 0..3 {
                for index_3 in 0..4 {
                    value_10[index_0 * 36 + index_1 * 12 + index_2 * 4 + index_3] = parameter_1[index_0 * 9 + index_1 * 3 + index_2 + index_3 * 27];
                }
            }
        }
    }

    //   11  MatMul         8, 10              [128, 4]
    let value_11 = slot_1.first_chunk_mut::<512>().expect("the slot holds the value");
    topos::reference::multiply_into(
        &topos::GemmTask::new(
            value_8, [27, 1],
            value_10, [4, 1],
            128, 27, 4,
        ),
        value_11,
    );

    //   12  BroadcastAlong 2  axis=0 extent=128 [128, 4]
    //   13  Add            11, 12             [128, 4]
    let value_13 = slot_0.first_chunk_mut::<512>().expect("the slot holds the value");
    for index_0 in 0..128 {
        for index_1 in 0..4 {
            value_13[index_0 * 4 + index_1] = value_11[index_0 * 4 + index_1] + parameter_2[index_1];
        }
    }

    //   14  Reshape        13  shape=[2, 8, 8, 4] [2, 8, 8, 4]
    //   15  Permute        14  order=[0, 3, 1, 2] [2, 4, 8, 8]
    //   16  Leaf                              [2, 4, 8, 8]
    let leaf_16 = &sources[112..113];

    //   17  Maximum        15, 16             [2, 4, 8, 8]
    let mut value_17 = [E::zero(); 512];
    for index_0 in 0..2 {
        for index_1 in 0..4 {
            for index_2 in 0..8 {
                for index_3 in 0..8 {
                    value_17[index_0 * 256 + index_1 * 64 + index_2 * 8 + index_3] = value_13[index_0 * 256 + index_1 + index_2 * 32 + index_3 * 4].maximum(&leaf_16[0]);
                }
            }
        }
    }

    //   18  Unfold         17  axis=2 size=2 step=2 dilation=1 [2, 4, 4, 2, 8]
    //   19  Unfold         18  axis=4 size=2 step=2 dilation=1 [2, 4, 4, 2, 4, 2]
    //   20  Permute        19  order=[0, 1, 2, 4, 3, 5] [2, 4, 4, 4, 2, 2]
    //   21  Reshape        20  shape=[2, 4, 4, 4, 4] [2, 4, 4, 4, 4]
    let value_21 = slot_0.first_chunk_mut::<512>().expect("the slot holds the value");
    for index_0 in 0..2 {
        for index_1 in 0..4 {
            for index_2 in 0..4 {
                for index_3 in 0..4 {
                    for index_4 in 0..2 {
                        for index_5 in 0..2 {
                            value_21[index_0 * 256 + index_1 * 64 + index_2 * 16 + index_3 * 4 + index_4 * 2 + index_5] = value_17[index_0 * 256 + index_1 * 64 + index_2 * 16 + index_3 * 2 + index_4 * 8 + index_5];
                        }
                    }
                }
            }
        }
    }

    //   22  Narrow         21  axis=4 start=0 len=1 [2, 4, 4, 4, 1]
    //   23  Narrow         21  axis=4 start=1 len=1 [2, 4, 4, 4, 1]
    //   24  Maximum        22, 23             [2, 4, 4, 4, 1]
    //   25  Narrow         21  axis=4 start=2 len=1 [2, 4, 4, 4, 1]
    //   26  Maximum        24, 25             [2, 4, 4, 4, 1]
    //   27  Narrow         21  axis=4 start=3 len=1 [2, 4, 4, 4, 1]
    //   28  Maximum        26, 27             [2, 4, 4, 4, 1]
    let mut value_28 = [E::zero(); 128];
    for index_0 in 0..2 {
        for index_1 in 0..4 {
            for index_2 in 0..4 {
                for index_3 in 0..4 {
                    value_28[index_0 * 64 + index_1 * 16 + index_2 * 4 + index_3] = value_21[index_0 * 256 + index_1 * 64 + index_2 * 16 + index_3 * 4].maximum(&value_21[1 + index_0 * 256 + index_1 * 64 + index_2 * 16 + index_3 * 4]).maximum(&value_21[2 + index_0 * 256 + index_1 * 64 + index_2 * 16 + index_3 * 4]).maximum(&value_21[3 + index_0 * 256 + index_1 * 64 + index_2 * 16 + index_3 * 4]);
                }
            }
        }
    }

    //   29  Reshape        28  shape=[2, 4, 4, 4] [2, 4, 4, 4]

    (value_28, value_17)
}
