//! The list of every case, shared by the targets that sweep them all.

use crate::cases::{self, Case, Literal};

/// Every case, by the name of its emitted function and file.
pub fn catalog<E: Literal>() -> Vec<(&'static str, Case<E>)> {
    vec![
        ("mlp_relu", cases::mlp_relu()),
        ("mlp_tanh_batch", cases::mlp_tanh_batch()),
        ("elementwise", cases::elementwise()),
        ("views", cases::views()),
        ("inputs_only", cases::inputs_only()),
        ("scalars", cases::scalars()),
        ("wide", cases::wide()),
        ("training", cases::training()),
        ("reductions", cases::reductions()),
        ("convolution", cases::convolution()),
        ("convolution_strided", cases::convolution_strided()),
        ("batched", cases::batched()),
        ("heads", cases::heads()),
        ("embedding", cases::embedding()),
        ("lookups", cases::lookups()),
        ("folds", cases::folds()),
        ("degenerate", cases::degenerate()),
        ("degenerate_lookups", cases::degenerate_lookups()),
        ("named", cases::named()),
        ("reordered", cases::reordered()),
        ("sliced", cases::sliced()),
        ("slot_pad", cases::slot_pad()),
        ("slot_gather", cases::slot_gather()),
        ("slot_fold", cases::slot_fold()),
        ("slot_scatter", cases::slot_scatter()),
        ("slot_skip", cases::slot_skip()),
        ("slot_deferred", cases::slot_deferred()),
        ("slot_view", cases::slot_view()),
        ("slot_sum", cases::slot_sum()),
        ("deep", cases::deep()),
    ]
}
