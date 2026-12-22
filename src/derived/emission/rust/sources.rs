use static_assertions::assert_impl_all;

use crate::op::Op;
use crate::{Element, Fingerprint, Parameters, Plan};

// Entry-time thread-safety contract; the anchor rationale is documented
// in `network.rs`.
assert_impl_all!(Sources<f64>: Send, Sync);

/// A plan's bound sources, packed: every parameter and leaf the
/// schedule reads, as one contiguous block of elements in schedule
/// order, stamped with the plan's [`Fingerprint`].
///
/// A plan holds no weights. [`Plan::forward`] takes the caller's
/// [`Parameters`] per call and reads tensors of any storage through
/// them; a function written by [`Plan::emit_rust`] reads plain slices
/// instead, so it takes the same state in this form. Packing is the
/// step that checks the parameters and allocates; a run reads the
/// block as it stands.
///
/// The block is a snapshot. The parameters stay the caller's, and
/// after a step that changes them the plan packs again; the previous
/// block keeps answering with the values it was packed from, so a
/// serving thread can hold one block while another is prepared.
///
/// # Layout
/// Sources appear in the order the schedule names them. A parameter
/// contributes every element of its shape in row-major order,
/// whatever storage its payload had. A leaf stored as a constant
/// contributes its one value, and any other leaf every element. An
/// input contributes nothing: inputs are arguments of a run.
///
/// A leaf that a lookup reads as a selection contributes its row
/// indices to a second block, of indices rather than elements, and
/// contributes elements only if something else computes with it: a
/// selection is never spread into its one-hot matrix on a lookup's
/// account.
///
/// The layout is a function of the plan's structure alone, which is
/// what lets a fingerprint stand for it.
#[derive(Debug, Clone)]
pub struct Sources<E> {
    fingerprint: Fingerprint,
    elements: Box<[E]>,
    indices: Box<[usize]>,
}

impl<E> Sources<E> {
    /// Returns the packed elements, for the function emitted from the
    /// plan with this `fingerprint`.
    ///
    /// It is the kinship check of emitted code, the twin of the
    /// origin check every [`Parameters::of`] makes: a block answers
    /// only the function whose layout it was packed in.
    ///
    /// # Panics
    /// Panics if these sources were packed from a plan with a
    /// different fingerprint: the function was emitted from another
    /// plan, or the model has changed since and the function has to
    /// be emitted again.
    pub fn of(&self, fingerprint: Fingerprint) -> &[E] {
        self.assert_packed_for(fingerprint);
        &self.elements
    }

    /// Returns the packed row indices of the leaves the plan reads as
    /// selections, for the function emitted from the plan with this
    /// `fingerprint`: the index twin of [`Sources::of`].
    ///
    /// # Panics
    /// Panics as [`Sources::of`] panics.
    pub fn indices(&self, fingerprint: Fingerprint) -> &[usize] {
        self.assert_packed_for(fingerprint);
        &self.indices
    }

    /// Returns the fingerprint of the plan these sources were packed
    /// from.
    pub fn fingerprint(&self) -> Fingerprint {
        self.fingerprint
    }

    /// Panics unless these sources were packed from a plan with
    /// `fingerprint`.
    fn assert_packed_for(&self, fingerprint: Fingerprint) {
        assert!(
            self.fingerprint == fingerprint,
            "these sources were packed from the plan {}, and the function reading them \
             was emitted from the plan {fingerprint}; emit it again from the current plan",
            self.fingerprint,
        );
    }
}

/// Where one bound source sits in a packed block.
pub(super) struct Span {
    /// The plan index of the source's node.
    pub(super) node: usize,
    /// The block index of the source's first entry.
    pub(super) start: usize,
    /// How many entries the source contributes. In the element block
    /// that is its shape's volume, or one for a leaf stored as a
    /// constant; in the index block, the selection's row count.
    pub(super) len: usize,
}

/// Returns the end of the last span: the length of the block the
/// spans lay out.
fn extent(spans: &[Span]) -> usize {
    spans.last().map_or(0, |span| span.start + span.len)
}

impl<E: Element> Plan<E> {
    /// Packs the plan's bound sources — the scheduled parameters, read
    /// from `parameters`, and the scheduled leaves, read from the
    /// plan's own frozen spec — into one block.
    ///
    /// It is the state half of a function written by
    /// [`Plan::emit_rust`]: pack once, then call the function with
    /// the block and that run's inputs as often as needed.
    ///
    /// # Panics
    /// Panics if `parameters` belongs to a different network or does
    /// not cover the plan's parameter slots, or if a leaf the plan
    /// reads as a selection was not built with
    /// [`Tensor::selection`](crate::Tensor::selection) — the payload
    /// a run of the plan would refuse as well.
    pub fn sources(&self, parameters: &Parameters<E>) -> Sources<E> {
        self.assert_covered(parameters);
        let spans = self.source_spans();
        let mut elements = Vec::with_capacity(extent(&spans));
        for span in &spans {
            let op = self.ops().get(span.node).expect("plan columns are fixed");
            let payload = match op {
                Op::Parameter(parameter) => &parameters.payloads()[parameter.0.index()],
                Op::Leaf(leaf) => &leaf.0,
                _ => unreachable!("a span names a parameter or a leaf"),
            };
            match payload.as_constant() {
                Some(value) if span.len == 1 => elements.push(value.clone()),
                _ => elements.extend(payload.iter()),
            }
            debug_assert_eq!(elements.len(), span.start + span.len);
        }

        let selections = self.selection_spans();
        let mut indices = Vec::with_capacity(extent(&selections));
        for span in &selections {
            let Some(Op::Leaf(leaf)) = self.ops().get(span.node) else {
                unreachable!("a selection span names a leaf");
            };
            indices.extend_from_slice(leaf.0.selection_indices());
            debug_assert_eq!(indices.len(), span.start + span.len);
        }

        Sources {
            fingerprint: self.fingerprint(),
            elements: elements.into_boxed_slice(),
            indices: indices.into_boxed_slice(),
        }
    }

    /// Returns where each bound source sits in the packed element
    /// block, in schedule order: the layout the packer writes and the
    /// emitter reads.
    ///
    /// A parameter is always packed. A leaf is packed when something
    /// computes with its elements, and left out when lookups alone
    /// read it.
    pub(super) fn source_spans(&self) -> Vec<Span> {
        let readings = self.readings();
        let mut spans = Vec::new();
        let mut start = 0;
        for (index, &wanted) in self.wanted().iter().enumerate() {
            if !wanted {
                continue;
            }
            let volume = self.shapes()[index].volume();
            let len = match self.ops().get(index).expect("plan columns are fixed") {
                Op::Parameter(_) => volume,
                Op::Leaf(_) if !readings.elements(index) => continue,
                Op::Leaf(leaf) if leaf.0.as_constant().is_some() => 1,
                Op::Leaf(_) => volume,
                _ => continue,
            };
            spans.push(Span {
                node: index,
                start,
                len,
            });
            start += len;
        }
        spans
    }

    /// Returns where each leaf the plan reads as a selection sits in
    /// the packed index block, in schedule order: one entry per row
    /// of the selection.
    pub(super) fn selection_spans(&self) -> Vec<Span> {
        let readings = self.readings();
        let mut spans = Vec::new();
        let mut start = 0;
        for (index, &wanted) in self.wanted().iter().enumerate() {
            let leaf = matches!(self.ops().get(index), Some(Op::Leaf(_)));
            if !wanted || !leaf || !readings.indices(index) {
                continue;
            }
            let len = self.shapes()[index].axes()[0];
            spans.push(Span {
                node: index,
                start,
                len,
            });
            start += len;
        }
        spans
    }
}

#[cfg(test)]
#[path = "tests/sources_tests.rs"]
mod tests;
