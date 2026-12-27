use std::sync::Arc;

use crate::graph::{Kinship, Network, Operands, SlotStore, Structure, Symbol};
use crate::op::{Op, SlotId};
use crate::{Element, Tensor};

/// The frozen copy of a spec that an entry's given values select:
/// the columns every executor of that entry reads.
///
/// A given computed value becomes, in this copy alone, an input with
/// no operands and a slot of its own. Nothing after that needs to
/// know about givens: the ancestor closure stops at the node because
/// it has no operands, liveness treats it as a source, a fusion
/// cannot match a chain through it, and a fingerprint or an emitter
/// reads it as the argument it is. The columns are copy-on-write, so
/// the network and every other plan keep the recorded node.
///
/// A given recorded input is already spelled that way and is left
/// alone; the declaration only takes its default away.
pub(crate) struct Cut<E> {
    /// The node columns, each given computed value respelled as an
    /// input.
    pub(crate) structure: Structure<Tensor<E>>,
    /// The input defaults, with one more slot per given computed
    /// value. Those slots hold placeholders that no run reads,
    /// because [`bind_feeds`] refuses a run that leaves a given
    /// unfed.
    pub(crate) inputs: Arc<SlotStore<Tensor<E>>>,
    /// The given values in declaration order, first occurrence kept.
    pub(crate) givens: Vec<Symbol>,
    /// Whether a computed value was given, so that the columns differ
    /// from the recorded ones.
    pub(crate) interior: bool,
}

impl<E: Element> Cut<E> {
    /// Cuts a frozen copy of `network`'s spec at `given`.
    ///
    /// # Panics
    /// Panics if a given symbol does not resolve in `network`, or
    /// names a parameter or a leaf.
    pub(crate) fn new(network: &Network<E>, given: &[Symbol]) -> Self {
        let mut structure = network.structure().clone();
        let mut givens: Vec<Symbol> = Vec::with_capacity(given.len());
        let mut rows = Vec::new();
        let recorded_slots = network.inputs().len();
        for &symbol in given {
            let id = network.locate(symbol);
            if givens.contains(&symbol) {
                continue;
            }
            givens.push(symbol);
            let index = id.index();
            match network
                .structure()
                .ops
                .get(index)
                .expect("`locate` checked the bounds")
            {
                Op::Input(_) => {}
                Op::Parameter(_) => panic!(
                    "node {index} is a parameter and cannot be given: \
                     its payload already walks in with the caller's `Parameters`"
                ),
                Op::Leaf(_) => panic!(
                    "node {index} is a leaf and cannot be given: \
                     record it as an input to supply it per run"
                ),
                _ => {
                    let slot = SlotId::new(recorded_slots + rows.len());
                    let shape = structure.shapes[index].clone();
                    rows.push((id, Tensor::counted(shape, 0)));
                    structure.ops.set(index, Op::input(slot));
                    structure.operands.set(index, Operands::none());
                }
            }
        }
        let interior = !rows.is_empty();
        let inputs = if interior {
            Arc::new(network.inputs().extended(rows))
        } else {
            Arc::clone(network.inputs())
        };
        Self {
            structure,
            inputs,
            givens,
            interior,
        }
    }
}

/// Panics unless every given lies in the closure `wanted` marks.
///
/// A given that no declared result depends on is a mistake in the
/// declaration: a symbol of another expression, or a value that
/// another given already hides.
pub(crate) fn assert_reached(givens: &[Symbol], wanted: &[bool]) {
    for given in givens {
        let index = given.id.index();
        assert!(
            wanted[index],
            "the given value at node {index} reaches no declared result: \
             no root or observe depends on it, or another given hides it"
        );
    }
}

/// Returns `defaults` with `feeds` overlaid for one run: the feed
/// binding every executor shares.
///
/// `structure` is the executor's own columns, so a given computed
/// value is fed exactly as a recorded input is. A given has no
/// default: a silent zero in its place would be a wrong answer, so a
/// run that leaves one unfed is refused.
///
/// # Panics
/// Panics with `coverage` if a fed symbol lies past `kinship`'s
/// length, if a fed symbol belongs to a different network or does
/// not name an input of `structure`, if a fed payload's shape
/// differs from the recorded one, or if a given is not fed.
pub(crate) fn bind_feeds<E: Element>(
    structure: &Structure<Tensor<E>>,
    kinship: Kinship,
    coverage: &str,
    defaults: &Arc<SlotStore<Tensor<E>>>,
    givens: &[Symbol],
    feeds: impl IntoIterator<Item = (Symbol, Tensor<E>)>,
) -> Arc<SlotStore<Tensor<E>>> {
    let mut bindings = Vec::new();
    for (symbol, payload) in feeds {
        let index = kinship.locate(symbol, coverage);
        let Some(Op::Input(input)) = structure.ops.get(index) else {
            panic!(
                "only inputs can be fed; an interior value is fed once an entry declares it `given`"
            );
        };
        assert_eq!(
            payload.shape(),
            structure.shapes[index],
            "fed payload must match the input's recorded shape"
        );
        bindings.push((input.0, payload));
    }
    for given in givens {
        let index = given.id.index();
        let Some(Op::Input(input)) = structure.ops.get(index) else {
            unreachable!("a given is an input of its cut");
        };
        assert!(
            bindings.iter().any(|(slot, _)| *slot == input.0),
            "the given value at node {index} was not fed: \
             a given has no default, so every run supplies it"
        );
    }
    SlotStore::overlaid(defaults, bindings)
}

#[cfg(test)]
#[path = "tests/cut_tests.rs"]
mod tests;
