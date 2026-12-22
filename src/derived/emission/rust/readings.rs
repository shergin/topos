use crate::{Element, Opcode, Plan};

/// How the schedule reads each node: for its elements, for the row
/// indices of a selection, or both.
///
/// A selection is a one-hot `[count, vocab]` matrix that the engine
/// stores as `count` row indices, and a lookup reads exactly those
/// indices: the second operand of a `Gather` or a `Scatter` is data,
/// never arithmetic. Emitted code keeps the two readings apart, so a
/// node read only as a selection never becomes a dense matrix at all.
/// The split is a fact about the operand links, which is why a plan's
/// structural fingerprint already stands for it.
pub(super) struct Readings {
    /// Per plan index, whether some consumer computes with the node's
    /// elements, or the caller declared the node a result.
    elements: Vec<bool>,
    /// Per plan index, whether some lookup reads the node as a
    /// selection.
    indices: Vec<bool>,
}

impl Readings {
    /// Returns whether the node at `index` is read for its elements.
    pub(super) fn elements(&self, index: usize) -> bool {
        self.elements[index]
    }

    /// Returns whether the node at `index` is read as a selection.
    pub(super) fn indices(&self, index: usize) -> bool {
        self.indices[index]
    }
}

impl<E: Element> Plan<E> {
    /// Returns how the schedule reads each of its nodes.
    pub(super) fn readings(&self) -> Readings {
        let mut elements = vec![false; self.len()];
        let mut indices = vec![false; self.len()];
        for node in self.nodes() {
            let lookup = matches!(node.opcode(), Opcode::Gather | Opcode::Scatter);
            for (position, operand) in node.operands().iter().enumerate() {
                let index = operand.id.index();
                if lookup && position == 1 {
                    indices[index] = true;
                } else {
                    elements[index] = true;
                }
            }
        }
        for symbol in self.results() {
            elements[symbol.id.index()] = true;
        }
        Readings { elements, indices }
    }
}

#[cfg(test)]
#[path = "tests/readings_tests.rs"]
mod tests;
