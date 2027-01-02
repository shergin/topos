use std::cmp::Reverse;

/// The largest value, in elements, that keeps an array of its own in
/// an emitted function.
///
/// A slot saves a small value almost no stack and can cost it time:
/// the compiler takes a small array apart and holds it in vector
/// registers, and it does that worse for an array two values share.
/// Measured on an M1 Pro, in `f32`, over dense networks of widths 8
/// to 1024: sharing cost up to 8% on a 1.100 nightly and up to 3.5%
/// on Rust 1.88, always in a network that held no value of more than
/// 128 elements, and nothing measurable in any network that held a
/// larger one. So this is the smallest bound that leaves every
/// network that lost with the text it had before slots. It is in
/// elements because the emitted text is generic over its element.
pub(super) const OWN_LIMIT: usize = 128;

/// One value of an emitted function that lives in a slot.
///
/// A step is the emitter's own count: one per scheduled node it
/// writes, and one more for the results it copies out at the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Tenant {
    /// The number of elements the value holds.
    pub(super) volume: usize,
    /// The step that writes the value.
    pub(super) written: usize,
    /// The last step that reads the value, or the step that writes it
    /// when nothing reads it later.
    pub(super) read: usize,
}

/// The slots of one emitted function: the arrays it declares once and
/// the tenant each one holds at every step.
///
/// A slot is to an emitted function what a register is to machine
/// code, a fixed place that holds one value after another. Two
/// tenants take the same slot only when neither is live at a step of
/// the other, so the function needs the stack of the values it holds
/// at once and not of every value it computes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Slots {
    /// The number of elements of each slot, in the order the slots
    /// were opened.
    sizes: Vec<usize>,
    /// Per tenant, the slot that holds it.
    taken: Vec<usize>,
}

impl Slots {
    /// Assigns every tenant a slot.
    ///
    /// The tenants are placed largest first, and tenants of one volume
    /// in the order given. Each takes the first slot that is free from
    /// the step that writes it through the last step that reads it,
    /// and opens a new slot of its own volume when there is none. A
    /// tenant written at the step that last reads another does not
    /// take that one's slot: the statement would read and write the
    /// same array. Every slot is opened by the largest tenant it will
    /// ever hold, so a tenant always fits, and the order makes the
    /// assignment a function of the tenants alone.
    ///
    /// # Parameters
    /// - `tenants`: The tenants, in the order the function declares
    ///   them.
    pub(super) fn assign(tenants: &[Tenant]) -> Self {
        let mut order: Vec<usize> = (0..tenants.len()).collect();
        order.sort_by_key(|&tenant| Reverse(tenants[tenant].volume));

        let mut sizes: Vec<usize> = Vec::new();
        // Per slot, the lifetimes of the tenants placed in it so far.
        let mut held: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut taken = vec![0; tenants.len()];
        for tenant in order {
            let Tenant {
                volume,
                written,
                read,
            } = tenants[tenant];
            let free = held.iter().position(|lifetimes| {
                lifetimes
                    .iter()
                    .all(|&(start, end)| read < start || end < written)
            });
            let slot = free.unwrap_or_else(|| {
                sizes.push(volume);
                held.push(Vec::new());
                sizes.len() - 1
            });
            held[slot].push((written, read));
            taken[tenant] = slot;
        }
        Self { sizes, taken }
    }

    /// Returns the number of elements of each slot, by slot number.
    pub(super) fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// Returns the number of the slot that holds `tenant`.
    pub(super) fn of(&self, tenant: usize) -> usize {
        self.taken[tenant]
    }

    /// Returns the number of elements of all the slots together.
    pub(super) fn volume(&self) -> usize {
        self.sizes.iter().sum()
    }
}

#[cfg(test)]
#[path = "tests/slots_tests.rs"]
mod tests;
