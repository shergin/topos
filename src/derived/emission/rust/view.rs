use std::fmt::Write;

use crate::Shape;
use crate::payload::Layout;

/// How an emitted loop names the element it is computing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Walk {
    /// The first logical element, with no loop at all: the seed of a
    /// reduction over everything.
    First,
    /// One `index` over the logical positions, for values every
    /// operand of which reads in buffer order or reads one element.
    Flat,
    /// One `index_<axis>` per axis of extent above one, for values
    /// with an operand that reads through its strides.
    Nested,
    /// The nested position with one axis held at its first element:
    /// the seed of a reduction along that axis.
    Seed(usize),
    /// The nested position with one axis indexed by a named local of
    /// the emitted code instead of its loop: the row a lookup
    /// selected, the window a fold reads from.
    Through(usize, &'static str),
}

/// A strided view over a named buffer of emitted code: the emit-time
/// twin of a dense tensor.
///
/// The interpreter moves no element for a transpose, a narrow, or a
/// broadcast; it rewrites a [`Layout`] over a shared buffer. The
/// emitter runs the same layout algebra while it writes, so those
/// operations cost emitted code nothing at all: they change which
/// index expression a later loop spells. A constant is the limiting
/// case, a view whose every stride is zero over a buffer of one
/// element.
#[derive(Debug, Clone)]
pub(super) struct View {
    /// The name of the buffer in emitted code.
    buffer: String,
    holder: Holder,
    layout: Layout,
}

/// What the name of a view's buffer is bound to in emitted code,
/// which decides how the name is spelled where a slice is wanted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Holder {
    /// A reference to a slice: an argument, or a span of the packed
    /// sources.
    Slice,
    /// An array of this many elements, held by value: a result, or a
    /// value too small to share a slot.
    Array(usize),
    /// A reference to an array in a slot: the tenant of this number.
    Tenant(usize),
}

impl View {
    /// Creates a view over a buffer that emitted code holds by
    /// reference: an argument, or a span of the packed sources.
    pub(super) fn borrowed(buffer: String, layout: Layout) -> Self {
        Self {
            buffer,
            holder: Holder::Slice,
            layout,
        }
    }

    /// Creates the contiguous view of `shape` over an array emitted
    /// code holds by value: a result, or a value too small to share a
    /// slot.
    pub(super) fn owned(buffer: String, shape: Shape) -> Self {
        Self {
            buffer,
            holder: Holder::Array(shape.volume()),
            layout: Layout::contiguous(shape),
        }
    }

    /// Creates the contiguous view of `shape` over the array of the
    /// tenant numbered `tenant`, which emitted code holds by
    /// reference into its slot.
    pub(super) fn slotted(buffer: String, tenant: usize, shape: Shape) -> Self {
        Self {
            buffer,
            holder: Holder::Tenant(tenant),
            layout: Layout::contiguous(shape),
        }
    }

    /// Returns the number of the tenant whose array this view reads,
    /// or `None` when the buffer is not in a slot.
    pub(super) fn tenant(&self) -> Option<usize> {
        match self.holder {
            Holder::Tenant(tenant) => Some(tenant),
            Holder::Slice | Holder::Array(_) => None,
        }
    }

    /// Returns the layout this view reads its buffer through.
    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Returns a view of the same buffer through another layout.
    pub(super) fn relaid(&self, layout: Layout) -> Self {
        Self {
            buffer: self.buffer.clone(),
            holder: self.holder,
            layout,
        }
    }

    /// Returns whether the element at logical position `p` is the
    /// buffer element `offset + p`.
    fn is_flat(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Returns whether every logical position reads one buffer
    /// element: no axis of extent above one advances the buffer.
    fn is_uniform(&self) -> bool {
        let axes = self.layout.shape().axes();
        axes.iter()
            .zip(self.layout.strides())
            .all(|(&extent, &stride)| extent == 1 || stride == 0)
    }

    /// Returns whether a step along `axis` moves to another buffer
    /// element: the axis has more than one position and a stride.
    pub(super) fn advances(&self, axis: usize) -> bool {
        self.layout.shape().axes()[axis] > 1 && self.layout.strides()[axis] != 0
    }

    /// Returns whether a [`Walk::Flat`] loop can read this view.
    pub(super) fn walks_flat(&self) -> bool {
        self.is_flat() || self.is_uniform()
    }

    /// Returns the name of the array this view covers exactly, or
    /// `None` when the name is a reference or the view reads the
    /// array through anything but its own row-major order: the test
    /// for a value that can be returned as it stands.
    pub(super) fn whole(&self) -> Option<&str> {
        let exact = self.holder == Holder::Array(self.layout.volume())
            && self.layout.offset() == 0
            && self.is_flat();
        exact.then_some(self.buffer.as_str())
    }

    /// Renders the element the loop of `walk` is positioned at.
    ///
    /// # Panics
    /// Panics if `walk` is flat and this view does not walk flat; the
    /// emitter chooses the walk from the views it will render.
    pub(super) fn element(&self, walk: Walk) -> String {
        format!("{}[{}]", self.buffer, self.position(walk))
    }

    /// Renders the buffer index of the element the loop of `walk` is
    /// positioned at.
    ///
    /// # Panics
    /// Panics as [`element`](Self::element) panics.
    pub(super) fn position(&self, walk: Walk) -> String {
        let offset = self.layout.offset();
        let mut terms: Vec<String> = Vec::new();
        if offset > 0 {
            terms.push(offset.to_string());
        }
        if self.is_uniform() || walk == Walk::First {
            // One element, whatever the loop's position.
        } else if walk == Walk::Flat {
            assert!(self.is_flat(), "a flat walk reads contiguous views");
            terms.push("index".to_string());
        } else {
            let axes = self.layout.shape().axes();
            for (axis, (&extent, &stride)) in axes.iter().zip(self.layout.strides()).enumerate() {
                if walk == Walk::Seed(axis) {
                    continue;
                }
                let index = match walk {
                    Walk::Through(through, local) if through == axis => local.to_string(),
                    _ => format!("index_{axis}"),
                };
                match (extent, stride) {
                    (1, _) | (_, 0) => {}
                    (_, 1) => terms.push(index),
                    _ => terms.push(format!("{index} * {stride}")),
                }
            }
        }
        if terms.is_empty() {
            "0".to_string()
        } else {
            terms.join(" + ")
        }
    }

    /// Renders the buffer as a slice starting at the element the loop
    /// of `walk` is positioned at: one matrix of a batch, as a kernel
    /// operand.
    pub(super) fn slice_from(&self, walk: Walk) -> String {
        match self.position(walk).as_str() {
            "0" => self.slice(),
            position => format!("&{}[{position}..]", self.buffer),
        }
    }

    /// Renders the buffer as a slice whose first element is this
    /// view's first logical element: the operand form the slice
    /// kernels take, with the strides passed beside it.
    ///
    /// A name that is already a reference is passed as it stands:
    /// borrowing it again would hand the kernel a reference to a
    /// reference, which does not coerce to a slice.
    pub(super) fn slice(&self) -> String {
        let mut rendered = String::new();
        match (self.layout.offset(), self.holder) {
            (0, Holder::Slice | Holder::Tenant(_)) => rendered.push_str(&self.buffer),
            (0, Holder::Array(_)) => {
                write!(rendered, "&{}", self.buffer).expect("writing to a string");
            }
            (offset, _) => {
                write!(rendered, "&{}[{offset}..]", self.buffer).expect("writing to a string");
            }
        }
        rendered
    }

    /// Renders the whole buffer as the mutable slice a kernel writes
    /// its output into.
    ///
    /// # Panics
    /// Panics if the buffer is an argument or a span of the sources,
    /// which emitted code never writes.
    pub(super) fn slice_mut(&self) -> String {
        match self.holder {
            Holder::Array(_) => format!("&mut {}", self.buffer),
            Holder::Tenant(_) => self.buffer.clone(),
            Holder::Slice => panic!("emitted code writes only the arrays it declares"),
        }
    }
}

#[cfg(test)]
#[path = "tests/view_tests.rs"]
mod tests;
