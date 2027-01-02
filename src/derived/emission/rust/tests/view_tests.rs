use crate::Shape;
use crate::payload::Layout;

use super::{Holder, View, Walk};

/// Returns a borrowed view named `a` through `layout`.
fn borrowed(layout: Layout) -> View {
    View::borrowed("a".to_string(), layout)
}

/// Returns the view of tenant 3, named `value_1`, shaped `axes`.
fn slotted<const RANK: usize>(axes: [usize; RANK]) -> View {
    View::slotted("value_1".to_string(), 3, Shape::new(axes))
}

/// Returns the row-major layout of `axes`.
fn contiguous<const RANK: usize>(axes: [usize; RANK]) -> Layout {
    Layout::contiguous(Shape::new(axes))
}

#[test]
fn a_flat_walk_reads_a_contiguous_view_at_the_index() {
    let view = borrowed(contiguous([2, 3]));
    assert_eq!(view.element(Walk::Flat), "a[index]");
}

#[test]
fn a_flat_walk_adds_the_offset_of_a_narrowed_tail() {
    let view = borrowed(contiguous([5]).narrow(0, 3, 2));
    assert_eq!(view.element(Walk::Flat), "a[3 + index]");
}

#[test]
fn a_flat_walk_reads_a_spread_element_at_zero() {
    let view = borrowed(Layout::contiguous(Shape::scalar()).broadcast(Shape::new([2, 3])));
    assert_eq!(view.element(Walk::Flat), "a[0]");
}

#[test]
fn a_flat_walk_reads_a_spread_element_at_its_offset() {
    let view = borrowed(
        contiguous([4])
            .narrow(0, 2, 1)
            .broadcast(Shape::new([2, 3])),
    );
    assert_eq!(view.element(Walk::Flat), "a[2]");
}

#[test]
#[should_panic(expected = "a flat walk reads contiguous views")]
fn a_flat_walk_refuses_a_strided_view() {
    let view = borrowed(contiguous([3, 5]).permute(&[1, 0]));
    view.element(Walk::Flat);
}

#[test]
fn a_nested_walk_spells_both_strides_of_a_permuted_view() {
    // The permuted layout of a `[3, 5]` buffer is shaped `[5, 3]` with
    // strides `[1, 5]`.
    let view = borrowed(contiguous([3, 5]).permute(&[1, 0]));
    assert_eq!(view.element(Walk::Nested), "a[index_0 + index_1 * 5]");
}

#[test]
fn a_nested_walk_spells_the_offset_before_the_strides() {
    let view = borrowed(contiguous([4, 3]).narrow(0, 1, 2));
    assert_eq!(view.element(Walk::Nested), "a[3 + index_0 * 3 + index_1]");
}

#[test]
fn a_nested_walk_skips_a_broadcast_axis() {
    let view = borrowed(contiguous([3]).broadcast_along(0, &Shape::new([2, 3])));
    assert_eq!(view.layout().strides(), &[0, 1]);
    assert_eq!(view.element(Walk::Nested), "a[index_1]");
}

#[test]
fn a_nested_walk_skips_an_axis_of_extent_one() {
    // Shaped `[5, 1, 3]` with strides `[1, 5, 5]`: the middle axis
    // never moves, whatever its stride.
    let view = borrowed(contiguous([3, 1, 5]).permute(&[2, 1, 0]));
    assert_eq!(view.layout().strides(), &[1, 5, 5]);
    assert_eq!(view.element(Walk::Nested), "a[index_0 + index_2 * 5]");
}

#[test]
fn a_nested_walk_writes_a_unit_stride_without_a_factor() {
    let view = borrowed(contiguous([2, 3]));
    assert_eq!(view.element(Walk::Nested), "a[index_0 * 3 + index_1]");
}

#[test]
fn a_nested_walk_reads_an_all_zero_stride_view_at_its_offset() {
    let spread = borrowed(Layout::contiguous(Shape::scalar()).broadcast(Shape::new([2, 3])));
    assert_eq!(spread.element(Walk::Nested), "a[0]");
    let offset = borrowed(
        contiguous([4])
            .narrow(0, 2, 1)
            .broadcast(Shape::new([2, 3])),
    );
    assert_eq!(offset.element(Walk::Nested), "a[2]");
}

#[test]
fn contiguous_and_uniform_views_walk_flat() {
    assert!(borrowed(contiguous([2, 3])).walks_flat());
    assert!(borrowed(contiguous([5]).narrow(0, 3, 2)).walks_flat());
    assert!(
        borrowed(Layout::contiguous(Shape::scalar()).broadcast(Shape::new([2, 3]))).walks_flat()
    );
}

#[test]
fn permuted_and_broadcast_views_do_not_walk_flat() {
    assert!(!borrowed(contiguous([3, 5]).permute(&[1, 0])).walks_flat());
    assert!(!borrowed(contiguous([3]).broadcast_along(0, &Shape::new([2, 3]))).walks_flat());
}

#[test]
fn a_fresh_owned_view_is_whole() {
    let view = View::owned("value_1".to_string(), Shape::new([2, 3]));
    assert_eq!(view.whole(), Some("value_1"));
}

#[test]
fn a_borrowed_view_is_never_whole() {
    assert_eq!(borrowed(contiguous([2, 3])).whole(), None);
}

#[test]
fn an_owned_view_narrowed_to_a_prefix_is_not_whole() {
    // Offset zero and contiguous, but fewer elements than the array:
    // returning the array would return too much.
    let view = View::owned("value_1".to_string(), Shape::new([2, 3]));
    let prefix = view.relaid(view.layout().narrow(0, 0, 1));
    assert_eq!(prefix.layout().offset(), 0);
    assert!(prefix.layout().is_contiguous());
    assert_eq!(prefix.whole(), None);
}

#[test]
fn an_owned_view_with_an_offset_is_not_whole() {
    let view = View::owned("value_1".to_string(), Shape::new([2, 3]));
    let tail = view.relaid(view.layout().narrow(0, 1, 1));
    assert_eq!(tail.whole(), None);
}

#[test]
fn an_owned_permuted_view_is_not_whole() {
    let view = View::owned("value_1".to_string(), Shape::new([2, 3]));
    let permuted = view.relaid(view.layout().permute(&[1, 0]));
    assert_eq!(permuted.whole(), None);
}

#[test]
fn an_owned_view_reshaped_to_the_same_volume_is_whole() {
    let view = View::owned("value_1".to_string(), Shape::new([2, 3]));
    let layout = view
        .layout()
        .reshape(Shape::new([3, 2]))
        .expect("a contiguous layout reshapes");
    assert_eq!(view.relaid(layout).whole(), Some("value_1"));
}

#[test]
fn a_borrowed_slice_is_the_name() {
    assert_eq!(borrowed(contiguous([2, 3])).slice(), "a");
}

#[test]
fn an_owned_slice_borrows_the_array() {
    let view = View::owned("value_1".to_string(), Shape::new([2, 3]));
    assert_eq!(view.slice(), "&value_1");
}

#[test]
fn a_slice_with_an_offset_starts_at_the_offset() {
    let tail = borrowed(contiguous([10]).narrow(0, 7, 3));
    assert_eq!(tail.slice(), "&a[7..]");
    let owned = View::owned("value_1".to_string(), Shape::new([10]));
    let owned_tail = owned.relaid(owned.layout().narrow(0, 7, 3));
    assert_eq!(owned_tail.slice(), "&value_1[7..]");
}

#[test]
fn relaying_keeps_the_buffer_and_the_ownership() {
    let owned = View::owned("value_1".to_string(), Shape::new([2, 3]));
    let layout = owned.layout().permute(&[1, 0]);
    let relaid = owned.relaid(layout.clone());
    assert_eq!(relaid.buffer, "value_1");
    assert_eq!(relaid.holder, Holder::Array(6));
    assert_eq!(relaid.layout(), &layout);

    let view = borrowed(contiguous([2, 3]));
    let relaid = view.relaid(layout.clone());
    assert_eq!(relaid.buffer, "a");
    assert_eq!(relaid.holder, Holder::Slice);
    assert_eq!(relaid.slice(), "a");
}

#[test]
fn the_first_walk_renders_the_offset_alone() {
    assert_eq!(borrowed(contiguous([2, 3])).element(Walk::First), "a[0]");
    let permuted_window = borrowed(contiguous([4, 3]).narrow(0, 1, 2).permute(&[1, 0]));
    assert_eq!(permuted_window.element(Walk::First), "a[3]");
}

#[test]
fn a_seed_walk_drops_only_the_named_axis() {
    // Shaped `[2, 3, 4]` with strides `[12, 4, 1]`.
    let view = borrowed(contiguous([2, 3, 4]));
    assert_eq!(view.element(Walk::Seed(0)), "a[index_1 * 4 + index_2]");
    assert_eq!(view.element(Walk::Seed(1)), "a[index_0 * 12 + index_2]");
    assert_eq!(view.element(Walk::Seed(2)), "a[index_0 * 12 + index_1 * 4]");
}

#[test]
fn a_seed_walk_keeps_the_offset() {
    // Rows 1 and 2 of a `[4, 3]` buffer start at offset 3.
    let view = borrowed(contiguous([4, 3]).narrow(0, 1, 2));
    assert_eq!(view.element(Walk::Seed(0)), "a[3 + index_1]");
    assert_eq!(view.element(Walk::Seed(1)), "a[3 + index_0 * 3]");
}

#[test]
fn a_seed_walk_over_a_single_axis_renders_the_offset() {
    assert_eq!(borrowed(contiguous([5])).element(Walk::Seed(0)), "a[0]");
    assert_eq!(
        borrowed(contiguous([5]).narrow(0, 2, 3)).element(Walk::Seed(0)),
        "a[2]"
    );
}

#[test]
fn the_position_is_the_element_without_the_buffer() {
    let view = borrowed(contiguous([4, 3]).narrow(0, 1, 2));
    for walk in [Walk::First, Walk::Flat, Walk::Nested, Walk::Seed(1)] {
        assert_eq!(view.element(walk), format!("a[{}]", view.position(walk)));
    }
    assert_eq!(view.position(Walk::Flat), "3 + index");
    assert_eq!(view.position(Walk::Nested), "3 + index_0 * 3 + index_1");
}

#[test]
fn a_slice_from_position_zero_is_the_plain_slice() {
    // The first matrix of a `[2, 3, 4]` buffer, narrowed to its first
    // element: every axis has extent one, so every walk reads `0`.
    let corner = contiguous([2, 3, 4])
        .narrow(0, 0, 1)
        .narrow(1, 0, 1)
        .narrow(2, 0, 1);
    assert_eq!(borrowed(corner.clone()).slice_from(Walk::Nested), "a");
    let owned = View::owned("value_1".to_string(), Shape::new([2, 3, 4]));
    assert_eq!(owned.relaid(corner).slice_from(Walk::Nested), "&value_1");
    assert_eq!(owned.slice_from(Walk::First), "&value_1");
    assert_eq!(borrowed(contiguous([2, 3])).slice_from(Walk::First), "a");
}

#[test]
fn a_slice_from_a_nonzero_position_starts_there() {
    // The first element of each `[3, 4]` matrix of a `[2, 3, 4]` buffer.
    let corner = contiguous([2, 3, 4]).narrow(1, 0, 1).narrow(2, 0, 1);
    assert_eq!(
        borrowed(corner.clone()).slice_from(Walk::Nested),
        "&a[index_0 * 12..]"
    );
    let owned = View::owned("value_1".to_string(), Shape::new([2, 3, 4]));
    assert_eq!(
        owned.relaid(corner).slice_from(Walk::Nested),
        "&value_1[index_0 * 12..]"
    );
    let tail = borrowed(contiguous([10]).narrow(0, 7, 3));
    assert_eq!(tail.slice_from(Walk::First), "&a[7..]");
}

#[test]
fn a_through_walk_names_the_local_for_its_axis() {
    // Shaped `[4, 3]` with strides `[3, 1]`.
    let view = borrowed(contiguous([4, 3]));
    assert_eq!(
        view.element(Walk::Through(0, "row")),
        "a[row * 3 + index_1]"
    );
    assert_eq!(
        view.element(Walk::Through(1, "row")),
        "a[index_0 * 3 + row]"
    );
}

#[test]
fn a_through_walk_keeps_the_offset_and_the_other_strides() {
    let view = borrowed(contiguous([4, 3]).narrow(1, 1, 2));
    assert_eq!(
        view.element(Walk::Through(0, "row")),
        "a[1 + row * 3 + index_1]"
    );
    let transposed = borrowed(contiguous([3, 4]).permute(&[1, 0]));
    assert_eq!(
        transposed.element(Walk::Through(0, "row")),
        "a[row + index_1 * 4]"
    );
}

#[test]
fn a_through_walk_skips_an_axis_that_does_not_move() {
    let single = borrowed(contiguous([1, 3]));
    assert_eq!(single.element(Walk::Through(0, "row")), "a[index_1]");
    let broadcast = borrowed(contiguous([3]).broadcast_along(0, &Shape::new([4, 3])));
    assert_eq!(broadcast.element(Walk::Through(0, "row")), "a[index_1]");
}

#[test]
fn an_axis_advances_only_when_it_moves_the_buffer() {
    let view = borrowed(contiguous([4, 3]));
    assert!(view.advances(0));
    assert!(view.advances(1));
    let single = borrowed(contiguous([1, 3]));
    assert!(!single.advances(0));
    assert!(single.advances(1));
    let broadcast = borrowed(contiguous([3]).broadcast_along(0, &Shape::new([4, 3])));
    assert!(!broadcast.advances(0));
    assert!(broadcast.advances(1));
}

#[test]
fn a_slotted_view_reads_its_tenant_in_row_major_order() {
    let view = slotted([2, 3]);
    assert_eq!(view.tenant(), Some(3));
    assert_eq!(view.layout(), &contiguous([2, 3]));
    assert_eq!(view.element(Walk::Flat), "value_1[index]");
}

#[test]
fn only_a_slotted_view_has_a_tenant() {
    assert_eq!(borrowed(contiguous([2, 3])).tenant(), None);
    let owned = View::owned("value_1".to_string(), Shape::new([2, 3]));
    assert_eq!(owned.tenant(), None);
}

#[test]
fn a_slotted_slice_is_the_name() {
    let view = slotted([2, 3]);
    assert_eq!(view.slice(), "value_1");
    assert_eq!(view.slice_from(Walk::First), "value_1");
}

#[test]
fn a_slotted_slice_with_an_offset_starts_at_the_offset() {
    let view = slotted([10]);
    let tail = view.relaid(view.layout().narrow(0, 7, 3));
    assert_eq!(tail.slice(), "&value_1[7..]");
}

#[test]
fn a_mutable_slice_of_an_array_borrows_it() {
    let view = View::owned("value_1".to_string(), Shape::new([2, 3]));
    assert_eq!(view.slice_mut(), "&mut value_1");
}

#[test]
fn a_mutable_slice_of_a_tenant_is_the_name() {
    assert_eq!(slotted([2, 3]).slice_mut(), "value_1");
}

#[test]
#[should_panic(expected = "emitted code writes only the arrays it declares")]
fn a_mutable_slice_of_a_borrowed_view_is_refused() {
    borrowed(contiguous([2, 3])).slice_mut();
}

#[test]
fn a_slotted_view_is_never_whole() {
    let view = slotted([2, 3]);
    assert_eq!(view.layout().offset(), 0);
    assert!(view.layout().is_contiguous());
    assert_eq!(view.whole(), None);
}

#[test]
fn relaying_a_slotted_view_keeps_its_tenant() {
    let view = slotted([2, 3]);
    let relaid = view.relaid(view.layout().permute(&[1, 0]));
    assert_eq!(relaid.holder, Holder::Tenant(3));
    assert_eq!(relaid.tenant(), Some(3));
    assert_eq!(relaid.buffer, "value_1");
}
