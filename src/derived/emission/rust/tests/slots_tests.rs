use super::{Slots, Tenant};

/// Returns a tenant of `volume` elements live from step `written`
/// through step `read`.
fn tenant(volume: usize, written: usize, read: usize) -> Tenant {
    Tenant {
        volume,
        written,
        read,
    }
}

/// Returns the slot of every one of `tenants`, in their order.
fn placed(tenants: &[Tenant]) -> Vec<usize> {
    let slots = Slots::assign(tenants);
    (0..tenants.len()).map(|number| slots.of(number)).collect()
}

/// Returns whether some step is in the lifetimes of both tenants.
fn overlap(left: &Tenant, right: &Tenant) -> bool {
    left.written <= right.read && right.written <= left.read
}

#[test]
fn no_tenants_need_no_slots() {
    let slots = Slots::assign(&[]);
    assert!(slots.sizes().is_empty());
    assert_eq!(slots.volume(), 0);
}

#[test]
fn one_tenant_opens_a_slot_of_its_volume() {
    let slots = Slots::assign(&[tenant(7, 2, 5)]);
    assert_eq!(slots.sizes(), &[7]);
    assert_eq!(slots.of(0), 0);
    assert_eq!(slots.volume(), 7);
}

#[test]
fn a_chain_alternates_between_two_slots() {
    let chain: Vec<Tenant> = (0..6).map(|step| tenant(8, step, step + 1)).collect();
    assert_eq!(Slots::assign(&chain).sizes(), &[8, 8]);
    assert_eq!(placed(&chain), [0, 1, 0, 1, 0, 1]);
}

#[test]
fn a_skip_connection_holds_its_slot_across_the_steps_it_skips() {
    // The first tenant is read again at step 5, so the chain beside it
    // alternates between two slots of its own until then.
    let tenants = [
        tenant(8, 0, 5),
        tenant(8, 1, 2),
        tenant(8, 2, 3),
        tenant(8, 3, 4),
        tenant(8, 4, 5),
        tenant(8, 6, 7),
    ];
    assert_eq!(placed(&tenants), [0, 1, 2, 1, 2, 0]);
}

#[test]
fn tenants_that_meet_at_one_step_do_not_share() {
    assert_eq!(placed(&[tenant(8, 0, 3), tenant(8, 3, 4)]), [0, 1]);
    assert_eq!(placed(&[tenant(8, 3, 4), tenant(8, 0, 3)]), [0, 1]);
}

#[test]
fn tenants_one_step_apart_share() {
    assert_eq!(placed(&[tenant(8, 0, 2), tenant(8, 3, 4)]), [0, 0]);
    assert_eq!(placed(&[tenant(8, 3, 4), tenant(8, 0, 2)]), [0, 0]);
}

#[test]
fn a_tenant_nothing_reads_occupies_the_step_that_writes_it() {
    assert_eq!(placed(&[tenant(8, 2, 2), tenant(8, 1, 3)]), [0, 1]);
    assert_eq!(placed(&[tenant(8, 2, 2), tenant(8, 2, 2)]), [0, 1]);
    assert_eq!(placed(&[tenant(8, 2, 2), tenant(8, 3, 4)]), [0, 0]);
}

#[test]
fn a_smaller_tenant_moves_into_a_larger_slot() {
    // The small tenant comes first, and the large one still opens the
    // slot they share.
    let tenants = [tenant(3, 0, 1), tenant(9, 2, 3)];
    let slots = Slots::assign(&tenants);
    assert_eq!(slots.sizes(), &[9]);
    assert_eq!(placed(&tenants), [0, 0]);
}

#[test]
fn slots_are_opened_largest_first() {
    let tenants = [tenant(3, 0, 1), tenant(9, 0, 1), tenant(5, 0, 1)];
    assert_eq!(Slots::assign(&tenants).sizes(), &[9, 5, 3]);
    assert_eq!(placed(&tenants), [2, 0, 1]);
}

#[test]
fn tenants_of_one_volume_are_placed_in_declaration_order() {
    // Placed last to first, the third tenant would take slot 0 and the
    // first would open slot 1.
    let tenants = [tenant(4, 1, 2), tenant(4, 0, 0), tenant(4, 2, 3)];
    assert_eq!(placed(&tenants), [0, 0, 1]);
}

#[test]
fn the_volume_is_the_sum_of_the_sizes_the_tenants_name() {
    let tenants = [tenant(3, 0, 1), tenant(9, 1, 2), tenant(5, 2, 3)];
    let slots = Slots::assign(&tenants);
    assert_eq!(slots.sizes(), &[9, 5]);
    assert_eq!(slots.volume(), 14);
    assert_eq!(placed(&tenants), [1, 0, 1]);
}

/// Returns a generator of numbers below its argument: a linear
/// congruential sequence from `seed`, read from its high bits.
fn numbers(seed: u64) -> impl FnMut(usize) -> usize {
    let mut state = seed;
    move |bound| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % bound
    }
}

#[test]
fn every_assignment_keeps_live_tenants_apart_and_wastes_no_slot() {
    for seed in 0..500 {
        let mut next = numbers(seed);
        let count = next(24);
        let tenants: Vec<Tenant> = (0..count)
            .map(|_| {
                let written = next(20);
                tenant(1 + next(12), written, written + next(6))
            })
            .collect();
        let slots = Slots::assign(&tenants);

        for (number, one) in tenants.iter().enumerate() {
            let slot = slots.of(number);
            assert!(one.volume <= slots.sizes()[slot], "{tenants:?}");
            for (other_number, other) in tenants.iter().enumerate().skip(number + 1) {
                let shared = slot == slots.of(other_number);
                assert!(!shared || !overlap(one, other), "{tenants:?}");
            }
        }
        for (slot, &size) in slots.sizes().iter().enumerate() {
            let opened = tenants
                .iter()
                .enumerate()
                .any(|(number, one)| slots.of(number) == slot && one.volume == size);
            assert!(opened, "{tenants:?}");
        }
        assert_eq!(slots.volume(), slots.sizes().iter().sum::<usize>());
        let separate: usize = tenants.iter().map(|one| one.volume).sum();
        assert!(slots.volume() <= separate, "{tenants:?}");
        assert_eq!(slots, Slots::assign(&tenants));
    }
}
