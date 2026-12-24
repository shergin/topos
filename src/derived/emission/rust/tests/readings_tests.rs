use crate::{Numerics, Plan, Tape, Tensor};

/// Returns the `(elements, indices)` reading of the node at `index`.
fn reading(plan: &Plan<f64>, index: usize) -> (bool, bool) {
    let readings = plan.readings();
    (readings.elements(index), readings.indices(index))
}

#[test]
fn an_ordinary_operand_is_read_for_its_elements() {
    let tape: Tape<f64> = Tape::new();
    let x = tape.input(Tensor::new([2], [0.0; 2]));
    let root = x.tanh().symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
    assert_eq!(reading(&plan, 0), (true, false));
    assert_eq!(reading(&plan, 1), (true, false));
}

#[test]
fn a_gather_reads_its_table_for_elements_and_its_selection_for_indices() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
    assert_eq!(reading(&plan, 0), (true, false));
    assert_eq!(reading(&plan, 1), (false, true));
    assert_eq!(reading(&plan, 2), (true, false));
}

#[test]
fn a_scatter_reads_its_rows_for_elements_and_its_selection_for_indices() {
    let tape: Tape<f64> = Tape::new();
    let rows = tape.input(Tensor::new([2, 3], [0.0; 6]));
    let selection = tape.leaf(Tensor::selection([1, 3], 4, 1.0));
    let root = rows.scatter(selection).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
    assert_eq!(reading(&plan, 0), (true, false));
    assert_eq!(reading(&plan, 1), (false, true));
}

#[test]
fn a_node_can_be_read_both_ways() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([1, 3], 4, 1.0));
    let gathered = table.gather(selection).symbol();
    let doubled = (selection + selection).symbol();
    let network = tape.into_network();
    let plan = network.entry([gathered, doubled]).lower(Numerics::Fast);
    assert_eq!(reading(&plan, 1), (true, true));
}

#[test]
fn a_result_is_read_for_its_elements() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.leaf(Tensor::selection([1, 3], 4, 1.0));
    let gathered = table.gather(selection).symbol();
    let selection = selection.symbol();
    let network = tape.into_network();
    let plan = network
        .entry([gathered])
        .observe([selection])
        .lower(Numerics::Fast);
    assert_eq!(reading(&plan, 1), (true, true));
}

#[test]
fn an_unscheduled_reader_does_not_count() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 3], [0.0; 12]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let squared_selection = tape.leaf(Tensor::selection([0, 2], 4, 1.0));
    let gathered = table.gather(selection).symbol();
    let squared = (squared_selection * squared_selection).symbol();
    // Neither reader is reached from the roots.
    let _unreached_elements = selection + selection;
    let _unreached_lookup = table.gather(squared_selection);
    let network = tape.into_network();
    let plan = network.entry([gathered, squared]).lower(Numerics::Fast);
    assert_eq!(reading(&plan, 1), (false, true));
    assert_eq!(reading(&plan, 2), (true, false));
}
