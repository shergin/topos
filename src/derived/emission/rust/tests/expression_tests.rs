use crate::payload::Layout;
use crate::{MapOperation, Shape};

use super::super::view::{View, Walk};
use super::{Binary, Expression, Reading, Unary};

/// Returns a read of a contiguous rank-1 buffer named `name`.
fn read(name: &str) -> Expression {
    Expression::Read(View::borrowed(
        name.to_string(),
        Layout::contiguous(Shape::new([4])),
    ))
}

/// Returns a read of a permuted `[2, 3]` buffer named `name`.
fn strided(name: &str) -> Expression {
    let layout = Layout::contiguous(Shape::new([3, 2])).permute(&[1, 0]);
    Expression::Read(View::borrowed(name.to_string(), layout))
}

fn unary(operation: Unary, operand: Expression) -> Expression {
    Expression::Unary(operation, Box::new(operand))
}

fn binary(operation: Binary, left: Expression, right: Expression) -> Expression {
    Expression::Binary(operation, Box::new(left), Box::new(right))
}

/// Returns the method the emitter is expected to call for `operation`.
///
/// The match is exhaustive, so a new map operation fails to compile
/// here until its spelling is pinned.
fn method(operation: MapOperation) -> &'static str {
    match operation {
        MapOperation::Exp => "exp",
        MapOperation::Ln => "ln",
        MapOperation::Sqrt => "sqrt",
        MapOperation::Tanh => "tanh",
        MapOperation::Sin => "sin",
        MapOperation::Cos => "cos",
        MapOperation::Log1p => "log1p",
        MapOperation::Expm1 => "expm1",
        MapOperation::Erf => "erf",
        MapOperation::ErfDerivative => "erf_derivative",
    }
}

#[test]
fn a_read_renders_as_its_element() {
    assert_eq!(read("a").render(Walk::Flat), "a[index]");
}

#[test]
fn an_infix_left_operand_is_parenthesized() {
    let sum = binary(Binary::Add, read("a"), read("b"));
    let product = binary(Binary::Mul, sum, read("c"));
    assert_eq!(
        product.render(Walk::Flat),
        "(a[index] + b[index]) * c[index]"
    );
}

#[test]
fn an_infix_right_operand_is_parenthesized() {
    let quotient = binary(Binary::Div, read("b"), read("c"));
    let difference = binary(Binary::Sub, read("a"), quotient);
    assert_eq!(
        difference.render(Walk::Flat),
        "a[index] - (b[index] / c[index])"
    );
}

#[test]
fn reads_and_method_calls_are_not_parenthesized() {
    let tanh = unary(Unary::Map(MapOperation::Tanh, Reading::Exact), read("b"));
    let sum = binary(Binary::Add, read("a"), tanh);
    assert_eq!(sum.render(Walk::Flat), "a[index] + b[index].tanh()");
}

#[test]
fn a_negated_operand_is_parenthesized_in_an_infix() {
    let negation = unary(Unary::Neg, read("a"));
    let sum = binary(Binary::Add, negation, read("b"));
    assert_eq!(sum.render(Walk::Flat), "(-a[index]) + b[index]");
}

#[test]
fn negation_prefixes_a_read() {
    assert_eq!(unary(Unary::Neg, read("a")).render(Walk::Flat), "-a[index]");
}

#[test]
fn negation_groups_an_infix() {
    let sum = binary(Binary::Add, read("a"), read("b"));
    assert_eq!(
        unary(Unary::Neg, sum).render(Walk::Flat),
        "-(a[index] + b[index])"
    );
}

#[test]
fn a_negated_receiver_is_grouped() {
    let negation = unary(Unary::Neg, read("a"));
    let tanh = unary(Unary::Map(MapOperation::Tanh, Reading::Exact), negation);
    assert_eq!(tanh.render(Walk::Flat), "(-a[index]).tanh()");
}

#[test]
fn negation_of_a_method_call_needs_no_parentheses() {
    let tanh = unary(Unary::Map(MapOperation::Tanh, Reading::Exact), read("a"));
    assert_eq!(
        unary(Unary::Neg, tanh).render(Walk::Flat),
        "-a[index].tanh()"
    );
}

#[test]
fn every_map_operation_renders_its_method() {
    let operations = [
        MapOperation::Exp,
        MapOperation::Ln,
        MapOperation::Sqrt,
        MapOperation::Tanh,
        MapOperation::Sin,
        MapOperation::Cos,
        MapOperation::Log1p,
        MapOperation::Expm1,
        MapOperation::Erf,
        MapOperation::ErfDerivative,
    ];
    for operation in operations {
        let rendered = unary(Unary::Map(operation, Reading::Exact), read("a")).render(Walk::Flat);
        assert_eq!(rendered, format!("a[index].{}()", method(operation)));
    }
}

#[test]
fn a_method_receiver_that_is_infix_is_grouped() {
    let sum = binary(Binary::Add, read("a"), read("b"));
    let exp = unary(Unary::Map(MapOperation::Exp, Reading::Exact), sum);
    assert_eq!(exp.render(Walk::Flat), "(a[index] + b[index]).exp()");
}

#[test]
fn powf_takes_its_exponent_by_value_and_ungrouped() {
    let exponent = binary(Binary::Add, read("b"), read("c"));
    let power = binary(Binary::Powf, read("a"), exponent);
    assert_eq!(
        power.render(Walk::Flat),
        "a[index].powf(b[index] + c[index])"
    );
}

#[test]
fn powf_groups_an_infix_base() {
    let base = binary(Binary::Add, read("a"), read("b"));
    let power = binary(Binary::Powf, base, read("c"));
    assert_eq!(
        power.render(Walk::Flat),
        "(a[index] + b[index]).powf(c[index])"
    );
}

#[test]
fn maximum_takes_its_operand_by_reference_and_grouped() {
    let other = binary(Binary::Add, read("b"), read("c"));
    let maximum = binary(Binary::Maximum, read("a"), other);
    assert_eq!(
        maximum.render(Walk::Flat),
        "a[index].maximum(&(b[index] + c[index]))"
    );
}

#[test]
fn step_takes_its_threshold_by_reference() {
    let step = binary(Binary::Step, read("a"), read("b"));
    assert_eq!(step.render(Walk::Flat), "a[index].step(&b[index])");
}

#[test]
fn a_nested_walk_reaches_every_read() {
    let sum = binary(Binary::Add, strided("a"), strided("b"));
    assert_eq!(
        sum.render(Walk::Nested),
        "a[index_0 + index_1 * 2] + b[index_0 + index_1 * 2]"
    );
}

#[test]
fn the_walk_is_flat_when_every_view_walks_flat() {
    let sum = binary(Binary::Add, read("a"), read("b"));
    let tanh = unary(Unary::Map(MapOperation::Tanh, Reading::Exact), sum);
    assert_eq!(tanh.walk(), Walk::Flat);
}

#[test]
fn the_walk_is_nested_as_soon_as_one_view_is_strided() {
    let sum = binary(Binary::Add, read("a"), strided("b"));
    assert_eq!(sum.walk(), Walk::Nested);
    let negation = unary(Unary::Neg, strided("a"));
    assert_eq!(negation.walk(), Walk::Nested);
    let deep = binary(
        Binary::Mul,
        read("a"),
        unary(Unary::Neg, binary(Binary::Sub, read("b"), strided("c"))),
    );
    assert_eq!(deep.walk(), Walk::Nested);
}

#[test]
fn only_a_read_is_a_view() {
    assert!(read("a").as_view().is_some());
    assert!(unary(Unary::Neg, read("a")).as_view().is_none());
    assert!(
        binary(Binary::Add, read("a"), read("b"))
            .as_view()
            .is_none()
    );
}

#[test]
fn a_receiver_leaves_a_read_bare() {
    assert_eq!(read("a").receiver(Walk::Flat), "a[index]");
}

#[test]
fn a_receiver_leaves_a_method_call_bare() {
    let tanh = unary(Unary::Map(MapOperation::Tanh, Reading::Exact), read("a"));
    assert_eq!(tanh.receiver(Walk::Flat), "a[index].tanh()");
    let power = binary(Binary::Powf, read("a"), read("b"));
    assert_eq!(power.receiver(Walk::Flat), "a[index].powf(b[index])");
}

#[test]
fn a_receiver_groups_an_infix() {
    let product = binary(Binary::Mul, read("a"), read("b"));
    assert_eq!(product.receiver(Walk::Flat), "(a[index] * b[index])");
}

#[test]
fn a_receiver_groups_a_negation() {
    let negation = unary(Unary::Neg, read("a"));
    assert_eq!(negation.receiver(Walk::Flat), "(-a[index])");
}

#[test]
fn a_receiver_renders_under_the_walk_it_is_given() {
    let sum = binary(Binary::Add, strided("a"), read("b"));
    assert_eq!(sum.receiver(Walk::First), "(a[0] + b[0])");
    assert_eq!(sum.receiver(Walk::Seed(1)), "(a[index_0] + b[index_0])");
}

/// Returns a read of a `[2, 3]` buffer named `name` repeated down its
/// rows: axis 0 moves nothing.
fn repeated(name: &str) -> Expression {
    let layout = Layout::contiguous(Shape::new([3])).broadcast_along(0, &Shape::new([2, 3]));
    Expression::Read(View::borrowed(name.to_string(), layout))
}

#[test]
fn a_read_advances_where_its_view_moves() {
    assert!(strided("a").advances(0));
    assert!(strided("a").advances(1));
    assert!(!repeated("a").advances(0));
    assert!(repeated("a").advances(1));
}

#[test]
fn a_unary_advances_where_its_operand_does() {
    assert!(!unary(Unary::Neg, repeated("a")).advances(0));
    assert!(unary(Unary::Map(MapOperation::Exp, Reading::Exact), strided("a")).advances(0));
}

#[test]
fn a_binary_advances_where_either_side_does() {
    assert!(binary(Binary::Add, repeated("a"), strided("b")).advances(0));
    assert!(binary(Binary::Mul, strided("a"), repeated("b")).advances(0));
    assert!(!binary(Binary::Sub, repeated("a"), repeated("b")).advances(0));
}

/// Every map operation, in declaration order.
const OPERATIONS: [MapOperation; 10] = [
    MapOperation::Exp,
    MapOperation::Ln,
    MapOperation::Sqrt,
    MapOperation::Tanh,
    MapOperation::Sin,
    MapOperation::Cos,
    MapOperation::Log1p,
    MapOperation::Expm1,
    MapOperation::Erf,
    MapOperation::ErfDerivative,
];

/// Returns the variant name the fast reading is expected to spell for
/// `operation`; exhaustive for the same reason as `method`.
fn variant(operation: MapOperation) -> &'static str {
    match operation {
        MapOperation::Exp => "Exp",
        MapOperation::Ln => "Ln",
        MapOperation::Sqrt => "Sqrt",
        MapOperation::Tanh => "Tanh",
        MapOperation::Sin => "Sin",
        MapOperation::Cos => "Cos",
        MapOperation::Log1p => "Log1p",
        MapOperation::Expm1 => "Expm1",
        MapOperation::Erf => "Erf",
        MapOperation::ErfDerivative => "ErfDerivative",
    }
}

#[test]
fn the_exact_reading_calls_the_method_of_every_operation() {
    for operation in OPERATIONS {
        assert_eq!(
            Reading::Exact.call(operation),
            format!("{}()", method(operation))
        );
    }
}

#[test]
fn the_fast_reading_names_every_operation_to_the_fast_hook() {
    for operation in OPERATIONS {
        assert_eq!(
            Reading::Fast.call(operation),
            format!("fast(topos::MapOperation::{})", variant(operation))
        );
        let rendered = unary(Unary::Map(operation, Reading::Fast), read("a")).render(Walk::Flat);
        assert_eq!(
            rendered,
            format!("a[index].fast(topos::MapOperation::{})", variant(operation))
        );
    }
}

#[test]
fn a_fast_receiver_that_is_infix_is_grouped() {
    let sum = binary(Binary::Add, read("a"), read("b"));
    let tanh = unary(Unary::Map(MapOperation::Tanh, Reading::Fast), sum);
    assert_eq!(
        tanh.render(Walk::Flat),
        "(a[index] + b[index]).fast(topos::MapOperation::Tanh)"
    );
}

#[test]
fn a_fast_receiver_that_is_negated_is_grouped() {
    let negation = unary(Unary::Neg, read("a"));
    let exp = unary(Unary::Map(MapOperation::Exp, Reading::Fast), negation);
    assert_eq!(
        exp.render(Walk::Flat),
        "(-a[index]).fast(topos::MapOperation::Exp)"
    );
}

#[test]
fn a_fast_call_is_an_operand_without_parentheses() {
    let tanh = unary(Unary::Map(MapOperation::Tanh, Reading::Fast), read("b"));
    let product = binary(Binary::Mul, read("a"), tanh);
    assert_eq!(
        product.render(Walk::Flat),
        "a[index] * b[index].fast(topos::MapOperation::Tanh)"
    );
    let negated = unary(
        Unary::Neg,
        unary(Unary::Map(MapOperation::Exp, Reading::Fast), read("a")),
    );
    assert_eq!(
        negated.render(Walk::Flat),
        "-a[index].fast(topos::MapOperation::Exp)"
    );
    let chained = unary(
        Unary::Map(MapOperation::Exp, Reading::Fast),
        unary(Unary::Map(MapOperation::Tanh, Reading::Fast), read("a")),
    );
    assert_eq!(
        chained.receiver(Walk::Flat),
        "a[index].fast(topos::MapOperation::Tanh).fast(topos::MapOperation::Exp)"
    );
}

/// Returns the first element of every view `expression` visits, in
/// the order it visits them.
fn visited(expression: &Expression) -> Vec<String> {
    let mut elements = Vec::new();
    expression.each_view(&mut |view| elements.push(view.element(Walk::First)));
    elements
}

#[test]
fn a_read_visits_its_own_view() {
    assert_eq!(visited(&read("a")), ["a[0]"]);
}

#[test]
fn a_unary_visits_the_view_of_its_operand() {
    assert_eq!(visited(&unary(Unary::Neg, read("a"))), ["a[0]"]);
}

#[test]
fn a_nested_binary_visits_every_view_once_from_left_to_right() {
    let left = binary(Binary::Mul, read("a"), unary(Unary::Neg, read("b")));
    let right = binary(Binary::Sub, read("c"), read("d"));
    let sum = binary(Binary::Add, left, right);
    assert_eq!(visited(&sum), ["a[0]", "b[0]", "c[0]", "d[0]"]);
}

#[test]
fn a_view_read_twice_is_visited_at_each_read() {
    let square = binary(Binary::Mul, read("a"), read("a"));
    assert_eq!(visited(&square), ["a[0]", "a[0]"]);
}
