use malevich::Theme;

use crate::Tape;

#[test]
fn the_card_names_roots_observes_and_posture() {
    let tape: Tape<f64> = Tape::new();
    let w = tape.parameter(1.0);
    let hidden = w * w;
    let loss = hidden.sum();
    let (hidden, loss) = (hidden.symbol(), loss.symbol());
    let network = tape.into_network();
    let html = network.entry([loss]).observe([hidden]).to_html(Theme::DARK);
    assert!(html.contains("entry"));
    assert!(html.contains("1 roots"));
    assert!(html.contains("1 observes"));
    assert!(!html.contains("Exact"));
    assert!(!html.contains("Fast"));
    assert!(html.contains("forward-only"));
    assert!(html.contains(&format!("#{}", loss.id.index())));
}

#[test]
fn a_backward_entry_names_the_retain_posture() {
    let tape: Tape<f64> = Tape::new();
    let w = tape.parameter(1.0);
    let loss = (w * w).sum().symbol();
    let network = tape.into_network();
    let html = network.entry([loss]).backward().to_html(Theme::DARK);
    assert!(html.contains("retain for backward"));
}

#[test]
fn the_card_lists_the_givens() {
    let tape: Tape<f64> = Tape::new();
    let w = tape.parameter(1.0);
    let x = tape.input(2.0);
    let hidden = w * x;
    let loss = hidden * hidden * x;
    let (x, hidden, loss) = (x.symbol(), hidden.symbol(), loss.symbol());
    let network = tape.into_network();
    let entry = network.entry([loss]).given([hidden, x]);
    let html = entry.to_html(Theme::DARK);
    assert!(html.contains("2 given"), "{html}");
    // The givens print in declaration order.
    assert!(html.contains("given     #2  #1\n"), "{html}");
    assert!(html.contains("observes  (none)\n"), "{html}");
    assert_eq!(entry.into_entry().to_html(Theme::DARK), html);
}

#[test]
fn the_card_of_an_entry_without_givens_says_none() {
    let tape: Tape<f64> = Tape::new();
    let w = tape.parameter(1.0);
    let hidden = w * w;
    let loss = hidden.sum();
    let (hidden, loss) = (hidden.symbol(), loss.symbol());
    let network = tape.into_network();
    let html = network.entry([loss]).observe([hidden]).to_html(Theme::DARK);
    assert!(html.contains("0 given"), "{html}");
    assert!(html.contains("given     (none)\n"), "{html}");
}
