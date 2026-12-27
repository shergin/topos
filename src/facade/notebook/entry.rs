//! The entry card: the declared reading.

use malevich::Theme;

use super::html;
use crate::{BoundEntry, Element, Entry, Symbol};

impl Entry {
    /// Renders the declared reading: roots, observes, givens, memory
    /// posture.
    pub fn to_html(&self, theme: Theme) -> String {
        html::card(
            theme,
            &html::escape(&self.summary()),
            &html::dump_pre(&self.body_text()),
        )
    }

    /// Displays the entry when it is the last expression in an
    /// Evcxr cell.
    pub fn evcxr_display(&self) {
        html::show(
            &self.to_html(Theme::detect()),
            &format!("{}\n{}", self.summary(), self.body_text()),
        );
    }

    fn summary(&self) -> String {
        let roots = self.roots.len();
        let observes = self.observe.len();
        let given = self.given.len();
        format!("entry  \u{b7}  {roots} roots  \u{b7}  {observes} observes  \u{b7}  {given} given")
    }

    fn body_text(&self) -> String {
        let roots = list_symbols(&self.roots);
        let observes = list_or_none(&self.observe);
        let given = list_or_none(&self.given);
        let memory = if self.backward {
            "retain for backward"
        } else {
            "forward-only"
        };
        format!("roots     {roots}\nobserves  {observes}\ngiven     {given}\nmemory    {memory}")
    }
}

/// Lists `symbols`, or says that the declaration names none.
fn list_or_none(symbols: &[Symbol]) -> String {
    if symbols.is_empty() {
        return "(none)".to_string();
    }
    list_symbols(symbols)
}

fn list_symbols(symbols: &[Symbol]) -> String {
    symbols
        .iter()
        .map(|symbol| format!("#{}", symbol.index()))
        .collect::<Vec<_>>()
        .join("  ")
}

impl<E: Element> BoundEntry<'_, E> {
    /// Renders the bound entry the same way as its detached
    /// signature.
    pub fn to_html(&self, theme: Theme) -> String {
        self.entry().to_html(theme)
    }

    /// Displays the bound entry when it is the last expression in
    /// an Evcxr cell.
    pub fn evcxr_display(&self) {
        self.entry().evcxr_display();
    }
}

#[cfg(test)]
#[path = "tests/entry_tests.rs"]
mod tests;
