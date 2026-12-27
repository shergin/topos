use std::sync::Arc;

use cow_vec::CowVec;
use smallvec::SmallVec;
use static_assertions::assert_impl_all;

use crate::{Element, Numerics, Shape, Tensor};

use crate::backend::{Backend, Formula, NumericsScope, Precision};
use crate::graph::{
    Kinship, Network, Node, Operands, Origin, Parameters, SlotStore, Structure, Symbol, ValueId,
};
use crate::op::Op;

use super::cut::{Cut, assert_reached, bind_feeds};
use super::pattern::{
    BatchNormalization, Candidate, Candidates, Catalog, Pattern, PatternMatch, ReduceWindow, View,
    WindowProduct,
};
use super::{Entry, Provenance, Run};

// Entry-time thread-safety contract; the anchor rationale is documented
// in `network.rs`.
assert_impl_all!(Plan<f64>: Send, Sync);

/// One elected group's fused action: which kernel a forward run
/// replaces it with.
enum Fusion<'plan> {
    /// One windowed product from the source and kernel.
    Window(&'plan WindowProduct),
    /// One direct max-pool window walk from the source.
    Reduce(&'plan ReduceWindow),
    /// One training-mode batch normalization, its statistics written
    /// back into their named-result slots.
    BatchNorm(&'plan BatchNormalization),
}

impl Fusion<'_> {
    /// Returns the slots the fused call reads past the root's operand
    /// links; liveness must keep them alive until the call.
    fn reads(&self) -> SmallVec<[usize; 4]> {
        match self {
            Fusion::Window(group) => SmallVec::from_slice(&group.reads()),
            Fusion::Reduce(group) => SmallVec::from_slice(&group.reads()),
            Fusion::BatchNorm(group) => SmallVec::from_slice(&group.reads()),
        }
    }
}

/// The home consumer's kernel table: the patterns a forward run
/// replaces with payload calls, and the group each replacement reads.
/// Admission is not decided here — election reads the `Fused`
/// implementer's coverage column under the plan's fidelity — so
/// this table holds only the actions, and it agrees with that column
/// by test.
fn fusable(pattern: &Pattern) -> Option<Fusion<'_>> {
    match pattern {
        Pattern::WindowProduct(group) => Some(Fusion::Window(group)),
        Pattern::ReduceWindow(group) => Some(Fusion::Reduce(group)),
        Pattern::BatchNormTraining(group) => Some(Fusion::BatchNorm(group)),
        Pattern::BatchNormInference(_) => None,
    }
}

/// Whether fusing `formula` has anyone to feed. The in-process window
/// and pool kernels earn their fusion alone — direct walks that skip
/// the general odometer access — while a kernel whose in-process
/// fallback is the composed formula pays only when a compiled
/// offer-dispatched backend covers the formula: a build fact, never a
/// device probe, so plans stay machine-blind.
fn fed(formula: Formula) -> bool {
    matches!(formula, Formula::WindowProduct | Formula::ReduceWindow)
        || Precision::ALL.iter().any(|&precision| {
            formula
                .chain(precision)
                .iter()
                .any(|backend| backend.compiled())
        })
}

/// A compiled lowering of a recorded graph prefix: which nodes a run
/// must evaluate, which values the caller may read, and which buffers
/// may be freed the moment their last consumer has run.
///
/// A plan is the bit-exact tier of the lowering ladder: it never
/// changes what is computed — plan runs reproduce the interpreter's
/// results exactly, bit for bit, wherever only bit-certified
/// kernels serve, which is every `Exact` run in every build; under
/// `Portable` or `Fast`, an admitted kernel may take a map or a
/// fused group within its envelope — and it only skips what the
/// declared targets cannot observe and releases what later nodes
/// cannot need.
/// The tape stays the specification; the plan is a derived execution
/// schedule, and [`Plan::describe`] renders its decisions.
///
/// Plans are graph-structural: a plan freezes its own copy of the
/// spec — columns and input defaults — at compile time, and
/// [`Plan::forward`] takes the caller's [`Parameters`] per call, so a
/// plan never held state and there is nothing for a training step to
/// invalidate. Reopening the network and recording more does not
/// disturb a plan; it simply keeps serving its prefix.
#[derive(Debug, Clone)]
pub struct Plan<E> {
    origin: Origin,
    /// Frozen node columns for the plan's graph prefix.
    structure: Structure<Tensor<E>>,
    /// The spec's input defaults, frozen at compile time; feeds
    /// overlay them per run.
    inputs: Arc<SlotStore<Tensor<E>>>,
    /// How many parameter slots the plan's prefix draws on: the
    /// coverage a [`Parameters`] value must reach.
    parameter_slots: usize,
    /// The ancestor closure of the targets and keeps: what a run must
    /// evaluate.
    wanted: Vec<bool>,
    /// The declared observable set: targets plus keeps. Only these
    /// answer [`Run::of`]; an interior value stays unreadable
    /// even when liveness happens to retain it, so the contract does
    /// not depend on the optimizer's choices.
    readable: Arc<Vec<bool>>,
    /// The declared results in declaration order: roots as requested,
    /// then observes, first occurrence kept. Emission honors this
    /// order.
    results: Vec<Symbol>,
    /// The declared givens in declaration order, first occurrence
    /// kept: the values every run must be fed. Each is an input in
    /// the plan's own columns, whatever the tape recorded there.
    givens: Vec<Symbol>,
    /// Per node, the slots whose last forward reader this node is and
    /// which the analysis licenses for release: everything outside the
    /// keep-set and read contract. Forward-only runs execute every
    /// licensed release; engine-backward runs execute none (many
    /// small mid-run frees measured as an RSS regression — allocator
    /// fragmentation) and report this set as their release floor.
    releases: Vec<SmallVec<[usize; 2]>>,
    /// All discovered pattern candidates, in priority order: the pool
    /// every consumer elects its catalog from.
    candidates: Candidates,
    /// The home consumer's election: the patterns a forward run fuses.
    /// Empty on engine-backward plans, whose memory contract forbids
    /// fusing.
    home: Catalog,
    /// The engine-backward posture: `false` compiles forward liveness
    /// (runs refuse `backward`), `true` retains what the engine
    /// reverse scan reads.
    backward: bool,
    /// The numerics posture of this plan's runs: `Exact` computes on
    /// the reference paths (the interpreter's bits, in every build),
    /// `Portable` adds the crate's own vector kernels, and `Fast`
    /// engages the whole compiled backend chain.
    numerics: Numerics,
}

impl<E: Element> Plan<E> {
    /// Compiles the plan for `network`: the cut at the entry's
    /// givens, reachability from the roots, the readable set, and the
    /// release analysis.
    fn new(network: &Network<E>, entry: &Entry, numerics: Numerics) -> Self {
        let Entry {
            roots,
            observe,
            given,
            backward,
        } = entry;
        let backward = *backward;
        let training = backward;
        // Everything below reads the cut columns and none of it knows
        // about givens: a given is an operand-free input there.
        let Cut {
            structure,
            inputs,
            givens,
            interior,
        } = Cut::new(network, given);
        assert!(
            !(training && interior),
            "an entry that is given a computed value cannot answer engine `backward`: \
             the reverse scan would stop at the given and answer the derivative with it \
             held fixed, which a recorded gradient does not; record the gradient with \
             `Tape::differentiate` and declare it a root"
        );
        let length = structure.len();

        let mut readable = vec![false; length];
        let mut results: Vec<Symbol> = Vec::with_capacity(roots.len() + observe.len());
        let mut seeds = Vec::with_capacity(results.capacity());
        for symbol in roots.iter().chain(observe) {
            let id = network.locate(*symbol);
            if !readable[id.index()] {
                results.push(*symbol);
            }
            readable[id.index()] = true;
            seeds.push(id);
        }
        let wanted = structure.ancestors(seeds);
        assert_reached(&givens, &wanted);

        // Patterns: discovery pools every closed candidate over the
        // frozen columns, posture-blind; each consumer then elects
        // what its repertoire supports. The home repertoire reads
        // the `Fused` implementer's coverage column under the plan's
        // numerics — build facts only, so the
        // plan's shape depends on the binary, never the machine —
        // and is additionally gated by memory posture: fusing
        // requires the chain to never materialize, so it is a
        // forward-only move, and engine-backward plans keep their
        // exact contract unfused, the reverse scan reading what the
        // recording named.
        let view = View::new(&structure, &wanted, &readable);
        let candidates = Candidates::discover(&view);
        let home = Catalog::elect(&candidates, |pattern| {
            !training
                && fusable(pattern).is_some()
                && Backend::Fused.coverage(pattern.formula()).meets(numerics)
                && fed(pattern.formula())
        });

        // Liveness: a slot may be freed by its highest consumer inside
        // the closure once nothing later can read its value — neither
        // the caller (the readable set) nor, in a training plan, any
        // derivative rule. Reads names exactly the payloads whose
        // values `backward` reads; shape-only readers are safe because
        // freed slots keep shape-correct placeholders.
        let mut required = readable.clone();
        if training {
            for index in 0..length {
                if !wanted[index] {
                    continue;
                }
                let op = structure.ops.get(index).expect("snapshot cannot shrink");
                let reads = op.reads();
                if reads.output {
                    required[index] = true;
                }
                let links = structure
                    .operands
                    .get(index)
                    .expect("snapshot cannot shrink");
                for (position, link) in links.as_slice().iter().enumerate() {
                    if reads.operands[position] {
                        required[link.index()] = true;
                    }
                }
            }
        }
        let mut releases: Vec<SmallVec<[usize; 2]>> = vec![SmallVec::new(); length];
        let mut last_consumer: Vec<Option<usize>> = vec![None; length];
        for (index, &wanted_node) in wanted.iter().enumerate() {
            if !wanted_node {
                continue;
            }
            let links = structure
                .operands
                .get(index)
                .expect("snapshot cannot shrink");
            for link in links.as_slice() {
                last_consumer[link.index()] = Some(index);
            }
        }
        // A home-fusing root reads values directly, past the skipped
        // chain the operand links describe: liveness must not release
        // them before the fused call. Raise-only consumers never touch
        // liveness — their chains actually run.
        for (index, pattern) in home.entries() {
            let Some(fusion) = fusable(pattern) else {
                continue;
            };
            for slot in fusion.reads() {
                let latest = last_consumer[slot].unwrap_or(0).max(index);
                last_consumer[slot] = Some(latest);
            }
        }
        for slot in 0..length {
            if !wanted[slot] || readable[slot] || required[slot] {
                continue;
            }
            let Some(consumer) = last_consumer[slot] else {
                continue;
            };
            // Forward-only runs execute these releases (bulk,
            // occasional runs measured a clear RSS win); engine
            // runs hold everything — per-step small frees measured
            // an RSS regression (macOS, 2026-08-03: MNIST 743 MiB
            // retain-all vs 1.16-1.23 GiB freeing), and both graded
            // consumers preferred retain over remat once the
            // recorded route existed.
            releases[consumer].push(slot);
        }

        Self {
            origin: network.origin(),
            structure,
            inputs,
            parameter_slots: network.parameters_len(),
            wanted,
            readable: Arc::new(readable),
            results,
            givens,
            releases,
            candidates,
            home,
            backward,
            numerics,
        }
    }

    /// Returns the number of nodes in the plan's graph prefix.
    pub fn len(&self) -> usize {
        self.structure.len()
    }

    /// Returns `true` if the plan covers no nodes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns whether run buffers support
    /// [`Run::backward`](crate::Run::backward): true exactly when the
    /// entry asked for engine reverse mode; `describe` prints the
    /// posture.
    pub fn can_backward(&self) -> bool {
        self.backward
    }

    /// Returns the numerics posture this plan's runs execute under:
    /// the argument of [`BoundEntry::lower`](crate::BoundEntry::lower)
    /// or [`Network::compile`](crate::Network::compile) that made it.
    pub fn numerics(&self) -> Numerics {
        self.numerics
    }

    /// Returns the public snapshot of the node `symbol` names inside
    /// the plan's graph prefix.
    ///
    /// The snapshot is of the plan's own columns, so a given value
    /// answers as an `Input` with no operands, whatever the tape
    /// recorded there; [`Network::node`](crate::Network::node) still
    /// answers the recorded node.
    ///
    /// # Panics
    /// Panics if `symbol` belongs to a different network or is not
    /// allocated in the prefix.
    pub fn node(&self, symbol: Symbol) -> Node {
        let index = Kinship::over(self.origin, self.len())
            .locate(symbol, "symbol is not allocated in the plan's graph prefix");
        self.structure.node_at(self.origin, index)
    }

    /// Returns the scheduled nodes — the ancestor closure a run
    /// evaluates — in allocation order, as public snapshots.
    pub fn nodes(&self) -> impl Iterator<Item = Node> + '_ {
        (0..self.len())
            .filter(|&index| self.wanted[index])
            .map(|index| self.structure.node_at(self.origin, index))
    }

    /// Returns the declared results in declaration order: the
    /// entry's roots, then its observes, first occurrence kept.
    ///
    /// Result order is declared, never inferred: StableHLO emission
    /// returns exactly these values in exactly this order.
    pub fn results(&self) -> &[Symbol] {
        &self.results
    }

    /// Returns the declared givens in declaration order, first
    /// occurrence kept: the values every run of this plan must be
    /// fed, the dual of [`Plan::results`].
    ///
    /// Together with the scheduled inputs in [`Plan::nodes`], this is
    /// everything a run reads from its caller besides the parameters.
    pub fn givens(&self) -> &[Symbol] {
        &self.givens
    }

    /// Returns the plan's op column, for plan consumers such as
    /// the StableHLO emitter — introspection siblings of `describe`.
    pub(crate) fn ops(&self) -> &CowVec<Op<Tensor<E>>> {
        &self.structure.ops
    }

    /// Returns the plan's operand column, parallel to the ops.
    pub(crate) fn operands(&self) -> &CowVec<Operands> {
        &self.structure.operands
    }

    /// Returns the recorded shape of every node.
    pub(crate) fn shapes(&self) -> &CowVec<Shape> {
        &self.structure.shapes
    }

    /// Returns the ancestor closure of the targets and keeps: what a
    /// run must evaluate.
    pub(crate) fn wanted(&self) -> &[bool] {
        &self.wanted
    }

    /// Returns the discovered pattern pool, for plan consumers such as
    /// the StableHLO emitter to elect their catalogs from —
    /// introspection siblings of `describe`.
    pub(crate) fn candidate_pool(&self) -> &Candidates {
        &self.candidates
    }

    /// Returns every closed pattern candidate as data, in priority
    /// order: the posture-blind pool every consumer elects from.
    ///
    /// A candidate here says "this group has the shape"; whether a
    /// run fuses it is the home consumer's election
    /// ([`Plan::patterns`]), and whether emission raises it is the
    /// emitter's — same pool, per-consumer repertoires.
    pub fn candidates(&self) -> Vec<PatternMatch> {
        self.candidates
            .iter()
            .map(|candidate| self.pattern_match(candidate))
            .collect()
    }

    /// Returns the home run's elected groups as data: what a forward
    /// run of this plan actually fuses, first-wins in priority order.
    /// Empty on engine-backward plans, whose memory contract forbids
    /// fusing.
    ///
    /// Every group whose interiors print `fused` in
    /// [`describe`](Plan::describe) appears here — the root keeps its
    /// own liveness label — so the human dump and the data agree by
    /// test.
    pub fn patterns(&self) -> Vec<PatternMatch> {
        let mut claimed = vec![false; self.len()];
        self.candidates
            .iter()
            .filter(|candidate| {
                let elected = matches!(
                    self.home.at(candidate.root),
                    Some(pattern) if pattern.kind() == candidate.pattern.kind()
                );
                let first = elected && !claimed[candidate.root];
                if first {
                    claimed[candidate.root] = true;
                }
                first
            })
            .map(|candidate| self.pattern_match(candidate))
            .collect::<Vec<_>>()
    }

    /// Builds the public form of one internal candidate.
    fn pattern_match(&self, candidate: &Candidate) -> PatternMatch {
        let mut indices: Vec<usize> = candidate
            .interiors
            .iter()
            .chain(candidate.named.iter())
            .copied()
            .chain([candidate.root])
            .collect();
        indices.sort_unstable();
        PatternMatch {
            kind: candidate.pattern.kind(),
            root: Symbol {
                origin: self.origin,
                id: ValueId(candidate.root),
            },
            nodes: indices
                .into_iter()
                .map(|index| Symbol {
                    origin: self.origin,
                    id: ValueId(index),
                })
                .collect(),
        }
    }

    /// Returns the home consumer's catalog: what a forward run fuses.
    pub(crate) fn home(&self) -> &Catalog {
        &self.home
    }

    /// Panics unless `parameters` was born from this plan's network
    /// and reaches every parameter slot the plan draws on: the
    /// kinship check of everything that reads state through a plan.
    pub(crate) fn assert_covered(&self, parameters: &Parameters<E>) {
        assert!(
            parameters.origin() == self.origin,
            "parameters belong to a different network"
        );
        assert!(
            parameters.len() >= self.parameter_slots,
            "parameters do not cover the plan's parameter slots; \
             carry them across a reopen with `Parameters::carried`"
        );
    }

    /// Simulates a run's live volume under `releases`, returning the
    /// peak and where it occurs, plus the retain-all total.
    fn live_story(&self, releases: &[SmallVec<[usize; 2]>]) -> (usize, usize, usize) {
        let mut live: usize = 0;
        let mut peak: usize = 0;
        let mut peak_at: usize = 0;
        let mut total: usize = 0;
        for (index, slots) in releases.iter().enumerate() {
            if !self.wanted[index] || self.home.interior(index) {
                continue;
            }
            let mut volume = self.structure.shapes[index].volume();
            // A group rooted here writes its named results back into
            // their slots, and their release points precede the
            // write-back, so they materialize now and stay live.
            if let Some(pattern) = self.home.at(index) {
                for slot in pattern.named() {
                    volume += self.structure.shapes[slot].volume();
                }
            }
            total += volume;
            live += volume;
            if live > peak {
                peak = live;
                peak_at = index;
            }
            for &slot in slots {
                // Unnamed fusion interiors were never counted live:
                // their slots hold placeholders from the start. Named
                // results release before the root writes them, so their
                // volumes never leave either way.
                if self.home.interior(slot) {
                    continue;
                }
                live -= self.structure.shapes[slot].volume();
            }
        }
        (peak, peak_at, total)
    }

    /// Returns the live volume, in elements, after every evaluated
    /// node under the analysis floor: the curve whose peak
    /// [`describe`](Plan::describe) reports as one number.
    pub fn live_series(&self) -> Vec<usize> {
        let mut live: usize = 0;
        let mut series = Vec::new();
        for (index, slots) in self.releases.iter().enumerate() {
            if !self.wanted[index] || self.home.interior(index) {
                continue;
            }
            live += self.structure.shapes[index].volume();
            // Named results materialize at their group's root and are
            // never released after it; see `live_story`.
            if let Some(pattern) = self.home.at(index) {
                for slot in pattern.named() {
                    live += self.structure.shapes[slot].volume();
                }
            }
            series.push(live);
            for &slot in slots {
                if self.home.interior(slot) {
                    continue;
                }
                live -= self.structure.shapes[slot].volume();
            }
        }
        series
    }

    /// Renders the plan's decisions: one line per evaluated node with
    /// its operation, shape, and liveness, then the summary — the
    /// memory and numerics postures the plan was made under, node and
    /// readable counts, the given nodes if the entry declared any
    /// (each prints as the `Input` it is in this plan), and the
    /// static live-volume story (in elements;
    /// constants and placeholders count as zero, so the figures are the
    /// plan's own accounting, not allocator truth). Engine-backward
    /// plans report their release *floor* — what the analysis could
    /// release — alongside the retain-all total a run actually holds.
    pub fn describe(&self) -> String {
        use std::fmt::Write;

        let mut lines = String::new();
        let mut released_after: Vec<Option<usize>> = vec![None; self.len()];
        for (index, releases) in self.releases.iter().enumerate() {
            for &slot in releases {
                released_after[slot] = Some(index);
            }
        }
        // Forward-only runs execute the analysis; engine-backward
        // runs hold everything, so the wording distinguishes what
        // happens from what the analysis licenses.
        let release_word = if self.backward {
            "releasable after"
        } else {
            "freed after"
        };

        let mut evaluated: usize = 0;
        for (index, &released) in released_after.iter().enumerate() {
            if !self.wanted[index] {
                continue;
            }
            evaluated += 1;
            // Readability wins over group membership: a readable slot
            // inside an elected group is a named result the group's
            // action writes back — materialized and readable, so it is
            // `kept` — while unnamed interiors are never readable by
            // the legality check and print `fused`.
            let liveness = if self.readable[index] {
                "kept".to_string()
            } else if self.home.interior(index) {
                "fused".to_string()
            } else {
                match released {
                    Some(consumer) => format!("{release_word} {consumer}"),
                    None => "retained".to_string(),
                }
            };
            writeln!(
                lines,
                "{:<52} {liveness}",
                self.structure.node_at(self.origin, index).spec_line(),
            )
            .expect("writing to a string cannot fail");
        }
        let mode = if self.backward { "retain" } else { "forward" };
        // The posture is part of what a plan is, and no other line of
        // the dump is certain to show it.
        let numerics = match self.numerics {
            Numerics::Exact => "exact",
            Numerics::Portable => "portable",
            Numerics::Fast => "fast",
        };
        writeln!(
            lines,
            "plan: {mode}, {numerics} numerics; {evaluated} of {} nodes evaluated, {} readable",
            self.len(),
            self.readable.iter().filter(|&&readable| readable).count(),
        )
        .expect("writing to a string cannot fail");
        if !self.givens.is_empty() {
            let nodes: Vec<String> = self
                .givens
                .iter()
                .map(|given| given.id.index().to_string())
                .collect();
            writeln!(lines, "given: nodes {}", nodes.join(", "))
                .expect("writing to a string cannot fail");
        }
        let groups = self.home().groups();
        if groups > 0 {
            writeln!(
                lines,
                "fused {groups} groups, {} nodes replaced",
                (0..self.len())
                    .filter(|&index| self.home.interior(index))
                    .count(),
            )
            .expect("writing to a string cannot fail");
        }
        let (floor, floor_at, total) = self.live_story(&self.releases);
        if self.backward {
            writeln!(
                lines,
                "live volume: retain-all {total}, release floor {floor} at node {floor_at}",
            )
            .expect("writing to a string cannot fail");
        } else {
            writeln!(
                lines,
                "live volume: peak {floor} elements at node {floor_at}, retain-all {total}",
            )
            .expect("writing to a string cannot fail");
        }
        lines
    }
}

impl<E: Element> Plan<E> {
    /// Runs the plan with parameter payloads read from `parameters`
    /// and `feeds` bound to declared inputs and givens for this run
    /// only, returning a run carrying the readable values.
    ///
    /// The plan is self-contained: it executes its own frozen columns
    /// and input defaults, so no network is borrowed — the state walks
    /// in per call, which is why one plan compiled once serves every
    /// training step and every what-if.
    ///
    /// Skipped and freed slots hold O(1) zero placeholders;
    /// [`Run::of`] answers only the plan's targets and keeps,
    /// and [`Run::backward`] only runs on training plans. Under
    /// [`Numerics::Exact`] the results of a plan run are bit-identical
    /// to the interpreter's: the plan changes what is stored, never
    /// what is computed. Under `Portable` and `Fast` they stay
    /// within the envelope of the interpreter's.
    ///
    /// # Panics
    /// Panics if `parameters` belongs to a different network or does
    /// not cover the plan's parameter slots, if a fed symbol does not
    /// name an input or a given inside the plan's prefix, if a fed
    /// payload's shape differs from the recorded shape, or if a given
    /// is not fed.
    pub fn forward(
        &self,
        parameters: &Parameters<E>,
        feeds: impl IntoIterator<Item = (Symbol, Tensor<E>)>,
    ) -> Run<E> {
        self.assert_covered(parameters);
        // The plan's numerics posture holds for the whole run: each
        // tensor operation reads it where it makes an offer and hands
        // it to the backend chain, which declines every task under
        // `Exact`. The guard restores the previous posture on any
        // exit.
        let _numerics = NumericsScope::enter(self.numerics);

        let inputs = bind_feeds(
            &self.structure,
            Kinship::over(self.origin, self.len()),
            "symbol is not allocated in the plan's graph prefix",
            &self.inputs,
            &self.givens,
            feeds,
        );

        let mut values: Vec<Tensor<E>> = Vec::with_capacity(self.len());
        for index in 0..self.len() {
            let value = if !self.wanted[index] || self.home.interior(index) {
                Tensor::counted(self.structure.shapes[index].clone(), 0)
            } else if let Some(fusion) = self.home.at(index).and_then(fusable) {
                // The fused call reads its sources directly; the chain
                // between them was never materialized. A multi-result
                // group writes its named results back into their
                // slots, so declared observability survives fusion.
                match fusion {
                    Fusion::Window(group) => group.apply(&values),
                    Fusion::Reduce(group) => group.apply(&values),
                    Fusion::BatchNorm(group) => {
                        let (output, mean, variance) = group.apply(&values);
                        values[group.mean] = mean;
                        values[group.variance] = variance;
                        output
                    }
                }
            } else {
                let op = self
                    .structure
                    .ops
                    .get(index)
                    .expect("plan columns are fixed");
                let links = self
                    .structure
                    .operands
                    .get(index)
                    .expect("plan columns are fixed");
                let operands: SmallVec<[&Tensor<E>; 2]> = links
                    .as_slice()
                    .iter()
                    .map(|link| &values[link.index()])
                    .collect();
                let value = op.forward(&operands, parameters.payloads(), inputs.payloads());
                // The same producing-node contract check the interpreter
                // run makes: the rule's output must carry the plan's
                // recorded shape for this slot.
                debug_assert_eq!(
                    value.shape(),
                    self.structure.shapes[index],
                    "operation output shape disagrees with the recorded shape at node {index}"
                );
                value
            };
            values.push(value);
            // Liveness: this node was the last consumer of these
            // slots, and the caller may not read them — a forward-only
            // run releases now; an engine run holds everything its
            // backward reads.
            if !self.backward {
                for &slot in &self.releases[index] {
                    values[slot] = Tensor::counted(self.structure.shapes[slot].clone(), 0);
                }
            }
        }

        let provenance = if self.backward {
            Provenance::Training {
                readable: Arc::clone(&self.readable),
            }
        } else {
            Provenance::Observed {
                readable: Arc::clone(&self.readable),
            }
        };
        Run::new(
            self.structure.clone(),
            self.origin,
            values,
            provenance,
            self.numerics,
        )
    }
}

impl<E: Element> Network<E> {
    /// Compiles a detached `entry` into a [`Plan`] whose runs execute
    /// under `numerics`: the late-binding twin of
    /// [`BoundEntry::lower`](crate::BoundEntry::lower), for entries
    /// stored across phases. A stored entry carries no posture, so
    /// the caller states it here, where the plan is made.
    ///
    /// Forward-only entries (never calling
    /// [`Entry::backward`](crate::Entry::backward())) free every
    /// non-readable buffer after its last consumer, so their runs
    /// refuse `backward`; recorded gradient symbols compile as
    /// ordinary roots.
    ///
    /// # Panics
    /// Panics if a root or observe does not resolve in this network,
    /// as [`Entry::given()`] documents for its givens, or if the
    /// entry combines a given computed value with
    /// [`Entry::backward()`].
    pub fn compile(&self, entry: Entry, numerics: Numerics) -> Plan<E> {
        Plan::new(self, &entry, numerics)
    }
}

#[cfg(test)]
#[path = "tests/plan_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/kind_tests.rs"]
mod kind_tests;
