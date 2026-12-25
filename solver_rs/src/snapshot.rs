//! Store only solved probabilities on the current street. Later cards have
//! their own subgames. Never reuse a snapshot for a changed betting tree.
use super::{build, strategy, Cfg, Kind, Node, Street, BET};
use pyo3::prelude::*;

#[pyclass]
#[derive(Default)]
pub(super) struct Snapshot {
    nodes: Vec<Node>,
    policy: Vec<Vec<f64>>,
    weights: [Vec<f64>; 2],
    pot: f64,
    stack: f64,
    sizes: Vec<f64>,
    lead: bool,
    max_raises: u8,
    raises: Vec<f64>,
    multiplier: f64,
}

impl Snapshot {
    pub fn record(
        &mut self,
        root: &Street,
        weights: [&[f64]; 2],
        sizes: &[f64],
        lead: bool,
        max_raises: u8,
        raises: &[f64],
        multiplier: f64,
    ) {
        self.nodes = root.tree.nodes.clone();
        self.pot = root.tree.pot;
        self.stack = root.tree.stack;
        self.lead = lead;
        self.max_raises = max_raises;
        self.raises = raises.to_vec();
        self.multiplier = multiplier;
        self.sizes = sizes.to_vec();
        self.weights = weights.map(|w| w.to_vec());
        self.policy = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                if node.kind == Kind::Decision {
                    strategy(
                        &root.store,
                        i,
                        weights[node.player].len(),
                        node.acts.len(),
                        true,
                    )
                } else {
                    Vec::new()
                }
            })
            .collect();
    }
}

#[pymethods]
impl Snapshot {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Most frequent actual bet after a check, weighted by the
    /// opponent range after removing the known hero cards.
    fn next_bet(&self, live: Vec<bool>) -> Option<f64> {
        if self.nodes.is_empty() || live.len() != self.weights[1].len() {
            return None;
        }
        let idx = self.nodes[0].children[0];
        let node = &self.nodes[idx];
        let na = node.acts.len();
        if na <= 1 || node.player != 1 {
            return None;
        }
        let mut best = 0.;
        let mut bet = None;
        for (a, &(_, to)) in node.acts.iter().enumerate().skip(1) {
            let mass: f64 = self.weights[1]
                .iter()
                .enumerate()
                .filter(|(i, _)| live[*i])
                .map(|(i, w)| w * self.policy[idx][i * na + a])
                .sum();
            if mass > best {
                best = mass;
                bet = Some(to);
            }
        }
        bet
    }

    fn reach(&self, path: Vec<(u8, f64)>) -> Option<(Vec<f64>, Vec<f64>)> {
        if self.nodes.is_empty() || path.len() > 64 {
            return None;
        }
        let observed: Vec<_> = path
            .iter()
            .filter(|(k, _)| *k >= BET)
            .map(|p| p.1)
            .collect();
        let mut last = 0.;
        let mut min = 0.;
        for &v in &observed {
            if !v.is_finite()
                || v <= last
                || v > self.stack + 1e-8
                || (v < self.stack - 1e-8 && v - last < min - 1e-8)
            {
                return None;
            }
            min = v - last;
            last = v;
        }
        let tree = build(
            self.pot,
            self.stack,
            &self.sizes,
            observed.first().copied().unwrap_or(0.),
            self.lead,
            &Cfg {
                raise_mult: self.multiplier,
                max_raises: self.max_raises,
                observed: &observed,
                raises: &self.raises,
                requested: None,
                focus:(0,0.,0.), alternatives:&[],
            },
        );
        if tree.nodes.len() != self.nodes.len()
            || tree.nodes.iter().zip(&self.nodes).any(|(x, y)| {
                x.kind != y.kind
                    || x.player != y.player
                    || x.acts != y.acts
                    || x.children != y.children
                    || x.c != y.c
            })
        {
            return None;
        }
        let mut reach = self.weights.clone();
        let mut at = 0;
        for (k, v) in path {
            let node = &self.nodes[at];
            let j = node.acts.iter().position(|&(a, x)| {
                if k >= BET {
                    a >= BET && (x - v).abs() < 1e-8
                } else {
                    k == a
                }
            })?;
            for (p, row) in reach[node.player]
                .iter_mut()
                .zip(self.policy[at].chunks_exact(node.acts.len()))
            {
                *p *= row[j];
            }
            at = node.children[j];
        }
        let [a, b] = reach;
        Some((a, b))
    }
}
