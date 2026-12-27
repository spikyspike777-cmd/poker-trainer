//! Exact showdown control variate for the sampled flop tree.
//! Equity deviations are measured from a split pot, with zero contribution
//! for blocked deals. Postflop betting still uses sampled continuations.
use super::{has, Deal, Next, Show};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;

#[pyfunction]
pub fn flop_edges(py: Python<'_>, left: Vec<Vec<u32>>, right: Vec<Vec<u32>>) -> PyResult<Vec<f64>> {
    if left.is_empty() || right.is_empty() || left.iter().chain(&right).any(|h| h.len() != 1176) {
        return Err(PyValueError::new_err(
            "Expected C(49,2) rank entries per holding",
        ));
    }
    Ok(py.allow_threads(|| {
        let mut result = vec![0.; left.len() * right.len()];
        result
            .par_chunks_mut(right.len())
            .zip(&left)
            .for_each(|(row, x)| {
                for (dst, y) in row.iter_mut().zip(&right) {
                    let mut net = 0i32;
                    for (&a, &b) in x.iter().zip(y) {
                        let valid = i32::from(a != 0 && b != 0);
                        net += valid * (i32::from(a > b) - i32::from(a < b));
                    }
                    // 45 choose 2 possible boards once both hands are fixed.
                    *dst = net as f64 / 1980.;
                }
            });
        result
    }))
}

/// Full 48-river ranks for each sampled turn, arranged as [hand][turn * 48 + river].
pub(super) type TurnRanks = (Vec<Vec<u32>>, Vec<Vec<u32>>);

pub(super) struct Control {
    exact: [Vec<f64>; 2],
    residual: [Vec<f64>; 2],
    // Integer residuals use only four bytes per turn and hand pair (both
    // orientations). No copying across histories that reach this turn.
    turns: Vec<[Vec<i16>; 2]>,
    divisor: f64,
}

impl Control {
    pub fn conditional(&self) -> bool {
        !self.turns.is_empty()
    }

    pub fn new(
        mut edge: Vec<f64>,
        hands: &[Vec<(u8, u8)>; 2],
        sample: &[Show],
        deals: &[Deal],
        ranks: Option<&TurnRanks>,
    ) -> Self {
        let weight = deals[0].weight * deals[1].weight;
        let rivers = deals[1].cards.len();
        let count = if ranks.is_some() {
            deals[0].cards.len()
        } else {
            0
        };
        let n = hands[1].len();
        let m = hands[0].len();
        let mut residual = vec![0.; edge.len()];
        let mut turns: Vec<_> = (0..count)
            .map(|_| [vec![0i16; n * m], vec![0i16; n * m]])
            .collect();
        let score =
            |a: u32, b: u32| i32::from(a != 0 && b != 0) * (i32::from(a > b) - i32::from(a < b));
        for (i, &h) in hands[0].iter().enumerate() {
            for (j, &g) in hands[1].iter().enumerate() {
                let k = i * n + j;
                if has(g, h.0) || has(g, h.1) {
                    edge[k] = 0.;
                    continue;
                }
                if let Some((left, right)) = ranks {
                    // Decompose showdown into conditional turn equity plus
                    // the sampled value of future betting. Correct the flop
                    // against the conditional values, never the raw sample twice.
                    let mut net = 0;
                    for (t, map) in turns.iter_mut().enumerate() {
                        let start = 48 * t;
                        let full: i32 = left[i][start..start + 48]
                            .iter()
                            .zip(&right[j][start..start + 48])
                            .map(|(&a, &b)| score(a, b))
                            .sum();
                        let partial: i32 = deals[t + 1]
                            .next
                            .iter()
                            .map(|next| {
                                let Next::Show(id) = *next else {
                                    unreachable!()
                                };
                                let sh = &sample[id];
                                score(sh.strength[0][i], sh.strength[1][j])
                            })
                            .sum();
                        // Among 48 public rivers, 44 survive two holdings.
                        // Subtract the sampled equity from full equity in
                        // units of 1 / (2 * 44 * rivers). Fits in an i16.
                        let delta = (full * rivers as i32 - partial * 48) as i16;
                        map[0][i * n + j] = delta;
                        map[1][j * m + i] = -delta;
                        net += full;
                    }
                    residual[k] = edge[k] - net as f64 * deals[0].weight / 88.;
                } else {
                    let net: i32 = sample
                        .iter()
                        .map(|sh| score(sh.strength[0][i], sh.strength[1][j]))
                        .sum();
                    residual[k] = edge[k] - net as f64 * weight * 0.5;
                }
            }
        }
        let transpose = |row: &Vec<f64>| (0..n * m).map(|k| -row[(k % m) * n + k / m]).collect();
        Self {
            turns,
            divisor: 88. * rivers as f64,
            exact: [transpose(&edge), edge],
            residual: [transpose(&residual), residual],
        }
    }

    pub fn add_turn(&self, d: usize, out: &mut [f64], seat: usize, reach: &[f64], net: f64) {
        if let Some(rows) = self.turns.get(d - 1) {
            let scale = net / self.divisor;
            if reach.len() >= 64 {
                // In wide ranges many hands cannot reach this line. Stream
                // only active opponent rows of the negated transpose. The
                // inner loop has independent lanes, unlike the dot product.
                let mut sums = vec![0.; out.len()];
                for (&r, row) in reach.iter().zip(rows[1 - seat].chunks_exact(out.len())) {
                    if r == 0. {
                        continue;
                    }
                    for (dst, &x) in sums.iter_mut().zip(row) {
                        *dst -= r * x as f64;
                    }
                }
                for (u, v) in out.iter_mut().zip(sums) {
                    *u += scale * v;
                }
                return;
            }
            for (u, row) in out.iter_mut().zip(rows[seat].chunks_exact(reach.len())) {
                *u += scale
                    * row
                        .iter()
                        .zip(reach)
                        .map(|(&v, r)| v as f64 * r)
                        .sum::<f64>();
            }
        }
    }

    pub fn add(&self, out: &mut [f64], seat: usize, reach: &[f64], pot: f64, terminal: bool) {
        let map = if terminal {
            &self.exact
        } else {
            &self.residual
        };
        for (u, row) in out.iter_mut().zip(map[1 - seat].chunks_exact(reach.len())) {
            *u += pot * row.iter().zip(reach).map(|(v, r)| v * r).sum::<f64>();
        }
    }
}

pub(super) fn check_ranks(
    ranks: &TurnRanks,
    deals: &[Deal],
    n: [usize; 2],
    shows: usize,
) -> PyResult<()> {
    let count = deals[0].cards.len();
    let k = deals[1].cards.len();
    if !(1..=49).contains(&count)
        || !(1..=48).contains(&k)
        || ranks.0.len() != n[0]
        || ranks.1.len() != n[1]
        || ranks
            .0
            .iter()
            .chain(&ranks.1)
            .any(|h| h.len() != count * 48)
        || deals.len() != count + 1
        || deals[0].next.len() != count
        || !deals[0].weight.is_finite()
        || (deals[0].weight - 49. / (45. * count as f64)).abs() > 1e-10
        || deals[0]
            .next
            .iter()
            .enumerate()
            .any(|(i, x)| !matches!(x,Next::Deal(d) if *d==i+1))
        || deals[1..].iter().any(|d| {
            d.cards.len() != k
                || d.next.len() != k
                || !d.weight.is_finite()
                || (d.weight - 48. / (44. * k as f64)).abs() > 1e-10
                || d.next
                    .iter()
                    .any(|nx| !matches!(nx,Next::Show(i) if *i<shows))
        })
    {
        return Err(PyValueError::new_err(
            "Invalid conditional river ranks or deal layout",
        ));
    }
    Ok(())
}
