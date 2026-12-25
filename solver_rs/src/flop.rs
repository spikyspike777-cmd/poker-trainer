//! Exact showdown control variate for the sampled flop tree.
//! Equity deviations are measured from a split pot, with zero contribution
//! for blocked deals. Postflop betting still uses sampled continuations.
use super::{has, Show};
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

pub(super) struct Control {
    exact: [Vec<f64>; 2],
    residual: [Vec<f64>; 2],
}

impl Control {
    pub fn new(
        mut edge: Vec<f64>,
        hands: &[Vec<(u8, u8)>; 2],
        sample: &[Show],
        weight: f64,
    ) -> Self {
        let n = hands[1].len();
        let m = hands[0].len();
        let mut residual = vec![0.; edge.len()];
        for (i, &h) in hands[0].iter().enumerate() {
            for (j, &g) in hands[1].iter().enumerate() {
                let k = i * n + j;
                if has(g, h.0) || has(g, h.1) {
                    edge[k] = 0.;
                    continue;
                }
                let mut net = 0i32;
                for show in sample {
                    let a = show.strength[0][i];
                    let b = show.strength[1][j];
                    if a != 0 && b != 0 {
                        net += i32::from(a > b) - i32::from(a < b);
                    }
                }
                residual[k] = edge[k] - net as f64 * weight * 0.5;
            }
        }
        let transpose = |row: &Vec<f64>| (0..n * m).map(|k| -row[(k % m) * n + k / m]).collect();
        Self {
            exact: [transpose(&edge), edge],
            residual: [transpose(&residual), residual],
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
