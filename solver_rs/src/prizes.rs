//! Tournament utility of a terminal chip allocation. Chip EV is never
//! converted to payout EV by applying ICM to a mean stack.
use std::collections::HashMap;
use std::sync::Mutex;
const N: usize = 9;
const EPS: f64 = 1e-7;
type Stacks = [f64; N];

pub(super) struct Prizes {
    payouts: Vec<f64>,
    starting: Vec<f64>,
    bounty: Vec<f64>,
    pub fraction:f64,
    cache: Mutex<HashMap<[u64; N], f64>>,
}

impl Prizes {
    pub fn new(payouts: Vec<f64>, starting: Vec<f64>, bounty: Vec<f64>) -> Self {
        Self {
            payouts,
            starting,
            bounty,fraction:0.5,
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn icm(&self, stacks: &Stacks, me: usize) -> f64 {
        let n = self.starting.len();
        if stacks[me] <= EPS {
            let mut ahead = 0;
            let mut tied = 0;
            for i in 0..n {
                if stacks[i] > EPS || self.starting[i] > self.starting[me] + EPS {
                    ahead += 1;
                } else if (self.starting[i] - self.starting[me]).abs() <= EPS {
                    tied += 1;
                }
            }
            return self.payouts.iter().skip(ahead).take(tied).sum::<f64>() / tied as f64;
        }
        let mut x = *stacks;
        x.swap(0, me);
        x[1..n].sort_unstable_by(f64::total_cmp);
        let key = x.map(f64::to_bits);
        if n > 3 {
            if let Some(value) = self.cache.lock().unwrap().get(&key) {
                return *value;
            }
        }
        let total = x.iter().sum::<f64>();
        // Probability that exactly the subset of opponents in mask
        // filled the earlier places, in any order.
        let mut p = [0.; 1 << (N - 1)];
        p[0] = 1.;
        let mut ev = 0.;
        for mask in 0usize..(1 << (n - 1)) {
            let rank = mask.count_ones() as usize;
            if p[mask] == 0. || rank >= self.payouts.len() {
                continue;
            }
            let used = (1..n)
                .filter(|i| mask & (1 << (i - 1)) != 0)
                .map(|i| x[i])
                .sum::<f64>();
            let factor = p[mask] / (total - used).max(x[0]);
            ev += factor * x[0] * self.payouts[rank];
            if rank + 1 < self.payouts.len() {
                for i in 1..n {
                    let bit = 1 << (i - 1);
                    if mask & bit == 0 && x[i] > EPS {
                        p[mask | bit] += factor * x[i];
                    }
                }
            }
        }
        if n > 3 {
            let mut cache = self.cache.lock().unwrap();
            if cache.len() < 100_000 {
                cache.insert(key, ev);
            }
        }
        ev
    }

    pub fn parts(
        &self,
        stacks: &Stacks,
        levels: &Stacks,
        live: u16,
        scores: &[([u32; 3], u32)],
        me: usize,
    ) -> [f64;3] {
        let ev=self.icm(stacks,me);
        if self.bounty.is_empty() || stacks[me] <= EPS {
            return [ev,0.,0.];
        }
        let mut direct = 0.;
        let mut future = self.bounty.iter().sum::<f64>();
        for (i, &prize) in self.bounty.iter().enumerate() {
            // The BB may be all-in from the ante alone. In that case the
            // common pot is the last eligible layer, even at level zero.
            if stacks[i] > EPS || prize == 0. || live & (1 << i) == 0 {
                continue;
            }
            // The knockout belongs to the winner(s) of the last layer in
            // which the eliminated player was eligible.
            let eligible = |&j: &usize| j!=i && stacks[j]>EPS && live & (1 << j) != 0 && levels[j] + EPS >= levels[i];
            let best = (0..scores.len())
                .filter(eligible)
                .map(|j| scores[j].1)
                .max();
            if let Some(rank) = best {
                let won = |&j: &usize| eligible(&j) && scores[j].1 == rank;
                let split = (0..scores.len()).filter(won).count();
                future -= prize * self.fraction;
                if won(&me) {
                    direct += prize * self.fraction / split as f64;
                }
            }
        }
        [ev,direct,future * stacks[me] / stacks.iter().sum::<f64>()]
    }
}
