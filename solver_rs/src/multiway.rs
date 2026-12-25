//! External-sampling Monte Carlo CFR+ for a postflop subgame.
//! Players arrive in postflop order. All chip deltas are relative to the query.
//! A deal has one sequence of *visible* buckets per seat, plus final ranks used
//! exclusively at showdown. No other private information enters a policy key.
use super::{ALLIN, BET, CALL, CHECK, FOLD, RAISE};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use std::collections::HashMap;

const N: usize = 9;
const A: usize = 12;
const EPS: f64 = 1e-7;
type Action = (u8, f64);
type Deal = Vec<([u32; 3], u32)>;
type Key = (u64, u32);
type Policy = [f64; A];

#[derive(Default)]
struct Info {
    regret: Policy,
    avg: Policy,
}
type Store = HashMap<Key, Info>;
// For off-policy rollouts only. Share average strategies at unseen histories
// with the same visible strength, action set, street and price band.
type Pool = HashMap<(usize, u32, usize, u8, bool, bool), Policy>;

#[derive(Clone, Copy)]
struct State {
    live: u16,
    pending: u16,
    acted: u16,
    actor: usize,
    street: usize,
    raises: u8,
    high: f64,
    increment: f64,
    bet: [f64; N],
    paid: [f64; N],
    path: u64,
}

struct Game {
    prizes: Option<super::prizes::Prizes>,
    n: usize,
    hero: usize,
    last: usize,
    initial: [f64; N],
    behind: [f64; N],
    pot: f64,
    dead: f64,
    fee: (f64, f64),
    root: Vec<Action>,
    raises: u8,
    wide: bool,
}

impl Game {
    fn available(&self, s: &State) -> u16 {
        let mut mask = s.live;
        for i in 0..self.n {
            if s.paid[i] + EPS >= self.behind[i] {
                mask &= !(1 << i);
            }
        }
        mask
    }

    fn group(
        &self,
        s: &State,
        hand: u32,
        actions: &[Action],
    ) -> (usize, u32, usize, u8, bool, bool) {
        let due = s.high - s.bet[s.actor];
        let pot = self.pot + s.paid.iter().sum::<f64>();
        let band = if due <= EPS {
            0
        } else if due < pot * 0.25 {
            1
        } else if due < pot * 0.5 {
            2
        } else {
            3
        };
        let shallow = self.behind[s.actor] - s.paid[s.actor] <= pot;
        (
            s.street,
            hand % 32,
            actions.len(),
            band,
            shallow,
            actions.last().unwrap().0 == ALLIN,
        )
    }

    fn actions(&self, s: &State) -> Vec<Action> {
        if s.path == 1 {
            return self.root.clone();
        }
        let i = s.actor;
        let due = s.high - s.bet[i];
        let cap = s.bet[i] + self.behind[i] - s.paid[i];
        let mut a = if due > EPS {
            vec![(FOLD, s.bet[i]), (CALL, cap.min(s.high))]
        } else {
            vec![(CHECK, s.bet[i])]
        };
        if cap <= s.high + EPS
            || (s.acted & (1 << i) != 0 && due + EPS < s.increment)
            || (s.high > EPS && s.raises >= self.raises)
        {
            return a;
        }
        let limit = (0..self.n)
            .filter(|&j| j != i && s.live & (1 << j) != 0)
            .map(|j| s.bet[j] + self.behind[j] - s.paid[j])
            .fold(0., f64::max);
        if limit <= s.high + EPS {
            return a;
        }
        let minimum = cap.min(s.high + s.increment);
        let pot = self.pot + s.paid.iter().sum::<f64>() + due;
        let mut add = |fraction: f64| {
            let to = (s.high + (pot * fraction * 10.).round() / 10.)
                .max(minimum)
                .min(cap);
            let to = if to >= cap * 0.8 {
                cap
            } else {
                to.min(limit.max(minimum))
            };
            if a.last().unwrap().1 + EPS < to {
                a.push((
                    if to >= cap - EPS {
                        ALLIN
                    } else if s.high > EPS {
                        RAISE
                    } else {
                        BET
                    },
                    to,
                ));
            }
        };
        if self.wide && s.high <= EPS {
            add(0.33);
        }
        add(0.75);
        if self.wide && s.high > EPS && s.street == 0 {
            add(1.25);
        }
        if cap - s.high <= pot * 1.5 {
            add(2.);
        }
        a
    }

    // Returns a terminal state with pending == 0, or the next decision.
    fn apply(&self, mut s: State, action: Action, index: usize) -> State {
        let i = s.actor;
        s.path = s
            .path
            .wrapping_mul(0x100000001b3)
            .wrapping_add(index as u64 + 1);
        s.pending &= !(1 << i);
        if action.0 == FOLD {
            s.live &= !(1 << i);
        } else {
            s.paid[i] += action.1 - s.bet[i];
            s.bet[i] = action.1;
            if action.1 > s.high + EPS {
                let inc = action.1 - s.high;
                if inc + EPS >= s.increment {
                    s.acted = 0;
                    s.increment = inc;
                }
                if s.high > EPS {
                    s.raises += 1;
                }
                s.high = action.1;
                s.pending = self.available(&s) & !(1 << i);
            }
        }
        s.acted |= 1 << i;
        if s.live.count_ones() == 1 {
            s.pending = 0;
            return s;
        }
        if s.pending == 0 {
            if s.street == self.last {
                return s;
            }
            let active = self.available(&s);
            if active.count_ones() < 2 {
                return s;
            }
            s.pending = active;
            s.actor = active.trailing_zeros() as usize;
            s.acted = 0;
            s.high = 0.;
            s.increment = 1.;
            s.bet = [0.; N];
            s.raises = 0;
            s.street += 1;
        } else {
            s.actor = (1..=self.n)
                .map(|k| (i + k) % self.n)
                .find(|j| s.pending & (1 << j) != 0)
                .unwrap();
        }
        s
    }

    fn payoff(&self, s: &State, d: &Deal, me: usize) -> f64 {
        if let Some(prizes) = &self.prizes {
            let mut final_stacks = [0.; N];
            let mut levels = [0.; N];
            for i in 0..self.n {
                final_stacks[i] = (self.behind[i] + self.chips(s, d, i)).max(0.);
                levels[i] = self.initial[i] + s.paid[i];
            }
            return prizes.parts(&final_stacks,&levels,s.live,d,me).iter().sum();
        }
        self.chips(s, d, me)
    }

    fn chips(&self, s: &State, d: &Deal, me: usize) -> f64 {
        // Match contributions layer by layer. The sole excess is a refund
        // even if the player won, so no rake is charged on it.
        let mut levels = [0.; N];
        for i in 0..self.n {
            levels[i] = self.initial[i] + s.paid[i];
        }
        let mut sorted = levels;
        sorted[..self.n].sort_unstable_by(f64::total_cmp);
        let excess = sorted[self.n - 1] - sorted[self.n - 2];
        let refund = if levels[me] == sorted[self.n - 1] {
            excess
        } else {
            0.
        };
        let cost = s.paid[me] - refund;
        if s.live & (1 << me) == 0 {
            return -cost;
        }
        let total = self.pot + s.paid.iter().sum::<f64>() - excess;
        let scale = 1. - (self.fee.0 * total).min(self.fee.1) / total.max(EPS);
        let mut prev = 0.;
        let mut amount = self.dead;
        let mut gain = 0.;
        // The common pot includes antes and any unassigned prior chips.
        for j in 0..self.n {
            let mut contenders = 0u16;
            if j == 0 {
                contenders = s.live;
            } else {
                let level = sorted[j - 1];
                if level <= prev {
                    continue;
                }
                amount = (level - prev) * ((self.n - j + 1) as f64);
                prev = level;
                for i in 0..self.n {
                    if levels[i] >= level {
                        contenders |= 1 << i;
                    }
                }
                contenders &= s.live;
                if contenders == 0 {
                    contenders = s.live;
                }
            }
            if amount == 0. || contenders & (1 << me) == 0 {
                continue;
            }
            let mut ties = 0;
            for i in 0..self.n {
                if contenders & (1 << i) == 0 {
                    continue;
                }
                if d[i].1 > d[me].1 {
                    ties = 0;
                    break;
                }
                if d[i].1 == d[me].1 {
                    ties += 1;
                }
            }
            if ties > 0 {
                gain += amount / ties as f64;
            }
        }
        gain * scale - cost
    }
}

fn policy(store: &Store, key: Key, n: usize, average: bool) -> Policy {
    let p = store
        .get(&key)
        .map(|v| if average { v.avg } else { v.regret })
        .unwrap_or([0.; A]);
    normalize(p, n)
}

fn normalize(mut p: Policy, n: usize) -> Policy {
    let total = p[..n].iter().sum::<f64>();
    for v in &mut p[..n] {
        *v = if total > 0. {
            *v / total
        } else {
            1. / n as f64
        };
    }
    p
}

fn draw(p: &Policy, n: usize, rng: &mut u64) -> usize {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let mut x = (*rng >> 11) as f64 / (1u64 << 53) as f64;
    for (j, &v) in p[..n].iter().enumerate() {
        x -= v;
        if x < 0. {
            return j;
        }
    }
    n - 1
}

struct Pass<'a> {
    g: &'a Game,
    me: usize,
    deal: &'a Deal,
    store: &'a mut Store,
    pool: &'a mut Pool,
    rng: &'a mut u64,
    weight: f64,
    truncated: bool,
    weighted: bool,
}
impl Pass<'_> {
    fn walk(&mut self, s: State, reach: f64, opp_ratio:f64, sample_reach:f64) -> f64 {
        if s.pending == 0 || (self.g.prizes.is_none() && s.live & (1 << self.me) == 0) {
            return self.g.payoff(&s, self.deal, self.me);
        }
        let key = (s.path, self.deal[s.actor].0[s.street]);
        let acts = self.g.actions(&s);
        let p = policy(self.store, key, acts.len(), false);
        if s.actor != self.me {
            // Fixed exploration gives positive inclusion even when current strategy is pure.
            let mut q=p;
            if self.weighted {for j in 0..acts.len(){q[j]=0.92*p[j]+0.08/(acts.len() as f64);}}
            let j=draw(&q,acts.len(),self.rng);
            let importance=if self.weighted {p[j]/q[j]} else {1.};
            return importance*self.walk(self.g.apply(s,acts[j],j),reach,opp_ratio*importance,
                if self.weighted {sample_reach*q[j]} else {1.});
        }
        let mut v = [0.; A];
        let mut mean = 0.;
        for (j, act) in acts.iter().enumerate() {
            v[j] = self.walk(self.g.apply(s, *act, j), reach*p[j],opp_ratio,sample_reach);
            mean += p[j] * v[j];
        }
        if s.path != 1 && reach > 0. {
            let pooled = self
                .pool
                .entry(self.g.group(&s, key.1, &acts))
                .or_insert([0.; A]);
            for j in 0..acts.len() {
                pooled[j] += self.weight * reach * p[j] / sample_reach;
            }
        }
        if self.store.len() >= 750_000 && !self.store.contains_key(&key) && s.path != 1 {
            self.truncated = true;
            return mean;
        }
        let info = self.store.entry(key).or_default();
        for j in 0..acts.len() {
            info.regret[j] = (info.regret[j] + opp_ratio*(v[j] - mean)).max(0.);
            info.avg[j] += self.weight * reach * p[j] / sample_reach;
        }
        mean
    }
}

type ResultData = (
    Vec<f64>,
    Vec<Vec<f64>>,
    usize,
    bool,
    usize,
    (usize, usize, usize),
);
#[pyclass]
pub struct PrizeReport { #[pyo3(get)] pub values:Vec<[f64;4]> }
#[pymethods]
impl PrizeReport {#[new] fn new()->Self{Self{values:Vec::new()}}}
#[pyfunction]
#[pyo3(signature=(seats,hero,pot,remaining,root,increment,raises,wide,fee,train,test,tournament=None,cancel=None,weighted=false,bounty_fraction=0.5,prize_report=None))]
#[allow(clippy::too_many_arguments)]
pub fn multiway(
    py: Python<'_>,
    seats: Vec<(f64, f64, f64, bool)>,
    hero: usize,
    pot: f64,
    remaining: usize,
    root: Vec<Action>,
    increment: f64,
    raises: u8,
    wide: bool,
    fee: (f64, f64),
    train: Vec<Deal>,
    test: Vec<Deal>,
    tournament: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    cancel: Option<PyRef<super::CancelFlag>>,
    weighted:bool,bounty_fraction:f64,prize_report:Option<PyRefMut<PrizeReport>>,
) -> PyResult<ResultData> {
    let stop=cancel.map(|x|x.stop.clone());super::check_stop(&stop)?;
    let n = seats.len();
    let money = |x: f64| x.is_finite() && x >= 0.;
    if !(2..=N).contains(&n)
        || hero >= n
        || remaining > 2
        || raises > 2
        || !money(pot)
        || pot == 0.
        || !money(increment)
        || increment < 1.
        || !money(fee.1)
        || !(0.0..1.0).contains(&fee.0)
        || root.is_empty()
        || root.len() > A
        || train.is_empty()
        || test.is_empty()
        || seats
            .iter()
            .any(|&(b, c, h, _)| !money(b) || !money(c) || !money(h))
        || train.iter().chain(test.iter()).any(|d| d.len() != n)
    {
        return Err(PyValueError::new_err("Invalid multiway configuration"));
    }
    if !(0.0..=1.0).contains(&bounty_fraction){return Err(PyValueError::new_err("Неверная доля баунти"));}
    let prizes = if let Some((payouts, initial, bounty)) = tournament {
        if payouts.is_empty()
            || payouts.len() > n
            || initial.len() != n
            || fee.0 != 0.
            || (!bounty.is_empty() && bounty.len() != n)
            || payouts.windows(2).any(|w| w[0] < w[1])
            || payouts
                .iter()
                .chain(&initial)
                .chain(&bounty)
                .any(|&v| !money(v))
        {
            return Err(PyValueError::new_err("Invalid tournament payouts"));
        }
        let mut p=super::prizes::Prizes::new(payouts,initial,bounty);p.fraction=bounty_fraction;Some(p)
    } else {
        None
    };
    let mut g = Game {
        prizes,
        n,
        hero,
        last: remaining,
        initial: [0.; N],
        behind: [0.; N],
        pot,
        dead: pot,
        fee,
        root,
        raises,
        wide,
    };
    let mut start = State {
        live: 0,
        pending: 1 << hero,
        acted: 0,
        actor: hero,
        street: 0,
        raises: 0,
        high: 0.,
        increment,
        bet: [0.; N],
        paid: [0.; N],
        path: 1,
    };
    for (i, &(prior, bet, stack, live)) in seats.iter().enumerate() {
        g.initial[i] = prior + bet;
        g.behind[i] = stack;
        g.dead -= g.initial[i];
        start.bet[i] = bet;
        if live {
            start.live |= 1 << i;
            start.high = start.high.max(bet);
        }
    }
    if g.dead < -1e-4
        || start.live & (1 << hero) == 0
        || g.behind[hero] <= 0.
        || start.live.count_ones() < 2
        || g.root.iter().any(|&(k, to)| {
            k > ALLIN
                || !money(to)
                || to < start.bet[hero] - EPS
                || to > start.bet[hero] + g.behind[hero] + EPS
        })
    {
        return Err(PyValueError::new_err("Invalid multiway contributions"));
    }
    g.dead = g.dead.max(0.);
    for i in 0..n {
        if g.available(&start) & (1 << i) == 0 || i == hero {
            continue;
        }
        if (start.high < EPS && i > hero) || start.bet[i] + EPS < start.high {
            start.pending |= 1 << i;
        }
        // Every positive postflop commitment is a previous action. A
        // short all-in can leave the bettor pending without reopening raises.
        if start.bet[i] > EPS {
            start.acted |= 1 << i;
        }
    }
    let splits:Vec<_>=(0..g.root.len()).map(|_|std::sync::Mutex::new([0.;4])).collect();
    let collect_prizes=prize_report.is_some() && g.prizes.is_some();
    let result=py.allow_threads(|| {
        let mut store = Store::new();
        let mut pool = Pool::new();
        let mut rng = 0x4221ac391b4u64;
        let mut truncated = false;
        let mut visits = 0;
        let bucket = test[0][hero].0[0];
        for (j, d) in train.iter().enumerate() {
            if super::stopped(&stop) {break;}
            if d[hero].0[0] == bucket {
                visits += 1;
            }
            for me in 0..n {
                if start.live & (1 << me) == 0 || g.behind[me] <= EPS {
                    continue;
                }
                let mut pass = Pass {
                    g: &g,
                    deal: d,
                    me,
                    store: &mut store,
                    pool: &mut pool,
                    rng: &mut rng,
                    weight: (j + 1) as f64,
                    truncated: false,weighted,
                };
                pass.walk(start,1.,1.,1.);
                truncated |= pass.truncated;
            }
        }
        let freq = policy(&store, (start.path, bucket), g.root.len(), true);
        // Out-of-sample action values under the frozen average profile.
        let rows: Vec<_> = test
            .par_iter()
            .enumerate()
            .map(|(j, d)| {
                let mut counts = [0usize; 3];
                if super::stopped(&stop) {return (Vec::new(),counts);}
                let values: Vec<_> = g
                    .root
                    .iter()
                    .enumerate()
                    .map(|(k, &action)| {
                        let mut r = 0x96a712f3u64.wrapping_mul(j as u64 + 1) ^ 0x61bf332c325d;
                        let mut s = g.apply(start, action, k);
                        while s.pending != 0 && (g.prizes.is_some() || s.live & (1 << g.hero) != 0)
                        {
                            let acts = g.actions(&s);
                            let key = (s.path, d[s.actor].0[s.street]);
                            let n = acts.len();
                            let p = if let Some(info) = store
                                .get(&key)
                                .filter(|v| v.avg[..n].iter().any(|&x| x > 0.))
                            {
                                counts[0] += 1;
                                normalize(info.avg, n)
                            } else if let Some(&v) = pool.get(&g.group(&s, key.1, &acts)) {
                                counts[1] += 1;
                                normalize(v, n)
                            } else {
                                counts[2] += 1;
                                // No matching history or aggregate. Check or call to
                                // showdown instead of manufacturing random folds/raises.
                                let mut passive = [0.; A];
                                passive[usize::from(acts[0].0 == FOLD)] = 1.;
                                passive
                            };
                            let a = draw(&p, acts.len(), &mut r);
                            s = g.apply(s, acts[a], a);
                        }
                        if collect_prizes {
                            let mut stacks=[0.;N];let mut levels=[0.;N];for i in 0..g.n {stacks[i]=(g.behind[i]+g.chips(&s,d,i)).max(0.);levels[i]=g.initial[i]+s.paid[i];}
                            let p=g.prizes.as_ref().unwrap().parts(&stacks,&levels,s.live,d,g.hero);let mut sum=splits[k].lock().unwrap();sum[0]+=g.chips(&s,d,g.hero);for j in 0..3{sum[j+1]+=p[j];}p.iter().sum()
                        }else{g.payoff(&s,d,g.hero)}
                    })
                    .collect();
                (values, counts)
            })
            .collect();
        let mut totals = [0; 3];
        let values = rows
            .into_iter()
            .map(|(row, counts)| {
                for j in 0..3 {
                    totals[j] += counts[j];
                }
                row
            })
            .collect();
        (
            freq[..g.root.len()].to_vec(),
            values,
            store.len(),
            truncated,
            visits,
            (totals[0], totals[1], totals[2]),
        )
    });
    super::check_stop(&stop)?;
    if let Some(mut out)=prize_report {out.values=splits.iter().map(|m|m.lock().unwrap().map(|x|x/(test.len() as f64))).collect();}
    Ok(result)
}

/// Auditable terminal payoffs using the very same function as every MCCFR rollout.
#[pyfunction]
pub fn audit_terminal(initial: Vec<f64>, paid: Vec<f64>, active: Vec<bool>, ranks: Vec<u32>, dead:f64,fee:(f64,f64))->PyResult<Vec<f64>> {
    let n=initial.len();
    if !(2..=N).contains(&n)||paid.len()!=n||active.len()!=n||ranks.len()!=n||!active.iter().any(|b|*b)
      ||initial.iter().chain(&paid).chain([&dead,&fee.0,&fee.1]).any(|x|!x.is_finite()||*x<0.)||fee.0>1. {
        return Err(PyValueError::new_err("Неверные финальные вклады"));
    }
    let mut g=Game{prizes:None,n,hero:0,last:0,initial:[0.;N],behind:[0.;N],pot:dead+initial.iter().sum::<f64>(),dead,fee,root:vec![],raises:0,wide:false};
    let mut s=State{live:0,pending:0,acted:0,actor:0,street:0,raises:0,high:0.,increment:1.,bet:[0.;N],paid:[0.;N],path:1};
    for i in 0..n {g.initial[i]=initial[i];s.paid[i]=paid[i];if active[i]{s.live|=1<<i;}}
    let d:Deal=ranks.into_iter().map(|rank|([0;3],rank)).collect();
    Ok((0..n).map(|i|g.payoff(&s,&d,i)).collect())
}
