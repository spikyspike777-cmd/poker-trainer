//! Решает споты из JSON (stdin) открытым солвером postflop-solver и печатает JSON (stdout):
//! стратегию и EV всех рук в корне (ход игрока без позиции) и после его чека (ход игрока в позиции).
use postflop_solver::*;
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::time::Instant;

#[derive(Deserialize)]
struct Spot {
    board: Vec<u8>,          // 3, 4 или 5 карт, номер = ранг*4 + масть
    oop: Vec<(u8, u8)>,
    ip: Vec<(u8, u8)>,
    w_oop: Vec<f32>,
    w_ip: Vec<f32>,
    pot: f64,                // в bb
    stack: f64,
    street_sizes: String,    // например "33%,75%"
    river_sizes: String,     // для спотов тёрна
    #[serde(default)]
    raises: String,
    #[serde(default)] audit: bool,
    #[serde(default)] tree_only: bool,
    #[serde(default)] audit_caps: bool,
    #[serde(default)] memory_limit_bytes: u64,
    #[serde(default)] future_raises: String,
    #[serde(default)] rake_pct: f64,
    #[serde(default)] cap_bb: f64,
    #[serde(default)] add_allin: f64,
    #[serde(default)] probe: Vec<(String, f64)>,
    max_iters: u32,
    target_pct: f32,         // целевая эксплуатируемость, % банка
}

#[derive(Serialize)]
struct NodeOut {
    actions: Vec<(String, f64)>,
    reach: Vec<f32>,
    weights: Vec<f32>,
    paid: f64,
    hands: Vec<(u8, u8)>,
    strategy: Vec<Vec<f32>>, // [действие][рука]
    ev: Vec<Vec<f32>>,       // [действие][рука], bb
}

#[derive(Serialize)]
struct Out {
    exploitability_bb: f32,
    seconds: f64,
    oop: NodeOut,
    ip: Option<NodeOut>,
}

const SCALE: f64 = 100.0;

fn node(game: &mut PostFlopGame) -> NodeOut {
    game.cache_normalized_weights();
    let p = game.current_player();
    let hands = game.private_cards(p).to_vec();
    let n = hands.len();
    let acts = game.available_actions();
    let strat = game.strategy();
    let ev = game.expected_values_detail(p);
    NodeOut {
        paid: game.total_bet_amount()[p] as f64 / SCALE,
        reach: game.normalized_weights(p).to_vec(),
        weights: game.weights(p).to_vec(),
        actions: acts.iter().map(name).collect(),
        hands,
        strategy: (0..acts.len()).map(|a| strat[a * n..(a + 1) * n].to_vec()).collect(),
        ev: (0..acts.len()).map(|a| ev[a * n..(a + 1) * n].iter().map(|v| v / SCALE as f32).collect()).collect(),
    }
}

fn name(a: &Action) -> (String, f64) {
    match a {
        Action::Fold => ("fold".to_string(), 0.0),
        Action::Check => ("check".to_string(), 0.0),
        Action::Call => ("call".to_string(), 0.0),
        Action::Bet(x) => ("bet".to_string(), *x as f64 / SCALE),
        Action::Raise(x) => ("raise".to_string(), *x as f64 / SCALE),
        Action::AllIn(x) => ("allin".to_string(), *x as f64 / SCALE),
        _ => ("?".to_string(), 0.0),
    }
}

// ActionTree is board-independent at our fixed sizes. Traversing the real
// builder once per betting history checks all future streets, without replacing
// the independent solver with a Python reimplementation of its rules.
fn edges(tree: &mut ActionTree, path: String, out: &mut std::collections::BTreeMap<String,Vec<String>>) {
    if tree.is_terminal_node() {return}
    let acts = tree.available_actions().to_vec();
    let labels:Vec<_> = acts.iter().map(|a| {let (k,v)=name(a);format!("{k}:{:.0}", v * SCALE)}).collect();
    let prefix = if tree.is_chance_node() {format!("{path}/next")} else {path};
    out.insert(prefix.clone(),labels.clone());
    for (a,l) in acts.iter().zip(labels) {
        tree.play(*a).unwrap(); edges(tree,format!("{prefix}/{l}"),out); tree.undo().unwrap();
    }
}

// The benchmark policy permits one 3x raise on the starting street and no
// further raises. Imported action-tree defaults may otherwise make unlimited
// 3x re-raises and add extra shoves. Do not copy edges from the native engine.
fn apply_audit_caps(tree: &mut ActionTree, street: u8, previous: i32, raises: u8, stack: i32) {
    if tree.is_terminal_node() {return}
    let next=tree.is_chance_node();
    let (street,previous,raises,stack)=if next {(street+1,0,0,stack-previous)}else{(street,previous,raises,stack)};
    let acts=tree.available_actions().to_vec();
    if previous>0 {
        let target=if 3.0*previous as f64>0.6*stack as f64 {stack}else{3*previous};
        for a in &acts {
            let aggressive=matches!(a,Action::Raise(_)|Action::AllIn(_));
            let amount=match a {Action::Raise(x)|Action::AllIn(x)=>*x,_=>0};
            if aggressive && (street!=0 || raises>0 || amount!=target) {tree.remove_action(*a).unwrap()}
        }
    }
    for a in tree.available_actions().to_vec() {
        let (p,r)=match a {Action::Bet(x)=>(x,0),Action::Raise(x)|Action::AllIn(x)=>(x,raises+1),
                          Action::Call=>(previous,raises),_=>(0,0)};
        tree.play(a).unwrap();apply_audit_caps(tree,street,p,r,stack);tree.undo().unwrap();
    }
}

fn solve_spot(s: &Spot) -> serde_json::Value {
    let range = |h: &Vec<(u8, u8)>, w: &Vec<f32>| Range::from_hands_weights(h, w).unwrap();
    let flop = s.board.len() == 3;
    let river = s.board.len() == 5;
    let card_config = CardConfig {
        range: [range(&s.oop, &s.w_oop), range(&s.ip, &s.w_ip)],
        flop: [s.board[0], s.board[1], s.board[2]],
        turn: if flop { NOT_DEALT } else { s.board[3] },
        river: if river { s.board[4] } else { NOT_DEALT },
    };
    let sizes = |b: &str| BetSizeOptions::try_from((b, "")).unwrap();     // без рейзов — как в нашем дереве сравнения
    let street = BetSizeOptions::try_from((s.street_sizes.as_str(), s.raises.as_str())).unwrap();
    let rv = BetSizeOptions::try_from((s.river_sizes.as_str(), s.future_raises.as_str())).unwrap();
    let none = sizes("");
    let tree_config = TreeConfig {
        initial_state: if river { BoardState::River } else if flop { BoardState::Flop } else { BoardState::Turn },
        starting_pot: (s.pot * SCALE).round() as i32,
        effective_stack: (s.stack * SCALE).round() as i32,
        rake_rate: s.rake_pct / 100.0,
        rake_cap: s.cap_bb * SCALE,
        flop_bet_sizes: if flop { [street.clone(), street.clone()] } else { [none.clone(), none.clone()] },
        turn_bet_sizes: if flop { [rv.clone(), rv.clone()] } else if river { [none.clone(), none.clone()] } else { [street.clone(), street.clone()] },
        river_bet_sizes: if river { [street.clone(), street.clone()] } else { [rv.clone(), rv.clone()] },
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: s.add_allin,
        force_allin_threshold: 0.0,
        merging_threshold: 0.0,
    };
    let mut tree = ActionTree::new(tree_config).unwrap();
    if s.audit_caps {apply_audit_caps(&mut tree,0,0,0,(s.stack*SCALE).round() as i32);}
    let mut topology = std::collections::BTreeMap::new();
    if s.audit || s.tree_only {edges(&mut tree, String::from("root"), &mut topology);}
    if s.tree_only {return serde_json::json!({"tree":topology})}
    let mut game = PostFlopGame::with_config(card_config, tree).unwrap();
    let estimate=game.memory_usage().0;
    if s.memory_limit_bytes>0 && estimate>s.memory_limit_bytes {
        return serde_json::json!({"skip":"reference estimated memory exceeds configured limit", "reference_alloc_bytes":estimate});
    }
    game.allocate_memory(false);
    let t = Instant::now();
    let target = (s.pot * SCALE) as f32 * s.target_pct / 100.0;
    let expl = solve(&mut game, s.max_iters, target, false);
    let seconds = t.elapsed().as_secs_f64();
    let oop = node(&mut game);
    let ip = if oop.actions[0].0 == "check" {
        game.play(0);
        Some(node(&mut game))
    } else {
        None
    };
    let mut result = serde_json::to_value(Out { exploitability_bb: expl / SCALE as f32, seconds, oop, ip }).unwrap();
    if s.audit {
        game.back_to_root();
        let mut reached=true;
        for (k,v) in &s.probe {
            let at=game.available_actions().iter().position(|a| {let (kind,to)=name(a); kind==*k && (to-v).abs()<0.00001});
            if let Some(i)=at {game.play(i)} else {reached=false;break}
        }
        result["tree"]=serde_json::json!(topology);
        if reached && !game.is_terminal_node() && !game.is_chance_node() {
            result["probe"]=serde_json::to_value(node(&mut game)).unwrap();
        }
        result["reference_alloc_bytes"]=serde_json::json!(game.memory_usage().0);
    }
    result
}

fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let spots: Vec<Spot> = serde_json::from_str(&input).unwrap();
    let outs: Vec<_> = spots.iter().map(solve_spot).collect();
    println!("{}", serde_json::to_string(&outs).unwrap());
}
