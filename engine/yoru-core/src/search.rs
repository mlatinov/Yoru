//! Iterative deepening alpha-beta with quiescence search.
use crate::eval::Evaluator;
use crate::position::{legal_moves, Position};
use crate::see::{is_capture, see, VALUE};
use crate::tt::{pack, unpack, Bound, Table};
use cozy_chess::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const MATE: i32 = 30000;
/// Scores beyond this are mates.
pub const MATE_BOUND: i32 = MATE - 256;
const INF: i32 = 31000;
pub const MAX_PLY: usize = 120;

/// Each selective part can be switched off, for testing one at a time.
#[derive(Clone, Copy, Debug)]
pub struct Features {
    pub tt: bool,
    pub null_move: bool,
    pub lmr: bool,
    pub aspiration: bool,
}

impl Features {
    pub const NONE: Self = Self { tt: false, null_move: false, lmr: false, aspiration: false };
    pub const PHASE2: Self = Self { tt: true, ..Self::NONE };
}

impl Default for Features {
    fn default() -> Self {
        Self { tt: true, null_move: true, lmr: true, aspiration: true }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    /// No new iteration starts after `soft`; the search is cut at `hard`.
    pub soft: Option<Duration>,
    pub hard: Option<Duration>,
}

impl Limits {
    /// Time for one move from the clock.
    pub fn clock(left: Duration, inc: Duration, moves_to_go: Option<u32>, overhead: Duration) -> Self {
        let left = left.saturating_sub(overhead).max(Duration::from_millis(1));
        let n = moves_to_go.map_or(28, |m| m.clamp(1, 28) + 1);
        let hard = (left / 4).max(Duration::from_millis(1));
        let soft = (left / n + inc * 3 / 4).min(hard);
        Self { soft: Some(soft * 6 / 10), hard: Some(hard.min(soft * 4)), ..Self::default() }
    }
}

#[derive(Clone, Debug)]
pub struct Info {
    pub depth: i32,
    pub score: i32,
    pub nodes: u64,
    pub time: Duration,
    pub pv: Vec<Move>,
}

pub struct Searcher<E: Evaluator> {
    pub eval: E,
    pub features: Features,
    pub stop: Arc<AtomicBool>,
    tt: Table,
    pos: Position,
    killers: [[Option<Move>; 2]; MAX_PLY + 2],
    history: Box<[[[i32; 64]; 64]; 2]>,
    limits: Limits,
    start: Instant,
    nodes: u64,
    aborted: bool,
    root_best: Option<Move>,
    lmr: Box<[[i32; 64]; 64]>,
}

impl<E: Evaluator> Searcher<E> {
    pub fn new(eval: E, hash_mb: usize) -> Self {
        let mut lmr = Box::new([[0; 64]; 64]);
        for d in 1..64 {
            for m in 1..64 {
                lmr[d][m] = (0.5 + (d as f64).ln() * (m as f64).ln() / 2.25) as i32;
            }
        }
        Self {
            eval, features: Features::default(), stop: Arc::new(AtomicBool::new(false)), tt: Table::new(hash_mb),
            pos: Position::new(Board::default()), killers: [[None; 2]; MAX_PLY + 2],
            history: Box::new([[[0; 64]; 64]; 2]), limits: Limits::default(), start: Instant::now(),
            nodes: 0, aborted: false, root_best: None, lmr,
        }
    }

    pub fn set_hash(&mut self, mb: usize) {
        self.tt = Table::new(mb);
    }

    pub fn new_game(&mut self) {
        self.tt.clear();
        *self.history = [[[0; 64]; 64]; 2];
    }

    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    /// Best move, or None if the game is over. `report` is called after each iteration.
    pub fn search(&mut self, pos: &Position, limits: Limits, mut report: impl FnMut(&Info)) -> Option<Move> {
        self.start = Instant::now();
        self.pos = pos.clone();
        self.limits = limits;
        self.nodes = 0;
        self.aborted = false;
        self.killers = [[None; 2]; MAX_PLY + 2];
        for v in self.history.iter_mut().flatten().flatten() {
            *v /= 8;
        }
        self.tt.new_search();
        self.eval.refresh(pos.board());
        let moves = legal_moves(pos.board());
        let mut best = *moves.first()?;
        let mut score = 0;
        for depth in 1..=limits.depth.unwrap_or(MAX_PLY as i32 / 2).min(MAX_PLY as i32 / 2) {
            self.root_best = None;
            let s = self.iterate(depth, score);
            // A move that finished in a cut iteration is still at least as good as the old one:
            // the old best is searched first.
            if let Some(m) = self.root_best {
                best = m;
            }
            if self.aborted {
                break;
            }
            score = s;
            let pv = self.pv(best, depth);
            report(&Info { depth, score, nodes: self.nodes, time: self.start.elapsed(), pv });
            let timed = limits.soft.is_some();
            if timed && (moves.len() == 1 || MATE - score.abs() <= depth) {
                break;
            }
            if limits.soft.is_some_and(|t| self.start.elapsed() >= t) {
                break;
            }
        }
        Some(best)
    }

    fn iterate(&mut self, depth: i32, prev: i32) -> i32 {
        if !self.features.aspiration || depth < 5 || prev.abs() > MATE_BOUND {
            return self.negamax(depth, 0, -INF, INF, false);
        }
        let mut delta = 25;
        let (mut a, mut b) = (prev - delta, prev + delta);
        loop {
            let s = self.negamax(depth, 0, a.max(-INF), b.min(INF), false);
            if self.aborted {
                return s;
            }
            if s <= a {
                // all moves failed low: none of them is known to be best
                self.root_best = None;
                a = s - delta;
            } else if s >= b {
                b = s + delta;
            } else {
                return s;
            }
            delta *= 3;
            if delta > 600 {
                (a, b) = (-INF, INF);
            }
        }
    }

    /// The line stored in the table, cut at a repetition.
    fn pv(&self, first: Move, depth: i32) -> Vec<Move> {
        let (mut p, mut out, mut next) = (self.pos.clone(), vec![], Some(first));
        while let Some(m) = next {
            p.make(m);
            out.push(m);
            if out.len() as i32 >= depth || p.repetitions() > 0 {
                break;
            }
            next = self.tt.get(p.board().hash()).and_then(|e| unpack(p.board(), e.mv));
        }
        out
    }

    fn out_of_time(&mut self) -> bool {
        if !self.aborted {
            self.aborted = self.limits.nodes.is_some_and(|n| self.nodes >= n)
                || (self.nodes & 1023 == 0
                    && (self.stop.load(Ordering::Relaxed)
                        || self.limits.hard.is_some_and(|t| self.start.elapsed() >= t)));
        }
        self.aborted
    }

    fn make(&mut self, m: Move) {
        self.eval.make(self.pos.board(), m);
        self.pos.make(m);
        self.nodes += 1;
    }

    fn unmake(&mut self) {
        self.pos.unmake();
        self.eval.unmake();
    }

    fn negamax(&mut self, mut depth: i32, ply: usize, mut alpha: i32, mut beta: i32, null_ok: bool) -> i32 {
        let in_check = !self.pos.board().checkers().is_empty();
        if ply > 0 {
            if self.pos.is_rule_draw() && !(in_check && legal_moves(self.pos.board()).is_empty()) {
                return 0;
            }
            // mate distance: nothing here beats a mate already found closer to the root
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        if ply >= MAX_PLY {
            return self.eval.eval(self.pos.board());
        }
        if depth <= 0 {
            return self.quiesce(ply, alpha, beta);
        }
        if self.out_of_time() {
            return 0;
        }
        let pv = beta - alpha > 1;
        let key = self.pos.board().hash();
        let mut hash_move = None;
        if self.features.tt {
            if let Some(e) = self.tt.get(key) {
                hash_move = unpack(self.pos.board(), e.mv);
                let s = from_tt(e.score as i32, ply);
                if ply > 0 && !pv && e.depth as i32 >= depth {
                    match e.bound {
                        Bound::Exact => return s,
                        Bound::Lower if s >= beta => return s,
                        Bound::Upper if s <= alpha => return s,
                        _ => {}
                    }
                }
            }
        }

        if self.features.null_move && null_ok && !pv && !in_check && depth >= 3 && beta.abs() < MATE_BOUND
            && self.has_piece() && self.eval.eval(self.pos.board()) >= beta && self.pos.make_null()
        {
            // pieces do not move, so the evaluator's state stays valid
            self.nodes += 1;
            let r = 2 + depth / 4;
            let s = -self.negamax(depth - 1 - r, ply + 1, -beta, -beta + 1, false);
            self.pos.unmake();
            if self.aborted {
                return 0;
            }
            if s >= beta {
                return if s > MATE_BOUND { beta } else { s };
            }
        }

        let moves = legal_moves(self.pos.board());
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        if in_check && self.features.lmr {
            depth += 1; // check extension, tested together with the reductions
        }
        let mut list = self.score_moves(moves, hash_move, ply);
        let us = self.pos.board().side_to_move() as usize;
        let (mut best, mut best_move, alpha0) = (-INF, None, alpha);
        let mut quiets: Vec<Move> = vec![];
        for i in 0..list.len() {
            let m = pick(&mut list, i);
            let quiet = !is_capture(self.pos.board(), m) && m.promotion.is_none();
            self.make(m);
            let mut s;
            if i == 0 {
                s = -self.negamax(depth - 1, ply + 1, -beta, -alpha, true);
            } else {
                let mut r = 0;
                if self.features.lmr && quiet && !in_check && depth >= 3 && i >= 3
                    && self.pos.board().checkers().is_empty()
                {
                    r = self.lmr[depth.min(63) as usize][i.min(63)];
                    r -= pv as i32 + self.killers[ply].contains(&Some(m)) as i32;
                    r = r.clamp(0, depth - 2);
                }
                s = -self.negamax(depth - 1 - r, ply + 1, -alpha - 1, -alpha, true);
                if s > alpha && r > 0 {
                    s = -self.negamax(depth - 1, ply + 1, -alpha - 1, -alpha, true);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(depth - 1, ply + 1, -beta, -alpha, true);
                }
            }
            self.unmake();
            if self.aborted {
                return 0;
            }
            if s > best {
                best = s;
                if s > alpha {
                    alpha = s;
                    best_move = Some(m);
                    if ply == 0 {
                        self.root_best = Some(m);
                    }
                }
            }
            if alpha >= beta {
                if quiet {
                    self.reward(us, m, &quiets, depth, ply);
                }
                break;
            }
            if quiet {
                quiets.push(m);
            }
        }
        if self.features.tt {
            let bound = if best >= beta { Bound::Lower } else if best > alpha0 { Bound::Exact } else { Bound::Upper };
            self.tt.put(key, pack(best_move), to_tt(best, ply), depth, bound);
        }
        best
    }

    /// Captures and promotions until the position is quiet; every evasion when in check.
    fn quiesce(&mut self, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        if self.out_of_time() {
            return 0;
        }
        if ply >= MAX_PLY {
            return self.eval.eval(self.pos.board());
        }
        let in_check = !self.pos.board().checkers().is_empty();
        let moves = legal_moves(self.pos.board());
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let mut best = -INF;
        if !in_check {
            best = self.eval.eval(self.pos.board());
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
        }
        let moves = if in_check { moves } else { self.noisy(moves) };
        let mut list = self.score_moves(moves, None, ply);
        for i in 0..list.len() {
            let m = pick(&mut list, i);
            self.make(m);
            let s = -self.quiesce(ply + 1, -beta, -alpha);
            self.unmake();
            if self.aborted {
                return 0;
            }
            if s > best {
                best = s;
                alpha = alpha.max(s);
                if alpha >= beta {
                    break;
                }
            }
        }
        best
    }

    fn noisy(&self, mut moves: Vec<Move>) -> Vec<Move> {
        let b = self.pos.board();
        moves.retain(|&m| (is_capture(b, m) || m.promotion == Some(Piece::Queen)) && see(b, m) >= 0);
        moves
    }

    fn has_piece(&self) -> bool {
        let b = self.pos.board();
        let light = b.pieces(Piece::Pawn) | b.pieces(Piece::King);
        !(b.colors(b.side_to_move()) & !light).is_empty()
    }

    /// Hash move, good captures by MVV-LVA, killers, quiet moves by history, losing captures.
    fn score_moves(&self, moves: Vec<Move>, hash: Option<Move>, ply: usize) -> Vec<(i32, Move)> {
        let b = self.pos.board();
        let us = b.side_to_move() as usize;
        moves.into_iter().map(|m| {
            let s = if Some(m) == hash {
                1 << 30
            } else if is_capture(b, m) || m.promotion.is_some() {
                let victim = b.piece_on(m.to).filter(|_| is_capture(b, m)).map_or(VALUE[0], |p| VALUE[p as usize]);
                let base = if see(b, m) >= 0 { 1 << 24 } else { -(1 << 24) };
                base + 16 * victim + m.promotion.map_or(0, |p| 16 * VALUE[p as usize])
                    - b.piece_on(m.from).unwrap() as i32
            } else if let Some(i) = self.killers[ply].iter().position(|&k| k == Some(m)) {
                (1 << 22) - i as i32
            } else {
                self.history[us][m.from as usize][m.to as usize]
            };
            (s, m)
        }).collect()
    }

    fn reward(&mut self, us: usize, m: Move, tried: &[Move], depth: i32, ply: usize) {
        if self.killers[ply][0] != Some(m) {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = Some(m);
        }
        let bonus = (depth * depth).min(400);
        let mut add = |m: Move, v: i32| {
            let h = &mut self.history[us][m.from as usize][m.to as usize];
            *h += v - *h * v.abs() / 16384;
        };
        add(m, bonus);
        for &q in tried {
            add(q, -bonus);
        }
    }
}

fn pick(list: &mut [(i32, Move)], i: usize) -> Move {
    let j = (i..list.len()).max_by_key(|&j| (list[j].0, usize::MAX - j)).unwrap();
    list.swap(i, j);
    list[i].1
}

/// Mates are stored as distance from the node, not from the root.
fn to_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BOUND { s + ply as i32 } else if s < -MATE_BOUND { s - ply as i32 } else { s }
}

fn from_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BOUND { s - ply as i32 } else if s < -MATE_BOUND { s + ply as i32 } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::M1;
    use crate::weights::Weights;

    fn searcher() -> Searcher<M1> {
        // uneven square values, so that scores differ between positions
        let mut w = Weights::classical();
        for i in 0..384 {
            w.beta_mg[i] += ((i * 37) % 23) as f32 * 0.01;
            w.beta_eg[i] += ((i * 53) % 29) as f32 * 0.01;
        }
        w.tempo = 0.05;
        Searcher::new(M1::new(w), 16)
    }

    /// No cutoffs, no ordering, no table: the definition of the value.
    fn plain(s: &mut Searcher<M1>, depth: i32, ply: usize) -> i32 {
        let in_check = !s.pos.board().checkers().is_empty();
        let moves = legal_moves(s.pos.board());
        if ply > 0 && depth >= 0 && s.pos.is_rule_draw() && !(in_check && moves.is_empty()) {
            return 0;
        }
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let (mut best, moves) = if depth > 0 {
            (-INF, moves)
        } else if in_check {
            (-INF, moves)
        } else {
            (s.eval.eval(s.pos.board()), s.noisy(moves))
        };
        for m in moves {
            s.make(m);
            // below the horizon the quiescence search does not test for draws by rule
            best = best.max(-plain(s, if depth > 0 { depth - 1 } else { -1 }, ply + 1));
            s.unmake();
        }
        best
    }

    #[test]
    fn same_as_plain_negamax() {
        for (fen, max) in [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4),
            ("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 2),
            ("8/5k2/8/8/3P4/8/4K3/8 w - - 96 90", 5),
            ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 3),
            ("7k/5Q2/8/6K1/8/8/8/8 b - - 0 1", 3),
        ] {
            for depth in 1..=max {
                let mut s = searcher();
                s.features = Features::NONE;
                let p = Position::new(fen.parse().unwrap());
                s.pos = p.clone();
                s.eval.refresh(p.board());
                let want = plain(&mut s, depth, 0);
                let mut got = 0;
                s.search(&p, Limits { depth: Some(depth), ..Default::default() }, |i| got = i.score);
                assert_eq!(got, want, "{fen} depth {depth}");
            }
        }
    }

    fn solve(fen: &str, depth: i32) -> (Option<Move>, i32) {
        let mut score = 0;
        let m = searcher().search(&Position::new(fen.parse().unwrap()),
            Limits { depth: Some(depth), ..Default::default() }, |i| score = i.score);
        (m, score)
    }

    #[test]
    fn mates() {
        let (m, s) = solve("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 5);
        assert_eq!((m, s), (Some("d1d8".parse().unwrap()), MATE - 1));
        // mate in two: shorter mate preferred at a depth that also sees longer ones
        assert_eq!(solve("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1", 8).1, MATE - 1);
        assert_eq!(solve("k7/8/2K5/8/8/8/8/7R w - - 0 1", 8).1, MATE - 3);
        assert_eq!(solve("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 3), (None, 0));
    }

    #[test]
    fn symmetric_score() {
        let a = solve("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 5).1;
        let b = solve("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3", 5).1;
        assert!((a - b).abs() <= 60, "{a} {b}"); // move order may differ, the value barely
    }

    #[test]
    fn stays_inside_hard_limit() {
        let t = Instant::now();
        let l = Limits::clock(Duration::from_millis(400), Duration::ZERO, None, Duration::from_millis(10));
        assert!(searcher().search(&Position::new(Board::default()), l, |_| {}).is_some());
        assert!(t.elapsed() < Duration::from_millis(150), "{:?}", t.elapsed());
    }
}
