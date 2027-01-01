//! The evaluation interface and the M1 evaluator.
use crate::weights::Weights;
use cozy_chess::*;

/// All the search knows about a model.
pub trait Evaluator {
    fn refresh(&mut self, board: &Board);
    /// `board` is the position before `mv`.
    fn make(&mut self, board: &Board, mv: Move);
    fn unmake(&mut self);
    /// Centipawns from the side to move.
    fn eval(&self, board: &Board) -> i32;
}

const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];

#[derive(Clone, Copy, Default, Debug)]
struct Acc {
    mg: f64,
    eg: f64,
    phase: i32,
}

#[derive(Clone)]
pub struct M1 {
    pub w: Weights,
    acc: Acc,
    stack: Vec<Acc>,
}

impl M1 {
    pub fn new(w: Weights) -> Self {
        Self { w, acc: Acc::default(), stack: Vec::with_capacity(256) }
    }

    fn change(&self, a: &mut Acc, c: Color, p: Piece, s: Square, sign: i32) {
        let (sq, white) = if c == Color::White { (s as usize, 1) } else { (s as usize ^ 56, -1) };
        let i = 64 * p as usize + sq;
        let f = (sign * white) as f64;
        a.mg += f * self.w.beta_mg[i] as f64;
        a.eg += f * self.w.beta_eg[i] as f64;
        a.phase += sign * PHASE[p as usize];
    }

    fn full(&self, board: &Board) -> Acc {
        let mut a = Acc::default();
        for s in board.occupied() {
            self.change(&mut a, board.color_on(s).unwrap(), board.piece_on(s).unwrap(), s, 1);
        }
        a
    }

    /// White's score in logits with elo = 0.
    pub fn eta(&self, stm: Color) -> f64 {
        let phi = self.acc.phase.min(24) as f64 / 24.0;
        let t = if stm == Color::White { 1.0 } else { -1.0 };
        phi * self.acc.mg + (1.0 - phi) * self.acc.eg + t * self.w.tempo as f64
    }

    /// P(win), P(draw), P(loss) for White.
    pub fn wdl(&self, eta: f64) -> [f64; 3] {
        let s = |x: f64| 1.0 / (1.0 + (-x).exp());
        let (w, l) = (s(eta - self.w.c as f64), s(-eta - self.w.c as f64));
        [w, 1.0 - w - l, l]
    }
}

impl Evaluator for M1 {
    fn refresh(&mut self, board: &Board) {
        self.stack.clear();
        self.acc = self.full(board);
    }

    fn make(&mut self, board: &Board, mv: Move) {
        self.stack.push(self.acc);
        let mut a = self.acc;
        let us = board.side_to_move();
        let p = board.piece_on(mv.from).unwrap();
        self.change(&mut a, us, p, mv.from, -1);
        if board.color_on(mv.to) == Some(us) {
            // castling: the king takes its own rook
            let (k, r) = if mv.from.file() < mv.to.file() { (File::G, File::F) } else { (File::C, File::D) };
            let rank = mv.from.rank();
            self.change(&mut a, us, Piece::Rook, mv.to, -1);
            self.change(&mut a, us, Piece::King, Square::new(k, rank), 1);
            self.change(&mut a, us, Piece::Rook, Square::new(r, rank), 1);
        } else {
            if let Some(v) = board.piece_on(mv.to) {
                self.change(&mut a, !us, v, mv.to, -1);
            } else if p == Piece::Pawn && mv.from.file() != mv.to.file() {
                self.change(&mut a, !us, Piece::Pawn, Square::new(mv.to.file(), mv.from.rank()), -1);
            }
            self.change(&mut a, us, mv.promotion.unwrap_or(p), mv.to, 1);
        }
        self.acc = a;
    }

    fn unmake(&mut self) {
        self.acc = self.stack.pop().expect("unmake without make");
    }

    fn eval(&self, board: &Board) -> i32 {
        #[cfg(debug_assertions)]
        {
            let f = self.full(board);
            assert!((f.mg - self.acc.mg).abs() < 1e-6 && (f.eg - self.acc.eg).abs() < 1e-6 && f.phase == self.acc.phase,
                "incremental {:?} differs from refresh {f:?} at {board}", self.acc);
        }
        let stm = board.side_to_move();
        let cp = (100.0 * self.eta(stm) / self.w.kappa_mg as f64).round() as i32;
        let cp = cp.clamp(-20000, 20000);
        if stm == Color::White { cp } else { -cp }
    }
}
