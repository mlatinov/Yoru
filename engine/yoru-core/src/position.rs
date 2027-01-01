//! Board with game history: repetition and the 50-move rule, null moves, perft.
use cozy_chess::*;

#[derive(Clone)]
pub struct Position {
    board: Board,
    /// Earlier boards, oldest first (game and search line).
    stack: Vec<Board>,
}

impl Position {
    pub fn new(board: Board) -> Self {
        Self { board, stack: Vec::with_capacity(512) }
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    /// `mv` must be legal.
    pub fn make(&mut self, mv: Move) {
        self.stack.push(self.board.clone());
        self.board.play_unchecked(mv);
    }

    /// False in check; the position is then unchanged.
    pub fn make_null(&mut self) -> bool {
        match self.board.null_move() {
            Some(b) => {
                self.stack.push(std::mem::replace(&mut self.board, b));
                true
            }
            None => false,
        }
    }

    pub fn unmake(&mut self) {
        self.board = self.stack.pop().expect("unmake without make");
    }

    /// How often the current position occurred before, looking back over reversible moves.
    /// Side to move is part of the hash, so only every second board can match.
    pub fn repetitions(&self) -> usize {
        let n = self.board.halfmove_clock() as usize;
        self.stack.iter().rev().take(n).skip(1).step_by(2)
            .filter(|b| b.same_position(&self.board)).count()
    }

    /// In the search one repetition is enough: if it was good to repeat once, it is again.
    /// The 50-move rule yields to checkmate, which the caller must test first.
    pub fn is_rule_draw(&self) -> bool {
        self.board.halfmove_clock() >= 100 || self.repetitions() > 0 || self.insufficient_material()
    }

    pub fn insufficient_material(&self) -> bool {
        let b = &self.board;
        let heavy = b.pieces(Piece::Pawn) | b.pieces(Piece::Rook) | b.pieces(Piece::Queen);
        heavy.is_empty() && (b.pieces(Piece::Knight) | b.pieces(Piece::Bishop)).len() <= 1
    }
}

pub fn legal_moves(board: &Board) -> Vec<Move> {
    let mut v = Vec::with_capacity(64);
    board.generate_moves(|ms| {
        v.extend(ms);
        false
    });
    v
}

pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut n = 0;
    board.generate_moves(|ms| {
        if depth == 1 {
            n += ms.len() as u64;
        } else {
            for m in ms {
                let mut b = board.clone();
                b.play_unchecked(m);
                n += perft(&b, depth - 1);
            }
        }
        false
    });
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(fen: &str, counts: &[u64]) {
        let b: Board = fen.parse().unwrap();
        for (d, &n) in counts.iter().enumerate() {
            assert_eq!(perft(&b, d as u32 + 1), n, "{fen} depth {}", d + 1);
        }
    }

    // Published counts: chessprogramming.org/Perft_Results
    #[test]
    fn perft_start() {
        check("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &[20, 400, 8902, 197281, 4865609]);
    }
    #[test]
    fn perft_kiwipete() {
        check("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2039, 97862, 4085603]);
    }
    #[test]
    fn perft_3() {
        check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238, 674624]);
    }
    #[test]
    fn perft_4() {
        check("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467, 422333]);
    }
    #[test]
    fn perft_5() {
        check("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62379, 2103487]);
    }
    #[test]
    fn perft_6() {
        check("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", &[46, 2079, 89890, 3894594]);
    }

    fn play(p: &mut Position, moves: &str) {
        for m in moves.split_whitespace() {
            p.make(util::parse_uci_move(p.board(), m).unwrap());
        }
    }

    #[test]
    fn repetition_and_fifty_moves() {
        let mut p = Position::new(Board::default());
        play(&mut p, "g1f3 g8f6 f3g1 f6g8");
        assert_eq!(p.repetitions(), 1);
        play(&mut p, "g1f3 g8f6 f3g1 f6g8");
        assert_eq!(p.repetitions(), 2);
        play(&mut p, "e2e4");
        assert_eq!(p.repetitions(), 0);
        let mut p = Position::new("4k3/8/8/8/8/8/3R4/4K3 w - - 99 80".parse().unwrap());
        assert!(!p.is_rule_draw());
        play(&mut p, "d2d3");
        assert!(p.is_rule_draw());
    }

    #[test]
    fn lost_castling_right_is_not_a_repetition() {
        let mut p = Position::new("4k3/8/8/8/8/8/8/4K2R w K - 0 1".parse().unwrap());
        play(&mut p, "h1h2 e8e7 h2h1 e7e8");
        assert_eq!(p.repetitions(), 0);
    }
}
