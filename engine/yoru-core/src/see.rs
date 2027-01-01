//! Static exchange evaluation (pins ignored).
use cozy_chess::*;

pub const VALUE: [i32; 6] = [100, 300, 320, 500, 900, 20000];

fn attackers(b: &Board, sq: Square, occ: BitBoard) -> BitBoard {
    let diag = b.pieces(Piece::Bishop) | b.pieces(Piece::Queen);
    let line = b.pieces(Piece::Rook) | b.pieces(Piece::Queen);
    let pawns = (get_pawn_attacks(sq, Color::White) & b.colored_pieces(Color::Black, Piece::Pawn))
        | (get_pawn_attacks(sq, Color::Black) & b.colored_pieces(Color::White, Piece::Pawn));
    (pawns
        | (get_knight_moves(sq) & b.pieces(Piece::Knight))
        | (get_king_moves(sq) & b.pieces(Piece::King))
        | (get_bishop_moves(sq, occ) & diag)
        | (get_rook_moves(sq, occ) & line))
        & occ
}

pub fn is_capture(b: &Board, m: Move) -> bool {
    b.color_on(m.to) == Some(!b.side_to_move()) || is_en_passant(b, m)
}

pub fn is_en_passant(b: &Board, m: Move) -> bool {
    m.from.file() != m.to.file() && b.piece_on(m.from) == Some(Piece::Pawn) && b.piece_on(m.to).is_none()
}

/// Material result of the exchange on `m.to`, for the side to move.
pub fn see(b: &Board, m: Move) -> i32 {
    let us = b.side_to_move();
    let mut occ = b.occupied() ^ m.from.bitboard();
    let mut gain = [0i32; 34];
    gain[0] = if is_en_passant(b, m) {
        occ ^= Square::new(m.to.file(), m.from.rank()).bitboard();
        VALUE[0]
    } else if b.color_on(m.to) == Some(!us) {
        VALUE[b.piece_on(m.to).unwrap() as usize]
    } else {
        0
    };
    let mut on_sq = VALUE[b.piece_on(m.from).unwrap() as usize];
    if let Some(p) = m.promotion {
        gain[0] += VALUE[p as usize] - VALUE[0];
        on_sq = VALUE[p as usize];
    }
    let (mut side, mut d) = (!us, 0);
    loop {
        let att = attackers(b, m.to, occ);
        let mine = att & b.colors(side);
        let Some(&p) = Piece::ALL.iter().find(|&&p| !(mine & b.pieces(p)).is_empty()) else { break };
        if p == Piece::King && !(att & b.colors(!side)).is_empty() {
            break;
        }
        d += 1;
        gain[d] = on_sq - gain[d - 1];
        on_sq = VALUE[p as usize];
        occ ^= (mine & b.pieces(p)).next_square().unwrap().bitboard();
        side = !side;
    }
    while d > 0 {
        gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
        d -= 1;
    }
    gain[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    // Same cases as data/tests/test_encoder.py.
    #[test]
    fn cases() {
        for (fen, mv, v) in [
            ("1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1", "e1e5", 100),
            ("1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1", "d3e5", -200),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", 100),
            ("3rk3/8/8/3p4/8/8/8/3QK3 w - - 0 1", "d1d5", -800),
            ("3rk3/8/8/3p4/8/8/3R4/3QK3 w - - 0 1", "d2d5", 100),
        ] {
            assert_eq!(see(&fen.parse().unwrap(), mv.parse().unwrap()), v, "{fen} {mv}");
        }
    }
}
