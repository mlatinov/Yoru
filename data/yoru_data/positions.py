"""Quiet-position choice: static exchange evaluation and candidate filter."""
import chess

VALUE = {1: 100, 2: 300, 3: 320, 4: 500, 5: 900, 6: 20000}


def _least_attacker(board, color, sq, occ):
    """Least valuable attacker of sq with occupancy occ (x-rays included)."""
    att = board.attackers_mask(color, sq, occ) & occ
    if not att:
        return None
    for t in range(1, 7):
        m = att & board.pieces_mask(t, color)
        if m:
            return chess.lsb(m), t
    return None


def see(board: chess.Board, move: chess.Move) -> int:
    """Material result of the exchange on move.to_square, mover's view (pins ignored)."""
    to, frm = move.to_square, move.from_square
    occ = board.occupied & ~chess.BB_SQUARES[frm]
    if board.is_en_passant(move):
        gain = [VALUE[1]]
        occ &= ~chess.BB_SQUARES[to + (-8 if board.turn else 8)]
    else:
        victim = board.piece_type_at(to)
        gain = [VALUE[victim] if victim else 0]
    on_sq = VALUE[board.piece_type_at(frm)]
    if move.promotion:
        gain[0] += VALUE[move.promotion] - VALUE[1]
        on_sq = VALUE[move.promotion]
    side = not board.turn
    while True:
        nxt = _least_attacker(board, side, to, occ)
        if nxt is None:
            break
        sq, t = nxt
        rest = occ & ~chess.BB_SQUARES[sq]
        if t == chess.KING and board.attackers_mask(not side, to, rest) & rest:
            break  # the king may not capture a defended piece
        gain.append(on_sq - gain[-1])
        on_sq = VALUE[t]
        occ = rest
        side = not side
    for i in range(len(gain) - 2, -1, -1):
        gain[i] = -max(-gain[i], gain[i + 1])
    return gain[0]


def is_quiet(board: chess.Board, last_capture_or_promotion: bool) -> bool:
    if last_capture_or_promotion or board.is_check():
        return False
    return not any(see(board, m) > 0 for m in board.generate_legal_captures())
