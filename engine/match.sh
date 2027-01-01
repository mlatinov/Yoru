#!/usr/bin/env bash
# One test between two engines, opening book with colours reversed.
#   ./match.sh NAME ROUNDS LIMIT "engine A args" "engine B args" [extra fastchess args]
# SPRT=0,10 in the environment stops as soon as the answer is clear (5% error each way).
# LIMIT: tc=3+0.03, or nodes=20000. Log and games: fits/../engine/matches/NAME.*
set -euo pipefail
cd "$(dirname "$0")"
name=$1 rounds=$2 limit=$3 a=$4 b=$5; shift 5
sprt=(); [[ -n ${SPRT:-} ]] && sprt=(-sprt elo0="${SPRT%,*}" elo1="${SPRT#*,}" alpha=0.05 beta=0.05)
mkdir -p matches
[[ $limit == nodes=* ]] && limit="tc=inf $limit"
fc=../tools/fastchess/fastchess-linux-x86-64/fastchess
# shellcheck disable=SC2086
$fc -engine $a -engine $b -each proto=uci $limit option.Hash=32 \
  -openings file=books/balanced.epd format=epd order=random -srand 1 -rounds "$rounds" -games 2 -repeat \
  -concurrency "${CONCURRENCY:-6}" -recover -ratinginterval 100 \
  -pgnout file="matches/$name.pgn" "${sprt[@]}" "$@" > "matches/$name.log" 2>&1 || true
echo "== $name"; grep -E "^(Results|Elo|LOS|Games|Ptnml|LLR|SPRT)" "matches/$name.log" | tail -6
echo "crashes, time losses, illegal moves: $(grep -ciE 'disconnect|on time|illegal|stall' "matches/$name.log" || true)"
