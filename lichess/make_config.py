"""Write tools/lichess-bot/config.yml from its own default file plus Yoru's settings.

The token is never written: lichess-bot reads it from LICHESS_BOT_TOKEN.
"""
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
BOT = ROOT / "tools" / "lichess-bot"

c = yaml.safe_load((BOT / "config.yml.default").read_text())
c["engine"].update(dir=str(ROOT / "tools" / "bin"), name="yoru", ponder=False,
                   uci_options={"Move Overhead": 100, "Hash": 256})
c["engine"]["draw_or_resign"].update(resign_enabled=False, offer_draw_enabled=False)
c["move_overhead"] = 1000
c["challenge"].update(concurrency=1, variants=["standard"], min_base=60,
                      time_controls=["bullet", "blitz", "rapid", "classical"], modes=["casual", "rated"])
c["matchmaking"]["allow_matchmaking"] = False  # answers challenges, never sends any
c["greeting"].update(
    hello="Hi {opponent}, I'm {me}: a small engine whose evaluation is a Bayesian model of human games. Good luck!",
    hello_spectators="Hi, I'm {me}, a Bayesian chess engine.")
c["pgn_directory"] = str(ROOT / "fits" / "lichess_games")
(BOT / "config.yml").write_text(yaml.safe_dump(c, sort_keys=False))
print("wrote", BOT / "config.yml")
