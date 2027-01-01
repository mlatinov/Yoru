#!/usr/bin/env bash
# Start the Lichess bot. First time: see lichess/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
bot=tools/lichess-bot rev=ab61b517da569bcc2d6215d7f6c4368a12c899f5
[[ -d $bot ]] || { git clone -q https://github.com/lichess-bot-devs/lichess-bot $bot; git -C $bot checkout -q $rev; }
[[ -d $bot/venv ]] || { uv venv -q --python 3.13 $bot/venv; uv pip install -q --python $bot/venv/bin/python -r $bot/requirements.txt; }
mkdir -p tools/bin
(cd engine && cargo build --release -q) && install engine/target/release/yoru tools/bin/yoru
$bot/venv/bin/python lichess/make_config.py
[[ ${1:-} == --setup-only ]] && exit 0
if [[ -z ${LICHESS_BOT_TOKEN:-} ]]; then
  read -rsp "Lichess bot token (not stored): " LICHESS_BOT_TOKEN; echo; export LICHESS_BOT_TOKEN
fi
cd $bot && exec venv/bin/python lichess-bot.py "$@"
