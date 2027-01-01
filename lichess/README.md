# Yoru on Lichess

You create and connect the account yourself:

1. Make a **new** Lichess account for the bot. It must not have played any game: the
   upgrade to a bot account cannot be undone and is refused after the first game.
2. Logged in as the bot, create a token with the scope `bot:play`:
   <https://lichess.org/account/oauth/token/create?scopes[]=bot:play&description=yoru>
3. First start only, this upgrades the account: `lichess/run.sh -u`
4. Afterwards: `lichess/run.sh`. It asks for the token unless `LICHESS_BOT_TOKEN` is set.
   The token is not written to any file.

Then challenge the bot from your own account. It accepts standard chess, bullet to
classical, casual and rated, one game at a time, and never sends challenges itself.
Settings are in `make_config.py`. Games are saved in `fits/lichess_games/`.
