from yoru_data.reader import DEFAULTS, choose, duration, header_filter, parse_moves

H = dict(Event="Rated Rapid game", WhiteElo="1900", BlackElo="1850", TimeControl="600+0",
         Termination="Normal", Result="1-0")


def test_duration():
    assert duration("600+0") == 600 and duration("180+2") == 260 and duration("-") is None


def test_filters():
    def f(**k):
        return header_filter({**H, **k}, DEFAULTS)
    assert f() is None
    assert f(WhiteElo="1799") == "rating" and f(WhiteElo="?") == "rating"
    assert f(TimeControl="180+2") == "time_control" and f(TimeControl="300+5") is None
    assert f(Termination="Time forfeit") == "termination"
    assert f(BlackTitle="BOT") == "bot" and f(Result="*") == "no_result"


def test_moves():
    s, e = parse_moves("1. e4 { [%eval 0.17] [%clk 0:10:00] } 1... e5?! { [%eval #-3] } 2. Nf3 Nc6 1-0")
    assert s == ["e4", "e5", "Nf3", "Nc6"] and e == ["0.17", "#-3", None, None]


def test_choose_range():
    sans = "Nf3 Nf6 Ng1 Ng8".split() * 12
    seen = {choose(sans, str(i), DEFAULTS)[1] for i in range(300)}
    assert min(seen) == 16 and max(seen) == 38
