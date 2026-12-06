"""Phase 5 finale checks: the desk's tells, the NEWS tape, ARENA-10, short-sale pricing and the reject window.

Everything runs offline against the real MyTrader with fake markets. Run:  PYTHONPATH=engine:. pytest tests/test_finale.py -q
"""
from __future__ import annotations

import json
import logging
import os
from types import SimpleNamespace

import pytest

from shared.messages import Signal
from team.news import NewsScorer, lexicon_score
from team.tells import DESK, TellDesk
from team.trader import ARENA10, MyTrader, NEWS_WINDOW_S, TELL_POS_CAP, TELL_TTL_S


class Market:
    def __init__(self, syms=("AAPL", "AMZN", "ARENA10")):
        self.syms, self._books = list(syms), {}
    def symbols(self): return self.syms
    def mid_price(self, s): return 100.0
    def best_bid(self, s): return 99.9
    def best_ask(self, s): return 100.1


class Portfolio:
    def __init__(self, pos=None):
        self.cash, self.positions = 225_000.0, dict(pos or {})
    def net_worth(self, m=None): return 225_000.0
    def can_buy(self, s, q, p): return True
    def can_sell(self, s, q): return self.positions.get(s, 0) >= q


def fresh():
    t = MyTrader()
    clock = [1000.0]
    t.now = lambda: clock[0]
    t._start_nw = 225_000.0
    t._ready_t = 0.0                  # continuous trading has begun
    t._probe_sent = True              # the one-share post-cross probe is not what these tests are about
    return t, clock


def desk_print(t, clock, sym, q, side, venue="V1"):
    buyer, seller = (DESK, "mm") if side > 0 else ("mm", DESK)
    t.on_public_trade(venue, SimpleNamespace(symbol=sym, quantity=q, price=100.0, buyer_id=buyer, seller_id=seller))


# ── the desk's tells ──────────────────────────────────────────────────────────

def test_tell_table_is_the_size_rule():
    d = TellDesk()
    assert d.loaded
    assert [d.direction(q) for q in range(1, 9)] == [0, 0, 1, -1, -1, 1, 0, 0]      # 3,6 follow; 4,5 reverse; the rest: no view


@pytest.mark.parametrize("q,side,want", [(3, 1, "buy"), (3, -1, "sell"), (6, 1, "buy"), (4, 1, "sell"), (5, -1, "buy")])
def test_tell_becomes_an_order_in_the_predicted_direction(q, side, want):
    t, clock = fresh()
    desk_print(t, clock, "AAPL", q, side)
    clock[0] += 0.5
    sig = t.on_tick(Market(), Portfolio())
    assert sig is not None and sig.symbol == "AAPL" and sig.side == want and t._src == "tell", (sig, t._src)
    assert sig.price == (100.1 if want == "buy" else 99.9)                           # marketable at the touch


def test_uninformative_sizes_and_runs_and_big_prints_are_not_tells():
    t, clock = fresh()
    for q in (1, 2, 7, 8):
        desk_print(t, clock, "AAPL", q, 1)
        clock[0] += 10
    assert t.on_tick(Market(), Portfolio()) is None
    desk_print(t, clock, "AMZN", 3, 1)
    clock[0] += 1.0
    desk_print(t, clock, "AMZN", 3, 1)                       # 1 s later: part of a run, not a lone tell
    assert t.tells.seen == 5 and len(t._tell_q) == 1
    desk_print(t, clock, "AAPL", 18, 1)                       # a large print is the desk working an order, not a tell
    assert t.tells.seen == 5


def test_a_stale_tell_is_dropped():
    t, clock = fresh()
    desk_print(t, clock, "AAPL", 3, 1)
    clock[0] += TELL_TTL_S + 0.5
    assert t.on_tick(Market(), Portfolio()) is None


def test_tells_ignore_other_participants_and_stay_below_the_position_cap():
    t, clock = fresh()
    t.on_public_trade("V1", SimpleNamespace(symbol="AAPL", quantity=3, price=1.0, buyer_id="noise_1", seller_id="mm"))
    assert t.tells.seen == 0
    sent = 0
    for _ in range(60):
        clock[0] += 20
        desk_print(t, clock, "AAPL", 3, 1)
        sig = t.on_tick(Market(), Portfolio())
        sent += sig.quantity if sig else 0
    assert 0 < sent <= TELL_POS_CAP + 2, sent


def test_live_contradiction_stops_the_history_rule():
    """A venue where size-3 tells are followed by the OPPOSITE order: the table adapts (no view, then the reverse)."""
    d = TellDesk()
    now, traded = 0.0, 0
    for i in range(80):
        now += 30
        tl = d.on_trade("V1", "AAPL", 3, DESK, "mm", now)
        traded += tl is not None
        d.on_trade("V1", "AAPL", 18, "mm", DESK, now + 4.2)         # the desk then SELLS 18 after a size-3 BUY tell
    assert traded < 40 and d.direction(3) <= 0, (traded, d.direction(3), d.p_follow(3))


def test_kill_switch_trips_when_the_rule_is_a_coin_flip_live():
    d = TellDesk()
    now = 0.0
    for i in range(120):
        now += 30
        d.on_trade("V1", "AMZN", 3, DESK, "mm", now)
        d.on_trade("V1", "AMZN", 18, "mm" if i % 2 else DESK, DESK if i % 2 else "mm", now + 4.2)     # alternate: 50 % with the tell
        if d.killed:
            break
    assert d.killed and d.hit_rate < 0.55, (d.hit_rate, d.live)
    assert d.on_trade("V1", "AMZN", 3, DESK, "mm", now + 100) is None        # off means off
    ok = TellDesk()
    now = 0.0
    for i in range(60):                                       # the rule holds: it stays on
        now += 30
        ok.on_trade("V1", "AMZN", 4, DESK, "mm", now)
        ok.on_trade("V1", "AMZN", 18, "mm", DESK, now + 4.2)    # size 4 -> opposite: the desk sells
    assert not ok.killed and ok.hit_rate == 1.0


def test_missing_table_turns_the_layer_off_without_breaking_the_bot(tmp_path):
    d = TellDesk(path=str(tmp_path / "nope.json"))
    assert d.killed and not d.loaded
    assert d.on_trade("V1", "AAPL", 3, DESK, "mm", 1.0) is None


# ── the NEWS tape ─────────────────────────────────────────────────────────────

def news(t, sym, text, id_="n-1"):
    t.on_event("NEWS", text, {"symbol": sym, "headline": text, "source": "x", "tick": 10, "id": id_})


def test_directional_headline_gets_an_order_next_tick():
    t, clock = fresh()
    news(t, "AAPL", "Apple beats estimates and raises full-year guidance")
    clock[0] += 0.5
    sig = t.on_tick(Market(), Portfolio())
    assert sig.symbol == "AAPL" and sig.side == "buy" and t._src == "news"
    assert t._news_log[0]["t_order"] - t._news_log[0]["t_event"] <= 1.0
    news(t, "AMZN", "Amazon misses estimates and cuts outlook", "n-2")
    clock[0] += 0.5
    sig = t.on_tick(Market(), Portfolio())
    assert sig.symbol == "AMZN" and sig.side == "sell" and t._src == "news"


def test_neutral_headline_trades_nothing_and_keeps_other_layers_out():
    t, clock = fresh()
    news(t, "AAPL", "Apple opens new office in Austin")
    clock[0] += 0.5
    assert t.on_tick(Market(), Portfolio()) is None and t.news_orders == 0
    desk_print(t, clock, "AAPL", 3, 1)                         # a tell on the same symbol inside the window
    clock[0] += 0.5
    assert t.on_tick(Market(), Portfolio()) is None            # held: a neutral headline must not be traded
    assert any("NEWS HOLD" in g for g in t.gate_log)
    clock[0] += NEWS_WINDOW_S + 1
    desk_print(t, clock, "AAPL", 3, 1)
    clock[0] += 0.5
    assert t.on_tick(Market(), Portfolio()) is not None        # window over: the tell is traded again


def test_other_layers_may_not_trade_against_a_headline():
    t, clock = fresh()
    news(t, "AMZN", "Amazon wins multi-year contract and raises guidance")
    clock[0] += 0.5
    assert t.on_tick(Market(), Portfolio()).side == "buy"
    t._src = "ml"
    assert t._news_filter(Signal(symbol="AMZN", side="sell", quantity=5, price=99.9)) is None
    assert t._news_filter(Signal(symbol="AMZN", side="buy", quantity=5, price=100.1)) is not None
    assert t._news_filter(Signal(symbol="AAPL", side="sell", quantity=5, price=99.9)) is not None      # another symbol: untouched


def test_headline_on_a_halted_symbol_or_arena10_is_not_traded():
    t, clock = fresh()
    t._halted_syms.add("AAPL")
    news(t, "AAPL", "Apple beats estimates and raises guidance")
    news(t, ARENA10, "Index jumps as earnings beat", "n-3")
    clock[0] += 0.5
    assert t.on_tick(Market(), Portfolio()) is None


def test_garbled_news_event_never_raises():
    t, clock = fresh()
    t.on_event("NEWS", "", {})
    t.on_event("NEWS", "x", {"symbol": "AAPL"})
    t.on_event("NEWS", "x", {"headline": "no symbol"})
    clock[0] += 0.5
    assert t.on_tick(Market(), Portfolio()) is None


def test_scorer_word_list_negation_and_neutral():
    assert lexicon_score("Acme beats estimates and raises guidance") > 0.3
    assert lexicon_score("Acme misses estimates, cuts outlook") < -0.3
    assert lexicon_score("Acme fails to miss estimates") > 0                       # a negator flips the next word
    assert lexicon_score("Acme names new chief financial officer") == 0
    assert lexicon_score("Acme to hold investor day in Munich next month") == 0


def test_scorer_is_fast_and_degrades_to_the_word_list(tmp_path):
    s = NewsScorer("models")
    for h, want in [("Acme beats estimates and raises guidance", 1), ("Acme opens new office in Austin", 0),
                    ("Acme cuts guidance as demand slows", -1)]:
        d = s.decide(h)
        assert d.direction == want, (h, d)
        assert d.ms < 50
    bare = NewsScorer(str(tmp_path))                                              # no artifacts at all
    assert bare.active_name == "lexicon"
    assert bare.decide("Acme beats estimates and raises guidance").direction == 1
    assert bare.decide("Acme opens new office in Austin").direction == 0


def test_news_policy_artifact_meets_the_bars():
    cfg = json.load(open(os.path.join("models", "news_policy.json")))
    assert cfg["cv_direction_acc"] >= 0.65 and cfg["cv_neutral_traded"] < 0.40 and cfg["cv_coverage"] > 0.3


# ── ARENA-10, short-sale rule, reject window ─────────────────────────────────

def test_arena10_is_never_traded():
    t, clock = fresh()
    m, p = Market(), Portfolio({ARENA10: 5})
    for side in ("buy", "sell"):
        assert t._gate(Signal(symbol=ARENA10, side=side, quantity=1, price=100.0), m, p, allow_short=True) is None
    assert any("deliberately flat" in g for g in t.gate_log)
    for _ in range(3):
        clock[0] += 1
        sig = t.on_tick(m, p)
        assert sig is None or sig.symbol != ARENA10


def test_short_under_the_short_sale_rule_is_priced_above_the_bid():
    t, clock = fresh()
    t.on_event("SSR_ON", "AMZN is now under the short-sale rule", {"symbol": "AMZN"})
    out = t._gate(Signal(symbol="AMZN", side="sell", quantity=5, price=99.9), Market(), Portfolio(), allow_short=True)
    assert out.price == 100.1 and out.price > 99.9                                 # at the ask, above the best bid
    sold_held = t._gate(Signal(symbol="AMZN", side="sell", quantity=5, price=99.9), Market(), Portfolio({"AMZN": 50}), allow_short=True)
    assert sold_held.price == 99.9                                                 # selling shares we hold is not a short
    t.on_event("SSR_OFF", "lifted", {"symbol": "AMZN"})
    assert "AMZN" not in t._ssr


def _reject(t, n):
    for _ in range(n):
        t.rejects.emit(logging.LogRecord("trader.trader", logging.WARNING, "x", 1, "Exchange error [SSR_RESTRICTED]: AMZN short", None, None))


def test_reject_burst_pauses_then_resumes_instead_of_stopping_for_the_block():
    t, clock = fresh()
    _reject(t, 8)
    assert t.on_tick(Market(), Portfolio()) is None and t._halted
    clock[0] += 5
    assert t.on_tick(Market(), Portfolio()) is None            # still paused
    clock[0] += 40
    desk_print(t, clock, "AAPL", 3, 1)
    clock[0] += 0.5
    assert t.on_tick(Market(), Portfolio()) is not None and not t._halted
    _reject(t, 3)
    clock[0] += 200                                            # old rejects age out of the window
    assert t.rejects.recent(120.0) == 0
