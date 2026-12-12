"""The session kill switch (team/guard.py) and the on_tick contract, offline.

Run: PYTHONPATH=engine:. pytest tests/test_guard.py -q
Covers: caps on hand-built inputs, the daily-loss latch (trips, flattens, stays stopped), the edge cases that kill live
bots (empty book, one-sided book, zero/NaN price, insufficient cash, None/garbage inputs), failure injection into the real
MyTrader, one async test, one run inside the simulator and one determinism check.
"""
from __future__ import annotations

import asyncio
import math

import pytest

from arena import as_signal_fn
from shared.messages import Signal
from sim.session import SimSession
from team.guard import SessionGuard, _num
from team.trader import MyTrader


# ── fakes and fixtures ────────────────────────────────────────────────────────

class Market:
    """A market whose books can be emptied, one-sided or poisoned per test."""

    def __init__(self, mids=None, bids=None, asks=None):
        self.mids = dict(mids if mids is not None else {"AAPL": 100.0, "AMZN": 200.0})
        self.bids = dict(bids if bids is not None else {s: p - 0.1 for s, p in self.mids.items()})
        self.asks = dict(asks if asks is not None else {s: p + 0.1 for s, p in self.mids.items()})

    def symbols(self): return list(self.mids)
    def mid_price(self, s): return self.mids.get(s)
    def best_bid(self, s): return self.bids.get(s)
    def best_ask(self, s): return self.asks.get(s)


class Portfolio:
    def __init__(self, cash=100_000.0, positions=None, nw=None):
        self.cash, self.positions, self.nw = cash, dict(positions or {}), nw

    def net_worth(self, m=None): return self.cash if self.nw is None else self.nw
    def can_buy(self, s, q, p): return self.cash >= q * p
    def can_sell(self, s, q): return self.positions.get(s, 0) >= q


@pytest.fixture
def guard():
    clock = [0.0]
    g = SessionGuard(max_pos=50, max_gross_frac=0.10, daily_loss_frac=0.05, clock=lambda: clock[0])
    g.clock_cell = clock
    return g


def prime(g, nw=100_000.0):
    """Let the guard see the session start."""
    g.pre(Market(), Portfolio(nw=nw))


def sig(side="buy", sym="AAPL", qty=1, px=100.0):
    return Signal(symbol=sym, side=side, quantity=qty, price=px)


# ── the caps, on hand-built inputs ────────────────────────────────────────────

@pytest.mark.parametrize("pos,side,qty,passes", [
    ({}, "buy", 50, True),                       # exactly at the cap
    ({}, "buy", 51, False),                      # one over
    ({"AAPL": 50}, "buy", 1, False),             # already full: more is dropped
    ({"AAPL": 50}, "sell", 40, True),            # closing is always allowed
    ({"AAPL": -50}, "sell", 1, False),           # the cap is on |position|: shorts too
    ({"AAPL": -50}, "buy", 10, True),
])
def test_position_cap(guard, pos, side, qty, passes):
    prime(guard)
    out = guard.filter(sig(side, qty=qty), Market(), Portfolio(positions=pos, nw=100_000.0))
    assert (out is not None) is passes


def test_gross_notional_cap_counts_other_symbols(guard):
    prime(guard)                                                    # limit: 10 % of 100k = $10k gross
    held = Portfolio(positions={"AMZN": 40}, nw=100_000.0)          # 40 x 200 = $8,000 already out
    assert guard.filter(sig(qty=10, px=100.0), Market(), held) is not None   # +$1,000 -> $9,000: fine
    assert guard.filter(sig(qty=30, px=100.0), Market(), held) is None       # +$3,000 -> $11,000: dropped
    assert guard.stats["max_gross"] == 1


@pytest.mark.parametrize("qty,px", [(0, 100.0), (-3, 100.0), (1, 0.0), (1, float("nan")), (1, float("inf")), (1, -5.0)])
def test_malformed_orders_are_dropped(guard, qty, px):
    prime(guard)
    assert guard.filter(Signal(symbol="AAPL", side="buy", quantity=qty, price=px), Market(), Portfolio(nw=100_000.0)) is None
    assert guard.stats["bad_order"] == 1


@pytest.mark.parametrize("raw,want", [(5, 5.0), ("7.5", 7.5), (0, None), (-1, None), (None, None), (float("nan"), None), (float("inf"), None), ("x", None)])
def test_num_only_accepts_finite_positive(raw, want):
    assert _num(raw) == want


def test_position_accounting_gross_uses_marks(guard):
    pf = Portfolio(positions={"AAPL": 10, "AMZN": -5})
    assert guard.gross(Market(), pf) == pytest.approx(10 * 100 + 5 * 200)
    assert guard.gross(Market({"AAPL": float("nan"), "AMZN": 200.0}), pf) == pytest.approx(1000)   # an unreadable mark counts as zero, not NaN


def test_disabled_guard_is_a_pass_through():
    g = SessionGuard(enabled=False)
    s = sig(qty=10_000)
    assert g.filter(s, Market(), Portfolio()) is s
    assert g.pre(Market(), Portfolio(nw=1.0)) == (False, None)


# ── the daily-loss stop: trips, flattens, then stays stopped ───────────────────

def test_daily_loss_flattens_then_returns_none_forever(guard):
    prime(guard, 100_000.0)
    mkt = Market()
    held = {"AAPL": 30, "AMZN": 10}
    # 1. above the limit: nothing happens
    assert guard.pre(mkt, Portfolio(positions=held, nw=96_000.0)) == (False, None)
    # 2. through the limit (-5.5 %): trips, flattens the LARGEST position first, priced through the bid so it fills
    stop, flat = guard.pre(mkt, Portfolio(positions=held, nw=94_500.0))
    assert stop and guard.tripped and "5.5%" in guard.reason
    assert (flat.symbol, flat.side, flat.quantity) == ("AAPL", "sell", 30)       # 30 x 100 = $3,000 > 10 x 200 = $2,000
    assert flat.price == pytest.approx((100.0 - 0.1) * 0.99, abs=0.01)
    # 3. the next call (same instant) does not repeat that exit, it sends the other one
    stop, flat = guard.pre(mkt, Portfolio(positions=held, nw=94_500.0))
    assert stop and (flat.symbol, flat.quantity) == ("AMZN", 10)
    # 4. both exits are in flight: quiet. Then they fill: flat, still stopped.
    assert guard.pre(mkt, Portfolio(positions=held, nw=94_500.0)) == (True, None)
    assert guard.pre(mkt, Portfolio(positions={}, nw=94_500.0)) == (True, None)
    # 5. even a full recovery does not lift it: only a new process does
    for nw in (100_000.0, 120_000.0, 100_000.0):
        assert guard.pre(mkt, Portfolio(nw=nw)) == (True, None)
    assert guard.tripped


def test_a_flatten_is_resent_if_it_did_not_fill(guard):
    prime(guard)
    held = Portfolio(positions={"AAPL": 5}, nw=90_000.0)
    assert guard.pre(Market(), held)[1] is not None
    assert guard.pre(Market(), held) == (True, None)          # in flight
    guard.clock_cell[0] += guard.resend_s + 0.1
    assert guard.pre(Market(), held)[1] is not None            # nothing filled: try again


def test_flatten_with_no_price_sends_nothing_rather_than_guessing(guard):
    prime(guard)
    blind = Market(mids={"AAPL": float("nan")}, bids={"AAPL": None}, asks={"AAPL": None})
    stop, flat = guard.pre(blind, Portfolio(positions={"AAPL": 5}, nw=80_000.0))
    assert stop and flat is None and guard.stats["flatten_no_price"] == 1


def test_short_positions_are_bought_back_through_the_ask(guard):
    prime(guard)
    stop, flat = guard.pre(Market(), Portfolio(positions={"AAPL": -7}, nw=80_000.0))
    assert (flat.side, flat.quantity) == ("buy", 7) and flat.price > 100.1


@pytest.mark.parametrize("bad_nw", [None, float("nan"), 0, -5, "oops"])
def test_unreadable_net_worth_never_trips_and_never_raises(guard, bad_nw):
    prime(guard)
    assert guard.pre(Market(), Portfolio(nw=bad_nw if bad_nw is not None else float("nan"))) == (False, None)
    assert not guard.tripped


def test_broken_portfolio_and_market_objects_do_not_raise(guard):
    class Boom:
        def net_worth(self, *a): raise RuntimeError("feed down")
        positions = None
    class DeadMarket:
        def mid_price(self, s): raise ConnectionError("gone")
    assert guard.pre(DeadMarket(), Boom()) == (False, None)
    assert guard.gross(DeadMarket(), Boom()) == 0.0


# ── the real bot: kill switch first, then signal logic ────────────────────────

def make_bot():
    bot = MyTrader()
    bot.now = lambda: 1000.0
    bot.guard = SessionGuard(max_pos=50, max_gross_frac=0.10, daily_loss_frac=0.05, clock=lambda: 1000.0)
    return bot


def test_on_tick_runs_the_guard_before_any_signal_logic(monkeypatch):
    bot = make_bot()
    called = []
    monkeypatch.setattr(bot, "_tick_core", lambda m, p: called.append(1) or sig())
    bot.on_tick(Market(), Portfolio(nw=100_000.0))                          # start of session: logic runs
    assert called == [1]
    held = Portfolio(positions={"AAPL": 5}, nw=90_000.0)
    out = bot.on_tick(Market(), held)                                       # -10 %: tripped, flatten, logic never called
    assert out.side == "sell" and called == [1]
    assert bot.on_tick(Market(), Portfolio(nw=150_000.0)) is None           # recovered, still stopped
    assert called == [1]


def test_signals_are_filtered_through_the_caps(monkeypatch):
    bot = make_bot()
    monkeypatch.setattr(bot, "_tick_core", lambda m, p: sig(qty=500))
    assert bot.on_tick(Market(), Portfolio(nw=100_000.0)) is None
    assert bot.guard.stats["max_pos"] == 1


@pytest.mark.parametrize("market", [
    Market(mids={}, bids={}, asks={}),                                                      # empty book, no symbols
    Market(bids={"AAPL": None, "AMZN": None}, asks={"AAPL": None, "AMZN": None}),           # both sides gone
    Market(bids={"AAPL": 99.9, "AMZN": 199.9}, asks={"AAPL": None, "AMZN": None}),          # one-sided
    Market(mids={"AAPL": 0.0, "AMZN": 0.0}),                                                # zero price
    Market(mids={"AAPL": float("nan"), "AMZN": float("nan")},
           bids={"AAPL": float("nan"), "AMZN": float("nan")}, asks={"AAPL": float("nan"), "AMZN": float("nan")}),   # NaN prices
])
def test_failure_injection_bot_returns_none_instead_of_raising(market):
    bot = make_bot()
    for _ in range(5):
        out = bot.on_tick(market, Portfolio(nw=100_000.0))
        assert out is None or isinstance(out, Signal)


def test_an_exception_inside_the_strategy_costs_one_tick_not_the_session(monkeypatch):
    bot = make_bot()
    monkeypatch.setattr(bot, "_tick_core", lambda m, p: 1 / 0)
    assert bot.on_tick(Market(), Portfolio(nw=100_000.0)) is None
    assert bot.tick_errors == 1
    monkeypatch.setattr(bot, "_tick_core", lambda m, p: sig())
    assert bot.on_tick(Market(), Portfolio(nw=100_000.0)) is not None        # next tick works


def test_insufficient_cash_means_no_order_from_the_flatten_free_path(monkeypatch):
    """Cash too low for even one share: the bot's own cash check says no; the guard adds nothing and raises nothing."""
    bot = make_bot()
    pf = Portfolio(cash=1.0, nw=100_000.0)
    assert not pf.can_buy("AAPL", 1, 100.0)
    out = bot.on_tick(Market(), pf)
    assert out is None or pf.can_buy(out.symbol, out.quantity, out.price)


@pytest.mark.asyncio
async def test_async_session_close_does_not_send_orders():
    """_NoFlattenBot.flatten_all_positions is a coroutine: at session close it must send nothing (the venue would reject it)."""
    from team.trader import _NoFlattenBot
    bot = _NoFlattenBot(make_bot())
    sent = []
    bot.send = lambda *a, **k: sent.append(a)                   # anything that tried to send would land here
    await asyncio.wait_for(bot.flatten_all_positions(), timeout=2)
    assert sent == []


# ── inside the simulator ──────────────────────────────────────────────────────

def run_sim(seed, ticks=400, bot=None):
    return SimSession().run(n_ticks=ticks, seed=seed, verbose=False,
                            strategies=[("my_bot", as_signal_fn(bot or MyTrader()))], symbols=["AAPL"])


def test_integration_bot_runs_a_whole_simulated_session():
    res = run_sim(seed=3)
    row = next(r for r in res.leaderboard if r["team_id"] == "my_bot")
    assert math.isfinite(row["net_worth"]) and row["net_worth"] > 0


def test_session_is_deterministic_under_a_seed():
    a, b = run_sim(seed=3).leaderboard, run_sim(seed=3).leaderboard
    assert [r["net_worth"] for r in a] == [r["net_worth"] for r in b]


def test_kill_switch_stops_a_losing_bot_in_the_simulator(monkeypatch):
    """A bot that buys every tick pays fees until net worth is below the limit; then it flattens and goes silent for good."""
    bot = MyTrader()
    bot.guard = SessionGuard(max_pos=10_000, max_gross_frac=10.0, daily_loss_frac=0.0005)
    sent = []

    def churn(market, portfolio):
        px = market.best_ask("AAPL") or market.mid_price("AAPL")
        return Signal(symbol="AAPL", side="buy", quantity=1, price=round(px * 1.01, 2)) if px else None

    monkeypatch.setattr(bot, "_tick_core", churn)
    inner = as_signal_fn(bot)

    def recording(*a):
        out = inner(*a)
        sent.append((bot.guard.tripped, out))
        return out

    res = SimSession().run(n_ticks=3000, seed=11, verbose=False, strategies=[("churn", recording)], symbols=["AAPL"])
    assert bot.guard.tripped, "fees alone should breach a 0.05 % loss limit"
    first = next(i for i, (t, _) in enumerate(sent) if t)
    after = [o for t, o in sent[first:] if o is not None]
    assert all(o.side == "sell" for o in after)                 # only exits after the trip
    assert len(after) <= 2                                       # one flatten order, maybe one resend: never a stream of orders
    final = next(r for r in res.leaderboard if r["team_id"] == "churn")
    assert final["net_worth"] > 0


# ── the startup self-test is part of the suite, not only of CI's separate step ─

def test_startup_selftest_passes(caplog):
    from team.selftest import selftest
    with caplog.at_level("INFO", logger="team.selftest"):
        assert selftest() is True
    assert "SELFTEST PASS" in caplog.text
