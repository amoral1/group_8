"""Regression tests for the two failures RUNBOOK.md covers: "my bot disconnected" and "the book disappeared / price went stale".

Each test reproduces the symptom the run-book describes and asserts the action the run-book promises.
Run: PYTHONPATH=engine:. pytest tests/test_runbook.py -q
"""
from __future__ import annotations

import pytest

from shared.messages import Signal
from team.guard import SessionGuard
from team.trader import MyTrader
from test_guard import Market, Portfolio   # the same fakes the guard tests use (pytest puts tests/ on sys.path)


def bot_with_guard(**kw):
    bot = MyTrader()
    bot.now = lambda: 1000.0
    bot.guard = SessionGuard(clock=lambda: 1000.0, **kw)
    return bot


class FlakyMarket(Market):
    """Raises ConnectionError for the first `down` calls to mid_price, as a market view does when the socket dropped."""

    def __init__(self, down, **kw):
        super().__init__(**kw)
        self.down, self.calls = down, 0

    def mid_price(self, s):
        self.calls += 1
        if self.calls <= self.down:
            raise ConnectionError("socket closed")
        return super().mid_price(s)


# ── 1. "my bot disconnected" ──────────────────────────────────────────────────

def test_disconnect_costs_ticks_not_the_session(monkeypatch):
    """Symptom: the feed drops for a few ticks. Action promised: the bot sends nothing meanwhile, counts the errors,
    does NOT trip the kill switch, and trades again the moment the feed is back."""
    bot = bot_with_guard()
    buy = Signal(symbol="AAPL", side="buy", quantity=1, price=100.0)
    monkeypatch.setattr(bot, "_tick_core", lambda m, p: (m.mid_price("AAPL"), buy)[1])   # touching the market is what raises
    market = FlakyMarket(down=3)
    outs = [bot.on_tick(market, Portfolio(nw=100_000.0)) for _ in range(6)]
    assert outs[:3] == [None, None, None]                      # dark: nothing sent
    assert all(o is not None for o in outs[3:])                # back: trading again
    assert bot.tick_errors == 3
    assert not bot.guard.tripped                               # a disconnect is not a loss


def test_reconnect_resync_with_empty_positions_is_not_a_loss():
    """After a reconnect the portfolio can read as empty for a moment. Net worth is what trips the stop, so an empty
    position list with the same net worth must leave the kill switch alone."""
    g = SessionGuard(daily_loss_frac=0.05)
    g.pre(Market(), Portfolio(positions={"AAPL": 10}, nw=100_000.0))
    assert g.pre(Market(), Portfolio(positions={}, nw=99_900.0)) == (False, None)
    assert not g.tripped


# ── 2. "the book disappeared / the price went stale" ──────────────────────────

@pytest.mark.parametrize("market", [
    Market(mids={}, bids={}, asks={}),                                                          # book gone entirely
    Market(mids={"AAPL": float("nan")}, bids={"AAPL": None}, asks={"AAPL": None}),               # NaN mid, no touch
])
def test_book_disappears_while_stopped_out_no_price_guessed_then_exit_when_it_returns(market):
    """Symptom: no bid, no ask, no usable mid while we hold shares and the daily-loss stop has tripped. Action promised:
    send nothing (never an invented price), count it, and send the exit on the first tick the book is back."""
    g = SessionGuard(daily_loss_frac=0.05, clock=lambda: 0.0)
    held = Portfolio(positions={"AAPL": 8}, nw=100_000.0)
    g.pre(Market(), held)                                       # session start
    held.nw = 90_000.0
    assert g.pre(market, held) == (True, None)                  # tripped, but blind: nothing sent
    assert g.stats["flatten_no_price"] == 1
    stop, flat = g.pre(Market(), held)                          # the book is back
    assert stop and (flat.side, flat.quantity) == ("sell", 8)


def test_no_touch_but_a_mid_still_prices_the_exit():
    """Half a book is enough to get out: with no bid the exit is priced off the mid, through it by the slip."""
    g = SessionGuard(daily_loss_frac=0.05, clock=lambda: 0.0)
    held = Portfolio(positions={"AAPL": 8}, nw=100_000.0)
    g.pre(Market(), held)
    held.nw = 90_000.0
    stop, flat = g.pre(Market(bids={"AAPL": None}, asks={"AAPL": None}), held)
    assert stop and flat.side == "sell" and flat.price == pytest.approx(100.0 * 0.99, abs=0.01)


def test_orders_priced_off_a_dead_book_are_dropped():
    """A strategy order carrying a NaN/zero price (it read a stale or empty book) never reaches the venue."""
    g = SessionGuard()
    g.pre(Market(), Portfolio(nw=100_000.0))
    for px in (float("nan"), 0.0):
        assert g.filter(Signal(symbol="AAPL", side="buy", quantity=1, price=px), Market(), Portfolio(nw=100_000.0)) is None
    assert g.stats["bad_order"] == 2
