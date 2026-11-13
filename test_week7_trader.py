"""Offline checks for the Week 5 risk layer in team/trader.py. Run from the repo root in the codespace:

    PYTHONPATH=engine:. python test_week5_trader.py
"""
from shared.messages import Signal

import time

from team.trader import FLASH_MAX_AGE_S, FLASH_QTY, HARD_POSITION_CAP, MyTrader, POSITION_LIMIT, PENDING_TTL_S


class Market:
    def __init__(self, syms=("AMZN", "GOOGL")):
        self.syms, self._books = list(syms), {}
    def symbols(self): return self.syms
    def mid_price(self, s): return 100.0
    def best_bid(self, s): return 99.9
    def best_ask(self, s): return 100.1


class Portfolio:
    def __init__(self, nw=225_000.0, pos=None):
        self.cash, self.nw, self.positions = 225_000.0, nw, dict(pos or {})
    def net_worth(self, m=None): return self.nw
    def can_buy(self, s, q, p): return self.cash >= q * p
    def can_sell(self, s, q): return self.positions.get(s, 0) >= q


def fresh():
    t = MyTrader(); clock = [1000.0]; t.now = lambda: clock[0]
    t._start_nw = 225_000.0
    return t, clock


def buy(q, s="AMZN"): return Signal(symbol=s, side="buy", quantity=q, price=100.0)
def sell(q, s="AMZN"): return Signal(symbol=s, side="sell", quantity=q, price=100.0)


def test_cap_never_exceeded():
    t, clock = fresh(); m = Market()
    p = Portfolio(pos={"AMZN": 650})
    out = t._gate(buy(300), m, p)
    assert out.quantity == HARD_POSITION_CAP - 650, out        # trimmed to the room left
    assert t._gate(buy(50), m, p) is None                      # in-flight buy counts: room is 0
    clock[0] += PENDING_TTL_S + 1                              # unconfirmed buy expires...
    p.positions["AMZN"] = 750                                  # ...fill has landed
    assert t._gate(buy(1), m, p) is None                       # at the cap: nothing more
    assert HARD_POSITION_CAP < POSITION_LIMIT == 1000
    print("ok  buys trimmed/dropped at the hard cap (750 < limit 1000), in-flight buys counted")


def test_vlta_bid():
    t, _ = fresh(); t._cash = 225_000.0
    assert t.on_ipo("VLTA", 30.0, 34.0, 3500, {}) == (150, 34.0)    # top of range, so it can be allocated
    print("ok  VLTA bookbuild bid: 150 sh at the top of 30-34")


def flash(t, sym, pct): t.on_event("FLASH", "flash", {"symbol": sym, "pct": pct, "revert_ticks": 2, "tick": 1})


def test_flash_fade_up_sells_held():
    t, clock = fresh(); m = Market(); p = Portfolio(pos={"AMZN": 50})
    flash(t, "AMZN", 0.02); clock[0] += 0.3
    s = t.on_tick(m, p)
    assert (s.symbol, s.side, s.quantity, s.price) == ("AMZN", "sell", FLASH_QTY, 99.9), s
    assert t.flash_answered == 1 and abs(t.flash_react[0] - 0.3) < 1e-9
    print("ok  flash up: sells FLASH_QTY at the bid on that symbol, react 0.3 s")


def test_flash_fade_down_buys():
    t, clock = fresh(); m = Market(); p = Portfolio()
    flash(t, "GOOGL", -0.02); clock[0] += 0.5
    s = t.on_tick(m, p)
    assert (s.symbol, s.side, s.quantity, s.price) == ("GOOGL", "buy", FLASH_QTY, 100.1), s
    print("ok  flash down: buys FLASH_QTY at the ask")


def test_flash_up_no_inventory_falls_back_to_one_share():
    t, clock = fresh(); m = Market(); p = Portfolio()
    flash(t, "AMZN", 0.02); clock[0] += 0.5
    s = t.on_tick(m, p)
    assert (s.symbol, s.side, s.quantity) == ("AMZN", "buy", 1), s
    print("ok  flash up with nothing held: 1-share resting buy still answers the flash")


def test_flash_halted_symbol_and_expiry():
    t, clock = fresh(); m = Market(); p = Portfolio()
    t.on_event("TRADING_HALT", "h", {"symbol": "AMZN"})
    flash(t, "AMZN", -0.02); clock[0] += 0.5
    assert t.on_tick(m, p) is None and t.flash_answered == 0   # no order into a halted symbol
    assert not t._flashes                                       # consumed, not retried forever
    t2, c2 = fresh(); m2 = Market(); m2.best_bid = lambda s: None
    flash(t2, "AMZN", 0.02); c2[0] += FLASH_MAX_AGE_S + 1
    assert t2.on_tick(m2, Portfolio()) is None and not t2._flashes
    print("ok  halted symbol gets no flash order; stale flash expires")


def test_one_order_per_tick_and_no_cancels():
    t, clock = fresh(); m = Market(); p = Portfolio(pos={"AMZN": 400})
    for i in range(5):
        flash(t, "AMZN", 0.02)
    sent = 0
    for _ in range(10):
        clock[0] += 0.5
        s = t.on_tick(m, p)
        sent += s is not None
    assert sent <= 10 and t.flash_answered == 5
    assert not hasattr(t, "cancel") and "cancel" not in " ".join(dir(t)).replace("_cancel", "")
    print("ok  at most one order per tick (quota is 8 per tick), the bot never cancels")


def test_hot_path_constant_time():
    t, clock = fresh(); m = Market(); p = Portfolio()
    def run(n):
        t0 = time.perf_counter()
        for _ in range(n):
            clock[0] += 0.5; t.on_tick(m, p)
        return (time.perf_counter() - t0) / n * 1e6
    first = run(2000); [run(5000) for _ in range(4)]; last = run(2000)
    assert last < max(3 * first, 200), (first, last)       # does not grow with history; well under a 200 ms budget
    print(f"ok  hot path O(1): {first:.0f} us/tick at the start, {last:.0f} us after 20k ticks")


def test_never_oversell():
    t, _ = fresh(); m = Market(); p = Portfolio(pos={"AMZN": 20})
    assert t._gate(sell(50), m, p).quantity == 20
    assert t._gate(sell(5, "GOOGL"), m, p) is None
    print("ok  sells limited to shares held (never short)")


def test_halt_resume():
    t, clock = fresh(); m = Market(); p = Portfolio()
    t.on_event("TRADING_HALT", "halt", {"symbol": "AMZN"})
    assert t._gate(buy(5), m, p) is None and t._gate(sell(5), m, Portfolio(pos={"AMZN": 9})) is None
    assert t._gate(buy(5, "GOOGL"), m, p) is not None           # other symbols unaffected
    clock[0] += 300
    t.on_event("TRADING_RESUMED", "resumed", {"symbol": "AMZN"})
    assert t._gate(buy(5), m, p) is not None                    # trades again after resume
    assert t._owed and t._owed["syms"] == ["AMZN"]
    clock[0] += 16
    sig = t.on_tick(m, p)                                       # fallback proves activity
    assert sig is not None and sig.symbol == "AMZN", sig
    t.on_event("MARKET_HALT", "x", {}); assert t._gate(buy(1), m, p) is None
    clock[0] += 900; t.on_event("MARKET_RESUMED", "x", {})
    assert t._gate(buy(1, "GOOGL"), m, p) is not None
    print("ok  halt blocks that symbol only; resume re-enables and an order follows within 15 s; market halt too")


def test_plan_clock_shifted():
    t, clock = fresh()
    from team.shock_bot import Plan
    t.plans["AMZN"] = Plan("AMZN", "ride", 100.0, 0.06, 0.0, clock[0], 30.0)
    t.on_event("TRADING_HALT", "h", {"symbol": "AMZN"}); clock[0] += 300
    t.on_event("TRADING_RESUMED", "r", {"symbol": "AMZN"})
    assert abs((clock[0] - t.plans["AMZN"].t0) - 0.0) < 301 and t.plans["AMZN"].t0 == 1300.0
    print("ok  plan age excludes the halt")


def test_margin_and_liquidation_guard():
    t, _ = fresh(); m = Market()
    assert t._gate(buy(5), m, Portfolio(nw=170_000)) is None    # < 80 % of start: no buying
    assert t._gate(sell(5), m, Portfolio(nw=170_000, pos={"AMZN": 9})) is not None   # selling still allowed
    t2, _ = fresh(); t2.on_event("MARGIN_CALL", "m", {})
    assert t2._gate(buy(5), m, Portfolio()) is None
    t3, _ = fresh(); t3.on_event("LIQUIDATION", "l", {})
    assert t3.on_tick(m, Portfolio()) is None
    print("ok  net-worth floor / margin call stop buying, selling stays open; liquidation stops the bot")


if __name__ == "__main__":
    for f in [test_vlta_bid, test_flash_fade_up_sells_held, test_flash_fade_down_buys,
              test_flash_up_no_inventory_falls_back_to_one_share, test_flash_halted_symbol_and_expiry,
              test_one_order_per_tick_and_no_cancels, test_hot_path_constant_time, test_cap_never_exceeded, test_never_oversell, test_halt_resume,
              test_plan_clock_shifted, test_margin_and_liquidation_guard]:
        f()
    print("ALL WEEK 7 CHECKS PASSED")
