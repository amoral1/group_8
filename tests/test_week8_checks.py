"""Offline checks for the Week 5 risk layer in team/trader.py. Run from the repo root in the codespace:

    PYTHONPATH=engine:. python test_week5_trader.py
"""
from shared.messages import Signal

import time

import pytest
import team.trader as _trader_mod

from team.trader import MarkMarketData, FLASH_MAX_AGE_S, FLASH_QTY, HARD_POSITION_CAP, MyTrader, POSITION_LIMIT, PENDING_TTL_S


@pytest.fixture(autouse=True)
def _links_on(monkeypatch):
    """The lead-lag layer is OFF by default for the finale (it lost money on held-out week-9 data); these Week 8 tests are about it."""
    monkeypatch.setattr(_trader_mod, "LINKS_ON", True)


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


# ── Week 8: lead-lag orders, routing, and two fake venues ─────────────────────

class MultiMarket:
    def __init__(self, mids, spread=0.1):
        self.mids, self.spread, self._books = dict(mids), spread, {}
    def symbols(self): return list(self.mids)
    def mid_price(self, s): return self.mids[s]
    def best_bid(self, s): return self.mids[s] - self.spread / 2
    def best_ask(self, s): return self.mids[s] + self.spread / 2


def test_link_order_direction_and_short_cap():
    from team.links import LinkLearner
    import random
    t, clock = fresh(); rnd = random.Random(1)
    t.learner = LinkLearner(seed=[{"leader": "A", "follower": "B", "lag": 5, "sign": -1}])
    m = MultiMarket({"A": 100.0, "B": 50.0, "C": 80.0}); p = Portfolio()
    sent = []
    for i in range(60):                                         # quiet market builds the leader's volatility
        clock[0] += 1.0
        for s in m.mids: m.mids[s] *= 1 + rnd.gauss(0, 0.0005)
        s = t.on_tick(m, p)
        if s and s.symbol == "B":                               # ordinary 2-sigma wiggles legitimately trigger the link too
            assert s.side in ("buy", "sell")
            p.positions["B"] = p.positions.get("B", 0) + (s.quantity if s.side == "buy" else -s.quantity)
    p.positions["B"] = 0; t._trig.clear(); clock[0] += 10.0
    m.mids["A"] *= 1.03; clock[0] += 1.0                        # leader jumps +3 %, link sign is -1: follower should FALL
    sig = t.on_tick(m, p)
    assert sig and (sig.symbol, sig.side, sig.quantity) == ("B", "sell", 40), sig    # shorts from flat
    for _ in range(8):                                          # keep jumping: the short stays within SHORT_CAP
        clock[0] += 5.0; m.mids["A"] *= 1.03
        s = t.on_tick(m, p)
        if s and s.side == "sell": p.positions["B"] = p.positions.get("B", 0) - s.quantity
    assert p.positions.get("B", 0) >= -150, p.positions
    print("ok  leader jump -> follower order in the predicted direction; short stays within the cap")


def test_routing_and_hub():
    from team.venues import Hub, Venue, best_route, nbbo
    t, clock = fresh()
    h = Hub(t, ["u1", "u2"]); t.hub = h
    for v, (b, a, tk) in zip(h.venues.values(), [(99.9, 100.1, 0.003), (99.92, 100.08, 0.0005)]):
        v.market, v.portfolio, v.connected, v.taker = MultiMarket({"B": (a + b) / 2}, a - b), Portfolio(), True, tk
    assert best_route(h.venues, "B", "buy") == "V2" and best_route(h.venues, "B", "sell") == "V2"
    bb, bv, ba, av = nbbo(h.venues, "B"); assert (bv, av) == ("V2", "V2")
    t.on_tick = lambda m, p: (setattr(t, "_sig_venue", "V2") or buy(1, "B"))    # strategy picks V2
    assert h.tick("V1", h.venues["V1"].market, h.venues["V1"].portfolio) is None  # parked for V2
    assert h.tick("V2", h.venues["V2"].market, h.venues["V2"].portfolio).symbol == "B"
    print("ok  routing: cheaper venue after fees; signal for V2 is sent by V2's own tick")


def test_two_fake_venues_end_to_end():
    import asyncio, json, math, random, time, websockets
    import trader.config as cfg
    from shared.messages import BookSnapshot, PortfolioUpdate, SessionEvent
    from team.links import LinkLearner
    from team.venues import run_venues
    SPEED, T0 = 25.0, time.time()
    sim = lambda: (time.time() - T0) * SPEED
    got = {"V1": [], "V2": []}
    JUMP = 70.0                                                  # sim second of the leader's jump
    def price(sym, st, off):
        base = {"A": 100.0, "B": 50.0, "C": 80.0}[sym] + off
        t = sim(); p = base * (1 + 0.0005 * math.sin(t * (1.3 + ord(sym) % 5)))
        if sym == "A" and t > JUMP: p *= 1.03                   # leader +3 %
        if sym == "B" and t > JUMP + 5: p *= 1 + 0.4 * 0.03     # follower echoes 40 % of it, 5 s later
        return p
    async def venue(name, port, off, taker):
        async def handler(ws):
            await ws.recv()                                      # handshake
            await ws.send(SessionEvent(event="FEE_SCHEDULE", message="fees", data={"taker": taker, "rebate": 0.0001}).model_dump_json())
            await ws.send(SessionEvent(event="SESSION_OPEN", message="open").model_dump_json())
            await ws.send(PortfolioUpdate(team_id="x", cash=250_000, positions={}, realized_pnl=0, unrealized_pnl=0,
                                          total_fees_paid=0, net_worth=250_000).model_dump_json())
            async def push():
                while True:
                    for s in "ABC":
                        p = price(s, None, off)
                        await ws.send(BookSnapshot(symbol=s, bids=[[p - .05, 100]], asks=[[p + .05, 100]],
                                                   mid_price=p, spread=.1, ref_price=p).model_dump_json())
                    await asyncio.sleep(0.02)
            task = asyncio.create_task(push())
            try:
                async for raw in ws:
                    m = json.loads(raw)
                    if m.get("type") == "place_order": got[name].append((sim(), m))
            finally:
                task.cancel()
        return await websockets.serve(handler, "127.0.0.1", port)
    async def main():
        s1 = await venue("V1", 18765, 0.0, 0.003); s2 = await venue("V2", 18766, 0.0, 0.0005)
        cfg.TICK_INTERVAL_SEC = 0.02
        t = MyTrader(); t.now = sim
        t.learner = LinkLearner(seed=[{"leader": "A", "follower": "B", "lag": 5, "sign": 1}])
        task = asyncio.create_task(run_venues(t, ["ws://127.0.0.1:18765", "ws://127.0.0.1:18766"]))
        await asyncio.sleep(4.0)                                 # ~90 sim seconds
        task.cancel(); s1.close(); s2.close()
        return t
    t = asyncio.run(main())
    assert got["V1"] and got["V2"], {k: len(v) for k, v in got.items()}   # orders reached BOTH venues
    assert t.hub.venues["V1"].market.mark("A") > 0 and isinstance(t.hub.venues["V1"].market, MarkMarketData)
    link = [(w, m) for v in got.values() for w, m in v if m["symbol"] == "B" and m["quantity"] == 40]
    assert link, "no link order on the follower"
    after = [(w, m) for w, m in link if w > JUMP]                # (before the jump, ordinary 2-sigma wiggles also trigger)
    assert after and all(m["side"] == "buy" for _, m in after), after   # predicted direction after +3 % leader jump: up
    assert any(JUMP <= w <= JUMP + 8 for w, _ in after), [w for w, _ in after]   # within the lag window
    assert all(m in [x for _, x in got["V2"]] for _, m in link), "link orders should route to the cheaper venue V2"
    print(f"ok  two fake venues: orders on both (V1 {len(got['V1'])}, V2 {len(got['V2'])}); "
          f"{len(link)} link order(s) on B, all buys, routed to the cheaper venue")


def test_link_size_follows_the_venue_fee():
    from team.links import Trigger
    from team.venues import Hub
    t, clock = fresh(); h = Hub(t, ["u1", "u2"]); t.hub = h
    for v, tk in zip(h.venues.values(), (0.04, 0.0008)):
        v.market, v.portfolio, v.connected, v.taker = MultiMarket({"B": 200.0}), Portfolio(), True, tk
    t._trig = [(clock[0], Trigger("A", "B", +1, 5, .5, 4.0))]
    s = t._link_signal(h.venues["V1"].market, h.venues["V1"].portfolio)
    assert t._sig_venue == "V2" and s.quantity == 40, (t._sig_venue, s)       # cheap venue wins, full size
    h.venues["V2"].connected = False                                          # only the 400 bps house venue left
    t._trig = [(clock[0], Trigger("A", "B", +1, 5, .5, 4.0))]
    s = t._link_signal(h.venues["V1"].market, h.venues["V1"].portfolio)
    assert t._sig_venue == "V1" and s.quantity == 1, (t._sig_venue, s)        # dear venue: 1 share
    print("ok  link size follows the fee: 40 sh at 8 bps, 1 sh at 400 bps; cheaper venue wins")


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
    for f in [test_link_size_follows_the_venue_fee, test_link_order_direction_and_short_cap, test_routing_and_hub, test_two_fake_venues_end_to_end, test_vlta_bid, test_flash_fade_up_sells_held, test_flash_fade_down_buys,
              test_flash_up_no_inventory_falls_back_to_one_share, test_flash_halted_symbol_and_expiry,
              test_one_order_per_tick_and_no_cancels, test_hot_path_constant_time, test_cap_never_exceeded, test_never_oversell, test_halt_resume,
              test_plan_clock_shifted, test_margin_and_liquidation_guard]:
        f()
    print("ALL WEEK 8 CHECKS PASSED")
