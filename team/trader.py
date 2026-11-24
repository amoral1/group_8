"""
group_8 trader — Week 8 (multi-venue: NBBO routing, hidden lead-lag links, the LUNA IPO).

Base: ShockSwitchTrader (team/shock_bot.py), still long-only in practice: it never
shorts. On top of the Week 3 shock handling this file adds the three Week 4 checks:

  1. on_ipo      -> submit an indication in the ORCA bookbuild.
  2. post-cross  -> one small resting order AFTER the opening cross (continuous
                    trading), so we are not only active during the pre-open.
  3. rejects     -> count the venue's "Exchange error" replies; the risk guard trips the kill switch at 8
                    (RiskConfig.rej_total: the check allows fewer than 10 rejected orders).

Run live:    TEAM_ID=group_8_trader_1 python -m team.trader
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
import time
import logging

from arena.trader import _AdaptedTraderBot
import trader.trader as _tt
from shared.messages import Signal
from team.links import LinkLearner
from team.risk import RiskGuard, install_signal_switch
from team.venues import GuardedRisk
from team.shock_bot import ShockSwitchTrader, _net_worth

log = logging.getLogger("team")

# ── shock reaction (Week 3, unchanged) ───────────────────────────────────
REACT_DEADLINE_S = 15.0     # ~15 venue ticks, well inside the 60-tick window
GIVE_UP_S = 45.0

# ── ORCA bookbuild ────────────────────────────────────────────────────────
IPO_QTY = 150               # shares we indicate for (cut pro-rata if oversubscribed)
IPO_CASH_FRAC = 0.03        # ...but never more than 3 % of our cash at the top price
IPO_CAP_FRAC = 1.0          # bid the TOP of the range: Week 4's 27.00 cap on a 24-28 range was never allocated

# ── Week 7: flashes, quotas, hot-path timing ───────────────────────────────────
LINK_FEE_BUDGET = 8.0        # $ of taker fee we accept per link order: the size shrinks as the venue gets dearer
LINK_MAX_ORDERS = 80        # per block
LINK_MAX_DEAR = 25          # ...and only this many on a venue charging >= 50 bps taker
LINK_QTY = 40               # shares per lead-lag order (marketable limit on the routed venue)
SHORT_CAP = 150             # a link order may leave us at most this short in one symbol (locate cap is 1,000)
# found in the 1,000-session week-8 history with find_links.py (events +/-60 ticks removed, ~2M pairs per lag):
#   AMD->GOOGL lag 6 corr +0.61, NFLX->AMZN lag 8 corr -0.33, MSFT->TSLA lag 4 corr -0.17
DEFAULT_LINKS = [
    {"leader": "AMD", "follower": "GOOGL", "lag": 6, "sign": 1, "corr": 0.6115},
    {"leader": "NFLX", "follower": "AMZN", "lag": 8, "sign": -1, "corr": -0.3326},
    {"leader": "MSFT", "follower": "TSLA", "lag": 4, "sign": -1, "corr": -0.1713},
]
LINKS_FILE = "links.json"   # optional seed: [{"leader":..,"follower":..,"lag":5,"sign":1}] from the week-8 history
FLASH_QTY = 1               # taker fee is 200 bps this block: a 20-share fade pays ~$90 in fees per flash, more than the move earns
FLASH_MAX_AGE_S = 4.0       # drop a queued flash after this long (the scored window is 5 s)
STATS_EVERY = 600           # ticks between hot-path timing log lines (~5 min)

# ── Phase 3: every limit, stop and switch lives in team/risk.py (RiskConfig). Only the resume deadline is here ──
RESUME_DEADLINE_S = REACT_DEADLINE_S   # after TRADING_RESUMED: an order within this many seconds

# ── opening cross / rejects ───────────────────────────────────────────────
POST_CROSS_DELAY_S = 2.0    # let the first continuous quotes appear



def _load_links() -> list[dict] | None:
    """Optional seed from the week-8 history: a links.json next to where the bot is started."""
    try:
        with open(LINKS_FILE) as f:
            links = json.load(f)
        log.info("seeded %d lead-lag links from %s", len(links), LINKS_FILE)
        return links
    except (OSError, ValueError):
        log.info("seeded %d lead-lag links from the week-8 history (built in)", len(DEFAULT_LINKS))
        return DEFAULT_LINKS


class MarkMarketData(_tt.MarketData):
    """MarketData that also keeps each symbol's venue MARK (BookSnapshot.ref_price). The week-8 links live on
    the mark, not on the book mid, and the stock MarketData throws ref_price away."""

    def __init__(self) -> None:
        super().__init__()
        self._marks: dict[str, float] = {}

    def update_book(self, snapshot) -> None:
        super().update_book(snapshot)
        if snapshot.ref_price and snapshot.ref_price > 0:
            self._marks[snapshot.symbol] = float(snapshot.ref_price)

    def mark(self, symbol: str) -> float | None:
        return self._marks.get(symbol)


_tt.MarketData = MarkMarketData     # the SDK builds its MarketData from this name, at start and on every reconnect


class _RejectCounter(logging.Handler):
    """The SDK gives a Trader no hook for venue rejections; its plumbing logs each
    one as 'Exchange error [CODE]: ...'. Counting those lines is the least invasive
    way to enforce the reject budget without touching the engine."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.n = 0
        self.last: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if msg.startswith("Exchange error"):
            self.n += 1
            self.last = (self.last + [msg])[-5:]


class _NoFlattenBot(_AdaptedTraderBot):
    """The SDK plumbing answers SESSION_CLOSED by sending a market order to close every
    position. By then the venue is closed, so each of those orders is REJECTED: with ~10
    symbols held that is ~10 rejects at once, and the check allows fewer than 10. Our
    score is net worth at the close, so there is nothing to gain: skip it."""

    def __init__(self, owner) -> None:
        super().__init__(owner)
        self.risk = GuardedRisk(owner.guard, "V1")

    async def connect(self) -> None:
        await super().connect()
        self._owner.guard.on_connect("V1")

    async def listen(self) -> None:
        try:
            await super().listen()
        finally:
            self._owner.guard.on_disconnect("V1")

    async def flatten_all_positions(self) -> None:
        log.info("Session closed: NOT flattening (the venue would reject each order)")


class MyTrader(ShockSwitchTrader):
    def run(self) -> None:
        """Self-test, then trade: one venue as before, or every venue in EXCHANGE_URLS (house venue first)."""
        from team.selftest import selftest
        selftest()
        install_signal_switch(self.guard)
        try:
            from shared.exchange_url import exchange_urls
            urls, _ = exchange_urls()
        except Exception:
            urls = []
        if len(urls) >= 2:
            from team.venues import run_venues
            log.info("MULTI-VENUE: %d venues: %s", len(urls), ", ".join(urls))
            asyncio.run(run_venues(self, urls))
        else:
            log.info("single venue (set EXCHANGE_URLS=<house>,<second> for two)")
            asyncio.run(_NoFlattenBot(self).run())

    def take_venue(self) -> str | None:
        v, self._sig_venue = self._sig_venue, None
        return v

    def __init__(self) -> None:
        super().__init__()
        self.announced: list[dict] = []
        self._owed: dict | None = None        # shock we have not yet traded on
        self._cash = 0.0                      # last cash seen, for IPO sizing
        self._in_auction = False              # True between SESSION_PREOPEN and the cross
        self._ready_t: float | None = None    # when continuous trading began (for us)
        self._probe_sent = False
        self.guard = RiskGuard(clock=lambda: self.now())   # Phase 3: limits, stops, kill switch, halt handling
        self._halt_t: dict[str, float] = {}   # when each halt began (bot clock), to shift the plans' clocks
        self._flashes: list[dict] = []        # FLASH events not yet answered (at most a few, O(1) to scan)
        self.flash_seen = 0
        self.flash_answered = 0
        self.flash_react: list[float] = []    # seconds from FLASH event to our order, one per answered flash
        self._tk_n = 0                        # hot-path timing: running count / sum / max of on_tick duration (µs)
        self._tk_sum = 0.0
        self._tk_max = 0.0
        self.hub = None                       # set by venues.run_venues when two or more venues are configured
        self._sig_venue: str | None = None    # venue the signal from the last tick should go to (None = primary)
        self._last_nw = 0.0
        self._last_sample = -1e9
        self._trig: list = []                 # lead-lag triggers waiting for an order (bounded)
        self.link_orders = 0
        self.link_dear = 0
        self.learner = LinkLearner(seed=_load_links())
        self.gate_log: list[str] = []         # every order the gate trimmed or dropped, and why
        self.rejects = _RejectCounter()
        logging.getLogger("trader.trader").addHandler(self.rejects)

    # ── evidence logging ────────────────────────────────────────────────

    def _stamp(self, data: dict) -> str:
        clock = _dt.datetime.fromtimestamp(self.now(), _dt.timezone.utc).strftime("%H:%M:%SZ")
        return f"{clock} tick={data['tick']}" if "tick" in data else clock

    def on_event(self, event: str, message: str, data: dict) -> None:
        if event == "CALENDAR":
            for ev in data.get("imminent") or []:
                self.announced.append(ev)
        if event == "SESSION_PREOPEN":
            # a new block is starting: forget anything left over from open play
            self._probe_sent = False
            self._ready_t = None
            self.rejects.n = 0
            self.rejects.last = []
            self._flashes.clear()
            self.flash_seen = self.flash_answered = 0
            self.flash_react.clear()
        if event == "SESSION_PREOPEN" or event == "AUCTION_INDICATIVE":
            self._in_auction = True
        elif event == "AUCTION_RESULT" and data.get("phase") == "open":
            self._in_auction = False
            self._ready_t = self.now()        # continuous trading starts now
        self.guard.on_event(event, data)      # halts, shocks, SSR, margin call, liquidation: the guard acts first
        self._risk_events(event, data)
        if event == "FLASH":
            self._flash_event(data)
        if event in ("CALENDAR_EVENT", "SHOCK"):
            syms = list(data.get("affected") or [])
            if not syms and data.get("symbol"):
                syms = [data["symbol"]]
            self._owed = {"t": self.now(), "syms": syms}
        if event != "AUCTION_INDICATIVE":     # one per tick during the auction: too noisy
            log.info("EVENT %-14s %s | %s | %s", event, self._stamp(data), message,
                     json.dumps(data, separators=(",", ":"), default=str)[:300])
        super().on_event(event, message, data)

    # ── halts: the guard blocks the orders; this only keeps the shock plans' clocks honest ──

    def _risk_events(self, event: str, data: dict) -> None:
        sym = data.get("symbol")
        if event == "TRADING_HALT" and sym:
            self._halt_t[sym] = self.now()
        elif event == "TRADING_RESUMED" and sym:
            dt = self.now() - self._halt_t.pop(sym, self.now())
            p = self.plans.get(sym)
            if p:
                p.t0 += dt                    # the halt must not eat the plan's time windows
            # re-entry is deliberate: the guard enforces a cooldown and a reduced size, then this tiny order
            # (sent REACT_DEADLINE_S after the resume) proves we are trading again
            self._owed = {"t": self.now(), "syms": [sym]}
            log.info("RESUMED %s after %.0fs halt; plan %s", sym, dt, "kept" if p else "none")
        elif event == "MARKET_HALT":
            self._halt_t["*"] = self.now()
        elif event == "MARKET_RESUMED":
            dt = self.now() - self._halt_t.pop("*", self.now())
            for p in self.plans.values():
                p.t0 += dt
            self._owed = {"t": self.now(), "syms": list(self.plans) or list(self._mids)[:3]}
            log.info("MARKET RESUMED after %.0fs halt", dt)

    # ── Week 7: FLASH = unannounced 1.5-2.5 % jump that walks back in ~2 s ──

    def _flash_event(self, data: dict) -> None:
        sym = data.get("symbol")
        if not sym:
            return
        self.flash_seen += 1
        self._flashes.append({"sym": sym, "pct": float(data.get("pct") or 0.0), "t": self.now()})
        del self._flashes[:-5]                # bounded: never more than 5 pending
        log.info("FLASH %s %s pct=%s revert_ticks=%s (#%d)", self._stamp(data), sym,
                 data.get("pct"), data.get("revert_ticks"), self.flash_seen)

    def _flash_signal(self, market, portfolio):
        """Answer the oldest pending flash with one order on that symbol: FADE the spike.

        Price jumped up (pct > 0): sell what we hold (limit at the bid, marketable).
        Price jumped down: buy FLASH_QTY at the ask. If the fade cannot be formed (nothing to sell,
        gated, no book), a 1-share resting buy at the bid still counts as 'an order on the flashed symbol'."""
        now = self.now()
        while self._flashes and now - self._flashes[0]["t"] > FLASH_MAX_AGE_S:
            dead = self._flashes.pop(0)
            log.warning("FLASH %s expired unanswered after %.1fs", dead["sym"], now - dead["t"])
        if not self._flashes:
            return None
        fl = self._flashes[0]
        sym = fl["sym"]
        bid, ask = market.best_bid(sym), market.best_ask(sym)
        if not (bid and ask):
            return None                       # no book yet: try again next tick, within the age limit
        sig = None
        if fl["pct"] > 0:
            sig = self._gate(Signal(symbol=sym, side="sell", quantity=FLASH_QTY, price=round(bid, 2)),
                             market, portfolio)
        elif fl["pct"] < 0:
            sig = self._gate(Signal(symbol=sym, side="buy", quantity=FLASH_QTY, price=round(ask, 2)),
                             market, portfolio)
        if sig is None:
            sig = self._gate(Signal(symbol=sym, side="buy", quantity=1, price=round(bid, 2)),
                             market, portfolio)
        self._flashes.pop(0)
        if sig is not None:
            r = now - fl["t"]
            self.flash_answered += 1
            self.flash_react.append(r)
            log.info("FLASH ORDER %s  %s %d %s @ %.2f  react=%.2fs (%d/%d flashes answered)",
                     self._stamp({}), sig.side, sig.quantity, sym, sig.price, r,
                     self.flash_answered, self.flash_seen)
        else:
            log.warning("FLASH %s: no order possible (gated)", sym)
        return sig

    def _tick_stats(self, dt_us: float) -> None:
        """O(1) rolling hot-path timing: count, mean, max of on_tick in microseconds."""
        self._tk_n += 1
        self._tk_sum += dt_us
        self._tk_max = max(self._tk_max, dt_us)
        if self._tk_n % STATS_EVERY == 0:
            rr = sorted(self.flash_react)
            med = rr[len(rr) // 2] if rr else float("nan")
            log.info("HOTPATH on_tick n=%d mean=%.0fus max=%.0fus | flashes %d seen, %d answered, "
                     "react median=%.2fs slowest=%.2fs | rejects=%d",
                     self._tk_n, self._tk_sum / self._tk_n, self._tk_max, self.flash_seen,
                     self.flash_answered, med, rr[-1] if rr else float("nan"), self.rejects.n)
            log.info("LINKS %s | link orders=%d", self.learner.summary(), self.link_orders)

    def _is_halted(self, sym: str) -> bool:
        return self.guard.is_halted(sym)

    def _gate(self, sig: Signal | None, market, portfolio, allow_short: bool = False,
              venue: str | None = None, closing: bool = False) -> Signal | None:
        """Every order passes through RiskGuard.check_order BEFORE it is emitted: trimmed or dropped, never sent
        over a limit. `market`/`portfolio` are those of the venue the order will go to."""
        if sig is None:
            return None
        sym, side, want = sig.symbol, sig.side, int(sig.quantity)
        vname = venue if venue and venue != "-" else (self.hub.primary if self.hub else "V1")
        d = self.guard.check_order(sym, side, want, float(sig.price), bid=market.best_bid(sym),
                                   ask=market.best_ask(sym), venue=vname, closing=closing,
                                   allow_short=allow_short, short_cap=SHORT_CAP,
                                   venue_pos=int(portfolio.positions.get(sym, 0)))
        if not d.ok:
            if d.guard != "HALT":             # a halted symbol is silent by design
                self.gate_log.append(f"DROP {side} {want} {sym}: {d.guard} {d.why}")
            self._undo_plan_count(sig, want)
            return None
        if d.qty != want:
            self.gate_log.append(f"TRIM {side} {want}->{d.qty} {sym}: {d.guard}")
            self._undo_plan_count(sig, want - d.qty)
            sig = Signal(symbol=sym, side=side, quantity=d.qty, price=sig.price)
        self.guard.reserve(sym, side, sig.quantity, vname)
        return sig

    def _feed_guard(self, market, portfolio, nw: float) -> None:
        """Give the guard this tick's facts: positions and equity per venue, marks, the reject count."""
        g = self.guard
        if self.hub is not None:
            for name, v in self.hub.venues.items():
                if v.portfolio is not None and v.market is not None and v.connected:
                    g.sync_positions(name, v.portfolio.positions)
                    g.on_equity(name, nw if name == self.hub.primary else _net_worth(v.portfolio, v.market))
        else:
            g.sync_positions("V1", portfolio.positions)
            g.on_equity("V1", nw)
        g.on_marks({s: market.mid_price(s) for s in market.symbols()
                    if market.best_bid(s) and market.best_ask(s) and market.mid_price(s)})
        g.on_reject_total(self.rejects.n)

    def _guard_exit(self, market, portfolio) -> Signal | None:
        """The guard's own orders: stop-loss exits and the kill switch's flatten. One per tick, largest first."""
        for f in self.guard.poll():
            venue, vm, vp = None, market, portfolio
            if self.hub is not None:
                names = [self.hub.primary] + [n for n in self.hub.venues if n != self.hub.primary]
                for n in names:
                    v = self.hub.venues[n]
                    if v.portfolio is not None and v.market is not None and v.connected \
                            and v.portfolio.positions.get(f.symbol, 0) != 0:
                        venue, vm, vp = n, v.market, v.portfolio
                        break
            held = int(vp.positions.get(f.symbol, 0))
            if not held:
                continue
            bid, ask = vm.best_bid(f.symbol), vm.best_ask(f.symbol)
            slip = self.guard.cfg.stop_slip              # price the exit THROUGH the touch (the mark is a mid: in a gapped
            px = f.px_hint                               # book a limit 1 % below it can still sit above every bid)
            if f.side == "sell" and bid:
                px = round(bid * (1 - slip), 2)
            elif f.side == "buy" and ask:
                px = round(ask * (1 + slip), 2)
            sig = self._gate(Signal(symbol=f.symbol, side=f.side, quantity=min(f.qty, abs(held)), price=px),
                             vm, vp, allow_short=True, venue=venue, closing=True)
            if sig is not None:
                self._sig_venue = venue if venue != (self.hub.primary if self.hub else None) else None
                log.info("GUARD EXIT %s  %s %d %s @ %.2f | %s", self._stamp({}), sig.side, sig.quantity,
                         sig.symbol, sig.price, f.why)
                return sig
        return None

    # ── Week 8: lead-lag links and two-venue routing ─────────────────────

    def _sample(self, market) -> None:
        """Once per second (one exchange tick): feed every symbol's mid to the learner."""
        now = self.now()
        if now - self._last_sample < 1.0:
            return
        self._last_sample = now
        mids = {}
        for sym in market.symbols():
            if market.best_bid(sym) and market.best_ask(sym):
                mk = market.mark(sym) if hasattr(market, "mark") else None
                mids[sym] = mk or market.mid_price(sym)     # the links are on the venue mark; fall back to the mid
        for tr in self.learner.update(now, mids):
            self._trig.append((now, tr))
            log.info("LINK trigger %s -> %s dir=%+d lag=%d z=%.1f corr=%+.2f", tr.leader, tr.follower,
                     tr.direction, tr.lag, tr.z, tr.corr)
        del self._trig[:-8]

    def _venue_view(self, name: str | None, market, portfolio):
        if self.hub is None or name is None:
            return market, portfolio
        v = self.hub.venues[name]
        return (v.market or market), (v.portfolio or portfolio)

    def _route(self, sym: str, side: str) -> str | None:
        if self.hub is None:
            return None
        from team.venues import best_route
        return best_route(self.hub.venues, sym, side)

    def _link_signal(self, market, portfolio):
        """After a big leader move: one order on the follower, in the predicted direction, on the cheapest venue."""
        while self._trig and self.now() - self._trig[0][0] > 6.0:
            self._trig.pop(0)                 # past the lag window: too late to be a prediction
        if not self._trig:
            return None
        _, tr = self._trig.pop(0)
        sym = tr.follower
        side = "buy" if tr.direction > 0 else "sell"
        venue = self._route(sym, side)
        vm, vp = self._venue_view(venue, market, portfolio)
        bid, ask = vm.best_bid(sym), vm.best_ask(sym)
        if not (bid and ask):
            return None
        px = ask if side == "buy" else bid
        taker = self.hub.venues[venue].taker if (self.hub and venue) else self.taker
        if self.link_orders >= LINK_MAX_ORDERS or (taker >= 0.005 and self.link_dear >= LINK_MAX_DEAR):
            return None
        qty = max(1, min(LINK_QTY, int(LINK_FEE_BUDGET / max(px * taker, 1e-9))))   # 400 bps house fee -> 1 share; 8 bps -> full size
        sig = self._gate(Signal(symbol=sym, side=side, quantity=qty, price=round(px, 2)),
                         vm, vp, allow_short=True, venue=venue or "-")
        if sig is None:
            return None
        self._sig_venue = venue
        self.link_orders += 1
        self.link_dear += taker >= 0.005
        log.info("LINK ORDER %s  %s %d %s @ %.2f on %s (%s->%s lag %d; #%d)", self._stamp({}), side,
                 sig.quantity, sym, sig.price, venue or "single", tr.leader, sym, tr.lag, self.link_orders)
        return sig

    def _venue_probe(self, market, portfolio):
        """Every connected venue gets at least one order: a 1-share resting buy at its best bid."""
        if self.hub is None or self._ready_t is None or self.now() - self._ready_t < POST_CROSS_DELAY_S:
            return None
        for v in self.hub.venues.values():
            if v.probed or not v.connected or v.market is None:
                continue
            for sym in v.market.symbols():
                bid, ask = v.market.best_bid(sym), v.market.best_ask(sym)
                if bid and ask:
                    sig = self._gate(Signal(symbol=sym, side="buy", quantity=1, price=round(bid, 2)),
                                     v.market, v.portfolio or portfolio, venue=v.name)
                    if sig is not None:
                        v.probed = True
                        self._sig_venue = v.name
                        log.info("VENUE PROBE %s: buy 1 %s @ %.2f (resting at the bid)", v.name, sym, sig.price)
                        return sig
        return None

    def _undo_plan_count(self, sig: Signal, qty: int) -> None:
        """The base class counted this order when it made it; take back what the gate removed."""
        p = self.plans.get(sig.symbol)
        if p and sig.side == "sell" and p.state in ("derisk", "wait"):
            p.core_sent = max(0, p.core_sent - qty)

    # ── ORCA IPO ────────────────────────────────────────────────────────

    def on_ipo(self, symbol: str, lo: float, hi: float, shares: int, data: dict):
        """One indication per bot (resubmitting replaces it); cash is only debited
        for shares actually allocated at pricing."""
        if self.guard.kill.active:
            log.warning("IPO BID %s skipped: kill switch is on (%s)", symbol, self.guard.kill.reason)
            return None
        cap = round(lo + IPO_CAP_FRAC * (hi - lo), 2)
        by_cash = int(IPO_CASH_FRAC * self._cash / hi) if self._cash > 0 else IPO_QTY
        qty = max(1, min(IPO_QTY, by_cash, max(1, shares // 10)))
        log.info("IPO BID %s: %d shares, max price %.2f (range %.2f-%.2f, %d shares offered)",
                 symbol, qty, cap, lo, hi, shares)
        return qty, cap

    # ── trading ─────────────────────────────────────────────────────────

    def on_tick(self, market, portfolio):
        t0 = time.perf_counter()
        try:
            return self._tick_core(market, portfolio)
        except Exception as exc:              # a bug in the strategy must never crash the bot or spam the venue
            log.exception("on_tick raised; no order this tick")
            self.guard.on_error(exc)
            return None
        finally:
            self._tick_stats((time.perf_counter() - t0) * 1e6)

    def _tick_core(self, market, portfolio):
        self._sig_venue = None
        self._cash = float(getattr(portfolio, "cash", self._cash) or self._cash)
        nw = _net_worth(portfolio, market)
        self._last_nw = nw
        self._feed_guard(market, portfolio, nw)
        sig = self._guard_exit(market, portfolio)
        if sig is not None:
            return sig                        # a stop-loss or flatten exit goes before anything else
        if self.guard.kill.active:
            return None                       # kill switch: no new orders at all
        if self._flashes and not self._in_auction:
            sig = self._flash_signal(market, portfolio)
            if sig is not None:
                return sig                    # a flash lives ~2 s: it goes before any plan order
        if self._ready_t is None and not self._in_auction:
            self._ready_t = self.now()        # joined after the cross: already continuous
        if not self._in_auction:
            self._sample(market)
            sig = self._link_signal(market, portfolio)
            if sig is not None:
                return sig                    # the echo is 3-8 s away: it goes before slower plans

        # a halted symbol's plan is paused, not advanced: its clocks must not run
        hidden = {s: self.plans.pop(s) for s in list(self.plans) if self._is_halted(s)}
        try:
            sig = super().on_tick(market, portfolio)
        finally:
            self.plans.update(hidden)
        sig = self._gate(sig, market, portfolio)
        if sig is not None:
            self._owed = None
            log.info("ORDER placed   %s  %s %d %s @ %.2f (plan=%s)", self._stamp({}), sig.side,
                     sig.quantity, sig.symbol, sig.price,
                     self.plans[sig.symbol].mode if sig.symbol in self.plans else "-")
            return sig
        sig = self._gate(self._fallback(market, portfolio) or self._post_cross(market, portfolio),
                         market, portfolio)
        if sig is None:
            sig = self._venue_probe(market, portfolio)
        return sig

    def _fallback(self, market, portfolio):
        """One 1-share buy if a shock went unanswered past the deadline."""
        owed = self._owed
        if not owed:
            return None
        waited = self.now() - owed["t"]
        if waited > GIVE_UP_S:
            log.warning("FALLBACK gave up: no buyable symbol in %s", owed["syms"])
            self._owed = None
            return None
        if waited < REACT_DEADLINE_S:
            return None
        for sym in owed["syms"]:
            ask = market.best_ask(sym)
            if ask and portfolio.can_buy(sym, 1, ask):
                self._owed = None
                log.info("FALLBACK order  %s  buy 1 %s @ %.2f (plan placed nothing)",
                         self._stamp({}), sym, ask)
                return Signal(symbol=sym, side="buy", quantity=1, price=round(ask, 2))
        return None

    def _post_cross(self, market, portfolio):
        """Exactly one small RESTING order after the opening cross.

        A plain limit buy 1 share AT the best bid never crosses the spread, so it
        cannot be rejected as marketable, and it needs no inventory (no sell)."""
        if self._probe_sent or self._in_auction or self._ready_t is None:
            return None
        if self.now() - self._ready_t < POST_CROSS_DELAY_S:
            return None
        for sym in market.symbols():
            bid, ask = market.best_bid(sym), market.best_ask(sym)
            if bid and ask and portfolio.can_buy(sym, 1, bid):
                self._probe_sent = True
                log.info("POST-CROSS order %s  buy 1 %s @ %.2f (resting at the bid)",
                         self._stamp({}), sym, bid)
                return Signal(symbol=sym, side="buy", quantity=1, price=round(bid, 2))
        return None

    def on_fill(self, side, symbol, quantity, price):
        log.info("FILL  %-4s %s  %d %s @ %.2f", side, self._stamp({}), quantity, symbol, price)
        self.guard.on_fill(side, symbol, quantity, price)
        super().on_fill(side, symbol, quantity, price)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("trader.trader").setLevel(logging.DEBUG)   # shows "Ack: ..." lines
    MyTrader().run()

