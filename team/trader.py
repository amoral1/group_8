"""
group_8 trader — Week 4 (market making: shorts unlock, post-only, opening auction,
the ORCA IPO, purchase window 1).

Base: ShockSwitchTrader (team/shock_bot.py), still long-only in practice: it never
shorts. On top of the Week 3 shock handling this file adds the three Week 4 checks:

  1. on_ipo      -> submit an indication in the ORCA bookbuild.
  2. post-cross  -> one small resting order AFTER the opening cross (continuous
                    trading), so we are not only active during the pre-open.
  3. rejects     -> count the venue's "Exchange error" replies and stop trading
                    at MAX_REJECTS (the check allows fewer than 10 rejected orders).

Run live:    TEAM_ID=group_8_trader_1 python -m team.trader
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging

from arena.trader import _AdaptedTraderBot
from shared.messages import Signal
from team.shock_bot import ShockSwitchTrader

log = logging.getLogger("team")

# ── shock reaction (Week 3, unchanged) ───────────────────────────────────
REACT_DEADLINE_S = 15.0     # ~15 venue ticks, well inside the 60-tick window
GIVE_UP_S = 45.0

# ── ORCA bookbuild ────────────────────────────────────────────────────────
IPO_QTY = 200               # shares we indicate for (cut pro-rata if oversubscribed)
IPO_CASH_FRAC = 0.03        # ...but never more than 3 % of our cash at the top price
IPO_CAP_FRAC = 0.75         # max price = lo + 0.75*(hi-lo): 27.00 on a 24-28 range

# ── opening cross / rejects ───────────────────────────────────────────────
POST_CROSS_DELAY_S = 2.0    # let the first continuous quotes appear
MAX_REJECTS = 8             # stop trading here; the check fails at 10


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

    async def flatten_all_positions(self) -> None:
        log.info("Session closed: NOT flattening (the venue would reject each order)")


class MyTrader(ShockSwitchTrader):
    def run(self) -> None:
        """Same as Trader.run(), but with the flatten-on-close behaviour removed."""
        asyncio.run(_NoFlattenBot(self).run())

    def __init__(self) -> None:
        super().__init__()
        self.announced: list[dict] = []
        self._owed: dict | None = None        # shock we have not yet traded on
        self._cash = 0.0                      # last cash seen, for IPO sizing
        self._in_auction = False              # True between SESSION_PREOPEN and the cross
        self._ready_t: float | None = None    # when continuous trading began (for us)
        self._probe_sent = False
        self._halted = False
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
            self._halted = False
            self._ready_t = None
            self.rejects.n = 0
            self.rejects.last = []
        if event == "SESSION_PREOPEN" or event == "AUCTION_INDICATIVE":
            self._in_auction = True
        elif event == "AUCTION_RESULT" and data.get("phase") == "open":
            self._in_auction = False
            self._ready_t = self.now()        # continuous trading starts now
        if event in ("CALENDAR_EVENT", "SHOCK"):
            syms = list(data.get("affected") or [])
            if not syms and data.get("symbol"):
                syms = [data["symbol"]]
            self._owed = {"t": self.now(), "syms": syms}
        if event != "AUCTION_INDICATIVE":     # one per tick during the auction: too noisy
            log.info("EVENT %-14s %s | %s | %s", event, self._stamp(data), message,
                     json.dumps(data, separators=(",", ":"), default=str)[:300])
        super().on_event(event, message, data)

    # ── ORCA IPO ────────────────────────────────────────────────────────

    def on_ipo(self, symbol: str, lo: float, hi: float, shares: int, data: dict):
        """One indication per bot (resubmitting replaces it); cash is only debited
        for shares actually allocated at pricing."""
        cap = round(lo + IPO_CAP_FRAC * (hi - lo), 2)
        by_cash = int(IPO_CASH_FRAC * self._cash / hi) if self._cash > 0 else IPO_QTY
        qty = max(1, min(IPO_QTY, by_cash, max(1, shares // 10)))
        log.info("IPO BID %s: %d shares, max price %.2f (range %.2f-%.2f, %d shares offered)",
                 symbol, qty, cap, lo, hi, shares)
        return qty, cap

    # ── trading ─────────────────────────────────────────────────────────

    def on_tick(self, market, portfolio):
        self._cash = float(getattr(portfolio, "cash", self._cash) or self._cash)
        if self.rejects.n >= MAX_REJECTS:
            if not self._halted:
                self._halted = True
                log.warning("REJECT BUDGET reached (%d): trading halted. Last: %s",
                            self.rejects.n, self.rejects.last)
            return None
        if self._ready_t is None and not self._in_auction:
            self._ready_t = self.now()        # joined after the cross: already continuous

        sig = super().on_tick(market, portfolio)
        if sig is not None:
            self._owed = None
            log.info("ORDER placed   %s  %s %d %s @ %.2f (plan=%s)", self._stamp({}), sig.side,
                     sig.quantity, sig.symbol, sig.price,
                     self.plans[sig.symbol].mode if sig.symbol in self.plans else "-")
            return sig
        return self._fallback(market, portfolio) or self._post_cross(market, portfolio)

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
        super().on_fill(side, symbol, quantity, price)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("trader.trader").setLevel(logging.DEBUG)   # shows "Ack: ..." lines
    MyTrader().run()
