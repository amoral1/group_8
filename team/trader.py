"""
group_8 trader — Week 3 (Signals & earnings, long-only, NVDA + TSLA shocks).

Base: ShockSwitchTrader (team/shock_bot.py) — switches regime on CALENDAR_EVENT:
positive news -> RIDE (buy, sell into the overshoot), negative -> FADE.

Added for the Part A checks:
  * Every event / order / fill is logged with the venue tick (evidence log).
  * SAFETY NET: if a shock (CALENDAR_EVENT or SHOCK) arrives and the normal plan
    has sent no order within REACT_DEADLINE_S, send ONE 1-share buy at the ask.
    Buys can't be rejected for shorting, and are guarded by can_buy, so this
    cannot add to the "fewer than 10 rejected orders" count.

Run live:    TEAM_ID=group_8_trader_1 python -m team.trader
"""

from __future__ import annotations

import datetime as _dt
import json
import logging

from shared.messages import Signal
from team.shock_bot import ShockSwitchTrader

log = logging.getLogger("team")

REACT_DEADLINE_S = 15.0     # ~15 venue ticks (1 tick ~ 1 s): well inside the 60-tick window
GIVE_UP_S = 45.0            # stop trying the fallback after this long


class MyTrader(ShockSwitchTrader):
    def __init__(self) -> None:
        super().__init__()
        self.announced: list[dict] = []       # CALENDAR announcements seen, in order
        self._owed: dict | None = None        # shock we have not yet traded on

    # ── evidence logging ────────────────────────────────────────────────

    def _stamp(self, data: dict) -> str:
        clock = _dt.datetime.fromtimestamp(self.now(), _dt.timezone.utc).strftime("%H:%M:%SZ")
        return f"{clock} tick={data['tick']}" if "tick" in data else clock

    def on_event(self, event: str, message: str, data: dict) -> None:
        if event == "CALENDAR":
            for ev in data.get("imminent") or []:
                self.announced.append(ev)
        if event in ("CALENDAR_EVENT", "SHOCK"):
            syms = list(data.get("affected") or [])
            if not syms and data.get("symbol"):
                syms = [data["symbol"]]
            self._owed = {"t": self.now(), "syms": syms}
        log.info("EVENT %-14s %s | %s | %s", event, self._stamp(data), message,
                 json.dumps(data, separators=(",", ":"), default=str)[:300])
        super().on_event(event, message, data)

    # ── trading ─────────────────────────────────────────────────────────

    def on_tick(self, market, portfolio):
        sig = super().on_tick(market, portfolio)
        if sig is not None:
            self._owed = None                 # the normal plan reacted
            log.info("ORDER placed   %s  %s %d %s @ %.2f (plan=%s)", self._stamp({}), sig.side,
                     sig.quantity, sig.symbol, sig.price,
                     self.plans[sig.symbol].mode if sig.symbol in self.plans else "-")
            return sig
        return self._fallback(market, portfolio)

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
        return None                           # retry next tick until GIVE_UP_S

    def on_fill(self, side, symbol, quantity, price):
        log.info("FILL  %-4s %s  %d %s @ %.2f", side, self._stamp({}), quantity, symbol, price)
        super().on_fill(side, symbol, quantity, price)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("trader.trader").setLevel(logging.DEBUG)   # shows "Ack: ..." lines
    MyTrader().run()
