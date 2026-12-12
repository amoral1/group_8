"""team/guard.py: the session kill switch that sits at the TOP of MyTrader.on_tick, before any signal logic.

Three rules, all measured from facts the bot can see on every tick (positions, marks, net worth):

  MAX_POS    a per-symbol share cap. An order that would push |position| past it is dropped.
  MAX_GROSS  a cap on the sum of |position| x mark across symbols (as a fraction of starting net worth).
  DAILY_LOSS net worth down more than `daily_loss_frac` from where the session started: flatten, then LATCH.

After the latch the guard flattens one position per call (largest notional first, repriced through the touch so it
fills) and, once everything is flat, `pre()` returns (True, None) for the rest of the session: the bot sends nothing
and stays stopped. Nothing resets the latch except a new process: that is deliberate, an unattended bot must not
decide on its own that the emergency is over.

The defaults are several times what the Dec 6 finale session ever used (largest position 19 shares, gross about
$27k on about $450k, deepest dip below the start 1.4%), so they would not have changed that session.
Switch off with SESSION_GUARD=off; tune with GUARD_MAX_POS, GUARD_MAX_GROSS_FRAC, GUARD_DAILY_LOSS_FRAC.

Only standard library and shared.messages.Signal. Never raises: a market or portfolio it cannot read is treated as
"no information", which means drop the order, not crash.
"""
from __future__ import annotations

import logging
import math
import os
import time
from collections import Counter
from typing import Callable

from shared.messages import Signal

log = logging.getLogger("team.guard")


def _num(x) -> float | None:
    """A finite positive float, or None (None, NaN, inf, zero, negative, strings all become None)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


class SessionGuard:
    def __init__(self, max_pos: int | None = None, max_gross_frac: float | None = None,
                 daily_loss_frac: float | None = None, slip: float = 0.01, resend_s: float = 2.0,
                 enabled: bool | None = None, clock: Callable[[], float] = time.time) -> None:
        self.max_pos = int(max_pos if max_pos is not None else _env_float("GUARD_MAX_POS", 100))
        self.max_gross_frac = max_gross_frac if max_gross_frac is not None else _env_float("GUARD_MAX_GROSS_FRAC", 0.25)
        self.daily_loss_frac = daily_loss_frac if daily_loss_frac is not None else _env_float("GUARD_DAILY_LOSS_FRAC", 0.05)
        self.enabled = enabled if enabled is not None else os.environ.get("SESSION_GUARD", "on").lower() != "off"
        self.slip, self.resend_s, self.clock = slip, resend_s, clock
        self.start_nw: float | None = None
        self.tripped = False
        self.reason = ""
        self.stats: Counter = Counter()           # what fired, for the log and the tests
        self._sent: dict[str, float] = {}         # symbol -> when the last flatten order went out

    # ── reading the world safely ────────────────────────────────────────────
    @staticmethod
    def _positions(portfolio) -> dict[str, int]:
        raw = getattr(portfolio, "positions", None) or {}
        out = {}
        for sym, q in dict(raw).items():
            try:
                q = int(q)
            except (TypeError, ValueError):
                continue
            if q:
                out[sym] = q
        return out

    @staticmethod
    def _mark(market, sym: str) -> float | None:
        try:
            return _num(market.mid_price(sym))
        except Exception:                                       # a market that cannot answer is "no price"
            return None

    @staticmethod
    def _nw(market, portfolio) -> float | None:
        try:
            try:
                v = portfolio.net_worth(market)
            except TypeError:
                v = portfolio.net_worth()
        except Exception:
            return None
        return _num(v)

    def gross(self, market, portfolio) -> float:
        total = 0.0
        for sym, q in self._positions(portfolio).items():
            px = self._mark(market, sym)
            if px is not None:
                total += abs(q) * px
        return total

    # ── the latch ───────────────────────────────────────────────────────────
    def _trip(self, why: str) -> None:
        if not self.tripped:
            self.tripped, self.reason = True, why
            log.error("SESSION GUARD TRIPPED: %s -> flatten, then no more orders", why)

    def pre(self, market, portfolio) -> tuple[bool, Signal | None]:
        """Call FIRST in on_tick. Returns (stop, signal): when stop is True, return `signal` (maybe None) and do nothing else."""
        if not self.enabled:
            return False, None
        nw = self._nw(market, portfolio)
        if self.start_nw is None and nw is not None:
            self.start_nw = nw
        if not self.tripped and nw is not None and self.start_nw:
            loss = (self.start_nw - nw) / self.start_nw
            if loss >= self.daily_loss_frac:
                self._trip(f"net worth down {loss:.1%} from the session start (limit {self.daily_loss_frac:.1%})")
        if not self.tripped:
            return False, None
        return True, self._flatten(market, portfolio)

    def _flatten(self, market, portfolio) -> Signal | None:
        pos = self._positions(portfolio)
        now = self.clock()
        best: tuple[float, str, int] | None = None
        for sym, q in pos.items():
            if now - self._sent.get(sym, -1e18) < self.resend_s:
                continue                                         # an exit for this symbol is already in flight
            px = self._mark(market, sym)
            key = abs(q) * (px or 1.0)
            if best is None or key > best[0]:
                best = (key, sym, q)
        if best is None:
            return None                                          # flat (or all exits in flight): stay quiet
        _, sym, q = best
        side = "sell" if q > 0 else "buy"
        touch = None
        try:
            touch = _num(market.best_bid(sym) if q > 0 else market.best_ask(sym))
        except Exception:
            pass
        mid = self._mark(market, sym)
        base = touch or mid
        if base is None:
            self.stats["flatten_no_price"] += 1
            return None                                          # cannot price it: do not guess
        px = round(base * (1 - self.slip if q > 0 else 1 + self.slip), 2)
        self._sent[sym] = now
        self.stats["flatten"] += 1
        return Signal(symbol=sym, side=side, quantity=abs(q), price=px)

    # ── the per-order check ─────────────────────────────────────────────────
    def filter(self, sig: Signal | None, market, portfolio) -> Signal | None:
        """Pass `sig` through, or drop it (return None) if it is malformed or would breach a cap. Closing orders always pass."""
        if sig is None or not self.enabled:
            return sig
        qty, px = int(getattr(sig, "quantity", 0) or 0), _num(getattr(sig, "price", None))
        if qty <= 0 or px is None:
            self.stats["bad_order"] += 1
            return None
        sign = 1 if sig.side == "buy" else -1
        pos = self._positions(portfolio)
        cur = pos.get(sig.symbol, 0)
        new = cur + sign * qty
        if abs(new) <= abs(cur):
            return sig                                           # it shrinks (or flips toward) flat: always allowed
        if abs(new) > self.max_pos:
            self.stats["max_pos"] += 1
            return None
        start = self.start_nw
        if start:
            mark = self._mark(market, sig.symbol) or px
            gross_after = self.gross(market, portfolio) - abs(cur) * mark + abs(new) * mark
            if gross_after > self.max_gross_frac * start:
                self.stats["max_gross"] += 1
                return None
        return sig
