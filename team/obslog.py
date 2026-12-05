"""Structured session log: one machine-readable JSON object per line, one line per decision / order / fill / state.

Why: "what was the bot thinking at 14:32?" must be answerable from this file alone.  Every line carries
  t    epoch seconds (bot clock)      utc  HH:MM:SS (for humans and `scripts/explain.py 14:32`)
  ev   open | event | decision | order | fill | state | close      tick  the bot's own 1 Hz sample counter
plus the fields of that event type (see the methods below).  When no file is open every call returns immediately
(a single attribute test), so the hot path pays nothing in tests and profiling runs.
"""
from __future__ import annotations

import json
import time
from typing import Callable, Iterator


class ObsLog:
    def __init__(self) -> None:
        self._f = None
        self.on = False
        self.clock: Callable[[], float] = time.time
        self.n = 0
        self._sec = -1
        self._utc = ""

    # ── lifecycle ─────────────────────────────────────────────────────
    def open(self, path: str, session: str = "", clock: Callable[[], float] | None = None) -> None:
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._f = open(path, "a", buffering=1, encoding="utf-8")       # line-buffered: a crash loses at most the last line
        self.on = True
        if clock:
            self.clock = clock
        self._w("open", 0, session=session, path=path)

    def close(self) -> None:
        if self._f:
            self._w("close", 0, lines=self.n)
            self._f.close()
        self._f, self.on = None, False

    # ── writer ────────────────────────────────────────────────────────
    def _w(self, ev: str, tick: int, **kw) -> None:
        t = self.clock()
        s = int(t)
        if s != self._sec:                                              # format HH:MM:SS once per second, not per line
            self._sec = s
            self._utc = time.strftime("%H:%M:%S", time.gmtime(s))
        rec = {"t": round(t, 3), "utc": self._utc, "ev": ev, "tick": tick}
        rec.update(kw)
        self._f.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
        self.n += 1

    # ── event types ───────────────────────────────────────────────────
    def event(self, tick: int, name: str, msg: str = "", **kw) -> None:
        """A venue/session event (SESSION_OPEN, CALENDAR_EVENT, TRADING_HALT, IPO_*, AUCTION_RESULT ...)."""
        if self.on:
            self._w("event", tick, name=name, msg=msg[:140], **kw)

    def decision(self, tick: int, sym: str, signal: str, **kw) -> None:
        """What the bot thought: src (ml/link/plan/gate), the signal (long/short/flat/blocked/dropped), why, p, cost_bp ..."""
        if self.on:
            self._w("decision", tick, sym=sym, signal=signal, **kw)

    def order(self, tick: int, sym: str, side: str, qty: int, px: float, venue: str = "single", src: str = "-", **kw) -> None:
        if self.on:
            self._w("order", tick, sym=sym, side=side, qty=qty, px=px, venue=venue, src=src, **kw)

    def fill(self, tick: int, sym: str, side: str, qty: int, px: float, venue: str = "single", **kw) -> None:
        if self.on:
            self._w("fill", tick, sym=sym, side=side, qty=qty, px=px, venue=venue, **kw)

    def state(self, tick: int, **kw) -> None:
        """Health + P&L + risk snapshot (every STATE_EVERY ticks): pnl, nw, risk, rejects, positions, latency, ml mode, hit rate."""
        if self.on:
            self._w("state", tick, **kw)


def read_log(path: str) -> list[dict]:
    """Parse a session log; a truncated final line (crash) is skipped, nothing else is."""
    return list(iter_log(path))


def iter_log(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
