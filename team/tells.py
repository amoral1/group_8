"""The house desk's tells: detect them on the public tape, say which way the desk will trade, check ourselves as we go.

What the week-9 history showed (scripts/train_tells.py): a tell is a small desk print (quantity <= 8) on its own.
Its SIZE carries the message and nothing else does (not its side, not momentum, not the book, not the time):
    sizes 3 and 6: a large desk order follows ~3 ticks later in the SAME direction as the tell   (~80 %)
    sizes 4 and 5: the large order goes the OPPOSITE way                                         (~80 %)
    sizes 1, 2, 7, 8: no information (50/50)  -> the bot takes no view
Random forest, gradient boosting and a one-hot logistic regression all land on the same 80.5 % on held-out sessions as this
lookup table; a logistic regression on the raw size cannot see it (49.9 %).

Live, the table is a PRIOR, not a promise: every large desk print that follows one of our tells is counted, the direction
for each size is re-estimated from prior + live counts, and a rolling hit-rate switch turns the layer off if the rule on
this venue turns out to differ from the history.
"""
from __future__ import annotations

import json
import logging
import os
from collections import deque
from dataclasses import dataclass, field

log = logging.getLogger("team.tells")

DESK = "house_desk"


@dataclass
class Tell:
    t: float
    venue: str
    sym: str
    q: int
    side: int                 # the tell's own side: +1 desk bought, -1 desk sold
    d: int                    # +1 buy / -1 sell: what we trade (0 = no view)
    resolved: bool = False
    acted: bool = False


@dataclass
class TellDesk:
    path: str = "models/tells_v1.json"
    tick_s: float = float(os.environ.get("TICK_SEC", "1.4"))     # measured on the Nov 20 tape: 1.40 s per venue tick
    prior_n: float = 60.0           # history counts as this many live observations
    margin: float = 0.15            # need P(follow) outside 0.5 +/- margin to take a view
    kill_window: int = 40
    kill_min: int = 30
    kill_below: float = 0.55
    killed: bool = False
    loaded: bool = False
    tell_max_qty: int = 8
    big_min_qty: int = 15
    isolation_ticks: int = 4
    horizon_ticks: int = 8
    prior: dict = field(default_factory=dict)          # q -> P(desk trades WITH the tell | a big order follows)
    live: dict = field(default_factory=dict)           # q -> [with, against] from resolved tells in this run
    last: dict = field(default_factory=dict)           # (venue, sym) -> time of the last desk print
    open: dict = field(default_factory=dict)           # (venue, sym) -> unresolved tells
    hits: deque = field(default_factory=lambda: deque(maxlen=40))
    seen: int = 0
    n_dir: int = 0

    def __post_init__(self) -> None:
        try:
            with open(self.path) as fh:
                meta = json.load(fh)
            self.tell_max_qty = int(meta["tell_max_qty"])
            self.big_min_qty = int(meta["big_min_qty"])
            self.isolation_ticks = int(meta["isolation_ticks"])
            self.horizon_ticks = int(meta["horizon_ticks"])
            self.prior = {int(q): float(r["p_follow_train"]) for q, r in meta["table"].items()}
            self.loaded = True
        except (OSError, ValueError, KeyError) as exc:
            self.killed = True
            log.warning("TELLS: no usable table (%r): the tell layer is OFF", exc)
        self.hits = deque(maxlen=self.kill_window)

    # ── the rule ──
    def p_follow(self, q: int) -> float:
        a, b = self.live.get(q, (0, 0))
        p0 = self.prior.get(q, 0.5)
        return (p0 * self.prior_n + a) / (self.prior_n + a + b)

    def direction(self, q: int) -> int:
        """+1: the desk will trade WITH the tell, -1: AGAINST it, 0: no view."""
        p = self.p_follow(q)
        return 1 if p > 0.5 + self.margin else -1 if p < 0.5 - self.margin else 0

    @property
    def hit_rate(self) -> float | None:
        return sum(self.hits) / len(self.hits) if self.hits else None

    # ── the tape ──
    def on_trade(self, venue: str, sym: str, qty: int, buyer: str, seller: str, now: float) -> Tell | None:
        """Feed every public print. Returns a Tell when this print is a tell with a direction we trust."""
        if buyer != DESK and seller != DESK:
            return None
        if buyer == DESK and seller == DESK:
            return None
        side = 1 if buyer == DESK else -1
        key = (venue, sym)
        prev = self.last.get(key)
        self.last[key] = now
        if qty >= self.big_min_qty:
            self._resolve(key, side, now)
            return None
        if qty > self.tell_max_qty:
            return None
        if prev is not None and now - prev <= self.isolation_ticks * self.tick_s:
            return None                                     # part of a run of desk prints: not a lone tell
        self.seen += 1
        d = self.direction(qty)
        tell = Tell(now, venue, sym, int(qty), side, d * side if d else 0)
        self.open.setdefault(key, []).append(tell)
        if len(self.open[key]) > 4:
            self.open[key].pop(0)
        if tell.d == 0 or self.killed:
            return None
        self.n_dir += 1
        return tell

    def _resolve(self, key: tuple, big_side: int, now: float) -> None:
        horizon = (self.horizon_ticks + 1) * self.tick_s
        for tl in self.open.pop(key, []):
            if tl.resolved or now - tl.t > horizon or now <= tl.t:
                continue
            tl.resolved = True
            with_tell = big_side == tl.side
            a, b = self.live.get(tl.q, (0, 0))
            self.live[tl.q] = (a + with_tell, b + (not with_tell))
            if tl.d:
                self.hits.append(1 if big_side == tl.d else 0)
                if (not self.killed and len(self.hits) >= self.kill_min and sum(self.hits) / len(self.hits) < self.kill_below):
                    self.killed = True
                    log.warning("TELLS: live hit rate %.0f%% over the last %d resolved tells: tell layer OFF",
                                100 * sum(self.hits) / len(self.hits), len(self.hits))

    def summary(self) -> str:
        hr = self.hit_rate
        return (f"tells seen {self.seen}, traded {self.n_dir}, live hit {('%.0f%%' % (100 * hr)) if hr is not None else 'n/a'} "
                f"over {len(self.hits)}{' KILLED' if self.killed else ''}; live (with/against) by size {dict(sorted(self.live.items()))}")
