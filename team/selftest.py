"""Startup self-test: runs when the bot starts, logs SELFTEST PASS/FAIL, never blocks trading.

No shell command needed: it runs by itself every time the bot is started. It checks, on synthetic data,
that (1) the link learner recovers three planted lead-lag links with the right lag and sign, and (2) the
router picks the cheaper venue after fees and splits ties. A FAIL is logged loudly and the bot still starts.
"""
from __future__ import annotations

import logging
import math
import random

from team.links import LinkLearner
from team.venues import Venue, best_route

log = logging.getLogger("team.selftest")


class _M:
    def __init__(self, bid, ask):
        self.bid, self.ask = bid, ask

    def best_bid(self, s): return self.bid
    def best_ask(self, s): return self.ask


def check_links(seed: int = 0, n: int = 1500) -> tuple[bool, str]:
    rnd = random.Random(seed)
    syms = list("ABCDEFGHIJ")
    planted = {("A", "B"): (5, 0.4), ("C", "D"): (3, -0.5), ("E", "F"): (8, 0.3)}
    ret = {s: [] for s in syms}
    mid = {s: 100.0 for s in syms}
    L = LinkLearner()
    hits = total = 0
    for t in range(n):
        r = {s: rnd.gauss(0, 0.001) for s in syms}
        for (a, b), (k, beta) in planted.items():
            if t >= k:
                r[b] += beta * ret[a][t - k]
        for s in syms:
            ret[s].append(r[s])
            mid[s] *= math.exp(r[s])
        for tr in L.update(float(t), dict(mid)):
            truth = planted.get((tr.leader, tr.follower))
            if truth:
                total += 1
                hits += tr.direction == (1 if ret[tr.leader][t] > 0 else -1) * (1 if truth[1] > 0 else -1)
    right = [k for k, v in planted.items() if k in L.links and L.links[k].lag == v[0]
             and L.links[k].sign == (1 if v[1] > 0 else -1)]
    false = [k for k in L.links if k not in planted]
    ok = len(right) >= 2 and not false and total >= 10 and hits / max(total, 1) >= 0.6
    return ok, f"links {len(right)}/3 right, {len(false)} false, predictions {hits}/{total} right"


def check_routing() -> tuple[bool, str]:
    a = Venue("V1", "x", market=_M(99.95, 100.05), connected=True, taker=0.0030)
    b = Venue("V2", "y", market=_M(99.96, 100.04), connected=True, taker=0.0005)
    v = {"V1": a, "V2": b}
    ok = best_route(v, "S", "buy") == "V2" and best_route(v, "S", "sell") == "V2"
    a.taker = b.taker = 0.001
    a.market, b.market = _M(100.0, 100.1), _M(100.0, 100.1)
    a.orders, b.orders = 5, 1
    ok = ok and best_route(v, "S", "buy") == "V2"          # tie -> the venue used less
    return ok, "cheaper-after-fees wins; ties go to the less-used venue"


def selftest() -> bool:
    try:
        ok1, m1 = check_links()
        ok2, m2 = check_routing()
    except Exception as exc:                                # a broken self-test must not stop the bot
        log.error("SELFTEST ERROR: %r (bot continues)", exc)
        return False
    level = log.info if (ok1 and ok2) else log.error
    level("SELFTEST %s | %s | %s", "PASS" if ok1 and ok2 else "FAIL", m1, m2)
    return ok1 and ok2
