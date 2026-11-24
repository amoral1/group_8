"""Startup self-test: runs when the bot starts, logs SELFTEST PASS/FAIL, never blocks trading.

No shell command needed: it runs by itself every time the bot is started. It checks, on synthetic data,
that (1) the link learner recovers three planted lead-lag links with the right lag and sign, (2) the
router picks the cheaper venue after fees and splits ties, and (3) every Phase 3 risk guard actually fires
(the RISK GUARD lines logged during this check are synthetic and sit between SELFTEST RISK begin / end).
A FAIL is logged loudly and the bot still starts.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import os
import random
import tempfile

from team.links import LinkLearner
from team.risk import RiskConfig, RiskGuard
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


def check_risk() -> tuple[bool, str]:
    """Drive a scratch RiskGuard through one scenario per guard and confirm each fired. Touches no real file."""
    tmp = tempfile.mkdtemp(prefix="risk_selftest_")
    t = [1000.0]
    cfg = dataclasses.replace(RiskConfig(), kill_file=os.path.join(tmp, "KILL"),
                              kill_flatten_file=os.path.join(tmp, "KILL_FLATTEN"))

    def fresh() -> RiskGuard:
        g = RiskGuard(cfg, clock=lambda: t[0])
        g.on_equity("V1", 225_000.0)
        return g

    def hold(g, **p):
        for s, (q, px) in p.items():
            g.mark[s] = g.cost[s] = px
        g.sync_positions("V1", {s: q for s, (q, _) in p.items()})

    def ask(g, s, side, q, px, **kw):
        return g.check_order(s, side, q, px, bid=px - 0.05, ask=px + 0.05, **kw)

    res: dict[str, bool] = {}
    logging.getLogger("team.risk").warning("SELFTEST RISK begin: the RISK GUARD lines below are synthetic")
    g = fresh(); hold(g, A=(700, 20.0))
    res["POSITION"] = ask(g, "A", "buy", 100, 20.0).qty == 50
    g = fresh(); d = ask(g, "M", "buy", 500, 650.0)
    res["NOTIONAL"] = d.guard == "NOTIONAL" and d.qty == 17
    g = fresh(); res["COLLAR"] = g.check_order("A", "buy", 1, 105.0, bid=99.9, ask=100.1).guard == "COLLAR"
    g = fresh(); hold(g, A=(5, 100.0))
    res["SPREAD"] = g.check_order("B", "buy", 1, 100.0, bid=97.0, ask=103.0).guard == "SPREAD"
    g = fresh()
    for i in range(4):
        ask(g, f"S{i}", "buy", 1, 50.0); g.reserve(f"S{i}", "buy", 1)
    res["RATE"] = ask(g, "S9", "buy", 1, 50.0).guard == "RATE"
    g = fresh(); hold(g, A=(40, 100.0)); g.on_marks({"A": 95.0})
    res["STOP_LOSS"] = bool(g.poll())
    g = fresh(); g.on_equity("V1", 225_000 * 0.94); g.poll()
    res["REDUCE_ONLY"] = ask(g, "B", "buy", 1, 100.0).guard == "REDUCE_ONLY"
    g = fresh(); hold(g, A=(10, 100.0)); g.on_equity("V1", 225_000 * 0.89)
    res["KILL (session loss)"] = bool(g.poll()) and g.kill.active and g.kill.flatten
    g = fresh(); open(cfg.kill_file, "w").close(); g.poll(); on = g.kill.active
    os.remove(cfg.kill_file); g.poll()
    res["KILL (human file)"] = on and not g.kill.active
    g = fresh()
    for n in (1, 2, 3, 4):
        t[0] += 1; g.on_reject_total(n)
    res["KILL (rejects)"] = g.kill.active
    g = fresh(); g.on_event("TRADING_HALT", {"symbol": "A"})
    res["HALT"] = ask(g, "A", "buy", 1, 20.0).guard == "HALT"
    g.on_event("TRADING_RESUMED", {"symbol": "A"})
    res["RESUME"] = ask(g, "A", "buy", 1, 20.0).guard == "RESUME"
    t[0] += 4
    g = fresh(); g.on_event("CALENDAR_EVENT", {"affected": ["A"], "pct": -0.05})
    res["SHOCK"] = ask(g, "A", "buy", 20, 20.0).qty == 10
    g = fresh(); g.on_event("SSR_ON", {"symbol": "A"})
    res["SSR"] = ask(g, "A", "sell", 5, 20.0, allow_short=True, short_cap=150).guard == "SSR"
    logging.getLogger("team.risk").warning("SELFTEST RISK end")
    bad = [k for k, v in res.items() if not v]
    return not bad, (f"risk guards {len(res) - len(bad)}/{len(res)} fire" + (f" (NOT firing: {', '.join(bad)})" if bad else ""))


def selftest() -> bool:
    try:
        ok1, m1 = check_links()
        ok2, m2 = check_routing()
        ok3, m3 = check_risk()
    except Exception as exc:                                # a broken self-test must not stop the bot
        log.error("SELFTEST ERROR: %r (bot continues)", exc)
        return False
    ok = ok1 and ok2 and ok3
    level = log.info if ok else log.error
    level("SELFTEST %s | %s | %s | %s", "PASS" if ok else "FAIL", m1, m2, m3)
    return ok
