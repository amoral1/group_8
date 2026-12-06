"""Startup self-test: runs when the bot starts, logs SELFTEST PASS/FAIL, never blocks trading.

No shell command needed: it runs by itself every time the bot is started. It checks, on synthetic data,
that (1) the link learner recovers three planted lead-lag links with the right lag and sign, and (2) the
router picks the cheaper venue after fees and splits ties. A FAIL is logged loudly and the bot still starts.
"""
from __future__ import annotations

import logging
import os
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


def check_ml() -> tuple[bool, str]:
    """(1) the streaming features used in on_tick equal the vectorised training features on a synthetic session;
    (2) a missing artifact falls back (cost-gated momentum) instead of crashing; (3) the real artifact, if present, loads
    and predicts a probability in [0, 1] for a feature row."""
    import os
    import numpy as np
    from team import ml_signal as ML
    rng = np.random.default_rng(0)
    T = 400
    mark = 100 * np.exp(np.cumsum(rng.normal(0, 3e-4, (1, T)), 1)); lead = 50 * np.exp(np.cumsum(rng.normal(0, 3e-4, (1, T)), 1))
    bid, ask = mark * 0.9992, mark * 1.0008
    bq, aq, vol = rng.integers(10, 90, (1, T)).astype(float), rng.integers(10, 90, (1, T)).astype(float), rng.integers(0, 40, (1, T)).astype(float)
    bid[0, 50:60] = np.nan; ask[0, 50:60] = np.nan                       # an empty book for ten ticks
    vf = ML.vector_features(mark, bid, ask, bq, aq, vol, lead, 6, 1)
    sf = ML.StreamFeatures(6, 1)
    worst = 0.0
    for t in range(T):
        x = sf.update(mark[0, t], bid[0, t], ask[0, t], bq[0, t], aq[0, t], vol[0, t], lead[0, t])
        if x is not None:
            worst = max(worst, max(abs(a - vf[k][0, t]) / (abs(vf[k][0, t]) + 1e-3) for a, k in zip(x, ML.FEATURES)))
    ok1 = worst < 1e-3
    fb = ML.MLSignal("/nonexistent_models_dir")
    ok2 = fb.model is None and fb.cost_ok(0.5) and not fb.cost_ok(8.0)
    msg3 = "no artifact in ML_MODELS_DIR (fallback path active)"
    ok3 = True
    d = os.environ.get("ML_MODELS_DIR", "models")
    real = ML.MLSignal(d)
    if real.model is not None:
        p = float(real.model.predict_proba(np.asarray(vf and [[vf[k][0, 300] for k in ML.FEATURES]]))[0, -1])
        ok3 = 0.0 <= p <= 1.0
        msg3 = f"artifact v{real.meta.get('version')} loaded, p={p:.3f}, break-even {real.breakeven_bp:.2f}bp"
    return ok1 and ok2 and ok3, f"ML features stream==train (max rel diff {worst:.1e}), fallback {'ok' if ok2 else 'BAD'}, {msg3}"


def check_finale() -> tuple[bool, str]:
    """Phase 5: the desk-tell table reads as the size rule, the headline scorer answers fast and stays quiet on a neutral headline."""
    from team.news import NewsScorer
    from team.tells import TellDesk
    d = TellDesk()
    rule = [d.direction(q) for q in range(1, 9)]
    sc = NewsScorer(os.environ.get("ML_MODELS_DIR", "models"))
    up, flat = sc.decide("Acme beats estimates and raises guidance"), sc.decide("Acme opens new office in Austin")
    ok = d.loaded and rule == [0, 0, 1, -1, -1, 1, 0, 0] and up.direction == 1 and flat.direction == 0 and up.ms < 500
    return ok, (f"tells {'table ok' if d.loaded and rule == [0, 0, 1, -1, -1, 1, 0, 0] else 'TABLE MISSING/UNEXPECTED ' + str(rule)}; "
                f"news {sc.active_name} up={up.direction:+d} neutral={flat.direction:+d} {up.ms:.1f}ms")


def selftest() -> bool:
    try:
        ok1, m1 = check_links()
        ok2, m2 = check_routing()
        ok4, m4 = check_ml()
        ok5, m5 = check_finale()
    except Exception as exc:                                # a broken self-test must not stop the bot
        log.error("SELFTEST ERROR: %r (bot continues)", exc)
        return False
    ok = ok1 and ok2 and ok4 and ok5
    level = log.info if ok else log.error
    level("SELFTEST %s | %s | %s | %s | %s", "PASS" if ok else "FAIL", m1, m2, m4, m5)
    return ok
