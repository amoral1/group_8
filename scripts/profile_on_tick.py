"""Profile MyTrader.on_tick on REAL history ticks (week-8 history, 1 tick = 1 exchange second).

Method (so the numbers can be reproduced):
  * the trader is constructed exactly as in production (single venue, artifact loaded, structured log off unless --log);
  * a replay market serves the venue mark + top of book of 10 stocks for each tick of 3 whole sessions (7,200 ticks);
  * the bot clock advances 1.0 s per tick (the bot's own once-per-second sampling gate then fires on every tick);
  * every on_tick call is timed with time.perf_counter_ns() (monotonic, ns resolution), GC left ON as in production;
  * the first WARM ticks are reported separately (the link learner has not reached MIN_SAMPLES; it does less work);
  * cProfile is run on a separate pass so its overhead does not pollute the timing pass.

    PYTHONPATH=<repo>/engine:<repo>:. python scripts/profile_on_tick.py --learner ref     # before
    PYTHONPATH=... python scripts/profile_on_tick.py --learner fast                        # after
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import logging
import os
import pstats
import time

import numpy as np

CACHE = os.environ.get("W8_CACHE", os.path.expanduser("~/Downloads/week9_ml_signal/data/w8_cache.npz"))
STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "NFLX", "AMD", "INTC"]


class ReplayMarket:
    """Quacks like MarkMarketData for one replayed session."""

    def __init__(self, z, syms, s):
        self.z, self.ix, self.s, self.t = z, {k: i for i, k in enumerate(syms)}, s, 0
        self.names = [x for x in STOCKS if x in self.ix]

    def symbols(self): return self.names
    def _g(self, k, sym): return float(self.z[k][self.s, self.ix[sym], self.t])
    def mark(self, sym): return self._g("mark", sym)
    def mid_price(self, sym): return self._g("mark", sym)
    def best_bid(self, sym): v = self._g("bid1", sym); return v if np.isfinite(v) else None
    def best_ask(self, sym): v = self._g("ask1", sym); return v if np.isfinite(v) else None
    def top_qty(self, sym): return self._g("bq", sym), self._g("aq", sym)
    def take_volume(self, sym): return self._g("volume", sym)


class Pf:
    """Stub portfolio: fills at the order's limit price, no fees; net worth marks positions at the venue mark."""
    def __init__(self): self.cash, self.positions = 225_000.0, {}
    def net_worth(self, m=None):
        return self.cash + (sum(q * m.mark(s) for s, q in self.positions.items() if q) if m is not None else 0.0)
    def can_buy(self, *a): return True
    def can_sell(self, *a): return True


def build(learner: str, log_path: str | None, ml: str = "numpy"):
    from team import trader as T
    if learner == "ref":
        from team.links_ref import LinkLearner
        T.LinkLearner = LinkLearner
    t = T.MyTrader()
    if ml == "sklearn":
        t.ml._fast_batch = t.ml._fast = None                  # the original path: sklearn Pipeline.predict_proba per sample
    clock = [1000.0]
    t.now = lambda: clock[0]
    t._start_nw = 225_000.0
    if log_path and hasattr(t, "obs"):
        base = 1_795_207_200.0 - 1000.0                      # 2026-11-20 20:40:00Z: the Friday block's open, as a label for the replay
        t.obs.open(log_path, session="replay:w8-history", clock=lambda: base + clock[0])
    return t, clock


def run(learner: str, sessions: list[int], ticks: int, log_path: str | None = None, prof: cProfile.Profile | None = None, ml: str = "numpy"):
    Z = np.load(CACHE)
    syms = list(Z["syms"])
    z = {k: Z[k][sessions] for k in Z.files if k != "syms"}
    t, clock = build(learner, log_path, ml)
    pf = Pf()
    dts, sigs = [], 0
    for si in range(len(sessions)):
        mk = ReplayMarket(z, syms, si)
        for k in range(ticks):
            mk.t = k
            clock[0] += 1.0
            if prof:
                prof.enable()
            t0 = time.perf_counter_ns()
            sig = t.on_tick(mk, pf)
            dts.append(time.perf_counter_ns() - t0)
            if prof:
                prof.disable()
            if sig is not None:
                sigs += 1
                d = sig.quantity if sig.side == "buy" else -sig.quantity
                pf.positions[sig.symbol] = pf.positions.get(sig.symbol, 0) + d
                pf.cash -= d * sig.price
                t.on_fill(sig.side, sig.symbol, sig.quantity, sig.price)      # the exchange's fill report (instant here)
    return np.array(dts) / 1e3, sigs, t


def summarize(us: np.ndarray, warm: int) -> dict:
    st = us[warm:]
    return {"n": int(len(us)), "mean_us": float(us.mean()), "steady_mean_us": float(st.mean()), "p50_us": float(np.percentile(st, 50)),
            "p95_us": float(np.percentile(st, 95)), "p99_us": float(np.percentile(st, 99)), "max_us": float(st.max())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", choices=["ref", "fast"], default="fast")
    ap.add_argument("--sessions", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--ticks", type=int, default=2400)
    ap.add_argument("--ml", choices=["sklearn", "numpy"], default="numpy")
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--log", default=None, help="write the structured session log here (measures logging overhead too)")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    logging.disable(logging.CRITICAL)                      # free-text logging off: we time decisions, not terminals
    us, sigs, _ = run(a.learner, a.sessions, a.ticks, a.log, None, a.ml)
    res = {"learner": a.learner, "ml": a.ml, "log": bool(a.log), "sessions": a.sessions, "orders": sigs, **summarize(us, a.warm)}
    pr = cProfile.Profile()
    run(a.learner, a.sessions[:1], a.ticks, None, pr, a.ml)
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(a.top)
    print(json.dumps(res, indent=1))
    print("\n".join(l for l in s.getvalue().splitlines() if l.strip())[:3500])
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
