"""Offline checks for the Week 9 ML signal inside team/trader.py (run by the developer, not by the user).

    PYTHONPATH=<overlay>/engine:<overlay> python test_week9_ml.py        (overlay = group8_local + this package's team/)

Covers: artifact load/validate/fallback paths, stale and tampered artifacts, the cost gate, one-order-per-tick, and a replay of a
REAL history session through MyTrader._ml_sample/_ml_signal with a fake market (no network, no house bots).
"""
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pytest

from team import ml_signal as ML
from team.trader import MyTrader, ML_QTY

MODELS = os.environ.get("ML_MODELS_DIR", "models")
needs_model = pytest.mark.skipif(not os.path.isdir(MODELS), reason="models/ not present")
CACHE = os.environ.get("W8_CACHE", os.path.expanduser("~/Downloads/week9_ml_signal/data/w8_cache.npz"))
needs_cache = pytest.mark.skipif(not os.path.exists(CACHE), reason="week-8 history cache not available (CI): replay tests run locally")


@needs_model
def test_loads_and_predicts():
    m = ML.MLSignal(MODELS)
    assert m.model is not None, m.fallback_reason
    p = m.model.predict_proba(np.zeros((3, len(ML.FEATURES))))
    assert p.shape == (3, 2) and np.all((p >= 0) & (p <= 1))
    assert m.meta["features"] == ML.FEATURES


def test_missing_artifact_falls_back():
    m = ML.MLSignal(tempfile.mkdtemp())
    assert m.model is None and "no artifact" in m.fallback_reason
    assert m.cost_ok(0.5) and not m.cost_ok(8.0)          # momentum fallback only when trading is nearly free


def _copy_models():
    d = tempfile.mkdtemp()
    for f in os.listdir(MODELS):
        if f.startswith("signal_v"):
            shutil.copy(os.path.join(MODELS, f), d)
    return d


@needs_model
def test_feature_mismatch_tampered_and_stale():
    d = _copy_models()
    jp = [f for f in os.listdir(d) if f.endswith(".json")][0]
    meta = json.load(open(os.path.join(d, jp)))
    bad = dict(meta, features=meta["features"][::-1])
    json.dump(bad, open(os.path.join(d, jp), "w"))
    assert ML.MLSignal(d).model is None                                     # feature list mismatch
    json.dump(dict(meta, sha256="0" * 64), open(os.path.join(d, jp), "w"))
    assert "hash" in ML.MLSignal(d).fallback_reason                         # tampered / corrupt joblib
    json.dump(meta, open(os.path.join(d, jp), "w"))
    assert ML.MLSignal(d, max_age_days=1e6).model is not None               # fresh enough
    assert "stale" in ML.MLSignal(d, max_age_days=-1.0).fallback_reason     # stale


class FakeMarket:
    """Replays one history session: the venue mark + top of book of every symbol at tick t."""
    def __init__(self, z, syms, s):
        self.z, self.ix, self.s, self.t = z, {k: i for i, k in enumerate(syms)}, s, 0
        self._v = {}
    def symbols(self): return list(self.ix)
    def _g(self, k, sym): return float(self.z[k][self.s, self.ix[sym], self.t])
    def mark(self, sym): return self._g("mark", sym)
    def mid_price(self, sym): return self._g("mark", sym)
    def best_bid(self, sym): v = self._g("bid1", sym); return v if np.isfinite(v) else None
    def best_ask(self, sym): v = self._g("ask1", sym); return v if np.isfinite(v) else None
    def top_qty(self, sym): return self._g("bq", sym), self._g("aq", sym)
    def take_volume(self, sym): return self._g("volume", sym)


class Pf:
    def __init__(self): self.cash, self.positions = 225_000.0, {}
    def net_worth(self, m=None): return 225_000.0
    def can_buy(self, *a): return True
    def can_sell(self, *a): return True


def replay(taker, ticks=1400, session=3, force_gate_open=False):
    Z = np.load(CACHE)
    z = {k: Z[k][session:session + 1] for k in Z.files if k != "syms"}
    mk = FakeMarket(z, list(Z["syms"]), 0)
    t = MyTrader(); clock = [1000.0]; t.now = lambda: clock[0]; t.taker = taker
    t._start_nw = 225_000.0; t.learner.update = lambda *a, **k: []          # isolate the ML path
    if force_gate_open:
        t.ml.breakeven_bp = 1e9                                              # exercise the order path (real gate: next test)
    pf, orders, per_tick = Pf(), [], []
    for k in range(ticks):
        mk.t = k; clock[0] += 1.0
        t._ml_sample(mk)
        sig = t._ml_signal(mk, pf)
        per_tick.append(sig is not None)
        if sig is not None:
            orders.append((k, sig.symbol, sig.side, sig.quantity))
            pf.positions[sig.symbol] = pf.positions.get(sig.symbol, 0) + (sig.quantity if sig.side == "buy" else -sig.quantity)
    return t, orders, pf


@needs_cache
def test_cost_gate_blocks_expensive_venue():
    t, orders, _ = replay(taker=0.0150)                       # 150 bp taker: far above the break-even
    assert t.ml.model is not None and orders == [] and t.ml_blocked >= 1, (len(orders), t.ml_blocked)
    t0, orders0, _ = replay(taker=0.0)                        # free venue: only the quoted half-spread (~8 bp) is paid
    open_, _, _ = replay(taker=0.0, force_gate_open=True)
    assert t0.ml_blocked >= 1 and len(orders0) < 0.1 * open_.ml_orders, (len(orders0), t0.ml_blocked, open_.ml_orders)
    print(f"    free venue: {len(orders0)} orders vs {open_.ml_orders} with the gate forced open; {t0.ml_blocked} blocked")


@needs_cache
def test_orders_respect_limits_when_gate_open():
    t, orders, pf = replay(taker=0.0, force_gate_open=True)
    assert orders, "gate forced open but no order was produced"

    assert t.ml.n >= 1000                                                     # one sample per tick
    ticks = [o[0] for o in orders]
    assert len(ticks) == len(set(ticks))                                      # at most one order per tick
    assert all(o[3] <= 2 * ML_QTY for o in orders)
    assert all(abs(v) <= ML_QTY for v in pf.positions.values()), pf.positions   # one unit of model position per symbol
    print(f"    gate open: {len(orders)} orders in 1400 ticks, final positions {pf.positions}, "
          f"{t.ml.us_sum / t.ml.n:.0f}us mean per sample, max {t.ml.us_max:.0f}us, hit rate {t.ml.hit_rate}")


@needs_cache
def test_kill_switch_trips_when_structure_disappears():
    """Train-like data -> no trip. Same session with every symbol's returns shuffled in time (structure gone) -> trips, goes flat."""
    Z = np.load(CACHE)
    rng = np.random.default_rng(0)
    def run(destroy):
        m = ML.MLSignal(MODELS)
        assert m.expected_hit > 0.5, "artifact lacks expected_hit_rate"
        trips = None
        for sess in range(40, 46):
            m.reset_session()
            marks = {}
            for sy in set(ML.LINKS) | {l["leader"] for l in ML.LINKS.values()}:
                j = list(Z["syms"]).index(sy)
                mk = Z["mark"][sess, j].astype(float)
                if destroy:
                    r = np.diff(np.log(mk)); rng.shuffle(r); mk = mk[0] * np.exp(np.r_[0, np.cumsum(r)])
                marks[sy] = (mk, Z["bid1"][sess, j], Z["ask1"][sess, j], Z["bq"][sess, j], Z["aq"][sess, j], Z["volume"][sess, j])
            for t in range(2400):
                want = m.on_sample({sy: tuple(float(a[t]) for a in v) for sy, v in marks.items()})
                if m.killed and trips is None:
                    trips = (sess, t)
                if m.killed:
                    assert all(w == 0 for w in want.values())
        return m, trips
    ok, t_ok = run(False)
    bad, t_bad = run(True)
    assert not ok.killed and t_ok is None, (t_ok, ok.hit_rate)
    assert bad.killed and t_bad is not None
    print(f"    intact data: rolling hit {ok.hit_rate:.3f} (expected {ok.expected_hit:.3f}), no trip; "
          f"shuffled returns: tripped at session {t_bad[0]} tick {t_bad[1]}, hit {bad.hit_rate:.3f}")


@needs_cache
def test_sample_latency_budget():
    t, orders, _ = replay(taker=0.0, ticks=600, force_gate_open=True)
    assert t.ml.us_sum / t.ml.n < 5000, t.ml.us_sum / t.ml.n                  # 5 ms: far below the 1 s tick


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except Exception as exc:                                          # noqa: BLE001
                fails += 1; print("FAIL", name, repr(exc))
    sys.exit(1 if fails else 0)
