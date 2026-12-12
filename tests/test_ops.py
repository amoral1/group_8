"""Ops tests: the optimised hot path gives the SAME answers as the reference, the structured log is machine-readable and
complete, and the bots import cleanly.  Run with the rest:  PYTHONPATH=engine:. pytest tests/ -q

The history-replay tests need the week-8 history cache (week9_ml_signal/data/w8_cache.npz); they skip, not fail, without it,
so CI on a clean checkout stays green while the author runs the full set locally.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest

CACHE = os.environ.get("W8_CACHE", os.path.expanduser("~/Downloads/week9_ml_signal/data/w8_cache.npz"))
NAMES = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "NFLX", "AMD", "INTC"]


def _marks(session: int = 3):
    if not os.path.exists(CACHE):
        pytest.skip("week-8 history cache not available")
    Z = np.load(CACHE)
    syms = list(Z["syms"])
    mark = Z["mark"][session]
    return {n: mark[syms.index(n)].astype(float) for n in NAMES}


def test_bots_import_cleanly():
    import arena  # noqa: F401
    import team.trader  # noqa: F401
    import team.ml_signal  # noqa: F401


@pytest.mark.parametrize("seeded", [False, True])
def test_vectorised_learner_matches_reference(seeded):
    """Identical triggers on a real session (with a symbol missing for a few ticks), identical links, correlations to 1e-9."""
    from team.links import LinkLearner as Fast, LAGS
    from team.links_ref import LinkLearner as Ref
    m = _marks()
    seed = [{"leader": "AMD", "follower": "GOOGL", "lag": 6, "sign": 1, "corr": 0.61}] if seeded else None
    f, r = Fast(seed), Ref(seed)
    n_trig = 0
    for t in range(1800):
        mids = {k: float(v[t]) for k, v in m.items()}
        if t % 97 == 5:
            mids.pop("META")                                        # a symbol with no quote this second
        a, b = f.update(float(t), mids), r.update(float(t), mids)
        assert [(x.leader, x.follower, x.direction, x.lag) for x in a] == [(x.leader, x.follower, x.direction, x.lag) for x in b], t
        n_trig += len(b)
    C = f.corr_table()
    worst = max(abs(C[LAGS.index(k), f._ix[i], f._ix[j]] - st.corr) for (i, j, k), st in r._st.items())
    assert worst < 1e-9, worst
    assert f.summary() == r.summary()
    assert n_trig > 0 or not seeded


def test_learner_survives_a_new_symbol():
    """An IPO adds a symbol mid-session: the arrays grow, nothing breaks, the old statistics are kept."""
    from team.links import LinkLearner
    m = _marks()
    f = LinkLearner()
    for t in range(400):
        mids = {k: float(v[t]) for k, v in m.items()}
        if t >= 200:
            mids["LUNA"] = 20.0 + 0.01 * np.sin(t / 7)
        f.update(float(t), mids)
    assert "LUNA" in f._ix and f._cap >= 16 and f._samples == 399   # 400 ticks; the first has no previous mark, so it yields no return
    assert np.isfinite(f.corr_table()[:, : len(f._names), : len(f._names)]).all()


def test_ml_numpy_export_matches_sklearn():
    from team import ml_signal as ML
    m = ML.MLSignal(os.environ.get("ML_MODELS_DIR", "models"))
    if m.model is None:
        pytest.skip("no artifact")
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (500, len(ML.FEATURES))) * np.asarray(m.model.named_steps["scaler"].scale_) + m.model.named_steps["scaler"].mean_
    ref = m.model.predict_proba(X)[:, 1]
    assert m._fast is not None
    got = np.array([m._fast(x) for x in X])
    assert np.max(np.abs(ref - got)) < 1e-12


def test_obslog_lines_are_json_and_reconstruct_a_decision(tmp_path):
    from team.obslog import ObsLog, read_log
    p = tmp_path / "s.jsonl"
    o = ObsLog()
    o.open(str(p), session="test", clock=lambda: 1_000.0)
    o.decision(tick=3, sym="GOOGL", signal="long", p=0.71, why="ml", cost_bp=3.2, gate="ok")
    o.order(tick=3, sym="GOOGL", side="buy", qty=20, px=100.0, venue="single", src="ml")
    o.fill(tick=4, sym="GOOGL", side="buy", qty=20, px=100.01, venue="single")
    o.state(tick=4, pnl=12.5, nw=225_012.5, risk="ok", rejects=0, halted=0)
    o.close()
    rows = read_log(str(p))
    assert [r["ev"] for r in rows] == ["open", "decision", "order", "fill", "state", "close"]
    assert all("t" in r and "tick" in r or r["ev"] in ("open", "close") for r in rows)
    d = [r for r in rows if r["ev"] == "decision"][0]
    assert d["sym"] == "GOOGL" and d["why"] == "ml" and d["p"] == 0.71


def test_obslog_off_is_free():
    from team.obslog import ObsLog
    o = ObsLog()
    t0 = time.perf_counter()
    for i in range(20000):
        o.decision(tick=i, sym="X", signal="long")
    assert (time.perf_counter() - t0) / 20000 < 5e-6            # < 5 us per call when logging is off
