"""Week 9 ML signal: features (vectorised for training, O(1)-per-tick streaming for the bot) and the artifact loader.

Both feature paths implement the SAME definitions; the notebook (and the bot's startup SELFTEST) checks that they
agree to 1e-9.  Nothing in here calls fit(); the bot only loads a pickled sklearn Pipeline (scaler + model).

Prediction timestamp t = "the tick whose mark/book we have just seen".  Every feature at t uses ticks <= t only.
The label (forward k-tick return from t) is never touched here.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from collections import deque

import numpy as np

log = logging.getLogger("team.ml")

# ── fixed definitions (course defaults from the Week 8 page; NONE of these were tuned) ─────────────────────────────
SMA_W, EMA_W, BOLL_W, RSI_W, IMB_W, VOL_W, VEMA_W = 20, 50, 30, 14, 8, 20, 10
MACD_FAST, MACD_SLOW, MACD_SIG = 12, 26, 9
WARMUP = 60                  # rows before this tick are never used (EMAs settling, rolling windows full)
T_SESSION = 2400
DRIFT_WINDOW, DRIFT_EVERY = 800, 500   # drift monitor: hit rate over the last 800 calls, checked every 500 samples
HORIZON = 8                  # label: forward k-tick log return of the follower's mark
# hidden lead-lag links found on the FIRST-FOLD TRAINING sessions only (see notebook, step 5); follower -> link
LINKS = {"GOOGL": {"leader": "AMD", "lag": 6, "sign": 1},
         "AMZN": {"leader": "NFLX", "lag": 8, "sign": -1},
         "TSLA": {"leader": "MSFT", "lag": 4, "sign": -1}}

FEATURES = ["r1", "r5", "r20", "sma_gap", "ema_gap", "rsi", "macd_hist", "boll_z", "vol20", "spread_bps",
            "imb", "vol_ema", "tod", "echo_L", "echo_1", "echo_3"]

# Documentation of the shift for every feature (also printed in the report).
FEATURE_TABLE = [
    ("r1",        "ln m_t - ln m_{t-1}",                              "uses m_t and m_{t-1}: shift(0)/shift(1)"),
    ("r5",        "ln m_t - ln m_{t-5}",                              "past mark only"),
    ("r20",       "ln m_t - ln m_{t-20}",                             "past mark only"),
    ("sma_gap",   "u_t / mean(u_{t-19..t}) - 1",                      "window ends at t (inclusive), never t+1"),
    ("ema_gap",   "u_t / EMA50(u)_t - 1",                             "recursive, causal"),
    ("rsi",       "Wilder RSI14 of u, minus 0.5",                     "recursive, causal"),
    ("macd_hist", "(EMA12-EMA26) - EMA9(EMA12-EMA26), of u",          "recursive, causal"),
    ("boll_z",    "(u_t - mean30)/std30, clipped +-5",                "window ends at t"),
    ("vol20",     "std of r1 over t-19..t",                           "window ends at t"),
    ("spread_bps","(ask1-bid1)/mark*1e4, last valid book <= t",       "forward-fill from the PAST only (carry)"),
    ("imb",       "EMA8 of (bidq1-askq1)/(bidq1+askq1), carried",     "recursive, causal; carry from the past"),
    ("vol_ema",   "ln(1+EMA10 of tick volume)",                       "recursive, causal"),
    ("tod",       "tick / 2400",                                      "known clock, not data"),
    ("echo_L",    "sign*(ln lead_t - ln lead_{t-L})",                 "leader's PAST L ticks (lead is published at t)"),
    ("echo_1",    "sign*(ln lead_t - ln lead_{t-1})",                 "leader's last tick"),
    ("echo_3",    "sign*(ln lead_t - ln lead_{t-3})",                 "leader's last 3 ticks"),
]


def _ema_alpha(span: float) -> float:
    return 2.0 / (span + 1.0)


# ═════════════════════════ vectorised path (training) ═════════════════════════
def _ffill_time(a: np.ndarray, init: float) -> np.ndarray:
    """Carry the last valid value FORWARD IN TIME along axis 1 (past -> present only)."""
    out = np.empty_like(a, dtype=np.float64)
    last = np.full(a.shape[0], init, np.float64)
    for t in range(a.shape[1]):
        col = a[:, t].astype(np.float64)
        ok = np.isfinite(col)
        last = np.where(ok, col, last)
        out[:, t] = last
    return out


def _ema(x: np.ndarray, alpha: float, init: np.ndarray | float) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    prev = np.broadcast_to(np.asarray(init, np.float64), (x.shape[0],)).copy()
    for t in range(x.shape[1]):
        prev = prev + alpha * (x[:, t] - prev)
        out[:, t] = prev
    return out


def _roll(a: np.ndarray, w: int, fn: str) -> np.ndarray:
    """Trailing window ending at t inclusive. Only t >= w-1 are valid (NaN before)."""
    c = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1, dtype=np.float64)
    s = c[:, w:] - c[:, :-w]
    out = np.full(a.shape, np.nan)
    out[:, w - 1:] = s / w if fn == "mean" else s
    return out


def vector_features(mark, bid1, ask1, bq, aq, vol, lead_mark, lag: int, sign: int) -> dict[str, np.ndarray]:
    """All arrays shape [sessions, ticks]. Returns {feature: [sessions, ticks]} (float64, NaN where undefined)."""
    m = mark.astype(np.float64)
    u = m / m[:, :1]                                   # price relative to the session's first mark
    lm = np.log(m)
    S, T = m.shape
    f: dict[str, np.ndarray] = {}
    sh = lambda a, k: np.concatenate([np.full((S, k), np.nan), a[:, :-k]], axis=1)      # a_{t-k}
    f["r1"] = lm - sh(lm, 1)
    f["r5"] = lm - sh(lm, 5)
    f["r20"] = lm - sh(lm, 20)
    f["sma_gap"] = u / _roll(u, SMA_W, "mean") - 1
    f["ema_gap"] = u / _ema(u, _ema_alpha(EMA_W), 1.0) - 1
    du = np.concatenate([np.zeros((S, 1)), np.diff(u, axis=1)], axis=1)
    up, dn = _ema(np.clip(du, 0, None), 1 / RSI_W, 0.0), _ema(np.clip(-du, 0, None), 1 / RSI_W, 0.0)
    f["rsi"] = up / (up + dn + 1e-12) - 0.5
    macd = _ema(u, _ema_alpha(MACD_FAST), 1.0) - _ema(u, _ema_alpha(MACD_SLOW), 1.0)
    f["macd_hist"] = macd - _ema(macd, _ema_alpha(MACD_SIG), 0.0)
    mu = _roll(u, BOLL_W, "mean")
    var = np.maximum(_roll(u * u, BOLL_W, "mean") - mu * mu, 0)
    sd = np.sqrt(var)
    f["boll_z"] = np.where(sd > 1e-9, np.clip((u - mu) / np.where(sd > 1e-9, sd, 1), -5, 5), 0.0)
    r1 = np.nan_to_num(f["r1"], nan=0.0)
    r1[:, 0] = 0.0
    v1 = _roll(r1, VOL_W, "mean"), _roll(r1 * r1, VOL_W, "mean")
    f["vol20"] = np.sqrt(np.maximum(v1[1] - v1[0] ** 2, 0))
    spread = np.where((ask1 > 0) & (bid1 > 0), (ask1 - bid1) / mark * 1e4, np.nan)
    f["spread_bps"] = _ffill_time(spread, 16.0)
    tot = bq + aq
    ib = np.where(np.isfinite(bid1) & np.isfinite(ask1) & (tot > 0), (bq - aq) / np.where(tot > 0, tot, 1), np.nan)
    f["imb"] = _ema(_ffill_time(ib, 0.0), _ema_alpha(IMB_W), 0.0)
    f["vol_ema"] = np.log1p(_ema(np.nan_to_num(vol.astype(np.float64)), _ema_alpha(VEMA_W), 0.0))
    f["tod"] = np.broadcast_to(np.arange(T) / T_SESSION, (S, T)).copy()
    ll = np.log(lead_mark.astype(np.float64))
    f["echo_L"] = sign * (ll - sh(ll, lag))
    f["echo_1"] = sign * (ll - sh(ll, 1))
    f["echo_3"] = sign * (ll - sh(ll, 3))
    return f


def forward_return(mark: np.ndarray, k: int = HORIZON) -> np.ndarray:
    """ln m_{t+k} - ln m_t  (the LABEL; NaN for the last k ticks of a session so labels never cross sessions)."""
    lm = np.log(mark.astype(np.float64))
    out = np.full(lm.shape, np.nan)
    out[:, :-k] = lm[:, k:] - lm[:, :-k]
    return out


# ═════════════════════════ streaming path (bot): O(1) per tick ═════════════════════════
def _ok(x) -> bool:
    return x is not None and math.isfinite(x)


class _Roll:
    """Running sum and sum of squares over the last w values: add the new, drop the old (O(1))."""
    __slots__ = ("w", "q", "s", "ss")

    def __init__(self, w: int) -> None:
        self.w, self.q, self.s, self.ss = w, deque(), 0.0, 0.0

    def add(self, x: float) -> None:
        self.q.append(x)
        self.s += x
        self.ss += x * x
        if len(self.q) > self.w:
            o = self.q.popleft()
            self.s -= o
            self.ss -= o * o

    @property
    def full(self) -> bool:
        return len(self.q) == self.w

    def mean(self) -> float:
        return self.s / len(self.q)

    def var(self) -> float:
        n = len(self.q)
        return max(self.ss / n - (self.s / n) ** 2, 0.0)


class StreamFeatures:
    """One instance per follower symbol, reset each session. update() is arithmetic only (no allocation beyond
    deque pushes). Feed it exactly once per exchange tick."""

    def __init__(self, lag: int, sign: int) -> None:
        self.lag, self.sign = lag, sign
        self.reset()

    def reset(self) -> None:
        self.t = -1
        self.u0 = None
        self.lm_hist: deque = deque(maxlen=21)           # ln m_{t-20..t}
        self.ll_hist: deque = deque(maxlen=max(self.lag, 3) + 1)
        self.sma, self.bol, self.r1w = _Roll(SMA_W), _Roll(BOLL_W), _Roll(VOL_W)
        self.e50 = self.e12 = self.e26 = 1.0
        self.esig = 0.0
        self.up = self.dn = 0.0
        self.u_prev = 1.0
        self.spread, self.imb_raw, self.imb, self.vema = 16.0, 0.0, 0.0, 0.0

    def update(self, mark: float, bid1, ask1, bq, aq, vol, lead_mark: float):
        """Returns a list of the 16 features in FEATURES order, or None while t < WARMUP."""
        self.t += 1
        t = self.t
        if self.u0 is None:
            self.u0 = mark
        u = mark / self.u0
        lm = math.log(mark)
        ll = math.log(lead_mark)
        self.lm_hist.append(lm)
        self.ll_hist.append(ll)
        r1 = lm - self.lm_hist[-2] if t >= 1 else 0.0
        # rolling windows
        self.sma.add(u)
        self.bol.add(u)
        self.r1w.add(r1 if t >= 1 else 0.0)
        # recursive indicators (same init as the vector path)
        self.e50 += _ema_alpha(EMA_W) * (u - self.e50)
        self.e12 += _ema_alpha(MACD_FAST) * (u - self.e12)
        self.e26 += _ema_alpha(MACD_SLOW) * (u - self.e26)
        macd = self.e12 - self.e26
        self.esig += _ema_alpha(MACD_SIG) * (macd - self.esig)
        d = u - self.u_prev if t >= 1 else 0.0
        self.u_prev = u
        self.up += (1 / RSI_W) * (max(d, 0.0) - self.up)
        self.dn += (1 / RSI_W) * (max(-d, 0.0) - self.dn)
        # book (carry last valid from the PAST)
        if _ok(bid1) and _ok(ask1) and bid1 > 0 and ask1 > 0:
            self.spread = (ask1 - bid1) / mark * 1e4
            if _ok(bq) and _ok(aq) and bq + aq > 0:
                self.imb_raw = (bq - aq) / (bq + aq)
        self.imb += _ema_alpha(IMB_W) * (self.imb_raw - self.imb)
        self.vema += _ema_alpha(VEMA_W) * ((vol if _ok(vol) else 0.0) - self.vema)
        if t < WARMUP:
            return None
        sd = math.sqrt(self.bol.var())
        z = 0.0 if sd <= 1e-9 else max(-5.0, min(5.0, (u - self.bol.mean()) / sd))
        v = math.sqrt(self.r1w.var())
        lh, ml = self.lm_hist, self.ll_hist
        return [r1, lm - lh[-6], lm - lh[-21], u / self.sma.mean() - 1, u / self.e50 - 1,
                self.up / (self.up + self.dn + 1e-12) - 0.5, macd - self.esig, z, v, self.spread, self.imb,
                math.log1p(self.vema), t / T_SESSION,
                self.sign * (ll - ml[-self.lag - 1]), self.sign * (ll - ml[-2]), self.sign * (ll - ml[-4])]


# ═════════════════════════ artifact loading ═════════════════════════
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ArtifactError(Exception):
    pass


def load_artifact(models_dir: str, max_age_days: float | None = None, now: float | None = None):
    """Load the newest signal_v*.joblib + json, validate it. Raises ArtifactError (caller falls back to the rule)."""
    import glob
    import joblib
    cands = sorted(glob.glob(os.path.join(models_dir, "signal_v*.json")))
    if not cands:
        raise ArtifactError(f"no artifact in {models_dir}")
    meta_path = cands[-1]
    with open(meta_path) as fh:
        meta = json.load(fh)
    model_path = meta_path[:-5] + ".joblib"
    if not os.path.exists(model_path):
        raise ArtifactError(f"{model_path} missing")
    if meta.get("features") != FEATURES:
        raise ArtifactError(f"feature list mismatch: artifact {meta.get('features')} vs code {FEATURES}")
    if meta.get("sha256") and meta["sha256"] != sha256_file(model_path):
        raise ArtifactError("joblib hash does not match the metadata (file changed or corrupt)")
    if max_age_days is not None and meta.get("trained_at_epoch"):
        age = ((now or time.time()) - meta["trained_at_epoch"]) / 86400
        if age > max_age_days:
            raise ArtifactError(f"artifact is stale ({age:.0f} days > {max_age_days})")
    return joblib.load(model_path), meta


def _export_numpy(model):
    """Pipeline(StandardScaler, LogisticRegression) -> plain numpy: p = sigmoid(((x - mean) / scale) . w + b).
    sklearn's predict_proba spends ~170 us per call in input validation; this is ~3 us and identical to 1e-12 (tested).
    Returns (batch_fn, row_fn) or None for any other model type (those keep using predict_proba)."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        steps = [st for _, st in model.steps]
        if len(steps) == 2 and isinstance(steps[0], StandardScaler) and isinstance(steps[1], LogisticRegression) \
                and steps[1].coef_.shape[0] == 1:
            mu, sd = steps[0].mean_.astype(np.float64), steps[0].scale_.astype(np.float64)
            w, b = (steps[1].coef_[0] / sd).astype(np.float64), float(steps[1].intercept_[0])
            shift = float(mu @ w)                                    # fold the scaling into the weights: p = sigmoid(x.w' + b')
            batch = lambda X: 1.0 / (1.0 + np.exp(-(np.asarray(X, np.float64) @ w + (b - shift))))
            return batch, (lambda x: float(batch(np.asarray(x, np.float64).reshape(1, -1))[0]))
    except Exception:                                                # noqa: BLE001 - anything unexpected: stay on sklearn
        pass
    return None


class MLSignal:
    """Held by the trader. Loads the artifact ONCE in __init__. Falls back to a plain rule if it cannot.

    on_sample() is called once per exchange tick (the bot samples at 1 Hz, like the link learner). It does arithmetic
    plus ONE batched predict_proba call for the three followers; it never fits, never touches disk, never blocks.
    """
    MOMENTUM_MAX_COST_BP = 1.0      # the momentum fallback is only allowed when a round of trading costs this little

    def __init__(self, models_dir: str, max_age_days: float | None = None) -> None:
        self.model, self.meta, self.fallback_reason = None, {}, None
        self._fast_batch = self._fast = None
        self.thr, self.breakeven_bp = 0.04, 0.0
        try:
            self.model, self.meta = load_artifact(models_dir, max_age_days)
            self.thr = float(self.meta.get("threshold", 0.04))
            self.breakeven_bp = float(self.meta.get("breakeven_cost_bp", 0.0))
            self.model.predict_proba(np.zeros((len(LINKS), len(FEATURES))))        # warm-up: first predict is slow
            exp = _export_numpy(self.model)
            self._fast_batch, self._fast = exp if exp else (None, None)
        except Exception as exc:                                                   # noqa: BLE001 - any failure -> safe path
            self.model, self.meta = None, {}
            self.fallback_reason = repr(exc)
            log.warning("ML artifact unusable (%s): momentum-rule fallback (cost-gated)", exc)
        self.syms = list(LINKS)
        self.feats = {s: StreamFeatures(l["lag"], l["sign"]) for s, l in LINKS.items()}
        self.pos = {s: 0 for s in LINKS}            # the position the model WANTS (virtual); the trader turns changes into orders
        self.age = {s: 0 for s in LINKS}
        self.hits: deque = deque(maxlen=DRIFT_WINDOW)   # rolling hit rate of the direction calls (drift monitor)
        self.expected_hit = float(self.meta.get("expected_hit_rate", 0.0)) if self.model is not None else 0.0
        self.killed, self._below = False, 0         # kill switch: flatten, keep scoring in shadow
        self._due: deque = deque()                  # (tick_due, symbol, mark_then, direction)
        self.tick = 0
        self.n = 0
        self.us_sum, self.us_max = 0.0, 0.0
        self.last_p: dict[str, float] = {}

    @property
    def active_name(self) -> str:
        return f"ml v{self.meta.get('version')}" if self.model is not None else "momentum fallback"

    def reset_session(self) -> None:
        for f in self.feats.values():
            f.reset()
        self.pos = {s: 0 for s in LINKS}
        self.age = {s: 0 for s in LINKS}
        self._due.clear()
        self.tick = 0

    def cost_ok(self, cost_bp: float) -> bool:
        """Is trading allowed at this round-trip-per-unit cost (venue taker fee + half spread, in bp)?"""
        limit = self.breakeven_bp if self.model is not None else self.MOMENTUM_MAX_COST_BP
        return cost_bp <= limit

    def on_sample(self, snap: dict[str, tuple]) -> dict[str, int]:
        """snap: symbol -> (mark, bid1, ask1, bidq1, askq1, volume) for every symbol the links need.
        Returns {follower: wanted position in -1/0/+1} (only for followers whose feature row was ready)."""
        t0 = time.perf_counter()
        rows, names = [], []
        for s, l in LINKS.items():
            a, b = snap.get(s), snap.get(l["leader"])
            if not a or not b or not a[0] or not b[0]:
                continue
            x = self.feats[s].update(a[0], a[1], a[2], a[3], a[4], a[5], b[0])
            if x is not None:
                rows.append(x); names.append(s)
        self.tick += 1
        self._judge(snap)
        out: dict[str, int] = {}
        if rows:
            if self.model is not None:
                Xr = np.asarray(rows, np.float64)
                p = self._fast_batch(Xr) if self._fast_batch else self.model.predict_proba(Xr)[:, -1]
                sig = np.where(p > 0.5 + self.thr, 1, np.where(p < 0.5 - self.thr, -1, 0))
            else:
                p = np.full(len(rows), 0.5)
                sig = np.sign([r[FEATURES.index("r5")] for r in rows]).astype(int)
            for s, pi, si in zip(names, p, sig):
                self.last_p[s] = float(pi)
                self.age[s] += 1
                if self.pos[s] == 0 or self.age[s] >= HORIZON:     # hold a position HORIZON ticks, then re-decide
                    if int(si) != self.pos[s]:
                        self.age[s] = 0
                    self.pos[s] = int(si)
                out[s] = self.pos[s]
                if si != 0:
                    self._due.append((self.tick + HORIZON, s, snap[s][0], int(si)))
        self._drift_check()
        if self.killed:                              # shadow mode: predictions were scored above, positions are forced flat
            self.pos = {s: 0 for s in LINKS}
            out = {s: 0 for s in out}
        dt = (time.perf_counter() - t0) * 1e6
        self.n += 1
        self.us_sum += dt
        self.us_max = max(self.us_max, dt)
        return out

    def _drift_check(self) -> None:
        """Every DRIFT_EVERY samples compare the rolling hit rate with a floor two standard errors below the expected one;
        two checks in a row below the floor trip the kill switch (until the process restarts / a new artifact is loaded)."""
        if self.n % DRIFT_EVERY or self.n == 0 or self.expected_hit <= 0 or len(self.hits) < DRIFT_WINDOW:
            return
        n_eff = DRIFT_WINDOW / HORIZON            # a call is scored over 8 ticks, so neighbouring calls share outcomes
        floor = self.expected_hit - 2 * math.sqrt(self.expected_hit * (1 - self.expected_hit) / n_eff)
        hr = sum(self.hits) / len(self.hits)
        self._below = self._below + 1 if hr < floor else 0
        if self._below >= 2 and not self.killed:
            self.killed = True
            log.error("ML KILL SWITCH: rolling hit %.3f < floor %.3f twice in a row -> flatten, shadow-scoring only", hr, floor)

    def _judge(self, snap: dict[str, tuple]) -> None:
        """Score every direction call HORIZON ticks later against the mark (rolling hit rate = drift monitor)."""
        while self._due and self._due[0][0] <= self.tick:
            _, s, m0, d = self._due.popleft()
            a = snap.get(s)
            if a and a[0] and m0:
                self.hits.append(1 if (a[0] - m0) * d > 0 else 0)

    @property
    def hit_rate(self) -> float | None:
        return sum(self.hits) / len(self.hits) if len(self.hits) >= 20 else None
