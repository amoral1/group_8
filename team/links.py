"""Vectorised (after) implementation: the per-pair statistics live in numpy arrays and are updated in one shot per sample.
The reference loop version is team/links_ref.py; tests/test_ops.py checks that both give identical triggers.

Online lead-lag learner: finds 'leader moves, follower echoes it k ticks later' pairs while the bot runs.

Week 8 hides three such links (follower echoes 30-50 % of the leader's move, same or opposite sign,
3-8 ticks later). Nothing tells us which, so we estimate them from the live marks:

  * once per second (= one exchange tick) update() receives every symbol's mid;
  * for every ordered pair (leader i, follower j) and every lag k in LAGS we keep exponentially
    weighted moments of x = r_i(t-k) and y = r_j(t): sxy, sxx, syy  ->  corr and beta;
  * per update the work is a fixed 90 pairs x 6 lags: it never grows with history (O(1) in time).

A pair becomes a LINK when it is the best lag for that pair, mutually best (best follower of the
leader AND best leader of the follower), and |corr| clears MIN_CORR after MIN_SAMPLES. A link is switched
off again if its own live predictions hit < MIN_HIT after MIN_JUDGED judged predictions.
"""
from __future__ import annotations

import math

import numpy as np
from collections import deque
from dataclasses import dataclass

LAGS = (3, 4, 5, 6, 7, 8)
ALPHA = 1 / 300.0          # EW weight per sample: effective window ~300 s
MIN_SAMPLES = 150          # samples before any link may be declared
MIN_CORR = 0.25            # |corr| needed (max noise corr over ~540 candidates at n=150 is ~0.26)
BIG_Z = 3.0                # a "big move": |return| > BIG_Z x the leader's own EW std
COOLDOWN_S = 4.0           # one trigger per link per this many seconds
MIN_JUDGED, MIN_HIT = 12, 0.45
REFIT_EVERY = 10           # rebuild the link table every N samples


@dataclass
class Trigger:
    leader: str
    follower: str
    direction: int         # +1: follower should rise, -1: fall
    lag: int
    corr: float
    z: float


@dataclass
class _Link:
    leader: str
    follower: str
    lag: int
    sign: int
    corr: float
    seeded: bool = False
    judged: int = 0
    hits: int = 0
    last_t: float = -1e9
    off: bool = False


_NL = len(LAGS)
_MAXLAG = LAGS[-1]
_LAG_IX = np.array(LAGS)


class LinkLearner:
    """Same behaviour as links_ref.LinkLearner, without the 90 x 6 Python loop per sample.

    State is a few fixed-size numpy arrays (symbols x symbols x lags), grown by doubling when a new symbol appears (an IPO):
      SXY, SXX, SYY, CNT : exponentially weighted moments and sample counts per (lag, leader i, follower j)
      HR                 : the last MAXLAG+1 one-tick returns of every symbol (a small shift buffer)
    One sample = a handful of array operations on (6, N, N) arrays: O(1) in time, no per-pair Python."""

    def __init__(self, seed: list[dict] | None = None) -> None:
        self._ix: dict[str, int] = {}
        self._names: list[str] = []
        self._cap = 16
        self._alloc(self._cap)
        self.links: dict[tuple[str, str], _Link] = {}
        self._pending: deque = deque(maxlen=60)           # (due_t, link, mid_at_trigger, direction)
        self._samples = 0
        self.triggers_total = 0
        for s in seed or []:                              # links known in advance (e.g. from the week-8 history)
            self.links[(s["leader"], s["follower"])] = _Link(
                s["leader"], s["follower"], int(s["lag"]), 1 if s.get("sign", 1) >= 0 else -1,
                float(s.get("corr", 0.5)), seeded=True)

    def _alloc(self, n: int) -> None:
        def grow(a, shape, fill):
            out = np.full(shape, fill, dtype=a.dtype if a is not None else np.float64)
            if a is not None:
                sl = tuple(slice(0, d) for d in a.shape)
                out[sl] = a
            return out
        g = lambda name: getattr(self, name, None)
        self.SXY = grow(g("SXY"), (_NL, n, n), 0.0)
        self.SXX = grow(g("SXX"), (_NL, n, n), 1e-12)
        self.SYY = grow(g("SYY"), (_NL, n, n), 1e-12)
        cnt = g("CNT")
        self.CNT = np.zeros((_NL, n, n), np.int64)
        if cnt is not None:
            self.CNT[:, :cnt.shape[1], :cnt.shape[2]] = cnt
        self.HR = grow(g("HR"), (n, _MAXLAG + 1), 0.0)
        hl = g("HLEN")
        self.HLEN = np.zeros(n, np.int64)
        if hl is not None:
            self.HLEN[:len(hl)] = hl
        self.LAST = grow(g("LAST"), (n,), np.nan)
        self.VAR = grow(g("VAR"), (n,), np.nan)
        self._eye = np.eye(n, dtype=bool)
        self._cap_alloc = n

    def _index(self, s: str) -> int:
        i = self._ix.get(s)
        if i is None:
            i = self._ix[s] = len(self._names)
            self._names.append(s)
            if i >= self._cap:
                self._cap *= 2
                self._alloc(self._cap)
        return i

    # ── one sample per second ─────────────────────────────────────────
    def update(self, t: float, mids: dict[str, float]) -> list[Trigger]:
        idx = [self._index(s) for s in mids]
        ix = np.fromiter(idx, np.int64, len(idx))
        m = np.fromiter(mids.values(), np.float64, len(idx))
        p = self.LAST[ix]
        self.LAST[ix] = m
        ok = np.isfinite(p) & (p > 0) & (m > 0)
        n = self._cap
        y = np.zeros(n)
        has = np.zeros(n, bool)
        y[ix[ok]] = np.log(m[ok] / p[ok])
        has[ix[ok]] = True
        self._judge(t, mids)
        if has.sum() < 2:
            return []
        r2 = y * y
        self.VAR = np.where(has, np.where(np.isnan(self.VAR), r2, self.VAR) * (1 - ALPHA) + ALPHA * r2, self.VAR)  # EW variance first
        valid_x = self.HLEN >= _MAXLAG                      # leaders with a full history (before this sample is appended)
        M = (valid_x[:, None] & has[None, :]) & ~self._eye
        if M.any():
            X = self.HR[:, -_LAG_IX].T                      # (L, N): the leader's return k samples ago
            a = np.where(self.CNT >= 1 / ALPHA, ALPHA, 1.0 / (self.CNT + 1))
            w = np.where(M[None], a, 0.0)                   # weight 0 = pair not updated this sample
            xy = X[:, :, None] * y[None, None, :]
            self.SXY += w * (xy - self.SXY)
            self.SXX += w * (X[:, :, None] ** 2 - self.SXX)
            self.SYY += w * (r2[None, None, :] - self.SYY)
            self.CNT += M[None]
        rows = np.nonzero(has)[0]
        self.HR[rows, :-1] = self.HR[rows, 1:]
        self.HR[rows, -1] = y[rows]
        self.HLEN[rows] = np.minimum(self.HLEN[rows] + 1, _MAXLAG + 1)
        self._samples += 1
        if self._samples % REFIT_EVERY == 0 and self._samples >= MIN_SAMPLES:
            self._refit()
        return self._fire(t, {self._names[i]: float(y[i]) for i in rows}, mids)

    def corr_table(self) -> np.ndarray:
        """(L, N, N) correlation of leader return k samples ago vs follower return now."""
        return self.SXY / np.sqrt(np.maximum(self.SXX * self.SYY, 1e-30))

    def _refit(self) -> None:
        nn = len(self._names)
        C = self.corr_table()[:, :nn, :nn]
        enough = self.CNT[:, :nn, :nn] >= MIN_SAMPLES
        A = np.where(enough, np.abs(C), -1.0)
        k_best = A.argmax(axis=0)                           # first lag wins ties, like the loop version
        best: dict[tuple[str, str], tuple[float, int]] = {}
        jj, ii = np.nonzero(A.max(axis=0).T >= 0)          # follower-major, like the reference's insertion order
        for i, j in zip(ii.tolist(), jj.tolist()):
            if i != j:
                kl = int(k_best[i, j])
                best[(self._names[i], self._names[j])] = (float(C[kl, i, j]), LAGS[kl])
        best_follower: dict[str, tuple[float, str]] = {}
        best_leader: dict[str, tuple[float, str]] = {}
        for (i, j), (c, k) in best.items():
            if abs(c) > abs(best_follower.get(i, (0.0, ""))[0]):
                best_follower[i] = (c, j)
            if abs(c) > abs(best_leader.get(j, (0.0, ""))[0]):
                best_leader[j] = (c, i)
        keep: set[tuple[str, str]] = set()
        for i, (c, j) in best_follower.items():
            if abs(c) >= MIN_CORR and best_leader.get(j, (0, ""))[1] == i:
                k = best[(i, j)][1]
                keep.add((i, j))
                old = self.links.get((i, j))
                if old is None:
                    self.links[(i, j)] = _Link(i, j, k, 1 if c > 0 else -1, c)
                elif not old.seeded:
                    old.lag, old.sign, old.corr = k, (1 if c > 0 else -1), c
        for key in [k for k, l in self.links.items() if k not in keep and not l.seeded]:
            del self.links[key]

    def _fire(self, t: float, rets: dict[str, float], mids: dict[str, float]) -> list[Trigger]:
        out: list[Trigger] = []
        if self._samples < 60:
            return out                                    # volatility estimate not warmed up: no spurious 'big moves'
        has_seed = any(l.seeded for l in self.links.values())
        for (i, j), ln in self.links.items():
            if has_seed and not ln.seeded:
                continue                                  # known links from the history win over learned guesses
            r = rets.get(i)
            if r is None or ln.off or t - ln.last_t < COOLDOWN_S or j not in mids:
                continue
            vi = self._ix.get(i)
            v = self.VAR[vi] if vi is not None else 0.0
            sd = math.sqrt(v) if v == v else 0.0
            if sd <= 0 or abs(r) < BIG_Z * sd:
                continue
            d = (1 if r > 0 else -1) * ln.sign
            ln.last_t = t
            self.triggers_total += 1
            out.append(Trigger(i, j, d, ln.lag, ln.corr, abs(r) / sd))
            self._pending.append((t + ln.lag, ln, mids[j], d))
        return out

    def _judge(self, t: float, mids: dict[str, float]) -> None:
        while self._pending and self._pending[0][0] <= t:
            _, ln, m0, d = self._pending.popleft()
            m1 = mids.get(ln.follower)
            if not m1 or not m0:
                continue
            ln.judged += 1
            ln.hits += (m1 - m0) * d > 0
            if not ln.seeded and ln.judged >= MIN_JUDGED and ln.hits / ln.judged < MIN_HIT:   # the history's links are never switched off: the echo is on the MARK, the book mid barely moves
                ln.off = True

    def summary(self) -> str:
        rows = [f"{l.leader}->{l.follower} lag={l.lag} sign={'+' if l.sign > 0 else '-'} corr={l.corr:+.2f} "
                f"hit={l.hits}/{l.judged}{' OFF' if l.off else ''}" for l in self.links.values()]
        return f"{len(self.links)} links, {self.triggers_total} triggers: " + ("; ".join(rows) or "none yet")
