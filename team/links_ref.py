"""REFERENCE (before) implementation, kept unchanged: team/links.py (vectorised) is checked against it.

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
class _Stat:
    sxy: float = 0.0
    sxx: float = 1e-12
    syy: float = 1e-12
    n: int = 0

    def add(self, x: float, y: float) -> None:
        a = ALPHA if self.n >= 1 / ALPHA else 1.0 / (self.n + 1)    # plain mean at first, then EW
        self.sxy += a * (x * y - self.sxy)
        self.sxx += a * (x * x - self.sxx)
        self.syy += a * (y * y - self.syy)
        self.n += 1

    @property
    def corr(self) -> float:
        return self.sxy / math.sqrt(max(self.sxx * self.syy, 1e-30))   # flat quotes decay the moments toward 0

    @property
    def beta(self) -> float:
        return self.sxy / max(self.sxx, 1e-15)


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


class LinkLearner:
    def __init__(self, seed: list[dict] | None = None) -> None:
        self._last: dict[str, float] = {}
        self._hist: dict[str, deque] = {}                 # recent returns per symbol, newest last
        self._var: dict[str, float] = {}                  # EW variance of 1-tick returns
        self._st: dict[tuple[str, str, int], _Stat] = {}
        self.links: dict[tuple[str, str], _Link] = {}
        self._pending: deque = deque(maxlen=60)           # (due_t, link, mid_at_trigger, direction)
        self._samples = 0
        self.triggers_total = 0
        for s in seed or []:                              # links known in advance (e.g. from the week-8 history)
            self.links[(s["leader"], s["follower"])] = _Link(
                s["leader"], s["follower"], int(s["lag"]), 1 if s.get("sign", 1) >= 0 else -1,
                float(s.get("corr", 0.5)), seeded=True)

    # ── one sample per second ─────────────────────────────────────────
    def update(self, t: float, mids: dict[str, float]) -> list[Trigger]:
        rets: dict[str, float] = {}
        for s, m in mids.items():
            p = self._last.get(s)
            self._last[s] = m
            if p and m > 0 and p > 0:
                rets[s] = math.log(m / p)
        self._judge(t, mids)
        if len(rets) < 2:
            return []
        for s, r in rets.items():                          # EW variance first, so z uses past volatility
            self._var[s] = self._var.get(s, r * r) * (1 - ALPHA) + ALPHA * r * r
        maxlag = LAGS[-1]
        for j, y in rets.items():
            for i, h in self._hist.items():
                if i == j or len(h) < maxlag:
                    continue
                for k in LAGS:
                    key = (i, j, k)
                    st = self._st.get(key)
                    if st is None:
                        st = self._st[key] = _Stat()
                    st.add(h[-k], y)
        for s, r in rets.items():
            self._hist.setdefault(s, deque(maxlen=maxlag + 1)).append(r)
        self._samples += 1
        if self._samples % REFIT_EVERY == 0 and self._samples >= MIN_SAMPLES:
            self._refit()
        return self._fire(t, rets, mids)

    def _refit(self) -> None:
        best: dict[tuple[str, str], tuple[float, int]] = {}
        for (i, j, k), st in self._st.items():
            if st.n < MIN_SAMPLES:
                continue
            c = st.corr
            b = best.get((i, j))
            if b is None or abs(c) > abs(b[0]):
                best[(i, j)] = (c, k)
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
            sd = math.sqrt(self._var.get(i, 0.0))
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
