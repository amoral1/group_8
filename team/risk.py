"""
team/risk.py — Phase 3 risk layer for group_8 (isolated, reviewable, no SDK imports).

One object, `RiskGuard`, owns every protective rule. The strategy (team/trader.py) never decides whether an
order is safe: it asks `check_order()` BEFORE the order is emitted, and an order that would breach a limit is
trimmed or dropped, never sent. The bot feeds the guard facts (fills, marks, equity, events, rejects, link
state) and calls `poll()` once per tick for the guard's own actions (stop-loss exits, kill-switch flatten).

Guards, in the order `check_order` applies them (the `guard` name is what shows up in logs and tests):

  KILL        kill switch active: nothing opens (a flatten-kill still lets closing orders out)
  HALT        symbol or market halted: nothing is sent; one log line per halt, then a count on resume
  LINK        a venue connection just came back: stand down a few seconds, positions are re-synced first
  RESUME      cooldown after a halt: no re-entry on the first tick
  REDUCE_ONLY soft loss stop / margin call / stopped-out symbol: only orders that shrink a position
  NOSHORT     an opening sell where shorting is not allowed (plain strategy orders are long-only)
  RATE        local quota, kept under the venue's 8 orders per tick per venue
  COLLAR      limit priced too far THROUGH the touch (fat finger, or a book that has gapped)
  SPREAD      book too wide to trade safely (gap / toxic)
  SSR         no new short on a symbol under the short-sale rule (it would be rejected)
  SIZE        shrink in a shock window and while ramping back in after a halt
  POSITION    per-symbol share cap (below the venue limit, pending orders counted)
  NOTIONAL    per-symbol, gross and net notional caps (share caps alone do not bound dollars)

Automatic kill-switch triggers (`trip`): hard session loss, reject rate, cumulative rejects, exception rate,
unstable link (repeated disconnects), liquidation. Human triggers: create a file named KILL (stop new orders)
or KILL_FLATTEN (stop and flatten) in the bot's working directory; delete it to resume. Every threshold is in
`RiskConfig` and argued in RISK.md.
"""
from __future__ import annotations

import logging
import os
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, NamedTuple

log = logging.getLogger("team.risk")


@dataclass(frozen=True)
class RiskConfig:
    """Every threshold in one place. Money limits are fractions of STARTING equity (summed over venues)."""

    # hard limits
    position_cap: int = 750            # shares per symbol; venue limit is 1,000, the gap is room for in-flight fills
    venue_limit: int = 1000
    symbol_frac: float = 0.15          # |position| x mark per symbol
    gross_frac: float = 0.60           # sum of |position| x mark
    net_frac: float = 0.40             # |sum of signed position x mark|
    order_frac: float = 0.05           # one order's notional
    pending_ttl_s: float = 5.0         # an unconfirmed order counts toward every cap this long
    # price sanity
    collar: float = 0.03               # how far through the far touch a limit may be priced; LULD is 8 %
    collar_shock: float = 0.06
    max_spread: float = 0.02           # ask / bid - 1
    max_spread_shock: float = 0.05
    # stop-loss
    pos_stop: float = 0.04             # per position, vs average cost
    pos_stop_cooldown_s: float = 60.0  # no re-entry into a stopped-out symbol
    stop_slip: float = 0.01            # exit limit is priced this far through the touch so it fills in a gap
    soft_dd: float = 0.05              # session loss: reduce-only
    hard_dd: float = 0.10              # session loss: flatten and kill
    soft_dd_clear: float = 0.025       # reduce-only lifts when the loss recovers below this
    # kill switch triggers
    rej_window_s: float = 10.0
    rej_window_max: int = 4
    rej_total: int = 8                 # the venue check fails at 10 rejects in a block
    err_window_s: float = 10.0
    err_max: int = 3
    disc_window_s: float = 120.0
    disc_max: int = 3
    stand_down_s: float = 5.0          # after a reconnect
    # halts and shocks
    resume_cooldown_s: float = 3.0
    resume_ramp_s: float = 30.0
    resume_frac: float = 0.25
    shock_window_s: float = 45.0       # a calendar event ramps in 15 ticks and settles after the overshoot
    flash_window_s: float = 10.0
    shock_frac: float = 0.5
    gap_frac: float = 0.025            # one mark-to-mark move this big counts as a gap
    # local quota
    rate_per_s: int = 4                # venue quota is 8 per tick
    # human switch
    kill_file: str = "KILL"
    kill_flatten_file: str = "KILL_FLATTEN"


class Decision(NamedTuple):
    ok: bool
    qty: int
    guard: str     # which guard decided ("" when the order passed untouched)
    why: str


class Flat(NamedTuple):
    """A closing order the guard wants sent (stop-loss exit or kill-switch flatten)."""
    symbol: str
    side: str
    qty: int
    px_hint: float      # marketable limit, already priced through the touch
    why: str


@dataclass
class Kill:
    active: bool = False
    flatten: bool = False
    source: str = ""        # "auto", "manual-file"
    reason: str = ""
    since: float = 0.0


def quote_skew(mid: float, position: int, limit: int, half_spread: float, vol_ratio: float = 1.0,
               toxicity: float = 0.0) -> tuple[float, float]:
    """Broker inventory skew. Returns (bid, ask).

    Long inventory shades BOTH quotes down (a cheaper ask attracts buyers, a cheaper bid repels more sellers);
    short shades them up. The shift is linear in inventory / limit and never more than one half-spread. The
    half-spread itself widens with volatility (vol_ratio = current / normal vol) and toxicity (0..1)."""
    inv = max(-1.0, min(1.0, position / float(limit)))
    hs = half_spread * max(1.0, vol_ratio) * (1.0 + max(0.0, min(1.0, toxicity)))
    shift = inv * hs
    return mid - shift - hs, mid - shift + hs


class RiskGuard:
    def __init__(self, cfg: RiskConfig | None = None, clock: Callable[[], float] = time.time) -> None:
        self.cfg = cfg or RiskConfig()
        self.clock = clock
        self.kill = Kill()
        self.stats: Counter = Counter()        # guard name -> times it fired (the evidence counters)
        self.events: list[str] = []            # every guard action, human readable (RISK_EVIDENCE excerpts)
        self.pos: dict[str, dict[str, int]] = {}      # venue -> symbol -> shares (synced from the portfolio)
        self.cost: dict[str, float] = {}              # symbol -> average cost of the open position
        self.mark: dict[str, float] = {}
        self.start_eq: dict[str, float] = {}
        self.eq: dict[str, float] = {}
        self.pending: dict[str, list[tuple[float, int]]] = {}   # symbol -> [(t, signed qty)]
        self.halted: dict[str, float] = {}
        self.suppressed: Counter = Counter()
        self.market_halt: float | None = None
        self.resume_until: dict[str, float] = {}
        self.ramp_until: dict[str, float] = {}
        self.mresume_until = 0.0               # after a MARKET_RESUMED: the same cooldown and ramp, every symbol
        self.mramp_until = 0.0
        self.shock_until: dict[str, float] = {}
        self.stopped_until: dict[str, float] = {}
        self.stop_sent: dict[str, float] = {}
        self.ssr: set[str] = set()
        self.reduce_only = ""                  # reason, "" = off
        self.sent: dict[str, list[float]] = {}  # venue -> send times
        self.rej_seen = 0
        self.rej_t: list[float] = []
        self.err_t: list[float] = []
        self.disc_t: list[float] = []
        self.stand_down_until = 0.0
        self.down: set[str] = set()
        self._log_t: dict[tuple, float] = {}
        self._flat_sent: dict[str, float] = {}
        self._fpos: dict[str, int] = {}               # position as seen by fills only (cost basis bookkeeping)

    # ── logging / bookkeeping ───────────────────────────────────────────────

    def _note(self, guard: str, msg: str, key: str = "", every: float = 5.0) -> None:
        """Count every firing; log at most once per `every` seconds per (guard, key) so a guard never floods."""
        self.stats[guard] += 1
        now = self.clock()
        k = (guard, key)
        if now - self._log_t.get(k, -1e9) >= every:
            self._log_t[k] = now
            line = f"RISK GUARD={guard} {msg}"
            self.events.append(line)
            del self.events[:-500]
            log.warning(line)

    def total(self, sym: str) -> int:
        return sum(p.get(sym, 0) for p in self.pos.values())

    def equity_ref(self) -> float:
        return sum(self.start_eq.values()) or 0.0

    def gross(self) -> float:
        return sum(abs(self.total(s)) * self.mark.get(s, 0.0) for s in self._symbols())

    def net(self) -> float:
        return sum(self.total(s) * self.mark.get(s, 0.0) for s in self._symbols())

    def _symbols(self) -> set[str]:
        return {s for p in self.pos.values() for s in p}

    def _live_pending(self, sym: str) -> list[tuple[float, int]]:
        now = self.clock()
        live = [(t, q) for t, q in self.pending.get(sym, []) if now - t < self.cfg.pending_ttl_s]
        self.pending[sym] = live
        return live

    # ── inputs from the bot ───────────────────────────────────────────────────

    def sync_positions(self, venue: str, positions: dict[str, int]) -> None:
        self.pos[venue] = {s: int(q) for s, q in positions.items() if q}
        for s in self.pos[venue]:                                  # inventory granted at the open has no fill:
            if self.mark.get(s) and not self.cost.get(s):          # its cost is the first mark we see
                self.cost[s] = self.mark[s]

    def on_marks(self, marks: dict[str, float]) -> None:
        now = self.clock()
        for s, m in marks.items():
            prev = self.mark.get(s)
            if prev and m > 0 and abs(m / prev - 1.0) > self.cfg.gap_frac:
                self.shock_until[s] = now + self.cfg.shock_window_s
                self._note("GAP", f"{s} mark {prev:.2f}->{m:.2f} ({m / prev - 1:+.1%}): shock mode "
                           f"{self.cfg.shock_window_s:.0f}s, size x{self.cfg.shock_frac}, collar widened", s)
            if m > 0:
                self.mark[s] = m
                if not self.cost.get(s) and s in self._symbols():
                    self.cost[s] = m

    def on_equity(self, venue: str, nw: float) -> None:
        if nw <= 0:
            return
        self.start_eq.setdefault(venue, nw)
        self.eq[venue] = nw

    def session_loss(self) -> float:
        """Worst loss across venues as a fraction of that venue's starting equity."""
        worst = 0.0
        for v, s in self.start_eq.items():
            if s > 0 and v in self.eq:
                worst = max(worst, 1.0 - self.eq[v] / s)
        return worst

    def on_fill(self, side: str, sym: str, qty: int, px: float) -> None:
        signed = qty if side == "buy" else -qty
        held = self._fpos.get(sym, self.total(sym))   # position before this fill, from fills (not the lagging sync)
        new = held + signed
        self._fpos[sym] = new
        if held == 0 or (held > 0) == (signed > 0):
            base = abs(held) * self.cost.get(sym, px)
            self.cost[sym] = (base + qty * px) / max(abs(held) + qty, 1)
        elif abs(signed) > abs(held):             # flipped through zero: the remainder is a new position
            self.cost[sym] = px
        if new == 0:
            self.cost.pop(sym, None)
            self._fpos.pop(sym, None)
        left = qty                                # a fill confirms (removes) the matching pending reservation
        kept = []
        for t, q in self.pending.get(sym, []):
            if left > 0 and (q > 0) == (signed > 0):
                take = min(left, abs(q))
                left -= take
                if abs(q) - take > 0:
                    kept.append((t, (abs(q) - take) * (1 if q > 0 else -1)))
            else:
                kept.append((t, q))
        self.pending[sym] = kept
        # keep our own view of the position current until the next portfolio sync
        for v in list(self.pos)[:1]:
            self.pos[v][sym] = self.pos[v].get(sym, 0) + signed
            if self.pos[v][sym] == 0:
                del self.pos[v][sym]

    def on_reject_total(self, n: int) -> None:
        """`n` is the running count of venue rejects (the bot counts 'Exchange error' log lines)."""
        now = self.clock()
        if n < self.rej_seen:
            self.rej_seen = n                      # counter was reset at a new block
            self.rej_t.clear()
        self.rej_t.extend([now] * (n - self.rej_seen))
        self.rej_seen = n
        self.rej_t = [t for t in self.rej_t if now - t <= self.cfg.rej_window_s]
        if len(self.rej_t) >= self.cfg.rej_window_max:
            self.trip(f"reject rate {len(self.rej_t)} in {self.cfg.rej_window_s:.0f}s", flatten=False)
        elif n >= self.cfg.rej_total:
            self.trip(f"{n} rejects this block (venue check fails at 10)", flatten=False)

    def on_error(self, exc: BaseException | str) -> None:
        now = self.clock()
        self.err_t = [t for t in self.err_t if now - t <= self.cfg.err_window_s] + [now]
        self._note("ERROR", f"exception in strategy: {exc!r}", "err", every=2.0)
        if len(self.err_t) >= self.cfg.err_max:
            self.trip(f"{len(self.err_t)} exceptions in {self.cfg.err_window_s:.0f}s", flatten=False)

    def on_disconnect(self, venue: str) -> None:
        now = self.clock()
        self.down.add(venue)
        self.disc_t = [t for t in self.disc_t if now - t <= self.cfg.disc_window_s] + [now]
        self._note("LINK", f"venue {venue} disconnected ({len(self.disc_t)} in {self.cfg.disc_window_s:.0f}s)",
                   venue)
        if len(self.disc_t) >= self.cfg.disc_max:
            self.trip(f"link unstable: {len(self.disc_t)} disconnects in {self.cfg.disc_window_s:.0f}s",
                      flatten=False)

    def on_connect(self, venue: str) -> None:
        """Connection (re)established: our idea of in-flight orders is void, wait before trading."""
        self.down.discard(venue)
        self.stand_down_until = self.clock() + self.cfg.stand_down_s
        self.pending.clear()
        self.pos.pop(venue, None)                  # stale until the next portfolio sync
        self._note("LINK", f"venue {venue} connected: pending cleared, standing down "
                   f"{self.cfg.stand_down_s:.0f}s until positions re-sync", venue + "c")

    # ── the kill switch ─────────────────────────────────────────────────────────

    def trip(self, reason: str, flatten: bool = False, source: str = "auto") -> None:
        if self.kill.active and (self.kill.flatten or not flatten):
            return
        self.kill = Kill(True, flatten, source, reason, self.clock())
        self.stats["KILL"] += 1
        line = f"RISK GUARD=KILL TRIPPED ({source}): {reason}; flatten={flatten}"
        self.events.append(line)
        log.error(line)

    def clear(self, source: str = "manual") -> None:
        if self.kill.active:
            line = f"RISK GUARD=KILL cleared ({source}); was: {self.kill.reason}"
            self.events.append(line)
            log.warning(line)
        self.kill = Kill()

    def _poll_human(self) -> None:
        c = self.cfg
        for name, flat in ((c.kill_flatten_file, True), (c.kill_file, False)):
            if os.path.exists(name):
                if not self.kill.active or (flat and not self.kill.flatten):
                    self.trip(f"human switch: file {name!r} exists", flatten=flat, source="manual-file")
                return
        if self.kill.active and self.kill.source == "manual-file":
            self.clear("human switch file removed")

    # ── events ────────────────────────────────────────────────────────────────

    def on_event(self, event: str, data: dict) -> None:
        now, c = self.clock(), self.cfg
        sym = data.get("symbol")
        if event == "SESSION_PREOPEN":             # a new block: auto state resets, a human KILL file does not
            if self.kill.source != "manual-file":
                self.kill = Kill()
            self.halted.clear(); self.market_halt = None; self.pending.clear(); self.reduce_only = ""
            self.mresume_until = self.mramp_until = 0.0
            self.start_eq.clear(); self.eq.clear(); self.rej_t.clear(); self.err_t.clear(); self.stopped_until.clear()
        elif event == "TRADING_HALT" and sym:
            self.halted[sym] = now
            self.suppressed[sym] = 0
            self._note("HALT", f"{sym} halted ({data.get('reason', '')}); sending nothing until resume", sym, 0)
        elif event == "TRADING_RESUMED" and sym:
            t0 = self.halted.pop(sym, now)
            self.resume_until[sym] = now + c.resume_cooldown_s
            self.ramp_until[sym] = now + c.resume_cooldown_s + c.resume_ramp_s
            self.pending.pop(sym, None)
            self._note("RESUME", f"{sym} resumed after {now - t0:.0f}s; {self.suppressed.pop(sym, 0)} orders "
                       f"suppressed during the halt; cooldown {c.resume_cooldown_s:.0f}s then size x{c.resume_frac} "
                       f"for {c.resume_ramp_s:.0f}s", sym, 0)
        elif event == "MARKET_HALT":
            self.market_halt = now
            self.suppressed["*"] = 0
            self._note("HALT", "MARKET halted; sending nothing until resume", "*", 0)
        elif event == "MARKET_RESUMED":
            t0, self.market_halt = self.market_halt or now, None
            self.mresume_until = now + c.resume_cooldown_s
            self.mramp_until = now + c.resume_cooldown_s + c.resume_ramp_s
            self.pending.clear()
            self._note("RESUME", f"MARKET resumed after {now - t0:.0f}s; {self.suppressed.pop('*', 0)} orders "
                       f"suppressed; same cooldown and ramp on every symbol", "*", 0)
        elif event in ("CALENDAR_EVENT", "SHOCK"):
            syms = data.get("affected") or ([sym] if sym else [])
            for s in syms or list(self.mark):
                self.shock_until[s] = now + c.shock_window_s
            self._note("SHOCK", f"{event} on {len(syms)} symbol(s): size x{c.shock_frac}, collar "
                       f"{c.collar_shock:.0%}, spread {c.max_spread_shock:.0%} for {c.shock_window_s:.0f}s", "shock", 1)
        elif event == "FLASH" and sym:
            self.shock_until[sym] = now + c.flash_window_s
            self._note("SHOCK", f"FLASH on {sym}: shock mode {c.flash_window_s:.0f}s", sym, 1)
        elif event == "SSR_ON" and sym:
            self.ssr.add(sym)
        elif event == "MARGIN_CALL":
            self.reduce_only = "margin call"
            self._note("REDUCE_ONLY", "MARGIN_CALL: opening orders blocked, de-risking only", "mc", 1)
        elif event == "LIQUIDATION":
            self.trip("LIQUIDATION event from the venue", flatten=False)

    # ── the pre-trade check ────────────────────────────────────────────────────

    def _resume_until(self, sym: str) -> float:
        return max(self.resume_until.get(sym, 0.0), self.mresume_until)

    def _ramp_until(self, sym: str) -> float:
        return max(self.ramp_until.get(sym, 0.0), self.mramp_until)

    def is_halted(self, sym: str) -> bool:
        return self.market_halt is not None or sym in self.halted

    def check_order(self, sym: str, side: str, qty: int, px: float, *, bid: float | None, ask: float | None,
                    venue: str = "V1", closing: bool = False, allow_short: bool = False,
                    short_cap: int = 0, venue_pos: int | None = None) -> Decision:
        """The gate. Returns the (possibly trimmed) quantity the bot may send, or ok=False with the guard that
        stopped it. `closing=True` marks an order the guard itself asked for (stop-loss exit, flatten).
        `venue_pos` is what we hold on the venue the order goes to: a sell can only reduce that much, the rest
        would open a short."""
        c, now = self.cfg, self.clock()
        qty = int(qty)
        if qty <= 0:
            return Decision(False, 0, "SIZE", "non-positive quantity")
        if self.kill.active and not (closing and self.kill.flatten):
            self._note("KILL", f"blocked {side} {qty} {sym}: {self.kill.reason}", "kb", 10)
            return Decision(False, 0, "KILL", self.kill.reason)
        if self.is_halted(sym):
            self.suppressed[sym if sym in self.halted else "*"] += 1
            self.stats["HALT"] += 1
            return Decision(False, 0, "HALT", "halted")        # silent: no log, no reject, one summary on resume
        if venue in self.down or now < self.stand_down_until:
            self._note("LINK", f"blocked {side} {qty} {sym}: link standing down", "ld", 10)
            return Decision(False, 0, "LINK", "link standing down")
        held = self.total(sym)
        pend = self._live_pending(sym)
        pend_buy = sum(q for _, q in pend if q > 0)
        pend_sell = sum(-q for _, q in pend if q < 0)
        base = held if venue_pos is None else venue_pos
        if side == "sell":
            reducing = max(0, min(qty, base - pend_sell))
        else:
            reducing = max(0, min(qty, -base - pend_buy))
        opening = qty - reducing

        # ── opening part only from here: reducing orders are never held back by limits ──
        reason = block = ""
        if opening > 0:
            if self.reduce_only:
                reason, block = f"reduce-only ({self.reduce_only})", "REDUCE_ONLY"
            elif now < self._resume_until(sym) and not closing:
                reason, block = f"resume cooldown ({self._resume_until(sym) - now:.1f}s left)", "RESUME"
            elif now < self.stopped_until.get(sym, 0.0):
                reason, block = "symbol stopped out, cooling off", "REDUCE_ONLY"
            elif side == "sell" and not allow_short:
                reason, block = "no shorting here", "NOSHORT"
            elif side == "sell" and sym in self.ssr:
                reason, block = "short-sale rule active", "SSR"
        if reason:
            opening = 0

        sent = [t for t in self.sent.get(venue, []) if now - t < 1.0]
        self.sent[venue] = sent
        if len(sent) >= c.rate_per_s and not closing:
            self._note("RATE", f"blocked {side} {qty} {sym}: {len(sent)} orders in the last second on {venue}",
                       venue, 2)
            return Decision(False, 0, "RATE", "local quota")

        mid = (bid + ask) / 2 if bid and ask else None
        shock = now < self.shock_until.get(sym, 0.0)
        if bid and ask and px > 0:
            lim = c.collar_shock if shock else c.collar
            far = px / ask - 1.0 if side == "buy" else 1.0 - px / bid      # how far THROUGH the far touch we would pay
            if far > lim:
                self._note("COLLAR", f"blocked {side} {qty} {sym} @ {px:.2f}: {far:.1%} through the "
                           f"{'ask' if side == 'buy' else 'bid'} {(ask if side == 'buy' else bid):.2f} (collar {lim:.0%})",
                           sym, 2)
                return Decision(False, 0, "COLLAR", "price outside collar")
        if bid and ask and not closing and opening > 0:
            wide = c.max_spread_shock if shock else c.max_spread
            if ask / bid - 1.0 > wide:                 # gapped / toxic book: no new risk, but exits stay open
                self._note("SPREAD", f"no new {side} {opening} {sym}: spread {ask / bid - 1:.1%} > {wide:.0%}", sym, 2)
                opening, reason, block = 0, "book too wide", "SPREAD"

        guard = ""
        if opening > 0:
            mult = 1.0
            if shock:
                mult = min(mult, c.shock_frac)
            if now < self._ramp_until(sym):
                mult = min(mult, c.resume_frac)
            if mult < 1.0:
                want = max(1, int(opening * mult))
                if want < opening:
                    guard = "SIZE"
                opening = want
            eq, m = self.equity_ref(), (mid or self.mark.get(sym) or px)
            room = opening
            if side == "buy":
                room = min(room, c.position_cap - max(held, 0) - pend_buy, c.venue_limit - max(held, 0) - pend_buy)
            else:
                room = min(room, short_cap - max(-held, 0) - pend_sell, c.position_cap)
            if room < opening:
                guard = "POSITION"
            opening = max(0, room)
            if eq > 0 and m > 0 and opening > 0:
                sym_room = (c.symbol_frac * eq - (abs(held) + sum(abs(q) for _, q in pend)) * m) / m
                gross_room = (c.gross_frac * eq - self.gross()) / m
                sign = 1 if side == "buy" else -1
                net_room = (c.net_frac * eq - sign * self.net()) / m
                ord_room = c.order_frac * eq / m
                nroom = int(max(0.0, min(sym_room, gross_room, net_room, ord_room)))
                if nroom < opening:
                    guard = "NOTIONAL"
                    opening = nroom
        qty_ok = reducing + opening
        guard = block or guard or "POSITION"
        if qty_ok <= 0:
            self._note(guard, f"dropped {side} {qty} {sym}: {reason or 'limit reached'}", sym + guard, 15)
            return Decision(False, 0, guard, reason or "limit reached")
        if qty_ok < qty:
            self._note(guard, f"trimmed {side} {qty}->{qty_ok} {sym}", sym + guard + "t", 5)
            return Decision(True, qty_ok, guard, reason or "trimmed")
        return Decision(True, qty_ok, "", "")

    def reserve(self, sym: str, side: str, qty: int, venue: str = "V1") -> None:
        """Call once the order is actually emitted: it now counts toward every cap and the send quota."""
        now = self.clock()
        self.pending.setdefault(sym, []).append((now, qty if side == "buy" else -qty))
        self.sent.setdefault(venue, []).append(now)

    # ── once per tick ────────────────────────────────────────────────────────────

    def poll(self) -> list[Flat]:
        """Run the guard's own rules; returns at most ONE closing order (the largest position first) for the bot to send."""
        c, now = self.cfg, self.clock()
        self._poll_human()
        loss = self.session_loss()
        if loss >= c.hard_dd:
            self.trip(f"session loss {loss:.1%} >= hard stop {c.hard_dd:.0%}", flatten=True)
        elif loss >= c.soft_dd and not self.reduce_only:
            self.reduce_only = f"session loss {loss:.1%}"
            self._note("REDUCE_ONLY", f"session loss {loss:.1%} >= soft stop {c.soft_dd:.0%}: only orders that "
                       "shrink a position are allowed", "soft", 1)
        elif self.reduce_only.startswith("session loss") and loss < c.soft_dd_clear:
            self._note("REDUCE_ONLY", f"session loss back to {loss:.1%}: reduce-only lifted", "lift", 1)
            self.reduce_only = ""
        for sym in sorted(self._symbols(), key=lambda s: -abs(self.total(s)) * self.mark.get(s, 0.0)):
            held, m, cost = self.total(sym), self.mark.get(sym), self.cost.get(sym)
            if not held or not m or not cost or self.is_halted(sym):
                continue
            pnl = (m / cost - 1.0) * (1 if held > 0 else -1)
            stop = pnl <= -c.pos_stop
            flat = self.kill.active and self.kill.flatten
            if not (stop or flat):
                continue
            if now - self._flat_sent.get(sym, -1e9) < c.pending_ttl_s + 0.1:     # retry only once the last exit has expired
                continue
            self._flat_sent[sym] = now
            side = "sell" if held > 0 else "buy"
            px = round(m * (1 - c.stop_slip) if held > 0 else m * (1 + c.stop_slip), 2)
            why = (f"stop-loss {sym}: {pnl:+.1%} vs cost {cost:.2f} (stop -{c.pos_stop:.0%})" if stop
                   else f"flatten {sym}: kill switch ({self.kill.reason})")
            if stop:
                self.stopped_until[sym] = now + c.pos_stop_cooldown_s
                self._note("STOP_LOSS", f"{why}; exit {side} {abs(held)} through the touch, no re-entry "
                           f"{c.pos_stop_cooldown_s:.0f}s", sym, 0)
            else:
                self._note("FLATTEN", why, sym, 0)
            return [Flat(sym, side, abs(held), px, why)]      # one per tick: the bot sends one order per tick
        return []

    def final_check(self, sym: str, side: str, qty: int, price: float, venue: str = "V1") -> tuple[bool, str]:
        """Second line, called at SEND time (an order parked for another venue may have waited a tick):
        only the rules an event can have changed since check_order ran."""
        if self.kill.active and not self.kill.flatten:
            return False, f"kill switch: {self.kill.reason}"
        if self.is_halted(sym):
            self.suppressed[sym if sym in self.halted else "*"] += 1
            return False, "halted"
        if venue in self.down:
            return False, "venue down"
        return True, "ok"

    def summary(self) -> str:
        s = ", ".join(f"{k}={v}" for k, v in sorted(self.stats.items())) or "no guard has fired"
        return (f"RISK summary: {s} | gross ${self.gross():,.0f} net ${self.net():,.0f} "
                f"session loss {self.session_loss():.2%} kill={'ON ' + self.kill.reason if self.kill.active else 'off'}")


def install_signal_switch(guard: RiskGuard) -> bool:
    """Human switch #2 (besides the KILL file): `kill -USR1 <pid>` trips it, `kill -USR2 <pid>` clears it.
    Best effort: only possible from the main thread on a platform with these signals."""
    import signal
    try:
        signal.signal(signal.SIGUSR1, lambda *_: guard.trip("human switch: SIGUSR1", flatten=False, source="manual-signal"))
        signal.signal(signal.SIGUSR2, lambda *_: guard.clear("human switch: SIGUSR2"))
        return True
    except (AttributeError, ValueError, OSError):
        return False
