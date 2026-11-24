#!/usr/bin/env python
"""
scripts/replay_risk.py — replay a recorded block through the real MyTrader (guard included) and report what the
Phase 3 guards did, on the tape's own halts, shocks and gaps.

It reuses the course harness (scripts/week02_event_backtest.py: tape time, events delivered to on_event, depth-aware
fills, fees) and adds three things the harness does not give you:

  * every RISK GUARD / GATE / EVENT log line, stamped with TAPE time (seconds since the open), written to --out
  * an independent audit of the guard: orders sent into a halted symbol (counted from the TAPE's halt windows, not
    from the guard's own bookkeeping), peak gross / per-symbol exposure, peak drawdown, rejects the venue would send
  * --naive: the same replay with the guard's limits switched off, so you can see what the guard prevented
  * --stress NAME: wrap one of the course baselines (TickMomentum, BuyAndHold) in the same guard and compare it with
    the unprotected baseline on the same tape: "a good signal still blows up" without the guard

Usage (repo root of the team repo, tape = the Canvas recording for the week):
    python scripts/replay_risk.py sessions/session_week06_20261106_214023_market.jsonl --out RISK_REPLAY_week6.txt
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "engine"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from arena.trader import Trader                               # noqa: E402
from scripts.week02_event_backtest import BASELINES, EventBacktester   # noqa: E402  (the course harness)
from shared.messages import Signal                            # noqa: E402
from team.risk import RiskGuard                               # noqa: E402
from team.shock_bot import _net_worth                         # noqa: E402
from team.trader import MyTrader                              # noqa: E402


def tape_halts(path: str) -> dict[str, list[list[float]]]:
    """symbol -> [[halt_ts, resume_ts], ...] straight from the recording ('*' = market-wide)."""
    out: dict[str, list[list[float]]] = {}
    open_: dict[str, list[float]] = {}
    with open(path) as fh:
        for line in fh:
            rec = json.loads(line)
            m = rec.get("msg") or {}
            if m.get("type") != "session_event":
                continue
            ev, d, ts = m.get("event"), m.get("data") or {}, float(rec["ts"])
            sym = d.get("symbol") or "*"
            if ev in ("TRADING_HALT", "MARKET_HALT"):
                open_[sym] = [ts, 1e18]
                out.setdefault(sym, []).append(open_[sym])
            elif ev in ("TRADING_RESUMED", "MARKET_RESUMED") and sym in open_:
                open_.pop(sym)[1] = ts
    return out


class StampedLines(logging.Handler):
    """Collect log lines with tape-time stamps."""

    def __init__(self, clock, t0) -> None:
        super().__init__(level=logging.INFO)
        self.clock, self.t0, self.lines = clock, t0, []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(f"+{self.clock() - self.t0[0]:7.1f}s {record.name:10s} {record.getMessage()}")


class Guarded(Trader):
    """Any strategy + the Phase 3 guard, the way MyTrader uses it: facts in, check_order before every order out,
    stop-loss / flatten exits from poll(), kill switch stops everything."""

    def __init__(self, inner: Trader) -> None:
        self.inner, self.now = inner, __import__("time").time
        self.guard = RiskGuard(clock=lambda: self.now())
        if hasattr(inner, "now"):
            inner.now = lambda: self.now()

    def on_event(self, event, message, data):
        self.guard.on_event(event, data)
        self.inner.on_event(event, message, data)

    def on_fill(self, side, symbol, quantity, price):
        self.guard.on_fill(side, symbol, quantity, price)
        self.inner.on_fill(side, symbol, quantity, price)

    def on_tick(self, market, portfolio):
        g = self.guard
        g.sync_positions("V1", portfolio.positions)
        g.on_equity("V1", _net_worth(portfolio, market))
        g.on_marks({s: market.mid_price(s) for s in market.symbols()
                    if market.best_bid(s) and market.best_ask(s) and market.mid_price(s)})
        for f in g.poll():
            bid, ask = market.best_bid(f.symbol), market.best_ask(f.symbol)
            px = round(bid * (1 - g.cfg.stop_slip), 2) if f.side == "sell" and bid else \
                round(ask * (1 + g.cfg.stop_slip), 2) if f.side == "buy" and ask else f.px_hint
            d = g.check_order(f.symbol, f.side, f.qty, px, bid=bid, ask=ask, closing=True, allow_short=True, short_cap=0)
            if d.ok:
                g.reserve(f.symbol, f.side, d.qty)
                return Signal(symbol=f.symbol, side=f.side, quantity=d.qty, price=px)
        if g.kill.active:
            return None
        sig = self.inner.on_tick(market, portfolio)
        if sig is None:
            return None
        d = g.check_order(sig.symbol, sig.side, int(sig.quantity), float(sig.price), bid=market.best_bid(sig.symbol),
                          ask=market.best_ask(sig.symbol))
        if not d.ok:
            return None
        g.reserve(sig.symbol, sig.side, d.qty)
        return Signal(symbol=sig.symbol, side=sig.side, quantity=d.qty, price=sig.price)


def stress(a) -> int:
    """Same tape, same baseline, with and without the guard: what each one's worst moments look like."""
    rows, lines = [], []
    for label, make in (("unprotected", lambda: BASELINES[a.stress]()), ("guarded", lambda: Guarded(BASELINES[a.stress]()))):
        bot = make()
        bt = EventBacktester(bot, cash=a.cash, fill="sweep", fee=a.fee, cap=a.cap, seed_shares=a.seed_shares)
        peak = {"gross": 0.0, "shares": 0, "sym": "", "halt": 0}
        orig = bot.on_tick
        halts = tape_halts(a.tape)

        def on_tick(market, portfolio, _o=orig, _bt=bt, _p=peak):
            sig = _o(market, portfolio)
            if sig is not None and any(w[0] <= _bt.ts < w[1] for w in halts.get(sig.symbol, []) + halts.get("*", [])):
                _p["halt"] += 1                    # the venue would REJECT this order: one reject each
            _p["gross"] = max(_p["gross"], sum(abs(q) * _bt.marks.get(s, 0.0) for s, q in _bt.pf.positions.items()))
            for s, q in _bt.pf.positions.items():
                if abs(q) > _p["shares"]:
                    _p["shares"], _p["sym"] = abs(q), s
            return sig

        bot.on_tick = on_tick
        r = bt.run(pathlib.Path(a.tape), f"{a.stress} {label}")
        extra = f"kill={'ON ' + bot.guard.kill.reason if label == 'guarded' and bot.guard.kill.active else 'off'}" if label == "guarded" else ""
        stats = dict(bot.guard.stats) if label == "guarded" else {}
        rows.append(f"{r.name:24s} P&L {r.pnl:+10,.2f} ({r.pnl / r.start_nw:+.2%})  max drawdown {r.max_drawdown / r.start_nw:6.2%}  "
                    f"peak gross {peak['gross'] / r.start_nw:6.1%}  most shares {peak['shares']:4d} {peak['sym']:5s} "
                    f"fills {len(r.fills):4d} fees {r.fees:8,.2f} orders into a halted symbol (= rejects) {peak['halt']:3d} {extra}")
        if stats:
            lines.append(f"guard counters: {dict(sorted(stats.items()))}")
    text = [f"tape: {a.tape}", f"baseline: {a.stress} (course harness, sweep fills, fee {a.fee:.2%}, cash {a.cash:,.0f})"] + rows + lines
    pathlib.Path(a.out).write_text("\n".join(text) + "\n")
    print("\n".join(text))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("tape")
    ap.add_argument("--out", default="RISK_REPLAY.txt")
    ap.add_argument("--cash", type=float, default=225_000.0)
    ap.add_argument("--cap", type=int, default=1000, help="venue position limit (week06.json: 1000)")
    ap.add_argument("--seed-shares", type=int, default=20)
    ap.add_argument("--fee", type=float, default=0.0015)
    ap.add_argument("--stress", metavar="BASELINE", choices=sorted(BASELINES), help="compare a course baseline with and without the guard")
    ap.add_argument("--naive", action="store_true", help="switch the guard's limits off (audit what it prevents)")
    a = ap.parse_args(argv)
    if a.stress:
        return stress(a)

    bot = MyTrader()
    if a.naive:
        bot.guard.cfg = dataclasses.replace(
            bot.guard.cfg, position_cap=10**9, venue_limit=10**9, symbol_frac=1e9, gross_frac=1e9, net_frac=1e9,
            order_frac=1e9, collar=1.0, collar_shock=1.0, max_spread=1.0, max_spread_shock=1.0, pos_stop=1e9,
            soft_dd=1e9, hard_dd=1e9, shock_frac=1.0, resume_frac=1.0, resume_cooldown_s=0.0, rate_per_s=10**9)
    bt = EventBacktester(bot, cash=a.cash, fill="sweep", fee=a.fee, cap=a.cap, seed_shares=a.seed_shares)
    t0 = [0.0]
    handler = StampedLines(lambda: bt.ts, t0)
    for name in ("team", "team.risk", "team.venues"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        lg.addHandler(handler)
        lg.propagate = False

    halts = tape_halts(a.tape)
    audit = {"orders": 0, "into_halt_after_notice": 0, "into_halt_in_latency": 0, "max_gross": 0.0,
             "max_sym_frac": 0.0, "max_sym": "", "max_shares": 0, "max_shares_sym": ""}
    told: set[str] = set()
    orig_event, orig_tick = bot.on_event, bot.on_tick

    def on_event(event, message, data):
        sym = data.get("symbol") or "*"
        if event in ("TRADING_HALT", "MARKET_HALT"):
            told.add(sym)
        elif event in ("TRADING_RESUMED", "MARKET_RESUMED"):
            told.discard(sym)
        return orig_event(event, message, data)

    def on_tick(market, portfolio):
        if not t0[0]:
            t0[0] = bt.ts
        sig = orig_tick(market, portfolio)
        if sig is not None:
            audit["orders"] += 1
            for w in halts.get(sig.symbol, []) + halts.get("*", []):
                if w[0] <= bt.ts < w[1]:
                    key = "into_halt_after_notice" if (sig.symbol in told or "*" in told) else "into_halt_in_latency"
                    audit[key] += 1
        eq = bt._nw()
        gross = 0.0
        for s, q in bt.pf.positions.items():
            m = bt.marks.get(s, 0.0)
            gross += abs(q) * m
            if eq > 0 and abs(q) * m / eq > audit["max_sym_frac"]:
                audit["max_sym_frac"], audit["max_sym"] = abs(q) * m / eq, s
            if abs(q) > audit["max_shares"]:
                audit["max_shares"], audit["max_shares_sym"] = abs(q), s
        audit["max_gross"] = max(audit["max_gross"], gross)
        return sig

    bot.on_event, bot.on_tick = on_event, on_tick
    res = bt.run(pathlib.Path(a.tape), "MyTrader (limits OFF; halts still honoured)" if a.naive else "MyTrader (guarded)")

    out = pathlib.Path(a.out)
    risk = [l for l in handler.lines if "RISK GUARD" in l or "GUARD EXIT" in l or "RISK summary" in l]
    ctx = [l for l in handler.lines if "EVENT" in l and any(k in l for k in
           ("TRADING_HALT", "TRADING_RESUMED", "CALENDAR_EVENT", "SSR_ON", "MARKET_HALT", "MARKET_RESUMED", "FLASH"))]
    summary = [
        f"tape: {a.tape}",
        f"{res.name}: P&L {res.pnl:+,.2f} on {res.start_nw:,.0f} ({res.pnl / res.start_nw:+.3%})  fills={len(res.fills)}  "
        f"fees={res.fees:,.2f}  max drawdown {res.max_drawdown:,.2f} ({res.max_drawdown / res.start_nw:.2%})  "
        f"errors={res.errors}",
        f"orders emitted {audit['orders']}; into a halted symbol AFTER the bot was told: {audit['into_halt_after_notice']}; "
        f"inside the 0.25 s notice latency (unavoidable): {audit['into_halt_in_latency']}",
        f"peak gross ${audit['max_gross']:,.0f} ({audit['max_gross'] / res.start_nw:.1%} of equity); largest single name "
        f"{audit['max_sym']} {audit['max_sym_frac']:.1%} of equity; most shares in one name {audit['max_shares']} "
        f"{audit['max_shares_sym']} (limit 1,000)",
        f"guard counters: {dict(sorted(bot.guard.stats.items()))}",
        f"halt windows in the tape: " + ", ".join(f"{s} {len(w)}x" for s, w in sorted(halts.items())),
    ]
    out.write_text("\n".join(summary + ["", "── session events seen by the bot ──"] + ctx +
                             ["", "── guard actions (tape time since the open) ──"] + risk) + "\n")
    print("\n".join(summary))
    print(f"\n{len(risk)} guard lines, {len(ctx)} event lines -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
