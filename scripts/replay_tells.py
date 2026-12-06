#!/usr/bin/env python
"""Replay held-out week-9 history sessions through the REAL bot and score the desk-tell layer the way the finale does.

    PYTHONPATH=engine:. python scripts/replay_tells.py week09_history --sessions 150-199 [--fee-bp 8]

Per session: every desk print goes to MyTrader.on_public_trade at tick * TICK_SEC seconds, MyTrader.on_tick is called at
every tick with a market built from the recorded book, and each order the bot sends fills at the touch (a marketable limit)
with a taker fee. A SCORED MOMENT is a tell followed (within 8 ticks) by a large desk order, the only tells that have a
direction to be right about. The bot is right on a moment if its net order side on that symbol in the 8 ticks after the
tell equals the direction of the large order. Reports moments, accuracy, orders by layer, fees and mark-to-market P&L.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
for p in (ROOT / "engine", ROOT):            # the package's own team/ must win over any older copy on PYTHONPATH
    if p.is_dir():
        sys.path.insert(0, str(p))
os.environ.setdefault("OBS_LOG", "off")

TICK_S = float(os.environ.get("TICK_SEC", "1.4"))


class ReplayMarket:
    """The slice of MarketData the bot reads, backed by one session's recorded books."""

    def __init__(self, B: pd.DataFrame) -> None:
        self.syms = sorted(B.symbol.unique())
        self.cols = {}
        n = int(B.tick.max()) + 1
        for sym, g in B.groupby("symbol"):
            g = g.set_index("tick").reindex(range(n)).ffill()
            self.cols[sym] = {c: g[c].to_numpy(float) for c in ("mark", "bid1", "ask1", "bid_qty1", "ask_qty1", "volume")}
        self.t = 0
        self._books = {}

    def _v(self, sym, c):
        v = self.cols[sym][c][self.t]
        return float(v) if np.isfinite(v) else None

    def symbols(self): return list(self.syms)
    def mark(self, sym): return self._v(sym, "mark")
    def mid_price(self, sym): return self._v(sym, "mark")
    def best_bid(self, sym): return self._v(sym, "bid1")
    def best_ask(self, sym): return self._v(sym, "ask1")
    def top_qty(self, sym): return self._v(sym, "bid_qty1"), self._v(sym, "ask_qty1")
    def take_volume(self, sym): return self._v(sym, "volume") or 0.0
    def spread(self, sym):
        b, a = self.best_bid(sym), self.best_ask(sym)
        return (a - b) if (a and b) else None
    def prices(self, sym): return [self.mark(sym)]


class Pf:
    def __init__(self, cash=225_000.0):
        self.cash, self.positions = cash, {}
    def net_worth(self, m=None): return self.cash + sum(q * (m.mark(s) or 0) for s, q in self.positions.items() if m)
    def can_buy(self, s, q, p): return self.cash >= q * p
    def can_sell(self, s, q): return self.positions.get(s, 0) >= q


def run_session(root: str, session: int, fee_bp: float, quiet: bool = True) -> dict:
    import duckdb
    from team.trader import MyTrader
    from scripts.train_tells import build_tells
    con = duckdb.connect()
    con.execute(f"create view books as select * from read_parquet('{root}/books/session={session:04d}/*.parquet')")
    con.execute(f"create view trades as select * from read_parquet('{root}/trades/session_{session:04d}.parquet')")
    B = con.execute("select tick, symbol, mark, bid1, ask1, bid_qty1, ask_qty1, volume from books").df()
    T = con.execute("select tick, symbol, price, quantity, buyer_id, seller_id from trades order by tick").df()
    D = T[(T.buyer_id == "house_desk") | (T.seller_id == "house_desk")]
    desk = pd.DataFrame({"session": session, "tick": D.tick, "symbol": D.symbol, "q": D.quantity,
                         "side": np.where(D.buyer_id == "house_desk", 1, -1)}).sort_values(["symbol", "tick"])
    truth = build_tells(desk)                                           # scored moments come from the history's own labels

    mkt, pf = ReplayMarket(B), Pf()
    t = MyTrader()
    clock = [1_000_000.0]
    t.now = lambda: clock[0]
    t.rejects.clock = lambda: clock[0]
    t._start_nw = pf.cash
    by_tick = {k: g for k, g in D.groupby("tick")}
    orders, fees, fills = [], 0.0, []
    fee = fee_bp * 1e-4
    t.taker = fee
    logging.getLogger("team").setLevel(logging.WARNING)
    n = int(B.tick.max()) + 1
    for k in range(n):
        mkt.t, clock[0] = k, 1_000_000.0 + k * TICK_S
        for r in by_tick.get(k, pd.DataFrame()).itertuples():
            t.on_public_trade("V1", SimpleNamespace(symbol=r.symbol, quantity=int(r.quantity), price=float(r.price),
                                                    buyer_id=r.buyer_id, seller_id=r.seller_id))
        sig = t.on_tick(mkt, pf)
        if sig is None:
            continue
        orders.append((k, sig.symbol, sig.side, int(sig.quantity), t._src))
        px = mkt.best_ask(sig.symbol) if sig.side == "buy" else mkt.best_bid(sig.symbol)
        if px is None:
            continue
        sgn = 1 if sig.side == "buy" else -1
        pf.positions[sig.symbol] = pf.positions.get(sig.symbol, 0) + sgn * sig.quantity
        pf.cash -= sgn * sig.quantity * px + fee * sig.quantity * px
        fees += fee * sig.quantity * px
        fills.append((t._src, sig.symbol, sgn, int(sig.quantity), float(px)))
        t.on_fill(sig.side, sig.symbol, int(sig.quantity), float(px))
    mkt.t = n - 1
    nw = pf.net_worth(mkt)

    by_src = {}
    for src, sym, sgn, q, px in fills:                                 # P&L by layer: marked at the last mark, after the taker fee
        by_src[src] = by_src.get(src, 0.0) + sgn * q * ((mkt.mark(sym) or px) - px) - fee * q * px
    O = pd.DataFrame(orders, columns=["tick", "symbol", "side", "qty", "src"])
    scored = truth[truth.lab != 0]
    scored = scored[scored.q.isin([3, 4, 5, 6])]
    right = wrong = silent = 0
    for r in scored.itertuples():
        o = O[(O.symbol == r.symbol) & (O.tick >= r.tick) & (O.tick <= r.tick + 8) & (O.src == "tell")]
        net = (o.qty * np.where(o.side == "buy", 1, -1)).sum() if len(o) else 0
        if net == 0:
            silent += 1
            continue
        big_dir = r.side * r.lab                                       # +1 the desk bought, -1 it sold
        right += int(np.sign(net) == big_dir)
        wrong += int(np.sign(net) != big_dir)
    return {"session": session, "ticks": n, "tells_seen": t.tells.seen, "tell_orders": t.tell_orders,
            "scored": len(scored), "right": right, "wrong": wrong, "silent": silent, "fees": round(fees, 2),
            "pnl": round(nw - 225_000.0, 2), "pnl_by_src": {k: round(v, 1) for k, v in by_src.items()}, "orders_by_src": O.src.value_counts().to_dict() if len(O) else {},
            "killed": t.tells.killed, "live_hit": t.tells.hit_rate}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--sessions", default="150-155")
    ap.add_argument("--fee-bp", type=float, default=8.0)
    ap.add_argument("--tell-qty", type=int, default=None)
    ap.add_argument("--json")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.sessions.split("-"))
    if a.tell_qty:
        import team.trader as _T
        _T.TELL_QTY = a.tell_qty
    rows = [run_session(a.root, s, a.fee_bp) for s in range(lo, hi + 1)]
    for r in rows:
        print(json.dumps(r, default=str))
    R = pd.DataFrame(rows)
    sc = int(R.right.sum() + R.wrong.sum())
    print(f"\n{len(R)} sessions: scored moments traded {sc} of {int(R.scored.sum())} (silent {int(R.silent.sum())}); "
          f"direction accuracy {R.right.sum() / max(sc, 1):.1%}; tell orders {int(R.tell_orders.sum())}; fees ${R.fees.sum():,.0f}; "
          f"P&L ${R.pnl.sum():,.0f} (mean ${R.pnl.mean():,.0f}/session)")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(rows, default=str, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
