"""Monitoring view: turn a (running or finished) structured log into one health page.

    python scripts/health_view.py logs/decisions_X.jsonl --png evidence/health.png        # picture
    python scripts/health_view.py logs/decisions_X.jsonl --watch                          # text view, refreshes every 5 s

Panels: P&L and net worth, on_tick latency (mean / max per window) against the 500 us budget, orders by source, ML hit rate and
mode, rejects/halts.  Reads only the log, so it works on a live session (tail -f semantics) and on a replay alike."""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from team.obslog import read_log  # noqa: E402


def summarize(rows: list[dict]) -> dict:
    st = [r for r in rows if r["ev"] == "state"]
    orders = collections.Counter(r["src"] for r in rows if r["ev"] == "order")
    blocked = sum(1 for r in rows if r["ev"] == "decision" and r["signal"] == "blocked")
    last = st[-1] if st else {}
    return {"lines": len(rows), "ticks": max((r["tick"] for r in rows), default=0), "orders": dict(orders), "fills": sum(r["ev"] == "fill" for r in rows),
            "blocked_decisions": blocked, "last": last, "events": [r["name"] for r in rows if r["ev"] == "event"][-5:]}


def text_view(path: str) -> str:
    s = summarize(read_log(path))
    L = s["last"]
    age = ""
    if L:
        age = f"last state tick {L['tick']} at {L['utc']}Z"
    return (f"HEALTH {os.path.basename(path)}  {s['lines']} lines, {s['ticks']} ticks, {age}\n"
            f"  P&L {L.get('pnl', 0):+.2f}   nw {L.get('nw', 0):.0f}   risk {L.get('risk', '?')}   rejects {L.get('rejects', 0)}   "
            f"halted symbols {L.get('halted_syms', 0)}\n"
            f"  orders {s['orders']}  fills {s['fills']}  ML-blocked decisions {s['blocked_decisions']}\n"
            f"  ML {L.get('ml_mode', '?')} killed={L.get('ml_killed', 0)} hit={L.get('ml_hit')}   "
            f"on_tick mean {L.get('tick_us_mean', 0)} us, max {L.get('tick_us_max', 0)} us (budget 500 us)\n"
            f"  recent events: {s['events']}")


def png_view(path: str, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = read_log(path)
    st = [r for r in rows if r["ev"] == "state"]
    x = [r["tick"] for r in st]
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.2))
    ax[0, 0].plot(x, [r["pnl"] for r in st], lw=1); ax[0, 0].set_title("P&L (net worth - start)")
    ax[0, 1].plot(x, [r["tick_us_mean"] for r in st], label="mean (running)"); ax[0, 1].plot(x, [r["tick_us_max"] for r in st], label="max (running)")
    ax[0, 1].axhline(500, color="r", ls="--", lw=.8, label="500 us budget"); ax[0, 1].set_title("on_tick latency, us"); ax[0, 1].legend(fontsize=7)
    o = [r for r in rows if r["ev"] == "order"]
    c = collections.Counter(r["src"] for r in o)
    ax[1, 0].bar(list(c) or ["none"], list(c.values()) or [0]); ax[1, 0].set_title("orders by source"); ax[1, 0].tick_params(axis="x", labelsize=7)
    hit = [(r["tick"], r["ml_hit"]) for r in st if r.get("ml_hit") is not None]
    if hit:
        ax[1, 1].plot(*zip(*hit)); ax[1, 1].axhline(0.5, color="grey", ls=":", lw=.8)
    ax[1, 1].set_title("ML rolling hit rate (drift monitor)"); ax[1, 1].set_xlabel("tick")
    for a in ax.flat:
        a.grid(alpha=.3)
    fig.suptitle(text_view(path).splitlines()[0], fontsize=9)
    plt.tight_layout(); plt.savefig(out, dpi=120); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("--png"); ap.add_argument("--watch", action="store_true")
    a = ap.parse_args()
    if a.png:
        png_view(a.log, a.png); print("wrote", a.png)
    print(text_view(a.log))
    while a.watch:
        time.sleep(5); print("\033[2J\033[H" + text_view(a.log))
