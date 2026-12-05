"""Answer "what was the bot thinking at 14:32?" from a structured session log alone.

    python scripts/explain.py logs/decisions_X.jsonl 20:47            # +-30 s around 20:47:00 UTC
    python scripts/explain.py logs/decisions_X.jsonl 20:47:30 --window 10 --sym GOOGL
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from team.obslog import read_log  # noqa: E402


def hms(s: str) -> int:
    p = [int(x) for x in s.split(":")]
    return p[0] * 3600 + p[1] * 60 + (p[2] if len(p) > 2 else 0)


def sentence(r: dict) -> str:
    ev = r["ev"]
    if ev == "decision":
        extra = {k: v for k, v in r.items() if k not in ("t", "utc", "ev", "tick", "sym", "signal", "src")}
        return f"DECISION {r['src']:<5} {r['sym']:<6} -> {r['signal']:<8} {extra}"
    if ev == "order":
        return f"ORDER    {r['side']:<4} {r['qty']} {r['sym']} @ {r['px']} on {r['venue']} (source: {r['src']})"
    if ev == "fill":
        return f"FILL     {r['side']:<4} {r['qty']} {r['sym']} @ {r['px']}"
    if ev == "event":
        return f"EVENT    {r['name']}: {r.get('msg', '')}"
    if ev == "state":
        return (f"STATE    pnl {r['pnl']:+.2f}  nw {r['nw']:.0f}  risk {r['risk']}  rejects {r['rejects']}  halted {r['halted_syms']}  "
                f"ml {r['ml_mode']}{' KILLED' if r.get('ml_killed') else ''} hit {r.get('ml_hit')}  on_tick {r['tick_us_mean']}us  pos {r['positions']}")
    return f"{ev.upper()}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("at", help="HH:MM or HH:MM:SS, UTC (the log's own clock)")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--sym", default=None)
    a = ap.parse_args()
    rows = read_log(a.log)
    mid = hms(a.at)
    sel = [r for r in rows if r.get("utc") and abs(hms(r["utc"]) - mid) <= a.window and (a.sym is None or r.get("sym") in (None, a.sym))]
    print(f"{len(sel)} log lines within {a.window}s of {a.at} UTC (of {len(rows)} in the file)")
    last_state = None
    for r in sel:
        print(f"{r['utc']} tick {r['tick']:>5}  {sentence(r)}")
        if r["ev"] == "state":
            last_state = r
    if not sel:
        print("nothing logged in that window (the bot was idle or disconnected)")
