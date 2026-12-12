#!/usr/bin/env python
"""Audit a replay log (evidence/replay_session5_week05_tape.txt): did the bot send an order into a halted symbol,
and did it trade again after TRADING_RESUMED?   python scripts/halt_audit.py evidence/replay_session5_week05_tape.txt

The log carries tape time as HH:MM:SSZ on every EVENT / ORDER / FILL line, so intervals are rebuilt from the tape's own
TRADING_HALT / TRADING_RESUMED events and compared with the bot's ORDER lines. Orders the bot's gate dropped appear as
'GATE dropped ...: symbol halted' and are counted separately: they never left the bot."""
import re
import sys

t = lambda s: sum(int(x) * m for x, m in zip(s.split(":"), (3600, 60, 1)))
halt, resumed, orders, dropped = {}, [], [], 0
open_halt: dict[str, int] = {}
for line in open(sys.argv[1]):
    m = re.search(r"EVENT TRADING_HALT\s+(\d+:\d+:\d+)Z \| Trading halted on (\w+)", line)
    if m:
        open_halt[m[2]] = t(m[1]); continue
    m = re.search(r"EVENT TRADING_RESUMED\s+(\d+:\d+:\d+)Z \| Trading resumed on (\w+)", line)
    if m and m[2] in open_halt:
        halt.setdefault(m[2], []).append((open_halt.pop(m[2]), t(m[1]))); resumed.append((m[2], t(m[1]))); continue
    m = re.search(r"(?:ORDER placed|FALLBACK order|POST-CROSS order|TELL ORDER|NEWS ORDER|FLASH ORDER|LINK ORDER|ML ORDER)\s+(\d+:\d+:\d+)Z\s+(buy|sell) (\d+) (\w+)", line)
    if m:
        orders.append((t(m[1]), m[2], int(m[3]), m[4]))
    g = re.search(r"GATE dropped (buy|sell) (\d+) (\w+)", line)
    if g:                                            # the bot logs the order, then the gate drops it: it never left
        dropped += "symbol halted" in line
        if orders and orders[-1][3] == g[3] and orders[-1][1] == g[1]:
            orders.pop()
bad = [o for o in orders if any(a <= o[0] < b for a, b in halt.get(o[3], []))]
after = [(s, ts, [o for o in orders if o[3] == s and ts <= o[0] <= ts + 15]) for s, ts in resumed]
print(f"halts: {sum(len(v) for v in halt.values())} across {sorted(halt)}; orders sent: {len(orders)}; "
      f"orders sent INTO a halted symbol: {len(bad)}; orders the gate dropped for a halt: {dropped}")
for s, ts, o in after:
    print(f"  resumed {s} at {ts // 3600:02d}:{ts % 3600 // 60:02d}:{ts % 60:02d}Z -> orders within 15 s: {len(o)}")
sys.exit(1 if bad else 0)
