#!/usr/bin/env python3
"""Cut a replayable slice from the two Dec 6 tapes: python scripts/make_slice.py OUT.jsonl START_UTC END_UTC TAPE [TAPE ...]
Prepends (so the bot connects into a live-looking market): a throwaway book record 45 s early (the bot needs time to connect), the SESSION_OPEN event, then the last book snapshot per symbol before START.
Times are HH:MM:SS UTC on 2026-12-06 (the tape's `ts` is epoch seconds)."""
import json, sys
out, a, b, *tapes = sys.argv[1:]
base = 1796515200  # 2026-12-06 00:00:00Z
sec = lambda s: sum(int(x) * m for x, m in zip(s.split(":"), (3600, 60, 1)))
w0, w1 = base + sec(a), base + sec(b)
opens, last, win = None, {}, []
for t in tapes:
    for line in open(t):
        r = json.loads(line)
        if r.get("aux"):
            continue
        m = r["msg"]
        if m.get("type") == "session_event" and m.get("event") == "SESSION_OPEN" and opens is None:
            opens = r
        if r["ts"] < w0:
            if m.get("type") == "book_snapshot":
                last[m["symbol"]] = r
        elif r["ts"] <= w1:
            win.append(r)
pre = []
if last:                                   # a throwaway first record: the server starts the clock on it, so the bot has ~40 s to connect
    pre.append({**next(iter(last.values())), "ts": w0 - 45})
if opens:
    pre.append({**opens, "ts": w0 - 25})
for i, r in enumerate(last.values()):
    pre.append({**r, "ts": w0 - 15 + i * 0.01})
with open(out, "w") as f:
    for r in pre + win:
        f.write(json.dumps(r) + "\n")
print(f"{out}: {len(pre)} warm-up records + {len(win)} in window ({(w1 - w0) / 60:.0f} min)")
