"""Run profile_on_tick.py for each configuration REPEATS times (fresh process each) and print the before/after table (median of repeats).

    PYTHONPATH=<repo>/engine:<repo>:. python scripts/profile_table.py
"""
import json
import os
import statistics as st
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPEATS = 3
CONFIGS = [("A  original: loop learner + sklearn predict_proba", ["--learner", "ref", "--ml", "sklearn"]),
           ("B  + vectorised link learner",                      ["--learner", "fast", "--ml", "sklearn"]),
           ("C  + numpy-exported logistic (final)",               ["--learner", "fast", "--ml", "numpy"]),
           ("D  C with the structured log writing to disk",       ["--learner", "fast", "--ml", "numpy", "--log", "@tmp"])]

rows = []
for name, args in CONFIGS:
    runs = []
    for _ in range(REPEATS):
        with tempfile.TemporaryDirectory() as d:
            a = [x if x != "@tmp" else os.path.join(d, "s.jsonl") for x in args]
            out = os.path.join(d, "r.json")
            subprocess.run([sys.executable, os.path.join(HERE, "profile_on_tick.py"), *a, "--json", out], check=True, capture_output=True)
            runs.append(json.load(open(out)))
    rows.append((name, {k: st.median(r[k] for r in runs) for k in ("mean_us", "p50_us", "p95_us", "p99_us", "max_us")}, runs[0]["orders"]))
base = rows[0][1]["mean_us"]
print("| configuration | mean us | p50 | p95 | p99 | max | speed-up (mean) | orders |")
print("|---|---|---|---|---|---|---|---|")
for name, m, o in rows:
    print(f"| {name} | {m['mean_us']:.0f} | {m['p50_us']:.0f} | {m['p95_us']:.0f} | {m['p99_us']:.0f} | {m['max_us']:.0f} | {base / m['mean_us']:.1f}x | {o} |")
