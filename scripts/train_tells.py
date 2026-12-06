#!/usr/bin/env python
"""Learn what the house desk's small prints (its "tells") announce, from the week-9 history, and write the artifact.

    python scripts/train_tells.py week09_history            # needs duckdb, pandas, scikit-learn

What a tell is: a SMALL desk print (quantity <= 8) with no other desk print in that symbol in the previous 4 ticks.
The label: the direction of the first LARGE desk print (quantity >= 15) in that symbol within 8 ticks, relative to the
tell's own side (+1 = the desk then trades the same way, -1 = the opposite way). No large print = "nothing followed".
(The history tick is the venue tick; the bot runs on seconds, see team/tells.py.)

Honest evaluation: fit on sessions 0-149, score on sessions 150-199 that the model never saw, and compare
  * the lookup rule the artifact stores (tell quantity -> direction),
  * logistic regression on the raw quantity (a linear model cannot represent "3 and 6 follow, 4 and 5 reverse"),
  * logistic regression on one-hot quantity,
  * a random forest and gradient boosting on quantity + side + symbol + time of session + book (spread, imbalance, mark vs vwap),
  * the two baselines the starter warns about (follow the tell's side; ignore the tell).
Writes models/tells_v1.json (the table, the held-out numbers, a hash of the training rows) and evidence/tells_eval.md.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
TELL_MAX_QTY, BIG_MIN_QTY, ISOLATION, HORIZON = 8, 15, 4, 8
TRAIN_SESSIONS = 150            # sessions 0..149 fit, 150..199 test; chosen before looking at any result


def desk_prints(root: str) -> pd.DataFrame:
    import duckdb
    con = duckdb.connect()
    con.execute(f"create view trades as select * from read_parquet('{root}/trades/*.parquet')")
    return con.execute("""select session, tick, symbol, quantity q,
           case when buyer_id='house_desk' then 1 else -1 end side
           from trades where buyer_id='house_desk' or seller_id='house_desk'
           order by session, symbol, tick""").df()


def build_tells(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, sym), g in d.groupby(["session", "symbol"]):
        t, q, sd = g.tick.to_numpy(), g.q.to_numpy(), g.side.to_numpy()
        big = np.flatnonzero(q >= BIG_MIN_QTY)
        for i in np.flatnonzero(q <= TELL_MAX_QTY):
            if ((t < t[i]) & (t >= t[i] - ISOLATION)).any():
                continue                                   # part of a run, not a lone tell
            nxt = big[(t[big] > t[i]) & (t[big] <= t[i] + HORIZON)]
            lab = 0 if len(nxt) == 0 else int(sd[nxt[0]] * sd[i])
            rows.append((int(s), sym, int(t[i]), int(q[i]), int(sd[i]), lab))
    return pd.DataFrame(rows, columns=["session", "symbol", "tick", "q", "side", "lab"])


def add_book(T: pd.DataFrame, root: str) -> pd.DataFrame:
    import duckdb
    con = duckdb.connect()
    con.execute(f"create view books as select * from read_parquet('{root}/books/*/*.parquet', hive_partitioning=1)")
    B = con.execute("select cast(session as int) session, tick, symbol, mark, bid1, ask1, bid_qty1, ask_qty1, volume, vwap from books").df()
    M = T.merge(B, on=["session", "tick", "symbol"], how="left")
    M["spread"] = (M.ask1 - M.bid1) / M.mark * 1e4
    M["obi"] = (M.bid_qty1 - M.ask_qty1) / (M.bid_qty1 + M.ask_qty1)
    M["dev"] = (M.mark - M.vwap) / M.mark * 1e4
    return M


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "week09_history"
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    T = build_tells(desk_prints(root))
    M = add_book(T, root)
    print(f"{len(T):,} tells in {T.session.nunique()} sessions ({time.time() - t0:.0f} s)")
    tr, te = M[M.session < TRAIN_SESSIONS], M[M.session >= TRAIN_SESSIONS]

    # ── the table the bot uses: per tell size, how often the desk then trades WITH the tell, among tells followed by a big order
    table = {}
    for q in range(1, TELL_MAX_QTY + 1):
        a, b = tr[(tr.q == q) & (tr.lab != 0)], te[(te.q == q) & (te.lab != 0)]
        p_tr = float((a.lab == 1).mean())
        table[str(q)] = {"n_train": int(len(a)), "p_follow_train": round(p_tr, 4),
                         "n_test": int(len(b)), "p_follow_test": round(float((b.lab == 1).mean()), 4) if len(b) else None,
                         "big_order_rate": round(float((tr[tr.q == q].lab != 0).mean()), 4),
                         "direction": 0 if abs(p_tr - 0.5) < 0.15 else (1 if p_tr > 0.5 else -1)}
    for q, r in table.items():
        print(f"  q={q}: follow {r['p_follow_train']:.3f} (train, n={r['n_train']})  {r['p_follow_test']} (test, n={r['n_test']})  -> direction {r['direction']:+d}")

    # ── held-out accuracy on tells where a big order did follow (the only ones with a direction to be right about)
    S_tr, S_te = tr[tr.lab != 0].copy(), te[te.lab != 0].copy()
    y_tr, y_te = (S_tr.lab == 1).astype(int), (S_te.lab == 1).astype(int)
    informative = {int(q) for q, r in table.items() if r["direction"] != 0}
    res = {}
    lookup = S_te.q.map(lambda q: 1 if table[str(q)]["direction"] > 0 else 0 if table[str(q)]["direction"] < 0 else -1)
    mask = lookup >= 0
    res["lookup rule (informative sizes only)"] = (float((lookup[mask] == y_te[mask]).mean()), int(mask.sum()))
    res["follow the tell's side"] = (float((y_te == 1).mean()), len(y_te))
    res["fade the tell's side"] = (float((y_te == 0).mean()), len(y_te))
    feats_raw = ["q"]
    feats_all = ["q", "side", "tick", "spread", "obi", "dev", "volume"]
    S_tr["sym"], S_te["sym"] = S_tr.symbol.astype("category").cat.codes, S_te.symbol.astype("category").cat.codes
    feats_all.append("sym")
    onehot = lambda df: pd.get_dummies(df.q.astype(int), prefix="q").reindex(columns=[f"q_{i}" for i in range(1, 9)], fill_value=0)
    models = [("logistic, raw quantity", LogisticRegression(max_iter=1000), feats_raw, False),
              ("logistic, one-hot quantity", LogisticRegression(max_iter=1000), None, True),
              ("random forest, quantity+side+book+time", RandomForestClassifier(300, min_samples_leaf=20, n_jobs=-1, random_state=0), feats_all, False),
              ("gradient boosting, same features", HistGradientBoostingClassifier(max_iter=200, random_state=0), feats_all, False)]
    for name, m, f, oh in models:
        Xtr = onehot(S_tr) if oh else S_tr[f].fillna(0)
        Xte = onehot(S_te) if oh else S_te[f].fillna(0)
        m.fit(Xtr, y_tr)
        pred = m.predict(Xte)
        res[name + " (all sizes)"] = (float((pred == y_te).mean()), len(y_te))
        res[name + " (informative sizes 3-6 only)"] = (float((pred[mask.to_numpy()] == y_te[mask].to_numpy()).mean()), int(mask.sum()))
    for k, (a, n) in res.items():
        print(f"  held-out accuracy {a:.3f}  (n={n:,})  {k}")

    # ── how often does a big order follow at all, and can anything predict it? (it decides how many tells we can use)
    base_rate = float((te.q.isin(informative) & (te.lab != 0)).mean() / max(te.q.isin(informative).mean(), 1e-9))
    meta = {"name": "tells", "version": "1.0.0", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tell_max_qty": TELL_MAX_QTY, "big_min_qty": BIG_MIN_QTY, "isolation_ticks": ISOLATION, "horizon_ticks": HORIZON,
            "train_sessions": f"0-{TRAIN_SESSIONS - 1}", "test_sessions": f"{TRAIN_SESSIONS}-{int(M.session.max())}",
            "table": table,
            "heldout_accuracy": {k: {"acc": round(a, 4), "n": n} for k, (a, n) in res.items()},
            "big_order_follows_rate_informative": round(base_rate, 4),
            "rows_sha256": hashlib.sha256(pd.util.hash_pandas_object(T, index=False).values.tobytes()).hexdigest()}
    out = ROOT / "models" / "tells_v1.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(meta, indent=1))
    ev = ROOT / "evidence"
    ev.mkdir(exist_ok=True)
    lines = ["# Desk tells: what the small prints announce (week-9 history)", "",
             f"{len(T):,} tells, {T.session.nunique()} sessions. Fit on sessions 0-{TRAIN_SESSIONS - 1}, scored on the {int(M.session.max()) + 1 - TRAIN_SESSIONS} sessions after.", "",
             "| tell size | big order within 8 ticks | desk then trades WITH the tell (train) | same on held-out sessions | direction used |", "|---|---|---|---|---|"]
    for q, r in table.items():
        lines.append(f"| {q} | {r['big_order_rate']:.0%} | {r['p_follow_train']:.1%} (n={r['n_train']}) | {r['p_follow_test']:.1%} (n={r['n_test']}) | {r['direction']:+d} |")
    lines += ["", "| model (held-out sessions, tells followed by a big order) | accuracy |", "|---|---|"]
    lines += [f"| {k} | {a:.1%} (n={n:,}) |" for k, (a, n) in res.items()]
    ev_path = ev / "tells_eval.md"
    ev_path.write_text("\n".join(lines) + "\n")
    print("wrote", out, "and", ev_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
