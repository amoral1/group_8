#!/usr/bin/env python
"""One integrated offline run of the finale bot + the risk-adjusted table. Writes artifacts/:

    finale_session.csv      the simulator's trade log (SimSession.to_csv)
    finale_summary.txt      SimSession.print_summary()
    finale_pnl.txt / .png   the P&L curve (SimSession.plot_pnl() text chart, and a PNG)
    RISK_TABLE.md           the table: simulator run next to the live Dec 6 session

    PYTHONPATH=engine:. python scripts/risk_report.py

Two columns because they answer different questions. The simulator has no desk tells, headlines, calendar events or halts,
so the finale bot (whose edges are exactly those) correctly sends nothing in it: that column proves the bot runs end to end,
never crashes and never loses money on its own. The live column is the same bot on the real Dec 6 session: net-worth path
from the Tick lines of logs/live_week9.log, fees from the tape-derived artifacts/live_week9_fill_summary.json.

Metric definitions (exchange.scoring.score_equity does the scoring): return = last/first - 1 of net worth; vol = population std
of per-snapshot returns; Sharpe-like = mean return / vol per snapshot (NOT annualised); max drawdown = worst peak-to-trough;
turnover = traded notional / starting net worth.
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "engine"), str(ROOT)]

from arena import as_signal_fn                      # noqa: E402
from exchange.scoring import score_equity           # noqa: E402
from sim.session import SimSession                  # noqa: E402
from team.trader import MyTrader                    # noqa: E402

ART = ROOT / "artifacts"


def stats(eq: list[float]) -> dict:
    s = score_equity(eq)
    r = [b / a - 1 for a, b in zip(eq, eq[1:]) if a]
    vol = statistics.pstdev(r) if len(r) > 1 else 0.0
    mean = sum(r) / len(r) if r else 0.0
    return {"snapshots": len(eq), "return": eq[-1] / eq[0] - 1, "vol": vol, "sharpe": mean / vol if vol else 0.0,
            "max_dd": s["max_drawdown"], "score": s["risk_adjusted"]}


def simulator_run() -> tuple[dict, dict]:
    ART.mkdir(exist_ok=True)
    bot = MyTrader()
    result = SimSession().run(n_ticks=2000, seed=7, verbose=False,
                              strategies=[("my_finale_bot", as_signal_fn(bot))], symbols=["AAPL", "NVDA", "TSLA"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result.print_summary()
        result.plot_pnl()
    (ART / "finale_summary.txt").write_text(buf.getvalue())
    result.to_csv(str(ART / "finale_session.csv"))
    tr = result.traders[0]
    curve = [float(v) for v in tr.pnl_curve]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(curve)
        ax.set_title("my_finale_bot net worth, SimSession seed 7, 2000 ticks")
        ax.set_xlabel("tick")
        fig.tight_layout()
        fig.savefig(ART / "finale_pnl.png", dpi=110)
    except Exception as exc:                          # noqa: BLE001  the table must not depend on a plotting backend
        print("png skipped:", exc)
    notional = sum(t.price * t.quantity for t in tr.fills)
    fees = sum(t.fee / 2 for t in tr.fills)           # the simulator charges each side half of a trade's fee
    extra = {"fills": len(tr.fills), "turnover": notional / curve[0] if curve else 0.0, "taker_fees": fees, "maker_rebate": 0.0,
             "guard_tripped": bot.guard.tripped, "tick_errors": bot.tick_errors}
    return stats(curve), extra


def live_run() -> tuple[dict, dict]:
    nw = []
    for line in open(ROOT / "logs" / "live_week9.log"):
        m = re.match(r"Tick \d+\s+rank=\S+\s+net_worth=\$([\d,\.]+)", line)
        if m:
            nw.append(float(m.group(1).replace(",", "")))
    fs = json.load(open(ART / "live_week9_fill_summary.json"))
    extra = {"fills": fs["fills"], "turnover": fs["notional"] / nw[0], "taker_fees": fs["taker_fees"], "maker_rebate": fs["maker_rebate_earned"]}
    return stats(nw), extra


def main() -> None:
    (a, ea), (b, eb) = simulator_run(), live_run()

    def row(label, f):
        return f"| {label} | {f(a, ea)} | {f(b, eb)} |"

    pct = lambda x: f"{x * 100:.2f}%"
    lines = [
        "| metric | Simulator (SimSession, seed 7, 2000 ticks, AAPL/NVDA/TSLA) | Live Dec 6 finale (logs/live_week9.log) |",
        "|---|---|---|",
        row("snapshots", lambda s, e: f"{s['snapshots']:,}"),
        row("total return", lambda s, e: pct(s["return"])),
        row("volatility of returns (per snapshot)", lambda s, e: f"{s['vol'] * 100:.4f}%"),
        row("Sharpe-like (mean / vol, per snapshot)", lambda s, e: f"{s['sharpe']:.3f}"),
        row("max drawdown", lambda s, e: pct(s["max_dd"])),
        row("season score (score_equity risk_adjusted)", lambda s, e: f"{s['score']:.3f}"),
        row("turnover (traded notional / starting net worth)", lambda s, e: f"{e['turnover']:.3f}x"),
        row("fills", lambda s, e: f"{e['fills']}"),
        row("taker fees paid", lambda s, e: f"${e['taker_fees']:,.2f}"),
        row("maker rebate earned (negative = makers paid)", lambda s, e: f"{'-' if e['maker_rebate'] < 0 else ''}${abs(e['maker_rebate']):,.2f}"),
    ]
    (ART / "RISK_TABLE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsim guard tripped: {ea['guard_tripped']}, tick errors: {ea['tick_errors']}")


if __name__ == "__main__":
    main()
