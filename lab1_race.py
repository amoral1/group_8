"""
lab1_race.py — Strategy pattern lab: two Trader subclasses, one interface (on_tick),
raced offline on the same simulated exchange. No network.

    python lab1_race.py [band] [SYM1,SYM2]      (e.g. python lab1_race.py 0.001)
"""

import pathlib
import sys

# make `sim`, `arena`, ... importable whether run as `python lab1_race.py` or with PYTHONPATH set
_root = pathlib.Path(__file__).resolve().parent
for _p in (_root, _root / "engine"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sim.session import SimSession
from arena import Signal, Trader, as_signal_fn


class Momentum(Trader):
    """Buy strength: last price above its N-tick average."""

    def __init__(self, lookback=20, qty=5):
        self.lookback, self.qty = lookback, qty

    def on_tick(self, market, portfolio):
        for sym in market.symbols():
            hist = market.prices(sym)
            if len(hist) < self.lookback:
                continue
            avg = sum(hist[-self.lookback:]) / self.lookback
            ask, bid = market.best_ask(sym), market.best_bid(sym)
            if ask and hist[-1] > avg * 1.001 and portfolio.can_buy(sym, self.qty, ask):
                return Signal(symbol=sym, side="buy", quantity=self.qty, price=ask)
            if bid and hist[-1] < avg * 0.999 and portfolio.can_sell(sym, self.qty):
                return Signal(symbol=sym, side="sell", quantity=self.qty, price=bid)
        return None


class MeanReversion(Trader):
    """Buy weakness: last price below its N-tick average (sell the rebound)."""

    def __init__(self, lookback=20, qty=5, band=0.003):
        self.lookback, self.qty, self.band = lookback, qty, band

    def on_tick(self, market, portfolio):
        for sym in market.symbols():
            hist = market.prices(sym)
            if len(hist) < self.lookback:
                continue
            avg = sum(hist[-self.lookback:]) / self.lookback
            ask, bid = market.best_ask(sym), market.best_bid(sym)
            if ask and hist[-1] < avg * (1 - self.band) and portfolio.can_buy(sym, self.qty, ask):
                return Signal(symbol=sym, side="buy", quantity=self.qty, price=ask)
            if bid and hist[-1] > avg * (1 + self.band) and portfolio.can_sell(sym, self.qty):
                return Signal(symbol=sym, side="sell", quantity=self.qty, price=bid)
        return None


if __name__ == "__main__":
    band = float(sys.argv[1]) if len(sys.argv) > 1 else 0.003
    symbols = sys.argv[2].split(",") if len(sys.argv) > 2 else ["AAPL", "TSLA"]
    SimSession().run(
        strategies=[("momentum", as_signal_fn(Momentum())),
                    ("reversion", as_signal_fn(MeanReversion(band=band)))],
        symbols=symbols, n_ticks=400, seed=7, verbose=False,
    ).print_summary()
