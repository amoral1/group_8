"""
group_8 trader — Level 1: connect and place one deliberate order.

Run:  TEAM_ID=group_8_trader_1 python -m team.trader
"""

from __future__ import annotations

import logging

from arena import Signal, Trader


class MyTrader(Trader):
    def __init__(self) -> None:
        self._sent = False

    def on_tick(self, market, portfolio) -> "Signal | None":
        # Level 1: one deliberate order. Nothing clever yet.
        if self._sent:
            return None
        symbols = market.symbols()
        if not symbols:
            return None
        sym = symbols[0]
        ask = market.best_ask(sym)
        if ask is None or not portfolio.can_buy(sym, 1, ask):
            return None
        self._sent = True
        return Signal(symbol=sym, side="buy", quantity=1, price=ask)

    def on_fill(self, side, symbol, quantity, price):
        print(f"FILLED {side} {quantity} {symbol} @ {price}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("trader.trader").setLevel(logging.DEBUG)
    MyTrader().run()