"""
group_8 trader — Homework 1: Level 1 bot with an optional hook overridden to log.

One sane, size-limited, guarded order, then sit out. on_fill and on_event are
overridden to LOG what happened (the write-up's log excerpt comes from these).

Run:  TEAM_ID=group_8_trader_1 python -m team.trader_hw1
"""

from __future__ import annotations

import logging

from arena import Trader
from shared.messages import Signal

log = logging.getLogger("team")
MAX_QTY = 1          # size limit: a single share


class MyTrader(Trader):
    def __init__(self) -> None:
        self._sent = False

    def on_tick(self, market, portfolio) -> Signal | None:
        if self._sent:
            return None                                   # one order, then sit out
        symbols = market.symbols()
        if not symbols:
            return None
        sym = symbols[0]
        ask = market.best_ask(sym)
        if ask is None or not portfolio.can_buy(sym, MAX_QTY, ask):   # guard first
            return None
        self._sent = True
        log.info("ORDER  buy %d %s @ %.2f (limit = best ask)", MAX_QTY, sym, ask)
        return Signal(symbol=sym, side="buy", quantity=MAX_QTY, price=ask)

    def on_fill(self, side, symbol, quantity, price):
        log.info("FILL   %s %d %s @ %.2f", side, quantity, symbol, price)

    def on_event(self, event, message, data):
        log.info("EVENT  %s — %s", event, message)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("trader.trader").setLevel(logging.DEBUG)   # shows "Placed:" / "Ack:" lines
    MyTrader().run()
