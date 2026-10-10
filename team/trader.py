"""
Group 8 — trader bot.

Implement on_tick(): decide a trade (or None) each tick. Everything else —
connection, auth, portfolio tracking — is handled by the base class.

Run one seat:
    TEAM_ID=group_8_trader_1 python -m team.trader
"""

from __future__ import annotations

from arena import Signal, Trader

import logging

class MyTrader(Trader):
    def __init__(self) -> None:
        self._sent = False

    def on_tick(self, market, portfolio):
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

    """Your alpha lives here."""

    def on_tick(self, market, portfolio):
        # TODO: implement your strategy.
        #
        # You can read:
        #   market.symbols()           tradeable symbols
        #   market.mid_price(sym)      current mid price
        #   market.prices(sym)         recent mids, oldest first
        #   market.best_bid/best_ask   the touch
        #   portfolio.cash             your cash
        #   portfolio.positions        symbol → shares held
        #
        # Return a Signal(symbol=..., side="buy"/"sell", quantity=..., price=...)
        # to trade, or None to sit out this tick.

    # Optional extra hooks:
    #   def on_fill(self, side, symbol, quantity, price): ...
    #   def on_event(self, event, message, data): ...   # shocks, calendar
    #   def on_ipo(self, symbol, lo, hi, shares, data): ...
    #       # An IPO book opened — return qty (bids top of range) or
    #       # (qty, max_price) as your indication, None to pass.


if __name__ == "__main__":
        logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("trader.trader").setLevel(logging.DEBUG)   # shows "Ack: buy 1 AAPL @ ..."
    MyTrader().run()
