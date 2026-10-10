"""
Group 8 — trader bot.

Implement on_tick(): decide a trade (or None) each tick. Everything else —
connection, auth, portfolio tracking — is handled by the base class.

Run one seat:
    TEAM_ID=group_8_trader_1 python -m team.trader
"""

from __future__ import annotations

from arena import Signal, Trader


class MyTrader(Trader):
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
        def on_tick(self, market, portfolio):
        for sym in market.symbols():
            hist = market.prices(sym)
            if len(hist) < 20:
                continue
            avg = sum(hist[-20:]) / 20
            mid = market.mid_price(sym)
            ask = market.best_ask(sym)
            if ask and mid < avg * 0.99 and portfolio.can_buy(sym, 5, ask):
                return Signal(symbol=sym, side="buy", quantity=5, price=ask)
            bid = market.best_bid(sym)
            if bid and mid > avg * 1.01 and portfolio.can_sell(sym, 5):
                return Signal(symbol=sym, side="sell", quantity=5, price=bid)
        return None

    # Optional extra hooks:
    #   def on_fill(self, side, symbol, quantity, price): ...
    #   def on_event(self, event, message, data): ...   # shocks, calendar
    #   def on_ipo(self, symbol, lo, hi, shares, data): ...
    #       # An IPO book opened — return qty (bids top of range) or
    #       # (qty, max_price) as your indication, None to pass.


if __name__ == "__main__":
    MyTrader().run()
