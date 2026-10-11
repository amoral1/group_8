# Design note — why `Trader` is an ABC with one abstract method

![UML](arena_uml.png)  ·  [PDF](arena_uml.pdf)

This is the converged design for the SDK in this repo: `arena.Trader` is the policy surface that student code implements, while the engine-owned adapters (`_AdapterStrategy`, `_AdaptedTraderBot`) handle connection, auth, reconnects, and order plumbing.

`arena.Trader` is an abstract base class whose only `@abstractmethod` is `on_tick(market, portfolio)`. That one choice gives the SDK a **template method**: the base class owns `run()` and the engine-facing wiring, while the subclass contributes the single step that changes from bot to bot. The result is that the contract is checked at construction time (`MyTrader()` raises `TypeError` if `on_tick` is missing) instead of failing mid-session in production. A class also keeps state naturally — a bot's `_sent` flag or a course bot's per-symbol plans live on `self` rather than in module globals or closures — and the optional hooks (`on_fill`, `on_event`, `on_ipo`) arrive as default no-ops, so the minimum bot is one method and the best bots can react to fills and shocks without any registration step.

The same object also runs offline: `arena.as_signal_fn(MyTrader())` adapts it to the simulator, so one strategy is tested and traded unchanged. The costs are greatt since we are coupled to the SDK's inheritance (a misspelled optional hook such as `on_fil` silently never runs because the base class's no-op satisfies the framework), a function would be less ceremony for a ten-line idea, `on_tick` is synchronous so any blocking call stalls the bot, and the framework decides the loop and the tick cadence.

The exact shape reflected in the repo:

- `arena/trader.py`: `Trader`, `_AdapterStrategy`, `_AdaptedTraderBot`
- `engine/trader/trader.py`: `TraderBot`, `Strategy`, `MarketData`, `Portfolio`
- `shared/messages.py`: `Signal`, `PlaceOrder`, `TradeExecution`

## Mermaid source (renders on GitHub)

```mermaid
classDiagram
    class Trader {
        <<abstract>>
        +on_tick(market, portfolio) Signal|None*
        +on_fill(side, symbol, quantity, price)
        +on_event(event, message, data)
        +on_ipo(symbol, lo, hi, shares, data)
        +run()
    }
    class Broker {
        +spread(symbol, price, history)
        +skew(symbol, inventory)
        +toxic(trader_id) bool
        +on_fill(side, symbol, qty, price)
        +run()
    }
    class Exchange {
        +taker_bps
        +rebate_bps
        +accept_order(order, portfolio)
        +on_trade(symbol, price, qty, buyer, seller)
        +run()
    }
    class MyTrader {
        -_sent bool
        +on_tick() implements
        +on_fill() overrides
    }
    class MyBroker { +spread() +skew() }
    class MyExchange { +accept_order() }
    class MarketData {
        +symbols()
        +mid_price(s)
        +best_bid(s)
        +best_ask(s)
        +spread(s)
        +prices(s)
    }
    class Portfolio {
        +cash
        +positions
        +can_buy(s, qty, px)
        +can_sell(s, qty)
    }
    class Signal {
        +symbol
        +side
        +quantity
        +price
        +confidence
    }
    class AdaptedTraderBot
    Trader <|-- MyTrader
    Broker <|-- MyBroker
    Exchange <|-- MyExchange
    MyTrader ..> MarketData : receives
    MyTrader ..> Portfolio : receives
    MyTrader ..> Signal : returns
    AdaptedTraderBot *-- MarketData
    AdaptedTraderBot *-- Portfolio
    AdaptedTraderBot o-- Trader : owner
```

Logged: 
03:40:37  INFO      Connecting to wss://feed.algoarena-st.duckdns.org (EXCHANGE_URL from .env — set EXCHANGE_HOST=localhost for local play)
03:40:38  INFO      Connected to wss://feed.algoarena-st.duckdns.org as group_8_trader_1 (trader)
Tick 923170  rank=#?  net_worth=$243,149.55  realized_pnl=+0.00
03:40:38  INFO      Session event: FEE_SCHEDULE — Venue fee schedule: taker 30.0 bps, maker rebate 5.0 bps
Session: FEE_SCHEDULE — Venue fee schedule: taker 30.0 bps, maker rebate 5.0 bps
03:40:38  INFO      EVENT  FEE_SCHEDULE — Venue fee schedule: taker 30.0 bps, maker rebate 5.0 bps
03:40:38  INFO      Session event: SESSION_OPEN — Session already open — you joined mid-session.
▶  Session open — trading begins
03:40:38  INFO      ORDER  buy 1 AAPL @ 296.36 (limit = best ask)
03:40:38  DEBUG     Placed: buy 1 AAPL @ 296.3600
03:40:38  DEBUG     Ack: buy 1 AAPL @ 296.3600
03:40:38  INFO      Fill: bought 1 AAPL @ 296.3600 (fee=0.4445)
03:40:38  INFO      FILL   buy 1 AAPL @ 296.36
03:40:38  DEBUG     Portfolio: net_worth=243131.91
Tick 923171  rank=#?  net_worth=$243,147.05  realized_pnl=+0.00
Tick 923173  rank=#?  net_worth=$243,148.37  realized_pnl=+0.00