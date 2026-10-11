# Group 8 — arena object model

Our team runs all three roles. Each role is one small subclass of an `arena`
base class; the base class's hidden adapter handles connection, auth, parsing
and order management, and talks to the exchange with the message types below.

```mermaid
classDiagram
    direction LR

    %% ── SDK base classes (arena/) ─────────────────────────────
    class Trader {
        <<abstract>>
        +on_tick(market, portfolio) Signal|None*
        +on_fill(side, symbol, quantity, price)
        +on_event(event, message, data)
        +on_ipo(symbol, lo, hi, shares, data)
        +run()
    }
    class Broker {
        +spread(symbol, price, history) float|None
        +skew(symbol, inventory) float|None
        +toxic(trader_id) bool
        +on_fill(side, symbol, quantity, price)
        +run()
    }
    class Exchange {
        +taker_bps : float|None
        +rebate_bps : float|None
        +accept_order(order, portfolio) tuple
        +on_trade(symbol, price, quantity, buyer_id, seller_id)
        +run()
    }

    %% ── Our subclasses (team/) ────────────────────────────────
    class MyTrader {
        +on_tick() «overrides»
        +on_fill() «overrides»
        on_event «inherited»
        on_ipo «inherited»
        run «inherited»
    }
    class MyBroker {
        +spread() «overrides»
        +skew() «overrides»
        toxic «inherited»
        on_fill «inherited»
        run «inherited»
    }
    class MyExchange {
        taker_bps = 8 «sets»
        rebate_bps = 5 «sets»
        +accept_order() «overrides»
        on_trade «inherited»
        run «inherited»
    }
    Trader <|-- MyTrader
    Broker <|-- MyBroker
    Exchange <|-- MyExchange

    %% ── Engine plumbing (never edited) ────────────────────────
    class TraderBot { <<engine>> }
    class BrokerBot { <<engine>> }
    class ExchangeServer { <<engine>> }
    Trader ..> TraderBot : adapter wraps
    Broker ..> BrokerBot : adapter wraps
    Exchange ..> ExchangeServer : adapter wraps

    %% ── Messages (shared/messages.py, JSON over WebSocket) ────
    class Handshake {
        type = "handshake"
        team_id, role, level, token
    }
    class PlaceOrder {
        type = "place_order"
        team_id, symbol, side
        order_type, price, quantity
    }
    class CancelOrder {
        type = "cancel_order"
        team_id, order_id, symbol
    }
    class OrderAck {
        type = "order_ack"
        order_id, team_id, symbol
        side, price, quantity
    }
    class BookSnapshot {
        type = "book_snapshot"
        symbol, bids, asks
        mid_price, spread
    }

    TraderBot ..> Handshake : sends on connect
    BrokerBot ..> Handshake : sends on connect
    TraderBot ..> PlaceOrder : sends (from Signal)
    BrokerBot ..> PlaceOrder : sends quotes
    BrokerBot ..> CancelOrder : sends (requote)
    ExchangeServer ..> OrderAck : replies
    ExchangeServer ..> BookSnapshot : broadcasts each tick
    ExchangeServer ..> MyExchange : accept_order() before book
```

## Message flow (what happens at Level 1)

1. `MyTrader().run()` → adapter connects → sends **Handshake** (team id, role, token from `.env`).
2. Exchange authenticates and starts broadcasting **BookSnapshot** per symbol.
3. Each tick the adapter calls `MyTrader.on_tick(market, portfolio)`; the returned `Signal` becomes a **PlaceOrder**.
4. Exchange runs `MyExchange.accept_order()`, then the engine's checks, then replies **OrderAck**.
5. `Cancel`/requote traffic uses **CancelOrder** .

## Budget ownership ($1,000,000)

> Verify against `CAPITAL` in `team/config.py`

| Seat | Bot id | Capital |
|---|---|---|
| Exchange license | group_8_exchange | $300,000 |
| Broker desk | group_8_broker | $250,000 |
| Trader 1 | group_8_trader_1 | $225,000 |
| Trader 2 | group_8_trader_2 | $225,000 |

Venue schedule: taker 8 bps / rebate 5 bps → currently keeping 3 bps per matched trade.
