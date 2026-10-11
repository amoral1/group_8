# docs/uml — where each box in `arena_uml_v2.png` lives

| Box in the diagram | File |
|---|---|
| `arena.Trader` (ABC), `_AdaptedTraderBot`, `_AdapterStrategy` | `arena/trader.py` |
| `arena.Broker` / `arena.Exchange` | `arena/broker.py` / `arena/exchange.py` |
| `team.MyTrader` (HW1 version) | `team/trader.py` (candidate: `team/trader_hw1.py`) |
| `team.MyBroker` / `team.MyExchange` | `team/broker.py` / `team/exchange.py` |
| `MarketData`, `Portfolio`, `Strategy`, `TraderBot` (owns the first three) | `engine/trader/trader.py` |
| `Signal` (pydantic model) | `engine/shared/messages.py` |
