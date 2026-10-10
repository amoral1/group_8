# Group 8

Budget invested: $1,000,000

- 🏛 Exchange license — your venue is assigned port 8770

- 🏦 `group_8_broker` ($250,000):

      TEAM_ID=group_8_broker python -m team.broker

- 🤖 `group_8_trader_1` ($225,000):

      TEAM_ID=group_8_trader_1 python -m team.trader

- 🤖 `group_8_trader_2` ($225,000):

      TEAM_ID=group_8_trader_2 python -m team.trader

## Where to write code

- `trader.py` → `MyTrader.on_tick()` — your edge
- `broker.py` → `MyBroker.spread()/skew()` — quoting and inventory
- `exchange.py` → `MyExchange` — your fee schedule and policy
- `config.py` → your tunables

Each class derives an `arena` base that handles all plumbing —
see `from arena import Trader, Broker, Exchange`.
