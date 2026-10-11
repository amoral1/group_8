# Group 8 — Capital Allocation

Team: **group_8** · Budget: **$1,000,000** (fully allocated, nothing unspent)

| Seat | Bot id | Capital | Share |
|---|---|---|---|
| Exchange license | `group_8_exchange` | $300,000 | 30% |
| Broker desk | `group_8_broker` | $250,000 | 25% |
| Trader 1 | `group_8_trader_1` | $225,000 | 22.5% |
| Trader 2 | `group_8_trader_2` | $225,000 | 22.5% |
| **Total** | | **$1,000,000** | **100%** |

*(Check against `CAPITAL` in `team/config.py` and the dashboard's MY BOOK before submitting.)*

## Justification

**Exchange — $300,000 (fixed price).** The license has a fixed cost, so the only
decision was the fee schedule: **taker 8 bps / maker rebate 5 bps**, netting
**3 bps per matched trade**. We priced below the class default (15/10) and well
below the 30 bps venue we currently see on the shared feed, to attract takers,
while keeping a margin above the 2 bps floor. A venue earns only from volume, so
this seat is a bet on flow rather than on a strategy; the rest of the budget is
arranged to feed it.

**Broker — $250,000.** The largest non-exchange seat, because a market maker's
capital is its quoting capacity and its buffer against inventory swings. It
supplies resting liquidity on our own venue, so the exchange has depth from day
one and our traders have something to trade against. Inventory risk is managed
in `MyBroker.skew()` (quotes shift down when long, up when short), which keeps
the desk solvent. We staffed one desk: a second would double the inventory-management
workload for the same venue.

**Traders — $225,000 each.** Two equal seats because we have not yet established
which strategy is better and equal sizing keeps the comparison fair and limits
the damage if one fails. Level 1 uses one deliberate order; later weeks add
shock-aware logic. Splitting rather than concentrating also means
a bad strategy on one seat cannot sink the team.

## What we considered and rejected

- **No exchange, all trader/broker seats:** higher strategy capital but no
  fee income and no control over venue pricing. Not available to us after registration.
- **Two broker desks:** more liquidity, but double the inventory-risk surface
  for one venue.
- **One large trader:** concentrates risk in one untested strategy.

## Risks

- Venue revenue is zero without flow. Our bots currently route to the shared
  venue, not `group_8_exchange` (port 8770); routing some flow to our own venue
  is a follow-up.
- Fee schedule can be retuned live (MY VENUE) if rivals undercut us.
