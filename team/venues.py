"""Multi-venue plumbing for Week 8: one strategy object, one connection per venue, fee-aware routing.

The SDK's trader connects to ONE venue. Here every URL in EXCHANGE_URLS (house venue FIRST) gets its own
VenueBot, all sharing one MyTrader. Only the primary venue's tick drives the strategy; when the strategy
picks another venue for an order, the signal is parked and that venue's own tick sends it (<= 0.5 s later).
If a venue cannot be reached, its VenueBot just keeps retrying; the others keep trading.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import websockets

import trader.config as config
from arena.trader import _AdaptedTraderBot
from shared.exchange_url import connect_line_once
from shared.messages import Handshake
from trader.trader import MarketData, Portfolio, Strategy

log = logging.getLogger("team.venues")

DEFAULT_TAKER = 0.0015      # until a venue's FEE_SCHEDULE says otherwise (fractions of notional)
DEFAULT_REBATE = 0.0010
TIE = 1e-4                  # effective prices within 1 bp are a tie: send the order to the venue we use less


@dataclass
class Venue:
    name: str
    url: str
    market: MarketData | None = None
    portfolio: Portfolio | None = None
    taker: float = DEFAULT_TAKER
    rebate: float = DEFAULT_REBATE
    orders: int = 0
    connected: bool = False
    probed: bool = False


def _touch(v: Venue, symbol: str):
    m = v.market
    if m is None or not v.connected:
        return None, None
    try:
        return m.best_bid(symbol), m.best_ask(symbol)
    except Exception:
        return None, None


def nbbo(venues: dict[str, Venue], symbol: str):
    """National best bid/offer across connected venues: (bid, bid_venue, ask, ask_venue)."""
    bb = ba = None
    bv = av = None
    for v in venues.values():
        b, a = _touch(v, symbol)
        if b and (bb is None or b > bb):
            bb, bv = b, v.name
        if a and (ba is None or a < ba):
            ba, av = a, v.name
    return bb, bv, ba, av


def best_route(venues: dict[str, Venue], symbol: str, side: str) -> str | None:
    """Venue where a marketable order costs least AFTER the taker fee.
    buy: lowest ask x (1 + taker); sell: highest bid x (1 - taker). Within 1 bp: the venue used less."""
    cands = []
    for v in venues.values():
        b, a = _touch(v, symbol)
        px = a if side == "buy" else b
        if not px:
            continue
        eff = px * (1 + v.taker) if side == "buy" else -px * (1 - v.taker)   # smaller is better
        cands.append((eff, v.orders, v.name))
    if not cands:
        return None
    cands.sort()
    best = cands[0]
    ties = [c for c in cands if abs(c[0] - best[0]) <= TIE * abs(best[0])]
    return min(ties, key=lambda c: c[1])[2]


class Hub:
    def __init__(self, owner, urls: list[str]) -> None:
        self.owner = owner
        self.venues = {f"V{i + 1}": Venue(f"V{i + 1}", u) for i, u in enumerate(urls)}
        self.primary = "V1"
        self.queue: dict[str, object] = {}

    def set_fee(self, name: str, data: dict) -> None:
        v = self.venues[name]
        try:
            v.taker, v.rebate = float(data["taker"]), float(data.get("rebate", v.rebate))
        except (KeyError, TypeError, ValueError):
            return
        log.info("FEES %s taker=%.1fbps rebate=%.1fbps", name, v.taker * 1e4, v.rebate * 1e4)

    def tick(self, name: str, market, portfolio):
        v = self.venues[name]
        v.market, v.portfolio = market, portfolio
        if name != self.primary:
            return self.queue.pop(name, None)
        sig = self.owner.on_tick(market, portfolio)
        dest = self.owner.take_venue() or self.primary
        if sig is None:
            return None
        if dest == self.primary:
            return sig
        self.queue[dest] = sig
        return None

    def count(self, name: str) -> None:
        self.venues[name].orders += 1


class _HubStrategy(Strategy):
    def __init__(self, hub: Hub, name: str) -> None:
        self._hub, self._name = hub, name

    def generate_signal(self, market, portfolio):
        return self._hub.tick(self._name, market, portfolio)


class _VenueOwner:
    """The owner as one venue's bot sees it: events and public prints arrive tagged with the venue that sent them
    (the finale's headlines differ from venue to venue, and the desk's tells belong to the venue they were printed on)."""

    def __init__(self, owner, name: str) -> None:
        self._o, self._n = owner, name

    def on_event(self, event: str, message: str, data: dict) -> None:
        self._o.on_event_venue(self._n, event, message, data)

    def __getattr__(self, item):
        return getattr(self._o, item)


class VenueBot(_AdaptedTraderBot):
    def __init__(self, owner, hub: Hub, name: str) -> None:
        super().__init__(owner)
        self._owner = _VenueOwner(owner, name)
        self.hub, self.name = hub, name
        self.url = hub.venues[name].url
        self.strategy = _HubStrategy(hub, name)

    async def connect(self) -> None:
        line = connect_line_once(self.url)
        if line:
            log.info("%s", line)
        self._ws = await websockets.connect(self.url)
        await self._ws.send(Handshake(team_id=config.TEAM_ID, role="trader", level=1,
                                      token=config.ARENA_TOKEN).model_dump_json())
        log.info("Connected to %s as %s (trader) [venue %s]", self.url, config.TEAM_ID, self.name)
        self.hub.venues[self.name].connected = True

    async def listen(self) -> None:
        try:
            await super().listen()
        finally:
            self.hub.venues[self.name].connected = False
            log.warning("venue %s disconnected", self.name)

    async def _on_session_event(self, msg) -> None:
        if msg.event == "FEE_SCHEDULE":
            self.hub.set_fee(self.name, msg.data or {})
            if self.name != self.hub.primary:
                return        # the strategy's fee-aware plans must see the HOUSE fee only, not the last venue to speak
        await super()._on_session_event(msg)

    def _on_trade(self, msg) -> None:
        super()._on_trade(msg)
        self._owner.on_public_trade(self.name, msg)

    async def _place_order(self, signal) -> None:
        self.hub.count(self.name)
        log.info("SEND venue=%s %s %d %s @ %.2f", self.name, signal.side, signal.quantity,
                 signal.symbol, signal.price)
        await super()._place_order(signal)

    async def flatten_all_positions(self) -> None:
        log.info("Session closed on %s: NOT flattening (the venue would reject each order)", self.name)


async def run_venues(owner, urls: list[str]) -> None:
    hub = Hub(owner, urls)
    owner.hub = hub
    await asyncio.gather(*(VenueBot(owner, hub, n).run() for n in hub.venues))
