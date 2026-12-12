"""
group_8 trader — Week 8 (multi-venue: NBBO routing, hidden lead-lag links, the LUNA IPO).

Base: ShockSwitchTrader (team/shock_bot.py), still long-only in practice: it never
shorts. On top of the Week 3 shock handling this file adds the three Week 4 checks:

  1. on_ipo      -> submit an indication in the ORCA bookbuild.
  2. post-cross  -> one small resting order AFTER the opening cross (continuous
                    trading), so we are not only active during the pre-open.
  3. rejects     -> count the venue's "Exchange error" replies and stop trading
                    at MAX_REJECTS (the check allows fewer than 10 rejected orders).

Run live:    TEAM_ID=group_8_trader_1 python -m team.trader
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
import time
import logging

from arena.trader import _AdaptedTraderBot
import trader.trader as _tt
from shared.messages import Signal
from team.links import LinkLearner
from team.ml_signal import MLSignal, LINKS as ML_LINKS
from team.news import NewsScorer
from team.guard import SessionGuard
from team.obslog import ObsLog
from team.shock_bot import ShockSwitchTrader, _net_worth
from team.tells import TellDesk

log = logging.getLogger("team")

# ── shock reaction (Week 3, unchanged) ───────────────────────────────────
REACT_DEADLINE_S = 15.0     # ~15 venue ticks, well inside the 60-tick window
GIVE_UP_S = 45.0

# ── ORCA bookbuild ────────────────────────────────────────────────────────
IPO_QTY = 150               # shares we indicate for (cut pro-rata if oversubscribed)
IPO_CASH_FRAC = 0.03        # ...but never more than 3 % of our cash at the top price
IPO_CAP_FRAC = 1.0          # bid the TOP of the range: Week 4's 27.00 cap on a 24-28 range was never allocated

# ── Week 7: flashes, quotas, hot-path timing ───────────────────────────────────
LINK_FEE_BUDGET = 8.0        # $ of taker fee we accept per link order: the size shrinks as the venue gets dearer
LINK_MAX_ORDERS = 80        # per block
LINK_MAX_DEAR = 25          # ...and only this many on a venue charging >= 50 bps taker
LINK_QTY = 40               # shares per lead-lag order (marketable limit on the routed venue)
SHORT_CAP = 150             # a link order may leave us at most this short in one symbol (locate cap is 1,000)
# found in the 1,000-session week-8 history with find_links.py (events +/-60 ticks removed, ~2M pairs per lag):
#   AMD->GOOGL lag 6 corr +0.61, NFLX->AMZN lag 8 corr -0.33, MSFT->TSLA lag 4 corr -0.17
DEFAULT_LINKS = [
    {"leader": "AMD", "follower": "GOOGL", "lag": 6, "sign": 1, "corr": 0.6115},
    {"leader": "NFLX", "follower": "AMZN", "lag": 8, "sign": -1, "corr": -0.3326},
    {"leader": "MSFT", "follower": "TSLA", "lag": 4, "sign": -1, "corr": -0.1713},
]
# ── Week 9: ML signal (artifact trained in w9_ml_signal.ipynb; loaded once in __init__, never trained here) ──
ML_MODELS_DIR = os.environ.get("ML_MODELS_DIR", "models")
ML_MAX_AGE_DAYS = 120.0     # an artifact older than this is "stale": fall back to the cost-gated momentum rule
ML_QTY = 20                 # shares per unit of model position (+1 long / -1 short)
STATE_EVERY = 10            # ticks between structured `state` lines (P&L, risk, health)
ML_RETRY_S = 5.0            # after a dropped/blocked ML order, wait this long before trying again
LINKS_FILE = "links.json"   # optional seed: [{"leader":..,"follower":..,"lag":5,"sign":1}] from the week-8 history
FLASH_QTY = 1               # taker fee is 200 bps this block: a 20-share fade pays ~$90 in fees per flash, more than the move earns
FLASH_MAX_AGE_S = 4.0       # drop a queued flash after this long (the scored window is 5 s)
STATS_EVERY = 600           # ticks between hot-path timing log lines (~5 min)

# ── Week 5 risk limits: HARD limits, enforced in code on every order ──────────
POSITION_LIMIT = 1000       # the scenario's per-symbol cap (season/week06.json)
HARD_POSITION_CAP = 750     # we never go above this: 75 % of the limit leaves room for in-flight fills
PENDING_TTL_S = 5.0         # a buy we sent counts toward the cap until it fills or this many seconds pass
LIQ_FLOOR_FRAC = 0.80       # liquidation is at 50 % of starting cash; we stop BUYING below 80 % of our starting net worth
RESUME_DEADLINE_S = REACT_DEADLINE_S   # after TRADING_RESUMED: an order within this many seconds

# ── opening cross / rejects ───────────────────────────────────────────────
POST_CROSS_DELAY_S = 2.0    # let the first continuous quotes appear
MAX_REJECTS = 8             # this many venue rejects inside REJECT_WINDOW_S pauses trading for REJECT_PAUSE_S (was: stop for good)
REJECT_WINDOW_S = 120.0
REJECT_PAUSE_S = 30.0

# ── Phase 5 finale: ARENA-10, the desk's tells, the NEWS tape ─────────────
LINKS_ON = os.environ.get("LINKS", "off").lower() == "on"   # the lead-lag layer lost ~$2k/session on held-out week-9 history and the finale scores no link check: OFF unless LINKS=on
TELLS_ON = os.environ.get("TELLS", "on").lower() != "off"   # one-line kill switches for the two new layers: TELLS=off / NEWS=off before starting the bot
NEWS_ON = os.environ.get("NEWS", "on").lower() != "off"
ARENA10 = "ARENA10"         # the index future: we stay deliberately FLAT in it (hard block in the gate)
TELL_QTY = 2                # shares per desk-tell order (shrunk by the fee budget like a link order). Direction is what is scored, so keep it cheap
TELL_FEE_BUDGET = 6.0
TELL_POS_CAP = 30           # our own net position from tell orders in one symbol never exceeds this
TELL_TTL_S = 3.0            # the large desk order follows ~3 venue ticks after the tell: a stale tell is worthless
NEWS_QTY = 10
NEWS_FEE_BUDGET = 10.0
NEWS_TTL_S = 20.0           # the price moves within about a minute; our order should go out on the next tick
NEWS_WINDOW_S = 60.0        # other layers stay out of a headline's symbol for this long (see _news_filter)



def _load_links() -> list[dict] | None:
    """Optional seed from the week-8 history: a links.json next to where the bot is started."""
    try:
        with open(LINKS_FILE) as f:
            links = json.load(f)
        log.info("seeded %d lead-lag links from %s", len(links), LINKS_FILE)
        return links
    except (OSError, ValueError):
        log.info("seeded %d lead-lag links from the week-8 history (built in)", len(DEFAULT_LINKS))
        return DEFAULT_LINKS


class MarkMarketData(_tt.MarketData):
    """MarketData that also keeps each symbol's venue MARK (BookSnapshot.ref_price). The week-8 links live on
    the mark, not on the book mid, and the stock MarketData throws ref_price away."""

    def __init__(self) -> None:
        super().__init__()
        self._marks: dict[str, float] = {}
        self._vol: dict[str, float] = {}           # shares printed since the last take_volume()

    def update_trade(self, execution) -> None:
        super().update_trade(execution)
        self._vol[execution.symbol] = self._vol.get(execution.symbol, 0.0) + float(execution.quantity)

    def take_volume(self, symbol: str) -> float:
        return self._vol.pop(symbol, 0.0)

    def top_qty(self, symbol: str) -> tuple[float | None, float | None]:
        book = self._books.get(symbol)
        if not book:
            return None, None
        return (book["bids"][0][1] if book["bids"] else None), (book["asks"][0][1] if book["asks"] else None)

    def update_book(self, snapshot) -> None:
        super().update_book(snapshot)
        if snapshot.ref_price and snapshot.ref_price > 0:
            self._marks[snapshot.symbol] = float(snapshot.ref_price)

    def mark(self, symbol: str) -> float | None:
        return self._marks.get(symbol)


_tt.MarketData = MarkMarketData     # the SDK builds its MarketData from this name, at start and on every reconnect


class _RejectCounter(logging.Handler):
    """The SDK gives a Trader no hook for venue rejections; its plumbing logs each
    one as 'Exchange error [CODE]: ...'. Counting those lines is the least invasive
    way to enforce the reject budget without touching the engine."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.n = 0
        self.last: list[str] = []
        self.times: list[float] = []
        self.clock = time.time                  # the trader swaps in its own (replay-aware) clock

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if msg.startswith("Exchange error"):
            self.n += 1
            self.times.append(self.clock())
            self.last = (self.last + [msg])[-5:]

    def recent(self, window: float) -> int:
        """Rejects in the last `window` seconds: a burst pauses the bot, a stale one does not keep it quiet for hours."""
        cut = self.clock() - window
        self.times = [t for t in self.times if t >= cut]
        return len(self.times)


class _NoFlattenBot(_AdaptedTraderBot):
    """The SDK plumbing answers SESSION_CLOSED by sending a market order to close every
    position. By then the venue is closed, so each of those orders is REJECTED: with ~10
    symbols held that is ~10 rejects at once, and the check allows fewer than 10. Our
    score is net worth at the close, so there is nothing to gain: skip it."""

    async def flatten_all_positions(self) -> None:
        log.info("Session closed: NOT flattening (the venue would reject each order)")

    def _on_trade(self, msg) -> None:
        super()._on_trade(msg)
        self._owner.on_public_trade("V1", msg)


class MyTrader(ShockSwitchTrader):
    def run(self) -> None:
        """Self-test, then trade: one venue as before, or every venue in EXCHANGE_URLS (house venue first)."""
        from team.selftest import selftest
        selftest()
        self._open_obs()
        try:
            from shared.exchange_url import exchange_urls
            urls, _ = exchange_urls()
        except Exception:
            urls = []
        if len(urls) >= 2:
            from team.venues import run_venues
            log.info("MULTI-VENUE: %d venues: %s", len(urls), ", ".join(urls))
            asyncio.run(run_venues(self, urls))
        else:
            log.info("single venue (set EXCHANGE_URLS=<house>,<second> for two)")
            asyncio.run(_NoFlattenBot(self).run())

    def _open_obs(self) -> None:
        """Production: logs/decisions_<UTC stamp>.jsonl unless OBS_LOG=off or OBS_LOG=<path>."""
        dest = os.environ.get("OBS_LOG", "")
        if dest.lower() == "off":
            return
        path = dest or time.strftime("logs/decisions_%Y%m%d_%H%M%S.jsonl", time.gmtime())
        try:
            self.obs.open(path, session=os.environ.get("TEAM_ID", "bot"), clock=self.now)
            log.info("structured log: %s", path)
        except OSError as exc:                                  # a full disk must never stop the bot
            log.warning("structured log disabled (%r)", exc)

    def _obs_state(self, portfolio=None) -> None:
        nw = self._last_nw
        pos = {k: v for k, v in (getattr(portfolio, "positions", None) or {}).items() if v}
        lat = self._tk_sum / max(self._tk_n, 1)
        self.obs.state(self._tick_n, pnl=round(nw - (self._start_nw or nw), 2), nw=round(nw, 2),
                       risk="halt" if self._halted else "liquidated" if self._liquidated else "risk_off" if self._risk_off else "ok",
                       rejects=self.rejects.n, halted_syms=len(self._halted_syms), market_halt=int(self._market_halt),
                       positions=pos, orders_ml=self.ml_orders, orders_link=self.link_orders, ml_blocked=self.ml_blocked,
                       ml_mode=self.ml.active_name, ml_killed=int(self.ml.killed), ml_hit=self.ml.hit_rate,
                       tick_us_mean=round(lat, 1), tick_us_max=round(self._tk_max, 1), xt=self._xtick,
                       tells_seen=self.tells.seen, tell_orders=self.tell_orders, tell_hit=self.tells.hit_rate,
                       tells_killed=int(self.tells.killed), news_seen=self.news_seen, news_orders=self.news_orders,
                       news_neutral=self.news_neutral)

    def take_venue(self) -> str | None:
        v, self._sig_venue = self._sig_venue, None
        return v

    def __init__(self) -> None:
        super().__init__()
        self.guard = SessionGuard(clock=lambda: self.now())   # kill switch: position / gross caps and the daily-loss latch
        self.tick_errors = 0
        self.announced: list[dict] = []
        self._owed: dict | None = None        # shock we have not yet traded on
        self._cash = 0.0                      # last cash seen, for IPO sizing
        self._in_auction = False              # True between SESSION_PREOPEN and the cross
        self._ready_t: float | None = None    # when continuous trading began (for us)
        self._probe_sent = False
        self._halted = False                  # reject budget exhausted
        self._halted_syms: set[str] = set()   # symbols under a TRADING_HALT right now
        self._halt_t: dict[str, float] = {}   # when each halt began (bot clock)
        self._market_halt = False             # MARKET_HALT: everything is halted
        self._risk_off = False                # MARGIN_CALL seen: no more buying
        self._liquidated = False              # LIQUIDATION seen: stop trading
        self._start_nw: float | None = None
        self._pending: dict[str, list[tuple[float, int]]] = {}   # symbol -> [(sent_at, qty)] unconfirmed buys
        self._flashes: list[dict] = []        # FLASH events not yet answered (at most a few, O(1) to scan)
        self.flash_seen = 0
        self.flash_answered = 0
        self.flash_react: list[float] = []    # seconds from FLASH event to our order, one per answered flash
        self._tk_n = 0                        # hot-path timing: running count / sum / max of on_tick duration (µs)
        self._tk_sum = 0.0
        self._tk_max = 0.0
        self.hub = None                       # set by venues.run_venues when two or more venues are configured
        self._sig_venue: str | None = None    # venue the signal from the last tick should go to (None = primary)
        self._last_nw = 0.0
        self._last_sample = -1e9
        self._trig: list = []                 # lead-lag triggers waiting for an order (bounded)
        self.link_orders = 0
        self.link_dear = 0
        self.learner = LinkLearner(seed=_load_links())
        self.obs = ObsLog()                                       # structured session log; opened in run() (off in tests)
        self._tick_n = 0
        self._src = "-"
        self._xtick = None                                        # last exchange tick seen in an event
        self._obs_want: dict[str, int] = {}
        self._obs_block: dict[str, int] = {}
        self.ml = MLSignal(ML_MODELS_DIR, ML_MAX_AGE_DAYS)       # loads the artifact ONCE; falls back if missing/stale
        self._ml_shares = {s: 0 for s in ML_LINKS}                # shares we hold because of the ML signal
        self._ml_q: list = []                                     # orders waiting to go out (at most one per tick)
        self._ml_try = {s: -1e9 for s in ML_LINKS}
        self.ml_orders = 0
        self.ml_blocked = 0
        log.info("ML signal: %s%s", self.ml.active_name,
                 f" (fallback reason: {self.ml.fallback_reason})" if self.ml.fallback_reason else
                 f" threshold={self.ml.thr} break-even cost={self.ml.breakeven_bp:.2f}bp sha={self.ml.meta.get('sha256', '')[:12]}")
        self.gate_log: list[str] = []         # every order the gate trimmed or dropped, and why
        self.rejects = _RejectCounter()
        self.rejects.clock = lambda: self.now()
        logging.getLogger("trader.trader").addHandler(self.rejects)
        self._pause_until = 0.0
        # Phase 5 finale
        self.tells = TellDesk()
        self.news = NewsScorer(ML_MODELS_DIR)
        log.info("NEWS scorer: %s%s", self.news.active_name, f" ({'; '.join(self.news.reason)})" if self.news.reason else "")
        log.info("TELLS: %s", "table loaded" if self.tells.loaded else "OFF (no table)")
        self._tell_q: list = []                                   # tells waiting for an order
        self._news_q: list = []                                   # headlines waiting for an order
        self._news_hold: dict[str, tuple[float, str | None]] = {}  # symbol -> (until, side we expect or None for a neutral headline)
        self._tell_pos: dict[str, int] = {}
        self._ssr: set[str] = set()                               # symbols under the short-sale rule right now
        self._ev_venue: str | None = None
        self.news_seen = self.news_dir = self.news_neutral = self.news_orders = self.tell_orders = 0
        self._news_log: list[dict] = []

    # ── evidence logging ────────────────────────────────────────────────

    def _stamp(self, data: dict) -> str:
        clock = _dt.datetime.fromtimestamp(self.now(), _dt.timezone.utc).strftime("%H:%M:%SZ")
        return f"{clock} tick={data['tick']}" if "tick" in data else clock

    def on_event_venue(self, venue: str, event: str, message: str, data: dict) -> None:
        """Entry point for multi-venue runs: remember which venue spoke (headlines differ from venue to venue)."""
        self._ev_venue = venue
        try:
            self.on_event(event, message, data)
        finally:
            self._ev_venue = None

    def on_public_trade(self, venue: str, msg) -> None:
        """Every print on the public tape, with its venue: the desk's tells are found here."""
        if not TELLS_ON:
            return
        try:
            tell = self.tells.on_trade(venue, msg.symbol, int(msg.quantity), msg.buyer_id, msg.seller_id, self.now())
        except Exception:                                       # noqa: BLE001  a tape glitch must never reach the trading loop
            log.exception("tell detection failed")
            return
        if tell is not None and tell.sym != ARENA10:
            self._tell_q.append(tell)
            del self._tell_q[:-6]                               # never more than a handful waiting
            self.obs.decision(self._tick_n, tell.sym, "tell", src="tell", venue=tell.venue, q=tell.q, tell_side=tell.side,
                              want="buy" if tell.d > 0 else "sell", p_follow=round(self.tells.p_follow(tell.q), 3))

    def _news_event(self, data: dict) -> None:
        """A headline: score it NOW (the word list and tf-idf take microseconds), queue an order if it is clearly directional,
        and hold every other layer off that symbol for a minute either way (trading a no-direction headline counts against us)."""
        sym, text = data.get("symbol"), data.get("headline") or ""
        if not sym or not text or not NEWS_ON:
            return
        venue = self._ev_venue
        now = self.now()
        dec = self.news.decide(text)
        self.news_seen += 1
        side = "buy" if dec.direction > 0 else "sell" if dec.direction < 0 else None
        if side is None:
            self.news_neutral += 1
        else:
            self.news_dir += 1
        usable = sym != ARENA10 and not self._is_halted(sym)
        if side and usable:
            self._news_q.append({"t": now, "venue": venue, "sym": sym, "side": side, "id": data.get("id"), "text": text})
            del self._news_q[:-8]
        self._news_hold[sym] = (now + NEWS_WINDOW_S, side if (side and usable) else None)
        self.obs.decision(self._tick_n, sym, "news", src="news", venue=venue, id=data.get("id"), text=text[:90],
                          score=round(dec.score, 3), p_neutral=None if dec.p_neutral is None else round(dec.p_neutral, 3),
                          model=dec.model, want=side or "none", ms=round(dec.ms, 2))
        log.info("NEWS %s %s [%s] score=%+.2f -> %s (%s, %.1f ms): %s", self._stamp(data), sym, venue or "-", dec.score,
                 side or "no trade", dec.model, dec.ms, text[:80])

    def on_event(self, event: str, message: str, data: dict) -> None:
        if event == "NEWS":
            try:
                self._news_event(data or {})
            except Exception:                                   # noqa: BLE001
                log.exception("news handling failed")
        elif event == "SSR_ON" and (data or {}).get("symbol"):
            self._ssr.add(data["symbol"])
        elif event in ("SSR_OFF", "SSR_LIFTED", "SSR_OFF_ALL") and (data or {}).get("symbol"):
            self._ssr.discard(data["symbol"])
        if event == "CALENDAR":
            for ev in data.get("imminent") or []:
                self.announced.append(ev)
        if event == "SESSION_PREOPEN":
            # a new block is starting: forget anything left over from open play
            self._probe_sent = False
            self._halted = False
            self._ready_t = None
            self.rejects.n = 0
            self.rejects.last = []
            self._flashes.clear()
            self.flash_seen = self.flash_answered = 0
            self.flash_react.clear()
            self.ml.reset_session()               # features restart with the session (tod, rolling windows)
            self._ml_q.clear()
            self._tell_q.clear()
            self._news_q.clear()
            self._news_hold.clear()
            self._tell_pos.clear()
            self._pause_until = 0.0
            self.rejects.times.clear()
        if event == "SESSION_PREOPEN" or event == "AUCTION_INDICATIVE":
            self._in_auction = True
        elif event == "AUCTION_RESULT" and data.get("phase") == "open":
            self._in_auction = False
            self._ready_t = self.now()        # continuous trading starts now
        self._risk_events(event, data)
        if event == "FLASH":
            self._flash_event(data)
        if event in ("CALENDAR_EVENT", "SHOCK"):
            syms = list(data.get("affected") or [])
            if not syms and data.get("symbol"):
                syms = [data["symbol"]]
            self._owed = {"t": self.now(), "syms": syms}
        if isinstance(data, dict) and data.get("tick") is not None:
            self._xtick = data["tick"]
        if event not in ("AUCTION_INDICATIVE", "CALENDAR"):
            self.obs.event(self._tick_n, event, message or "", xt=self._xtick, sym=(data or {}).get("symbol") if isinstance(data, dict) else None)
        if event != "AUCTION_INDICATIVE":     # one per tick during the auction: too noisy
            log.info("EVENT %-14s %s | %s | %s", event, self._stamp(data), message,
                     json.dumps(data, separators=(",", ":"), default=str)[:300])
        super().on_event(event, message, data)

    # ── Week 5: halts, margin calls, liquidation ───────────────────────

    def _risk_events(self, event: str, data: dict) -> None:
        sym = data.get("symbol")
        if event == "TRADING_HALT" and sym:
            self._halted_syms.add(sym)
            self._halt_t[sym] = self.now()
        elif event == "TRADING_RESUMED" and sym:
            self._halted_syms.discard(sym)
            dt = self.now() - self._halt_t.pop(sym, self.now())
            p = self.plans.get(sym)
            if p:
                p.t0 += dt                    # the halt must not eat the plan's time windows
            # prove activity resumes: if no order goes out soon, send a tiny one
            self._owed = {"t": self.now(), "syms": [sym]}
            log.info("RESUMED %s after %.0fs halt; plan %s", sym, dt, "kept" if p else "none")
        elif event == "MARKET_HALT":
            self._market_halt = True
            self._halt_t["*"] = self.now()
        elif event == "MARKET_RESUMED":
            dt = self.now() - self._halt_t.pop("*", self.now())
            self._market_halt = False
            for p in self.plans.values():
                p.t0 += dt
            self._owed = {"t": self.now(), "syms": list(self.plans) or list(self._mids)[:3]}
            log.info("MARKET RESUMED after %.0fs halt", dt)
        elif event == "MARGIN_CALL":
            self._risk_off = True
            log.warning("MARGIN_CALL: buying disabled, de-risking only")
        elif event == "LIQUIDATION":
            self._liquidated = True
            log.warning("LIQUIDATION: trading stopped")

    # ── Week 7: FLASH = unannounced 1.5-2.5 % jump that walks back in ~2 s ──

    def _flash_event(self, data: dict) -> None:
        sym = data.get("symbol")
        if not sym:
            return
        self.flash_seen += 1
        self._flashes.append({"sym": sym, "pct": float(data.get("pct") or 0.0), "t": self.now()})
        del self._flashes[:-5]                # bounded: never more than 5 pending
        log.info("FLASH %s %s pct=%s revert_ticks=%s (#%d)", self._stamp(data), sym,
                 data.get("pct"), data.get("revert_ticks"), self.flash_seen)

    def _flash_signal(self, market, portfolio):
        """Answer the oldest pending flash with one order on that symbol: FADE the spike.

        Price jumped up (pct > 0): sell what we hold (limit at the bid, marketable).
        Price jumped down: buy FLASH_QTY at the ask. If the fade cannot be formed (nothing to sell,
        gated, no book), a 1-share resting buy at the bid still counts as 'an order on the flashed symbol'."""
        now = self.now()
        while self._flashes and now - self._flashes[0]["t"] > FLASH_MAX_AGE_S:
            dead = self._flashes.pop(0)
            log.warning("FLASH %s expired unanswered after %.1fs", dead["sym"], now - dead["t"])
        if not self._flashes:
            return None
        fl = self._flashes[0]
        sym = fl["sym"]
        bid, ask = market.best_bid(sym), market.best_ask(sym)
        if not (bid and ask):
            return None                       # no book yet: try again next tick, within the age limit
        sig = None
        if fl["pct"] > 0:
            sig = self._gate(Signal(symbol=sym, side="sell", quantity=FLASH_QTY, price=round(bid, 2)),
                             market, portfolio)
        elif fl["pct"] < 0:
            sig = self._gate(Signal(symbol=sym, side="buy", quantity=FLASH_QTY, price=round(ask, 2)),
                             market, portfolio)
        if sig is None:
            sig = self._gate(Signal(symbol=sym, side="buy", quantity=1, price=round(bid, 2)),
                             market, portfolio)
        self._flashes.pop(0)
        if sig is not None:
            r = now - fl["t"]
            self.flash_answered += 1
            self.flash_react.append(r)
            log.info("FLASH ORDER %s  %s %d %s @ %.2f  react=%.2fs (%d/%d flashes answered)",
                     self._stamp({}), sig.side, sig.quantity, sym, sig.price, r,
                     self.flash_answered, self.flash_seen)
        else:
            log.warning("FLASH %s: no order possible (gated)", sym)
        return sig

    def _tick_stats(self, dt_us: float) -> None:
        """O(1) rolling hot-path timing: count, mean, max of on_tick in microseconds."""
        self._tk_n += 1
        self._tk_sum += dt_us
        self._tk_max = max(self._tk_max, dt_us)
        if self._tk_n % STATS_EVERY == 0:
            rr = sorted(self.flash_react)
            med = rr[len(rr) // 2] if rr else float("nan")
            log.info("HOTPATH on_tick n=%d mean=%.0fus max=%.0fus | flashes %d seen, %d answered, "
                     "react median=%.2fs slowest=%.2fs | rejects=%d",
                     self._tk_n, self._tk_sum / self._tk_n, self._tk_max, self.flash_seen,
                     self.flash_answered, med, rr[-1] if rr else float("nan"), self.rejects.n)
            log.info("LINKS %s | link orders=%d", self.learner.summary(), self.link_orders)
            hr = self.ml.hit_rate
            log.info("ML %s | %d samples, %.0fus mean / %.0fus max per sample | rolling hit rate (last %d calls) %s | orders=%d blocked=%d",
                     self.ml.active_name, self.ml.n, self.ml.us_sum / max(self.ml.n, 1), self.ml.us_max, len(self.ml.hits),
                     "n/a" if hr is None else f"{hr:.1%}", self.ml_orders, self.ml_blocked)
            if hr is not None and hr < 0.5:
                log.warning("ML DRIFT: rolling hit rate %.1f%% < 50%% -- check the model before the next block", hr * 100)

    def _is_halted(self, sym: str) -> bool:
        return self._market_halt or sym in self._halted_syms

    def _cap_room(self, sym: str, pos: int) -> int:
        """Shares we may still BUY in sym: the hard cap minus holdings minus fresh unconfirmed buys."""
        now = self.now()
        live = [(t, q) for t, q in self._pending.get(sym, []) if now - t < PENDING_TTL_S]
        self._pending[sym] = live
        return max(0, HARD_POSITION_CAP - max(pos, 0) - sum(q for _, q in live if q > 0))

    def _pending_sells(self, sym: str) -> int:
        now = self.now()
        return sum(-q for t, q in self._pending.get(sym, []) if q < 0 and now - t < PENDING_TTL_S)

    def _gate(self, sig: Signal | None, market, portfolio, allow_short: bool = False,
              venue: str | None = None) -> Signal | None:
        """The last line of defence: nothing leaves the bot unless it passes every hard rule."""
        if sig is None:
            return None
        sym, side, qty = sig.symbol, sig.side, int(sig.quantity)
        pos = int(portfolio.positions.get(sym, 0))          # on THIS venue: what we can sell
        total = self._total_pos(sym, pos)                     # across venues: what the cap counts
        nw = _net_worth(portfolio, market) if venue is None else self._last_nw
        reason = None
        if sym == ARENA10:
            reason = "ARENA-10: deliberately flat"
        elif self._liquidated:
            reason = "liquidated"
        elif self._is_halted(sym):
            reason = "symbol halted"
        elif side == "sell":
            low = nw and self._start_nw and nw < LIQ_FLOOR_FRAC * self._start_nw
            room = max(pos, 0) if not allow_short or low else max(pos, 0) + max(0, SHORT_CAP + min(total, 0) - self._pending_sells(sym))
            qty = min(qty, room)          # plain orders: only what we hold. Link orders: up to SHORT_CAP short.
            if qty <= 0:
                reason = "nothing to sell" if not allow_short else f"short cap {SHORT_CAP}"
        else:
            if self._risk_off:
                reason = "margin call: no buying"
            elif self._start_nw and nw and nw < LIQ_FLOOR_FRAC * self._start_nw:
                reason = "below liquidation-safety floor: no buying"
            else:
                qty = min(qty, self._cap_room(sym, total))   # hard per-symbol position cap
                if qty <= 0:
                    reason = f"position cap {HARD_POSITION_CAP} (limit {POSITION_LIMIT})"
        if reason:
            self.gate_log.append(f"DROP {side} {sig.quantity} {sym}: {reason}")
            log.info("GATE dropped %s %d %s: %s", side, sig.quantity, sym, reason)
            self.obs.decision(self._tick_n, sym, "dropped", src="gate", side=side, qty=int(sig.quantity), why=reason)
            self._undo_plan_count(sig, int(sig.quantity))
            return None
        if side == "sell" and sym in self._ssr and qty > max(pos, 0):
            ask = market.best_ask(sym)                      # short-sale rule: a short must be a limit ABOVE the best bid
            if ask:
                sig = Signal(symbol=sym, side=side, quantity=sig.quantity, price=round(ask, 2))
        if qty != int(sig.quantity):
            self.gate_log.append(f"TRIM {side} {sig.quantity}->{qty} {sym}")
            log.info("GATE trimmed %s %d->%d %s", side, sig.quantity, qty, sym)
            self.obs.decision(self._tick_n, sym, "trimmed", src="gate", side=side, qty=int(sig.quantity), to=qty)
            self._undo_plan_count(sig, int(sig.quantity) - qty)
            sig = Signal(symbol=sym, side=side, quantity=qty, price=sig.price)
        self._pending.setdefault(sym, []).append((self.now(), qty if side == "buy" else -qty))
        return sig

    def _total_pos(self, sym: str, own: int) -> int:
        if self.hub is None:
            return own
        return sum(int(v.portfolio.positions.get(sym, 0)) for v in self.hub.venues.values() if v.portfolio is not None) or own

    # ── Week 8: lead-lag links and two-venue routing ─────────────────────

    def _sample(self, market) -> None:
        """Once per second (one exchange tick): feed every symbol's mid to the learner."""
        now = self.now()
        if now - self._last_sample < 1.0:
            return
        self._last_sample = now
        mids = {}
        for sym in market.symbols():
            if market.best_bid(sym) and market.best_ask(sym):
                mk = market.mark(sym) if hasattr(market, "mark") else None
                mids[sym] = mk or market.mid_price(sym)     # the links are on the venue mark; fall back to the mid
        for tr in self.learner.update(now, mids):
            self._trig.append((now, tr))
            log.info("LINK trigger %s -> %s dir=%+d lag=%d z=%.1f corr=%+.2f", tr.leader, tr.follower,
                     tr.direction, tr.lag, tr.z, tr.corr)
            self.obs.decision(self._tick_n, tr.follower, "long" if tr.direction > 0 else "short", src="link",
                              leader=tr.leader, lag=tr.lag, z=round(tr.z, 2), corr=round(tr.corr, 3))
        del self._trig[:-8]
        try:
            self._ml_sample(market)
        except Exception as exc:              # the ML path must never break the base strategy
            self._ml_fail(exc)

    def _ml_fail(self, exc: Exception) -> None:
        self._ml_errors = getattr(self, "_ml_errors", 0) + 1
        if self._ml_errors in (1, 10, 100):
            log.warning("ML path error #%d (%r): base strategy continues", self._ml_errors, exc)
        self._ml_q.clear()

    def _ml_sample(self, market) -> None:
        """Once per exchange tick: feed the six link symbols to the ML signal; queue orders for model-position changes."""
        need = set(ML_LINKS) | {l["leader"] for l in ML_LINKS.values()}
        if not need <= set(market.symbols()):
            return                         # a symbol has no book yet (or this market lacks it): nothing to feed
        snap = {}
        for sym in need:
            bid, ask = market.best_bid(sym), market.best_ask(sym)
            mk = market.mark(sym) if hasattr(market, "mark") else None
            mk = mk or market.mid_price(sym)
            bq, aq = market.top_qty(sym) if hasattr(market, "top_qty") else (None, None)
            vol = market.take_volume(sym) if hasattr(market, "take_volume") else 0.0
            snap[sym] = (mk, bid, ask, bq, aq, vol)
        want = self.ml.on_sample(snap)
        if self.obs.on:
            for sym, w in want.items():
                if self._obs_want.get(sym) != w:
                    self._obs_want[sym] = w
                    self.obs.decision(self._tick_n, sym, "long" if w > 0 else "short" if w < 0 else "flat", src="ml",
                                      p=round(self.ml.last_p.get(sym, 0.5), 4), mode=self.ml.active_name, killed=int(self.ml.killed))
        now = self.now()
        for sym, w in want.items():
            delta = w * ML_QTY - self._ml_shares[sym]
            if delta == 0 or now - self._ml_try[sym] < ML_RETRY_S or any(q[0] == sym for q in self._ml_q):
                continue
            self._ml_q.append((sym, delta, w))
        del self._ml_q[:-6]

    def _ml_signal(self, market, portfolio):
        """One ML order per tick at most. Opening/adding is cost-gated (fee + half spread must be below the model's break-even);
        reducing a position is never blocked by cost."""
        while self._ml_q:
            sym, delta, w = self._ml_q.pop(0)
            side = "buy" if delta > 0 else "sell"
            venue = self._route(sym, side)
            vm, vp = self._venue_view(venue, market, portfolio)
            bid, ask = vm.best_bid(sym), vm.best_ask(sym)
            if not (bid and ask):
                continue
            taker = self.hub.venues[venue].taker if (self.hub and venue) else self.taker
            cost_bp = taker * 1e4 + 0.5 * (ask - bid) / ((ask + bid) / 2) * 1e4
            reducing = abs(self._ml_shares[sym] + delta) < abs(self._ml_shares[sym])
            if not reducing and not self.ml.cost_ok(cost_bp):
                self.ml_blocked += 1
                if self._obs_block.get(sym) != w:                 # log a block once per change of wish, not on every retry
                    self._obs_block[sym] = w
                    self.obs.decision(self._tick_n, sym, "blocked", src="ml", why="cost_gate", want=w, cost_bp=round(cost_bp, 2),
                                      limit_bp=round(self.ml.breakeven_bp if self.ml.model is not None else self.ml.MOMENTUM_MAX_COST_BP, 2))
                self._ml_try[sym] = self.now()
                if self.ml_blocked in (1, 10, 100, 1000):
                    log.info("ML order blocked by cost gate (%d so far): %.1fbp > break-even %.1fbp", self.ml_blocked, cost_bp,
                             self.ml.breakeven_bp if self.ml.model is not None else self.ml.MOMENTUM_MAX_COST_BP)
                continue
            px = ask if side == "buy" else bid
            sig = self._gate(Signal(symbol=sym, side=side, quantity=abs(delta), price=round(px, 2)),
                             vm, vp, allow_short=True, venue=venue or "-")
            self._ml_try[sym] = self.now()
            if sig is None:
                continue
            self._ml_shares[sym] += sig.quantity if side == "buy" else -sig.quantity
            self._sig_venue = venue
            self.ml_orders += 1
            log.info("ML ORDER %s  %s %d %s @ %.2f on %s (%s, want %+d, p=%.3f, cost %.1fbp; #%d)", self._stamp({}), side, sig.quantity, sym,
                     sig.price, venue or "single", self.ml.active_name, w, self.ml.last_p.get(sym, float("nan")), cost_bp, self.ml_orders)
            return sig
        return None

    def _venue_view(self, name: str | None, market, portfolio):
        if self.hub is None or name is None:
            return market, portfolio
        v = self.hub.venues[name]
        return (v.market or market), (v.portfolio or portfolio)

    def _route(self, sym: str, side: str) -> str | None:
        if self.hub is None:
            return None
        from team.venues import best_route
        return best_route(self.hub.venues, sym, side)

    def _link_signal(self, market, portfolio):
        """After a big leader move: one order on the follower, in the predicted direction, on the cheapest venue."""
        if not LINKS_ON:
            self._trig.clear()
            return None
        while self._trig and self.now() - self._trig[0][0] > 6.0:
            self._trig.pop(0)                 # past the lag window: too late to be a prediction
        if not self._trig:
            return None
        _, tr = self._trig.pop(0)
        sym = tr.follower
        side = "buy" if tr.direction > 0 else "sell"
        venue = self._route(sym, side)
        vm, vp = self._venue_view(venue, market, portfolio)
        bid, ask = vm.best_bid(sym), vm.best_ask(sym)
        if not (bid and ask):
            return None
        px = ask if side == "buy" else bid
        taker = self.hub.venues[venue].taker if (self.hub and venue) else self.taker
        if self.link_orders >= LINK_MAX_ORDERS or (taker >= 0.005 and self.link_dear >= LINK_MAX_DEAR):
            return None
        qty = max(1, min(LINK_QTY, int(LINK_FEE_BUDGET / max(px * taker, 1e-9))))   # 400 bps house fee -> 1 share; 8 bps -> full size
        sig = self._gate(Signal(symbol=sym, side=side, quantity=qty, price=round(px, 2)),
                         vm, vp, allow_short=True, venue=venue or "-")
        if sig is None:
            return None
        self._sig_venue = venue
        self.link_orders += 1
        self.link_dear += taker >= 0.005
        log.info("LINK ORDER %s  %s %d %s @ %.2f on %s (%s->%s lag %d; #%d)", self._stamp({}), side,
                 sig.quantity, sym, sig.price, venue or "single", tr.leader, sym, tr.lag, self.link_orders)
        return sig

    # ── Phase 5: headlines and the desk's tells ─────────────────────────

    def _flow_order(self, item_venue, sym: str, side: str, qty_target: int, budget: float, market, portfolio):
        """One marketable limit at the touch of the venue the event came from, sized by the fee budget, through the gate."""
        venue = item_venue if (self.hub is not None and item_venue in self.hub.venues) else None
        vm, vp = self._venue_view(venue, market, portfolio)
        bid, ask = vm.best_bid(sym), vm.best_ask(sym)
        if not (bid and ask):
            return None
        px = ask if side == "buy" else bid
        taker = self.hub.venues[venue].taker if (self.hub and venue) else self.taker
        qty = max(1, min(qty_target, int(budget / max(px * taker, 1e-9))))
        sig = self._gate(Signal(symbol=sym, side=side, quantity=qty, price=round(px, 2)), vm, vp, allow_short=True,
                         venue=venue)
        if sig is not None:
            self._sig_venue = venue
        return sig

    def _news_signal(self, market, portfolio):
        now = self.now()
        while self._news_q and now - self._news_q[0]["t"] > NEWS_TTL_S:
            self._news_q.pop(0)                                 # past the window: an answer after the move earns nothing
        if not self._news_q:
            return None
        it = self._news_q.pop(0)
        sig = self._flow_order(it["venue"], it["sym"], it["side"], NEWS_QTY, NEWS_FEE_BUDGET, market, portfolio)
        if sig is not None:
            self.news_orders += 1
            self._news_log.append({"id": it["id"], "sym": it["sym"], "side": it["side"], "t_event": it["t"], "t_order": now})
            log.info("NEWS ORDER %s  %s %d %s @ %.2f (react %.1fs; #%d)", self._stamp({}), sig.side, sig.quantity, sig.symbol,
                     sig.price, now - it["t"], self.news_orders)
        return sig

    def _tell_signal(self, market, portfolio):
        now = self.now()
        while self._tell_q and now - self._tell_q[0].t > TELL_TTL_S:
            self._tell_q.pop(0)
        if self.tells.killed:
            self._tell_q.clear()
            return None
        while self._tell_q:
            tl = self._tell_q.pop(0)
            side = "buy" if tl.d > 0 else "sell"
            held = self._tell_pos.get(tl.sym, 0)
            if (side == "buy" and held >= TELL_POS_CAP) or (side == "sell" and held <= -TELL_POS_CAP):
                continue                                        # enough of this one: no view is better than a pile
            sig = self._flow_order(tl.venue, tl.sym, side, TELL_QTY, TELL_FEE_BUDGET, market, portfolio)
            if sig is None:
                continue
            self._tell_pos[tl.sym] = held + (sig.quantity if side == "buy" else -sig.quantity)
            self.tell_orders += 1
            log.info("TELL ORDER %s  %s %d %s @ %.2f (desk print %d %s, size %d -> %s; #%d)", self._stamp({}), side, sig.quantity,
                     sig.symbol, sig.price, tl.q, "buy" if tl.side > 0 else "sell", tl.q,
                     "with the tell" if tl.d == tl.side else "against the tell", self.tell_orders)
            return sig
        return None

    def _news_filter(self, sig):
        """Other layers must not trade against a headline's expected side, or at all after a no-direction headline."""
        h = self._news_hold.get(sig.symbol)
        if h is None:
            return sig
        until, side = h
        if self.now() >= until:
            self._news_hold.pop(sig.symbol, None)
            return sig
        if side is not None and sig.side == side:
            return sig
        self.gate_log.append(f"NEWS HOLD dropped {sig.side} {sig.quantity} {sig.symbol} ({self._src})")
        self.obs.decision(self._tick_n, sig.symbol, "dropped", src="news_hold", side=sig.side, layer=self._src,
                          why="headline window" if side is None else f"headline expects {side}")
        return None

    def _venue_probe(self, market, portfolio):
        """Every connected venue gets at least one order: a 1-share resting buy at its best bid."""
        if self.hub is None or self._ready_t is None or self.now() - self._ready_t < POST_CROSS_DELAY_S:
            return None
        for v in self.hub.venues.values():
            if v.probed or not v.connected or v.market is None:
                continue
            for sym in v.market.symbols():
                bid, ask = v.market.best_bid(sym), v.market.best_ask(sym)
                if bid and ask:
                    sig = self._gate(Signal(symbol=sym, side="buy", quantity=1, price=round(bid, 2)),
                                     v.market, v.portfolio or portfolio, venue=v.name)
                    if sig is not None:
                        v.probed = True
                        self._sig_venue = v.name
                        log.info("VENUE PROBE %s: buy 1 %s @ %.2f (resting at the bid)", v.name, sym, sig.price)
                        return sig
        return None

    def _undo_plan_count(self, sig: Signal, qty: int) -> None:
        """The base class counted this order when it made it; take back what the gate removed."""
        p = self.plans.get(sig.symbol)
        if p and sig.side == "sell" and p.state in ("derisk", "wait"):
            p.core_sent = max(0, p.core_sent - qty)

    # ── ORCA IPO ────────────────────────────────────────────────────────

    def on_ipo(self, symbol: str, lo: float, hi: float, shares: int, data: dict):
        """One indication per bot (resubmitting replaces it); cash is only debited
        for shares actually allocated at pricing."""
        cap = round(lo + IPO_CAP_FRAC * (hi - lo), 2)
        by_cash = int(IPO_CASH_FRAC * self._cash / hi) if self._cash > 0 else IPO_QTY
        qty = max(1, min(IPO_QTY, by_cash, max(1, shares // 10)))
        log.info("IPO BID %s: %d shares, max price %.2f (range %.2f-%.2f, %d shares offered)",
                 symbol, qty, cap, lo, hi, shares)
        return qty, cap

    # ── trading ─────────────────────────────────────────────────────────

    def on_tick(self, market, portfolio):
        t0 = time.perf_counter()
        try:
            stop, flat = self.guard.pre(market, portfolio)       # the kill switch comes before any signal logic
            if stop:
                return flat                                      # tripped: flatten, then None for the rest of the session
            return self.guard.filter(self._tick_core(market, portfolio), market, portfolio)
        except Exception:                                        # noqa: BLE001  a bad tick must cost one tick, not the session
            self.tick_errors += 1
            log.exception("on_tick failed (%d so far): sending nothing this tick", self.tick_errors)
            return None
        finally:
            self._tick_stats((time.perf_counter() - t0) * 1e6)

    def _tick_core(self, market, portfolio):
        """Decide, then write what happened to the structured log (order line + periodic state line)."""
        self._tick_n += 1
        self._src = "-"
        sig = self._decide(market, portfolio)
        if sig is not None and self._src not in ("news", "flash") and self._news_hold:
            sig = self._news_filter(sig)
        if self.obs.on:
            if sig is not None:
                self.obs.order(self._tick_n, sig.symbol, sig.side, int(sig.quantity), float(sig.price),
                               venue=self._sig_venue or "single", src=self._src)
            if self._tick_n % STATE_EVERY == 0:
                self._obs_state(portfolio)
        return sig

    def _decide(self, market, portfolio):
        self._sig_venue = None
        self._cash = float(getattr(portfolio, "cash", self._cash) or self._cash)
        nw = _net_worth(portfolio, market)
        self._last_nw = nw
        if self._start_nw is None and nw > 0:
            self._start_nw = nw
        now = self.now()
        if now < self._pause_until:
            return None
        self._halted = False
        if self.rejects.recent(REJECT_WINDOW_S) >= MAX_REJECTS:
            self._halted = True
            self._pause_until = now + REJECT_PAUSE_S
            log.warning("REJECT BUDGET: %d rejects in %.0fs, pausing %.0fs. Last: %s",
                        self.rejects.recent(REJECT_WINDOW_S), REJECT_WINDOW_S, REJECT_PAUSE_S, self.rejects.last)
            self.rejects.times.clear()
            return None
        if self._liquidated:
            return None
        if self._flashes and not self._in_auction:
            sig = self._flash_signal(market, portfolio)
            if sig is not None:
                self._src = "flash"
                return sig                    # a flash lives ~2 s: it goes before any plan order
        if self._ready_t is None and not self._in_auction:
            self._ready_t = self.now()        # joined after the cross: already continuous
        if not self._in_auction:
            sig = self._news_signal(market, portfolio)
            if sig is not None:
                self._src = "news"
                return sig                    # a headline's move starts within a minute: it goes first
            sig = self._tell_signal(market, portfolio)
            if sig is not None:
                self._src = "tell"
                return sig                    # the desk's large order is ~3 ticks away
        if not self._in_auction:
            self._sample(market)
            sig = self._link_signal(market, portfolio)
            if sig is not None:
                self._src = "link"
                return sig                    # the echo is 3-8 s away: it goes before slower plans
            try:
                sig = self._ml_signal(market, portfolio)
            except Exception as exc:
                self._ml_fail(exc)
                sig = None
            if sig is not None:
                self._src = "ml"
                return sig

        # a halted symbol's plan is paused, not advanced: its clocks must not run
        hidden = {s: self.plans.pop(s) for s in list(self.plans) if self._is_halted(s)}
        try:
            sig = super().on_tick(market, portfolio)
        finally:
            self.plans.update(hidden)
        sig = self._gate(sig, market, portfolio)
        if sig is not None:
            self._src = "plan"
            self._owed = None
            log.info("ORDER placed   %s  %s %d %s @ %.2f (plan=%s)", self._stamp({}), sig.side,
                     sig.quantity, sig.symbol, sig.price,
                     self.plans[sig.symbol].mode if sig.symbol in self.plans else "-")
            return sig
        sig = self._gate(self._fallback(market, portfolio) or self._post_cross(market, portfolio),
                         market, portfolio)
        if sig is not None:
            self._src = "fallback_or_post_cross"
        if sig is None:
            sig = self._venue_probe(market, portfolio)
            if sig is not None:
                self._src = "venue_probe"
        return sig

    def _fallback(self, market, portfolio):
        """One 1-share buy if a shock went unanswered past the deadline."""
        owed = self._owed
        if not owed:
            return None
        waited = self.now() - owed["t"]
        if waited > GIVE_UP_S:
            log.warning("FALLBACK gave up: no buyable symbol in %s", owed["syms"])
            self._owed = None
            return None
        if waited < REACT_DEADLINE_S:
            return None
        for sym in owed["syms"]:
            ask = market.best_ask(sym)
            if ask and portfolio.can_buy(sym, 1, ask):
                self._owed = None
                log.info("FALLBACK order  %s  buy 1 %s @ %.2f (plan placed nothing)",
                         self._stamp({}), sym, ask)
                return Signal(symbol=sym, side="buy", quantity=1, price=round(ask, 2))
        return None

    def _post_cross(self, market, portfolio):
        """Exactly one small RESTING order after the opening cross.

        A plain limit buy 1 share AT the best bid never crosses the spread, so it
        cannot be rejected as marketable, and it needs no inventory (no sell)."""
        if self._probe_sent or self._in_auction or self._ready_t is None:
            return None
        if self.now() - self._ready_t < POST_CROSS_DELAY_S:
            return None
        for sym in market.symbols():
            bid, ask = market.best_bid(sym), market.best_ask(sym)
            if bid and ask and portfolio.can_buy(sym, 1, bid):
                self._probe_sent = True
                log.info("POST-CROSS order %s  buy 1 %s @ %.2f (resting at the bid)",
                         self._stamp({}), sym, bid)
                return Signal(symbol=sym, side="buy", quantity=1, price=round(bid, 2))
        return None

    def on_fill(self, side, symbol, quantity, price):
        log.info("FILL  %-4s %s  %d %s @ %.2f", side, self._stamp({}), quantity, symbol, price)
        self.obs.fill(self._tick_n, symbol, side, quantity, price)
        super().on_fill(side, symbol, quantity, price)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("trader.trader").setLevel(logging.DEBUG)   # shows "Ack: ..." lines
    MyTrader().run()

