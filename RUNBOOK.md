# Run-book: the two failures most likely to hit the bot live

Each entry is symptom, diagnosis, action, and the regression test that reproduces it (`PYTHONPATH=engine:. pytest tests/test_runbook.py -q`).
The kill switch is `team/guard.py`; its limits are `GUARD_MAX_POS` (100 shares), `GUARD_MAX_GROSS_FRAC` (0.25 of starting net worth) and `GUARD_DAILY_LOSS_FRAC` (0.05). The Dec 6 session never came near them (largest position 19 shares, gross about $27k, deepest dip 1.4% below the start).

## 1. "My bot disconnected"

**Symptom.** The log shows `Exchange connection closed ... reconnecting in Ns`, or `AUTH_FAILED` repeating, or the Tick lines stop. On the dashboard the seat shows disconnected.

**Diagnosis.**
1. `AUTH_FAILED` repeating at 1 to 2 second intervals: the token is wrong (on Dec 6 it was pasted twice). Check `.env` / the Codespace secret; do not retype it into a chat or a log.
2. `connection closed` once, then `Connected to ...` within the backoff: the SDK reconnected by itself (`engine/trader/trader.py` run loop). Nothing to do; check the next Tick line shows the positions you expect.
3. `on_tick failed (N so far)` lines: the market view raised while the socket was down. The bot counted it and sent nothing for that tick.

**Action.**
1. Do not restart if it says `reconnecting`: a restart loses in-memory state (link statistics, tell history).
2. If `AUTH_FAILED` loops for more than a minute, stop the bot, fix the token, start again. It connected about 3 minutes before the Dec 6 open after this exact fault.
3. After it reconnects confirm: positions in the next Tick line, no `SESSION GUARD TRIPPED` line, `tick_errors` not climbing.
4. If you must stop trading right now: `SESSION_GUARD` cannot be changed live; stop the process. Open positions stay until the venue session closes, so flatten from the dashboard order ticket if needed.

**Regression tests.** `test_disconnect_costs_ticks_not_the_session` (feed dark for 3 ticks: nothing sent, 3 errors counted, kill switch not tripped, trading resumes), `test_reconnect_resync_with_empty_positions_is_not_a_loss` (an empty position list after resync is not a loss).

## 2. "The book disappeared / the price went stale"

**Symptom.** `best_bid` / `best_ask` return `None`, or the mid is 0 or NaN, or the mid has not moved while the tape shows trades elsewhere. The bot goes quiet on that symbol, or the log shows the guard dropping orders (`bad_order`).

**Diagnosis.**
1. One symbol only, plus `TRADING_HALT` in the log: a velocity halt (NVDA on Dec 6 at 19:46:57, resumed after 300 s). Expected; the bot drops orders into a halted symbol (`GATE dropped ... symbol halted`).
2. One side only: a thin book; the bot can still price an exit from the mid.
3. Every symbol blank at once: the feed is down (see section 1) or the market is halted (`MARKET_HALT`).

**Action.**
1. Do nothing for a halted symbol; the bot resumes by itself with a cooldown.
2. If the daily-loss stop has tripped and the book is gone, the guard refuses to invent a price: it sends nothing and logs `flatten_no_price`. It sends the exit on the first tick the book is back. Watch for that line; if positions remain after the session is open and quoted again, flatten by hand.
3. Never widen the guard's limits during a session. Change them in the environment and restart only after the cause is understood.

**Regression tests.** `test_book_disappears_while_stopped_out_no_price_guessed_then_exit_when_it_returns`, `test_no_touch_but_a_mid_still_prices_the_exit`, `test_orders_priced_off_a_dead_book_are_dropped`, and in `tests/test_guard.py` the failure-injection test `test_failure_injection_bot_returns_none_instead_of_raising` (empty book, one-sided book, zero price, NaN prices).

## What "stopped" looks like

`SESSION GUARD TRIPPED: net worth down X% from the session start` appears once; then one exit order per open position (largest first), then silence. It stays silent even if net worth recovers: only a new process resets it (`test_daily_loss_flattens_then_returns_none_forever`).
