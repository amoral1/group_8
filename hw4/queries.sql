-- queries.sql — DuckDB over the Parquet tape (Week 4, Part 1, slides 10–13, lab step 3)
--
-- Run with the runner (it substitutes {W} with the warehouse path and times each query):
--     python run_queries.py --warehouse /tmp/w4/tape.parquet
-- or paste into the duckdb CLI after replacing {W} by hand.
--
-- Clocks: `t` is the scenario's tick (week02.json: AAPL earnings at t400,
-- market-wide econ print at t900); `tick` is the engine's absolute tick;
-- `ts` is the wall clock the venue wrote the line at. Every window below is
-- in TICKS (the logical clock), never in seconds.
--
-- Team ids are anonymised for the slides by the `who` view (house and flow
-- bots keep their names). On your own tape, select team_id directly.

-- name: views
CREATE OR REPLACE VIEW book   AS SELECT * FROM read_parquet('{W}/book_snapshot/**/*.parquet',   hive_partitioning = true);
CREATE OR REPLACE VIEW trades AS SELECT * FROM read_parquet('{W}/trade_execution/**/*.parquet', hive_partitioning = true);
CREATE OR REPLACE VIEW acks   AS SELECT * FROM read_parquet('{W}/order_ack/**/*.parquet',       hive_partitioning = true);
CREATE OR REPLACE VIEW events AS SELECT * FROM read_parquet('{W}/session_event/**/*.parquet',   hive_partitioning = true);
-- The END-OF-TICK book: a symbol can get several snapshots in one tick, so an
-- as-of join on t alone would pick an arbitrary one. Keep the last by seq.
CREATE OR REPLACE VIEW book_eot AS
SELECT * FROM book QUALIFY row_number() OVER (PARTITION BY symbol, t ORDER BY seq DESC) = 1;
CREATE OR REPLACE VIEW who AS
WITH ids AS (
    SELECT id, count(*) AS n,
           id LIKE 'flow\_%' ESCAPE '\' OR id LIKE 'house\_%' ESCAPE '\' AS house
    FROM (SELECT taker_id AS id FROM trades UNION ALL SELECT maker_id FROM trades)
    GROUP BY id)
SELECT id AS team_id, id AS label FROM ids WHERE house
UNION ALL
SELECT id, (CASE WHEN id LIKE '%broker%' THEN 'broker ' ELSE 'trader ' END)
           || chr(64 + CAST(row_number() OVER (PARTITION BY id LIKE '%broker%'
                                               ORDER BY n DESC, id) AS INTEGER))
FROM ids WHERE NOT house;

-- name: q1_event_windows
-- Q1. Event windows: the mid at the last snapshot BEFORE each CALENDAR_EVENT,
--     then +5 / +15 / +60 ticks later and the extreme inside the 60 ticks.
--     ASOF JOIN = "the latest end-of-tick book at or before this tick".
WITH ev AS (
    SELECT e.t AS ev_t, e.kind, e.pct, s.symbol
    FROM events e, LATERAL (SELECT unnest(CAST(json_extract_string(e.data, '$.affected') AS VARCHAR[])) AS symbol) s
    WHERE e.event = 'CALENDAR_EVENT'),
grid AS (
    SELECT ev.*, k FROM ev, (VALUES (-1), (5), (15), (60)) v(k)),
px AS (
    SELECT g.kind, g.symbol, g.ev_t, g.pct, g.k, b.mid
    FROM grid g ASOF JOIN book_eot b ON g.symbol = b.symbol AND g.ev_t + g.k >= b.t),
wide AS (
    SELECT kind, symbol, ev_t, any_value(pct) AS pct,
           max(mid) FILTER (k = -1) AS pre,
           max(mid) FILTER (k = 5)  AS m5,
           max(mid) FILTER (k = 15) AS m15,
           max(mid) FILTER (k = 60) AS m60
    FROM px GROUP BY ALL),
ext AS (
    SELECT w.kind, w.symbol, max(b.mid) AS hi, min(b.mid) AS lo
    FROM wide w JOIN book b ON b.symbol = w.symbol AND b.t BETWEEN w.ev_t AND w.ev_t + 60
    GROUP BY ALL)
SELECT w.kind, w.symbol, w.ev_t AS t,
       round(100 * w.pct, 2)               AS announced_pct,
       round(100 * (w.m5  / w.pre - 1), 2) AS ret_5,
       round(100 * (w.m15 / w.pre - 1), 2) AS ret_15,
       round(100 * (w.m60 / w.pre - 1), 2) AS ret_60,
       round(100 * ((CASE WHEN w.pct > 0 THEN x.hi ELSE x.lo END) / w.pre - 1), 2) AS extreme_60
FROM wide w JOIN ext x USING (kind, symbol)
ORDER BY t, symbol;

-- name: q2_fills_per_team
-- Q2. Fills per team: as taker and as maker, shares, notional, fees and rebates.
WITH sides AS (
    SELECT taker_id AS team_id, 1 AS taker, quantity, notional, fee AS fee_paid, 0.0 AS rebate FROM trades
    UNION ALL
    SELECT maker_id, 0, quantity, notional, 0.0, maker_rebate FROM trades)
SELECT w.label AS team, count(*) AS fills, sum(taker) AS as_taker, count(*) - sum(taker) AS as_maker,
       sum(quantity) AS shares, round(sum(notional)) AS notional,
       round(sum(fee_paid), 2) AS fees, round(sum(rebate), 2) AS rebates,
       round(1e4 * (sum(fee_paid) - sum(rebate)) / sum(notional), 1) AS net_fee_bp
FROM sides JOIN who w USING (team_id)
GROUP BY ALL ORDER BY fills DESC LIMIT 12;

-- name: q3_markouts_per_team
-- Q3. Markouts of every TAKER fill: where was the mid 5 and 60 ticks later?
--     +bp = the price moved your way after you traded. Forward as-of join:
--     the first end-of-tick book at or after t + k (ASOF with >=, logical clock).
WITH f AS (
    SELECT t, symbol, price, quantity, taker_id AS team_id,
           CASE WHEN aggressor = 'buy' THEN 1 ELSE -1 END AS sgn
    FROM trades),
m5 AS (
    SELECT f.*, b.mid AS mid5 FROM f ASOF JOIN book_eot b
    ON f.symbol = b.symbol AND b.t >= f.t + 5),
m60 AS (
    SELECT m5.*, b.mid AS mid60 FROM m5 ASOF JOIN book_eot b
    ON m5.symbol = b.symbol AND b.t >= m5.t + 60)
SELECT w.label AS team, count(*) AS taker_fills,
       round(avg(1e4 * sgn * (mid5  - price) / price), 1) AS markout5_bp,
       round(avg(1e4 * sgn * (mid60 - price) / price), 1) AS markout60_bp,
       round(sum(sgn * (mid60 - price) * quantity))         AS markout60_usd
FROM m60 JOIN who w USING (team_id)
GROUP BY ALL HAVING count(*) >= 20
ORDER BY markout60_usd DESC;

-- name: q4_spread_by_minute
-- Q4. Top-of-book spread by minute (wall-clock minute, for the humans), AAPL.
--     Two-sided books only for the spread; one_sided_pct counts the others.
SELECT strftime(date_trunc('minute', ts) AT TIME ZONE 'America/Chicago', '%H:%M') AS minute_ct,
       min(t) AS first_t, count(*) AS snapshots,
       round(median(1e4 * spread / mid) FILTER (spread IS NOT NULL), 1) AS med_spread_bp,
       round(quantile_cont(1e4 * spread / mid, 0.9) FILTER (spread IS NOT NULL), 1) AS p90_spread_bp,
       round(100.0 * count(*) FILTER (spread IS NULL) / count(*), 0) AS one_sided_pct
FROM book WHERE symbol = 'AAPL'
GROUP BY ALL ORDER BY minute_ct;
