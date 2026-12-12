# Changelog

Format: [Keep a Changelog](https://keepachangelog.com), versions follow MAJOR.MINOR.PATCH.

## [1.1.0] - 2026-12-11

### Added
- `NEWS_VETO` flag (OFF by default): skip a headline when the word list and a confident classifier disagree on direction; the OFF path is unchanged and tested.
- `team/guard.py` `SessionGuard`: the session kill switch, called first in `MyTrader.on_tick`. Per-symbol position cap, gross-notional cap, and a daily-loss stop that flattens then latches (returns `None` for the rest of the session). `SESSION_GUARD=off` disables it.
- `tests/test_guard.py`, `tests/test_runbook.py`: guard maths, latch, failure injection, async, simulator integration, determinism, run-book regressions.
- `RUNBOOK.md`, `scripts/risk_report.py`, `artifacts/` (one integrated offline run and its risk-adjusted table).
- CI: coverage floor (`--cov=team --cov-fail-under=70`) and the offline `python -m sim.session` smoke; `.coveragerc`.

### Changed
- `MyTrader.on_tick` now catches an exception from the strategy, logs it, counts it in `tick_errors` and returns `None` (one bad tick no longer costs the session).

## [1.1.1] - 2026-12-11

### Fixed
- `tests/test_ops.py::test_learner_survives_a_new_symbol` expected 400 samples from 400 ticks; the first tick has no previous mark so 399 is correct. It only ran where the week-8 history cache exists, so CI skipped it.
