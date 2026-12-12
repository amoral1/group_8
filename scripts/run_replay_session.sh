#!/usr/bin/env bash
# Replay a recorded session through the course's scripts/replay_session.py (a fake exchange on localhost) and run the REAL bot
# against it, in real time, so the bot's own log shows how it behaved through the scenario events.
#   scripts/run_replay_session.sh REPO TAPE OUTDIR [SPEED]
# The fake exchange sends the tape's messages and ignores everything the bot sends: no acks, no fills, no rejects. So the log shows
# decisions (events heard, orders built, orders the gate dropped), not fills. The tape is served as recorded (speed 1 by default, so the
# bot's 15 s timers mean what they meant on the day); a 12 s pad of one duplicate book snapshot at the start gives the bot time to connect.
set -u
REPO="$1"; TAPE="$2"; OUT="$3"; SPEED="${4:-1}"
PKG="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$OUT"
PORT=8765
( cd "$REPO" && PYTHONPATH="$REPO/engine:$REPO" python3 scripts/replay_session.py "$TAPE" --speed "$SPEED" --port "$PORT" ) > "$OUT/replay_server.log" 2>&1 &
SRV=$!
sleep 1
( cd "$PKG" && PYTHONPATH="$PKG:$REPO/engine:$REPO" TEAM_ID=group_8_trader_1 EXCHANGE_URL="ws://localhost:$PORT" ARENA_TOKEN=local-replay-only \
  python3 -m team.trader ) > "$OUT/bot.log" 2>&1 &
BOT=$!
while kill -0 "$SRV" 2>/dev/null && ! grep -q "replay finished" "$OUT/replay_server.log"; do sleep 5; done
sleep 5; kill "$BOT" "$SRV" 2>/dev/null; wait 2>/dev/null
echo "done: $OUT/bot.log ($(wc -l < "$OUT/bot.log") lines)"
