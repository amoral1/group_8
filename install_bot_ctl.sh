mkdir -p scripts logs
cat > scripts/bot_ctl.sh <<'BOTCTL'
#!/usr/bin/env bash
# usage: WEEK=5 scripts/bot_ctl.sh start [BOT_ID]   |   scripts/bot_ctl.sh stop|status
# Each week logs to logs/live_week<WEEK>.log. start REQUIRES WEEK; status/stop follow the file start chose.
set -u
cd "$(dirname "$0")/.."
ACTION="${1:-status}"
BOT="${2:-group_8_trader_1}"
STATE="logs/.current_log"      # start records which log it is writing; status reads it back
PROBE="logs/port_probe.log"
mkdir -p logs
if [ "$ACTION" = "start" ]; then
  case "${WEEK:-}" in
    ''|*[!0-9]*) echo "set the week: WEEK=5 scripts/bot_ctl.sh start"; exit 1 ;;
  esac
  LOG="logs/live_week${WEEK}.log"
  echo "$LOG" > "$STATE"
else
  LOG="$(cat "$STATE" 2>/dev/null || ls -t logs/live_week*.log 2>/dev/null | head -n 1)"
fi

bots()  { pgrep -f "^python.* -m team.trader" | wc -l; }
loops() { pgrep -f "while true; do make trader" | wc -l; }

case "$ACTION" in
  start)
    if [ -z "${ARENA_TOKEN:-}" ] || [ -z "${EXCHANGE_URL:-}" ]; then
      echo "ARENA_TOKEN / EXCHANGE_URL not set -- check the Codespaces secrets"; exit 1
    fi
    if [ "$(loops)" -gt 0 ] || [ "$(bots)" -gt 0 ]; then
      echo "already running -- run '$0 stop' first (never run two copies)"; exit 1
    fi
    nohup setsid bash -c "while true; do make trader BOT=$BOT; echo 'restarting in 3s'; sleep 3; done" >> "$LOG" 2>&1 &
    # probe: logs UTC and CDT every 10 s -- timestamped proof of venue state
    nohup setsid python3 - >> "$PROBE" 2>&1 <<'PY' &
import asyncio, os, time, datetime as d
import websockets
URL = os.environ.get("EXCHANGE_URL", "wss://feed.algoarena-st.duckdns.org")

async def probe():                      # a real websocket handshake, not just TCP
    try:
        async with websockets.connect(URL, open_timeout=8):
            return "OPEN"
    except Exception as e:
        return "closed (" + type(e).__name__ + ")"

while True:
    s = asyncio.run(probe())
    u = d.datetime.now(d.timezone.utc); c = u - d.timedelta(hours=5)
    print(f"{u:%H:%M:%SZ} / {c:%H:%M:%S} CDT  {URL} {s}", flush=True)
    time.sleep(10)
PY
    echo "logging to $LOG"; sleep 2; "$0" status ;;
  stop)
    pkill -f "while true; do make trader"
    pkill -f "python -m team.trader"
    pkill -f "port_probe" 2>/dev/null
    pkill -f "python3 -$" 2>/dev/null
    sleep 1; "$0" status ;;
  status)
    echo "log file      : ${LOG:-none}"
    echo "bot processes : $(bots)   (want 1 while running)"
    echo "restart loops : $(loops)  (want 1 while running)"
    echo "--- last probe:";  tail -n 2 "$PROBE" 2>/dev/null || echo "(no probe log)"
    echo "--- last bot log:"; grep -E "Connected|Could not reach|FALLBACK|EVENT|ORDER|FILL" "$LOG" 2>/dev/null | tail -n 4 ;;
  *) echo "usage: $0 start|stop|status [BOT_ID]"; exit 2 ;;
esac
BOTCTL
chmod +x scripts/bot_ctl.sh && bash -n scripts/bot_ctl.sh && echo bot_ctl-installed
