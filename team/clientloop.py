import asyncio, logging, random
import websockets

log = logging.getLogger("client")


def handle(raw) -> None:
    ...                                   # your processing; keep it fast


async def consume(url: str, max_connects: int | None = None) -> None:
    delay, connects = 1.0, 0
    while max_connects is None or connects < max_connects:
        connects += 1
        try:
            async with websockets.connect(url, open_timeout=10) as ws:
                log.info("connected %s", url)
                delay = 1.0                       # healthy connection: reset the backoff
                async for raw in ws:
                    try:
                        handle(raw)
                    except Exception:
                        log.exception("handle() raised; dropping this message")
            log.info("server closed the connection cleanly")
        except websockets.exceptions.InvalidURI:
            raise                                 # a bad URL never fixes itself: don't retry
        except (websockets.exceptions.ConnectionClosed,
                websockets.exceptions.InvalidHandshake,
                asyncio.TimeoutError, OSError) as e:
            log.warning("connection problem: %s: %s", type(e).__name__, e)
        await asyncio.sleep(delay + random.uniform(0, delay / 2))   # jitter
        delay = min(delay * 2, 30.0)