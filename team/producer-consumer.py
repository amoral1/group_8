import asyncio
import random
import time

SENTINEL = None          # one per consumer tells it "no more ticks"


async def producer(queue: asyncio.Queue, n_ticks: int, n_consumers: int, stats: dict) -> None:
    rng = random.Random(0)
    for seq in range(n_ticks):
        tick = {"seq": seq, "price": 100 + rng.random()}
        await queue.put(tick)                       # waits here when the queue is full (backpressure)
        stats["produced"] += 1
        stats["peak_depth"] = max(stats["peak_depth"], queue.qsize())
    for _ in range(n_consumers):
        await queue.put(SENTINEL)                   # clean shutdown: one sentinel per consumer


async def consumer(queue: asyncio.Queue, seen: list) -> None:
    while True:
        tick = await queue.get()
        if tick is SENTINEL:
            return
        await asyncio.sleep(0)                      # stand-in for real work: yields to the loop
        seen.append(tick["seq"])


async def _run(n_consumers: int, n_ticks: int, maxsize: int) -> dict:
    queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
    stats = {"produced": 0, "peak_depth": 0}
    seen: list[int] = []                            # every consumer appends the seq it processed

    t0 = time.perf_counter()
    await asyncio.gather(
        producer(queue, n_ticks, n_consumers, stats),
        *(consumer(queue, seen) for _ in range(n_consumers)),
    )
    elapsed = time.perf_counter() - t0

    # Nothing lost, nothing processed twice: every seq 0..n-1 seen exactly once.
    assert stats["produced"] == n_ticks, "producer sent the wrong number of ticks"
    assert len(seen) == n_ticks, f"lost or extra ticks: {len(seen)} != {n_ticks}"
    assert sorted(seen) == list(range(n_ticks)), "a tick was lost or processed twice"
    assert queue.empty(), "queue not drained"

    return {"produced": stats["produced"], "consumed": len(seen), "elapsed_s": elapsed,
            "peak_depth": stats["peak_depth"]}


async def main(n_consumers: int = 3, n_ticks: int = 1000) -> dict:
    """Run the pipeline; return {"produced": int, "consumed": int, "elapsed_s": float}."""
    r = await _run(n_consumers, n_ticks, maxsize=100)
    return {k: r[k] for k in ("produced", "consumed", "elapsed_s")}


if __name__ == "__main__":
    print(f"{'maxsize':>8} {'ticks/s':>10} {'peak depth':>11} {'elapsed':>9}")
    for ms in (1, 10_000):
        r = asyncio.run(_run(n_consumers=3, n_ticks=100_000, maxsize=ms))
        print(f"{ms:>8} {r['consumed']/r['elapsed_s']:>10,.0f} {r['peak_depth']:>11} {r['elapsed_s']:>8.2f}s")