# SPDX-License-Identifier: Apache-2.0
"""Competition cache pre-warming (ai_race).

When VLLM_WARMUP_TRACE points at a trace .jsonl, a background task replays
every prompt in it (max_tokens=1) against this server as soon as it starts
listening, deepest conversation turns first so the earliest turns' GDN state
snapshots are freshest in the prefix-cache LRU. The /health endpoint reports
503 until the warmup finishes, so orchestrators that gate on health wait for
a warm cache.

Env vars:
    VLLM_WARMUP_TRACE        path to trace .jsonl (absent/empty = disabled)
    VLLM_WARMUP_CONCURRENCY  parallel warmup requests (default 4)
"""

import asyncio
import json
import os
import time

from vllm.logger import init_logger

logger = init_logger(__name__)

_done = asyncio.Event()
_started = False


def enabled() -> bool:
    return bool(os.environ.get("VLLM_WARMUP_TRACE"))


def is_done() -> bool:
    return not enabled() or _done.is_set()


async def _post(session, url: str, body: dict, sem: asyncio.Semaphore):
    async with sem:
        async with session.post(url, json=body) as resp:
            await resp.read()
            if resp.status != 200:
                logger.warning("warmup request failed: HTTP %s", resp.status)


async def _run(port: int) -> None:
    import aiohttp

    trace_path = os.environ["VLLM_WARMUP_TRACE"]
    concurrency = int(os.environ.get("VLLM_WARMUP_CONCURRENCY", "4"))
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    rows = [json.loads(line) for line in open(trace_path)]
    for row in rows:
        row["body"]["max_tokens"] = 1
        row["body"]["stream"] = False
    # Deepest turns first; within the trace, message count identifies the turn.
    turns = sorted({len(r["body"]["messages"]) for r in rows}, reverse=True)

    t0 = time.monotonic()
    timeout = aiohttp.ClientTimeout(total=600)
    sem = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Wait for the server socket to accept requests.
        while True:
            try:
                async with session.get(
                    f"http://127.0.0.1:{port}/v1/models"
                ) as resp:
                    if resp.status == 200:
                        break
            except aiohttp.ClientError:
                pass
            await asyncio.sleep(1.0)

        for turn in turns:
            batch = [r for r in rows if len(r["body"]["messages"]) == turn]
            t = time.monotonic()
            await asyncio.gather(
                *[_post(session, url, r["body"], sem) for r in batch]
            )
            logger.info(
                "warmup: turn with %d msgs: %d prompts in %.1fs",
                turn, len(batch), time.monotonic() - t,
            )
    logger.info("warmup complete in %.1fs", time.monotonic() - t0)


async def _run_guarded(port: int) -> None:
    try:
        await _run(port)
    except Exception:
        logger.exception("trace warmup failed; serving anyway")
    finally:
        _done.set()


def maybe_start(port: int) -> None:
    """Spawn the warmup task once (call from the API server startup path)."""
    global _started
    if not enabled() or _started:
        return
    _started = True
    logger.info(
        "trace warmup enabled: %s", os.environ["VLLM_WARMUP_TRACE"]
    )
    asyncio.get_running_loop().create_task(_run_guarded(port))
