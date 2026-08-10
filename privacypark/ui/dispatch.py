"""Small utils for scheduling coroutines onto the UI's event loop."""

import asyncio

from collections.abc import Coroutine
from typing import Any


async def dispatch(
    loop: asyncio.AbstractEventLoop, coro: Coroutine[Any, Any, None], *, timeout: float | None = None
) -> bool:
    """Run a coroutine `coro` on `loop` and wait for it, propagating whatever it raises."""
    try:
        scheduled = asyncio.run_coroutine_threadsafe(coro, loop)
    except RuntimeError:
        coro.close()
        return False
    try:
        await asyncio.wait_for(asyncio.wrap_future(scheduled), timeout)
    except TimeoutError:
        return False
    return True
