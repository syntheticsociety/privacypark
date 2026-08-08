"""Small utils for scheduling coroutines onto the UI's event loop."""

import asyncio

from collections.abc import Coroutine
from typing import Any


async def dispatch(loop: asyncio.AbstractEventLoop, coro: Coroutine[Any, Any, None]) -> None:
    """Run a coroutine `coro` on `loop` and wait for it, propagating whatever it raises."""
    await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))
