"""Run the UI and stop its callback after each test."""

import asyncio

from contextlib import asynccontextmanager

from textual.widgets import TabbedContent


async def idle() -> None:
    await asyncio.Future()


@asynccontextmanager
async def run_ui(ui):
    try:
        async with asyncio.timeout(10), ui.run_test() as pilot:
            yield pilot
    finally:
        await ui.wait_for_callback()


async def select_tab(ui, pilot, name: str) -> None:
    tabs = ui.query_one(TabbedContent)
    assert await pilot.click(tabs.get_tab(f"tab-{name}"))
    await pilot.pause()
    assert tabs.active == f"tab-{name}"


async def join_callback(ui) -> None:
    await asyncio.to_thread(ui.callback_thread.join, 5)
    assert not ui.callback_thread.is_alive()
