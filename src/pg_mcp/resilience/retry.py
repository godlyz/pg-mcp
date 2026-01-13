"""带指数退避的重试工具。"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


def calculate_backoff_delay(
    attempt: int,
    *,
    initial_delay: float,
    backoff_factor: float,
) -> float:
    """计算指数退避延迟。"""
    if initial_delay <= 0:
        return 0.0
    return initial_delay * (backoff_factor ** max(attempt, 0))


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    initial_delay: float,
    backoff_factor: float,
    retry_on: tuple[type[Exception], ...],
    on_retry: Callable[[int, Exception, float], None] | None = None,
) -> T:
    """对异步操作进行指数退避重试。"""
    delay = max(0.0, initial_delay)

    for attempt in range(max_retries + 1):
        try:
            return await operation()
        except retry_on as exc:
            if attempt >= max_retries:
                raise
            if on_retry:
                on_retry(attempt + 1, exc, delay)
            if delay > 0:
                await asyncio.sleep(delay)
            delay = delay * backoff_factor if backoff_factor > 0 else delay

    raise RuntimeError("Retry loop exhausted without result")
