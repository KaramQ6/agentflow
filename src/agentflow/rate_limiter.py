"""Rate limiting for LLM API calls."""

from __future__ import annotations

import asyncio
import time
from collections import deque


class RateLimiter:
    """Async rate limiter enforcing RPM and concurrency limits.

    Uses a sliding-window counter for requests-per-minute and an
    asyncio.Semaphore for max-concurrent requests.

    Args:
        requests_per_minute: Maximum requests allowed per 60-second window.
        max_concurrent: Maximum simultaneous in-flight requests (default 10).

    Usage:
        limiter = RateLimiter(requests_per_minute=60, max_concurrent=5)
        llm = LLM(model="gpt-4o", rate_limiter=limiter)

        # Or use directly as an async context manager:
        async with limiter:
            result = await some_api_call()
    """

    def __init__(self, requests_per_minute: int, max_concurrent: int = 10):
        if requests_per_minute < 1 or max_concurrent < 1:
            raise ValueError("requests_per_minute and max_concurrent must be at least 1")
        self._rpm = requests_per_minute
        self._semaphore = asyncio.Semaphore(max_concurrent)
        # Track timestamps of recent requests within the 60s window
        self._request_times: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a request slot is available, then acquire it."""
        await self._semaphore.acquire()
        try:
            await self._wait_for_window()
        except BaseException:
            self._semaphore.release()
            raise

    def release(self) -> None:
        """Release the concurrency slot."""
        self._semaphore.release()

    async def _wait_for_window(self) -> None:
        """Block until we are below the RPM limit, then record the request.

        The check-and-record happens atomically under the lock; the lock is
        released during ``asyncio.sleep`` so other callers can make progress.
        Looping (rather than sleeping once) prevents a burst of waiters that
        woke together from all admitting themselves past the limit.
        """
        while True:
            async with self._lock:
                now = time.monotonic()
                window_start = now - 60.0

                # Drop requests older than the 60s window
                while self._request_times and self._request_times[0] < window_start:
                    self._request_times.popleft()

                if len(self._request_times) < self._rpm:
                    self._request_times.append(now)
                    return

                # Remaining time until the oldest request leaves the window
                sleep_for = 60.0 - (now - self._request_times[0]) + 0.01

            await asyncio.sleep(sleep_for)

    async def __aenter__(self) -> RateLimiter:
        await self.acquire()
        return self

    async def __aexit__(self, *_: object) -> None:
        self.release()
