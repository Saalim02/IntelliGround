import math
import time
from collections import defaultdict
from threading import Lock


# Maximum requests allowed during the configured window.
RATE_LIMIT_REQUESTS = 20
RATE_LIMIT_WINDOW_SECONDS = 60


class RateLimiter:
    """
    Simple in-memory fixed-window rate limiter.

    This protects a single backend instance from request abuse.
    For a multi-instance deployment, this should be replaced
    with a shared store such as Redis.
    """

    def __init__(
        self,
        max_requests: int = RATE_LIMIT_REQUESTS,
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    ):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests = defaultdict(list)
        self._lock = Lock()

    def is_allowed(self, client_id: str) -> bool:
        now = time.monotonic()

        with self._lock:
            timestamps = self._pruned_timestamps(client_id, now)

            if len(timestamps) >= self.max_requests:
                return False

            timestamps.append(now)
            return True

    def retry_after(self, client_id: str) -> int:
        """Return the number of seconds until this client can retry.

        The value is calculated from the oldest request still occupying the
        fixed window. Returning a concrete value lets clients show a useful
        message and avoids encouraging immediate retry loops.
        """
        now = time.monotonic()

        with self._lock:
            timestamps = self._pruned_timestamps(client_id, now)
            if len(timestamps) < self.max_requests:
                return 0

            remaining = self.window_seconds - (now - timestamps[0])
            return max(1, math.ceil(remaining))

    def _pruned_timestamps(self, client_id: str, now: float) -> list[float]:
        timestamps = self._requests[client_id]
        cutoff = now - self.window_seconds
        pruned = [timestamp for timestamp in timestamps if timestamp > cutoff]
        self._requests[client_id] = pruned
        return pruned

    def reset(self) -> None:
        """Clear all tracked clients. Useful for tests."""
        with self._lock:
            self._requests.clear()


rate_limiter = RateLimiter()
