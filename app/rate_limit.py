from collections import deque
from threading import Lock
from time import monotonic


class RateLimiter:
    """Thread-safe, process-local sliding-window request limiter."""

    def __init__(
        self,
        per_minute=10,
        per_day=200,
        clock=monotonic,
    ):
        if per_minute < 1 or per_day < 1:
            raise ValueError("Rate limits must be positive")

        self.per_minute = per_minute
        self.per_day = per_day
        self._clock = clock
        self._requests = deque()
        self._lock = Lock()

    def allow(self):
        with self._lock:
            now = self._clock()

            while (
                self._requests
                and now - self._requests[0] >= 86400
            ):
                self._requests.popleft()

            if len(self._requests) >= self.per_day:
                return False

            recent = sum(
                now - timestamp < 60
                for timestamp in self._requests
            )

            if recent >= self.per_minute:
                return False

            self._requests.append(now)
            return True
