import unittest
from concurrent.futures import ThreadPoolExecutor

from app.rate_limit import RateLimiter


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class RateLimiterTests(unittest.TestCase):

    def setUp(self):
        self.clock = FakeClock()

    def make_limiter(self, minute=10, day=200):
        return RateLimiter(
            per_minute=minute,
            per_day=day,
            clock=self.clock,
        )

    def test_first_request_allowed(self):
        self.assertTrue(self.make_limiter().allow())

    def test_minute_quota(self):
        limiter = self.make_limiter()

        for _ in range(10):
            self.assertTrue(limiter.allow())

        self.assertFalse(limiter.allow())

    def test_minute_expiration(self):
        limiter = self.make_limiter(minute=1)

        self.assertTrue(limiter.allow())

        self.clock.advance(59)
        self.assertFalse(limiter.allow())

        self.clock.advance(1)
        self.assertTrue(limiter.allow())

    def test_daily_quota(self):
        limiter = self.make_limiter()

        for _ in range(20):
            for _ in range(10):
                self.assertTrue(limiter.allow())

            self.clock.advance(60)

        self.assertFalse(limiter.allow())

    def test_daily_expiration(self):
        limiter = self.make_limiter(minute=10, day=1)

        self.assertTrue(limiter.allow())

        self.clock.advance(86399)
        self.assertFalse(limiter.allow())

        self.clock.advance(1)
        self.assertTrue(limiter.allow())

    def test_rejected_requests_do_not_consume_quota(self):
        limiter = self.make_limiter(minute=1, day=2)

        self.assertTrue(limiter.allow())

        for _ in range(100):
            self.assertFalse(limiter.allow())

        self.clock.advance(60)

        self.assertTrue(limiter.allow())
        self.assertFalse(limiter.allow())

    def test_concurrent_minute_quota(self):
        limiter = self.make_limiter()

        with ThreadPoolExecutor(max_workers=20) as pool:
            results = list(
                pool.map(lambda _: limiter.allow(), range(50))
            )

        self.assertEqual(sum(results), 10)

    def test_concurrent_daily_quota(self):
        limiter = self.make_limiter(minute=10, day=5)

        with ThreadPoolExecutor(max_workers=20) as pool:
            results = list(
                pool.map(lambda _: limiter.allow(), range(50))
            )

        self.assertEqual(sum(results), 5)

    def test_invalid_configuration(self):
        for minute, day in [(0, 200), (10, 0), (-1, 200)]:
            with self.subTest(minute=minute, day=day):
                with self.assertRaises(ValueError):
                    self.make_limiter(minute, day)

    def test_independent_instances(self):
        first = self.make_limiter(minute=1)
        second = self.make_limiter(minute=1)

        self.assertTrue(first.allow())
        self.assertFalse(first.allow())
        self.assertTrue(second.allow())


if __name__ == "__main__":
    unittest.main()
