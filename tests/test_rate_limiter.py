from app.services.security.rate_limiter import RateLimiter


def test_rate_limiter_allows_requests_within_limit():
    limiter = RateLimiter(max_requests=3, window_seconds=60)

    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is True


def test_rate_limiter_blocks_requests_over_limit():
    limiter = RateLimiter(max_requests=2, window_seconds=60)

    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is False


def test_rate_limiter_is_per_client():
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is False
    assert limiter.is_allowed("client-2") is True


def test_rate_limiter_reset():
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is False

    limiter.reset()

    assert limiter.is_allowed("client-1") is True


def test_rate_limiter_reports_retry_after_for_blocked_client():
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.is_allowed("client-1") is True
    assert 1 <= limiter.retry_after("client-1") <= 60


def test_rate_limiter_reports_zero_retry_after_when_client_is_allowed():
    limiter = RateLimiter(max_requests=2, window_seconds=60)

    assert limiter.retry_after("client-1") == 0
