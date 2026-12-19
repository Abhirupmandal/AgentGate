from __future__ import annotations

import pytest

from app.api.rate_limit import SlidingWindowLimiter, parse_rate_limit


def test_parse_rate_limit() -> None:
    assert parse_rate_limit("60/10") == (60, 10.0)
    assert parse_rate_limit("5 / 2.5") == (5, 2.5)


@pytest.mark.parametrize("text", ["", "60", "60/", "abc/10", "0/10", "10/0", "10/-1", "a/b/c"])
def test_parse_rate_limit_rejects_bad_input(text: str) -> None:
    with pytest.raises(ValueError):
        parse_rate_limit(text)


def test_limiter_allows_up_to_limit_then_denies() -> None:
    now = [100.0]
    limiter = SlidingWindowLimiter(2, 10.0, clock=lambda: now[0])
    assert limiter.allow("k") == (True, 0)
    now[0] = 101.0
    assert limiter.allow("k") == (True, 0)
    allowed, retry_after = limiter.allow("k")
    assert allowed is False
    assert retry_after == 9  # oldest hit at 100 expires at 110, now is 101


def test_limiter_window_slides() -> None:
    now = [0.0]
    limiter = SlidingWindowLimiter(1, 10.0, clock=lambda: now[0])
    assert limiter.allow("k") == (True, 0)
    now[0] = 9.999
    assert limiter.allow("k")[0] is False
    now[0] = 10.0
    assert limiter.allow("k") == (True, 0)


def test_limiter_keys_are_independent() -> None:
    limiter = SlidingWindowLimiter(1, 10.0, clock=lambda: 0.0)
    assert limiter.allow("a")[0] is True
    assert limiter.allow("b")[0] is True
    assert limiter.allow("a")[0] is False


def test_limiter_retry_after_is_positive_int() -> None:
    now = [0.0]
    limiter = SlidingWindowLimiter(1, 10.0, clock=lambda: now[0])
    limiter.allow("k")
    now[0] = 9.5
    allowed, retry_after = limiter.allow("k")
    assert allowed is False
    assert isinstance(retry_after, int)
    assert retry_after >= 1


@pytest.mark.parametrize(("limit", "window"), [(0, 1.0), (1, 0.0), (-1, 1.0), (1, -1.0)])
def test_limiter_rejects_bad_constructor_values(limit: int, window: float) -> None:
    with pytest.raises(ValueError):
        SlidingWindowLimiter(limit, window)
