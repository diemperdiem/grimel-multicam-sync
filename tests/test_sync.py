import numpy as np
import pytest

from multicam_sync.sync import cross_correlate_offset


SAMPLE_RATE = 44100


def _make_signal(duration_s: float = 4.0, seed: int = 0) -> np.ndarray:
    """Mix of band-limited noise and a chirp — enough structure to correlate cleanly."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    chirp = np.sin(2 * np.pi * (200 + 300 * t) * t)
    noise = rng.standard_normal(n).astype(np.float32) * 0.3
    return (chirp + noise).astype(np.float32)


def test_zero_offset_when_identical():
    a = _make_signal()
    result = cross_correlate_offset(a, a.copy(), SAMPLE_RATE)
    assert result.offset_samples == 0
    assert abs(result.offset_seconds) < 1e-6


def test_positive_lag_means_b_ahead_of_a():
    """If b leads a in time, b's content shows up earlier than a's.

    Construct it so a is b delayed by `shift` samples. correlate(a, b)
    should peak at lag = +shift, which we report as 'b is ahead of a'.
    """
    shift = 1500
    base = _make_signal(duration_s=4.0, seed=1)
    a = np.concatenate([np.zeros(shift, dtype=np.float32), base])
    b = np.concatenate([base, np.zeros(shift, dtype=np.float32)])
    result = cross_correlate_offset(a, b, SAMPLE_RATE)
    assert result.offset_samples == shift
    assert result.offset_seconds == pytest.approx(shift / SAMPLE_RATE, abs=1e-6)


def test_negative_lag_means_b_behind_a():
    shift = 800
    base = _make_signal(duration_s=4.0, seed=2)
    # Flip: now b is the delayed one.
    a = np.concatenate([base, np.zeros(shift, dtype=np.float32)])
    b = np.concatenate([np.zeros(shift, dtype=np.float32), base])
    result = cross_correlate_offset(a, b, SAMPLE_RATE)
    assert result.offset_samples == -shift


def test_offset_recovered_within_tolerance_with_independent_noise():
    """Realistic case: two recordings of the same event with different mic noise."""
    rng_a = np.random.default_rng(10)
    rng_b = np.random.default_rng(11)
    n = int(4.0 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    shared = np.sin(2 * np.pi * 220 * t).astype(np.float32)

    shift = 2200
    a = shared + 0.1 * rng_a.standard_normal(n).astype(np.float32)
    a = np.concatenate([np.zeros(shift, dtype=np.float32), a])
    b = shared + 0.1 * rng_b.standard_normal(n).astype(np.float32)
    b = np.concatenate([b, np.zeros(shift, dtype=np.float32)])

    result = cross_correlate_offset(a, b, SAMPLE_RATE)
    # A pure tone is ambiguous by full periods; allow one period of slack.
    period_samples = SAMPLE_RATE / 220
    assert abs(result.offset_samples - shift) <= period_samples


def test_rejects_empty_input():
    with pytest.raises(ValueError):
        cross_correlate_offset(np.array([], dtype=np.float32),
                               np.array([1.0], dtype=np.float32),
                               SAMPLE_RATE)
