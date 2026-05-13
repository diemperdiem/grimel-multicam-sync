from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate


@dataclass(frozen=True)
class SyncResult:
    """Result of aligning signal `b` against reference `a`.

    `offset_seconds > 0` means `b` is AHEAD of `a` (started earlier in
    wall-clock time, so its content appears at an earlier sample index
    relative to `a`). `offset_seconds < 0` means `b` is BEHIND `a`.
    """
    offset_samples: int
    offset_seconds: float
    peak_correlation: float
    sample_rate: int


def cross_correlate_offset(
    a: np.ndarray,
    b: np.ndarray,
    sample_rate: int,
) -> SyncResult:
    """Find the temporal offset between two mono signals via cross-correlation.

    Uses FFT-based correlation in 'full' mode. The peak lag k in
    correlate(a, b) satisfies a[n] ≈ b[n - k], so a positive k means
    b appears in a's stream shifted by +k samples — i.e. b leads a
    (b's content is reached earlier when scanning a's timeline).
    """
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Inputs must be 1-D mono signals.")
    if a.size == 0 or b.size == 0:
        raise ValueError("Inputs must be non-empty.")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")

    a = a.astype(np.float32, copy=False)
    b = b.astype(np.float32, copy=False)

    corr = correlate(a, b, mode="full", method="fft")
    peak_idx = int(np.argmax(np.abs(corr)))
    lag = peak_idx - (b.size - 1)

    # Normalize the peak so the magnitude is comparable across runs.
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    peak = float(corr[peak_idx]) / norm if norm > 0 else 0.0

    return SyncResult(
        offset_samples=lag,
        offset_seconds=lag / sample_rate,
        peak_correlation=peak,
        sample_rate=sample_rate,
    )
