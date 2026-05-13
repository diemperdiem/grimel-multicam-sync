import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

TARGET_SAMPLE_RATE = 44100


class AudioExtractionError(Exception):
    """Raised when ffmpeg fails to extract audio from a video file."""


def _ensure_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioExtractionError(
            "ffmpeg not found on PATH. Install ffmpeg and ensure it is reachable."
        )
    return ffmpeg


def extract_audio(video_path: Path, out_dir: Path) -> Path:
    """Extract mono 44.1kHz PCM audio from a video into a temporary wav file.

    Returns the path to the generated wav. Caller owns cleanup of out_dir.
    """
    ffmpeg = _ensure_ffmpeg()
    out_path = out_dir / f"{video_path.stem}.wav"
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(TARGET_SAMPLE_RATE),
        "-sample_fmt", "s16",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise AudioExtractionError(
            f"ffmpeg failed for {video_path.name} (exit {result.returncode}):\n"
            f"{result.stderr.strip()}"
        )
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise AudioExtractionError(
            f"ffmpeg produced no audio output for {video_path.name}. "
            f"The file may have no audio track."
        )
    return out_path


def load_wav_mono(wav_path: Path) -> tuple[int, np.ndarray]:
    """Load a wav file as float32 mono. Returns (sample_rate, samples)."""
    sample_rate, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32)
    max_abs = np.max(np.abs(data))
    if max_abs > 0:
        data /= max_abs
    return sample_rate, data


def extract_and_load(video_path: Path) -> tuple[int, np.ndarray]:
    """Extract audio from a video and return (sample_rate, mono float32 samples)."""
    with tempfile.TemporaryDirectory(prefix="multicam_sync_") as tmp:
        wav = extract_audio(video_path, Path(tmp))
        return load_wav_mono(wav)
