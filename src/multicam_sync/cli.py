import argparse
import sys
from pathlib import Path

from multicam_sync import __version__
from multicam_sync.audio import AudioExtractionError, extract_and_load
from multicam_sync.io import InputError, validate_video_path
from multicam_sync.sync import cross_correlate_offset


def _format_offset(reference: Path, target: Path, offset_seconds: float) -> str:
    if abs(offset_seconds) < 1e-3:
        return f"Offset detected: {target.name} is aligned with {reference.name} (<1ms)"
    direction = "AHEAD of" if offset_seconds > 0 else "BEHIND"
    return (
        f"Offset detected: {target.name} is "
        f"{abs(offset_seconds):.3f}s {direction} {reference.name}"
    )


def _cmd_sync(args: argparse.Namespace) -> int:
    try:
        ref_path = validate_video_path(args.reference)
        tgt_path = validate_video_path(args.target)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        sr_a, samples_a = extract_and_load(ref_path)
        sr_b, samples_b = extract_and_load(tgt_path)
    except AudioExtractionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    if sr_a != sr_b:
        # Both extractions force -ar 44100, so this is a sanity check, not a hot path.
        print(
            f"error: sample rate mismatch after extraction "
            f"({sr_a} vs {sr_b}). Re-run with the same ffmpeg build.",
            file=sys.stderr,
        )
        return 4

    result = cross_correlate_offset(samples_a, samples_b, sr_a)
    print(_format_offset(ref_path, tgt_path, result.offset_seconds))
    if args.verbose:
        print(
            f"  lag_samples={result.offset_samples} "
            f"peak_corr={result.peak_correlation:.4f} "
            f"sample_rate={result.sample_rate}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="multicam_sync",
        description="Temporal alignment of multi-camera video via audio cross-correlation.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sync = sub.add_parser("sync", help="Detect offset between two video files.")
    sync.add_argument("reference", help="Reference video file (anchor).")
    sync.add_argument("target", help="Target video file whose offset is reported.")
    sync.add_argument("-v", "--verbose", action="store_true", help="Print correlation diagnostics.")
    sync.set_defaults(func=_cmd_sync)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
