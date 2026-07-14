"""Command-line entry point for the joystick replay."""

from __future__ import annotations

import argparse
from pathlib import Path
import threading
import webbrowser

from .config import BANDS, DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR, SUBJECT_INFO
from .data import SubjectRepository


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay continuous joystick behavior with aligned ECoG activity."
    )
    parser.add_argument(
        "--subject",
        type=str.upper,
        choices=tuple(SUBJECT_INFO),
        default="FP",
        help="participant shown at launch (default: FP)",
    )
    parser.add_argument(
        "--segment",
        default="full",
        help="initial view: full or epoch:N (default: full)",
    )
    parser.add_argument(
        "--band",
        choices=tuple(BANDS),
        default="high_gamma",
        help="initial spectral activity view (default: high_gamma)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--prepare-cache",
        action="store_true",
        help="process all available participants, validate them, then exit",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="directory containing *_joystick.mat files",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="directory for reproducible processed caches",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repository = SubjectRepository(data_dir=args.data_dir, cache_dir=args.cache_dir)

    if args.prepare_cache:
        subjects = repository.available_subjects()
        if not subjects:
            raise SystemExit(f"No joystick MAT files found in {repository.data_dir}")
        print(f"Preparing {len(subjects)} participant caches in {repository.cache_dir} …")
        for subject in subjects:
            data = repository.load(subject)
            print(
                f"  {subject}: {data.duration_s:.2f} s, {data.n_channels} electrodes, "
                f"{len(data.epochs)} tracking epochs"
            )
        print("Cache preparation and validation complete.")
        return 0

    from .app import create_app

    app = create_app(
        repository=repository,
        initial_subject=args.subject,
        initial_segment=args.segment,
        initial_band=args.band,
    )
    address = f"http://{args.host}:{args.port}"
    print(f"Joystick ECoG replay: {address}")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(address)).start()
    app.run(host=args.host, port=args.port, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
