#!/usr/bin/env python3
"""Launch the native PySide6 desktop GUI for wesperr (SPERR Media & IR Sequence Lab)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_desktop_ui.py",
        description="Launch the native PySide6 SPERR Media & IR Sequence Lab desktop GUI.",
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=None,
        help="Optional video file, image folder, or .seq file to inspect on launch.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Optional override directory for saved SPERR runs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.source is not None and not args.source.exists():
        print(f"Error: Source path does not exist: {args.source}", file=sys.stderr)
        return 2

    from PySide6.QtWidgets import QApplication

    from sperr_ui.desktop.main_window import MainWindow

    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0] if sys.argv else "wesperr-desktop"])
    app.setApplicationName("wesperr SPERR Desktop Lab")

    repo_root = Path(__file__).resolve().parent
    window = MainWindow(
        repo_root=repo_root,
        initial_source=args.source,
        runs_dir_override=args.runs_dir,
    )
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())