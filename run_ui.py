#!/usr/bin/env python3
"""Launch the SPERR Media & IR Sequence Compression Web UI."""
from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from sperr_ui.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SPERR Media & IR Sequence Compression UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    app = create_app(repo_root=repo_root)
    print(f"Starting SPERR Media UI at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()