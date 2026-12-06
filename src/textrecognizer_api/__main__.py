"""Start the API: ``python -P -m textrecognizer_api``."""

import argparse
import os

import uvicorn

from textrecognizer.modes import MODES
from textrecognizer.runtime import threads_per_worker

from .app import ApiSettings, create_app

LOCAL_HOSTS = ("127.0.0.1", "localhost")
HOST_VARIABLE = "TEXTRECOGNIZER_API_HOST"  # passes --host to worker processes


def build_settings(host: str, mode: str | None = None) -> ApiSettings:
    """When listening locally, accept only requests addressed to a local name."""
    hosts = LOCAL_HOSTS if host in LOCAL_HOSTS else None
    if mode is None:  # ApiSettings then reads TEXTRECOGNIZER_MODE
        return ApiSettings(allowed_hosts=hosts)
    return ApiSettings(mode=mode, allowed_hosts=hosts)


def create_worker_app():
    """Create the app in a worker process, from the settings main() passed on."""
    return create_app(build_settings(os.environ[HOST_VARIABLE]))


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="textrecognizer_api", description="Start the text recognition API."
    )
    # Local connections only by default, because the API has no authentication.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--mode",
        choices=list(MODES),
        help="which models to use (default: TEXTRECOGNIZER_MODE, or the default mode)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes that each handle one image at a time (default: 1)",
    )
    args = parser.parse_args(arguments)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    options = {
        "host": args.host,
        "port": args.port,
        # Refuse new connections beyond this, so slow clients cannot pile up.
        "limit_concurrency": 32,
        "timeout_keep_alive": 5,
    }
    if args.workers == 1:
        uvicorn.run(create_app(build_settings(args.host, args.mode)), **options)
        return
    # Each worker process loads its own engine, so the settings go through the
    # environment, and the CPU threads are shared between the workers.
    os.environ[HOST_VARIABLE] = args.host
    if args.mode:
        os.environ["TEXTRECOGNIZER_MODE"] = args.mode
    os.environ.setdefault("TEXTRECOGNIZER_THREADS", str(threads_per_worker(args.workers)))
    uvicorn.run(
        "textrecognizer_api.__main__:create_worker_app",
        factory=True,
        workers=args.workers,
        **options,
    )


if __name__ == "__main__":
    main()
