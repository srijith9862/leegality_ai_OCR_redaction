"""Start the API: ``python -P -m textrecognizer_api``."""

import argparse

import uvicorn

from .app import ApiSettings, create_app

LOCAL_HOSTS = ("127.0.0.1", "localhost")


def build_settings(host: str) -> ApiSettings:
    """When listening locally, accept only requests addressed to a local name."""
    return ApiSettings(allowed_hosts=LOCAL_HOSTS if host in LOCAL_HOSTS else None)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="textrecognizer_api", description="Start the text recognition API."
    )
    # Local connections only by default, because the API has no authentication.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(arguments)
    uvicorn.run(
        create_app(build_settings(args.host)),
        host=args.host,
        port=args.port,
        # Refuse new connections beyond this, so slow clients cannot pile up.
        limit_concurrency=32,
        timeout_keep_alive=5,
    )


if __name__ == "__main__":
    main()
