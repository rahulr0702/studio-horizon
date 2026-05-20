"""
run_api.py

FastAPI server entrypoint for STUDIO-Horizon.

Starts the ASGI server using uvicorn with configuration from
the canonical InfrastructureConfig.

Usage:
    # Default (0.0.0.0:8000)
    python run_api.py

    # Custom host/port
    python run_api.py --host 127.0.0.1 --port 9000

    # Development with hot-reload
    python run_api.py --reload

    # Production with explicit workers
    python run_api.py --workers 4
"""

from __future__ import annotations

import argparse
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="STUDIO-Horizon FastAPI server",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Bind address (default: HORIZON_API_HOST or 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (default: HORIZON_API_PORT or 8000)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        default=None,
        help="Enable auto-reload on code changes (development)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (production)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="info",
        choices=["debug", "info", "warning", "error", "critical"],
        help="Logging level (default: info)",
    )
    parser.add_argument(
        "--no-access-log",
        action="store_true",
        default=False,
        help="Disable uvicorn access log",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    from infrastructure.config import default_infra_config as cfg
    from infrastructure.database.models import create_db_engine, init_db

    # Ensure canonical storage directories exist
    cfg.ensure_directories()

    # Initialize database tables on startup
    import asyncio

    async def _init() -> None:
        engine = create_db_engine()
        await init_db(engine)
        await engine.dispose()

    asyncio.run(_init())

    # Initialize observability infrastructure
    from infrastructure.observability import init_observability
    init_observability(
        service_name=cfg.OTEL_SERVICE_NAME,
        otlp_endpoint=cfg.OTEL_EXPORTER_OTLP_ENDPOINT if cfg.TELEMETRY_ENABLED else None,
    )

    from api.app import create_app

    app = create_app()

    import uvicorn

    host = args.host or cfg.API_HOST
    port = args.port or cfg.API_PORT
    reload = args.reload if args.reload is not None else cfg.API_RELOAD
    workers = args.workers or 1
    log_level = args.log_level

    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,
        log_level=log_level,
        access_log=not args.no_access_log,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
