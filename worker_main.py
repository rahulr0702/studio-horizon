"""
worker_main.py

Celery worker entrypoint for STUDIO-Horizon.

Starts a Celery worker process configured for one or more pipeline queues.
Designed for both development and production deployment.

Usage:
    # Default worker (all queues)
    python worker_main.py

    # Specific queues
    python worker_main.py --queues horizon.rendering,horizon.export

    # GPU-enabled rendering worker
    python worker_main.py --queues horizon.gpu.rendering --concurrency 2

    # With custom concurrency and log level
    python worker_main.py --concurrency 4 --loglevel DEBUG
"""

from __future__ import annotations

import argparse
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="STUDIO-Horizon Celery worker",
    )
    parser.add_argument(
        "--queues",
        type=str,
        default=None,
        help=(
            "Comma-separated list of queues to consume "
            "(default: all configured queues)"
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Number of worker processes (default: CPU count)",
    )
    parser.add_argument(
        "--loglevel",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: INFO)",
    )
    parser.add_argument(
        "--hostname",
        type=str,
        default=None,
        help="Custom worker hostname for queue monitoring",
    )
    parser.add_argument(
        "--pool",
        type=str,
        default="prefork",
        choices=["prefork", "solo", "gevent", "eventlet", "threads", "processes"],
        help="Pool implementation (default: prefork)",
    )
    parser.add_argument(
        "--without-heartbeat",
        action="store_true",
        default=False,
        help="Disable worker heartbeat (production tuning)",
    )
    parser.add_argument(
        "--without-gossip",
        action="store_true",
        default=False,
        help="Disable gossip protocol (production tuning)",
    )
    parser.add_argument(
        "--without-mingle",
        action="store_true",
        default=False,
        help="Disable mingle synchronization (production tuning)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    from infrastructure.config import default_infra_config as cfg
    from infrastructure.database.models import create_db_engine, init_db
    from infrastructure.observability import init_observability

    init_observability(
        service_name=cfg.OTEL_SERVICE_NAME,
        otlp_endpoint=cfg.OTEL_EXPORTER_OTLP_ENDPOINT if cfg.TELEMETRY_ENABLED else None,
    )

    cfg.ensure_directories()

    # Initialize database tables (idempotent)
    engine = create_db_engine(cfg.DATABASE_URL, echo=cfg.DATABASE_ECHO)
    init_db(engine)
    engine.dispose()

    from orchestration.celery_app import default_celery_app as app

    worker_args: list[str] = [
        "worker",
        "--loglevel", args.loglevel,
    ]

    if args.queues:
        worker_args.extend(["--queues", args.queues])

    if args.concurrency is not None:
        worker_args.extend(["--concurrency", str(args.concurrency)])

    if args.hostname:
        worker_args.extend(["--hostname", args.hostname])

    if args.pool:
        worker_args.extend(["--pool", args.pool])

    if args.without_heartbeat:
        worker_args.append("--without-heartbeat")

    if args.without_gossip:
        worker_args.append("--without-gossip")

    if args.without_mingle:
        worker_args.append("--without-mingle")

    app.worker_main(argv=worker_args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
