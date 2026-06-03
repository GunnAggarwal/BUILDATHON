"""
JEDAI Structured Logging

Configures structlog for the entire application.
- Development: colorful console output
- Production: JSON lines for log aggregation
- Automatic iteration_id binding via contextvars
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import structlog


def setup_logging(
    log_level: str = "INFO",
    log_file: Path | None = None,
    force_json: bool = False,
) -> None:
    """
    Configure structlog for the application.

    Args:
        log_level: One of DEBUG, INFO, WARNING, ERROR.
        log_file: Optional file path for log output.
        force_json: Force JSON rendering even in development.
    """
    is_production = os.getenv("APP_ENV") == "production" or force_json

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if is_production:
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())

    structlog.configure(
        processors=shared_processors + [renderer],
        logger_factory=structlog.PrintLoggerFactory(),
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )

    # Also configure stdlib logging for third-party libraries
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level.upper(), logging.INFO),
    )

    # If a log file is requested, add a file handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_file))
        file_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        logging.getLogger().addHandler(file_handler)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """
    Get a structured logger instance.

    Usage:
        log = get_logger(__name__)
        log.info("analysis_started", metric="delay_ps")
    """
    return structlog.get_logger(name)


def bind_iteration(iteration_id: str, iteration_number: int) -> None:
    """Bind iteration context to all subsequent log messages."""
    structlog.contextvars.bind_contextvars(
        iteration_id=iteration_id,
        iteration_number=iteration_number,
    )


def unbind_iteration() -> None:
    """Clear iteration context from log messages."""
    structlog.contextvars.unbind_contextvars("iteration_id", "iteration_number")
