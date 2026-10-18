from __future__ import annotations

import logging
import os
from os import PathLike

_LOG_FORMAT = "[\033[34m%(asctime)s\033[0m][rank=%(rank)05d][%(name)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_managed_loggers: set[logging.Logger] = set()
_managed_handlers: tuple[logging.Handler, ...] = (logging.NullHandler(),)
_log_level = logging.INFO


class _RankFilter(logging.Filter):
    def __init__(self, rank: int) -> None:
        super().__init__()
        self.rank = rank

    def filter(self, record: logging.LogRecord) -> bool:
        record.rank = self.rank
        return True


def _add_managed_handlers(logger: logging.Logger) -> None:
    for handler in _managed_handlers:
        if handler not in logger.handlers:
            logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:

    if not name:
        raise ValueError("repository logger name must be non-empty")
    logger = logging.getLogger(name)
    logger.setLevel(_log_level)
    logger.propagate = False
    _managed_loggers.add(logger)
    _add_managed_handlers(logger)
    return logger


def configure_logging(
    *,
    log_level: str,
    rank: int,
    logging_dir: str | PathLike[str] | None = None,
    filename: str = "log",
) -> None:

    global _log_level, _managed_handlers

    resolved_level = logging.getLevelNamesMapping().get(log_level.upper())
    if resolved_level is None:
        raise ValueError(f"unsupported log level {log_level!r}")

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    rank_filter = _RankFilter(rank)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if logging_dir is not None:
        os.makedirs(logging_dir, exist_ok=True)
        handlers.append(
            logging.FileHandler(os.path.join(logging_dir, f"{filename}.txt"))
        )
    for handler in handlers:
        handler.setLevel(resolved_level)
        handler.setFormatter(formatter)
        handler.addFilter(rank_filter)

    previous_handlers = _managed_handlers
    _log_level = resolved_level
    _managed_handlers = tuple(handlers)
    for logger in _managed_loggers:
        for handler in previous_handlers:
            logger.removeHandler(handler)
        logger.setLevel(resolved_level)
        logger.propagate = False
        _add_managed_handlers(logger)
    for handler in previous_handlers:
        handler.close()
