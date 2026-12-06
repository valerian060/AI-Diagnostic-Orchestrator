from datetime import datetime
import json
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from settings import settings

_USE_STDOUT = bool(os.getenv("RENDER")) or not settings.logging_enabled

if not _USE_STDOUT:
    os.makedirs("logs", exist_ok=True)


def _build_logger(name: str, filename: str) -> logging.Logger:
    target_logger = logging.getLogger(name)
    target_logger.setLevel(logging.INFO)
    target_logger.propagate = False

    if not target_logger.handlers:
        if _USE_STDOUT:
            handler: logging.Handler = logging.StreamHandler(sys.stdout)
        else:
            handler = RotatingFileHandler(
                filename,
                maxBytes=5 * 1024 * 1024,  # 5 MB
                backupCount=3,
                encoding="utf-8",
            )

        handler.setFormatter(logging.Formatter("%(message)s"))
        target_logger.addHandler(handler)

    return target_logger


logger = _build_logger("diagnoser", "logs/app.log")
qdrant_logger = _build_logger("diagnoser.qdrant", "logs/qdrant_search.log")

_LOGGERS = {
    "app": logger,
    "qdrant": qdrant_logger,
}


def log_event(event_type: str, log_target: str = "app", **kwargs):
    target_logger = _LOGGERS.get(log_target, logger)
    payload = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "event": event_type,
        **kwargs,
    }
    target_logger.info(json.dumps(payload, default=str))