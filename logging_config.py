import logging
import json
import os

from logging.handlers import RotatingFileHandler

os.makedirs("logs", exist_ok=True)

logger = logging.getLogger("diagnoser")
logger.setLevel(logging.INFO)

handler = RotatingFileHandler(
    "logs/app.log",
    maxBytes=5 * 1024 * 1024,  # 5 MB
    backupCount=3
)

handler.setFormatter(logging.Formatter("%(message)s"))

logger.addHandler(handler)


def log_event(event_type: str, **kwargs):
    payload = {
        "event": event_type,
        **kwargs
    }

    logger.info(json.dumps(payload))