# src/logging_config.py
import logging
from pathlib import Path


def configure_logging(
    level: str = "INFO",
    log_file: str = "fm_overlap_sim.log",
) -> None:
    """
    Configure root logger with console + file handlers.
    All module loggers use: logger = logging.getLogger(__name__)
    """
    fmt = "%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s"
    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
        logging.FileHandler(log_file, mode="a"),
    ]
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=fmt,
        handlers=handlers,
    )
    logging.getLogger(__name__).info(
        "Logging initialised — fm_overlap_sim v%s", "0.3.0"
    )