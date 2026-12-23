"""Structured logger -- output ke file dan stdout."""
import logging
import os
from datetime import datetime


def get_logger(name: str, log_dir: str = "./logs") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        fmt = logging.Formatter("[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
                                datefmt="%H:%M:%S")
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        # File handler
        log_file = os.path.join(log_dir, f"{name}_{datetime.now():%Y%m%d}.log")
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger
