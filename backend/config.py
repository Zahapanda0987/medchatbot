import os
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


class Settings:
    APP_NAME: str = "MedInfoNaija API"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT: str = os.path.dirname(BASE_DIR)
    DATA_DIR: str = os.path.join(PROJECT_ROOT, "data")
    CSV_PATH: str = os.path.join(DATA_DIR, "mock_drugs.csv")
    LOG_DIR: str = os.path.join(PROJECT_ROOT, "logs")
    LOG_FILE: str = os.path.join(LOG_DIR, "medchatbot.log")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

    MODEL_NAME: str = os.getenv("MODEL_NAME", "all-MiniLM-L6-v2")

    DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "5"))
    DEFAULT_THRESHOLD: float = float(os.getenv("DEFAULT_THRESHOLD", "0.35"))

    FRONTEND_URL: str = os.getenv("FRONTEND_URL", "http://localhost:8501")


settings = Settings()


def setup_logging() -> logging.Logger:
    Path(settings.LOG_DIR).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("medchatbot")
    logger.setLevel(getattr(logging, settings.LOG_LEVEL, logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        settings.LOG_FILE, maxBytes=10_485_760, backupCount=5
    )
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    return logger


logger = setup_logging()
