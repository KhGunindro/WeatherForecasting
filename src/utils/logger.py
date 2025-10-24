from loguru import logger
from pathlib import Path

def setup_logger(logs_dir="outputs/logs", log_file="training.log"):
    Path(logs_dir).mkdir(parents=True, exist_ok=True)
    logger.add(f"{logs_dir}/{log_file}", rotation="1 MB", level="INFO")
    return logger
