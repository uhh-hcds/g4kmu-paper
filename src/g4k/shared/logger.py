"""Logging module to log messages to the console and a log file."""

import logging
import os
from pathlib import Path
from typing import Any

import colorlog


class Logger:
    """Logger class to log messages."""

    def __init__(
        self,
        log_file: str,
        level: int = logging.INFO,
    ):
        self.log_dir: str = self.create_log_directory("logs")
        self.logger: logging.Logger = logging.getLogger(__name__)
        if not self.logger.hasHandlers():
            # Create a formatter with colorlog
            formatter = colorlog.ColoredFormatter(
                "%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                log_colors={
                    "DEBUG": "cyan",
                    "INFO": "green",
                    "WARNING": "yellow",
                    "ERROR": "red",
                    "CRITICAL": "bold_red",
                },
            )

            # Set up stream handler with colorlog formatter
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)

            # Set up file handler with basic formatter
            file_handler = logging.FileHandler(Path(self.log_dir, log_file))
            file_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )

            # Configure logger
            logging.basicConfig(
                level=level,  # Set the logging level
                handlers=[stream_handler, file_handler],
            )

    def create_log_directory(self, dir_name: str) -> str:
        """Creates the log directory if it does not exist."""
        os.makedirs(dir_name, exist_ok=True)
        return dir_name

    def debug(self, message: str, *args: Any) -> None:
        """Logs a debug message."""
        self.logger.debug(message, *args)

    def info(self, message: str, *args: Any) -> None:
        """Logs an info message."""
        self.logger.info(message, *args)

    def warning(self, message: str, *args: Any) -> None:
        """Logs a warning message."""
        self.logger.warning(message, *args)

    def error(self, message: str, *args: Any) -> None:
        """Logs an error message."""
        self.logger.error(message, *args)

    def critical(self, message: str, *args: Any) -> None:
        """Logs a critical message."""
        self.logger.critical(message, *args)
