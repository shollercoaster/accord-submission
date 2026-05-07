from __future__ import annotations

import logging

from nl2sql.logging_utils import setup_logging


def _reset_nl2sql_logger() -> logging.Logger:
    logger = logging.getLogger("nl2sql")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.NOTSET)
    return logger


def _console_handlers(logger: logging.Logger) -> list[logging.StreamHandler]:
    return [
        handler
        for handler in logger.handlers
        if type(handler) is logging.StreamHandler
    ]


def _file_handlers(logger: logging.Logger) -> list[logging.FileHandler]:
    return [
        handler
        for handler in logger.handlers
        if isinstance(handler, logging.FileHandler)
    ]


def test_setup_logging_non_verbose_uses_info_levels(tmp_path) -> None:
    _reset_nl2sql_logger()
    logger = setup_logging(str(tmp_path / "nl2sql.log"), verbose=False)

    assert logger.level == logging.INFO
    assert len(_console_handlers(logger)) == 1
    assert _console_handlers(logger)[0].level == logging.INFO
    assert len(_file_handlers(logger)) == 1
    assert _file_handlers(logger)[0].level == logging.INFO


def test_setup_logging_verbose_uses_debug_levels(tmp_path) -> None:
    _reset_nl2sql_logger()
    logger = setup_logging(str(tmp_path / "nl2sql.log"), verbose=True)

    assert logger.level == logging.DEBUG
    assert len(_console_handlers(logger)) == 1
    assert _console_handlers(logger)[0].level == logging.DEBUG
    assert len(_file_handlers(logger)) == 1
    assert _file_handlers(logger)[0].level == logging.DEBUG


def test_setup_logging_is_idempotent(tmp_path) -> None:
    _reset_nl2sql_logger()
    logger = setup_logging(str(tmp_path / "nl2sql.log"), verbose=True)
    handlers_before = list(logger.handlers)

    second = setup_logging(str(tmp_path / "other.log"), verbose=False)

    assert second is logger
    assert second.handlers == handlers_before
