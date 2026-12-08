"""Logging for tyff.

tyff only *emits* log records, through module-level loggers named after their module
(``logging.getLogger(__name__)``). Nothing is configured on import. Where records go is decided by:

* :func:`configure_logging`, for scripts and notebooks: console and/or file output for every ``tyff.*`` logger;
* :func:`log_to_file` / :func:`stop_logging_to_file`, for a run-level file owned by one object
  (``SimulationWorkflow`` uses this for ``workflow.log``);
* :func:`job_logging`, used inside each Parsl app, which writes the same records to three files:

  - ``<job_dir>/<step>.log``, one step of one job;
  - ``<job_dir>/job.log``, every step of that job, in order (a job's steps run one after another);
  - ``<base_dir>/workers/<worker>.log``, everything one Parsl worker ran, across jobs (``base_dir`` is the parent of
    the job directory unless ``$TYFF_WORKER_LOG_DIR`` is set).

Every record carries the job ID and step it was emitted under (see :func:`job_context`), so lines can be traced
back to a job from any log. Context lives in :mod:`contextvars`, so it is per-thread and never leaks between jobs
running concurrently in one process. It does *not* cross into Parsl worker processes; :func:`job_logging` sets it
again on the worker side from the job directory.

Two environment variables change the defaults used by :func:`job_logging`, which is useful because Parsl workers are
separate processes that a ``configure_logging`` call in the driver does not reach (set them in ``worker_init``):

* ``TYFF_LOG_LEVEL`` (e.g. ``DEBUG``),
* ``TYFF_LOG_FORMAT=json`` to write one JSON object per line instead of text,
* ``TYFF_WORKER_LOG_DIR`` to put worker logs somewhere other than ``<base_dir>/workers``.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime
import itertools
import json
import logging
import os
import pathlib
import socket
import sys
import threading
import time
from collections.abc import Iterator
from typing import IO

__all__ = [
    "JsonFormatter",
    "configure_logging",
    "job_context",
    "job_logging",
    "log_to_file",
    "stop_logging_to_file",
]

PACKAGE_LOGGER = "tyff"

TEXT_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(context)s%(message)s"

_HOSTNAME = socket.gethostname()

_job_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("tyff_job_id", default=None)
_step: contextvars.ContextVar[str | None] = contextvars.ContextVar("tyff_step", default=None)

_logger = logging.getLogger(__name__)


def _worker_name() -> str:
    """A stable, file-name-safe name for the worker running this code.

    Parsl's HighThroughputExecutor sets ``PARSL_WORKER_BLOCK_ID``, ``PARSL_WORKER_POOL_ID`` and ``PARSL_WORKER_RANK``
    in each worker process. The pool ID is unique per worker pool, so two executors on one host (e.g. separate GPU and
    CPU executors) don't share files. Outside a Parsl worker (thread executors, or calling an app's body directly),
    fall back to host, process and thread.
    """
    rank = os.environ.get("PARSL_WORKER_RANK")

    if rank is not None:
        parts = [_HOSTNAME, f"block{os.environ.get('PARSL_WORKER_BLOCK_ID', 'x')}"]
        if pool_id := os.environ.get("PARSL_WORKER_POOL_ID"):
            parts.append(f"pool{pool_id}")
        parts.append(f"worker{rank}")
        name = "-".join(parts)
    else:
        name = f"{_HOSTNAME}-pid{os.getpid()}-{threading.current_thread().name}"

    return "".join(char if char.isalnum() or char in "-_." else "_" for char in name)


# --------------------------------------------------------------------------------------------------------------------
# context


@contextlib.contextmanager
def job_context(job_id: str | None = None, step: str | None = None) -> Iterator[None]:
    """Tag every record emitted in this block (in this thread) with ``job_id`` and ``step``."""
    tokens = []
    if job_id is not None:
        tokens.append((_job_id, _job_id.set(job_id)))
    if step is not None:
        tokens.append((_step, _step.set(step)))
    try:
        yield
    finally:
        for variable, token in reversed(tokens):
            variable.reset(token)


class _ContextFilter(logging.Filter):
    """Copy the current job context onto each record. Never drops records."""

    def filter(self, record: logging.LogRecord) -> bool:
        job_id = getattr(record, "job_id", None) or _job_id.get()
        step = getattr(record, "step", None) or _step.get()

        record.job_id = job_id
        record.step = step
        record.host = _HOSTNAME
        record.worker = _worker_name()

        parts = [part for part in (job_id[:12] if job_id else None, step) if part]
        record.context = f"[{'/'.join(parts)}] " if parts else ""

        return True


class _OnlyContext(logging.Filter):
    """Keep only records emitted under one job ID and step."""

    def __init__(self, job_id: str, step: str):
        super().__init__()
        self.job_id = job_id
        self.step = step

    def filter(self, record: logging.LogRecord) -> bool:
        return _job_id.get() == self.job_id and _step.get() == self.step


class JsonFormatter(logging.Formatter):
    """Format records as one JSON object per line, for merging and querying logs after a run."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.datetime.fromtimestamp(record.created, tz=datetime.UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "job_id": getattr(record, "job_id", None),
            "step": getattr(record, "step", None),
            "host": getattr(record, "host", _HOSTNAME),
            "worker": getattr(record, "worker", None),
            "pid": record.process,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        return json.dumps(payload, default=str)


# --------------------------------------------------------------------------------------------------------------------
# level management
#
# The "tyff" logger has to be at least as verbose as the most verbose active handler, or records are dropped before
# they reach it. Each user of a handler holds a "level request"; the logger's level is the most verbose request (or
# its original level, if that's more verbose) and goes back to its original level once every request is released.

_level_lock = threading.Lock()
_level_requests: dict[int, int] = {}
_original_level = logging.NOTSET
_request_ids = itertools.count()


def _apply_level() -> None:
    logger = logging.getLogger(PACKAGE_LOGGER)

    if not _level_requests:
        logger.setLevel(_original_level)
        return

    requested = min(_level_requests.values())

    if _original_level == logging.NOTSET or _original_level > requested:
        logger.setLevel(requested)
    else:
        logger.setLevel(_original_level)


def _request_level(level: int) -> int:
    global _original_level

    with _level_lock:
        if not _level_requests:
            _original_level = logging.getLogger(PACKAGE_LOGGER).level

        request_id = next(_request_ids)
        _level_requests[request_id] = level
        _apply_level()

    return request_id


def _release_level(request_id: int) -> None:
    with _level_lock:
        _level_requests.pop(request_id, None)
        _apply_level()


def _to_level(level: int | str) -> int:
    if isinstance(level, int):
        return level

    resolved = logging.getLevelName(level.upper())
    if not isinstance(resolved, int):
        raise ValueError(f"Unknown logging level {level!r}")

    return resolved


# --------------------------------------------------------------------------------------------------------------------
# handlers


def _make_handler(
    target: str | os.PathLike | IO[str],
    level: int,
    json_format: bool,
) -> logging.Handler:
    if isinstance(target, str | os.PathLike):
        path = pathlib.Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(path, encoding="utf-8")
    else:
        handler = logging.StreamHandler(target)

    handler.setLevel(level)
    handler.addFilter(_ContextFilter())
    handler.setFormatter(JsonFormatter() if json_format else logging.Formatter(TEXT_FORMAT))

    return handler


_configured: dict[str, object] = {}


def configure_logging(
    level: int | str = logging.INFO,
    path: str | os.PathLike | None = None,
    *,
    stream: IO[str] | None = sys.stderr,
    json_format: bool = False,
    capture_warnings: bool = True,
) -> None:
    """Send tyff's log records to the console and/or a file. Meant for scripts and notebooks, not library code.

    Calling this again replaces the handlers from the previous call, so it is safe to re-run in a notebook.

    Parameters
    ----------
    level
        Minimum level to show, e.g. ``logging.DEBUG`` or ``"DEBUG"``.
    path
        Optional file to also write to (appended to). Its directory is created if needed.
    stream
        Console stream, ``sys.stderr`` by default. ``None`` disables console output.
    json_format
        Write one JSON object per line instead of text.
    capture_warnings
        Also route :mod:`warnings` (from any library) through these handlers.

    Notes
    -----
    Records still propagate to the root logger, so if you have also called :func:`logging.basicConfig` you will see
    tyff's records twice. Configure one or the other.
    """
    level = _to_level(level)

    _unconfigure()

    handlers = []
    if stream is not None:
        handlers.append(_make_handler(stream, level, json_format))
    if path is not None:
        handlers.append(_make_handler(path, level, json_format))

    loggers = [logging.getLogger(PACKAGE_LOGGER)]
    if capture_warnings:
        logging.captureWarnings(True)
        loggers.append(logging.getLogger("py.warnings"))

    for logger in loggers:
        for handler in handlers:
            logger.addHandler(handler)

    _configured.update(
        handlers=handlers,
        loggers=loggers,
        request_id=_request_level(level),
        captured_warnings=capture_warnings,
    )


def _unconfigure() -> None:
    if not _configured:
        return

    for logger in _configured["loggers"]:  # type: ignore[attr-defined]
        for handler in _configured["handlers"]:  # type: ignore[attr-defined]
            logger.removeHandler(handler)

    for handler in _configured["handlers"]:  # type: ignore[attr-defined]
        handler.close()

    _release_level(_configured["request_id"])  # type: ignore[arg-type]

    if _configured["captured_warnings"]:
        logging.captureWarnings(False)

    _configured.clear()


def log_to_file(
    path: str | os.PathLike,
    level: int | str = logging.INFO,
    *,
    json_format: bool = False,
) -> logging.Handler:
    """Also write every ``tyff.*`` record at ``level`` and above to ``path``, until :func:`stop_logging_to_file`.

    Unlike :func:`configure_logging`, this leaves every other handler alone, so several owners (a driver script, each
    ``SimulationWorkflow``) can keep their own files at once.
    """
    level = _to_level(level)
    handler = _make_handler(path, level, json_format)
    handler._tyff_level_request = _request_level(level)  # type: ignore[attr-defined]

    logging.getLogger(PACKAGE_LOGGER).addHandler(handler)

    return handler


def stop_logging_to_file(handler: logging.Handler) -> None:
    """Detach and close a handler returned by :func:`log_to_file`. Safe to call more than once."""
    logging.getLogger(PACKAGE_LOGGER).removeHandler(handler)
    handler.close()

    request_id = getattr(handler, "_tyff_level_request", None)
    if request_id is not None:
        _release_level(request_id)
        handler._tyff_level_request = None  # type: ignore[attr-defined]


@contextlib.contextmanager
def job_logging(
    job_dir: str | os.PathLike,
    step: str,
    level: int | str | None = None,
    *,
    json_format: bool | None = None,
    worker_log_dir: str | os.PathLike | None = None,
) -> Iterator[logging.Logger]:
    """Run one step of one job, writing its records to the step, job and worker logs.

    Use this at the top of each Parsl app. Inside the block, records from *any* tyff logger in this thread are tagged
    with the job ID (the name of ``job_dir``) and ``step``, and appended to

    * ``<job_dir>/<step>.log``,
    * ``<job_dir>/job.log``, shared by every step of the job, and
    * ``<worker_log_dir>/<worker>.log``, shared by every step this worker runs (see :func:`_worker_name`).

    Jobs running concurrently in other threads or processes never write into each other's files. An exception raised
    in the block is logged with its traceback before it propagates, so failures are visible in the job's own logs, not
    only in Parsl's.

    ``level`` and ``json_format`` default to ``$TYFF_LOG_LEVEL`` (else INFO) and ``$TYFF_LOG_FORMAT == "json"``.
    ``worker_log_dir`` defaults to ``$TYFF_WORKER_LOG_DIR``, else ``workers/`` next to the job directory.
    """
    job_dir = pathlib.Path(job_dir)
    job_id = job_dir.name

    level = _to_level(level if level is not None else os.environ.get("TYFF_LOG_LEVEL", "INFO"))
    if json_format is None:
        json_format = os.environ.get("TYFF_LOG_FORMAT", "text").lower() == "json"
    if worker_log_dir is None:
        worker_log_dir = os.environ.get("TYFF_WORKER_LOG_DIR") or job_dir.parent / "workers"

    worker = _worker_name()

    # all three only take records emitted in this thread under this job and step
    handlers = [
        _make_handler(path, level, json_format)
        for path in (
            job_dir / f"{step}.log",
            job_dir / "job.log",
            pathlib.Path(worker_log_dir) / f"{worker}.log",
        )
    ]
    for handler in handlers:
        handler.addFilter(_OnlyContext(job_id, step))

    package_logger = logging.getLogger(PACKAGE_LOGGER)
    request_id = _request_level(level)
    for handler in handlers:
        package_logger.addHandler(handler)

    start = time.perf_counter()

    try:
        with job_context(job_id=job_id, step=step):
            _logger.info("Starting %s on worker %s (pid %d)", step, worker, os.getpid())
            try:
                yield _logger
            except Exception:
                _logger.exception("%s failed after %.1f s", step, time.perf_counter() - start)
                raise
            _logger.info("Finished %s in %.1f s", step, time.perf_counter() - start)
    finally:
        for handler in handlers:
            package_logger.removeHandler(handler)
            handler.close()
        _release_level(request_id)
