import io
import json
import logging
import threading
import warnings

import pytest

import tyff
from tyff._logging import (
    PACKAGE_LOGGER,
    _unconfigure,
    job_context,
    job_logging,
    log_to_file,
    stop_logging_to_file,
)

module_logger = logging.getLogger("tyff.some.module")


@pytest.fixture(autouse=True)
def clean_logging_state():
    package_logger = logging.getLogger(PACKAGE_LOGGER)
    handlers, level = list(package_logger.handlers), package_logger.level

    yield

    _unconfigure()
    assert package_logger.handlers == handlers, "a handler was left attached"
    assert package_logger.level == level, "the package logger's level was not restored"


def test_nothing_configured_on_import():
    assert not any(handler.__class__.__module__ == "tyff._logging" for handler in logging.getLogger("tyff").handlers)


def test_job_logging_writes_step_file(tmp_path):
    job_dir = tmp_path / "abc123"

    with job_logging(job_dir, "minimize"):
        module_logger.info("hello from %s", "a module")
        module_logger.debug("too quiet")

    lines = (job_dir / "minimize.log").read_text().splitlines()

    assert "Starting minimize" in lines[0]
    assert "Finished minimize" in lines[-1]
    assert any("[abc123/minimize] hello from a module" in line for line in lines)
    assert not any("too quiet" in line for line in lines)


def test_job_logging_respects_env_level(tmp_path, monkeypatch):
    monkeypatch.setenv("TYFF_LOG_LEVEL", "DEBUG")

    with job_logging(tmp_path / "job", "pack"):
        module_logger.debug("now visible")

    assert "now visible" in (tmp_path / "job" / "pack.log").read_text()


def test_concurrent_jobs_do_not_mix(tmp_path):
    barrier = threading.Barrier(4)

    def run(name):
        with job_logging(tmp_path / name, "produce"):
            barrier.wait()
            for i in range(100):
                module_logger.info("%s %d", name, i)

    threads = [threading.Thread(target=run, args=(f"job{i}",)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for i in range(4):
        text = (tmp_path / f"job{i}" / "produce.log").read_text()
        assert text.count(f"job{i} ") == 100
        for j in set(range(4)) - {i}:
            assert f"job{j} " not in text


def test_job_logging_records_failures(tmp_path):
    with pytest.raises(ZeroDivisionError):
        with job_logging(tmp_path / "job", "jacobian"):
            1 / 0

    text = (tmp_path / "job" / "jacobian.log").read_text()

    assert "jacobian failed" in text
    assert "Traceback" in text
    assert "ZeroDivisionError" in text


def test_job_logging_json(tmp_path):
    with job_logging(tmp_path / "job", "prepare", json_format=True):
        module_logger.warning("careful")

    records = [json.loads(line) for line in (tmp_path / "job" / "prepare.log").read_text().splitlines()]

    careful = next(record for record in records if record["message"] == "careful")
    assert careful["level"] == "WARNING"
    assert careful["job_id"] == "job"
    assert careful["step"] == "prepare"
    assert careful["logger"] == "tyff.some.module"


def test_configure_logging_console_and_replace(tmp_path):
    first, second = io.StringIO(), io.StringIO()

    tyff.configure_logging("INFO", stream=first)
    module_logger.info("one")

    tyff.configure_logging("DEBUG", path=tmp_path / "run.log", stream=second)
    module_logger.debug("two")

    assert "one" in first.getvalue() and "two" not in first.getvalue()
    assert "two" in second.getvalue()
    assert "two" in (tmp_path / "run.log").read_text()


def test_configure_logging_captures_warnings():
    stream = io.StringIO()
    tyff.configure_logging(stream=stream)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("watch out", UserWarning, stacklevel=1)

    assert "watch out" in stream.getvalue()


def test_context_is_attached_to_records():
    stream = io.StringIO()
    tyff.configure_logging(stream=stream)

    with job_context(job_id="0123456789abcdef", step="pack"):
        module_logger.info("tagged")
    module_logger.info("untagged")

    tagged, untagged = stream.getvalue().splitlines()
    assert "[0123456789ab/pack] tagged" in tagged
    assert "[" not in untagged.split(": ", 1)[1]


def test_log_to_file_leaves_other_handlers(tmp_path):
    stream = io.StringIO()
    tyff.configure_logging(stream=stream)

    handler = log_to_file(tmp_path / "workflow.log")
    module_logger.info("both")
    stop_logging_to_file(handler)
    stop_logging_to_file(handler)  # idempotent
    module_logger.info("console only")

    assert "both" in (tmp_path / "workflow.log").read_text()
    assert "console only" not in (tmp_path / "workflow.log").read_text()
    assert "console only" in stream.getvalue()


def test_job_log_collects_every_step(tmp_path):
    job_dir = tmp_path / "simulations" / "job1"

    for step in ("pack", "prepare", "minimize"):
        with job_logging(job_dir, step):
            module_logger.info("inside %s", step)

    text = (job_dir / "job.log").read_text()

    positions = [text.index(f"inside {step}") for step in ("pack", "prepare", "minimize")]
    assert positions == sorted(positions)
    assert (job_dir / "pack.log").read_text().count("inside") == 1


def test_worker_log_collects_every_job(tmp_path, monkeypatch):
    monkeypatch.setenv("PARSL_WORKER_BLOCK_ID", "0")
    monkeypatch.setenv("PARSL_WORKER_POOL_ID", "a1b2c3")
    monkeypatch.setenv("PARSL_WORKER_RANK", "3")

    for job in ("jobA", "jobB"):
        with job_logging(tmp_path / "simulations" / job, "produce"):
            module_logger.info("ran %s", job)

    [worker_log] = (tmp_path / "simulations" / "workers").iterdir()

    assert worker_log.name.endswith("-block0-poola1b2c3-worker3.log")
    text = worker_log.read_text()
    assert "[jobA/produce] ran jobA" in text
    assert "[jobB/produce] ran jobB" in text


def test_worker_log_dir_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TYFF_WORKER_LOG_DIR", str(tmp_path / "elsewhere"))

    with job_logging(tmp_path / "job", "pack"):
        module_logger.info("hello")

    [worker_log] = (tmp_path / "elsewhere").iterdir()
    assert "hello" in worker_log.read_text()


def test_concurrent_workers_get_their_own_logs(tmp_path):
    barrier = threading.Barrier(3)

    def run(name):
        with job_logging(tmp_path / name, "produce"):
            barrier.wait()
            for i in range(50):
                module_logger.info("%s %d", name, i)

    threads = [threading.Thread(target=run, args=(f"job{i}",), name=f"worker-thread-{i}") for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    worker_logs = sorted((tmp_path / "workers").iterdir())
    assert len(worker_logs) == 3

    for i, worker_log in enumerate(worker_logs):
        text = worker_log.read_text()
        assert worker_log.name.endswith(f"worker-thread-{i}.log")
        assert text.count(f"job{i} ") == 50
        assert not any(f"job{j} " in text for j in set(range(3)) - {i})
