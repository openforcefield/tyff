"""
Check that each Parsl app writes <job_dir>/<step>.log.

Individual unit tests (in other files) use pytest's caplog fixture to check
that the app's step function logs what it should. This file checks that the
app also writes those logs to a file in the job directory, tagged with the
job and step.
"""

import logging

import pytest
from parsl.app.python import PythonApp

from tyff.compute.apps import (
    create_jacobian,
    minimize_energy,
    prepare_openmm_system,
    prepare_packed_topology,
    run_equilibration,
    run_production,
)


def _run_inline(app: PythonApp, **kwargs):
    """Run a Parsl app's body in this process, without a DataFlowKernel.

    Calling the app itself submits it to Parsl (which needs a loaded config). ``app.func`` is wrapped by Parsl's
    ``wrap_error``, which returns exceptions instead of raising them; ``__wrapped__`` is the undecorated function.
    """
    return app.func.__wrapped__(**kwargs)


# tuple of
#   * the app (what is decorated with @python_app)
#   * the wrapped function that has the heavy lifting
#   * the name used for the log file,
#   * extra arguments needed for the function
CASES = [
    (
        prepare_packed_topology,
        "tyff.compute._pack._prepare_packed_topology",
        "pack",
        lambda job_dir: {"job_dir": job_dir},
    ),
    (
        prepare_openmm_system,
        "tyff.compute._prepare._prepare_openmm_system",
        "prepare",
        lambda job_dir: {"packing_future": {}, "job_dir": job_dir},
    ),
    (
        minimize_energy,
        "tyff.compute._minimize._minimize_energy",
        "minimize",
        lambda job_dir: {"system_future": {}, "job_dir": job_dir},
    ),
    (
        run_equilibration,
        "tyff.compute._equilibrate._run_equilibration",
        "equilibrate",
        lambda job_dir: {"equilibration_config": None, "minimization_future": {}, "job_dir": job_dir},
    ),
    (
        run_production,
        "tyff.compute._produce._run_production",
        "produce",
        lambda job_dir: {"production_config": None, "equilibration_future": {}, "job_dir": job_dir},
    ),
    (
        create_jacobian,
        "tyff.compute._jacobian._get_ensemble_average_and_jacobian",
        "jacobian",
        lambda job_dir: {"production_future": {}, "job_dir": job_dir, "reference_force_field_path": "unused"},
    ),
]


# these need to go
NOT_PER_JOB = {"run_density_analysis", "run_dhvap_analysis"}


@pytest.mark.parametrize(
    (
        "app",
        "target",
        "step",
        "make_kwargs",
    ),
    CASES,
    ids=[case[2] for case in CASES],
)
def test_app_writes_step_log(app, target, step, make_kwargs, tmp_path, caplog, monkeypatch):
    job_dir = tmp_path / "job123"
    job_dir.mkdir()

    def stub(*args, **kwargs):
        logging.getLogger("tyff.compute.stub").info("hello from %s", step)
        return "result"

    monkeypatch.setattr(target, stub)

    with caplog.at_level(logging.INFO, logger="tyff"):
        assert _run_inline(app, **make_kwargs(str(job_dir))) == "result"

    # caplog sees what the step said ...
    assert f"hello from {step}" in caplog.messages

    # ... and the app also wrote it to the job directory, tagged with the job and step
    text = (job_dir / f"{step}.log").read_text()
    assert f"[job123/{step}] hello from {step}" in text
    assert f"Finished {step}" in text


def test_failure_traceback_lands_in_step_log(tmp_path, monkeypatch):
    def stub(*args, **kwargs):
        raise RuntimeError("OpenMM exploded")

    monkeypatch.setattr("tyff.compute._minimize._minimize_energy", stub)

    with pytest.raises(RuntimeError, match="OpenMM exploded"):
        _run_inline(minimize_energy, system_future={}, job_dir=str(tmp_path))

    text = (tmp_path / "minimize.log").read_text()
    assert "minimize failed" in text
    assert "Traceback" in text


def test_every_per_job_app_is_covered():
    """Fails if a new app is added to apps.py without a case above."""
    from tyff.compute import apps

    all_apps = {name for name, obj in vars(apps).items() if isinstance(obj, PythonApp)}
    covered = {case[0].__name__ for case in CASES}

    assert all_apps - NOT_PER_JOB == covered
