import json
import logging
import pathlib
import threading
from collections.abc import Sequence
from concurrent.futures import as_completed
from typing import NamedTuple

import datasets
import numpy
import parsl
import torch
from parsl import File, python_app
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

import tyff.converters
from tyff.compute._files import (
    ProductionFiles,
)
from tyff.compute.apps import (
    create_jacobian,
    minimize_energy,
    prepare_openmm_system,
    prepare_packed_topology,
    run_density_analysis,
    run_dhvap_analysis,
    run_equilibration,
    run_production,
)
from tyff.compute.jobs import get_job_paths, make_job_id
from tyff.configs._compute import BaseComputeConfig
from tyff.configs.targets.thermo import DataEntry

logger = logging.getLogger(__name__)


class TargetComputeKey(NamedTuple):
    target_id: str
    target_tag: str
    force_field_path: str
    n_molecules: int
    n_replicates: int


ReplicateJobDirs = tuple[str, ...]


def _format_duration(seconds: float) -> str:
    """Format a duration compactly, e.g. 45s, 6m12s, 1h02m."""
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _stage_duration(future) -> float | None:
    """Seconds from when Parsl handed this task to its executor until it returned.

    Includes any time spent waiting in the executor for a free worker. Returns
    None for tasks that never launched, e.g. because an upstream stage failed.
    """
    record = future.task_record
    launched, returned = record["try_time_launched"], record["time_returned"]
    if launched is None or returned is None:
        return None
    return (returned - launched).total_seconds()


@python_app
def _completed_future(value):
    """Wrap an already-known value in a real AppFuture.

    Used by the short-circuit path in _common_run so that every
    "future" handed back from _common_run supports .result(), whether
    or not the job actually got (re)submitted to Parsl.
    """
    return value


class SimulationWorkflow:
    """Run simulations for targets with Parsl, writing everything under ``base_dir``.

    Logs written:

    * ``workflow.log``: every ``tyff.*`` record from this process while the workflow is open (driver-side view);
    * ``parsl_log.log``: Parsl's own log, at ``parsl_log_level`` (DEBUG is very large; use it only to debug Parsl);
    * ``<job_id>/<step>.log``: one file per step of each job, written on the worker;
    * ``<job_id>/job.log``: every step of one job, in order;
    * ``workers/<worker>.log``: everything one Parsl worker ran, across jobs (see ``tyff._logging``).

    Parameters
    ----------
    base_dir
        Root directory for job directories and logs.
    parsl_config
        The Parsl configuration to load on ``__enter__``.
    log_level
        Level for ``workflow.log``.
    parsl_log_level
        Level for ``parsl_log.log``.
    """

    def __init__(
        self,
        base_dir: str,
        parsl_config: parsl.Config,
        log_level: int | str = logging.INFO,
        parsl_log_level: int | str = logging.INFO,
    ):
        from tyff._logging import log_to_file

        pathlib.Path(base_dir).mkdir(exist_ok=True)

        self.base_dir = base_dir

        # at scale these should become databases or something more robust
        self._targets = dict()

        target_job_map_path = pathlib.Path(self.base_dir) / "target_job_map.json"
        if target_job_map_path.exists():
            with open(target_job_map_path) as f:
                # don't overwrite this if it already exists (and is non-empty)
                loaded_mapping = {
                    TargetComputeKey(*key): [tuple(job_ids) for job_ids in replicates]
                    for key, replicates in json.load(f)
                }

                if len(loaded_mapping) > 0:
                    self._target_compute_mapping = loaded_mapping
                else:
                    self._target_compute_mapping: dict[TargetComputeKey, list[ReplicateJobDirs]] = dict()

        else:
            # initialize to empty dict otherwise
            self._target_compute_mapping: dict[TargetComputeKey, list[ReplicateJobDirs]] = dict()

        # futures submitted via submit_target/submit_target_batch that haven't
        # been waited on yet; drained by wait()
        self._pending: list[dict] = []

        self._log_handler = log_to_file(pathlib.Path(base_dir) / "workflow.log", log_level)
        self._parsl_log_level = parsl_log_level
        self._parsl_log_handler: logging.Handler | None = None

        logger.info(
            "Initialized SimulationWorkflow in %s (%d previously submitted targets)",
            base_dir,
            len(self._target_compute_mapping),
        )

        self._config = parsl_config

    def _submit_compute(
        self,
        compute_config: BaseComputeConfig,
    ):
        """Submit a single end-to-end simulation pipeline."""
        logger.debug("Submitting compute config %s", compute_config)

        if compute_config["tag"] == "liquid":  # type: ignore[typeddict-item]
            return self._run_liquid_workflow(compute_config)
        elif compute_config["tag"] == "gas":  # type: ignore[typeddict-item]
            return self._run_gas_workflow(compute_config)
        else:
            raise ValueError(f"Unknown compute config tag {compute_config['tag']}")  # type: ignore[typeddict-item]

    def _submit_compute_batch(
        self,
        compute_configs: Sequence[BaseComputeConfig],
    ) -> list[dict]:
        """Submit many jobs, skipping already-complete ones."""

        logger.debug("Submitting %d compute configs", len(compute_configs))
        return [result for spec in compute_configs if (result := self._submit_compute(spec)) is not None]

    def submit_target(
        self,
        target_config: DataEntry,
        force_field: str,
        n_molecules: int,
        n_replicates: int = 3,
    ):
        # TODO: Rename?
        """Submit only one target. Not meant to be called by user, instead use `submit_target_batch`."""

        from tyff.compute.prep import (
            _compute_configs_from_data_entry,
        )

        self._targets[target_config["id"]] = target_config

        logger.info(
            "Submitting %s target %s with %d molecules, %d replicates and force field %s",
            target_config["tag"],
            target_config["id"],
            n_molecules,
            n_replicates,
            force_field,
        )
        # for some properties this will be len 2+, for some len 1,
        # but just treat it as an iterable either way
        compute_configs = _compute_configs_from_data_entry(
            target_config,
            force_field,
            n_molecules,
            n_replicates=n_replicates,
        )

        # track targets (+ other arg) mapped to compute runs (as job_id) so we can look up results later
        key = TargetComputeKey(
            target_config["id"],  # this is unmodified from input data and therefore could look funky
            target_config["tag"],  # this is unmodified from input data and therefore could look funky
            force_field,
            n_molecules,
            n_replicates,
        )
        self._target_compute_mapping[key] = list()

        for this_targets_compute_configs in compute_configs:
            key = TargetComputeKey(
                target_config["id"],
                target_config["tag"],
                force_field,
                n_molecules,
                n_replicates,
            )
            self._target_compute_mapping[key].append(
                tuple([make_job_id(compute_config) for compute_config in this_targets_compute_configs])
            )

            # submit each compute job without blocking - can be >1 compute job per property.
            # NOTE: this used to call self.run(...), which calls .result() on every
            # future before returning. That made submit_target fully synchronous, so
            # back-to-back calls (e.g. looping over n_molecules) ran strictly serially
            # instead of concurrently. Queue the futures instead and let callers drain
            # them with wait() once everything they want submitted is submitted.
            self._pending.extend(self._submit_compute_batch(compute_configs=this_targets_compute_configs))

    def submit_dataset(
        self,
        dataset: datasets.Dataset,  # should be something that unpacks to DataEntry on iteration
        tensor_force_field: tyff.TensorForceField,
        force_field: str,
        n_molecules: int,
        n_replicates: int = 3,
    ):
        """
        Submit a dataset of targets for computation.

        Parameters
        ----------
        dataset : datasets.Dataset
            The dataset containing targets to be submitted.
        tensor_force_field : tyff.TensorForceField
            The tensor representation of the force field to be used.
        force_field : str
            The path to the reference force field.
        n_molecules : int
            The number of molecules to consider for each target.
        n_replicates : int, optional
            The number of replicates for each target, by default 3.

        Returns
        -------
        list
            A list of results from submitting each target.
        """

        from tyff._serialization import dump_tensor_force_field

        # save these targets since they're probably going to be needed later
        (pathlib.Path(self.base_dir) / "thermo_targets").mkdir(exist_ok=True)

        if (pathlib.Path(self.base_dir) / "thermo_targets" / "targets.json").exists():
            with open(pathlib.Path(self.base_dir) / "thermo_targets" / "targets.json") as f:
                targets = json.load(f)
        else:
            targets = list()

        # list-ify dicts, which should quack like `DataEntry`s, via iterating over datasets
        targets.extend([*dataset])

        with open(pathlib.Path(self.base_dir) / "thermo_targets" / "targets.json", "w") as f:
            json.dump(targets, f, indent=4)

        logger.info(
            "Writing reference tensor force field from %s to %s",
            force_field,
            pathlib.Path(self.base_dir) / "reference_force_field.json",
        )

        # dumps a JSON representation of the tensor representation of the SMIRNOFF force field
        with open(pathlib.Path(self.base_dir) / "reference_force_field.json", "w") as f:
            json.dump(
                dump_tensor_force_field(tensor_force_field),
                f,
                indent=4,
            )

        return [
            result
            for spec in dataset
            if (result := self.submit_target(spec, force_field, n_molecules, n_replicates)) is not None
        ]

    def estimate_target(
        self,
        target_config: DataEntry,
        force_field: str,
        n_molecules: int,
        n_replicates: int = 3,
    ):
        """Naively estimate a target property, assuming the compute has already been run.

        Returns a dict with the ``mean`` and ``std`` over replicates and their ``units``; the estimate is also logged.
        """
        if target_config["tag"] == "density":
            # pull job ids for all replicates of this target/force field/n_molecules combination
            # TODO: other querying into jobs i.e. given a target and force field but any n_molecules
            key = TargetComputeKey(
                target_config["id"],
                target_config["tag"],
                force_field,
                n_molecules,
                n_replicates,
            )
            job_ids = self._target_compute_mapping[key]

            density_futures = [
                run_density_analysis(
                    job_dir=str(pathlib.Path(self.base_dir) / job_id[0]),
                )
                for job_id in job_ids
            ]

            density_results = [future.result()["mean"] for future in density_futures]

            estimate = {
                "mean": float(numpy.mean(density_results)),
                "std": float(numpy.std(density_results)),
                "units": "g/mL",
            }

        elif target_config["tag"] == "enthalpy_of_vaporization":
            # pull job ids for all replicates of this target/force field/n_molecules combination
            # TODO: other querying into jobs i.e. given a target and force field but any n_molecules
            key = TargetComputeKey(
                target_config["id"],
                target_config["tag"],
                force_field,
                n_molecules,
                n_replicates,
            )
            job_ids = self._target_compute_mapping[key]

            dhvap_futures = [
                # this function should separate the two job ids into gas and liquid,
                # then do dhvap = E_gas - E_liquid + RT
                run_dhvap_analysis(
                    job_dirs=[str(pathlib.Path(self.base_dir) / job_id) for job_id in tuple_],
                )
                for tuple_ in job_ids
            ]

            dhvap_results = [future.result()["dhvap"] for future in dhvap_futures]

            estimate = {
                "mean": float(numpy.mean(dhvap_results)),
                "std": float(numpy.std(dhvap_results)),
                "units": "kcal/mol",
            }

        else:
            raise ValueError(f"Unknown target tag {target_config['tag']}")

        logger.info(
            "Estimated %s for target %s (force field %s, %d molecules, %d replicates): %.3f ± %.3f %s",
            target_config["tag"],
            target_config["id"],
            force_field,
            n_molecules,
            n_replicates,
            estimate["mean"],
            estimate["std"],
            estimate["units"],
        )

        return estimate

    def estimate_dataset(
        self,
        dataset: datasets.Dataset,  # should be something that unpacks to DataEntry on iteration
        tensor_force_field: tyff.TensorForceField,
        force_field: str,
        n_molecules: int,
        n_replicates: int = 3,
    ):
        raise NotImplementedError()

    def run(self, compute_configs: Sequence[BaseComputeConfig]):
        """Submit a batch and block until all complete."""
        pending = self._submit_compute_batch(compute_configs)

        return self._drain(pending)

    def wait(self):
        """Block until every future queued by submit_target/submit_target_batch completes.

        Call this once after all desired submit_target(_batch) calls have been
        made, so Parsl can actually run them concurrently in the meantime.
        Returns results/errors per job and clears the pending queue.
        """
        with open(pathlib.Path(self.base_dir) / "target_job_map.json", "w") as f:
            json.dump(
                # keys are tuples, so just serialize key-val pairs as lists
                [[list(k), v] for k, v in self._target_compute_mapping.items()],
                f,
                indent=4,
            )

        results = self._drain(self._pending)
        self._pending = []
        return results

    @staticmethod
    def _drain(pending):
        # map each future back to its position so results keep submission order,
        # while the progress bar advances in completion order
        index_of = {item["future"]: i for i, item in enumerate(pending)}
        STAGES = list(dict.fromkeys(s for item in pending for s in item.get("stages", {})))
        results = [None] * len(pending)

        with Progress(
            "[progress.description]{task.description}",
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TextColumn("{task.fields[timing]}"),
        ) as progress:
            task = progress.add_task("Jobs", total=len(pending), timing="")

            # one row per stage. Jobs short-circuited in _common_run have no stage
            # futures and count as done for every stage; the rest advance a row
            # whenever that stage's future finishes (successfully or not), and
            # update that row's per-job timing (mean and max over jobs whose stage
            # actually ran). Parsl runs these callbacks on its own threads;
            # Progress is thread-safe, and the lock guards the duration lists.
            n_already_done = sum(not item.get("stages") for item in pending)
            durations: dict[str, list[float]] = {stage: [] for stage in STAGES}
            durations_lock = threading.Lock()

            def on_stage_done(future, stage, stage_task):
                duration = _stage_duration(future)
                timing = None
                if duration is not None:
                    with durations_lock:
                        durations[stage].append(duration)
                        values = durations[stage]
                        timing = (
                            f"mean {_format_duration(sum(values) / len(values))} · max {_format_duration(max(values))}"
                        )
                if timing is None:
                    progress.advance(stage_task)
                else:
                    progress.update(stage_task, advance=1, timing=timing)

            for stage in STAGES:
                stage_task = progress.add_task(f"  {stage}", total=len(pending), completed=n_already_done, timing="")
                for item in pending:
                    if stage_future := item.get("stages", {}).get(stage):
                        stage_future.add_done_callback(
                            lambda future, stage=stage, stage_task=stage_task: on_stage_done(future, stage, stage_task)
                        )

            for future in as_completed(index_of):
                i = index_of[future]
                item = pending[i]
                try:
                    result = future.result()
                    logger.info("Job with ID %s completed successfully", item["job_id"])
                    results[i] = {"job_id": item["job_id"], "result": result}
                except Exception as e:
                    logger.info("Job with ID %s errored with %s", item["job_id"], e)
                    logger.info("current value is: %s", item)
                    results[i] = {"job_id": item["job_id"], "error": str(e)}
                progress.advance(task)

        return results

    def _run_liquid_workflow(self, compute_config: BaseComputeConfig) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        return self._common_run(
            compute_config=compute_config,
        )

    def _run_gas_workflow(self, compute_config: BaseComputeConfig) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        assert compute_config["n_molecules"] == 1, (
            f"Gas workflow only supports single-molecule simulations, but got {compute_config['n_molecules']=}"
            f"and, more generally, {compute_config=}"
        )

        return self._common_run(
            compute_config=compute_config,
        )

    def _common_run(self, compute_config: BaseComputeConfig) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Common code in _run_liquid_workflow and _run_gas_workflow."""
        job_id = make_job_id(compute_config)
        job_dir = get_job_paths(self.base_dir, job_id)["root"]

        pathlib.Path(job_dir).mkdir(exist_ok=True)

        logger.debug("Job %s is for compute config %s", job_id, compute_config)

        with open(f"{job_dir}/compute_config.json", "w") as f:
            json.dump(
                compute_config,
                f,
                indent=4,
            )

        if (pathlib.Path(job_dir, "ensemble_averages.json").exists()) and (
            pathlib.Path(job_dir, "jacobian.pt").exists()
        ):
            logger.info("Job %s already has results, not resubmitting", job_id)
            # already done, skip

            # bit of a hack + assumes some file structure
            files = ProductionFiles(
                topology=File(f"{job_dir}/production_topology.pdb"),
                dcd_trajectory=File(f"{job_dir}/production_trajectory.dcd"),
                msgpack_trajectory=File(f"{job_dir}/production_trajectory.msgpack"),
                log=File(f"{job_dir}/production.log"),
                state_data=File(f"{job_dir}/production.csv"),
                system=File(f"{job_dir}/production_system.xml"),
                integrator=File(f"{job_dir}/production_integrator.xml"),
                checkpoint=File(f"{job_dir}/production_checkpoint.chk"),
            )

            # wrap in a real AppFuture (not a plain dict) so callers can
            # uniformly call .result() regardless of which branch ran
            # no stage futures: every stage of this job already finished in an earlier run
            return {"job_id": job_id, "future": _completed_future({"files": files}), "stages": {}}

        else:
            logger.info("Job %s submitted (step logs in %s)", job_id, job_dir)

        pack_future = prepare_packed_topology(job_dir)

        setup_future = prepare_openmm_system(pack_future, job_dir)

        minimize_future = minimize_energy(setup_future, job_dir)

        equilibration_future = run_equilibration(
            equilibration_config=None,
            minimization_future=minimize_future,
            job_dir=job_dir,
        )

        production_future = run_production(
            production_config=None,
            equilibration_future=equilibration_future,
            job_dir=job_dir,
        )

        jacobian_future = create_jacobian(
            production_future=production_future,
            job_dir=job_dir,
            reference_force_field_path=pathlib.Path(self.base_dir) / "reference_force_field.json",
        )

        return {
            "job_id": job_id,
            "future": jacobian_future,
            "stages": {
                "Packing": pack_future,
                "System setup": setup_future,
                "Minimization": minimize_future,
                "Equilibration": equilibration_future,
                "Production": production_future,
                "Jacobian": jacobian_future,
            },
        }

    def shutdown(self):
        from tyff._logging import _detach, stop_logging_to_file

        self._dfk.cleanup()
        parsl.clear()

        if self._parsl_log_handler is not None:
            for name in ("parsl", "concurrent.futures"):
                _detach(logging.getLogger(name), self._parsl_log_handler)
            self._parsl_log_handler.close()
            self._parsl_log_handler = None
            logging.getLogger("parsl").setLevel(self._parsl_original_level)

        logger.info("Shut down SimulationWorkflow in %s", self.base_dir)

        stop_logging_to_file(self._log_handler)

    def __enter__(self):
        parsl.clear()

        # Attached once per workflow (not per submission) and closed in shutdown(). Equivalent to
        # parsl.set_file_logger, which doesn't close its handler when unregistered.
        from tyff._logging import _attach, _to_level

        level = _to_level(self._parsl_log_level)

        handler = logging.FileHandler(pathlib.Path(self.base_dir) / "parsl_log.log", encoding="utf-8")
        handler.setLevel(level)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(processName)s %(threadName)s %(name)s:%(lineno)d %(levelname)s: %(message)s"
            )
        )

        parsl_logger = logging.getLogger("parsl")
        self._parsl_original_level = parsl_logger.level
        if parsl_logger.level == logging.NOTSET or parsl_logger.level > level:
            parsl_logger.setLevel(level)

        for name in ("parsl", "concurrent.futures"):
            _attach(logging.getLogger(name), handler)
        self._parsl_log_handler = handler

        self._dfk = parsl.load(self._config)

        return self

    def __exit__(self, *args):
        self.wait()
        self.shutdown()
