import json
import logging
import re
from concurrent.futures import Future

import parsl
import pytest
import torch
from datasets import Dataset
from openff.toolkit import ForceField

from tyff._constants import R
from tyff.compute.configs import local_config
from tyff.compute.jobs import make_job_id
from tyff.compute.prep import (
    _make_liquid_density_compute_configs,
)
from tyff.compute.workflow import SimulationWorkflow, TargetComputeKey
from tyff.converters import topologies_for
from tyff.molecule import map_smiles
from tyff.targets.thermo import (
    DataEntry,
    _recreate_id,
    compute_properties,
    create_dataset,
    extract_smiles,
)


def _entry(target_id: str, tag: str) -> DataEntry:
    smiles, x = {
        "density": (["O"], [1.0]),
        "enthalpy_of_vaporization": (["CO"], [1.0]),
        "enthalpy_of_mixing": (["O", "CCO"], [0.8, 0.2]),
    }[tag]

    entry = DataEntry(
        {
            "id": target_id,
            "tag": tag,
            "smiles": smiles,
            "x": x,
            "temperature": 298.0,
            "pressure": 101.325,
            "value": 1.0,
            "std": 0.1,
            "units": "g/mL" if tag == "density" else "kcal/mol",
            "source": "test",
        }
    )

    if target_id in ("", None):
        return _recreate_id(entry)
    else:
        return entry


@pytest.fixture
def workflow(tmp_path, monkeypatch) -> SimulationWorkflow:
    """A workflow laid out like one made by `simulate` that records compute jobs instead of running them."""
    (tmp_path / "simulations").mkdir()

    workflow = SimulationWorkflow(base_dir=str(tmp_path / "simulations"), parsl_config=local_config())

    workflow.submitted_configs = []  # type: ignore[attr-defined]

    def record(compute_configs):
        workflow.submitted_configs.extend(compute_configs)  # type: ignore[attr-defined]

        return []

    monkeypatch.setattr(workflow, "_submit_compute_batch", record)

    return workflow


class TestTargetJobMap:
    @pytest.mark.parametrize(
        "tag, n_jobs_per_replicate",
        [
            ("density", 1),  # liquid
            ("enthalpy_of_vaporization", 2),  # liquid and gas
            ("enthalpy_of_mixing", 3),  # mixture and each of its two components
        ],
    )
    def test_key_includes_tag(self, workflow, tag, n_jobs_per_replicate):
        [row] = [*create_dataset(_entry("target", tag))]

        workflow.submit_target(row, force_field="ff.offxml", n_molecules=100, n_replicates=2)

        assert list(workflow._target_compute_mapping) == [("target", tag, "ff.offxml", 100, 2)]

        replicates = workflow._target_compute_mapping[("target", tag, "ff.offxml", 100, 2)]

        assert [len(replicate) for replicate in replicates] == [n_jobs_per_replicate] * 2
        assert len({job_id for replicate in replicates for job_id in replicate}) == 2 * n_jobs_per_replicate

    def test_same_id_with_different_tags_is_tracked_separately(self, workflow):
        for row in create_dataset(
            _entry("same_id", "density"),
            _entry("same_id", "enthalpy_of_vaporization"),
        ):
            workflow.submit_target(row, force_field="ff.offxml", n_molecules=100, n_replicates=1)

        assert set(workflow._target_compute_mapping) == {
            ("same_id", "density", "ff.offxml", 100, 1),
            ("same_id", "enthalpy_of_vaporization", "ff.offxml", 100, 1),
        }

    @pytest.mark.parametrize(
        "tag, expected",
        [
            ("enthalpy_of_vaporization", pytest.approx(8.0 + R * 298.0)),
            ("enthalpy_of_mixing", pytest.approx(-0.1, abs=1e-9)),
        ],
    )
    def test_job_map_from_wait_can_be_used_to_compute_properties(self, tmp_path, workflow, tag, expected):
        """Jobs from the real prep code -> map written by `wait` -> read back by `compute_properties`."""
        dataset = create_dataset(_entry("target", tag))
        [row] = [*dataset]

        workflow.submit_target(row, force_field="ff.offxml", n_molecules=100, n_replicates=2)
        workflow.wait()

        # parsed the way `compute_properties` and `predict` do it
        with open(tmp_path / "simulations" / "target_job_map.json") as f:
            job_map = {tuple(k): v for k, v in json.load(f)}

        assert list(job_map) == [("target", tag, "ff.offxml", 100, 2)]

        job_ids = [job_id for replicate in job_map[("target", tag, "ff.offxml", 100, 2)] for job_id in replicate]

        # kcal/mol, chosen so that dhvap = -2.0 - (-1000.0 / 100) + R T and dhmix = -9.7 - (0.8 * -9.0 + 0.2 * -12.0)
        smiles = row["smiles"]
        if tag == "enthalpy_of_vaporization":
            energies = {
                ("gas", (smiles[0],)): -2.0,
                ("liquid", (smiles[0],)): -1000.0,
            }
        else:
            energies = {
                ("liquid", tuple(smiles)): -970.0,
                ("liquid", (smiles[0],)): -900.0,
                ("liquid", (smiles[1],)): -1200.0,
            }

        observables = dict()

        # jobs are submitted replicate by replicate in the same order as they are recorded in the map
        for job_id, compute_config in zip(job_ids, workflow.submitted_configs, strict=True):
            (tmp_path / "simulations" / job_id).mkdir()
            (tmp_path / "simulations" / job_id / "compute_config.json").write_text(json.dumps(compute_config))

            observables[job_id] = {
                "potential_energy": torch.tensor(
                    energies[(compute_config["tag"], tuple(compute_config["smiles"]))],
                    dtype=torch.float64,
                )
            }

            # add in estimated enthalpy for liquid phase
            if compute_config["n_molecules"] > 1:
                observables[job_id]["enthalpy"] = observables[job_id]["potential_energy"] + 0.5

        [(mean, std)] = compute_properties(dataset, observables, tmp_path)

        assert mean.item() == expected
        assert std.item() == pytest.approx(0.0, abs=1e-9)  # replicates are identical


class TestSimulationWorkflow:
    def test_init(self, tmp_path):
        # Test that the SimulationWorkflow can be initialized without errors
        with SimulationWorkflow(base_dir=tmp_path, parsl_config=local_config()):
            with open(tmp_path / "workflow.log") as log_file:
                lines = log_file.readlines()

                assert "Initialized" in lines[0]
                assert str(tmp_path) in lines[0]

            parsl.clear()

        assert (tmp_path / "target_job_map.json").exists()


@pytest.fixture
def workflow_no_run(tmp_path, monkeypatch):
    """
    SimulationWorkflow mocked to not _run_, just plan out jobs (look in self._pending)
    """

    def fake_submit_compute(self, compute_config):
        future = Future()
        future.set_result({"files": None})
        return {
            "job_id": make_job_id(compute_config),
            "future": future,
            "stages": {},
            "compute_config": compute_config,  # extra key, handy for assertions
        }

    monkeypatch.setattr(SimulationWorkflow, "_submit_compute", fake_submit_compute)
    # don't use `with`: __enter__ loads Parsl, and __exit__ calls wait() and shutdown()
    return SimulationWorkflow(base_dir=str(tmp_path / "wf"), parsl_config=None)


@pytest.mark.parametrize("n_replicates", [1, 2, 5])
def test_duplicate_jobs_submitted_only_one(caplog, workflow_no_run, n_replicates):
    """
    Test that, when targets have duplicate simulations associated with them, duplicates are not
    run multiple times.

    In this case, run a dhmix estimate at two different concentrations; the pure
    components should be de-duplicated.

    See https://github.com/openforcefield/tyff/issues/149.
    """
    two_mixtures_dataset: Dataset = create_dataset(
        *[
            {  # type: ignore
                "id": name,
                "tag": "enthalpy_of_mixing",
                "smiles": [map_smiles(smiles) for smiles in ["O", "CCO"]],
                "x": [offset, 1.0 - offset],
                "temperature": 298.15,
                "pressure": 101.325,
                "value": 0.4321,
                "std": 0.0025,
                "units": "kcal/mol",
                "source": "",
            }
            for name, offset in zip(["mix1", "mix2"], [0.4, 0.5])
        ]
    )

    corresponding_pure_targets = [
        {
            "id": f"pure_{name}",
            "tag": "density",
            "smiles": [map_smiles(smiles)],
            "x": [1.0],
            "temperature": 298.15,
            "pressure": 101.325,
            "value": None,  # hack
            "std": 0.001,
            "units": "g/mL",
            "source": "",
        }
        for name, smiles in zip(["water", "ethanol"], ["O", "CCO"])
    ]

    _, tensor_force_field = topologies_for(
        smiles_set={*extract_smiles(two_mixtures_dataset)},
        smirnoff_force_field=ForceField("openff-2.3.0.offxml"),
    )

    with caplog.at_level(logging.DEBUG):
        workflow_no_run.submit_dataset(
            dataset=two_mixtures_dataset,
            tensor_force_field=tensor_force_field,
            force_field="openff-2.3.0.offxml",
            n_molecules=256,
            n_replicates=n_replicates,
        )

    # expected behavior is to not submit duplicate pure simulations
    n_pure_simulations = 2  # pure water, pure ethanol
    n_mixture_simulations = 2  # 40-60 and 50-50 water-ethanol
    n_jobs_expected = n_replicates * (n_pure_simulations + n_mixture_simulations)

    # for 2 concentrations, there should be 2 skipped jobs (pure component for second entry) per replicate
    n_jobs_skipped = n_replicates * 2

    assert n_jobs_skipped == len(re.findall("Not resub", caplog.text))

    # check that the expected IDs are the ones skipped - somewhat hacky as calling
    # this deep into a stack of private methods is unstable

    # this is a list (len n_replicates) of tuples (each len 2, because of number of skipped jobs in each replicate)
    _expected_skipped_job_ids: list[tuple[str, str]] = [
        [
            make_job_id(
                _make_liquid_density_compute_configs(
                    data_entry=pure_entry,
                    force_field="openff-2.3.0.offxml",
                    n_molecules=256,
                    n_replicates=n_replicates,
                )[i][0]
            )
            for pure_entry in corresponding_pure_targets
        ]
        for i in range(n_replicates)
    ]

    # flatten list of list(-like) to set, since it was already too golf-y above
    expected_skipped_job_ids: set[str] = {item for sublist in _expected_skipped_job_ids for item in sublist}

    assert len(expected_skipped_job_ids) == n_replicates * 2

    assert n_jobs_skipped == len(expected_skipped_job_ids)

    found_skipped_job_ids = set()

    # caplog.records gives message _without formatting_, record_tuples formats
    for _logger, _level, message in caplog.record_tuples:
        match = re.search(r"\b[0-9a-f]{64}\b", message)

        if match is None:
            continue

        found_skipped_job_ids.add(match.group())

    assert found_skipped_job_ids == expected_skipped_job_ids

    # just safeguard against this changing/accidentally being zero
    assert len(workflow_no_run._pending) > 0

    assert len(workflow_no_run._pending) == n_jobs_expected, (
        f"Expected {n_jobs_expected} ({n_replicates} * ({n_pure_simulations} + {n_mixture_simulations}) ), "
        f"found {len(workflow_no_run._pending)}"
    )

    mapped_ids = {
        job_id for reps in workflow_no_run._target_compute_mapping.values() for rep in reps for job_id in rep
    }
    pending_ids = {pending_job["job_id"] for pending_job in workflow_no_run._pending}

    # every mapped job was submitted, and vice versa
    assert mapped_ids == set(pending_ids)

    # make sure that, when a job skipped in de-duplication logic, it's still added to the mapping
    target_compute_keys = [
        TargetComputeKey(
            entry["id"],
            entry["tag"],
            "openff-2.3.0.offxml",
            256,
            n_replicates,
        )
        for entry in two_mixtures_dataset
    ]

    assert len(workflow_no_run._target_compute_mapping[target_compute_keys[0]]) == n_replicates
    assert len(workflow_no_run._target_compute_mapping[target_compute_keys[1]]) == n_replicates

    for found_key, list_of_replicates in workflow_no_run._target_compute_mapping.items():
        assert found_key in target_compute_keys

        # each target should have n_replicates of jobs associated
        assert len(list_of_replicates) == n_replicates

        # and each of these replicates should have 3 (for the case of dhmix) jobs within them
        for replicate in list_of_replicates:
            assert len(replicate) == 3


@pytest.mark.parametrize("n_replicates", [1, 3])
def test_liquid_density_deduplicates_with_non_density_target(caplog, workflow_no_run, n_replicates):
    """
    When a liquid density job is already planned from a density target, do not add a duplicate job
    for the density phase of an estimate for a different target which includes a liquid simulation
    but does not have a value for target density (when other parameters are the same)

    See https://github.com/openforcefield/tyff/issues/262
    """

    TEMPERATURE = 300.0
    PRESSURE = 110.0

    pure_targets = [
        {
            "id": "",
            "tag": "density",
            "smiles": [map_smiles("CCO")],
            "x": [1.0],
            "temperature": TEMPERATURE,
            "pressure": PRESSURE,
            "value": 0.785,
            "std": 0.001,
            "units": "g/mL",
            "source": "",
        },
        {
            "id": "",
            "tag": "density",
            "smiles": [map_smiles("O")],
            "x": [1.0],
            "temperature": TEMPERATURE,
            "pressure": PRESSURE,
            "value": 1.0,
            "std": 0.001,
            "units": "g/mL",
            "source": "",
        },
    ]

    mix_target = [
        {
            "id": "",
            "tag": "enthalpy_of_mixing",
            "smiles": [map_smiles(smiles) for smiles in ["O", "CCO"]],
            "x": [0.5, 0.5],
            "temperature": TEMPERATURE,
            "pressure": PRESSURE,
            "value": 0.4321,
            "std": 0.0025,
            "units": "kcal/mol",
            "source": "",
        }
    ]

    combined_targets = pure_targets + mix_target

    thermo_data = create_dataset(*combined_targets)

    _, tensor_force_field = topologies_for(
        smiles_set={*extract_smiles(thermo_data)},
        smirnoff_force_field=ForceField("openff-2.3.0.offxml"),
    )

    with caplog.at_level(logging.DEBUG):
        workflow_no_run.submit_dataset(
            dataset=thermo_data,
            tensor_force_field=tensor_force_field,
            force_field="openff-2.3.0.offxml",
            n_molecules=256,
            n_replicates=n_replicates,
        )

    # pure_targets alone should spawn two pending jobs (pure water, pure ethanol),
    # mix_target alone should spawn three pending jobs (pure water, pure ethanol, mixture),
    # but the common two jobs (pure water, pure ethanol) should be detected and not repeated
    assert len(workflow_no_run._pending) == 3 * n_replicates
