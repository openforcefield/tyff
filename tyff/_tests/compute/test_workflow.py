import json

import parsl
import pytest
import torch

from tyff._constants import R
from tyff.compute.configs import local_config
from tyff.compute.workflow import SimulationWorkflow
from tyff.targets.thermo import compute_properties, create_dataset


def _entry(target_id: str, tag: str) -> dict:
    smiles, x = {
        "density": (["O"], [1.0]),
        "enthalpy_of_vaporization": (["CO"], [1.0]),
        "enthalpy_of_mixing": (["O", "CCO"], [0.8, 0.2]),
    }[tag]

    return {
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

        assert mean["tag"] == tag
        assert mean["value"].item() == expected
        assert std["std"].item() == pytest.approx(0.0, abs=1e-9)  # replicates are identical


class TestSimulationWorkflow:
    def test_init(self, tmp_path):
        # Test that the SimulationWorkflow can be initialized without errors
        with SimulationWorkflow(base_dir=tmp_path, parsl_config=local_config()):
            with open(tmp_path / "workflow.log") as log_file:
                lines = log_file.readlines()

                assert "Initialized" in lines[0]
                assert str(tmp_path) in lines[0]

            parsl.clear()

        assert (tmp_path / "simulations" / "target_job_map.json").exists()
