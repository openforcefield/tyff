import json
from pathlib import Path

import openff.toolkit
import pytest
import torch
from openff.utilities import has_executable

from tyff.compute.configs import gpu_config, local_config
from tyff.converters import topologies_for
from tyff.targets import thermo
from tyff.targets.thermo import compute_properties, create_dataset, load_remote_observables, predict, simulate

# this variable is magically detected by pytest, important that it is defined at module level
pytestmark = pytest.mark.gpu

# turn on to store simulation results in local path for debugging/iteration, otherwise (as in CI)
# let pytest start everything fresh in a temporary directory
USE_LOCAL_FILES = False


class TestEnthalpyOfVaporization:
    def test_enthalpy_of_vaporization(self, tmp_path):

        dataset = create_dataset(
            *[
                {  # type: ignore
                    "id": "methanol",
                    "tag": "enthalpy_of_vaporization",
                    "x": [1.0],
                    "smiles": ["CO"],
                    "temperature": 300.0,
                    "pressure": 101.325,
                    "value": 38.3,
                    "std": 0.01,  # arbitrary/unused
                    "units": "kJ/mol",
                    "source": "test_source",
                }
            ]
        )

        # I could be forgetting a cleaner way of going from SMIRNOFF + set[SMILES] -> TensorForceField
        _topologies, tensor_force_field = topologies_for(
            smiles_set={*thermo.extract_smiles(dataset)},
            smirnoff_force_field=openff.toolkit.ForceField("openff-2.3.0.offxml"),
        )

        parsl_config = gpu_config() if has_executable("nvidia-smi") else local_config(max_workers=6)

        simulate(
            parsl_config=parsl_config,
            tensor_force_field=tensor_force_field,
            epoch_dir=Path("vaporization") if USE_LOCAL_FILES else tmp_path,
            thermo_data=dataset,
            smirnoff_force_field="openff-2.3.0.offxml",
            n_replicates=3,
            n_molecules=400,
        )

        y_ref, y_ref_std, y_pred, y_pred_std = predict(
            dataset=dataset,
            tensor_force_field=tensor_force_field,
            epoch_dir=Path("vaporization") if USE_LOCAL_FILES else tmp_path,
        )

        assert not torch.isnan(torch.stack([y_ref, y_ref_std, y_pred, y_pred_std])).any()

        # experimental value is around 38 kJ/mol = ~9 kcal/mol,
        # could get away with much smaller range
        assert 8 < y_pred < 10, f"{y_pred=} {y_ref=}, {y_pred_std=}, {y_ref_std=}"


class TestEnthalpyOfMixing:
    def test_enthalpy_of_mixing(self, tmp_path):

        dataset = create_dataset(
            *[
                {  # type: ignore
                    "id": "foo",
                    "tag": "enthalpy_of_mixing",
                    "x": [0.8, 0.2],
                    "smiles": ["O", "CCO"],
                    "temperature": 298.15,
                    "pressure": 101.325,
                    "value": -0.765,
                    "std": 0.01,  # arbitrary/unused
                    "units": "kJ/mol",
                    "source": "test_source",
                }
            ]
        )

        _topologies, tensor_force_field = topologies_for(
            smiles_set={smiles for smiles_list in dataset["smiles"] for smiles in smiles_list},
            smirnoff_force_field=openff.toolkit.ForceField("openff-2.3.0.offxml"),
        )

        parsl_config = gpu_config() if has_executable("nvidia-smi") else local_config(max_workers=6)

        simulate(
            parsl_config=parsl_config,
            tensor_force_field=tensor_force_field,
            epoch_dir=Path("mixing") if USE_LOCAL_FILES else tmp_path,
            thermo_data=dataset,
            smirnoff_force_field="openff-2.3.0.offxml",
            n_replicates=3,
            n_molecules=480,
        )

        y_ref, y_ref_std, y_pred, y_pred_std = predict(
            dataset=dataset,
            tensor_force_field=tensor_force_field,
            epoch_dir=Path("mixing") if USE_LOCAL_FILES else tmp_path,
        )

        assert not torch.isnan(torch.stack([y_ref, y_ref_std, y_pred, y_pred_std])).any()

        # experimental value is around -0.7 kJ/mol, but it should be negative (for all concentrations)
        # and numerically somewhere in the few 0.1s of kJ/mol. But for shorter runs it is overpredicted
        #
        assert -1 < y_pred < 1, f"{y_pred=} {y_ref=}, {y_pred_std=}, {y_ref_std=}"


class TestDensity:
    def test_nonstandard_pressure(self, tmp_path):

        dataset = create_dataset(
            *[
                {  # type: ignore
                    "id": "high_pressure_water" if pressure == 101325 else "low_pressure_water",
                    "tag": "density",
                    "x": [1.0],
                    "smiles": ["O"],
                    "temperature": 298.15,
                    "pressure": pressure,
                    "value": density,
                    "std": 0.01,
                    "units": "g/mL",
                    "source": "test_source",
                }
                for index, (pressure, density) in enumerate(zip([101.325, 101325], [1.0, 1.05]))
            ]
        )

        _topologies, tensor_force_field = topologies_for(
            smiles_set={*thermo.extract_smiles(dataset)},
            smirnoff_force_field=openff.toolkit.ForceField("openff-2.3.0.offxml"),
        )

        parsl_config = gpu_config() if has_executable("nvidia-smi") else local_config(max_workers=6)
        epoch_dir = Path("nonstandard_pressure") if USE_LOCAL_FILES else tmp_path

        simulate(
            parsl_config=parsl_config,
            tensor_force_field=tensor_force_field,
            epoch_dir=epoch_dir,
            thermo_data=dataset,
            smirnoff_force_field="openff-2.3.0.offxml",
            n_replicates=3,
            n_molecules=480,
        )

        # TODO: Replace with estimate_target
        # this basically just opens up the middle of predict() since we want values from individual
        # entries, not statistics over the entire dataset
        with open(epoch_dir / "simulations" / "target_job_map.json") as f:
            target_compute_mapping = {tuple(k): v for k, v in json.load(f)}

        for key, val in target_compute_mapping.items():
            if key[0] == "low_pressure_water":
                low_pressure_job_ids = val
            elif key[0] == "high_pressure_water":
                high_pressure_job_ids = val

        assert 3 == len(low_pressure_job_ids) == len(high_pressure_job_ids), (
            f"{low_pressure_job_ids=}, {high_pressure_job_ids=}"
        )

        high_pressure_results = compute_properties(
            dataset=dataset.filter(lambda x: "high" in x["id"]),
            observables=load_remote_observables(
                force_field_per_epoch=tensor_force_field,
                base_dir=epoch_dir,
                job_ids=[x for sublist in high_pressure_job_ids for x in sublist],
            ),
            epoch_dir=epoch_dir,
        )

        low_pressure_results = compute_properties(
            dataset=dataset.filter(lambda x: "low" in x["id"]),
            observables=load_remote_observables(
                force_field_per_epoch=tensor_force_field,
                base_dir=epoch_dir,
                job_ids=[x for sublist in low_pressure_job_ids for x in sublist],
            ),
            epoch_dir=epoch_dir,
        )

        # 0th index is the mean, 1th index is the std
        assert high_pressure_results[0] > low_pressure_results[0], (
            f"{high_pressure_results=}, {low_pressure_results=}, "
        )
