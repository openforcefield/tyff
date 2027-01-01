import copy
import itertools
import json
import statistics
import typing

import pytest
import torch
from datasets import Dataset
from pydantic import TypeAdapter

import tyff.mm
import tyff.utils.dataset
from tyff._constants import R
from tyff.exceptions import IncompatibleUnitsError
from tyff.molecule import map_smiles
from tyff.targets.thermo import (
    DataEntry,
    compute_properties,
    create_dataset,
    create_from_evaluator,
    extract_smiles,
    load_remote_observables,
    predict,
)


@pytest.fixture
def mock_density_pure() -> DataEntry:
    return TypeAdapter(DataEntry).validate_python(
        {
            "id": "",
            "tag": "density",
            "smiles": [map_smiles(smiles) for smiles in ["CO"]],
            "x": [1.0],
            "temperature": 298.15,
            "pressure": 1.0,
            "value": 0.785,
            "std": 0.001,
            "units": "g/mL",
            "source": "",
        }
    )


@pytest.fixture
def mock_density_binary() -> DataEntry:
    return TypeAdapter(DataEntry).validate_python(
        {
            "id": "",
            "tag": "density",
            "smiles": [map_smiles(smiles) for smiles in ["CCO", "CO"]],
            "x": [0.5, 0.5],
            "temperature": 298.15,
            "pressure": 1.0,
            "value": 0.9,
            "std": 0.002,
            "units": "g/mL",
            "source": "",
        }
    )


@pytest.fixture
def mock_hvap() -> DataEntry:
    return TypeAdapter(DataEntry).validate_python(
        {
            "tag": "enthalpy_of_vaporization",
            "smiles": [map_smiles(smiles) for smiles in ["CCCC"]],
            "x": [1.0],
            "temperature": 298.15,
            "pressure": 1.0,
            "value": 1.234,
            "std": 0.004,
            "units": "kcal/mol",
            "source": "",
        }
    )


@pytest.fixture
def mock_hmix() -> DataEntry:
    return TypeAdapter(DataEntry).validate_python(
        {
            "tag": "enthalpy_of_mixing",
            "smiles": [map_smiles(smiles) for smiles in ["CCO", "CO"]],
            "x": [0.5, 0.5],
            "temperature": 298.15,
            "pressure": 1.0,
            "value": 0.4321,
            "std": 0.0025,
            "units": "kcal/mol",
            "source": "",
        }
    )


def test_create_dataset(mock_density_pure, mock_density_binary):
    expected_entries = [mock_density_pure, mock_density_binary]

    dataset = create_dataset(*expected_entries)
    assert len(dataset) == 2

    entries = list(tyff.utils.dataset.iter_dataset(dataset))

    for actual, expected in zip(entries, expected_entries):
        assert actual == expected


@pytest.mark.parametrize(
    "tag,good_unit,okay_unit,bad_unit",
    [
        ("density", "g/mL", "kg/dL", "kcal/mol"),
        ("enthalpy_of_vaporization", "kcal/mol", "kJ/mol", "g/mL"),
        ("enthalpy_of_mixing", "kcal/mol", "kJ/mol", "g/mL"),
    ],
)
def test_create_dataset_bad_units(tag, good_unit, okay_unit, bad_unit):
    data = {
        "tag": tag,
        "smiles": [map_smiles(smiles) for smiles in ["CCCC"]],
        "x": [1.0],
        "temperature": 298.15,
        "pressure": 1.0,
        "value": 1.234,
        "std": 0.004,
        "units": bad_unit,
        "source": "",
    }

    with pytest.raises(
        IncompatibleUnitsError,
        match=f"{tag} data must be in units compatible with {good_unit}",
    ):
        create_dataset(data)

    # compatible with, but not literally the same as g/mL should be accepted
    data_with_okay_units = copy.deepcopy(data)
    data_with_okay_units["units"] = okay_unit

    create_dataset(data_with_okay_units)  # should not raise


@pytest.mark.parametrize("make_std_none", [True, False])
def test_unit_and_values_are_converted(mock_density_pure, make_std_none):
    from openff.toolkit import Quantity

    assert 0.785 == Quantity(
        mock_density_pure["value"],
        mock_density_pure["units"],
    ).m_as("g/mL")

    mock_density_pure["value"] *= 1000
    mock_density_pure["units"] = "kg/m^3"

    if make_std_none:
        mock_density_pure["std"] = None
    else:
        mock_density_pure["std"] *= 1000

    dataset = create_dataset(mock_density_pure)

    def _check(dataset: Dataset):
        assert len(dataset) == 1

        entry_in_dataset = dataset[0]

        assert entry_in_dataset["units"] == "g/mL"

        # conversions likely hit float rounding
        assert 0.785 == pytest.approx(
            Quantity(
                entry_in_dataset["value"],
                entry_in_dataset["units"],
            ).m_as("g/mL")
        )

        if not make_std_none:
            assert 0.001 == pytest.approx(
                Quantity(
                    entry_in_dataset["std"],
                    entry_in_dataset["units"],
                ).m_as("g/mL")
            )

    _check(dataset)

    # running an entry through create_dataset twice shouldn't break it
    _check(create_dataset(dataset[0]))

    # check inputs *not* mutated when calling create_dataset - possibly a design to be reversed in the future
    assert mock_density_pure["value"] == 785
    assert mock_density_pure["units"] == "kg/m^3"

    if make_std_none:
        assert mock_density_pure["std"] is None
    else:
        assert mock_density_pure["std"] == 1.0  # kg/m^3


def test_extract_smiles(mock_density_pure, mock_density_binary):
    dataset = create_dataset(mock_density_pure, mock_density_binary)
    smiles = extract_smiles(dataset)

    expected_smiles = [
        "[C:1]([C:2]([O:3][H:9])([H:7])[H:8])([H:4])([H:5])[H:6]",
        "[C:1]([O:2][H:6])([H:3])([H:4])[H:5]",
    ]
    assert smiles == expected_smiles


def test_create_from_evaluator(data_dir):
    dataset = create_from_evaluator(dataset_file=data_dir / "evaluator_mock.json")

    entries = list(tyff.utils.dataset.iter_dataset(dataset))
    expected = {
        "id": None,
        "smiles": [
            "[C:1]([C:2]([O:3][H:9])([H:7])[H:8])([H:4])([H:5])[H:6]",
            "[O:1]([H:2])[H:3]",
        ],
        "x": [
            0.48268,
            0.51732,
        ],
        "temperature": 298.15,
        "pressure": 101.3,
        "value": 0.99,
        "std": 0.000505,
        "units": "g/mL",
        "source": "mock",
        "tag": "density",
    }
    assert entries[0] == expected

    assert len(entries) == 3

    hvap, hmix = entries[1], entries[2]

    assert hvap["tag"] == "enthalpy_of_vaporization"
    assert hvap["smiles"] == ["[C:1]([C:2]([O:3][H:9])([H:7])[H:8])([H:4])([H:5])[H:6]"]
    assert hvap["x"] == [1.0]
    assert hvap["units"] == "kcal/mol"
    assert hvap["value"] == pytest.approx(10.0)
    assert hvap["std"] == pytest.approx(0.1)

    assert hmix["tag"] == "enthalpy_of_mixing"
    assert len(hmix["smiles"]) == 2
    assert hmix["units"] == "kcal/mol"
    assert hmix["value"] == pytest.approx(-0.1)
    assert hmix["std"] == pytest.approx(0.01)


def test_unsupported_property(data_dir):
    with pytest.raises(KeyError):
        _ = create_from_evaluator(dataset_file=data_dir / "missing_property_evaluator.json")


# Everything below works on the on-disk layout written by SimulationWorkflow,
#
#     <epoch_dir>/simulations/target_job_map.json
#     <epoch_dir>/simulations/<job_id>/compute_config.json
#     <epoch_dir>/simulations/<job_id>/ensemble_averages.json
#     <epoch_dir>/simulations/<job_id>/jacobian.pt
#
# so it can be tested on CPU with hand-written job directories and made-up observables instead of running simulations.
# Observables are potential energies in kcal/mol (see tyff/mm/_ops.py), which is also what properties come out as.

# several tests use a single replicate, for which the standard deviation (reported as nan) is not interesting;
# torch warns about this with "std(): degrees of freedom is <= 0 ...", matched here by its prefix since ":" separates
# the fields of a filter
pytestmark = pytest.mark.filterwarnings("ignore:std\\(\\):UserWarning")


def _entry(target_id, tag, smiles, x, temperature=298.15, value=1.0, std=0.1) -> dict:
    _units = {
        "density": "g/mL",
        "enthalpy_of_vaporization": "kcal/mol",
        "enthalpy_of_mixing": "kcal/mol",
        "dielectric_constant": "dimensionless",
        "excess_molar_volume": "mL/mol",
    }
    return {
        "id": target_id,
        "tag": tag,
        "smiles": smiles,
        "x": x,
        "temperature": temperature,
        "pressure": 101.325,
        "value": value,
        "std": std,
        "units": _units.get(tag, "dimensionless"),
        "source": "test",
    }


def _compute_config(tag, smiles, x, n_molecules, temperature=298.15) -> dict:
    return {"tag": tag, "smiles": smiles, "x": x, "n_molecules": n_molecules, "temperature": temperature}


def _write_target_directories_and_entry(epoch_dir, target_id, tag, replicates):
    """Write job directories and a job map entry for one target.

    ``replicates`` has one ``{job_id: compute_config}`` dict per replicate; jobs are listed in the map in dict order.
    """
    simulations = epoch_dir / "simulations"
    simulations.mkdir(exist_ok=True)

    for replicate in replicates:
        for job_id, compute_config in replicate.items():
            (simulations / job_id).mkdir()
            (simulations / job_id / "compute_config.json").write_text(json.dumps(compute_config))

    job_map_path = simulations / "target_job_map.json"
    job_map = json.loads(job_map_path.read_text()) if job_map_path.exists() else []

    # same layout as SimulationWorkflow.wait: a list of [key as a list, value] pairs
    job_map.append([[target_id, tag, "ff.offxml", 100, len(replicates)], [list(r) for r in replicates]])
    job_map_path.write_text(json.dumps(job_map))


def _create_dhvap_replicate_compute_configs(prefix, index, n_molecules=480, temperature=298.0, gas_first=True) -> dict:
    gas = (f"{prefix}gas{index}", _compute_config("gas", ["CO"], [1.0], 1, temperature))
    liquid = (f"{prefix}liquid{index}", _compute_config("liquid", ["CO"], [1.0], n_molecules, temperature))

    return dict([gas, liquid] if gas_first else [liquid, gas])


def _create_dhmix_replicate_compute_configs(
    prefix, index, order=("mixture", "water", "ethanol"), n_molecules=100
) -> dict:
    configs = {
        "mixture": _compute_config("liquid", ["O", "CCO"], [0.8, 0.2], n_molecules),
        "water": _compute_config("liquid", ["O"], [1.0], n_molecules),
        "ethanol": _compute_config("liquid", ["CCO"], [1.0], n_molecules),
    }

    return {f"{prefix}{name}{index}": configs[name] for name in order}


def _energies(enthalpy: bool = False, **energy_by_job_id) -> dict[str, dict[str, torch.Tensor]]:
    """
    energy_by_job_id: job_id -> potential energy in kcal/mol
    enthalpy: if to include enthalpy key, just adds 0.5 kcal/mol to potential energy for testing purposes
    """

    if enthalpy:
        return {
            job_id: {
                "potential_energy": torch.tensor(energy, dtype=torch.float64),
                "enthalpy": torch.tensor(energy + 0.5, dtype=torch.float64),
            }
            for job_id, energy in energy_by_job_id.items()
        }
    else:
        return {
            job_id: {"potential_energy": torch.tensor(energy, dtype=torch.float64)}
            for job_id, energy in energy_by_job_id.items()
        }


class TestEnthalpyOfVaporization:
    @pytest.mark.parametrize("gas_first", [True, False])
    def test_value_does_not_depend_on_job_order(self, tmp_path, gas_first):
        _write_target_directories_and_entry(
            tmp_path,
            "methanol",
            "enthalpy_of_vaporization",
            [_create_dhvap_replicate_compute_configs("", 0, gas_first=gas_first)],
        )
        dataset = create_dataset(_entry("methanol", "enthalpy_of_vaporization", ["CO"], [1.0], 298.0))

        [(mean, _std)] = compute_properties(dataset, _energies(gas0=-2.0, liquid0=-4800.0), tmp_path)

        # E_gas - E_liquid / N + R T = -2.0 - (-4800 / 480) + R * 298, all in kcal/mol
        assert mean.item() == pytest.approx(8.0 + R * 298.0)

    def test_replicates_are_averaged(self, tmp_path):
        gas_and_liquid_energies = [(-2.0, -4800.0), (-2.5, -4850.0), (-1.5, -4760.0)]

        _write_target_directories_and_entry(
            tmp_path,
            "methanol",
            "enthalpy_of_vaporization",
            [_create_dhvap_replicate_compute_configs("", index) for index in range(len(gas_and_liquid_energies))],
        )
        dataset = create_dataset(_entry("methanol", "enthalpy_of_vaporization", ["CO"], [1.0], 298.0))

        observables = dict()
        expected = list()
        for index, (gas, liquid) in enumerate(gas_and_liquid_energies):
            observables.update(_energies(enthalpy=True, **{f"gas{index}": gas, f"liquid{index}": liquid}))
            expected.append(gas - liquid / 480 + R * 298.0)

        [(mean, std)] = compute_properties(dataset, observables, tmp_path)

        assert mean.item() == pytest.approx(statistics.mean(expected))
        assert std.item() == pytest.approx(statistics.stdev(expected))

    def test_gradients_reach_both_phases(self, tmp_path):
        _write_target_directories_and_entry(
            tmp_path, "methanol", "enthalpy_of_vaporization", [_create_dhvap_replicate_compute_configs("", 0)]
        )
        dataset = create_dataset(_entry("methanol", "enthalpy_of_vaporization", ["CO"], [1.0], 298.0))

        gas = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
        liquid = torch.tensor(-4800.0, dtype=torch.float64, requires_grad=True)

        [(mean, _)] = compute_properties(
            dataset,
            {"gas0": {"potential_energy": gas}, "liquid0": {"potential_energy": liquid}},
            tmp_path,
        )
        mean.backward()

        assert gas.grad.item() == pytest.approx(1.0)
        assert liquid.grad.item() == pytest.approx(-1.0 / 480)

    def test_mismatched_temperatures(self, tmp_path):
        replicate = {
            "gas0": _compute_config("gas", ["CO"], [1.0], 1, temperature=298.0),
            "liquid0": _compute_config("liquid", ["CO"], [1.0], 480, temperature=300.0),
        }
        _write_target_directories_and_entry(tmp_path, "methanol", "enthalpy_of_vaporization", [replicate])
        dataset = create_dataset(_entry("methanol", "enthalpy_of_vaporization", ["CO"], [1.0]))

        with pytest.raises(AssertionError, match="temperatures must be the same"):
            compute_properties(dataset, _energies(gas0=-2.0, liquid0=-4800.0), tmp_path)

    def test_requires_exactly_two_jobs(self, tmp_path):
        replicate = _create_dhvap_replicate_compute_configs("", 0)
        replicate["extra0"] = _compute_config("liquid", ["CO"], [1.0], 480, temperature=298.0)
        _write_target_directories_and_entry(tmp_path, "methanol", "enthalpy_of_vaporization", [replicate])
        dataset = create_dataset(_entry("methanol", "enthalpy_of_vaporization", ["CO"], [1.0]))

        with pytest.raises(AssertionError, match="requires two jobs"):
            compute_properties(dataset, _energies(gas0=-2.0, liquid0=-4800.0, extra0=-4800.0), tmp_path)

    def test_requires_one_gas_and_one_liquid_job(self, tmp_path):
        replicate = {
            "liquid0": _compute_config("liquid", ["CO"], [1.0], 480, temperature=298.0),
            "liquid1": _compute_config("liquid", ["CO"], [1.0], 480, temperature=298.0),
        }
        _write_target_directories_and_entry(tmp_path, "methanol", "enthalpy_of_vaporization", [replicate])
        dataset = create_dataset(_entry("methanol", "enthalpy_of_vaporization", ["CO"], [1.0]))

        with pytest.raises(ValueError, match="Unexpected"):
            compute_properties(dataset, _energies(liquid0=-4800.0, liquid1=-4800.0), tmp_path)


class TestEnthalpyOfMixing:
    # per molecule energies are water -9.0, ethanol -12.0, and mixture -9.7 kcal/mol, so for x = [0.8, 0.2]
    #     dhmix = -9.7 - (0.8 * -9.0 + 0.2 * -12.0) = -0.1 kcal/mol
    # and pairing the mole fractions with the wrong components would give +1.7 instead
    ENERGIES: typing.ClassVar[dict[str, float]] = {"mixture": -970.0, "water": -900.0, "ethanol": -1200.0}

    @pytest.mark.parametrize(
        "order",
        list(itertools.permutations(["mixture", "water", "ethanol"])),
        ids="-".join,
    )
    def test_value_does_not_depend_on_job_order(self, tmp_path, order):
        _write_target_directories_and_entry(
            tmp_path, "mix", "enthalpy_of_mixing", [_create_dhmix_replicate_compute_configs("", 0, order=order)]
        )
        dataset = create_dataset(_entry("mix", "enthalpy_of_mixing", ["O", "CCO"], [0.8, 0.2]))

        observables = _energies(
            **{f"{name}0": energy for name, energy in self.ENERGIES.items()},
            enthalpy=True,
        )

        [(mean, _std)] = compute_properties(dataset, observables, tmp_path)

        assert mean.item() == pytest.approx(-0.1, abs=1e-9)

    def test_replicates_are_averaged(self, tmp_path):
        _write_target_directories_and_entry(
            tmp_path,
            "mix",
            "enthalpy_of_mixing",
            [_create_dhmix_replicate_compute_configs("", index) for index in range(2)],
        )
        dataset = create_dataset(_entry("mix", "enthalpy_of_mixing", ["O", "CCO"], [0.8, 0.2]))

        observables = _energies(
            enthalpy=True,
            mixture0=-970.0,
            water0=-900.0,
            ethanol0=-1200.0,
            mixture1=-965.0,  # -9.65 per molecule, so dhmix = -0.05
            water1=-900.0,
            ethanol1=-1200.0,
        )

        [(mean, std)] = compute_properties(dataset, observables, tmp_path)

        assert mean.item() == pytest.approx(statistics.mean([-0.1, -0.05]), abs=1e-9)
        assert std.item() == pytest.approx(statistics.stdev([-0.1, -0.05]), abs=1e-9)

    def test_gradients_reach_all_three_jobs(self, tmp_path):
        _write_target_directories_and_entry(
            tmp_path, "mix", "enthalpy_of_mixing", [_create_dhmix_replicate_compute_configs("", 0)]
        )
        dataset = create_dataset(_entry("mix", "enthalpy_of_mixing", ["O", "CCO"], [0.8, 0.2]))

        leaves = {
            name: torch.tensor(energy, dtype=torch.float64, requires_grad=True)
            for name, energy in self.ENERGIES.items()
        }

        [(mean, _)] = compute_properties(
            dataset,
            {
                f"{name}0": {
                    "potential_energy": leaf,
                    "enthalpy": leaf + 0.5,
                }
                for name, leaf in leaves.items()
            },
            tmp_path,
        )
        mean.backward()

        # d(dhmix)/dE_mixture = 1 / N, d(dhmix)/dE_i = -x_i / N
        assert leaves["mixture"].grad.item() == pytest.approx(0.01)
        assert leaves["water"].grad.item() == pytest.approx(-0.008)
        assert leaves["ethanol"].grad.item() == pytest.approx(-0.002)

    def test_requires_three_jobs(self, tmp_path):
        replicate = _create_dhmix_replicate_compute_configs("", 0, order=("mixture", "water"))
        _write_target_directories_and_entry(tmp_path, "mix", "enthalpy_of_mixing", [replicate])
        dataset = create_dataset(_entry("mix", "enthalpy_of_mixing", ["O", "CCO"], [0.8, 0.2]))

        with pytest.raises(AssertionError, match="three or more jobs"):
            compute_properties(dataset, _energies(mixture0=-970.0, water0=-900.0), tmp_path)


class TestComputeProperties:
    def test_density(self, tmp_path):
        densities = [0.99, 1.01, 1.03]

        _write_target_directories_and_entry(
            tmp_path,
            "water",
            "density",
            [{f"density{index}": _compute_config("liquid", ["O"], [1.0], 480)} for index in range(len(densities))],
        )
        dataset = create_dataset(_entry("water", "density", ["O"], [1.0]))

        observables = {
            f"density{index}": {"density": torch.tensor(density, dtype=torch.float64)}
            for index, density in enumerate(densities)
        }

        [(mean, std)] = compute_properties(dataset, observables, tmp_path)

        assert mean.item() == pytest.approx(statistics.mean(densities))
        assert std.item() == pytest.approx(statistics.stdev(densities))

    def test_each_entry_uses_its_own_jobs_and_order_follows_dataset(self, tmp_path):
        _write_target_directories_and_entry(
            tmp_path,
            "water",
            "density",
            [
                {"a0": _compute_config("liquid", ["O"], [1.0], 480)},
                {"a1": _compute_config("liquid", ["O"], [1.0], 480)},
            ],
        )
        _write_target_directories_and_entry(
            tmp_path, "methanol", "enthalpy_of_vaporization", [_create_dhvap_replicate_compute_configs("", 0)]
        )
        _write_target_directories_and_entry(
            tmp_path,
            "ethanol",
            "density",
            [
                {"b0": _compute_config("liquid", ["CCO"], [1.0], 480)},
                {"b1": _compute_config("liquid", ["CCO"], [1.0], 480)},
            ],
        )

        # deliberately not the order in which the targets were registered
        dataset = create_dataset(
            _entry("ethanol", "density", ["CCO"], [1.0]),
            _entry("methanol", "enthalpy_of_vaporization", ["CO"], [1.0], 298.0),
            _entry("water", "density", ["O"], [1.0]),
        )

        observables = {
            job_id: {"density": torch.tensor(density, dtype=torch.float64)}
            for job_id, density in {"a0": 0.99, "a1": 1.01, "b0": 0.78, "b1": 0.80}.items()
        }
        observables.update(_energies(gas0=-2.0, liquid0=-4800.0))

        results = compute_properties(dataset, observables, tmp_path)

        assert results[0][0].item() == pytest.approx(0.79)
        assert results[1][0].item() == pytest.approx(8.0 + R * 298.0)
        assert results[2][0].item() == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "tag, error",
        [
            ("dielectric_constant", NotImplementedError),
            ("excess_molar_volume", NotImplementedError),
        ],
    )
    def test_unsupported_tags(self, tmp_path, tag, error):
        (tmp_path / "simulations").mkdir()
        (tmp_path / "simulations" / "target_job_map.json").write_text("[]")

        dataset = create_dataset(_entry("foo", tag, ["O"], [1.0]))

        with pytest.raises(error):
            compute_properties(dataset, dict(), tmp_path)


def test_predict_loads_only_dataset_jobs(tmp_path, monkeypatch):
    # "c" is simulated but is not in the dataset being predicted, so none of its jobs should be loaded
    for target_id in ["a", "c", "b"]:
        _write_target_directories_and_entry(
            tmp_path,
            target_id,
            "enthalpy_of_vaporization",
            [_create_dhvap_replicate_compute_configs(target_id, index) for index in range(2)],
        )

    all_observables = {
        **_energies(agas0=-2.0, aliquid0=-4800.0, agas1=-2.0, aliquid1=-4800.0),
        **_energies(bgas0=-3.0, bliquid0=-4800.0, bgas1=-3.0, bliquid1=-4800.0),
        **_energies(cgas0=-9.0, cliquid0=-4800.0, cgas1=-9.0, cliquid1=-4800.0),
    }
    requested = dict()

    def fake_load_remote_observables(force_field_per_epoch, base_dir, job_ids):
        requested.update(force_field_per_epoch=force_field_per_epoch, base_dir=base_dir, job_ids=job_ids)

        return {job_id: all_observables[job_id] for job_id in job_ids}

    monkeypatch.setattr("tyff.targets.thermo.load_remote_observables", fake_load_remote_observables)

    dataset = create_dataset(
        _entry("a", "enthalpy_of_vaporization", ["CO"], [1.0], 298.0, value=8.5, std=0.1),
        _entry("b", "enthalpy_of_vaporization", ["CO"], [1.0], 298.0, value=7.5, std=0.2),
    )
    tensor_force_field = object()

    y_ref, y_ref_std, y_pred, y_pred_std = predict(dataset, tensor_force_field, tmp_path)

    assert requested["force_field_per_epoch"] is tensor_force_field
    assert requested["base_dir"] == tmp_path
    assert sorted(requested["job_ids"]) == sorted(
        f"{target_id}{phase}{index}" for target_id in "ab" for phase in ["gas", "liquid"] for index in range(2)
    )

    assert y_ref.tolist() == pytest.approx([8.5, 7.5])
    assert y_ref_std.tolist() == pytest.approx([0.1, 0.2])
    assert y_pred.tolist() == pytest.approx([8.0 + R * 298.0, 7.0 + R * 298.0])

    # both replicates are identical, so no spread
    assert y_pred_std.tolist() == pytest.approx([0.0, 0.0], abs=1e-9)


class TestLoadRemoteObservables:
    @pytest.fixture
    def parameters(self, monkeypatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Stand in for a packed force field: a 2x3 and a 4-vector, with a missing tensor in between."""
        weights = torch.arange(6, dtype=torch.float64).reshape(2, 3).requires_grad_(True)
        biases = torch.arange(4, dtype=torch.float64).requires_grad_(True)

        monkeypatch.setattr(
            "tyff.mm._ops._pack_force_field", lambda force_field: ((weights, None, biases), None, None, False)
        )

        return weights, biases

    def test_values_and_gradients(self, tmp_path, parameters):
        weights, biases = parameters

        job_dir = tmp_path / "simulations" / "job0"
        job_dir.mkdir(parents=True)

        (job_dir / "ensemble_averages.json").write_text(json.dumps({"density": 0.9, "potential_energy": -5.0}))

        # one row per observable (in the order of ensemble_averages.json), one column per flattened parameter
        jacobian = torch.arange(20, dtype=torch.float64).reshape(2, 10) / 10.0
        torch.save(jacobian, job_dir / "jacobian.pt")

        observables = load_remote_observables(None, tmp_path, ["job0"])

        assert set(observables) == {"job0"}
        assert observables["job0"]["density"].item() == pytest.approx(0.9)
        assert observables["job0"]["potential_energy"].item() == pytest.approx(-5.0)

        observables["job0"]["potential_energy"].backward()

        # d<potential_energy>/d(parameters) is the matching row of the jacobian, in the flattened parameter order
        assert torch.cat([weights.grad.reshape(-1), biases.grad.reshape(-1)]).tolist() == pytest.approx(
            jacobian[1].tolist()
        )

    def test_missing_job_directory(self, tmp_path, parameters):
        (tmp_path / "simulations").mkdir()

        with pytest.raises(AssertionError):
            load_remote_observables(None, tmp_path, ["not_a_job"])
