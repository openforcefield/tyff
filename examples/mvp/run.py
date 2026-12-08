import socket
import tarfile
from json import dump
from pathlib import Path

from datasets import Dataset
from openff.toolkit import ForceField
from torch import no_grad
from torch.optim import Adam

from tyff._serialization import dump_tensor_force_field
from tyff.compute._logging import _set_up_logger
from tyff.compute.configs import hpc3_config, local_config
from tyff.configs.settings import load_settings
from tyff.converters import convert_tensor_force_field, topologies_for
from tyff.targets import energy, thermo
from tyff.targets.thermo import predict, simulate
from tyff.train import ParameterConfig, Trainable


def load_datasets(root: Path) -> tuple[Dataset, Dataset]:
    """Load datasets stored at data/*.tar.gz"""
    if not (root / "data/energy").exists():
        with tarfile.open(root / "data/energy.tar.gz", "r:gz") as tar:
            tar.extractall(path=root / "data/", filter="data")

    if not (root / "data/thermo").exists():
        with tarfile.open(root / "data/thermo.tar.gz", "r:gz") as tar:
            tar.extractall(path=root / "data/", filter="data")

    thermo_data = Dataset.load_from_disk(root / "data/thermo")
    energy_data = Dataset.load_from_disk(root / "data/energy")

    logger.info(f"Loaded {len(thermo_data)} thermo entries and {len(energy_data)} energy entries")

    return thermo_data, energy_data


def main(root: Path) -> None:
    settings = load_settings(root / "settings.yaml")
    global logger

    logger = _set_up_logger(f"{root}/mvp.log")

    (root / "force_fields").mkdir(exist_ok=True)

    thermo_data, energy_data = load_datasets(root)

    # tensor_ff is a subset of all parameters, capturing the parameters
    # used in the datasets
    topologies, tensor_ff = topologies_for(
        smiles_set={
            *thermo.extract_smiles(thermo_data),
            *energy.extract_smiles(energy_data),
        },
        smirnoff_force_field=ForceField(settings.other.initial_force_field),
    )

    trainable = Trainable(
        tensor_ff,
        parameters={
            "vdW": ParameterConfig(  # type: ignore
                cols=["epsilon", "sigma"],
                scales={"epsilon": 10.0, "sigma": 1.0},
                limits={"epsilon": (0.0001, None), "sigma": (0.5, None)},
            )
        },
        attributes={},
    )

    theta = trainable.to_values().requires_grad_(True)

    # TODO: Possibly drop in L-M optimizer
    optimizer = Adam([theta], lr=settings.train.learning_rate)

    # TODO: inner/outer loop, or any way of stepping through QM optimization
    #       without running MD jobs each time
    for epoch in range(settings.train.n_epochs):
        # this is linked under the hood to theta - needed to hook gradients together
        current_ff = trainable.to_force_field(theta)

        if "hpc3" in socket.gethostname():
            parsl_config = hpc3_config(partition="gpu", account="dmobley_lab_gpu")
        else:
            parsl_config = local_config(max_workers=6)

        simulate(
            parsl_config=parsl_config,
            tensor_force_field=current_ff,
            epoch_dir=root / f"EPOCH_{epoch}",
            thermo_data=thermo_data,
            smirnoff_force_field=settings.other.initial_force_field,
            n_replicates=settings.sample.n_replicates,
            n_molecules=settings.sample.n_molecules,
        )

        thermo_results = dict()

        for tag in sorted(thermo_data.unique("tag")):
            thermo_subset = thermo_data.filter(lambda x: x["tag"] == tag)

            y_ref, y_ref_std, y_pred, y_pred_std = predict(
                dataset=thermo_subset,
                tensor_force_field=current_ff,
                epoch_dir=root / f"EPOCH_{epoch}",
            )

            thermo_results[tag] = {
                "y_ref": y_ref,
                "y_ref_std": y_ref_std,
                "y_pred": y_pred,
                "y_pred_std": y_pred_std,
            }

        energy_ref, energy_pred, forces_ref, forces_pred = energy.predict(
            energy_data,
            current_ff,
            topologies,
            normalize=False,
        )

        print(f"EPOCH {epoch}:")

        energy_loss = settings.train.loss_coefficients.energy * (energy_pred - energy_ref).square().mean()
        force_loss = settings.train.loss_coefficients.force * (forces_pred - forces_ref).square().mean()

        print(
            f"\tenergy component (coefficient {settings.train.loss_coefficients.energy}) "
            f"has loss contribution {energy_loss.item():.6f}"
        )

        print(
            f"\tforce component (coefficient {settings.train.loss_coefficients.force}) "
            f"has loss contribution {force_loss.item():.6f}"
        )

        loss = energy_loss + force_loss

        for tag, results in thermo_results.items():
            this_loss = (
                getattr(settings.train.loss_coefficients, tag) * (results["y_pred"] - results["y_ref"]).square().mean()
            )
            print(
                f"\tthermo component {tag=} (coefficient {getattr(settings.train.loss_coefficients, tag)}) "
                f"has loss contribution {this_loss.item():.6f}"
            )
            loss += this_loss

        logger.info(f"EPOCH {epoch}: loss={loss.item():.6f}")

        print(f"\n\nEPOCH {epoch}: total loss={loss.item():.6f}\n")

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        with no_grad():
            theta.copy_(trainable.clamp(theta))

        updated_tensor_force_field = trainable.to_force_field(theta)

        # write out FF as tensor
        with open(root / "force_fields" / f"after_EPOCH_{epoch}.ff.json", "w") as f:
            dump(
                dump_tensor_force_field(updated_tensor_force_field),
                f,
                indent=4,
            )

        # update SMIRNOFF force field with new values from tensor FF
        convert_tensor_force_field(
            original_force_field=ForceField(settings.other.initial_force_field),
            tensor_force_field=updated_tensor_force_field,
        ).to_file(str(root / "force_fields" / f"after_EPOCH_{epoch}.offxml"))


if __name__ == "__main__":
    main(root=Path(__file__).resolve().parent)
