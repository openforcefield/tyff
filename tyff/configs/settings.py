"""User-facing settings to be used during training."""

from pathlib import Path

from tyff.base import BaseModel


class LossCoefficients(BaseModel):
    energy: float = 0.1
    force: float = 0.1
    density: float = 1_000.0
    enthalpy_of_mixing: float = 100.0
    enthalpy_of_vaporization: float = 1.0


class TrainingSettings(BaseModel):
    loss_coefficients: LossCoefficients = LossCoefficients()
    learning_rate: float = 0.01
    n_epochs: int = 100

    # TODO: Different optimizers probably need different settings - maybe its own level in the hierarchy

    # TODO batch size, etc.


class SamplingSettings(BaseModel):
    n_replicates: int = 3
    n_molecules: int = 500


class OtherSettings(BaseModel):
    initial_force_field: str = "openff-2.3.0.offxml"


class Settings(BaseModel):
    train: TrainingSettings = TrainingSettings()
    sample: SamplingSettings = SamplingSettings()
    other: OtherSettings = OtherSettings()


def load_settings(settings_file: str | Path) -> Settings:
    with open(settings_file) as f:
        return Settings.from_yaml(f.read())
