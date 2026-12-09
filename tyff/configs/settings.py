"""User-facing settings to be used during training."""

from pathlib import Path

from pydantic import ConfigDict

from tyff.base import BaseModel


class _SettingsBase(BaseModel):
    # differs from base class because we want this to forbid
    # extra keys and not be mutable after loading (do we?)
    model_config = ConfigDict(frozen=True, extra="forbid")


class LossCoefficients(_SettingsBase):
    # this is maybe better off just as dict[str, float], but
    # this is more strict about input validation
    energy: float = 0.1
    force: float = 0.1
    density: float = 1_000.0
    enthalpy_of_mixing: float = 100.0
    enthalpy_of_vaporization: float = 1.0


class TrainingSettings(_SettingsBase):
    loss_coefficients: LossCoefficients = LossCoefficients()
    learning_rate: float = 0.01
    n_epochs: int = 100

    # TODO: Different optimizers probably need different settings - maybe its own level in the hierarchy

    # TODO batch size, etc.


class SamplingSettings(_SettingsBase):
    n_replicates: int = 3
    n_molecules: int = 500


class OtherSettings(_SettingsBase):
    initial_force_field: str = "openff-2.3.0.offxml"


class Settings(_SettingsBase):
    train: TrainingSettings = TrainingSettings()
    sample: SamplingSettings = SamplingSettings()
    other: OtherSettings = OtherSettings()


def load_settings(settings_file: str | Path | None = None) -> Settings:
    """
    Load settings (training, sampling, etc.) from a YAML file.

    Return default settings if none are provided.
    """
    if settings_file is None:
        return Settings()

    with open(settings_file) as f:
        return Settings.from_yaml(f.read())
