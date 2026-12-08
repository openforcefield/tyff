import pydantic, pytest
import random

from tyff.configs.settings import load_settings, Settings



def test_empty():
    settings = load_settings(None)
    assert isinstance(settings, Settings) 

    # just check somewhere in the hierarchy is not None
    assert isinstance(settings.train.learning_rate, float)

def test_load_nondefault_learning_rate(tmp_path):
    flag = random.random()
    with open(tmp_path / "test_settings.yaml", "w") as f:
        f.write(f"""
train:
  learning_rate: {flag}
""")

    settings = load_settings(tmp_path / "test_settings.yaml")
    assert isinstance(settings, Settings) 

    # just check somewhere in the hierarchy is not None
    assert isinstance(settings.train.learning_rate, float)
    assert settings.train.learning_rate == flag

def test_error_on_extra_key(tmp_path):
    with open(tmp_path / "test_settings.yaml", "w") as f:
        f.write(f"""
train:
  learning_rate: 0.01
  alpha: 1.0
""")

    with pytest.raises(pydantic.ValidationError,
                       match=r"(?s)alpha.*Extra inputs are not permitted",
                       ):
        load_settings(tmp_path / "test_settings.yaml")