import pytest
import yaml
from pathlib import Path


@pytest.fixture
def cfg():
    return yaml.safe_load((Path(__file__).parents[1] / "config" / "settings.yaml").read_text())
