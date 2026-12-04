import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic import make_contract_dir  # noqa: E402


@pytest.fixture(scope="session")
def contract_dir(tmp_path_factory):
    return make_contract_dir(tmp_path_factory.mktemp("contracts"))


@pytest.fixture(scope="session")
def minimal_contract_dir(tmp_path_factory):
    """Only the required files (what P1 delivers on day 1)."""
    return make_contract_dir(tmp_path_factory.mktemp("contracts_min"), with_optional=False)


@pytest.fixture(scope="session")
def dataset(contract_dir):
    from p4svm import load_dataset
    return load_dataset(contract_dir)


@pytest.fixture(scope="session")
def design(dataset):
    from p4svm import build_design
    return build_design(dataset)
