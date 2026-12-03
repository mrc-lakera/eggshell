import pytest
from eggshell.task import eggshell


@pytest.fixture(scope="session")
def eggshell_task():
    return eggshell
