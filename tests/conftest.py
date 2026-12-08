import pytest
from eggshell.tasks import eggshell


@pytest.fixture(scope="session")
def eggshell_task():
    return eggshell
