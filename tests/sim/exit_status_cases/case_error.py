import pytest


@pytest.fixture
def broken():
    raise RuntimeError("intentional fixture error")


def test_setup_error(broken):
    pass


def test_pytest_fail():
    pytest.fail("intentional failure")
