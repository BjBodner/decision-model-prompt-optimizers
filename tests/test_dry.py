"""pytest wrapper around tests/run_dry.py (one test per adapter; a missing library is a skip, not a failure)."""
import pytest

import run_dry as T


def test_core():
    assert T.test_core()[0] == "PASS"


@pytest.mark.parametrize("fw", list(T.ADAPTERS))
def test_adapter(fw):
    status, why = {"reapo": T.test_reapo, "fapo": T.test_fapo}.get(fw, lambda: T.test_adapter(fw))()
    if status == "SKIP":
        pytest.skip(why)
    assert status == "PASS", why
