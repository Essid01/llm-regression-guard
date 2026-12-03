"""Smoke test: the package is importable and exposes a version."""

import llm_regression_guard


def test_package_exposes_version() -> None:
    assert llm_regression_guard.__version__ == "0.1.0"
