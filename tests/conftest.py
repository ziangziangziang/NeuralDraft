"""Root pytest configuration.

Registers custom markers and ensures that ``integration`` / ``network`` tests
are automatically skipped during the normal ``pytest`` run.  To run them
explicitly:

    pytest tests/integration/ -m integration -v
"""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "integration: integration / E2E tests requiring network access "
        "(excluded by default; use -m integration to run)",
    )
    config.addinivalue_line(
        "markers",
        "network: tests that make real network requests",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip integration-marked tests unless the user explicitly selects them."""
    try:
        markers_expr: str = config.option.markexpr or ""
    except AttributeError:
        markers_expr = ""

    if "integration" not in markers_expr:
        skip_marker = pytest.mark.skip(
            reason="integration tests are excluded by default; run with: pytest -m integration"
        )
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip_marker)
