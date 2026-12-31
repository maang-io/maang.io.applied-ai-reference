import pytest


def pytest_addoption(parser):
    parser.addoption("--live", action="store_true", help="run tests that call real provider APIs")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="calls a real API; run with --live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_MODEL", "DESKMATE_REPLAY", "DESKMATE_RECORDINGS"):
        monkeypatch.delenv(name, raising=False)
