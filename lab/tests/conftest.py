"""Skip the lab's tests when the lab is not installed."""

from importlib.util import find_spec

collect_ignore_glob = [] if find_spec("vidislov_lab") else ["test_*.py"]


def pytest_report_header():
    return None if find_spec("vidislov_lab") else "lab: not installed, its tests are skipped"
