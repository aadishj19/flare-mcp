"""The remote tests must stay off the network unless asked for, even without pyproject.toml."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _run_remote_file(*extra):
    # -o addopts= drops the "-m 'not remote'" that pyproject.toml adds, as a copy without it would.
    return subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_remote.py", "-o", "addopts=", "-p", "no:cacheprovider", "-q", *extra],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_remote_tests_are_skipped_without_the_marker():
    result = _run_remote_file()
    assert result.returncode == 0, result.stdout
    assert "3 skipped" in result.stdout


def test_marker_expression_that_excludes_remote_still_skips():
    result = _run_remote_file("-m", "not remote")
    assert "3 deselected" in result.stdout
