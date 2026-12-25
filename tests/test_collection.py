import subprocess
import sys


def test_collection_from_console_script_import_path():
    # A console launcher starts on its Scripts directory instead of the repo root.
    result = subprocess.run([
        sys.executable, "-B", "-c",
        "import sys; sys.path.pop(0); import pytest; raise SystemExit(pytest.main())",
        "--collect-only", "-q", "-p", "no:cacheprovider", "tests/test_dual_trace.py",
    ], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
