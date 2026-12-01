"""Every Python script in the repository must at least compile.

The training and evaluation scripts need a GPU, the processed datasets and trained
weights, so they are not executed here - this check only guards against syntax
errors introduced while cleaning up comments, messages and paths.
"""

import py_compile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(
    p for p in REPO_ROOT.rglob("*.py")
    if "tests" not in p.relative_to(REPO_ROOT).parts and ".venv" not in p.parts
)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_script_compiles(script):
    py_compile.compile(str(script), doraise=True)
