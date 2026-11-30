from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def bash_executable():
    if os.name != 'nt':
        return shutil.which('bash')
    git = shutil.which('git')
    if git:
        # Git's cmd/bin directories are siblings. The Windows system bash is a WSL launcher.
        candidate = Path(git).parent.parent / 'bin' / 'bash.exe'
        if candidate.is_file():
            return str(candidate)
    bash = shutil.which('bash')
    if bash and Path(bash).parent.name.lower() not in {'system32', 'windowsapps'}:
        return bash
    return None
