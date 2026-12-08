import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "evaluation"))

import pytest  # noqa: E402

from harness import make_services  # noqa: E402


@pytest.fixture
def svc(tmp_path):
    return make_services(str(tmp_path / "t.db"))


@pytest.fixture
def chat(svc):
    def say(message, session="s1"):
        return svc.dialogue.handle(session, message)

    return say
