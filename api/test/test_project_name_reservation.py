import threading
import time

import pytest

from activetigger.errors import AlreadyExistsError
from activetigger.orchestrator import Orchestrator


@pytest.fixture
def orchestrator(tmp_path, monkeypatch):
    orch = Orchestrator.__new__(Orchestrator)
    orch.path = tmp_path
    orch.path_toy_datasets = tmp_path / "toy-datasets"
    orch._name_lock = threading.Lock()
    orch._name_reservations = {}
    monkeypatch.setattr(orch, "check_project_name", lambda name: name)
    return orch


def test_name_held_during_a_copy_outlives_the_default_ttl(orchestrator, monkeypatch):
    path = orchestrator.claim_project_dir("corpus", ttl=float("inf"))
    path.joinpath("data").write_text("copying")

    # long after the default reservation would have expired
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 3600)
    with pytest.raises(AlreadyExistsError):
        orchestrator.claim_project_dir("corpus")
    assert path.joinpath("data").exists()


def test_expired_reservation_lets_the_name_be_claimed_again(orchestrator, monkeypatch):
    path = orchestrator.claim_project_dir("corpus", ttl=float("inf"))
    path.joinpath("data").write_text("leftover")
    orchestrator.expire_project_name("corpus", ttl=120)

    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 121)
    orchestrator.claim_project_dir("corpus")
    assert not path.joinpath("data").exists()


def test_expire_does_not_revive_a_released_name(orchestrator):
    orchestrator.claim_project_dir("corpus", ttl=float("inf"))
    orchestrator.release_project_name("corpus")
    orchestrator.expire_project_name("corpus")
    assert orchestrator._name_reservations == {}
