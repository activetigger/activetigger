import threading
import time
from unittest.mock import MagicMock

import pytest

from activetigger.errors import AlreadyExistsError, NotFoundError
from activetigger.orchestrator import Orchestrator


@pytest.fixture
def orchestrator(tmp_path, monkeypatch):
    orch = Orchestrator.__new__(Orchestrator)
    orch.path = tmp_path
    orch.path_toy_datasets = tmp_path / "toy-datasets"
    orch._name_lock = threading.Lock()
    orch._name_reservations = {}
    orch.users = MagicMock()
    orch.users.get_auth_projects.return_value = []
    orch.task_registry = MagicMock()
    orch.task_registry.all_computing_tasks.return_value = []
    orch.task_registry.project_creation_ongoing_computing_tasks.return_value = set()
    orch.task_registry.project_duplication_ongoing_computing_tasks.return_value = set()
    monkeypatch.setattr(orch, "existing_projects", lambda: [])
    return orch


def test_name_held_during_a_copy_outlives_the_default_ttl(orchestrator, monkeypatch):
    path = orchestrator.claim_project_dir("corpus", "alice", ttl=float("inf"))
    path.joinpath("data").write_text("copying")

    # long after the default reservation would have expired
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 3600)
    with pytest.raises(AlreadyExistsError):
        orchestrator.claim_project_dir("corpus", "alice")
    # another user gets a numbered slug, the held folder is untouched
    assert orchestrator.claim_project_dir("corpus", "bob").name == "corpus-2"
    assert path.joinpath("data").exists()


def test_expired_reservation_lets_the_name_be_claimed_again(orchestrator, monkeypatch):
    path = orchestrator.claim_project_dir("corpus", "alice", ttl=float("inf"))
    path.joinpath("data").write_text("leftover")
    orchestrator.expire_project_name("corpus", ttl=120)

    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 121)
    assert orchestrator.claim_project_dir("corpus", "alice") == path
    assert not path.joinpath("data").exists()


def test_expire_does_not_revive_a_released_name(orchestrator):
    orchestrator.claim_project_dir("corpus", "alice", ttl=float("inf"))
    orchestrator.release_project_name("corpus")
    orchestrator.expire_project_name("corpus")
    assert orchestrator._name_reservations == {}


def test_taken_slug_gets_a_number(orchestrator, monkeypatch):
    # "corpus" was renamed: its slug stays taken, its name is free again
    monkeypatch.setattr(orchestrator, "existing_projects", lambda: ["corpus", "corpus-2"])
    orchestrator.users.get_auth_projects.return_value = [
        ("corpus", "manager", {"project_name": "Renamed"}, "alice", None)
    ]
    assert orchestrator.claim_project_dir("Corpus", "alice").name == "corpus-3"


def test_reserved_word_gets_a_number(orchestrator):
    assert orchestrator.claim_project_dir("new", "alice").name == "new-2"


def test_same_name_is_refused_for_the_same_user_only(orchestrator):
    orchestrator.users.get_auth_projects.side_effect = lambda username: (
        [("corpus", "manager", {"project_name": "My Corpus"}, "alice", None)]
        if username == "alice"
        else []
    )
    with pytest.raises(AlreadyExistsError):
        orchestrator.check_project_name("  my   corpus ", "alice")
    # renaming the project itself is not a conflict
    orchestrator.check_project_name("my corpus", "alice", exclude_slug="corpus")
    orchestrator.check_project_name("My Corpus", "bob")


def test_claimed_slug_is_found_by_name_and_user(orchestrator):
    orchestrator.claim_project_dir("corpus", "alice")
    orchestrator.claim_project_dir("corpus", "bob")
    assert orchestrator.claimed_project_slug("corpus", "bob") == "corpus-2"
    with pytest.raises(NotFoundError):
        orchestrator.claimed_project_slug("corpus", "carol")
