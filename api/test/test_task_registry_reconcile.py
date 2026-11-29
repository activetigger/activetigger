from unittest.mock import MagicMock

import pytest
from task_manager.celery import celery_app
from task_manager.task_input import TaskInputs

import activetigger.task_registry as tr
from activetigger.datamodels import TaskComputing


@pytest.fixture
def registry(monkeypatch):
    # reconcile is skipped in eager mode
    monkeypatch.setattr(celery_app.conf, "task_always_eager", False)
    reg = tr.TaskRegistry(monitoring=MagicMock())
    monkeypatch.setattr(reg, "_clean_temp_files", lambda ct: None)
    ended: list[str] = []
    reg.subscribe_task_end(lambda e: ended.append(e.reason))
    reg._computing_tasks["t1"] = TaskComputing(
        id="t1",
        callback_id="c1",
        kind="train_bert",
        user="u",
        project_slug="p",
        inputs=TaskInputs(project_slug="p", user="u"),
    )
    return reg, ended


@pytest.mark.parametrize("state", ["PENDING", "STARTED", "PROGRESS", "SUCCESS", "REVOKED"])
def test_task_held_by_nobody_is_lost_after_grace(registry, monkeypatch, state):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_tasks_in_flight", lambda: set())
    monkeypatch.setattr(tr, "celery_task_state", lambda task_id: state)

    # first sweep only starts the grace period
    registry._reconcile_tasks()
    assert ended == []
    assert registry.get_computing_task("t1") is not None

    registry._orphaned_since["t1"] -= registry._reconcile_grace + 1
    registry._reconcile_tasks()
    assert ended == ["lost"]
    assert registry.get_computing_task("t1") is None


def test_task_in_flight_is_kept(registry, monkeypatch):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_task_state", lambda task_id: "PROGRESS")

    # missing once, then seen again: the grace period restarts
    monkeypatch.setattr(tr, "celery_tasks_in_flight", lambda: set())
    registry._reconcile_tasks()
    monkeypatch.setattr(tr, "celery_tasks_in_flight", lambda: {"t1"})
    registry._reconcile_tasks()

    assert registry._orphaned_since == {}
    assert ended == []
    assert registry.get_computing_task("t1") is not None


def test_no_worker_answer_changes_nothing(registry, monkeypatch):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_tasks_in_flight", lambda: None)
    registry._reconcile_tasks()
    assert ended == []
    assert registry.get_computing_task("t1") is not None
