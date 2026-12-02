import base64
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from task_manager.celery import celery_app
from task_manager.task_input import TaskInputs

import activetigger.task_registry as tr
import activetigger.tasks.task_manager_client as client
from activetigger.datamodels import TaskComputing
from activetigger.tasks.task_manager_client import HeldTask


def _record(status: str, age: float = 0) -> dict:
    done = datetime.now(timezone.utc) - timedelta(seconds=age)
    return {"status": status, "worker": "w1", "date_done": done.isoformat()}


@pytest.fixture
def registry(monkeypatch):
    # reconcile is skipped in eager mode
    monkeypatch.setattr(celery_app.conf, "task_always_eager", False)
    reg = tr.TaskRegistry(monitoring=MagicMock())
    monkeypatch.setattr(reg, "_clean_temp_files", lambda ct: None)
    monkeypatch.setattr(tr, "forget_celery_task", lambda task_id: None)
    monkeypatch.setattr(tr, "celery_waiting_tasks", lambda: set())
    discarded: list[str] = []
    monkeypatch.setattr(tr, "discard_celery_task", discarded.append)
    reg.discarded = discarded  # ty:ignore[unresolved-attribute]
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


@pytest.mark.parametrize("state", ["STARTED", "PROGRESS", "ABORTED", "REVOKED"])
def test_started_task_no_worker_runs_is_lost_after_grace(registry, monkeypatch, state):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: _record(state))

    # first sweep only starts the grace period
    registry._reconcile_tasks()
    assert ended == []
    assert registry.get_computing_task("t1") is not None

    registry._orphaned_since["t1"] -= registry._reconcile_grace + 1
    registry._reconcile_tasks()
    assert ended == ["lost"]
    assert registry.get_computing_task("t1") is None


def test_stopping_task_of_a_lost_worker_ends_as_stopped(registry, monkeypatch):
    registry, ended = registry
    registry._computing_tasks["t1"].stopping = True
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: _record("REVOKED"))
    registry._reconcile_tasks()
    registry._orphaned_since["t1"] -= registry._reconcile_grace + 1
    registry._reconcile_tasks()
    assert ended == ["stopped"]


def test_running_task_is_kept(registry, monkeypatch):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: _record("PROGRESS"))

    # missing once, then reported again: the grace period restarts
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())
    registry._reconcile_tasks()
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: {"t1"})
    registry._reconcile_tasks()

    assert registry._orphaned_since == {}
    assert ended == []
    assert registry.get_computing_task("t1") is not None


def test_queued_task_waits_for_a_worker(registry, monkeypatch):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())
    monkeypatch.setattr(tr, "celery_waiting_tasks", lambda: {"t1"})
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: {"status": "PENDING"})
    registry._reconcile_tasks()
    assert registry._orphaned_since == {}
    assert ended == []


def test_queued_task_nobody_holds_is_lost_after_grace(registry, monkeypatch):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: {"status": "PENDING"})
    registry._reconcile_tasks()
    assert ended == []

    registry._orphaned_since["t1"] -= registry._reconcile_grace + 1
    registry._reconcile_tasks()
    assert ended == ["lost"]
    assert registry.discarded == ["t1"]


@pytest.mark.parametrize("state", ["SUCCESS", "FAILURE"])
def test_finished_task_is_lost_only_after_the_callback_window(registry, monkeypatch, state):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())

    # its callback is still being retried
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: _record(state, age=60))
    registry._reconcile_tasks()
    assert registry._orphaned_since == {}

    age = tr.callback_retry_window + 1
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: _record(state, age=age))
    registry._reconcile_tasks()
    registry._orphaned_since["t1"] -= registry._reconcile_grace + 1
    registry._reconcile_tasks()
    assert ended == ["lost"]


def test_ended_task_is_forgotten_by_celery(registry, monkeypatch):
    registry, ended = registry
    forgotten: list[str] = []
    monkeypatch.setattr(tr, "forget_celery_task", forgotten.append)
    registry.on_task_end("t1", "finished")
    assert forgotten == ["t1"]


def test_restore_rebuilds_the_tasks_celery_holds(registry, monkeypatch):
    registry, ended = registry
    registry._computing_tasks.clear()
    inputs = {"project_slug": "p", "user": "u", "time": "2026-12-01T10:00:00Z"}
    monkeypatch.setattr(tr, "task_inputs_model", lambda name: TaskInputs[str])
    monkeypatch.setattr(
        tr,
        "celery_held_tasks",
        lambda: {
            "queued": HeldTask("train_bert", {"inputs": inputs}),
            "running": HeldTask("train_bert", {"inputs": inputs}),
            # written by another version of the code
            "unreadable": HeldTask("train_bert", {"inputs": {"user": 3}}),
        },
    )

    assert registry.restore() == 2
    task = registry.get_computing_task("queued")
    assert task is not None
    assert (task.kind, task.user, task.project_slug) == ("train_bert", "u", "p")
    assert task.inputs.time == datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
    assert not task.stopping and not task.claimed
    assert registry.get_computing_task("running") is not None
    assert registry.get_computing_task("unreadable") is None


@pytest.mark.parametrize("state", ["PENDING", "STARTED", "PROGRESS"])
def test_kill_ends_a_running_abortable_task_at_once(registry, monkeypatch, state):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_task_state", lambda task_id: state)
    monkeypatch.setattr(tr, "AbortableAsyncResult", MagicMock())
    revoke = MagicMock()
    monkeypatch.setattr(celery_app.control, "revoke", revoke)

    registry.stop_project_tasks("p", kill=True)

    revoke.assert_called_once_with("t1", terminate=True, signal="SIGKILL")
    assert ended == ["stopped"]
    assert registry.get_computing_task("t1") is None
    assert registry.projects_with_running_tasks() == set()


def test_stop_without_kill_waits_for_a_running_abortable_task(registry, monkeypatch):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_task_state", lambda task_id: "PROGRESS")
    monkeypatch.setattr(tr, "AbortableAsyncResult", MagicMock())
    revoke = MagicMock()
    monkeypatch.setattr(celery_app.control, "revoke", revoke)

    registry.stop_project_tasks("p")

    revoke.assert_called_once_with("t1")
    assert ended == []
    task = registry.get_computing_task("t1")
    assert task is not None and task.stopping


def test_a_task_is_claimed_once(registry):
    registry, ended = registry
    task = registry.claim_task("t1")
    assert task is not None and task.claimed
    # a second delivery of the same callback, and an unknown id
    assert registry.claim_task("t1") is None
    assert registry.claim_task("unknown") is None


def test_callback_of_an_untracked_task_forgets_its_record(registry, monkeypatch):
    registry, ended = registry
    forgotten: list[str] = []
    monkeypatch.setattr(tr, "forget_celery_task", forgotten.append)
    # tracked: the record is kept until the task ends
    registry.claim_task("t1")
    assert registry.claim_task("t1") is None
    assert forgotten == []
    assert registry.claim_task("unknown") is None
    assert forgotten == ["unknown"]


def test_held_tasks_come_from_the_broker_and_the_backend(monkeypatch):
    kwargs = {"inputs": {"project_slug": "p", "user": "u"}}

    def message(task_id: str, name: str) -> str:
        body = base64.b64encode(json.dumps([[], kwargs, {}]).encode()).decode()
        return json.dumps({"body": body, "headers": {"id": task_id, "task": name}})

    def record(task_id: str, status: str, name: str | None) -> bytes:
        named = {"name": name, "kwargs": kwargs} if name else {}
        return json.dumps({"task_id": task_id, "status": status, **named}).encode()

    records = {
        "running": record("running", "PROGRESS", "train_bert"),
        "failed": record("failed", "FAILURE", "train_bert"),
        "callback": record("callback", "SUCCESS", "success_callback"),
        "stopping": record("stopping", "REVOKED", None),
        "revoked-in-queue": record("revoked-in-queue", "REVOKED", None),
    }
    fake = MagicMock()
    fake.lrange.side_effect = lambda queue, start, end: (
        [message("queued", "train_bert"), message("revoked-in-queue", "train_bert"), "not json"]
        if queue == "GPU"
        else [message("queued-callback", "success_callback")]
    )
    fake.hvals.return_value = [
        json.dumps([json.loads(message("prefetched", "train_bert")), "", ""])
    ]
    fake.scan_iter.return_value = list(records)
    fake.get.side_effect = records.get
    monkeypatch.setattr(client, "redis_client", lambda: fake)

    held = client.celery_held_tasks()
    assert set(held) == {"queued", "prefetched", "running", "failed"}
    assert held["queued"] == HeldTask("train_bert", kwargs)


def test_claimed_task_is_not_reconciled(registry, monkeypatch):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: _record("PROGRESS"))
    registry._reconcile_tasks()
    registry._orphaned_since["t1"] -= registry._reconcile_grace + 1

    # its callback started meanwhile: no longer an orphan
    registry.claim_task("t1")
    registry._reconcile_tasks()
    assert ended == []
    assert registry.get_computing_task("t1") is not None


def test_task_end_survives_monitoring_and_cleanup_errors(registry, monkeypatch):
    registry, ended = registry

    def fail(*args):
        raise RuntimeError("boom")

    registry.monitoring.close_process.side_effect = fail
    monkeypatch.setattr(registry, "_clean_temp_files", fail)
    registry.on_task_end("t1", "finished")
    assert ended == ["finished"]
    assert registry.get_computing_task("t1") is None


def test_computing_features_are_listed_by_feature_name(registry, monkeypatch):
    from task_manager.tasks.compute_sbert_task import ComputeSbertTaskInputs

    from activetigger.features import Features

    registry, _ = registry
    registry._computing_tasks.clear()
    for task_id, name in [("a", "sbert-fr"), ("b", "sbert-en")]:
        registry._computing_tasks[task_id] = TaskComputing(
            id=task_id,
            kind="compute_sbert",
            user="u",
            project_slug="p",
            inputs=ComputeSbertTaskInputs(
                project_slug="p",
                user="u",
                feature_name=name,
                texts_path="t",
                path_process="d",
                model="m",
            ),
        )
    registry._computing_tasks["c"] = TaskComputing(
        id="c",
        kind="extend_features",
        user="u",
        project_slug="p",
        inputs=TaskInputs(project_slug="p", user="u"),
    )
    monkeypatch.setattr(registry, "task_progress", lambda task_id: None)
    features = Features.__new__(Features)
    features.task_registry, features.project_slug = registry, "p"

    assert features.current_computing() == {
        "sbert-fr": {"progress": None, "name": "sbert-fr"},
        "sbert-en": {"progress": None, "name": "sbert-en"},
        "extending features": {
            "progress": None,
            "name": "extending features",
            "kind": "extend_features",
        },
    }


def test_finished_task_with_a_pending_callback_is_kept(registry, monkeypatch):
    registry, ended = registry
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())
    # record says finished long past the retry window,
    # but the callback is running right now
    monkeypatch.setattr(
        tr,
        "celery_task_record",
        lambda task_id: _record("SUCCESS", age=tr.callback_retry_window + 1),
    )
    # first sweep: no callback in sight yet -> the grace period starts
    registry._reconcile_tasks()
    registry._orphaned_since["t1"] -= registry._reconcile_grace + 1
    # the callback shows up before the grace expires
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: {"c1"})
    registry._reconcile_tasks()
    assert ended == []
    assert registry.get_computing_task("t1") is not None
    assert registry._orphaned_since == {}


def test_finished_task_past_the_window_is_callback_lost(registry, monkeypatch):
    registry, ended = registry
    errors: list[str] = []
    registry.subscribe_task_end(lambda e: errors.append(e.error_message))
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())
    age = tr.callback_retry_window + 1
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: _record("SUCCESS", age=age))
    registry._reconcile_tasks()
    registry._orphaned_since["t1"] -= registry._reconcile_grace + 1
    registry._reconcile_tasks()
    assert ended == ["lost"]
    assert errors and "callback lost" in errors[-1]


def test_unfinished_task_nobody_holds_is_task_lost(registry, monkeypatch):
    registry, ended = registry
    errors: list[str] = []
    registry.subscribe_task_end(lambda e: errors.append(e.error_message))
    monkeypatch.setattr(tr, "celery_active_tasks", lambda: set())
    monkeypatch.setattr(tr, "celery_task_record", lambda task_id: _record("PROGRESS"))
    registry._reconcile_tasks()
    registry._orphaned_since["t1"] -= registry._reconcile_grace + 1
    registry._reconcile_tasks()
    assert ended == ["lost"]
    assert errors and "task lost" in errors[-1]
