import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from task_manager.celery import celery_app

from activetigger import monitoring
from activetigger.datamodels import EventsModel
from activetigger.db.models import Base, Projects, Users
from activetigger.db.monitoring import MonitoringService, extract_emissions
from activetigger.monitoring import Monitoring, TaskTimer, pop_current_timer


def _emissions(energy_kwh: float, emissions_kg: float, available: str = "true") -> dict:
    return {
        "emissions": {
            "available": available,
            "energy_kwh": str(energy_kwh),
            "emissions_kg": str(emissions_kg),
            "country_iso_code": "FRA",
        }
    }


@pytest.fixture
def monitor(tmp_path) -> Monitoring:
    engine = create_engine(f"sqlite:///{tmp_path.joinpath('test.db')}")
    Base.metadata.create_all(engine)
    session_maker = sessionmaker(bind=engine)
    with session_maker() as session:
        for name in ["alice", "bob"]:
            session.add(Users(user_name=name, key="x", informations={}, contact="", created_by="x"))
        session.add(Projects(project_slug="p1", parameters={}, user_name="alice"))
        session.commit()

    class _Manager:
        monitoring_service = MonitoringService(session_maker)

    return Monitoring(_Manager())  # ty: ignore[invalid-argument-type]


def _run(monitor: Monitoring, name: str, kind: str, user: str, events: dict | None) -> None:
    monitor.register_process(name, "p1", kind, {}, user)
    monitor.close_process(name, EventsModel(events=events) if events else None)


def test_extract_emissions_ignores_unmeasured_processes():
    assert extract_emissions(_emissions(0.5, 0.02)) == (0.5, 0.02)
    assert extract_emissions(_emissions(0.0, 0.0, available="false")) == (None, None)
    assert extract_emissions({"setup": {"duration": "1"}}) == (None, None)
    assert extract_emissions(None) == (None, None)


def test_usage_is_aggregated_by_kind_user_and_project(monitor):
    _run(monitor, "t1", "train_bert", "alice", _emissions(0.5, 0.02))
    _run(monitor, "t2", "train_bert", "alice", _emissions(0.25, 0.01))
    _run(monitor, "t3", "predict_bert", "alice", None)  # failed before any measure
    _run(monitor, "t4", "train_bert", "bob", _emissions(1.0, 0.04))
    # still running: not counted
    monitor.register_process("t5", "p1", "train_bert", {}, "alice")

    by_kind = {u.key: u for u in monitor.get_usage("kind", "alice")}
    assert by_kind["train_bert"].n == 2
    assert by_kind["train_bert"].n_measured == 2
    assert by_kind["train_bert"].energy_kwh == pytest.approx(0.75)
    assert by_kind["train_bert"].emissions_kg == pytest.approx(0.03)
    assert by_kind["predict_bert"].n == 1
    assert by_kind["predict_bert"].n_measured == 0
    assert by_kind["predict_bert"].energy_kwh == 0

    by_user = {u.key: u for u in monitor.get_usage("user_name")}
    assert by_user["alice"].n == 3
    assert by_user["bob"].emissions_kg == pytest.approx(0.04)

    by_project = monitor.get_usage("project_slug")
    assert [u.key for u in by_project] == ["p1"]
    assert by_project[0].n == 4
    assert by_project[0].energy_kwh == pytest.approx(1.75)


def test_backfill_fills_the_columns_from_older_events(monitor):
    service = monitor.db_manager.monitoring_service
    service.add_process("old", "train_bert", {}, _emissions(0.5, 0.02), "p1", "alice")
    service.update_process("old", duration=10.0)
    assert monitor.get_usage("kind")[0].n_measured == 0

    service.backfill_emissions()

    usage = monitor.get_usage("kind")[0]
    assert usage.n_measured == 1
    assert usage.energy_kwh == pytest.approx(0.5)


def _run_with_timer(fail: bool):
    timer = TaskTimer(compulsory_steps=["setup"])
    timer.start("setup")
    if fail:
        raise ValueError("boom")
    timer.stop("setup")
    return {"events": timer.get_events()}


@pytest.fixture
def failing_task(monkeypatch):
    # a registered task with its work replaced: only ActiveTiggerTask.__call__ is under test
    task = celery_app.tasks["train_ml"]
    monkeypatch.setattr(task, "run", _run_with_timer)
    task.push_request(id="failing-id")
    yield task
    task.pop_request()


def test_failed_task_releases_its_timer(failing_task):
    with pytest.raises(ValueError, match="boom"):
        failing_task(fail=True)

    assert monitoring._current_timer is None


def test_successful_task_releases_its_timer(failing_task):
    result = failing_task(fail=False)

    assert "emissions" in result["events"]
    assert pop_current_timer() is None
