import threading

from task_manager.task_input import TaskInputs
from task_manager.tasks.callback_tasks import SuccessCallbackPayload

from activetigger.datamodels import TaskComputing
from activetigger.orchestrator import get_orchestrator
from activetigger.tasks.callbacks.prepare_dataset_callback import PrepareDatasetCallback


def test_slow_success_callback_delivered_twice_runs_once(client, monkeypatch):
    """The worker retries a callback the API is still processing: the second delivery is dropped"""
    registry = get_orchestrator().task_registry
    registry._computing_tasks["slow"] = TaskComputing(
        id="slow",
        callback_id="callback",
        kind="prepare_dataset",
        user="root",
        project_slug=None,
        inputs=TaskInputs(project_slug=None, user="root"),
    )
    runs: list[str] = []
    started = threading.Event()
    release = threading.Event()

    def slow_hook(task_id, task_result, project_manager, computing_task):
        runs.append(task_id)
        started.set()
        release.wait(timeout=5)

    monkeypatch.setattr(PrepareDatasetCallback, "on_complete_task_specific", slow_hook)
    payload = SuccessCallbackPayload(task_id="slow", task_name="prepare_dataset", results={})

    first = threading.Thread(target=PrepareDatasetCallback.on_complete, args=(payload,))
    first.start()
    assert started.wait(timeout=5)
    # retry while the first delivery is still running
    PrepareDatasetCallback.on_complete(payload)
    release.set()
    first.join(timeout=5)

    assert runs == ["slow"]
    assert registry.get_computing_task("slow") is None
