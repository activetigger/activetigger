import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from task_manager.tasks.add_evalset_task import AddEvalsetTaskInputs
from task_manager.tasks.callback_tasks import TaskFailureReportForCallback
from task_manager.tasks.compute_bertopic import RUN_OWNER_FILE, ComputeBertopicTaskInput
from task_manager.tasks.duplicate_project_task import DuplicateProjectTaskInputs
from task_manager.tasks.generate_call_task import GenerateCallTaskInputs
from task_manager.tasks.train_image import TrainImageTaskInputs
from task_manager.tasks.train_ner import TrainNerTaskInputs

from activetigger.orchestrator import get_orchestrator
from activetigger.tasks import all_callbacks
from activetigger.tasks.callbacks.add_evalset_callback import AddEvalsetCallback
from activetigger.tasks.callbacks.compute_bertopic_callback import ComputeBertopicCallback
from activetigger.tasks.callbacks.duplicate_project_callback import DuplicateProjectCallback
from activetigger.tasks.callbacks.generate_call_callback import GenerateCallCallback
from activetigger.tasks.callbacks.train_image_callback import TrainImageCallback
from activetigger.tasks.callbacks.train_ner_callback import TrainNerCallback


def _report(task_name, exception="boom"):
    return TaskFailureReportForCallback(
        exception=exception, exception_type="Exception", task_name=task_name
    )


def _task(stopping=False, **inputs):
    return SimpleNamespace(stopping=stopping, inputs=SimpleNamespace(**inputs))


@pytest.mark.parametrize("task_name", sorted(all_callbacks.task_callbacks))
def test_failure_hook_takes_the_computing_task(task_name):
    hook = all_callbacks.task_callbacks[task_name].on_failure_task_specific
    assert list(inspect.signature(hook).parameters) == [
        "task_id",
        "task_report",
        "project_manager",
        "computing_task",
    ]


# the hooks read these inputs: a renamed field must fail here, not in production
@pytest.mark.parametrize(
    "inputs_model, fields",
    [
        (AddEvalsetTaskInputs, ["dataset"]),
        (GenerateCallTaskInputs, ["path_process"]),
        (ComputeBertopicTaskInput, ["name"]),
        (TrainImageTaskInputs, ["model_name"]),
        (TrainNerTaskInputs, ["model_name"]),
        (DuplicateProjectTaskInputs, ["target_slug", "target_dir", "target_static_dir"]),
    ],
)
def test_inputs_read_by_failure_hooks_exist(inputs_model, fields):
    assert set(fields) <= set(inputs_model.model_fields)


def test_add_evalset_failure_message():
    message = AddEvalsetCallback.on_failure_task_specific(
        "t1", _report("add_evalset"), MagicMock(), _task(dataset="test")
    )
    assert message == "Error in add_evalset_test : boom"


def test_generate_call_failure_recovers_answers(tmp_path):
    project = MagicMock()
    GenerateCallCallback.on_failure_task_specific(
        "t1", _report("generation"), project, _task(path_process=tmp_path)
    )
    project._recover_generations_from_jsonl.assert_called_once_with(
        tmp_path.joinpath("gen_t1.jsonl")
    )


@pytest.mark.parametrize("owner, removed", [("t1", True), ("other", False)])
def test_bertopic_failure_removes_only_its_own_run(tmp_path, owner, removed):
    path_run = tmp_path.joinpath("runs", "run1")
    path_run.mkdir(parents=True)
    path_run.joinpath(RUN_OWNER_FILE).write_text(owner)
    project = MagicMock()
    project.bertopic.path = tmp_path
    ComputeBertopicCallback.on_failure_task_specific(
        "t1", _report("compute_bertopic"), project, _task(name="run1")
    )
    assert path_run.exists() is not removed


@pytest.mark.parametrize(
    "callback, task_name", [(TrainImageCallback, "train_image"), (TrainNerCallback, "train_ner")]
)
def test_training_failure_deletes_the_model_row(callback, task_name):
    project = MagicMock()
    project.name = "p"
    callback.on_failure_task_specific("t1", _report(task_name), project, _task(model_name="m1"))
    project.db_manager.language_models_service.delete_model.assert_called_once_with("p", "m1")


def test_duplicate_failure_cleans_target(tmp_path, client):
    target_dir = tmp_path.joinpath("copy")
    target_static = tmp_path.joinpath("static-copy")
    target_dir.mkdir()
    target_static.mkdir()
    DuplicateProjectCallback.on_failure_task_specific(
        "t1",
        _report("duplicate_project"),
        None,
        _task(target_slug="copy-slug", target_dir=target_dir, target_static_dir=target_static),
    )
    assert not target_dir.exists() and not target_static.exists()
    errors = get_orchestrator().creation_errors
    assert errors.pop("copy-slug") == "Duplication failed: boom"


def test_stopped_duplication_is_cleaned_and_reported_cancelled(tmp_path, client):
    """A stopped task still runs its failure hook, and ends as stopped, not as an error"""
    from task_manager.tasks.callback_tasks import FailureCallbackPayload

    from activetigger.datamodels import TaskComputing

    orchestrator = get_orchestrator()
    target_dir = tmp_path.joinpath("copy")
    target_dir.mkdir()
    orchestrator.task_registry._computing_tasks["dup"] = TaskComputing(
        id="dup",
        callback_id="callback",
        kind="duplicate_project",
        user="root",
        project_slug="copy-slug",
        stopping=True,
        inputs=DuplicateProjectTaskInputs(
            user="root",
            project_slug="copy-slug",
            source_slug="source",
            target_slug="copy-slug",
            username="root",
            source_dir=tmp_path,
            target_dir=target_dir,
            source_static_dir=None,
            target_static_dir=None,
            target_params={},
        ),
    )
    reasons: list[str] = []
    orchestrator.task_registry.subscribe_task_end(lambda event: reasons.append(event.reason))
    try:
        DuplicateProjectCallback.on_failure(
            FailureCallbackPayload(
                task_id="dup",
                task_name="duplicate_project",
                report=TaskFailureReportForCallback(
                    exception="",
                    exception_type="TaskRevokedError",
                    task_name="duplicate_project",
                ),
            )
        )
    finally:
        orchestrator.task_registry._observers.pop()

    assert reasons == ["stopped"]
    assert not target_dir.exists()
    assert orchestrator.creation_errors.pop("copy-slug") == "Duplication cancelled"
    assert orchestrator.task_registry.get_computing_task("dup") is None
