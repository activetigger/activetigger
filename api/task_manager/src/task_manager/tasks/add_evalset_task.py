import json
from pathlib import Path
from typing import TypedDict

import pandas as pd
from activetigger.datamodels import EvalSetDataModel, EvalSetImageModel, TaskComputing

from task_manager.active_tigger_task import AbortableActiveTiggerTask, QueueName
from task_manager.celery import celery_app
from task_manager.task_input import TaskInputs
from task_manager.task_names import TaskNames
from task_manager.tasks.add_evalset import add_evalset, add_evalset_image


class AddEvalsetTaskInputs(TaskInputs[str]):
    dataset: str
    path_project: Path
    # pickled Series of every id already in the project (index: internal, values: external)
    index_path: Path
    # exactly one of the two payloads is set, by project kind
    evalset_data: EvalSetDataModel | None = None
    evalset_image: EvalSetImageModel | None = None
    # text projects: labels allowed per scheme column; image projects: labels of the scheme
    schemes: dict[str, list[str]] = {}
    scheme: list[str] | None = None


# Return type must be a dict, a BaseModel would not be serialized by Celery
class AddEvalsetTaskResult(TypedDict):
    project_slug: str
    dataset: str
    username: str
    n_rows: int
    annotations_path: str
    evalset_path: str


class AddEvalsetTask(AbortableActiveTiggerTask):
    name: TaskNames = "add_evalset"
    queue = QueueName.CPU

    @classmethod
    def clean_temp_files(cls, computing_task: TaskComputing[AddEvalsetTaskInputs]):
        computing_task.inputs.index_path.unlink(missing_ok=True)
        computing_task.inputs.path_project.joinpath(
            f"eval_{computing_task.inputs.dataset}_{computing_task.id}.parquet"
        ).unlink(missing_ok=True)
        computing_task.inputs.path_project.joinpath(f"add_evalset_{computing_task.id}.json").unlink(
            missing_ok=True
        )


@celery_app.task(
    bind=True,
    name=AddEvalsetTask.name,
    queue=AddEvalsetTask.queue,
    base=AddEvalsetTask,
    pydantic=True,
)
def add_evalset_task(self: AddEvalsetTask, inputs: AddEvalsetTaskInputs) -> AddEvalsetTaskResult:
    # provisional file
    output_path = inputs.path_project.joinpath(f"eval_{inputs.dataset}_{self.request.id}.parquet")
    try:
        ids_all = pd.read_pickle(inputs.index_path)
        index_all = ids_all.index
        external_all = set(ids_all.astype(str))
        if inputs.evalset_image is not None:
            n_rows, schemes_elements = add_evalset_image(
                inputs.dataset,
                inputs.evalset_image,
                inputs.path_project,
                index_all,
                external_all,
                output_path,
                scheme=inputs.scheme,
                schemes=inputs.schemes,
                is_aborted=self.is_aborted,
                update_progress=self.update_progress,
            )
        elif inputs.evalset_data is not None:
            n_rows, schemes_elements = add_evalset(
                inputs.dataset,
                inputs.evalset_data,
                inputs.path_project,
                index_all,
                external_all,
                output_path,
                schemes=inputs.schemes,
                is_aborted=self.is_aborted,
            )
        else:
            raise Exception("No evalset payload provided")
        annotations_path = inputs.path_project.joinpath(f"add_evalset_{self.request.id}.json")
        with open(annotations_path, "w") as f:
            json.dump(schemes_elements, f)
    except Exception:
        output_path.unlink(missing_ok=True)
        raise
    finally:
        inputs.index_path.unlink(missing_ok=True)
    return {
        "project_slug": inputs.project_slug,
        "dataset": inputs.dataset,
        "username": inputs.user,
        "n_rows": n_rows,
        "annotations_path": str(annotations_path),
        "evalset_path": str(output_path),
    }
