from os import unlink
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
from activetigger.datamodels import TaskComputing

from task_manager.active_tigger_task import ActiveTiggerTask, QueueName
from task_manager.celery import celery_app
from task_manager.task_input import TaskInputs
from task_manager.task_names import TaskNames
from task_manager.tasks.compute_dfm import compute_dfm


class ComputeDfmTaskInputs(TaskInputs[str]):
    feature_name: str
    texts_path: Path
    path_process: Path
    # stored as the feature parameters once registered
    parameters: dict[str, Any]
    tfidf: bool = False
    ngrams: int = 1
    min_term_freq: int = 5
    max_term_freq: int | float = 1.0
    max_features: int | None = None
    log: bool = False
    language: str = "en"
    norm: str | None = None


# Return type must be a dict, a BaseModel would not be serialized by Celery
class ComputeDfmTaskResult(TypedDict):
    username: str
    project_slug: str
    features_path: str
    parameters: dict[str, Any]


class ComputeDfmTask(ActiveTiggerTask):
    # one uninterruptible call: not abortable, a stop kills the worker child
    name: TaskNames = "compute_dfm"
    # sklearn vectorizer, never uses the GPU
    queue = QueueName.CPU

    @classmethod
    def clean_temp_files(cls, computing_task: TaskComputing[ComputeDfmTaskInputs]):
        computing_task.inputs.texts_path.unlink(missing_ok=True)
        # result of a stopped task, never read by the callback
        computing_task.inputs.path_process.joinpath(f"dfm_{computing_task.id}.parquet").unlink(
            missing_ok=True
        )


@celery_app.task(
    bind=True,
    name=ComputeDfmTask.name,
    queue=ComputeDfmTask.queue,
    base=ComputeDfmTask,
    pydantic=True,
)
def compute_dfm_task(self: ComputeDfmTask, inputs: ComputeDfmTaskInputs) -> ComputeDfmTaskResult:
    texts = pd.read_pickle(inputs.texts_path)
    try:
        dtm = compute_dfm(
            texts,
            tfidf=inputs.tfidf,
            ngrams=inputs.ngrams,
            min_term_freq=inputs.min_term_freq,
            max_term_freq=inputs.max_term_freq,
            max_features=inputs.max_features,
            log=inputs.log,
            language=inputs.language,
            norm=inputs.norm,
        )
    finally:
        unlink(inputs.texts_path)
    features_path = inputs.path_process.joinpath(f"dfm_{self.request.id}.parquet")
    dtm.to_parquet(features_path)
    return {
        "project_slug": inputs.project_slug,
        "username": inputs.user,
        "features_path": str(features_path),
        "parameters": inputs.parameters,
    }
