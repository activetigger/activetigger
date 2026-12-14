from pathlib import Path
from typing import TypedDict

from activetigger.datamodels import GenerationParams, PostprocessStep, TaskComputing

from task_manager.active_tigger_task import AbortableActiveTiggerTask, QueueName
from task_manager.celery import celery_app
from task_manager.task_input import TaskInputs
from task_manager.task_names import TaskNames
from task_manager.tasks.generate_call import generate_call


class GenerateCallTaskInputs(TaskInputs[str]):
    run_id: int
    pipeline_id: int
    pipeline_name: str
    dataset: str
    # sampled elements (deleted after the run) or the dataset file itself
    path_input: Path
    delete_input: bool = True
    path_output: Path
    # file holding the decrypted api key, so it never goes through the broker
    path_secret: Path
    prompt: str
    model_slug: str
    endpoint: str
    params: GenerationParams
    steps: list[PostprocessStep]
    labels: list[str] | None = None
    multilabel: bool = False
    cols_context: list[str]
    n_workers: int = 1


# Return type must be a dict, a BaseModel would not be serialized by Celery
class GenerateCallTaskResult(TypedDict):
    run_id: int
    n_elements: int
    n_na: int


class GenerateCallTask(AbortableActiveTiggerTask):
    name: TaskNames = "generation"
    queue = QueueName.CPU

    @classmethod
    def clean_temp_files(cls, computing_task: TaskComputing[GenerateCallTaskInputs]):
        computing_task.inputs.path_secret.unlink(missing_ok=True)
        if computing_task.inputs.delete_input:
            computing_task.inputs.path_input.unlink(missing_ok=True)


@celery_app.task(
    bind=True,
    name=GenerateCallTask.name,
    queue=GenerateCallTask.queue,
    base=GenerateCallTask,
    pydantic=True,
)
def generate_call_task(
    self: GenerateCallTask, inputs: GenerateCallTaskInputs
) -> GenerateCallTaskResult:
    try:
        n_elements, n_na = generate_call(
            inputs.path_input,
            inputs.path_output,
            inputs.prompt,
            inputs.model_slug,
            inputs.endpoint,
            inputs.path_secret.read_text(),
            inputs.params,
            inputs.steps,
            inputs.labels,
            inputs.cols_context,
            n_workers=inputs.n_workers,
            is_aborted=self.is_aborted,
            multilabel=inputs.multilabel,
            update_progress=self.update_progress,
        )
    finally:
        inputs.path_secret.unlink(missing_ok=True)
        if inputs.delete_input:
            inputs.path_input.unlink(missing_ok=True)
    return {"run_id": inputs.run_id, "n_elements": n_elements, "n_na": n_na}
