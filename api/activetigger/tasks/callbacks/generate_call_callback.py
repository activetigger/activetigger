# use task specification to ensure name and return are in sync with task_manager
from task_manager.tasks.generate_call_task import GenerateCallTask, GenerateCallTaskResult

# ensure the callback definition is what we expect by using the TaskCallback abstraction
from activetigger.tasks.task_callback import TaskCallback


class GenerateCallCallback(TaskCallback):
    # task_name is used to identify which callback to execute
    task_name = GenerateCallTask.name

    # the outputs are in the run parquet: flip the run status
    @classmethod
    def on_complete_task_specific(
        cls, task_id: str, task_result: GenerateCallTaskResult, project_manager, computing_task
    ):
        project_manager.generations.finish_run(
            task_result["run_id"], "done", n_elements=task_result["n_elements"]
        )

    # keep the answers already paid for, whether the run failed or was stopped
    @classmethod
    def on_failure_task_specific(cls, task_id, task_report, project_manager, computing_task):
        stopped = computing_task.stopping or task_report.exception_type == "TaskRevokedError"
        project_manager.generations.close_unfinished_run(
            computing_task.inputs.run_id, "interrupted" if stopped else "error"
        )
        return None
