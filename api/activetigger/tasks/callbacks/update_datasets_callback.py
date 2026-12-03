from pathlib import Path
from typing import cast

from fastapi.encoders import jsonable_encoder

# use task specification to ensure name and return are in sync with task_manager
from task_manager.tasks.update_datasets_task import (
    UpdateDatasetsTask,
    UpdateDatasetsTaskInputs,
    UpdateDatasetsTaskResult,
)

from activetigger.config import config
from activetigger.datamodels import TaskComputing
from activetigger.project import Project

# ensure the callback definition is what we expect by using the TaskCallback abstraction
from activetigger.tasks.task_callback import TaskCallback


class UpdateDatasetsCallback(TaskCallback):
    # task_name is used to identify which callback to execute
    task_name = UpdateDatasetsTask.name

    # the worker wrote a provisional train file: promote it, save the new
    # params and reload the data, all in one place so they never disagree
    @classmethod
    def on_complete_task_specific(
        cls,
        task_id: str,
        task_result: UpdateDatasetsTaskResult,
        project_manager: Project | None,
        computing_task: TaskComputing[UpdateDatasetsTaskInputs],
    ):
        # project scope task always receive a populated project_manager
        project_manager = cast(Project, project_manager)
        params = project_manager.params
        changed = task_result["train_path"] is not None
        if changed and params.dir:
            Path(task_result["train_path"]).replace(params.dir.joinpath(config.train_file))
            params.cols_context = task_result["cols_context"]
            params.cols_text = task_result["cols_text"]
            if task_result["n_train"] is not None:
                params.n_train = task_result["n_train"]
        # name/language changes were applied in memory by the dispatcher: always persist
        project_manager.db_manager.projects_service.update_project(
            params.project_slug, jsonable_encoder(params)
        )
        if not changed:
            return
        # reload the data in memory
        project_manager.data.load_dataset("all")
        # reset the features file and load the dataset again
        if task_result["reset_features"]:
            project_manager.features.reset_features_file()
            project_manager.bertopic.clear_bertopic()
            project_manager.projections.clear_projections()

    @classmethod
    def on_failure_task_specific(cls, task_id, task_report, project_manager, computing_task):
        return None
