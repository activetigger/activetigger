import json
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest
from celery.exceptions import TaskRevokedError
from task_manager.tasks.train_ml import (
    TrainMLMultiClass,
    TrainMLMultiClassInputs,
    _randomforest_grid,
    optimize_hyperparameters,
)

from activetigger.datamodels import HyperparameterSearchModel
from activetigger.project import Project


def _data(n_per_class: list[int], n_features: int = 6) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(len(n_per_class)), n_per_class)
    X = rng.normal(size=(len(y), n_features)) + y[:, None]
    index = [f"e{i}" for i in range(len(y))]
    cols = [f"f{i}" for i in range(n_features)]
    return pd.DataFrame(X, index=index, columns=cols), pd.Series(y.astype(str), index=index)


def test_search_returns_renamed_best_params():
    X, Y = _data([30, 30])
    search = optimize_hyperparameters(
        "logistic-l2", X, Y, False, n_jobs=1, model_params={"costLogL2": 1}
    )
    assert search.status == "tuned"
    assert set(search.best_params) == {"costLogL2"}
    assert search.cv == 10 and search.best_score is not None


def test_search_adapts_folds_to_smallest_class():
    X, Y = _data([30, 4])
    search = optimize_hyperparameters("knn", X, Y, False, n_jobs=1, model_params={"n_neighbors": 3})
    assert search.status == "tuned" and search.cv == 4


def test_search_skipped_with_reason():
    X, Y = _data([30, 2])
    search = optimize_hyperparameters("logistic-l2", X, Y, False, n_jobs=1)
    assert search.status == "skipped"
    assert "class '1' has 2 annotations" in (search.reason or "")


def test_search_can_be_cancelled_between_candidates():
    X, Y = _data([30, 30])
    calls = []

    def check() -> None:
        calls.append(1)
        if len(calls) == 2:
            raise TaskRevokedError()

    with pytest.raises(TaskRevokedError):
        optimize_hyperparameters(
            "logistic-l2",
            X,
            Y,
            False,
            n_jobs=1,
            model_params={"costLogL2": 1},
            check_cancelled=check,
        )
    assert len(calls) == 2


def test_randomforest_grid_is_consistent():
    assert _randomforest_grid(768) == {"max_features": [9, 27, 256]}
    assert _randomforest_grid(1024) == {"max_features": [10, 32, 256]}
    assert _randomforest_grid(2) == {"max_features": [1]}


def test_training_records_search_and_dichotomize(tmp_path):
    X, Y = _data([30, 30])
    df = pd.concat([Y.rename("labels"), X], axis=1)
    path_df = tmp_path / "data.parquet"
    df.to_parquet(path_df)
    inputs = TrainMLMultiClassInputs(
        project_slug="p",
        path=tmp_path,
        path_df=path_df,
        col_Y="labels",
        cols_X=list(X.columns),
        name="m1",
        user="root",
        model_type="knn",
        model_params={"n_neighbors": 3},
        scheme="s1",
        features=["f"],
        labels=["0", "1"],
        optimize=True,
        dichotomize="0",
    )
    TrainMLMultiClass("id", inputs, is_aborted=lambda: False).run()

    with open(tmp_path / "m1" / "metrics_training.json") as f:
        metrics = json.load(f)
    assert metrics["search"]["status"] == "tuned"
    assert metrics["model_params"]["n_neighbors"] == metrics["search"]["best_params"]["n_neighbors"]
    sm = pd.read_pickle(tmp_path / "m1" / "model.pkl")
    assert sm.optimize is True and sm.dichotomize == "0"
    assert sm.model_params == metrics["model_params"]


def test_retrain_keeps_search_without_running_it(tmp_path, monkeypatch):
    X, Y = _data([30, 30])
    path_df = tmp_path / "data.parquet"
    pd.concat([Y.rename("labels"), X], axis=1).to_parquet(path_df)
    previous = HyperparameterSearchModel(
        status="tuned", best_params={"n_neighbors": 7}, best_score=0.9, cv=10
    )
    inputs = TrainMLMultiClassInputs(
        project_slug="p",
        path=tmp_path,
        path_df=path_df,
        col_Y="labels",
        cols_X=list(X.columns),
        name="m1",
        user="root",
        model_type="knn",
        model_params={"n_neighbors": 7},
        scheme="s1",
        features=["f"],
        labels=["0", "1"],
        search=previous,
    )

    def fail(*args, **kwargs):
        raise AssertionError("the search must not run on retrain")

    monkeypatch.setattr("task_manager.tasks.train_ml.optimize_hyperparameters", fail)
    TrainMLMultiClass("id", inputs, is_aborted=lambda: False).run()

    sm = pd.read_pickle(tmp_path / "m1" / "model.pkl")
    assert sm.optimize is True and sm.search == previous
    assert sm.model_params == {"n_neighbors": 7}


@pytest.mark.parametrize("status, search_again", [("tuned", False), ("skipped", True)])
def test_retrain_runs_search_again_only_if_skipped(status, search_again):
    search = HyperparameterSearchModel(status=status)
    model = SimpleNamespace(
        model_type="knn",
        features=["f"],
        model_params={"n_neighbors": 3},
        standardize=False,
        cv10=False,
        balance_classes=False,
        exclude_labels=[],
        test_size=0.2,
        search=search,
    )
    calls = []
    project = SimpleNamespace(
        quickmodels=SimpleNamespace(get=lambda name: model, get_dichotomize=lambda name, sm: None),
        start_train_quickmodel_task=lambda qm, user, **kw: calls.append((qm, kw)),
    )
    Project.get_retrain_quickmodel_task(cast(Project, project), "m1", "s1", "root")
    quickmodel, kwargs = calls[0]
    assert quickmodel.optimize is search_again
    assert kwargs["search"] == (None if search_again else search)
