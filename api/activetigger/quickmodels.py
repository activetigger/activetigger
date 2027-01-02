import datetime
import json
import os
import pickle
import shutil
import uuid
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from fastapi.responses import FileResponse
from pandas import DataFrame
from sklearn.preprocessing import StandardScaler
from task_manager.task_names import TaskNames
from task_manager.tasks.predict_ml_task import PredictMLTask, PredictMLTaskInputs
from task_manager.tasks.predict_with_features_task import (
    PredictWithFeaturesTask,
    PredictWithFeaturesTaskInputs,
)
from task_manager.tasks.train_ml import MODELS_WITHOUT_BALANCE
from task_manager.tasks.train_ml_task import TrainMLMultiClassInputs, TrainMLTask

from activetigger.config import config
from activetigger.data import Data
from activetigger.datamodels import (
    HyperparameterSearchModel,
    KnnParams,
    LMComputingOutModel,
    LogisticL1Params,
    LogisticL2Params,
    ModelDescriptionModel,
    ModelInformationsModel,
    ModelScoresModel,
    Multi_naivebayesParams,
    PredictedLabel,
    QuickModelComputed,
    QuickModelHistoryPoint,
    QuickModelsProjectStateModel,
    RandomforestParams,
    TaskComputing,
    TextDatasetModel,
)
from activetigger.db.languagemodels import ModelsService
from activetigger.db.manager import DatabaseManager
from activetigger.errors import InvalidInputError, NotFoundError
from activetigger.functions import (
    concat_text_columns,
    filter_prediction_labels,
    get_model_metrics,
    serve_temp_export,
)
from activetigger.task_registry import TaskRegistry

if TYPE_CHECKING:
    from activetigger.features import Features

# scores kept at each (re)training
HISTORY_SCORES = ["f1_macro", "f1_micro", "f1_weighted", "accuracy", "precision"]


class QuickModels:
    """
    Module to manage quickmodels
    - define available models
    - save a quickmodel/user
    - train quickmodels
    """

    path: Path
    available_models: dict[str, Any]
    task_registry: TaskRegistry
    loaded: dict
    language_models_service: ModelsService
    features: "Features | None"

    def __init__(
        self,
        project_slug: str,
        path: Path,
        task_registry: TaskRegistry,
        db_manager: DatabaseManager,
        features: "Features | None" = None,
    ) -> None:
        """
        Init Quickmodels class.

        `features` is the project-level `Features` manager. It is only
        required by `predict_on_dataset`, which delegates to it to build
        the per-feature compute specs and to source the text/paths
        series for the dataset being predicted on.
        """
        self.path: Path = path.joinpath("quickmodels")
        if not self.path.exists():
            os.mkdir(self.path)
        self.project_slug = project_slug

        self.language_models_service = db_manager.language_models_service
        self.task_registry = task_registry
        self.features = features

        # Models and default parameters
        self.available_models = {
            "logistic-l1": LogisticL1Params(costLogL1=1),
            "logistic-l2": LogisticL2Params(costLogL2=1),
            "knn": KnnParams(n_neighbors=3),
            "randomforest": RandomforestParams(n_estimators=500, max_features=None),
            "multi_naivebayes": Multi_naivebayesParams(alpha=1, fit_prior=True, class_prior=None),
        }

        self.loaded = {}

    def start_train_ml_task(
        self,
        project_slug: str,
        user: str,
        scheme: str,
        features: list,
        name: str,
        model_type: str,
        df: DataFrame,
        col_labels: str,
        col_features: list,
        standardize: bool = True,
        model_params: dict | None = None,
        cv10: bool = False,
        balance_classes: bool = False,
        exclude_labels: list[str] = [],
        test_size: float = 0.2,
        retrain: bool = False,
        texts: pd.Series | None = None,
        optimize: bool = False,
        dichotomize: str | None = None,
        search: HyperparameterSearchModel | None = None,
    ) -> str:
        """
        Add a new quickmodel for a user and a scheme
        """
        # features (standardized if needed) without rows with missing predictors
        X = df[col_features]
        f_na = X.isna().any(axis=1)
        if f_na.any():
            print(f"There is {f_na.sum()} predictor rows with missing values")
            X = X[~f_na]
        if standardize:
            X = DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)
        Y = df.loc[X.index, col_labels]
        labels = [str(i) for i in Y.unique() if pd.notna(i)]

        # default parameters
        if model_params is None:
            model_params = self.available_models[model_type].model_dump()
        if model_type in MODELS_WITHOUT_BALANCE:
            balance_classes = False

        # write the data on disk on a temporary file
        col_text = "text" if texts is not None else None
        df_task = pd.concat([Y, X], axis=1)
        if texts is not None:
            df_task[col_text] = texts.reindex(df_task.index)
        path_df = self.path.joinpath("train_ml_" + uuid.uuid4().hex + ".parquet")
        df_task.to_parquet(path_df)
        del df_task

        # queue celery task
        inputs = TrainMLMultiClassInputs(
            project_slug=project_slug,
            path=self.path,
            path_df=path_df,
            col_Y=col_labels,
            cols_X=list(X.columns),
            col_text=col_text,
            name=name,
            user=user,
            model_type=model_type,
            model_params=model_params,
            scheme=scheme,
            features=features,
            labels=labels,
            standardize=standardize,
            cv10=cv10,
            balance_classes=balance_classes,
            exclude_labels=exclude_labels,
            test_size=test_size,
            retrain=retrain,
            optimize=optimize,
            search=search,
            dichotomize=dichotomize,
            random_seed=config.random_seed,
            dataset="train",
        )

        return self.task_registry.start_task(TrainMLTask.name, inputs)

    def add(self, computing_task: TaskComputing[TrainMLMultiClassInputs]) -> None:
        """
        Add computed model in the database
        """
        inputs = computing_task.inputs
        model_path = self.path.joinpath(inputs.name)
        metrics = self._load_metrics(model_path) or {}
        params = {
            **inputs.model_params,
            **(metrics.get("model_params") or {}),
            "exclude_labels": inputs.exclude_labels,
            "optimize": metrics.get("search") is not None,
            "search": metrics.get("search"),
        }
        if inputs.dichotomize is not None:
            params["dichotomize"] = inputs.dichotomize

        self.language_models_service.add_model(
            kind="quickmodel",
            name=computing_task.inputs.name,
            user=computing_task.user,
            project=self.project_slug,
            scheme=computing_task.inputs.scheme,
            params=params,
            path=str(model_path),
            status="trained",
            retrain=computing_task.inputs.retrain,
            history_point=self._history_point(model_path),
        )

    @staticmethod
    def _load_metrics(model_path: Path) -> dict[str, Any] | None:
        """
        Metrics file written by the training task
        """
        try:
            with open(model_path / "metrics_training.json") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    @staticmethod
    def _history_point(model_path: Path) -> dict[str, Any] | None:
        """
        Summary of the scores of the training just finished
        """
        metrics = QuickModels._load_metrics(model_path)
        if metrics is None:
            return None

        def summary(scores: dict | None) -> dict[str, float | None] | None:
            if not scores:
                return None
            return {k: scores[k] for k in HISTORY_SCORES if isinstance(scores.get(k), (int, float))}

        return QuickModelHistoryPoint(
            time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            n_tags=metrics.get("n_tags"),
            train=summary(metrics.get("train")),
            test=summary(metrics.get("trainvalid")),
            cv10=summary(metrics.get("cv10")),
        ).model_dump()

    def get_history(self, name: str) -> list[QuickModelHistoryPoint]:
        """
        Scores of the successive (re)trainings of a model
        """
        history = self.language_models_service.get_model_history(self.project_slug, name)
        return [QuickModelHistoryPoint(**p) for p in history]

    def available(self) -> dict[str, list[ModelDescriptionModel]]:
        """
        Return available models per scheme
        """
        existing = self.language_models_service.available_models(self.project_slug, "quickmodel")
        r: dict[str, list[ModelDescriptionModel]] = {}
        for m in existing:
            # quickmodels are always attached to a scheme
            if m.scheme is None:
                continue
            r.setdefault(m.scheme, []).append(m)
        return r

    def get(self, name: str) -> QuickModelComputed:
        """
        Load the content of a specific model
        (cache in memory)
        """
        if not self.exists(name):
            raise NotFoundError("The model does not exist in database")
        if name in self.loaded:
            return self.loaded[name]
        else:
            path = self.path.joinpath(name)
            if not path.exists():
                raise NotFoundError("The model path does not exist")
            with open(path / "model.pkl", "rb") as file:
                sm: QuickModelComputed = pickle.load(file)
            return sm

    def get_dichotomize(self, name: str, sm: QuickModelComputed) -> str | None:
        """
        Label a model was dichotomized on (database fallback for older models)
        """
        if hasattr(sm, "dichotomize"):
            return sm.dichotomize
        value = sm.model_params.get("dichotomize")
        if value is None:
            db_params = self.language_models_service.get_model_db_parameters(
                self.project_slug, name
            )
            value = (db_params or {}).get("dichotomize")
        return value

    def get_prediction(self, name: str) -> DataFrame:
        """
        Get a specific quickmodel
        """
        sm = self.get(name)
        if sm.proba is None:
            raise ValueError("No probability available for this model")
        return sm.proba

    def get_prediction_element(self, model_name: str, element_id: Any) -> PredictedLabel:
        """
        Get prediction for a specific element
        """
        sm = self.get(model_name)
        if sm.proba is None:
            raise ValueError("No probability available for this model")
        if element_id not in sm.proba.index:
            raise NotFoundError("Element ID not found in the predictions")
        predicted_label = sm.proba.loc[element_id, "prediction"]
        predicted_proba = round(sm.proba.loc[element_id, predicted_label], 2)
        predicted_entropy = round(sm.proba.loc[element_id, "entropy"], 2)
        return PredictedLabel(
            label=predicted_label,
            proba=None if np.isnan(predicted_proba) else predicted_proba,
            entropy=None if np.isnan(predicted_entropy) else predicted_entropy,
        )

    def training(self) -> dict[str, LMComputingOutModel]:
        """
        Currently under training / predicting. Returns one entry per user
        so the frontend can render a progress bar for either kind of
        quickmodel process (train_quickmodel or predict_with_features).
        """
        kinds: list[TaskNames] = ["train_ml", "predict_with_features", "predict_ml"]
        r: dict[str, LMComputingOutModel] = {}
        for e in cast(
            list[
                TaskComputing[
                    TrainMLMultiClassInputs | PredictWithFeaturesTaskInputs | PredictMLTaskInputs
                ]
            ],
            self.task_registry.project_computing_tasks(self.project_slug, kinds=kinds),
        ):
            r[e.user] = LMComputingOutModel(
                name=getattr(e, "name", ""),
                status="training" if e.kind == "train_ml" else "predicting",
                progress=self.task_registry.task_progress(e.id),
            )
        return r

    def exists(self, name: str) -> bool:
        """
        Test if a quickmodel exists for a user/scheme
        """
        existing = self.language_models_service.available_models(self.project_slug, "quickmodel")
        return name in [m.name for m in existing]

    def export_prediction(self, name: str, format: str = "csv") -> tuple[BytesIO, dict[str, str]]:
        """
        Function to export the prediction of a quickmodel
        """
        # get data
        table = self.get_prediction(name)
        # convert to payload
        if format == "csv":
            output = BytesIO()
            pd.DataFrame(table).to_csv(output)
            output.seek(0)
            headers = {
                "Content-Disposition": 'attachment; filename="data.csv"',
                "Content-Type": "text/csv",
            }
            return output, headers
        elif format == "xlsx":
            output = BytesIO()
            pd.DataFrame(table).to_excel(output)
            output.seek(0)
            headers = {
                "Content-Disposition": 'attachment; filename="data.xlsx"',
                "Content-Type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            }
            return output, headers
        elif format == "parquet":
            output = BytesIO()
            pd.DataFrame(table).to_parquet(output)
            output.seek(0)
            headers = {
                "Content-Disposition": 'attachment; filename="data.parquet"',
                "Content-Type": "application/octet-stream",
            }
            return output, headers
        else:
            raise ValueError("Format not supported")

    def export_prediction_file(
        self,
        name: str,
        dataset: str = "all",
        format: str = "parquet",
        col_id: str | None = None,
        labels: list[str] | None = None,
    ) -> FileResponse:
        """
        Serve the prediction parquet produced by `predict_on_dataset`,
        optionally restricted to rows predicted with one of `labels`.
        """
        file_name = f"predict_{dataset}.parquet"
        path = self.path.joinpath(name).joinpath(file_name)
        if not path.exists():
            raise FileNotFoundError(
                f"The file {file_name} does not exist for this model, please run prediction again."
            )

        if format not in ("parquet", "csv", "xlsx"):
            raise ValueError("Format not supported")

        def load() -> DataFrame:
            df = pd.read_parquet(path)
            target_col = col_id.removeprefix("dataset_") if col_id else "id_external"
            df = df.reset_index()
            first_col = df.columns[0]
            if first_col != target_col:
                df.rename(columns={first_col: target_col}, inplace=True)
            return df[[target_col] + [c for c in df.columns if c != target_col]]

        # filtered export: one-off file, never cached
        if labels:
            df = pd.read_parquet(path) if format == "parquet" else load()
            df = filter_prediction_labels(df, labels)
            return serve_temp_export(
                df, format, f"{file_name}.filtered.{format}", self.path.joinpath(name)
            )

        if format == "parquet":
            return FileResponse(path=path, filename=file_name)

        ext = "csv" if format == "csv" else "xlsx"
        out_name = f"{file_name}.{ext}"
        out_path = self.path.joinpath(name).joinpath(out_name)
        if not out_path.exists() or out_path.stat().st_mtime < path.stat().st_mtime:
            df = load()
            if format == "csv":
                df.to_csv(out_path, index=False)
            else:
                df.to_excel(out_path, index=False)

        return FileResponse(path=out_path, filename=out_name)

    def state(self) -> QuickModelsProjectStateModel:
        return QuickModelsProjectStateModel(
            options=self.available_models,
            available=self.available(),
            training=self.training(),
        )

    def delete(self, name: str) -> None:
        """
        Delete a specific quickmodel
        """
        if not self.exists(name):
            raise NotFoundError("The model does not exist")

        # delete from the database
        self.language_models_service.delete_model(self.project_slug, name)

        # delete from the filesystem
        model_path = self.path.joinpath(name)
        if model_path.exists():
            shutil.rmtree(model_path)

        # delete from the loaded cache
        if name in self.loaded:
            del self.loaded[name]

    def start_predicting_process(
        self,
        name: str,
        username: str,
        df: DataFrame,
        dataset: str,
        col_dataset: str,
        cols_features: list,
        col_label: str | None = None,
        col_text: str | None = None,
        statistics: list[str] | None = None,
    ) -> str:
        """
        Start the predicting process for a specific model
        """
        if not self.exists(name):
            raise NotFoundError("The model does not exist")
        sm = self.get(name)
        file_name = f"predict_{dataset}.parquet"

        # write df on disk on a temporary file read by the worker
        path_df = self.path.joinpath(name, "predict_ml_" + uuid.uuid4().hex + ".parquet")
        df.to_parquet(path_df)

        # queue celery task (the worker loads model.pkl from the model directory)
        inputs = PredictMLTaskInputs(
            user=username,
            path=self.path.joinpath(name),
            path_df=path_df,
            project_slug=self.project_slug,
            model_name=name,
            col_dataset=col_dataset,
            col_features=cols_features,
            col_label=col_label,
            file_name=file_name,
            statistics=statistics,
            col_text=col_text,
            exclude_labels=sm.exclude_labels,
        )

        del df
        print("Predicting process started")
        return self.task_registry.start_task(PredictMLTask.name, inputs)

    def get_predict_on_dataset_task(
        self,
        name: str,
        username: str,
        dataset: str = "all",
    ) -> str:
        """
        Enqueue a `PredictWithFeatures` task that (re)computes the
        features the quickmodel was trained on for the requested dataset
        and applies the model to them. The proba DataFrame is saved to
        `<quickmodel_dir>/predict_<dataset>.parquet` and can be served
        by `export_prediction_file`.
        """
        sm = self._get_sm_for_predict(name)
        data = self._dataset_texts(dataset)
        return self._get_predict_with_features_task(sm, username, dataset, data)

    def get_predict_on_external_dataset_task(
        self,
        name: str,
        username: str,
        external_dataset: TextDatasetModel,
    ) -> str:
        """
        Enqueue a `PredictWithFeatures` task on an uploaded external
        dataset. Mirrors the BERT flow: the file lives under the
        project's dataset dir, `cols_text` are concatenated into a
        single text column, and the resulting proba DataFrame is saved
        to `<quickmodel_dir>/predict_external.parquet`.
        """
        sm = self._get_sm_for_predict(name)
        assert self.features is not None  # invariant enforced above

        if not external_dataset.cols_text:
            raise ValueError("At least one text column must be selected")
        if not external_dataset.id:
            raise ValueError("An id column must be selected")
        if not external_dataset.filename:
            raise ValueError("No data file associated with the external dataset")

        path_data = self.features.data.get_path(external_dataset.filename)
        if not path_data.exists():
            raise FileNotFoundError(
                f"External dataset file '{external_dataset.filename}' not found. Upload it first."
            )

        df = Data.read_dataset(path_data)
        missing = [
            c for c in [*external_dataset.cols_text, external_dataset.id] if c not in df.columns
        ]
        if missing:
            raise NotFoundError(f"Columns not found in file: {missing}")

        texts = concat_text_columns(df, external_dataset.cols_text)
        texts.index = df[external_dataset.id].apply(str)
        texts.index.name = None
        texts = texts.dropna()
        if texts.index.duplicated().any():
            raise ValueError(
                f"Duplicate values in id column '{external_dataset.id}' — ids must be unique"
            )

        return self._get_predict_with_features_task(sm, username, "external", texts)

    def mark_prediction_done(self, name: str, dataset: str) -> None:
        """
        Persist a `predicted_<dataset>` flag on the quickmodel row so
        the Prediction tab can warn before overwriting and the Export
        panel can gate the download button. Only tracked for datasets
        that ship a persistent file (`all` and `external`).
        """
        if dataset not in ("all", "external"):
            return
        try:
            self.language_models_service.set_model_params(
                self.project_slug, name, flag=f"predicted_{dataset}", value=True
            )
        except Exception as e:
            print(f"Could not set predicted_{dataset} flag for {name}: {e}")

    def _get_sm_for_predict(self, name: str) -> QuickModelComputed:
        if self.features is None:
            raise RuntimeError(
                "QuickModels was instantiated without a Features manager; "
                "prediction pipelines need it to build the compute specs."
            )
        sm = self.get(name)
        if not sm.features:
            raise ValueError(f"Quickmodel '{name}' has no features attached")
        return sm

    def _get_predict_with_features_task(
        self,
        sm: QuickModelComputed,
        username: str,
        dataset: str,
        data: pd.Series,
    ) -> str:
        """
        Shared dispatch path for `predict_on_dataset` and
        `predict_on_external_dataset`. Builds the PredictWithFeatures
        task, wires the progress callable, and registers a
        `QuickModelComputing` entry so the frontend can render a bar.
        """
        assert self.features is not None
        specs, data_path = self.features.build_compute_specs(sm.features, data)

        task_inputs = PredictWithFeaturesTaskInputs(
            user=username,
            project_slug=self.project_slug,
            name=sm.name,
            dataset=dataset,
            specs=specs,
            data_path=data_path,
            path_process=self.features.path_all.parent,
            path_models=self.features.path_models,
            language=self.features.lang,
            path_quickmodel=self.path.joinpath(sm.name),
            file_name=f"predict_{dataset}.parquet",
        )

        return self.task_registry.start_task(PredictWithFeaturesTask.name, task_inputs)

    def _dataset_texts(self, dataset: str) -> pd.Series:
        """
        Assemble the input series consumed by feature computation for
        the requested dataset.

        For "all" we read `path_data_all` (plus imported elements) and index the series
        by `id_external` so the saved prediction parquet carries a
        meaningful row id (the CSV/xlsx exporter then promotes it to a
        first-position column named after `col_id`, matching the shape
        of the BERT prediction export).
        """
        assert self.features is not None
        if dataset == "all":
            df = pd.read_parquet(self.features.path_all, columns=["id_external", "text"])
            series = df["text"]
            series.index = df["id_external"].astype(str)
            # add imported elements (only present in the split files), as for BERT
            data = self.features.data
            for subset in (data.train, data.valid, data.test):
                if subset is None or not {"id_external", "text"}.issubset(subset.columns):
                    continue
                extra = subset["text"].copy()
                extra.index = subset["id_external"].astype(str)
                extra = extra[~extra.index.isin(series.index)]
                if not extra.empty:
                    series = pd.concat([series, extra])
            series.index.name = "id_external"
            return series
        if dataset == "annotable":
            return self.features.concat_split_column("text", dataset="all")
        return self.features.concat_split_column("text", dataset=dataset)

    def get_informations(self, model_name) -> ModelInformationsModel:
        """
        Informations on the bert model from the files
        """

        if not self.exists(model_name):
            raise NotFoundError(f"The model {model_name} does not exist")
        sm = self.get(model_name)
        # params = self.get_parameters(model_name)
        metrics = get_model_metrics(self.path.joinpath(model_name))
        if metrics is None:
            metrics = {}

        return ModelInformationsModel(
            params={"exclude_labels": sm.exclude_labels},
            scores=ModelScoresModel(
                internalvalid_scores=metrics.get("trainvalid", None),
                valid_scores=metrics.get("valid", None),
                test_scores=metrics.get("test", None),
                outofsample_scores=metrics.get("outofsample", None),
                train_scores=metrics.get("train", None),
            ),
        )

    def rename(self, former_name: str, new_name: str) -> None:
        """
        Rename a model (copy it)
        """
        # get model
        model = self.language_models_service.get_model(self.project_slug, former_name)
        if model is None:
            raise NotFoundError("Model does not exist")
        if (Path(model.path) / "status.log").exists():
            raise Exception("Model is currently computing")
        self.language_models_service.rename_model(self.project_slug, former_name, new_name)
        model_path = Path(model.path)
        new_path = model_path.parent / model_path.name.replace(former_name, new_name)
        os.rename(model_path, new_path)

    def drop_models(self, which: str = "all") -> None:
        """
        Drop all quickmodels of a specific kind
        """
        existing = self.language_models_service.available_models(self.project_slug, "quickmodel")
        if which == "all":
            for m in existing:
                self.delete(m.name)
        else:
            raise InvalidInputError("Kind not recognized")
