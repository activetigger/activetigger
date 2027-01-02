import datetime
import json
from datetime import timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from activetigger.datamodels import ModelDescriptionModel
from activetigger.db import DBException
from activetigger.db.models import (
    Models,
)


def _load_history(statistics: str | None) -> list[dict[str, Any]]:
    """
    Parse the history stored as a JSON list in Models.statistics
    """
    if not statistics:
        return []
    try:
        history = json.loads(statistics)
    except ValueError:
        return []
    return history if isinstance(history, list) else []


class ModelsService:
    """
    Database service for models
    """

    SessionMaker: sessionmaker[Session]

    def __init__(self, sessionmaker: sessionmaker[Session]):
        self.SessionMaker = sessionmaker

    def available_models(self, project_slug: str, kind: str) -> list[ModelDescriptionModel]:
        """
        Get available models in database
        """
        with self.SessionMaker() as session:
            models = session.execute(
                select(Models.name, Models.parameters, Models.path, Models.scheme_name, Models.time)
                .filter_by(
                    project_slug=project_slug,
                    status="trained",
                    kind=kind,
                )
                .order_by(Models.time.desc())
            ).all()
        return [
            ModelDescriptionModel(
                name=m.name,
                kind=kind,
                scheme=m.scheme_name,
                path=m.path,
                parameters=m.parameters,
                time=str(m.time),
                predicted_all=bool((m.parameters or {}).get("predicted_all", False)),
                predicted_external=bool((m.parameters or {}).get("predicted_external", False)),
            )
            for m in models
        ]

    def add_model(
        self,
        kind: str,
        project: str,
        name: str,
        user: str,
        status: str,
        scheme: str | None,
        params: dict[str, Any],
        path: str,
        retrain: bool = False,
        history_point: dict[str, Any] | None = None,
    ):
        """
        history_point : appended to the history kept in statistics
        """
        session = self.SessionMaker()

        # test if the name does not exist
        models = (
            session.query(Models).filter(Models.name == name, Models.project_slug == project).all()
        )
        if (len(models) == 1) and retrain:
            models[0].time = datetime.datetime.now(timezone.utc)
            # keep the runtime flags, refresh the (possibly re-tuned) parameters
            models[0].parameters = {**(models[0].parameters or {}), **params}
            if history_point is not None:
                history = _load_history(models[0].statistics)
                models[0].statistics = json.dumps([*history, history_point])
        elif len(models) > 0:
            # A model already exists, we can't have another one
            raise Exception("Model already exists")
        else:
            # it's a new model that must be saved into the database
            model = Models(
                project_slug=project,
                time=datetime.datetime.now(timezone.utc),
                kind=kind,
                name=name,
                user_name=user,
                parameters=params,
                scheme_name=scheme,
                status=status,
                path=path,
                statistics=json.dumps([history_point]) if history_point is not None else None,
            )
            session.add(model)
        session.commit()
        session.close()

    def get_model_history(self, project_slug: str, name: str) -> list[dict[str, Any]]:
        """
        Get the history of (re)trainings of a model
        """
        with self.SessionMaker() as session:
            row = session.execute(
                select(Models.statistics).filter_by(project_slug=project_slug, name=name)
            ).first()
        return _load_history(row.statistics) if row is not None else []

    def model_exists(self, project_slug: str, name: str):
        session = self.SessionMaker()
        models = (
            session.query(Models)
            .filter(Models.name == name, Models.project_slug == project_slug)
            .all()
        )
        session.close()
        return len(models) > 0

    def delete_model(self, project_slug: str, name: str):
        session = self.SessionMaker()
        # test if the name does not exist
        models = (
            session.query(Models)
            .filter(Models.name == name, Models.project_slug == project_slug)
            .all()
        )
        if len(models) == 0:
            print("Model does not exist")
            return False
        # delete the model
        session.query(Models).filter(
            Models.name == name, Models.project_slug == project_slug
        ).delete()
        session.commit()
        session.close()
        return True

    def get_model(self, project_slug: str, name: str):
        session = self.SessionMaker()
        model = (
            session.query(Models)
            .filter(Models.name == name, Models.project_slug == project_slug)
            .first()
        )
        session.close()
        return model

    def get_model_db_parameters(self, project_slug: str, name: str) -> dict[str, Any] | None:
        """
        Get the parameters dict stored in the database for a model.

        Distinct from the on-disk parameters.json (training hyperparameters):
        this dict tracks runtime flags such as predicted / predicted_all /
        predicted_external / tested / compressed / exclude_labels.
        """
        with self.SessionMaker() as session:
            row = session.execute(
                select(Models.parameters).filter_by(project_slug=project_slug, name=name)
            ).first()
        if row is None:
            return None
        return dict(row.parameters or {})

    def rename_model(self, project_slug: str, old_name: str, new_name: str):
        session = self.SessionMaker()

        # test if the name does not exist
        models = (
            session.query(Models)
            .filter(Models.name == new_name, Models.project_slug == project_slug)
            .all()
        )
        if len(models) > 0:
            raise Exception("Model already exists")
        # get and rename
        model = (
            session.query(Models)
            .filter(Models.name == old_name, Models.project_slug == project_slug)
            .first()
        )
        if model is None:
            raise DBException("Model not found")

        model.name = new_name
        model_path = Path(model.path)
        model.path = str(model_path.parent / model_path.name.replace(old_name, new_name))
        session.commit()
        session.close()

    def set_model_params(self, project_slug: str, name: str, flag: str, value):
        session = self.SessionMaker()
        model = (
            session.query(Models)
            .filter(Models.name == name, Models.project_slug == project_slug)
            .first()
        )
        if model is None:
            session.close()
            raise DBException("Model not found")

        parameters = model.parameters.copy()
        parameters[flag] = value
        model.parameters = parameters
        session.commit()
        session.close()
