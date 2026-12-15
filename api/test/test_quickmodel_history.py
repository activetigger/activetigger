import json

from activetigger.orchestrator import get_orchestrator
from activetigger.quickmodels import QuickModels
from test.utils import create_project, create_scheme, delete_project


def _write_metrics(path, n_tags: int, f1: float) -> None:
    path.mkdir(exist_ok=True)
    scores = {"f1_macro": f1, "accuracy": f1, "f1_label": {"a": f1}, "table": {}}
    with open(path / "metrics_training.json", "w") as f:
        json.dump({"train": scores, "trainvalid": scores, "cv10": None, "n_tags": n_tags}, f)


def test_quickmodel_history_kept_across_retrain(client, superuser_headers, tmp_path):
    """Each (re)training appends its scores and number of tags to the model history"""
    slug = "quickmodel-history"
    create_project(client, superuser_headers, slug)
    create_scheme(client, superuser_headers, slug, "s1")
    service = get_orchestrator().db_manager.language_models_service
    model_path = tmp_path / "m1"
    try:
        for retrain, n_tags, f1 in [(False, 10, 0.5), (True, 20, 0.7)]:
            _write_metrics(model_path, n_tags, f1)
            service.add_model(
                kind="quickmodel",
                project=slug,
                name="m1",
                user="root",
                status="trained",
                scheme="s1",
                params={},
                path=str(model_path),
                retrain=retrain,
                history_point=QuickModels._history_point(model_path),
            )
        history = service.get_model_history(slug, "m1")
        assert [p["n_tags"] for p in history] == [10, 20]
        assert [p["test"] for p in history] == [
            {"f1_macro": 0.5, "accuracy": 0.5},
            {"f1_macro": 0.7, "accuracy": 0.7},
        ]
        assert history[0]["cv10"] is None
    finally:
        delete_project(client, superuser_headers, slug)


def test_quickmodel_history_point_without_metrics(tmp_path):
    """No metrics file means no history point, not an error"""
    assert QuickModels._history_point(tmp_path / "missing") is None
