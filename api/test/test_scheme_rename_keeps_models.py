from activetigger.orchestrator import get_orchestrator
from test.utils import create_project, create_scheme, delete_project


def test_scheme_rename_keeps_models(client, superuser_headers):
    """Renaming a scheme must move its models to the new name, not cascade-delete them"""
    slug = "rename-scheme-models"
    create_project(client, superuser_headers, slug)
    create_scheme(client, superuser_headers, slug, "s1")
    service = get_orchestrator().db_manager.language_models_service
    try:
        service.add_model(
            kind="bert",
            project=slug,
            name="m1",
            user="root",
            status="trained",
            scheme="s1",
            params={},
            path="unused",
        )
        r = client.post(
            "/api/schemes/rename",
            params={"project_slug": slug, "old_name": "s1", "new_name": "s2"},
            headers=superuser_headers,
        )
        assert r.status_code == 200, r.text
        models = service.available_models(slug, "bert")
        assert [(m.name, m.scheme) for m in models] == [("m1", "s2")]
    finally:
        delete_project(client, superuser_headers, slug)
