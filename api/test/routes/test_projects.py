import time
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from task_manager.task_input import TaskInputs

from activetigger import task_registry
from activetigger.datamodels import ProjectBaseModel, TaskComputing
from activetigger.orchestrator import get_orchestrator
from test.utils import create_project, delete_project, upload_staged


def test_projects_creation(client: TestClient, superuser_headers: dict[str, str]) -> None:
    """
    Testing the projects endpoint for the superuser.
    """

    project_name = f"Test-{int(time.time())}"
    project = create_project(client, superuser_headers, project_name)

    assert project
    assert project["project_name"] == project_name


def test_projects_delete(client: TestClient, superuser_headers: dict[str, str]) -> None:
    """
    Testing deleting a project.
    """

    project_name = f"Test-delete-{int(time.time())}"
    project = create_project(client, superuser_headers, project_name)
    project_slug = project["project_slug"]

    # Delete the project
    delete_project(client, superuser_headers, project_slug)

    # Verify the project no longer exists
    response = client.get(
        f"/api/projects/status?project_name={project_slug}",
        headers=superuser_headers,
    )
    assert response.status_code == 200
    assert response.json() == "not existing"


def test_failed_creation_reports_its_error(
    client: TestClient, superuser_headers: dict[str, str]
) -> None:
    """A creation failing in the worker gives its reason once, then the project does not exist"""
    content = ("doc,content\n" + "\n".join(f"same,text {i}" for i in range(20)) + "\n").encode()
    upload_id = upload_staged(client, superuser_headers, content, "duplicates.csv")
    project_slug = f"test-failed-creation-{int(time.time())}"
    data = ProjectBaseModel(
        project_name=project_slug,
        upload_id=upload_id,
        col_id="doc",
        cols_text=["content"],
        n_train=10,
        n_test=0,
        n_valid=0,
        language="en",
    )
    # eager tasks raise inside the request, a real worker fails after it returned
    client.post("/api/projects/new", json=data.model_dump(), headers=superuser_headers)
    url = f"/api/projects/status?project_name={project_slug}"

    start = time.time()
    while (status := client.get(url, headers=superuser_headers).json()) == "creating":
        assert time.time() - start < 60, "Project creation timeout"
        time.sleep(1)

    assert status.startswith("error:"), status
    assert "duplicate values" in status
    assert client.get(url, headers=superuser_headers).json() == "not existing"


def test_delete_project_with_a_running_task(
    client: TestClient, superuser_headers: dict[str, str], monkeypatch
) -> None:
    """A task still running on the project is killed, the deletion does not wait for it"""
    project = create_project(client, superuser_headers, f"Test-delete-running-{int(time.time())}")
    project_slug = project["project_slug"]

    # a compute_sbert task of this project that a worker reports as running
    registry = get_orchestrator().task_registry
    registry.monitoring.register_process(
        process_name="running-task",
        project_slug=project_slug,
        kind="compute_sbert",
        parameters={},
        user_name="root",
    )
    registry._computing_tasks["running-task"] = TaskComputing(
        id="running-task",
        callback_id="callback",
        kind="compute_sbert",
        user="root",
        project_slug=project_slug,
        inputs=TaskInputs(project_slug=project_slug, user="root"),
    )
    monkeypatch.setattr(task_registry, "celery_task_state", lambda task_id: "PROGRESS")
    monkeypatch.setattr(task_registry, "AbortableAsyncResult", MagicMock())
    revoke = MagicMock()
    monkeypatch.setattr(task_registry.celery_app.control, "revoke", revoke)

    delete_project(client, superuser_headers, project_slug)

    revoke.assert_called_once_with("running-task", terminate=True, signal="SIGKILL")
    assert registry.get_computing_task("running-task") is None
    status = client.get(
        f"/api/projects/status?project_name={project_slug}", headers=superuser_headers
    ).json()
    assert status == "not existing"


@pytest.mark.parametrize("kind", ["create_project", "duplicate_project"])
def test_slug_of_a_project_being_created_is_not_reused(client: TestClient, kind) -> None:
    """A second creation on the same slug would clean the first one when it fails"""
    orchestrator = get_orchestrator()
    project_slug = f"test-in-creation-{int(time.time())}"
    assert orchestrator._free_slug(project_slug) == project_slug

    registry = orchestrator.task_registry
    registry._computing_tasks["creating"] = TaskComputing(
        id="creating",
        callback_id="callback",
        kind=kind,
        user="root",
        project_slug=project_slug,
        inputs=TaskInputs(project_slug=project_slug, user="root"),
    )
    try:
        assert orchestrator._free_slug(project_slug) == f"{project_slug}-2"
    finally:
        del registry._computing_tasks["creating"]


def test_renamed_project_frees_its_name_not_its_slug(
    client: TestClient, superuser_headers: dict[str, str]
) -> None:
    """Issue #1159: the slug is persistent, a new project on the same name gets a number"""
    name = f"Test-rename-{int(time.time())}"
    first = create_project(client, superuser_headers, name)
    slug = first["project_slug"]

    # same name for the same user: refused
    available = client.get(
        f"/api/projects/name/available?project_name={name}", headers=superuser_headers
    )
    assert available.json() is False

    # another project of the user already has the new name: refused
    other = create_project(client, superuser_headers, f"{name}-other")
    r = client.post(
        f"/api/projects/update?project_slug={slug}",
        json={"project_name": f"{name}-other"},
        headers=superuser_headers,
    )
    assert r.status_code == 409, r.text

    r = client.post(
        f"/api/projects/update?project_slug={slug}",
        json={"project_name": f"{name}-renamed"},
        headers=superuser_headers,
    )
    assert r.status_code == 200, r.text

    # the name is free again, the slug is numbered
    second = create_project(client, superuser_headers, name)
    assert second["project_slug"] == f"{slug}-2"

    for p in (first, other, second):
        delete_project(client, superuser_headers, p["project_slug"])
