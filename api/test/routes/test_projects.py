import time

from fastapi.testclient import TestClient

from activetigger.datamodels import ProjectBaseModel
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
