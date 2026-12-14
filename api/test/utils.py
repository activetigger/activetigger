import time
from collections.abc import Callable
from pathlib import Path

from fastapi.testclient import TestClient

from activetigger.datamodels import (
    AnnotationModel,
    NewUserModel,
    NextInModel,
    ProjectBaseModel,
    SchemeModel,
)

TIMEOUT = 60

# small chunk size so multi-chunk assembly is exercised even with small fixtures
UPLOAD_CHUNK_SIZE = 64 * 1024


def upload_staged(
    client: TestClient,
    headers: dict[str, str],
    content: bytes,
    filename: str,
    chunk_size: int = UPLOAD_CHUNK_SIZE,
) -> str:
    """
    Send `content` through the chunked-upload protocol (start/chunk/finish)
    and return the upload_id, ready to be consumed by an endpoint.
    This is the canonical way for tests to upload any file.
    """
    total_chunks = max(1, -(-len(content) // chunk_size))
    r = client.post(
        "/api/upload/start",
        headers=headers,
        json={"filename": filename, "total_size": len(content), "total_chunks": total_chunks},
    )
    assert r.status_code == 200, r.text
    upload_id = r.json()["upload_id"]
    for index in range(total_chunks):
        part = content[index * chunk_size : (index + 1) * chunk_size]
        r = client.post(
            f"/api/upload/chunk?upload_id={upload_id}&index={index}",
            headers=headers,
            files={"file": ("blob", part, "application/octet-stream")},
        )
        assert r.status_code == 200, r.text
    r = client.post(f"/api/upload/finish?upload_id={upload_id}", headers=headers)
    assert r.status_code == 200, r.text
    return upload_id


def create_user(
    client: TestClient, superuser_header: dict[str, str], username: str
) -> dict[str, str]:
    """
    Helper function to create a user and return the headers for that user.
    """
    data = NewUserModel(
        username=username,
        password="l3tm31n!",
        contact=f"{username}@yopmail.com",
        status="active",
    )
    client.post("/api/users/create", json=data.model_dump(), headers=superuser_header)

    login_data = {
        "username": username,
        "password": "l3tm31n!",
    }
    lr = client.post("/api/token", data=login_data)
    tokens = lr.json()
    a_token = tokens["access_token"]
    headers = {"Authorization": f"Bearer {a_token}"}
    return headers


def create_project(
    client: TestClient,
    superuser_header: dict[str, str],
    project_name: str,
    cols_context: list[str] = [],
    n_test: int = 0,
    n_valid: int = 0,
) -> dict[str, str]:
    """
    Helper function to create a project and return the headers for that project.
    """

    # Upload file (chunked-upload protocol), then create the project
    # referencing the staged upload
    file_path = Path(__file__).resolve().parent / "assets" / "gwsd_train_test.csv"
    upload_id = upload_staged(client, superuser_header, file_path.read_bytes(), file_path.name)

    data = ProjectBaseModel(
        project_name=project_name,
        upload_id=upload_id,
        col_id="row_number",
        cols_text=["sentence", "label"],
        cols_context=cols_context,
        cols_label=[],
        n_train=100,
        n_test=n_test,
        n_valid=n_valid,
        language="en",
        clear_test=False,
        random_selection=True,
        force_label=False,
        seed=1290,
        stratify_train=False,
        stratify_eval=False,
        from_project=None,
        from_toy_dataset=False,
    )

    r = client.post("/api/projects/new", json=data.model_dump(), headers=superuser_header)
    assert r.status_code == 200, r.text
    project_slug = r.json()

    # Waiting for the project creation to be finished
    start = time.time()
    while True:
        response_status = client.get(
            f"/api/projects/status?project_name={project_slug}",
            headers=superuser_header,
        )
        assert response_status.status_code == 200, response_status.text

        status = response_status.json()
        if status == "existing":
            break
        elif status == "not existing":
            raise RuntimeError("Project not found")
        elif status == "creating":
            time.sleep(1)
        else:
            raise RuntimeError(status)

        if time.time() - start > TIMEOUT:
            raise TimeoutError("Project creation timeout")

    # Get the project by its slug
    response_project = client.get(f"/api/projects/{project_slug}", headers=superuser_header)

    return response_project.json()["params"]


def delete_project(client: TestClient, superuser_header: dict[str, str], project_slug: str) -> None:
    """
    Helper function to delete a project.
    """
    response = client.post(
        f"/api/projects/delete?project_slug={project_slug}",
        headers=superuser_header,
    )
    assert response.status_code == 200, response.text


def create_scheme(
    client: TestClient,
    superuser_header: dict[str, str],
    project_slug: str,
    scheme_name: str,
    kind: str = "multiclass",
    labels: list[str] | None = None,
) -> None:
    """
    Helper function to create a scheme on a project.
    """
    data = SchemeModel(
        project_slug=project_slug,
        name=scheme_name,
        kind=kind,
        labels=labels or [],
    )
    r = client.post(
        f"/api/schemes/add?project_slug={project_slug}",
        json=data.model_dump(),
        headers=superuser_header,
    )
    assert r.status_code == 200, r.text


def add_label(
    client: TestClient,
    superuser_header: dict[str, str],
    project_slug: str,
    scheme: str,
    label: str,
) -> None:
    """
    Helper function to add a label to a scheme.
    """
    r = client.post(
        f"/api/schemes/label/add?project_slug={project_slug}&scheme={scheme}&label={label}",
        headers=superuser_header,
    )
    assert r.status_code == 200, r.text


def get_next_element_id(
    client: TestClient,
    superuser_header: dict[str, str],
    project_slug: str,
    scheme: str,
    history: list[str],
) -> str:
    """
    Helper function to fetch the next untagged element id for a scheme.
    """
    data = NextInModel(scheme=scheme, history=history)
    r = client.post(
        f"/api/elements/next?project_slug={project_slug}",
        json=data.model_dump(mode="json"),
        headers=superuser_header,
    )
    assert r.status_code == 200, r.text
    return r.json()["element_id"]


def get_project_state(
    client: TestClient,
    superuser_header: dict[str, str],
    project_slug: str,
    expect: Callable[[dict], bool] | None = None,
    timeout: float = 5.0,
    interval: float = 0.5,
) -> dict:
    """
    Helper function to fetch project state, optionally polling until ``expect``
    is satisfied. ``project.state()`` is cached server-side for ~2s, so callers
    that want to observe a recent scheme/label change need to poll.
    """
    start = time.time()
    while True:
        r = client.get(f"/api/projects/{project_slug}", headers=superuser_header)
        assert r.status_code == 200, r.text
        state = r.json()
        if expect is None or expect(state):
            return state
        if time.time() - start > timeout:
            return state
        time.sleep(interval)


def annotate_element(
    client: TestClient,
    superuser_header: dict[str, str],
    project_slug: str,
    scheme: str,
    element_id: str,
    label: str,
    dataset: str = "train",
) -> None:
    """
    Helper function to push a single annotation.
    """
    data = AnnotationModel(
        project_slug=project_slug,
        dataset=dataset,
        scheme=scheme,
        element_id=element_id,
        label=label,
    )
    r = client.post(
        f"/api/annotation/add?project_slug={project_slug}",
        json=data.model_dump(mode="json"),
        headers=superuser_header,
    )
    assert r.status_code == 200, r.text
