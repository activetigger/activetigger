import datetime

from activetigger.db.models import Annotations
from activetigger.orchestrator import get_orchestrator
from test.utils import create_project, create_scheme, delete_project


def test_scheme_elements_one_row_per_element(client, superuser_headers):
    """A duplicated project (same scheme, ids, times) or equal times must not double the rows"""
    slugs = ["uniq-a", "uniq-b"]
    for slug in slugs:
        create_project(client, superuser_headers, slug)
        create_scheme(client, superuser_headers, slug, "s1")
    service = get_orchestrator().db_manager.projects_service
    time = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    try:
        with service.Session() as session:
            for slug in slugs:
                for label in ["first", "last"]:
                    session.add(
                        Annotations(
                            time=time,
                            dataset="train",
                            user_name="root",
                            project_slug=slug,
                            element_id="e1",
                            scheme_name="s1",
                            annotation=label,
                        )
                    )
            session.commit()
        rows = service.get_scheme_elements("uniq-a", "s1", ["train"])
        assert [(r[0], r[2]) for r in rows] == [("e1", "last")]
    finally:
        for slug in slugs:
            delete_project(client, superuser_headers, slug)


def test_table_annotations_users_scoped(client, superuser_headers):
    """A duplicated project or scheme (same ids, users, times) must not leak rows"""
    slugs = ["uniq-c", "uniq-d"]
    for slug in slugs:
        create_project(client, superuser_headers, slug)
        for scheme in ["s1", "s1_copy"]:
            create_scheme(client, superuser_headers, slug, scheme)
    service = get_orchestrator().db_manager.projects_service
    time = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    try:
        with service.Session() as session:
            for slug in slugs:
                for scheme in ["s1", "s1_copy"]:
                    session.add(
                        Annotations(
                            time=time,
                            dataset="train",
                            user_name="root",
                            project_slug=slug,
                            element_id="e1",
                            scheme_name=scheme,
                            annotation=f"{slug}-{scheme}",
                        )
                    )
            session.commit()
        rows = service.get_table_annotations_users("uniq-c", "s1", "train")
        assert [(r[0], r[1]) for r in rows] == [("e1", "uniq-c-s1")]
    finally:
        for slug in slugs:
            delete_project(client, superuser_headers, slug)
