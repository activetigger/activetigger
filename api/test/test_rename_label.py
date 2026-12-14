import datetime

from sqlalchemy import select

from activetigger.db.models import Annotations
from activetigger.orchestrator import get_orchestrator
from test.utils import create_project, create_scheme, create_user, delete_project


def test_rename_label_pushes_new_annotations(client, superuser_headers):
    """A rename keeps existing rows and pushes new ones for users whose latest is the old label"""
    slug = "rename-label"
    create_project(client, superuser_headers, slug)
    create_scheme(client, superuser_headers, slug, "s1")
    create_user(client, superuser_headers, "renamer2")
    service = get_orchestrator().db_manager.projects_service
    t0 = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    # (element, user, label, minutes, comment)
    rows = [
        ("e1", "renamer2", "A", 0, "note"),  # agrees with the winner
        ("e1", "root", "A", 1, None),  # winner
        ("e2", "root", "A", 0, None),  # history only
        ("e2", "root", "B", 1, None),
        ("e3", "renamer2", "A", 0, None),  # latest of the user, not the current label
        ("e3", "root", "B", 1, None),
    ]
    try:
        r = client.post(
            "/api/schemes/label/add",
            params={"project_slug": slug, "scheme": "s1", "label": "A"},
            headers=superuser_headers,
        )
        assert r.status_code == 200, r.text
        with service.Session() as session:
            for element, user, label, minutes, comment in rows:
                session.add(
                    Annotations(
                        time=t0 + datetime.timedelta(minutes=minutes),
                        dataset="train",
                        user_name=user,
                        project_slug=slug,
                        element_id=element,
                        scheme_name="s1",
                        annotation=label,
                        comment=comment,
                        selection="test",
                    )
                )
            session.commit()

        users_service = get_orchestrator().db_manager.users_service
        counts = {u: users_service.count_annotations(u) for u in ("root", "renamer2")}

        r = client.post(
            "/api/schemes/label/rename",
            params={"project_slug": slug, "scheme": "s1", "former_label": "A", "new_label": "C"},
            headers=superuser_headers,
        )
        assert r.status_code == 200, r.text

        with service.Session() as session:
            all_rows = (
                session.execute(
                    select(Annotations).filter_by(project_slug=slug).order_by(Annotations.id)
                )
                .scalars()
                .all()
            )
        # existing rows untouched
        old = [(a.element_id, a.user_name, a.annotation, a.comment) for a in all_rows[: len(rows)]]
        assert old == [(e, u, lab, c) for e, u, lab, _, c in rows]
        # new rows: winner last, comment kept; e3 winner pushed again unchanged
        new = all_rows[len(rows) :]
        assert [(a.element_id, a.user_name, a.annotation, a.comment, a.selection) for a in new] == [
            ("e1", "renamer2", "C", "note", "rename"),
            ("e1", "root", "C", None, "rename"),
            ("e3", "renamer2", "C", None, "rename"),
            ("e3", "root", "B", None, "rename"),
        ]
        assert new[0].time < new[1].time
        assert new[2].time < new[3].time

        current = {r[0]: (r[2], r[3]) for r in service.get_scheme_elements(slug, "s1", ["train"])}
        assert current == {"e1": ("C", "root"), "e2": ("B", "root"), "e3": ("B", "root")}
        per_user = {
            (r[0], r[2]): r[1] for r in service.get_table_annotations_users(slug, "s1", "train")
        }
        assert per_user[("e1", "root")] == per_user[("e1", "renamer2")] == "C"
        assert (per_user[("e3", "renamer2")], per_user[("e3", "root")]) == ("C", "B")
        # rename rows do not take slots in the recent annotations
        recent = service.get_recent_annotations(slug, "all", "s1", 3)
        assert sorted(recent) == ["e1", "e2", "e3"]
        # nor in the activity figures of the users
        assert counts == {u: users_service.count_annotations(u) for u in counts}
        assert len(users_service.get_annotation_times("renamer2")) == counts["renamer2"]
        last = users_service.get_project_users_last_annotation(slug)
        last_time = last["renamer2"].time
        assert last_time is not None
        assert last_time == t0.replace(tzinfo=last_time.tzinfo)

        # renaming a label to itself pushes nothing and keeps the label
        r = client.post(
            "/api/schemes/label/rename",
            params={"project_slug": slug, "scheme": "s1", "former_label": "C", "new_label": "C"},
            headers=superuser_headers,
        )
        assert r.status_code == 200, r.text
        with service.Session() as session:
            n_rows = len(session.execute(select(Annotations.id).filter_by(project_slug=slug)).all())
        assert n_rows == len(all_rows)
        labels = {s["name"]: s["labels"] for s in service.available_schemes(slug)}
        assert "C" in labels["s1"]
    finally:
        delete_project(client, superuser_headers, slug)


def test_rename_label_inside_annotation():
    """Multilabel and span annotations are renamed within the annotation"""
    rename = get_orchestrator().db_manager.projects_service._rename_in_annotation
    assert rename("old|b", "multilabel", "old", "new") == "new|b"
    assert rename("old|b", "multilabel", "old", "b") == "b"
    assert rename("older|b", "multilabel", "old", "new") is None
    spans = '[{"start":0,"end":3,"tag":"old"},{"start":5,"end":8,"tag":"b"}]'
    assert rename(spans, "span", "old", "new") == spans.replace('"old"', '"new"')
    assert rename(spans, "span", "tag", "new") is None
    # labels escaped in the stored json (quote, ascii-escaped accent)
    assert rename('[{"tag":"l\\"x"}]', "span", 'l"x', "new") == '[{"tag":"new"}]'
    assert rename('[{"tag":"\\u00e9co"}]', "span", "éco", "new") == '[{"tag":"new"}]'
    assert rename("old", "multiclass", "old", "new") == "new"
    assert rename("old|b", "multiclass", "old", "new") is None
    assert rename(None, "multilabel", "old", "new") is None
