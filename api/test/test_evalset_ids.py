from pathlib import Path

import pandas as pd
import pytest
from task_manager.tasks.add_evalset import add_evalset

from activetigger.datamodels import EvalSetDataModel


def _add(tmp_path: Path, rows: list[tuple[str, str]], col_id: str = "doc") -> pd.DataFrame:
    """add a test set to a project holding the external ids a1 and a2"""
    tmp_path.joinpath("data").mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["doc", "content"]).to_csv(
        tmp_path.joinpath("data", "eval.csv"), index=False
    )
    output_path = tmp_path.joinpath("test_tmp.parquet")
    add_evalset(
        "test",
        EvalSetDataModel(
            cols_text=["content"], col_id=col_id, n_eval=10, upload_id="x", filename="eval.csv"
        ),
        tmp_path,
        pd.Index(["0", "1"]),
        {"a1", "a2"},
        output_path,
    )
    return pd.read_parquet(output_path)


def test_evalset_new_ids(tmp_path: Path):
    df = _add(tmp_path, [("b1", "text"), ("b2", "text")])
    assert list(df["id_external"]) == ["b1", "b2"]


def test_evalset_external_id_already_in_project(tmp_path: Path):
    with pytest.raises(Exception, match="already exist in the project"):
        _add(tmp_path, [("a1", "text"), ("b2", "text")])


def test_evalset_duplicated_external_id(tmp_path: Path):
    with pytest.raises(Exception, match="duplicated"):
        _add(tmp_path, [("b1", "text"), ("b1", "text")])


def test_evalset_row_number_ids_stay_unique(tmp_path: Path):
    """row numbers overlap the project ids: the external id follows the new internal one"""
    df = _add(tmp_path, [("a1", "text"), ("a2", "text")], col_id="row_number")
    assert list(df["id_external"]) == list(df.index)
    assert not set(df["id_external"]) & {"0", "1", "a1", "a2"}


def test_evalset_image_labels_for_several_schemes(tmp_path: Path):
    """label columns named after a scheme are imported next to the current scheme one"""
    import zipfile

    from PIL import Image
    from task_manager.tasks.add_evalset import add_evalset_image

    from activetigger.datamodels import EvalSetImageModel

    data_dir = tmp_path.joinpath("data")
    data_dir.mkdir()
    src = tmp_path.joinpath("src.png")
    Image.new("RGB", (8, 8), "red").save(src)
    with zipfile.ZipFile(data_dir.joinpath("eval.zip"), "w") as zf:
        for name in ["e1.png", "e2.png", "e3.png"]:
            zf.write(src, name)
    pd.DataFrame(
        {
            "file": ["e1.png", "e2", "ghost.png"],
            "tag": ["cat", "dog", "cat"],
            "animal": ["yes", None, "no"],
        }
    ).to_csv(data_dir.joinpath("labels.csv"), index=False)

    def add(schemes: dict[str, list[str]]):
        return add_evalset_image(
            "test",
            EvalSetImageModel(
                upload_id="x",
                filename="eval.zip",
                labels_filename="labels.csv",
                col_id="file",
                col_label="tag",
                scheme="main",
                cols_label=["animal"],
            ),
            tmp_path,
            pd.Index(["0", "1"]),
            {"a1", "a2"},
            tmp_path.joinpath("test_tmp.parquet"),
            update_progress=lambda progress, label=None: None,
            scheme=["cat", "dog"],
            schemes=schemes,
        )

    with pytest.raises(Exception, match="Label yes not in the scheme animal"):
        add({"animal": ["no"]})

    # the failed attempt consumed nothing: same inputs, valid scheme
    n_rows, schemes_elements = add({"animal": ["yes", "no"]})
    assert n_rows == 3
    imported = {
        name: {e["element_id"]: e["annotation"] for e in elements}
        for name, elements in schemes_elements
    }
    assert imported == {
        "main": {"imported-e1": "cat", "imported-e2": "dog"},
        "animal": {"imported-e1": "yes"},
    }
