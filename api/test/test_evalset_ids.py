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
