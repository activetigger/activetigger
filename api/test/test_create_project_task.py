import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from PIL import Image
from task_manager.tasks.create_project_task import CreateProjectTask, CreateProjectTaskInputs

from activetigger.datamodels import ProjectBaseModel
from activetigger.functions_image import image_id_from_filename

# stands for the bound celery task: only update_progress is used
FAKE_TASK: Any = SimpleNamespace(update_progress=lambda pct: None)


def _inputs(tmp_path: Path, image: bool, **params) -> CreateProjectTaskInputs:
    defaults: dict[str, Any] = dict(
        project_name="p", cols_text=[], col_id="", n_train=0, n_test=0, dir=tmp_path, language="en"
    )
    return CreateProjectTaskInputs(
        image_project=image,
        project_slug="p",
        user="u",
        params=ProjectBaseModel(kind="image" if image else "text", **{**defaults, **params}),
        data_all="data_all.parquet",
        train_file="train.parquet",
        valid_file="valid.parquet",
        test_file="test.parquet",
        features_file="features.parquet",
        random_seed=42,
    )


def _zip(tmp_path: Path, names: list[str]) -> None:
    """archive of small valid images, plus one corrupt file if named corrupt.jpg"""
    src = tmp_path.joinpath("src.png")
    Image.new("RGB", (8, 8), "red").save(src)
    with zipfile.ZipFile(tmp_path.joinpath("images.zip"), "w") as zf:
        for name in names:
            if Path(name).stem == "corrupt":
                zf.writestr(name, b"not an image")
            else:
                zf.write(src, name)
    src.unlink()


def _create_image(tmp_path: Path, **params):
    props = _inputs(tmp_path, True, filename="images.zip", **params)
    result = CreateProjectTask.create_image_project(self=FAKE_TASK, props=props)
    return result, pd.read_parquet(tmp_path.joinpath("train.parquet"))


def test_image_id_from_filename():
    known = {"a", "b.v2"}
    assert image_id_from_filename("a.jpg", known) == "a"
    assert image_id_from_filename("folder/a.PNG", known) == "a"
    assert image_id_from_filename("folder\\a.png", known) == "a"
    assert image_id_from_filename("b.v2", known) == "b.v2"
    assert image_id_from_filename("b.v2.jpg", known) == "b.v2"


def test_image_project_without_metadata(tmp_path: Path):
    _zip(tmp_path, [f"img{i}.png" for i in range(10)] + ["corrupt.jpg"])
    result, train = _create_image(tmp_path, n_test=2, n_valid=3)
    project = result["project"]
    assert project["n_total"] == 10
    assert (project["n_train"], project["test"], project["valid"]) == (5, True, True)
    assert list(train.columns) == ["id_external", "text"]
    test = pd.read_parquet(tmp_path.joinpath("test.parquet"))
    assert len(test) == 2 and all("eval_test" in p for p in test["text"])
    assert not set(test.index) & set(train.index)
    assert result["import_trainset_path"] is None
    assert project["n_images_without_metadata"] is None
    assert not tmp_path.joinpath("images.zip").exists()


def test_image_project_metadata_context_labels_split(tmp_path: Path):
    _zip(tmp_path, [f"img{i}.png" for i in range(6)])
    # ids with extension, with path, without extension; img5 has no row; one row without image
    pd.DataFrame(
        {
            "file": ["img0.png", "dir/img1.png", "img2", "img3.png", "img4.png", "ghost.png"],
            "source": ["a", "b", "a", "b", "a", "b"],
            "tag": ["cat", "dog", None, "cat", "dog", "cat"],
            "set": ["train", "train", "train", "test", "valid", "train"],
        }
    ).to_csv(tmp_path.joinpath("meta.csv"), index=False)
    result, train = _create_image(
        tmp_path,
        metadata_filename="meta.csv",
        col_id="file",
        cols_context=["source"],
        cols_label=["tag"],
        col_split="set",
    )
    project = result["project"]
    assert (project["n_train"], project["n_test"], project["n_valid"]) == (3, 1, 1)
    assert project["cols_context"] == ["dataset_source"]
    # img5 has no row, ghost.png has no image
    assert project["n_images_without_metadata"] == 1
    assert project["n_metadata_rows_without_image"] == 1
    assert sorted(train["id_external"]) == ["img0", "img1", "img2"]
    assert train.loc["img1", "dataset_source"] == "b"
    labels = pd.read_parquet(result["import_trainset_path"])
    assert labels["dataset_tag"].to_dict() == {"img0": "cat", "img1": "dog"}
    assert pd.read_parquet(result["import_testset_path"])["dataset_tag"].to_dict() == {
        "img3": "cat"
    }
    assert not tmp_path.joinpath("meta.csv").exists()


def test_image_project_metadata_optional_rows(tmp_path: Path):
    """images without a metadata row are kept, with an empty context"""
    _zip(tmp_path, ["a.png", "b.png", "c.png"])
    pd.DataFrame({"file": ["a.png"], "source": ["x"]}).to_csv(
        tmp_path.joinpath("meta.csv"), index=False
    )
    _, train = _create_image(tmp_path, metadata_filename="meta.csv", cols_context=["source"])
    assert len(train) == 3
    assert train["dataset_source"].notna().sum() == 1


def test_image_project_metadata_no_match(tmp_path: Path):
    _zip(tmp_path, ["a.png"])
    pd.DataFrame({"file": ["zzz.png"]}).to_csv(tmp_path.joinpath("meta.csv"), index=False)
    with pytest.raises(Exception, match="matches an image file name"):
        _create_image(tmp_path, metadata_filename="meta.csv")


def test_image_project_duplicated_file_names(tmp_path: Path):
    _zip(tmp_path, ["cats/1.png", "dogs/1.png"])
    with pytest.raises(Exception, match="must be unique"):
        _create_image(tmp_path)


def test_text_project_split_and_labels(tmp_path: Path):
    pd.DataFrame(
        {
            "doc": [f"d{i}" for i in range(20)],
            "content": ["text"] * 20,
            "tag": ["x", "y"] * 10,
            "source": ["a"] * 20,
        }
    ).to_csv(tmp_path.joinpath("data.csv"), index=False)
    props = _inputs(
        tmp_path,
        False,
        filename="data.csv",
        col_id="doc",
        cols_text=["content"],
        cols_label=["tag"],
        cols_context=["source"],
        n_train=10,
        n_test=4,
        n_valid=3,
    )
    result = CreateProjectTask.create_project(self=FAKE_TASK, props=props)
    train = pd.read_parquet(tmp_path.joinpath("train.parquet"))
    test = pd.read_parquet(tmp_path.joinpath("test.parquet"))
    valid = pd.read_parquet(tmp_path.joinpath("valid.parquet"))
    assert (len(train), len(test), len(valid)) == (10, 4, 3)
    assert len(set(train.index) | set(test.index) | set(valid.index)) == 17
    assert list(train.columns) == ["id_external", "text", "dataset_source"]
    assert result["import_trainset_path"] and result["import_validset_path"]
    assert len(pd.read_parquet(result["import_trainset_path"])) == 10
    assert len(pd.read_parquet(result["import_validset_path"])) == 3


def _create_text(tmp_path: Path, **params):
    n = 40
    pd.DataFrame(
        {
            "doc": [f"d{i}" for i in range(n)],
            "content": ["text"] * n,
            "tag": ["x" if i < 6 else None for i in range(n)],
            "grp": ["g1", "g2"] * (n // 2),
            "set": (["train"] * 5 + ["valid"] * 3 + ["test"] * 2 + ["other"] * 10) * 2,
        }
    ).to_csv(tmp_path.joinpath("data.csv"), index=False)
    props = _inputs(
        tmp_path, False, filename="data.csv", col_id="doc", cols_text=["content"], **params
    )
    result = CreateProjectTask.create_project(self=FAKE_TASK, props=props)
    return result, pd.read_parquet(tmp_path.joinpath("train.parquet"))


def test_text_project_deterministic_order(tmp_path: Path):
    """without random selection nor eval set, the first rows of the file are kept in order"""
    _, train = _create_text(tmp_path, n_train=7)
    assert list(train["id_external"]) == [f"d{i}" for i in range(7)]


def test_text_project_col_split(tmp_path: Path):
    result, train = _create_text(tmp_path, col_split="set", cols_label=["tag"])
    project = result["project"]
    assert (project["n_train"], project["n_valid"], project["n_test"]) == (10, 6, 4)
    assert (project["valid"], project["test"]) == (True, True)
    assert len(train) == 10
    # d0-d4 are train and labelled, d5 is labelled but in the valid set
    assert len(pd.read_parquet(result["import_trainset_path"])) == 5
    assert list(pd.read_parquet(result["import_validset_path"]).index) == ["d5"]


def test_text_project_col_split_without_train(tmp_path: Path):
    with pytest.raises(Exception, match="No rows with value 'train'"):
        _create_text(tmp_path, col_split="grp")
    assert not tmp_path.exists()


def test_text_project_force_label(tmp_path: Path):
    """the 6 labelled rows are all in the train set, completed at random"""
    _, train = _create_text(
        tmp_path, cols_label=["tag"], force_label=True, n_train=15, random_selection=True
    )
    assert len(train) == 15
    assert {f"d{i}" for i in range(6)} <= set(train["id_external"])


def test_text_project_stratify(tmp_path: Path):
    _create_text(
        tmp_path,
        cols_stratify=["grp"],
        stratify_train=True,
        stratify_eval=True,
        n_train=10,
        n_test=6,
        random_selection=True,
    )
    all_data = pd.read_parquet(tmp_path.joinpath("data_all.parquet"))
    for file, size in [("train.parquet", 5), ("test.parquet", 3)]:
        index = pd.read_parquet(tmp_path.joinpath(file)).index
        assert all_data.loc[index, "dataset_grp"].value_counts().to_dict() == {
            "g1": size,
            "g2": size,
        }
