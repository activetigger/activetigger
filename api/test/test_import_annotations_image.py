from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from activetigger.datamodels import AnnotationsDataModel
from activetigger.schemes import Schemes


def _schemes() -> Schemes:
    """Schemes with stubbed storage: ids are filename stems, as in image projects"""
    schemes = Schemes.__new__(Schemes)
    schemes.project_slug = "p"
    schemes.data = SimpleNamespace(
        index=pd.DataFrame(
            {
                "dataset": ["train", "train", "train", "valid"],
                "id_external": ["cat_01", "dog.v2", "bird", "fish"],
            },
            index=["cat_01", "dog-v2", "bird", "fish"],
        )
    )
    schemes.db_manager = MagicMock()
    schemes.cache = SimpleNamespace(content={})
    schemes.available = lambda: {"s": SimpleNamespace(labels=["a"])}  # type: ignore[method-assign]
    schemes.add_label = MagicMock()  # type: ignore[method-assign]
    return schemes


def _import(schemes: Schemes, tmp_path: Path, filename_ids: bool):
    path = tmp_path / "annotations.csv"
    path.write_text(
        "id,label\ncat_01.jpg,a\ndog.v2,a\nfolder/sub/bird.PNG,a\nC:\\imgs\\fish.png,a\nunknown.jpg,a\n"
    )
    data = AnnotationsDataModel(
        col_id="id", col_label="label", scheme="s", upload_id="u", train_only=False
    )
    return schemes.add_file_annotations(data, path, "user", filename_ids=filename_ids)


def test_image_ids_match_filenames_and_paths(tmp_path: Path):
    schemes = _schemes()
    result = _import(schemes, tmp_path, filename_ids=True)
    assert (result.train, result.valid, result.unmatched) == (3, 1, 1)
    calls = schemes.db_manager.projects_service.add_annotations.call_args_list
    imported = {e["element_id"] for c in calls for e in c.kwargs["elements"]}
    assert imported == {"cat_01", "dog-v2", "bird", "fish"}


def test_text_ids_are_matched_exactly(tmp_path: Path):
    result = _import(_schemes(), tmp_path, filename_ids=False)
    assert (result.train, result.valid, result.unmatched) == (1, 0, 4)
