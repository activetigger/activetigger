import zipfile
from pathlib import Path

import pytest
from PIL import Image

from activetigger.functions_image import extract_images_zip, filter_readable_images


def _zip(tmp_path: Path, names: list[str]) -> Path:
    src = tmp_path.joinpath("src.png")
    Image.new("RGB", (8, 8), "red").save(src)
    path = tmp_path.joinpath("images.zip")
    with zipfile.ZipFile(path, "w") as zf:
        for name in names:
            if Path(name).stem == "corrupt":
                zf.writestr(name, b"not an image")
            else:
                zf.write(src, name)
    src.unlink()
    return path


def test_extract_images_zip(tmp_path: Path):
    path = _zip(
        tmp_path,
        ["a.png", "sub/b.jpg", "../../evil.png", "__MACOSX/._a.png", "notes.txt", "corrupt.jpg"],
    )
    out = tmp_path.joinpath("out")
    rows = extract_images_zip(path, out)
    assert [r["id"] for r in rows] == ["a", "b", "evil", "corrupt"]
    # flat extraction: nothing is written outside the target directory
    assert all(Path(r["path"]).parent == out for r in rows)
    assert not tmp_path.parent.joinpath("evil.png").exists()
    assert filter_readable_images([r["path"] for r in rows]) == [True, True, True, False]


def test_extract_images_zip_duplicate_names(tmp_path: Path):
    path = _zip(tmp_path, ["x/a.png", "y/a.png"])
    rows = extract_images_zip(path, tmp_path.joinpath("out"))
    assert [r["name"] for r in rows] == ["a.png", "a.png"]
    assert len({r["path"] for r in rows}) == 2


def test_extract_images_zip_no_image(tmp_path: Path):
    path = _zip(tmp_path, [])
    with pytest.raises(Exception, match="does not contain any"):
        extract_images_zip(path, tmp_path.joinpath("out"))
