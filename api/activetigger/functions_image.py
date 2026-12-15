"""
Shared image-processing helpers used by image-project tasks.

Centralises corrupt-image pre-flight and thumbnail generation so the
project-creation and add-evalset paths apply the same cleaning rules.
"""

import shutil
import uuid
import zipfile
from pathlib import Path, PureWindowsPath
from typing import Callable, Iterable

from PIL import Image, ImageOps, UnidentifiedImageError

# Match the global cap set in tasks/train_image.py so verify() rejects bombs
# the same way regardless of which entry point sees the image first.
Image.MAX_IMAGE_PIXELS = 64_000_000

MAX_ZIP_BYTES = 8 * 1024 * 1024 * 1024
MAX_IMAGE_BYTES = 100 * 1024 * 1024
ALLOWED_EXT = {".png", ".jpg", ".jpeg"}


def image_id_from_filename(value: object, known: set[str]) -> str:
    """
    Image id for a table value: known id as is, otherwise the filename stem
    """
    value = str(value).strip()
    if value in known:
        return value
    name = PureWindowsPath(value).name
    if name in known:
        return name
    return PureWindowsPath(value).stem


def is_readable_image(path: str | Path) -> bool:
    """
    True iff PIL can open the file and verify() succeeds.

    Catches the same exception set as the original inline check in
    TrainImage.__check_data so behaviour is unchanged for callers.
    """
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (
        FileNotFoundError,
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ):
        return False


def filter_readable_images(
    paths: Iterable[str | Path],
    stop_check: Callable[[], None] | None = None,
) -> list[bool]:
    """
    Return a list of readability flags aligned with `paths`.

    `stop_check` is called every 100 items so the caller can raise on a
    user-requested cancellation without checking inside is_readable_image.
    """
    flags: list[bool] = []
    for i, p in enumerate(paths):
        if stop_check is not None and i % 100 == 0:
            stop_check()
        flags.append(is_readable_image(p))
    return flags


def generate_thumbnail(src: Path, dest: Path, max_size: int = 256) -> bool:
    """
    Write a `max_size`-px JPEG thumbnail of `src` to `dest`.

    Returns True on success, False if Pillow could not process the file.
    EXIF rotation is honored and non-RGB/L modes are converted to RGB to
    avoid JPEG encode errors on palette / RGBA inputs.
    """
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            im.save(dest, "JPEG", quality=80, optimize=True)
        return True
    except Exception as ex:
        print(f"thumbnail generation failed for {src}: {ex}")
        return False


def extract_images_zip(
    zip_path: Path,
    target_dir: Path,
    stop_check: Callable[[], None] | None = None,
) -> list[dict[str, str]]:
    """
    Extract the png/jpg of a zip flat into target_dir, return [{id, path}] (id = file name stem)
    """
    if not zip_path.exists() or zip_path.suffix.lower() != ".zip":
        raise Exception("A .zip archive of images is expected")
    if zip_path.stat().st_size > MAX_ZIP_BYTES:
        raise Exception(f"Zip file too large (max {MAX_ZIP_BYTES // (1024 * 1024)} MB)")
    target_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        image_infos = [
            i
            for i in zf.infolist()
            if not i.is_dir()
            and Path(i.filename).suffix.lower() in ALLOWED_EXT
            and not Path(i.filename).name.startswith("._")
            and "__MACOSX" not in Path(i.filename).parts
        ]
        if not image_infos:
            raise Exception("Zip does not contain any .png/.jpg image")
        for info in image_infos:
            if info.file_size > MAX_IMAGE_BYTES:
                raise Exception(
                    f"Image '{info.filename}' exceeds per-file cap of "
                    f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB"
                )
        for idx, info in enumerate(image_infos):
            if stop_check is not None and idx % 50 == 0:
                stop_check()
            # basename only: no path from the archive is ever written outside target_dir
            src_name = Path(info.filename).name
            target = target_dir.joinpath(src_name)
            if target.exists():
                target = target_dir.joinpath(f"{uuid.uuid4().hex[:6]}_{src_name}")
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            rows.append({"id": Path(src_name).stem, "path": str(target), "name": src_name})
    return rows
