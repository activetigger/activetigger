import shutil
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pandas as pd  # type: ignore[import]
from activetigger.config import config
from activetigger.datamodels import EvalSetDataModel, EvalSetImageModel
from activetigger.functions import concat_text_columns, slugify
from activetigger.functions_image import (
    ALLOWED_EXT,
    MAX_IMAGE_BYTES,
    MAX_ZIP_BYTES,
    filter_readable_images,
    generate_thumbnail,
    image_id_from_filename,
)
from celery.exceptions import TaskRevokedError

from task_manager.active_tigger_task import UpdateProgressMethod

# (n_rows, [(scheme_name, [{element_id, annotation, comment}, ...]), ...])
EvalSetResult = tuple[int, list[tuple[str, list]]]


def _eval_file(dataset: str) -> str:
    return config.test_file if dataset == "test" else config.valid_file


def _stop_opportunity(
    is_aborted: Callable[[], bool] | None,
    output_path: Path,
    images_dir: Path | None = None,
) -> None:
    # on stop, drop what was already written for this eval set
    if is_aborted is not None and is_aborted():
        if images_dir is not None and images_dir.exists():
            shutil.rmtree(images_dir, ignore_errors=True)
        output_path.unlink(missing_ok=True)
        raise TaskRevokedError()


def _read_evalset_file(
    evalset: EvalSetDataModel, path_project: Path, dtype_map: dict[str, type]
) -> pd.DataFrame:
    """
    Read the eval set from the file referenced by evalset.filename
    (uploaded beforehand into the project data folder).
    """
    if not evalset.filename:
        raise Exception("No evalset content provided")
    path = path_project.joinpath("data", evalset.filename)
    if not path.exists():
        raise Exception(f"Evalset file {evalset.filename} not found")
    lower = str(path).lower()
    if lower.endswith(".csv"):
        return pd.read_csv(
            path,
            sep=None,
            engine="python",
            dtype=cast(Any, dtype_map),
            nrows=evalset.n_eval,
        )
    if lower.endswith(".parquet"):
        df = pd.read_parquet(path).head(evalset.n_eval)
    elif lower.endswith(".xlsx"):
        df = pd.read_excel(path, nrows=evalset.n_eval)
    else:
        raise Exception("Evalset file must be .csv, .parquet, or .xlsx")
    for col, kind in dtype_map.items():
        if col in df.columns:
            df[col] = df[col].astype(kind)
    return df


def _check_external_ids(id_external: pd.Series, external_all: set[str]) -> None:
    """
    External ids must be unique across train, valid and test
    """
    duplicates = id_external[id_external.duplicated()].unique().tolist()
    if duplicates:
        raise Exception(
            f"The ID column contains {len(duplicates)} duplicated values (e.g. {duplicates[:5]}). "
            "Please choose a column with unique values."
        )
    overlapping = sorted(set(id_external).intersection(external_all))
    if overlapping:
        raise Exception(
            f"{len(overlapping)} IDs already exist in the project (e.g. {overlapping[:5]}). "
            "IDs must be unique across train, valid and test."
        )


def add_evalset(
    dataset: str,
    evalset: EvalSetDataModel,
    path_project: Path,
    index_all: pd.Index,
    external_all: set[str],
    output_path: Path,
    schemes: dict[str, list[str]] | None = None,
    is_aborted: Callable[[], bool] | None = None,
) -> EvalSetResult:
    """
    Add an evaluation set to a text project: write test/valid.parquet and
    return the number of rows and the per-scheme annotations to insert.
    """
    schemes = schemes or {}

    def stop_opportunity() -> None:
        _stop_opportunity(is_aborted, output_path)

    try:
        stop_opportunity()
        dtype_map: dict[str, type] = {col: str for col in evalset.cols_text}
        if evalset.col_id != "row_number":
            dtype_map[evalset.col_id] = str
        # the data file was uploaded beforehand into the project data
        # folder (chunked upload via /files/add/dataset), referenced by name
        df = _read_evalset_file(evalset, path_project, dtype_map)
        if len(df) > 10000:
            raise Exception("You valid set is too large")
        # added a check if DF is empty to avoid errors
        if len(df) == 0:
            raise Exception("Your valid set is empty")
        # stop Process
        stop_opportunity()

        # capture per-scheme label series before we mutate df (aligned by row position)
        scheme_label_series: dict[str, pd.Series] = {}
        for scheme_col in evalset.cols_label:
            if scheme_col not in df.columns:
                raise Exception(f"Label column '{scheme_col}' is not present in the uploaded file")
            scheme_label_series[scheme_col] = df[scheme_col].apply(
                lambda x: None if pd.isna(x) else str(x)
            )

        # create text column
        df["text"] = concat_text_columns(df, evalset.cols_text)
        if evalset.col_id == "row_number":
            df["id"] = [str(i) for i in range(len(df))]
        else:
            df = df.rename(columns={evalset.col_id: "id"})
        df["id_external"] = df["id"].apply(str)
        if evalset.col_id != "row_number":
            _check_external_ids(df["id_external"], external_all)
        # internal ids fall back to the row number if not unique once slugified
        if not ((df["id"].astype(str).apply(slugify)).nunique() == len(df)):
            df["id"] = [str(i) for i in range(len(df))]
            print("ID not unique, changed to default id")
        # =================== Compare with the general dataset (Overlaps) ===================
        #                    ============================================
        plain_full_index = {str(x).removeprefix("imported-") for x in index_all}
        overlapping_ids = set(df["id"]).intersection(set(plain_full_index))
        if overlapping_ids and len(overlapping_ids) > 0:
            prefix = f"c-ev-{uuid.uuid4().hex[:6]}-"
            df.loc[df["id"].isin(overlapping_ids), "id"] = [
                prefix + str(i) for i in range(len(overlapping_ids))
            ]
            print(
                f"{len(overlapping_ids)} IDs in the eval set already exist in the main dataset changed"
            )
        df["id"] = df["id"].apply(lambda x: f"imported-{str(x)}")
        # no id column: the internal id is also the external one (as for the trainset)
        if evalset.col_id == "row_number":
            df["id_external"] = df["id"]
            _check_external_ids(df["id_external"], external_all)
        df = df.set_index("id")
        # verify label columns before writing to parquet: each label must exist in its scheme
        for scheme_name, labels_series in scheme_label_series.items():
            allowed = schemes.get(scheme_name)
            if not allowed:
                continue
            for label in labels_series.dropna().unique():
                if label not in allowed:
                    raise Exception(f"Label {label} not in the scheme {scheme_name}")
        # stop Process
        stop_opportunity()

        # write to parquet
        if dataset in ("test", "valid") and len(df) > 0:
            df[["id_external", "text"]].to_parquet(output_path)
        else:
            raise Exception("Dataset should be test or valid")
        # stop Process
        stop_opportunity()

        # build per-scheme annotation elements, aligned row-by-row with the new ids
        schemes_elements: list[tuple[str, list]] = []
        new_ids = list(df.index)
        for scheme_name, labels_series in scheme_label_series.items():
            elements = [
                {"element_id": element_id, "annotation": str(label), "comment": ""}
                for element_id, label in zip(new_ids, labels_series.tolist())
                if label is not None and pd.notna(label)
            ]
            schemes_elements.append((scheme_name, elements))

        return len(df), schemes_elements
    except Exception as e:
        print(e)
        raise e


def add_evalset_image(
    dataset: str,
    evalset: EvalSetImageModel,
    path_project: Path,
    index_all: pd.Index,
    external_all: set[str],
    output_path: Path,
    update_progress: UpdateProgressMethod,
    scheme: list[str] | None = None,
    is_aborted: Callable[[], bool] | None = None,
    schemes: dict[str, list[str]] | None = None,
) -> EvalSetResult:
    """
    Add an evaluation set for image projects.

    Accepts a zip of images (uploaded separately to project.dir/data/) plus
    an optional labels CSV/Parquet (also uploaded separately). Extracts to
    project.dir/images/eval_{dataset}/, drops unreadable images via the
    shared cleaner, and writes test/valid.parquet with the same
    [id_external, text] schema as text projects so Data.load_dataset works
    unchanged. Mirrors add_evalset's ID-collision handling.
    """
    try:
        if dataset not in ("test", "valid"):
            raise Exception("Dataset should be test or valid")
        if not evalset.filename:
            raise Exception("No data file associated with the evalset")

        project_dir = path_project
        data_dir = project_dir.joinpath("data")
        zip_path = data_dir.joinpath(evalset.filename)
        if not zip_path.exists() or not str(zip_path).lower().endswith(".zip"):
            raise Exception("Image eval set requires a .zip archive upload")
        if zip_path.stat().st_size > MAX_ZIP_BYTES:
            raise Exception(f"Zip file too large (max {MAX_ZIP_BYTES // (1024 * 1024)} MB)")

        images_dir = project_dir.joinpath("images", f"eval_{dataset}")
        thumbs_dir = images_dir.joinpath("thumbs")
        images_dir.mkdir(parents=True, exist_ok=True)
        thumbs_dir.mkdir(parents=True, exist_ok=True)

        def stop_opportunity() -> None:
            _stop_opportunity(is_aborted, output_path, images_dir)

        stop_opportunity()

        rows: list[dict] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            image_infos = [
                i
                for i in infos
                if Path(i.filename).suffix.lower() in ALLOWED_EXT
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

            if evalset.n_eval and evalset.n_eval > 0:
                image_infos = image_infos[: evalset.n_eval]

            total = len(image_infos)
            for idx, info in enumerate(image_infos, 1):
                if idx % 50 == 0:
                    stop_opportunity()
                src_name = Path(info.filename).name
                element_id = Path(info.filename).stem
                target = images_dir.joinpath(src_name)
                # avoid silent overwrites if the zip has duplicate basenames
                if target.exists():
                    target = images_dir.joinpath(f"{uuid.uuid4().hex[:6]}_{src_name}")
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                rows.append({"id": element_id, "path": str(target)})

                generate_thumbnail(target, thumbs_dir.joinpath(f"{slugify(element_id)}.jpg"))

                update_progress(round((idx / total) * 100, 1))

        # Pre-flight: drop unreadable images so the eval pool only carries
        # files the rest of the pipeline can actually load.
        readable_flags = filter_readable_images(
            [r["path"] for r in rows],
            stop_check=stop_opportunity,
        )
        n_dropped = 0
        kept: list[dict] = []
        for row, ok in zip(rows, readable_flags):
            if ok:
                kept.append(row)
            else:
                n_dropped += 1
                try:
                    Path(row["path"]).unlink(missing_ok=True)
                except OSError:
                    pass
        if n_dropped > 0:
            print(f"Dropped {n_dropped} unreadable/corrupt images", flush=True)
        rows = kept
        if not rows:
            raise Exception("Zip contained no readable images after cleaning")

        df = pd.DataFrame(rows)

        # Optional labels file: small CSV/Parquet uploaded separately.
        labels_filename = evalset.labels_filename
        if evalset.cols_label and not labels_filename:
            raise Exception("Label columns selected without a labels file")
        if labels_filename:
            labels_path = data_dir.joinpath(labels_filename)
            if not labels_path.exists():
                raise Exception(f"Labels file {labels_filename} not found")
            if str(labels_path).lower().endswith(".csv"):
                labels_df = pd.read_csv(labels_path, sep=None, engine="python")
            elif str(labels_path).lower().endswith(".parquet"):
                labels_df = pd.read_parquet(labels_path)
            elif str(labels_path).lower().endswith(".xlsx"):
                labels_df = pd.read_excel(labels_path)
            else:
                raise Exception("Labels file must be .csv, .parquet, or .xlsx")

            col_id = evalset.col_id or labels_df.columns[0]
            col_label = evalset.col_label
            if col_id not in labels_df.columns:
                raise Exception(f"ID column '{col_id}' not in labels file")
            if col_label and col_label not in labels_df.columns:
                raise Exception(f"Label column '{col_label}' not in labels file")
            missing = [c for c in evalset.cols_label if c not in labels_df.columns]
            if missing:
                raise Exception(f"Label column(s) not in labels file: {', '.join(missing)}")
            # columns named after a scheme, kept apart from the id/label columns
            scheme_cols = labels_df[evalset.cols_label].add_prefix("scheme_")

            # match on filename stem (same convention as CreateProjectImagexp)
            known = set(df["id"])
            labels_df[col_id] = (
                labels_df[col_id].astype(str).map(lambda s: image_id_from_filename(s, known))
            )
            cols = [col_id] + ([col_label] if col_label else [])
            labels_df = labels_df[cols].rename(columns={col_id: "id"})
            if col_label:
                labels_df = labels_df.rename(columns={col_label: "label"})
            labels_df = pd.concat([labels_df, scheme_cols], axis=1)
            for col in [c for c in labels_df.columns if c != "id"]:
                labels_df[col] = labels_df[col].apply(lambda x: None if pd.isna(x) else str(x))
            df = df.merge(labels_df, on="id", how="left")

        # ID handling — mirror add_evalset (uniqueness + train-set collision)
        df["id_external"] = df["id"].apply(str)
        _check_external_ids(df["id_external"], external_all)
        if not ((df["id"].astype(str).apply(slugify)).nunique() == len(df)):
            df["id"] = [str(i) for i in range(len(df))]
            print("ID not unique, changed to default id")
        plain_full_index = {str(x).removeprefix("imported-") for x in index_all}
        overlapping_ids = set(df["id"]).intersection(plain_full_index)
        if overlapping_ids:
            prefix = f"c-ev-{uuid.uuid4().hex[:6]}-"
            df.loc[df["id"].isin(overlapping_ids), "id"] = [
                prefix + str(i) for i in range(len(overlapping_ids))
            ]
            print(
                f"{len(overlapping_ids)} IDs in the eval set already exist in the main dataset changed"
            )
        df["id"] = df["id"].apply(lambda x: f"imported-{str(x)}")
        df = df.set_index("id")
        df["text"] = df["path"].astype(str)

        if "label" in df.columns and evalset.scheme:
            for label in df["label"].dropna().unique():
                if scheme and label not in scheme:
                    raise Exception(f"Label {label} not in the scheme {evalset.scheme}")
        for name in evalset.cols_label:
            allowed = (schemes or {}).get(name)
            for label in df[f"scheme_{name}"].dropna().unique():
                if allowed and label not in allowed:
                    raise Exception(f"Label {label} not in the scheme {name}")

        stop_opportunity()

        df[["id_external", "text"]].to_parquet(output_path)

        schemes_elements: list[tuple[str, list]] = []
        if "label" in df.columns and evalset.scheme:
            elements = [
                {"element_id": element_id, "annotation": label, "comment": ""}
                for element_id, label in df["label"].dropna().items()
            ]
            schemes_elements.append((evalset.scheme, elements))
        for name in evalset.cols_label:
            if name == evalset.scheme and "label" in df.columns:
                continue  # already imported through col_label
            elements = [
                {"element_id": element_id, "annotation": label, "comment": ""}
                for element_id, label in df[f"scheme_{name}"].dropna().items()
            ]
            schemes_elements.append((name, elements))

        # cleanup: uploaded inputs are not needed after extraction
        try:
            zip_path.unlink()
        except OSError:
            pass
        if labels_filename:
            try:
                data_dir.joinpath(labels_filename).unlink()
            except OSError:
                pass

        return len(df), schemes_elements
    except Exception as e:
        print(e)
        raise e
