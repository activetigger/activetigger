import csv
import shutil
import sys
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, TypedDict

import pandas as pd
from activetigger.datamodels import ProjectBaseModel, ProjectModel
from activetigger.functions import concat_text_columns, slugify
from activetigger.functions_image import (
    ALLOWED_EXT as IMAGE_ALLOWED_EXT,
)
from activetigger.functions_image import (
    MAX_IMAGE_BYTES,
    MAX_ZIP_BYTES,
    filter_readable_images,
    generate_thumbnail,
    image_id_from_filename,
)

from task_manager.active_tigger_task import (
    ActiveTiggerTask,
    QueueName,
    TaskScope,
)
from task_manager.celery import celery_app
from task_manager.task_input import TaskInputs
from task_manager.task_names import TaskNames

# TODO: is that necessary? we don't use csv lib in this code
csv.field_size_limit(sys.maxsize)


# Return type must be a dict, a BaseModel would not be serialized by Celery
class CreateProjectTaskResult(TypedDict):
    username: str
    project: dict[str, Any]  # Dumped Project model
    import_trainset_path: str | None
    import_testset_path: str | None
    import_validset_path: str | None


# input can be a BaseModel if pydantic is enabled in the Task decorator
class CreateProjectTaskInputs(TaskInputs[str]):
    image_project: bool
    params: ProjectBaseModel
    data_all: str
    train_file: str
    valid_file: str
    test_file: str
    features_file: str
    random_seed: int


def read_table(file_path: Path) -> pd.DataFrame:
    """
    Load a csv, xlsx or parquet file
    """
    name = str(file_path).lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(
                file_path, sep=None, low_memory=False, on_bad_lines="skip", engine="python"
            )
        except Exception:
            return pd.read_csv(file_path, sep=None, on_bad_lines="skip", engine="python")
    if name.endswith(".parquet"):
        return pd.read_parquet(file_path)
    if name.endswith(".xlsx"):
        return pd.read_excel(file_path)
    raise Exception("File format not supported (only csv, xlsx and parquet)")


def split_datasets(
    content: pd.DataFrame,
    props: CreateProjectTaskInputs,
    transform_eval: Callable[[pd.DataFrame, str], pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """
    Draw and write the train/valid/test sets (text and image projects)
    transform_eval is applied to an eval set before it is written
    """
    params = props.params
    if params.dir is None:
        raise Exception("No directory for the project")
    directory = params.dir
    seed = props.random_seed
    params.test = False
    params.valid = False
    testset: pd.DataFrame | None = None
    validset: pd.DataFrame | None = None
    trainset: pd.DataFrame

    def write_eval(df: pd.DataFrame, name: str) -> pd.DataFrame:
        if transform_eval is not None:
            df = transform_eval(df, name)
        file = props.test_file if name == "test" else props.valid_file
        df.to_parquet(directory.joinpath(file), index=True)
        setattr(params, name, True)
        return df

    def stratified_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
        df_grouped = df.groupby(params.cols_stratify, group_keys=False)
        nb_elements_cat = round(n / len(df_grouped))
        sampled_idx = df_grouped.apply(
            lambda x: x.sample(min(len(x), nb_elements_cat), random_state=seed)
        ).index.get_level_values(-1)
        return df.loc[sampled_idx]

    # Column-based split: rows are assigned by the value of col_split
    # (only "train", "valid", "test" are honored — everything else is dropped).
    if params.col_split:
        split_values = content[params.col_split].astype(str).str.strip().str.lower()
        trainset = content[split_values == "train"]
        if len(trainset) == 0:
            shutil.rmtree(directory)
            raise Exception(
                f"No rows with value 'train' in column "
                f"'{params.col_split.removeprefix('dataset_')}'."
            )
        if (split_values == "test").any():
            testset = write_eval(content[split_values == "test"], "test")
            params.n_test = len(testset)
        if (split_values == "valid").any():
            validset = write_eval(content[split_values == "valid"], "valid")
            params.n_valid = len(validset)
        params.n_train = len(trainset)

    else:
        # valid/test sets are drawn together then separated
        if params.n_test + params.n_valid != 0:
            n_to_draw = params.n_test + params.n_valid
            if len(params.cols_stratify) == 0 or not params.stratify_eval:
                draw = content.sample(n_to_draw, random_state=seed)
            else:
                draw = stratified_sample(content, n_to_draw)
            content = content.drop(draw.index)

            if params.n_test > 0 and params.n_valid == 0:
                testset = write_eval(draw, "test")
            elif params.n_valid > 0 and params.n_test == 0:
                validset = write_eval(draw, "valid")
            else:
                testset = draw.sample(params.n_test, random_state=seed)
                validset = write_eval(draw.drop(index=testset.index), "valid")
                testset = write_eval(testset, "test")

        # train set: different strategies on the remaining elements
        # no valid/test set and deterministic selection
        if not params.random_selection and params.n_test == 0 and params.n_valid == 0:
            trainset = content[0 : params.n_train]
        # force the max of label from all label columns
        elif params.force_label and len(params.cols_label) > 0:
            f_notna = content[content[params.cols_label].notna().any(axis=1)]
            f_na = content[content[params.cols_label].isna().all(axis=1)]
            if len(f_notna) > params.n_train:
                trainset = f_notna.sample(params.n_train, random_state=seed)
            else:
                n_train_random = params.n_train - len(f_notna)
                trainset = pd.concat([f_notna, f_na.sample(n_train_random, random_state=seed)])
        # stratification on the trainset
        elif len(params.cols_stratify) > 0 and params.stratify_train:
            trainset = stratified_sample(content, params.n_train)
        # default: random selection
        else:
            trainset = content.sample(params.n_train, random_state=seed)

    trainset[["id_external", "text"] + params.cols_context].to_parquet(
        directory.joinpath(props.train_file), index=True
    )
    return trainset, validset, testset


def export_import_labels(
    props: CreateProjectTaskInputs,
    trainset: pd.DataFrame,
    validset: pd.DataFrame | None,
    testset: pd.DataFrame | None,
) -> tuple[Path | None, Path | None, Path | None]:
    """
    Write the labels to import as schemes (train, valid, test), read by the callback
    """
    params = props.params
    if params.dir is None or len(params.cols_label) == 0:
        return None, None, None
    path_train = params.dir.joinpath("import_train.parquet")
    trainset[params.cols_label].dropna(how="all").to_parquet(path_train, index=True)
    path_valid = None
    path_test = None
    if testset is not None and not params.clear_test:
        path_test = params.dir.joinpath("import_test.parquet")
        testset[params.cols_label].dropna(how="all").to_parquet(path_test, index=True)
    if validset is not None and not params.clear_valid:
        path_valid = params.dir.joinpath("import_valid.parquet")
        validset[params.cols_label].dropna(how="all").to_parquet(path_valid, index=True)
    return path_train, path_valid, path_test


def merge_image_metadata(
    content: pd.DataFrame, params: ProjectBaseModel
) -> tuple[pd.DataFrame, int, int]:
    """
    Join the metadata table to the images, matched on the file name
    (with or without extension); images without a row are kept
    Return the content, the images without a row and the rows without an image
    """
    if params.dir is None or params.metadata_filename is None:
        raise Exception("No metadata file for the project")
    path = params.dir.joinpath(params.metadata_filename)
    if not path.exists():
        raise Exception("Metadata file not found, problem when uploading")
    metadata = read_table(path).dropna(how="all")
    metadata.columns = [str(c) for c in metadata.columns]
    if len(metadata.columns) == 0:
        raise Exception("The metadata file is empty")

    col_id = params.col_id or metadata.columns[0]
    selected = params.cols_context + params.cols_label + params.cols_stratify
    if params.col_split:
        selected = selected + [params.col_split]
    missing = [c for c in [col_id] + selected if c and c not in metadata.columns]
    if missing:
        raise Exception(f"Column(s) not found in the metadata file: {', '.join(missing)}")

    known = set(content["id"])
    ids = metadata[col_id].astype(str).map(lambda s: image_id_from_filename(s, known))
    metadata.columns = ["dataset_" + c for c in metadata.columns]
    metadata["id"] = ids
    n_rows = len(metadata)
    metadata = metadata[metadata["id"].isin(known)]
    if len(metadata) == 0:
        raise Exception(
            f"No value of the column '{col_id}' of the metadata file matches an image file name"
        )
    duplicated = metadata["id"][metadata["id"].duplicated()].unique()
    if len(duplicated) > 0:
        raise Exception(
            f"{len(duplicated)} image(s) match several rows of the metadata file "
            f"(e.g. {', '.join(duplicated[:5])})"
        )
    n_images_without_metadata = len(known) - len(metadata)
    n_rows_without_image = n_rows - len(metadata)
    print(
        f"Metadata: {len(metadata)} images matched, "
        f"{n_images_without_metadata} images without metadata, "
        f"{n_rows_without_image} rows without image",
        flush=True,
    )

    # same internal dataset_ prefix as text projects
    params.cols_context = ["dataset_" + c for c in params.cols_context if c]
    params.cols_label = ["dataset_" + c for c in params.cols_label if c]
    params.cols_stratify = ["dataset_" + c for c in params.cols_stratify if c]
    if params.col_split:
        params.col_split = "dataset_" + params.col_split

    content = content.merge(metadata, on="id", how="left")
    # numeric when possible, otherwise text (labels are always text)
    for col in [c for c in metadata.columns if c != "id"]:
        if col not in params.cols_label:
            try:
                content[col] = pd.to_numeric(content[col], errors="raise")
                continue
            except Exception:
                pass
        content[col] = content[col].map(lambda x: None if pd.isna(x) else str(x))
    return content, n_images_without_metadata, n_rows_without_image


# Task definition using the auto callback generic parent task class
class CreateProjectTask(ActiveTiggerTask):
    name: TaskNames = "create_project"
    queue = QueueName.CPU
    scope: TaskScope = "orchestrator"

    def create_project(self, props: CreateProjectTaskInputs) -> CreateProjectTaskResult:
        """
        Create the project with the given name and file
        Define an internal and external index
        return the project model and the train/valid/test datasets to import in the database
        """
        # TODO us task logger
        # logger = get_task_logger(CreateProjectTask.name)
        print(f"Start project creation {props.project_slug} for {props.user}")
        # check if the directory already exists + file (should with the data)
        if props.params.dir is None or not props.params.dir.exists():
            print("The directory does not exist and should", props.params.dir)
            raise Exception("The directory does not exist and should")

        # Step 1 : load all data, rename columns and define index
        processed_corpus = False
        if props.params.filename is None or props.params.from_toy_dataset:
            processed_corpus = True

        if (props.params.filename is not None) and not props.params.from_toy_dataset:
            # if a file was uploaded
            # load the uploaded file
            file_path = props.params.dir.joinpath(props.params.filename)
        else:
            # if the file was copied from a toy dataset / existing project
            file_path = props.params.dir.joinpath(props.data_all)

        if not file_path.exists():
            raise Exception("File not found, problem when uploading")

        content = read_table(file_path)

        # if no already processed
        if not processed_corpus:
            # rename columns both for data & params to avoid confusion (use internal dataset_ prefix)
            content.columns = ["dataset_" + i for i in content.columns]
            if props.params.col_id is not None:
                props.params.col_id = "dataset_" + props.params.col_id

            # change also the name in the parameters
            props.params.cols_text = ["dataset_" + i for i in props.params.cols_text if i]
            props.params.cols_context = ["dataset_" + i for i in props.params.cols_context if i]
            props.params.cols_label = ["dataset_" + i for i in props.params.cols_label if i]
            props.params.cols_stratify = ["dataset_" + i for i in props.params.cols_stratify if i]
            if props.params.col_split:
                props.params.col_split = "dataset_" + props.params.col_split

            # remove completely empty lines
            content = content.dropna(how="all")

        # quickfix : case where the index is the row number
        if props.params.col_id == "row_number":
            props.params.col_id = "dataset_row_number"

        all_columns = list(content.columns)
        n_total = len(content)

        # if using a column to define the split, validate it exists; size checks
        # below don't apply because counts come from the column values themselves
        if props.params.col_split:
            if props.params.col_split not in content.columns:
                shutil.rmtree(props.params.dir)
                raise Exception(
                    f"Split column '{props.params.col_split.removeprefix('dataset_')}' "
                    f"not found in the dataset."
                )
        # test if the size of the sample requested is possible
        elif n_total < props.params.n_test + props.params.n_valid + props.params.n_train:
            shutil.rmtree(props.params.dir)
            raise Exception(
                f"Not enough data for creating the train/valid/test dataset. Current : {len(content)} ; Selected : {props.params.n_test + props.params.n_valid + props.params.n_train}"
            )

        # create the internal/external index
        # case where the index is the row number
        if props.params.col_id == "dataset_row_number":
            content["id_internal"] = [str(i) for i in range(len(content))]
            content["id_external"] = content["id_internal"]

        # case the index is a column: check uniqueness then use slugify for internal if unique after slugify
        else:
            content["id_external"] = content[props.params.col_id].astype(str)
            if content["id_external"].nunique() != len(content):
                n_duplicates = len(content) - content["id_external"].nunique()
                raise Exception(
                    f"The selected ID column '{props.params.col_id.removeprefix('dataset_')}' "
                    f"contains {n_duplicates} duplicate values. "
                    f"Please choose a column with unique values or use 'Row number'."
                )
            col_slugified = content["id_external"].apply(slugify)
            if col_slugified.nunique() == len(content):
                content["id_internal"] = col_slugified
            else:
                content["id_internal"] = [str(i) for i in range(len(content))]

        content.set_index("id_internal", inplace=True)

        # convert columns that can be numeric or force text, exception for the text/labels
        for col in [i for i in content.columns if i not in props.params.cols_label]:
            try:
                content[col] = pd.to_numeric(content[col], errors="raise")
            except Exception:
                content[col] = content[col].astype(str).replace("nan", None)
        for col in props.params.cols_label:
            try:
                content[col] = content[col].astype(str).replace("nan", None)
            except Exception:
                # if the column is not convertible to string, keep it as is
                pass

        # create the text column, merging the different columns
        content["text"] = concat_text_columns(content, props.params.cols_text)

        # convert NA texts in empty string
        content["text"] = content["text"].fillna("")

        # save a complete copy of the dataset
        content.to_parquet(props.params.dir.joinpath(props.data_all), index=True)

        # Step 2 & 3 : valid/test then train datasets
        trainset, validset, testset = split_datasets(content, props)

        # add elements for the parameters
        props.params.n_total = n_total
        project_to_create = ProjectModel(
            project_slug=props.project_slug, all_columns=all_columns, **props.params.model_dump()
        )

        # schemes/labels to import (in the main process)
        import_trainset_path, import_validset_path, import_testset_path = export_import_labels(
            props, trainset, validset, testset
        )

        # delete the initial file
        if props.params.filename is not None:
            try:
                props.params.dir.joinpath(props.params.filename).unlink()
            except OSError as e:
                print(f"Warning: could not delete uploaded file: {e}")

        result = CreateProjectTaskResult(
            username=props.user,
            project=project_to_create.model_dump(mode="json"),
            import_trainset_path=str(import_trainset_path) if import_trainset_path else None,
            import_testset_path=str(import_testset_path) if import_testset_path else None,
            import_validset_path=str(import_validset_path) if import_validset_path else None,
        )
        return result

    def create_image_project(self, props: CreateProjectTaskInputs) -> CreateProjectTaskResult:
        """
        Create an image project from a .zip of png/jpg (file name = id)
        and an optional metadata table matched on the file name
        """
        print(f"Start queue image project {props.project_slug} for {props.user}")
        params = props.params

        if params.dir is None or not params.dir.exists():
            raise Exception("The directory does not exist and should")
        project_dir = params.dir

        if params.filename is None:
            raise Exception("An image .zip archive must be uploaded for image projects")

        zip_path = project_dir.joinpath(params.filename)
        if not zip_path.exists() or not str(zip_path).lower().endswith(".zip"):
            raise Exception("Image project expects a .zip archive upload")

        # cap on zip size
        if zip_path.stat().st_size > MAX_ZIP_BYTES:
            raise Exception(f"Zip file too large (max {MAX_ZIP_BYTES // (1024 * 1024)} MB)")

        # read central directory first, validate, then extract
        images_dir = project_dir.joinpath("images")
        images_dir.mkdir(parents=True, exist_ok=True)
        thumbs_dir = images_dir.joinpath("thumbs")
        thumbs_dir.mkdir(parents=True, exist_ok=True)

        rows: list[dict] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            image_infos = [
                i
                for i in zf.infolist()
                if not i.is_dir()
                and Path(i.filename).suffix.lower() in IMAGE_ALLOWED_EXT
                and not Path(i.filename).name.startswith("._")
                and "__MACOSX" not in Path(i.filename).parts
            ]
            if len(image_infos) == 0:
                raise Exception("Zip does not contain any .png/.jpg image")
            for info in image_infos:
                if info.file_size > MAX_IMAGE_BYTES:
                    raise Exception(
                        f"Image '{info.filename}' exceeds per-file cap of "
                        f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB"
                    )

            # the file name (without extension) is the id: it must be unique
            stems = pd.Series([Path(i.filename).stem.lower() for i in image_infos])
            duplicated = stems[stems.duplicated()].unique()
            if len(duplicated) > 0:
                raise Exception(
                    f"{len(duplicated)} image file name(s) are used several times in the archive "
                    f"(e.g. {', '.join(duplicated[:5])}). File names (without folder and "
                    f"extension) are the ids and must be unique."
                )

            total_images = len(image_infos)
            for idx, info in enumerate(image_infos, 1):
                src_name = Path(info.filename).name
                element_id = Path(info.filename).stem
                target = images_dir.joinpath(src_name)
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                rows.append({"id": element_id, "path": str(target)})

                # 256px thumbnail keyed by the slugified id (id_internal);
                # on failure the thumbnail route falls back to the original
                generate_thumbnail(target, thumbs_dir.joinpath(f"{slugify(element_id)}.jpg"))

                self.update_progress(round((idx / total_images) * 100, 1))

        # drop unreadable / corrupt images
        readable_flags = filter_readable_images([r["path"] for r in rows])
        for row, ok in zip(rows, readable_flags):
            if not ok:
                Path(row["path"]).unlink(missing_ok=True)
        n_dropped = len(rows) - sum(readable_flags)
        rows = [row for row, ok in zip(rows, readable_flags) if ok]
        if n_dropped > 0:
            print(f"Dropped {n_dropped} unreadable/corrupt images", flush=True)
        if not rows:
            raise Exception("Zip contained no readable images after cleaning")

        content = pd.DataFrame(rows)

        # optional metadata table (context, labels, stratification, split)
        if params.metadata_filename:
            content, n_images_without_metadata, n_rows_without_image = merge_image_metadata(
                content, params
            )
        else:
            n_images_without_metadata = None
            n_rows_without_image = None
            params.cols_context = []
            params.cols_label = []
            params.cols_stratify = []
            params.col_split = None

        # internal / external index
        content["id_external"] = content["id"].astype(str)
        content["id_internal"] = content["id_external"].apply(slugify)
        if content["id_internal"].nunique() != len(content):
            content["id_internal"] = [str(i) for i in range(len(content))]
            # thumbnails are keyed by the internal id
            shutil.rmtree(thumbs_dir, ignore_errors=True)
            thumbs_dir.mkdir(parents=True, exist_ok=True)
            for id_internal, path in zip(content["id_internal"], content["path"]):
                generate_thumbnail(Path(path), thumbs_dir.joinpath(f"{id_internal}.jpg"))
        content.set_index("id_internal", inplace=True)
        # the rest of the pipeline expects a "text" column
        content["text"] = content["path"].astype(str)

        all_columns = list(content.columns)
        n_total = len(content)
        content.to_parquet(project_dir.joinpath(props.data_all), index=True)

        # sizes: the number of readable images is not known by the user,
        # the train set takes what remains (all of it if n_train is 0)
        if not params.col_split:
            params.n_test = max(0, int(params.n_test or 0))
            params.n_valid = max(0, int(params.n_valid or 0))
            n_remaining = n_total - params.n_test - params.n_valid
            if n_remaining < 0:
                raise Exception(
                    f"Not enough images for the valid/test sets. Current : {n_total} ; "
                    f"Selected : {params.n_test + params.n_valid}"
                )
            params.n_train = min(int(params.n_train or 0) or n_remaining, n_remaining)

        # Eval images are duplicated into images/eval_{dataset}/ so the user
        # can drop the test/valid set later (rmtree of the subdir) without
        # touching the originals that the train pool still references.
        def copy_eval_images(sampled: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
            eval_dir = images_dir.joinpath(f"eval_{dataset_name}")
            eval_dir.mkdir(parents=True, exist_ok=True)
            new_paths: list[str] = []
            for orig in sampled["path"].astype(str):
                src = Path(orig)
                dst = eval_dir.joinpath(src.name)
                if dst.exists():
                    dst = eval_dir.joinpath(f"{uuid.uuid4().hex[:6]}_{src.name}")
                shutil.copy2(src, dst)
                new_paths.append(str(dst))
            out = sampled.copy()
            out["path"] = new_paths
            out["text"] = new_paths
            return out

        trainset, validset, testset = split_datasets(
            content, props, transform_eval=copy_eval_images
        )
        import_trainset_path, import_validset_path, import_testset_path = export_import_labels(
            props, trainset, validset, testset
        )

        # NB: image embeddings are NOT computed here. They can be computed
        # on-demand later via the features API.

        # make sure cols_text has the expected shape for downstream code
        params.cols_text = ["text"]
        params.col_id = "id"
        params.n_total = n_total
        project_to_create = ProjectModel(
            project_slug=props.project_slug,
            all_columns=all_columns,
            n_images_without_metadata=n_images_without_metadata,
            n_metadata_rows_without_image=n_rows_without_image,
            **params.model_dump(),
        )

        # delete the uploaded files
        for uploaded in [params.filename, params.metadata_filename]:
            if uploaded:
                try:
                    project_dir.joinpath(uploaded).unlink()
                except OSError as e:
                    print(f"Warning: could not delete uploaded file: {e}")

        return CreateProjectTaskResult(
            username=props.user,
            project=project_to_create.model_dump(mode="json"),
            import_trainset_path=str(import_trainset_path) if import_trainset_path else None,
            import_testset_path=str(import_testset_path) if import_testset_path else None,
            import_validset_path=str(import_validset_path) if import_validset_path else None,
        )


# Task registration
@celery_app.task(
    bind=True,
    name=CreateProjectTask.name,
    queue=CreateProjectTask.queue,
    base=CreateProjectTask,
    pydantic=True,
)
def create_project_task(self, inputs: CreateProjectTaskInputs):
    if inputs.image_project:
        return CreateProjectTask.create_image_project(self=self, props=inputs)
    else:
        return CreateProjectTask.create_project(self=self, props=inputs)
