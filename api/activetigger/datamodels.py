import datetime
import re
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from typing import Annotated, Any, Callable, Generic, Literal, TypedDict, TypeVar

from pandas import DataFrame
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator
from sklearn.base import BaseEstimator
from task_manager.task_input import TaskInputs
from task_manager.task_names import TaskNames

# Data model to use of the API

# Model-name validator: safe filesystem character set with a length cap.
# Used as a Pydantic constraint

MODEL_NAME_PATTERN = r"^[A-Za-z0-9_\-]{1,64}$"


class TaskProgressState(TypedDict):
    progress: float
    progress_label: str | None


class ErrorDetailModel(BaseModel):
    """
    Body of an error response
    """

    detail: str


class ChangePasswordModel(BaseModel):
    """
    Model for changing password
    """

    pwdold: str
    pwd1: str
    pwd2: str


class ChangeEmailModel(BaseModel):
    """
    Model for changing the current user's contact email
    """

    email: str
    password: str


class ResetPasswordResultModel(BaseModel):
    """
    Result of an admin password reset: the newly generated password,
    returned once to the requester.
    """

    username: str
    new_password: str


class PredictedLabel(BaseModel):
    label: str | None
    proba: float | None
    entropy: float | None = None


class ProjectBaseModel(BaseModel):
    """
    Parameters of a project to save in the database
    """

    # Experimental: image projects.
    kind: Literal["text", "image"] = "text"
    cols_text: list[str]
    project_name: str
    col_id: str
    n_train: int
    n_test: int
    n_valid: int = 0
    from_project: str | None = None
    from_toy_dataset: bool = False
    # data file as a staged chunked upload (see activetigger.uploads);
    upload_id: str | None = None
    filename: str | None = None
    # image projects: optional metadata table (staged upload), matched on the file name
    metadata_upload_id: str | None = None
    metadata_filename: str | None = None
    dir: Path | None = None
    embeddings: list[str] = []
    n_skip: int = 0
    default_scheme: list[str] = []
    language: str = "fr"
    cols_label: list[str] = []
    cols_context: list[str] = []
    test: bool = False
    valid: bool = False
    n_total: int | None = None
    clear_test: bool = False
    clear_valid: bool = False
    random_selection: bool = False
    cols_stratify: list[str] = []
    stratify_train: bool = False
    stratify_eval: bool = False
    force_label: bool = False
    force_computation: bool = False
    seed: int = 42
    col_split: str | None = None


class ProjectModel(ProjectBaseModel):
    """
    Once created
    """

    project_slug: str
    all_columns: list[str] | None = None
    # image projects created with a metadata table: what could not be matched
    n_images_without_metadata: int | None = None
    n_metadata_rows_without_image: int | None = None


class AnnotationsDataModel(BaseModel):
    """
    Import annotations from a file.
    sent beforehand through the chunked-upload protocol
    """

    col_id: str
    col_label: str
    scheme: str
    upload_id: str
    filename: str | None = None
    train_only: bool = True  # False: train, valid and test


class AnnotationsImportOutModel(BaseModel):
    """
    Number of annotations imported per dataset
    """

    train: int = 0
    valid: int = 0
    test: int = 0
    unmatched: int = 0  # annotated rows of the file without element in the project


class EvalSetDataModel(BaseModel):
    """
    Add an eval/test set to a text project.
    sent beforehand through the chunked-upload protocol
    """

    cols_text: list[str]
    col_id: str
    n_eval: int
    upload_id: str
    filename: str | None = None
    cols_label: list[str] = []  # each column name must match an existing scheme name


class UploadStartModel(BaseModel):
    """
    Open a chunked-upload staging session (see activetigger.uploads)
    """

    filename: str
    total_size: int
    total_chunks: int


class UploadSessionModel(BaseModel):
    upload_id: str
    filename: str


class UploadFinishedModel(BaseModel):
    upload_id: str
    filename: str
    size: int


class EvalSetImageModel(BaseModel):
    """
    Eval-set payload for image projects.
    sent beforehand through the chunked-upload protocol
    """

    upload_id: str
    labels_upload_id: str | None = None
    filename: str | None = None
    n_eval: int | None = None
    labels_filename: str | None = None
    col_id: str | None = None
    col_label: str | None = None
    scheme: str | None = None
    cols_label: list[str] = []  # each column name must match an existing scheme name


class ActionModel(str, Enum):
    """
    Type of actions available
    """

    delete = "delete"
    add = "add"
    update = "update"


class ActiveModel(BaseModel):
    """
    Active learning model
    """

    type: str
    value: str
    label: str
    time: str = ""
    labels_excluded: list[str] = []


class NextInModel(BaseModel):
    """
    Requesting next element to annotate
    """

    scheme: str
    selection: str = "fixed"
    sample: str = "untagged"
    on_labels: list[str] | None = None
    on_users: list[str] | None = None
    label_prob: str | None = None
    frame: list[Any] | None = None
    projection_name: str | None = None
    history: list[str] = []
    filter: str | None = None
    dataset: str = "train"
    model_active: ActiveModel | None = None
    prompt_id: str | None = None
    # (min, max) cosine-similarity bounds for prompt selection. Inclusive on
    # both ends. None means no filtering.
    similarity_range: tuple[float, float] | None = None
    n: int = 1


class ElementInModel(BaseModel):
    """
    Requesting element to annotate
    """

    element_id: str
    dataset: str
    scheme: str | None = None
    active_model: ActiveModel | None = None


class AnnotationModel(BaseModel):
    """
    Complete information on an annotation
    """

    project_slug: str
    dataset: str
    scheme: str
    element_id: str
    label: str | None = None
    time: datetime.datetime | None = None
    user: str | None = None
    comment: str | None = None
    selection: str | None = None


class ElementOutModel(BaseModel):
    """
    Posting element to annotate
    """

    element_id: str
    text: str
    context: dict[str, Any]
    selection: str
    info: str | None
    predict: PredictedLabel
    frame: list | None
    limit: int | None  # TO REMOVE
    history: list[AnnotationModel] | None = None
    n_sample: int | None = None
    similarity: float | None = None
    rank: int | None = None


class NewUserModel(BaseModel):
    """
    New user definition
    """

    username: str
    password: str
    contact: str
    status: str


class UserModel(BaseModel):
    """
    User definition
    """

    username: str
    status: str | None = None
    contact: str | None = None


class UserInDBModel(UserModel):
    """
    Adding password to user definition
    """

    hashed_password: str


class GenCredentialsTestOut(BaseModel):
    """
    Result of testing a credentials entry against its endpoint
    """

    id: int
    success: bool
    detail: str | None = None


class CompareSchemesModel(BaseModel):
    """
    Compare two schemes
    """

    datetime: datetime.datetime
    project_slug: str
    schemeA: str
    schemeB: str
    labels_overlapping: float
    n_annotated: int | None = None
    cohen_kappa: float | None = None
    percentage: float | None = None


class TokenModel(BaseModel):
    """
    Auth token
    """

    access_token: str
    token_type: str
    status: str | None


class TableAnnotationsModel(BaseModel):
    """
    Table of annotations
    """

    annotations: list[AnnotationModel]
    dataset: str | None = "train"


class SchemeModel(BaseModel):
    """
    Specific scheme
    """

    project_slug: str
    name: str
    kind: str = "multiclass"
    labels: list[Annotated[str, BeforeValidator(lambda v: str(v))]] = []


class RegexModel(BaseModel):
    """
    Regex
    """

    project_slug: str
    name: str
    value: str
    user: str
    regex_count: bool = False


class LMParametersModel(BaseModel):
    """
    Parameters for bertmodel training
    """

    batchsize: int = 16
    gradacc: float = 1
    epochs: int = 5
    lrate: float = 3e-05
    wdecay: float = 0.01
    best: bool = True
    eval: int = 10
    gpu: bool = False
    adapt: bool = True


class LMParametersModelTrained(LMParametersModel):
    """
    Parameters for bertmodel once trained
    """

    base_model: str
    n_train: int
    test_size: float


class LMParametersDbModel(LMParametersModel):
    predicted: bool = False
    compressed: bool = False
    exclude_labels: list[str] = []


class LMStatusModel(BaseModel):
    predicted: bool = False
    predicted_all: bool = False
    tested: bool = False
    predicted_external: bool = False
    name: str
    time: str
    exclude_labels: list[str] = []


class BertModelModel(BaseModel):
    """
    Request Bertmodel
    TODO : model for parameters
    """

    project_slug: str
    scheme: str
    name: str = Field(pattern=MODEL_NAME_PATTERN)
    base_model: str
    params: LMParametersModel
    test_size: float = 0.2
    dichotomize: str | None = None
    class_min_freq: int = 1
    class_balance: bool = False
    loss: str = "cross_entropy"
    exclude_labels: list[str] = []
    max_length: int = 512
    auto_max_length: bool = False


class ImageModelModel(BaseModel):
    """
    Request for fine-tuning an image-classification model on an image
    project. Works with any HuggingFace AutoModelForImageClassification
    backbone (ViT, ConvNeXt, EfficientNet, Swin, BEiT, ...). Mirrors
    BertModelModel but drops text-only fields (max_length, dichotomize).
    """

    project_slug: str
    scheme: str
    name: str = Field(pattern=MODEL_NAME_PATTERN)
    base_model: str = "google/vit-large-patch16-384"
    params: LMParametersModel
    test_size: float = 0.2
    class_min_freq: int = 1
    class_balance: bool = False
    loss: str = "cross_entropy"
    exclude_labels: list[str] = []
    fp16: bool = True


class NerModelModel(BaseModel):
    """
    Request to fine-tune a token-classification (NER) model for a span scheme.
    Drops classification-only fields (loss, dichotomize, class_balance,
    class_min_freq, exclude_labels) — BIO tagging makes them moot.
    """

    project_slug: str
    scheme: str
    name: str = Field(pattern=MODEL_NAME_PATTERN)
    base_model: str
    params: LMParametersModel
    test_size: float = 0.2
    max_length: int = 512


class UmapModel(BaseModel):
    """
    Params UmapModel
    """

    n_neighbors: int
    n_components: int
    min_dist: float


class TsneModel(BaseModel):
    """
    Params TsneModel
    """

    n_components: int
    learning_rate: str | float
    init: str
    perplexity: int


class ProjectionParametersModel(BaseModel):
    """
    Request projection
    """

    name: str
    method: str
    features: list[str]
    parameters: dict[str, float | str | bool | list] = {}
    normalize_features: bool = False


class ProjectionDataModel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    id: str
    name: str = ""
    data: DataFrame
    parameters: ProjectionParametersModel


class ProjectionOutModelNode(BaseModel):
    node_id: str
    label: str
    x: float
    y: float
    predictions: list | None = None


class ProjectionOutModel(BaseModel):
    """
    Posting projection
    """

    status: str
    parameters: ProjectionParametersModel
    active_model: ActiveModel | None = None
    nodes: list[ProjectionOutModelNode]


class FeatureModel(BaseModel):
    """
    Feature model
    """

    type: str
    name: str
    use_default_name: bool = True
    parameters: dict[str, str | float]


class LogisticL1Params(BaseModel):
    costLogL1: float


class LogisticL2Params(BaseModel):
    costLogL2: float


class KnnParams(BaseModel):
    n_neighbors: int


class RandomforestParams(BaseModel):
    n_estimators: int
    max_features: int | None


class Multi_naivebayesParams(BaseModel):
    alpha: float
    fit_prior: bool = True
    class_prior: str | None = None


class GenerationParams(BaseModel):
    """
    Generation parameters for an OpenAI-compatible API.
    """

    temperature: float | None = None
    seed: int | None = None
    max_tokens: int | None = None
    thinking: bool | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None


class PostprocessStep(BaseModel):
    """
    One post-treatment step
    """

    name: str
    params: dict[str, Any] = {}


class EmptyParams(BaseModel):
    pass


class RegexParams(BaseModel):
    pattern: str
    ignore_case: bool = False

    @field_validator("pattern")
    @classmethod
    def pattern_must_compile(cls, value: str) -> str:
        re.compile(value)
        return value


class RegexSubParams(RegexParams):
    replacement: str = ""


class RegexAssignParams(RegexParams):
    label: str


class JsonKeyParams(BaseModel):
    key: str


class ExactMatchParams(BaseModel):
    ignore_case: bool = True


class FuzzyMatchParams(BaseModel):
    max_distance: int = 2
    ignore_case: bool = True


class GenCredentialsInput(BaseModel):
    """
    Endpoint/key pair saved by a user
    """

    name: str
    endpoint: str
    api_key: str = ""


class GenCredentialsOut(BaseModel):
    """
    Credentials entry without the secret
    """

    id: int
    kind: str  # "user" | "instance"
    name: str
    endpoint: str
    models: list[str] | None = None
    last_tested: datetime.datetime | None = None


class GenPipelineCreate(BaseModel):
    """
    A generative pipeline: model + parameters + prompt + post-treatment
    """

    name: str
    scheme_name: str | None = None
    credentials_id: int
    model_slug: str
    parameters: GenerationParams = GenerationParams()
    prompt: str
    postprocess: list[PostprocessStep] = []


class GenPipelineOut(GenPipelineCreate):
    id: int
    user_name: str
    credentials_name: str
    endpoint: str
    time: datetime.datetime


class GeneratedRow(BaseModel):
    """
    Output of a pipeline on one element (sandbox row / parquet row)
    """

    element_id: str
    prompt: str
    raw: str
    predicted: str | None = None
    error: str | None = None


class GenSandboxRequest(BaseModel):
    """
    Synchronous test of a pipeline on a few elements
    """

    n_elements: int = Field(default=5, ge=1)
    mode: str = "all"  # "all" | "tagged" | "untagged"
    dataset: str = "train"
    scheme: str | None = None


class GenSandboxRow(GeneratedRow):
    """
    Sandbox row, with the text of the element
    """

    text: str | None = None


class GenSandboxOut(BaseModel):
    rows: list[GenSandboxRow]
    n_na: int


class PostprocessPreviewRequest(BaseModel):
    """
    Re-apply a candidate list of steps on raw outputs already generated
    """

    scheme_name: str | None = None
    steps: list[PostprocessStep]
    raws: list[str]


class GenRunRequest(BaseModel):
    """
    Launch a pipeline on a dataset (n_elements=None : the whole dataset)
    """

    dataset: str = "train"
    mode: str = "all"  # "all" | "tagged" | "untagged"
    n_elements: int | None = Field(default=None, ge=1)
    n_workers: int = Field(default=1, ge=1, le=32)
    # sampling scheme for free pipelines (scheme-bound pipelines use theirs)
    scheme: str | None = None


class GenRunOut(BaseModel):
    """
    One run of a pipeline on a dataset
    """

    id: int
    pipeline_id: int
    pipeline_name: str
    user_name: str
    dataset: str
    mode: str
    n_elements: int
    status: str
    n_na: int | None = None
    time: datetime.datetime


class BertopicParamsModel(BaseModel):
    """
    Parameters for BERTopic model
    https://maartengr.github.io/BERTopic/getting_started/parameter%20tuning/parametertuning.html#n_gram_range
    """

    language: str | None = None
    # min_topic_size: int | None = None # Removed because overridden by the hdbscan model - Axel
    top_n_words: int = 15
    n_gram_range: tuple[int, int] = (1, 2)
    # nr_topics: int | str = "auto" # Removed to propose topic reduction later in the pipeline - Axel
    outlier_reduction: bool = True
    hdbscan_min_cluster_size: int = 10
    umap_n_neighbors: int = 10
    umap_n_components: int = 2
    # umap_min_dist: float = 0.0 # Removed because 0.0 is the best value to use for clustering - Axel
    embedding_kind: str = "sentence_transformers"
    embedding_model: str | None = "all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    filter_text_length: int = 2
    input_datasets: Literal["train", "all_sets", "complete"] = "train"
    existing_feature: str | None = None


class ComputeBertopicModel(BertopicParamsModel):
    """
    Parameters for computing BERTopic model.

    BERTopic reuses embeddings from an existing project feature
    (existing_feature must reference an embedding feature:
    sentence-embeddings, bert-embeddings or imported).
    Embeddings are never recomputed from this endpoint — to add a new
    embedding model, use the project's Features page.
    """

    name: str
    existing_feature: str | None = None
    language: str | None = None
    input_datasets: str = "train"
    umap_n_neighbors: int = 30
    hdbscan_min_cluster_size: int = 15
    outlier_reduction: bool = True
    filter_text_length: int = 50
    umap_n_components: int = 5
    top_n_words: int = 15
    n_gram_range: tuple[int, int] = (1, 2)


class MLStatisticsModel(BaseModel):
    training_kind: str | None = None
    f1_label: dict[str, float | None] | None = None
    precision_label: dict[str, float | None] | None = None
    recall_label: dict[str, float | None] | None = None
    f1_weighted: float | None = None
    f1_micro: float | None = None
    f1_macro: float | None = None
    accuracy: float | dict[str, float | None] | None = None
    precision: float | dict[str, float | None] | None = None
    confusion_matrix: list[list[int]] | None = None
    false_predictions: dict[str, Any] | list[Any] | None = None
    table: dict[str, Any] | None = None


class ProjectUpdateModel(BaseModel):
    project_name: str | None = None
    language: str | None = None
    cols_text: list[str] | None = None
    cols_context: list[str] | None = None
    add_n_train: int | None = None


ProjectStatus = Literal["up", "down", "creating", "duplicating", "not existing"]

# --------------------
# CLASS FOR COMPUTING
# --------------------

TaskInputsGeneric = TypeVar("TaskInputsGeneric", bound=TaskInputs)


# ongoing Celery Task representation
class TaskComputing(BaseModel, Generic[TaskInputsGeneric]):
    id: str
    callback_id: str | None = None  # callback task id
    kind: TaskNames  # from task name in celery
    user: str  # duplicated from input
    project_slug: str | None  # duplicated from input
    inputs: TaskInputsGeneric
    stopping: bool = False  # stop requested
    claimed: bool = False  # a callback is processing its result
    # abortable_celery_task: bool | None = None # can be deduce from name > celery_app registry > class isinstance(Abortable)
    # temp_files should be registered in the Task class


class EventsModel(BaseModel):
    events: dict[str, dict[str, str | None]]


TaskEndedReason = Literal["finished", "stopped", "lost", "error"]


@dataclass(frozen=True)
class TaskEndedEvent:
    computing_task: TaskComputing
    reason: TaskEndedReason = "finished"
    # only meaningful for reason="lost": human-readable diagnosis
    error_message: str | None = None
    # only meaningful for reason="finished": worker-reported events
    events: EventsModel | None = None


TaskEndObserver = Callable[[TaskEndedEvent], None]


class OrchestratorTasks(BaseModel):
    # tasks without a project, keyed by id
    orchestrator_tasks: dict[str, TaskComputing]
    # projects tasks keyed by project slug and id
    projects_tasks: dict[str, dict[str, TaskComputing]]


class ProcessComputing(BaseModel):
    user: str
    unique_id: str
    time: datetime.datetime
    kind: str
    abortable_celery_task: bool | None = None
    # files handed to the worker, removed by the API with the process
    temp_files: list[Path] = []


class ExtendFeaturesComputing(ProcessComputing):
    pass


class UpdateComputing(ProcessComputing):
    update: ProjectUpdateModel


class LMComputing(ProcessComputing):
    model_name: str
    status: str
    scheme: str | None = None
    dataset: str | None = None
    params: dict[str, Any] | None = None
    training_kind: str


class LMComputingOutModel(BaseModel):
    name: str
    status: Literal["training", "predicting"]
    progress: TaskProgressState | None = None
    loss: dict[str, dict] | None = None
    epochs: float | None = None


class ProjectionComputing(ProcessComputing):
    kind: Literal["projection"]
    name: str
    method: str
    params: ProjectionParametersModel
    normalize_features: bool = False


class FeatureComputing(ProcessComputing):
    kind: Literal["feature"]
    name: str
    type: str
    parameters: dict


class LexicometricsParametersModel(BaseModel):
    tokenizer: str = "bert-base-multilingual-cased"
    n_most_frequent: int = 100
    language: str = "en"
    tfidf_n_words: int = 300
    tfidf_n_docs_per_word: int = 25
    tfidf_n_words_per_doc: int = 5
    tfidf_min_term_freq: int = 5
    tfidf_max_documents: int = 10000


class LexicometricsComputing(ProcessComputing):
    kind: Literal["lexicometrics"]
    parameters: LexicometricsParametersModel


class PromptComputing(ProcessComputing):
    kind: Literal["prompt"]
    prompt_id: str
    text: str
    feature_name: str
    hf_name: str


class PromptSimilarityComputing(ProcessComputing):
    kind: Literal["prompt_similarity"]
    prompt_id: str
    text: str
    feature_name: str
    dataset: str


class PromptInModel(BaseModel):
    text: str
    feature_name: str


class PromptOutModel(BaseModel):
    prompt_id: str
    text: str
    feature_name: str
    user: str
    created_at: str
    # datasets for which a similarity file has been computed and can be exported
    computed_datasets: list[str] = []


class BertopicComputing(ProcessComputing):
    kind: Literal["bertopic"]
    name: str
    path_data: Path
    col_id: str | None
    col_text: str | None
    parameters: BertopicParamsModel
    force_compute_embeddings: bool


class HyperparameterSearchModel(BaseModel):
    """
    Outcome of the hyperparameter search of a quickmodel
    """

    status: Literal["tuned", "skipped"]
    reason: str | None = None
    best_params: dict[str, Any] = {}
    best_score: float | None = None
    cv: int | None = None


class QuickModelInModel(BaseModel):
    """
    Request Quickmodel
    TODO : model for parameters
    """

    name: str
    scheme: str
    model: str
    features: list
    params: dict[str, str | float | bool | list | None]
    standardize: bool | None = True
    dichotomize: str | None = None
    optimize: bool = False
    cv10: bool = False
    balance_classes: bool = False
    exclude_labels: list[str] = []
    test_size: float = 0.2


class QuickModelComputing(ProcessComputing):
    """
    Quickmodel object
    """

    status: Literal["training", "predicting"]
    name: str
    scheme: str
    features: list
    labels: list
    model_type: str
    model_params: dict
    dataset: str
    standardize: bool = False
    cv10: bool = False
    balance_classes: bool = False
    exclude_labels: list[str] = []
    test_size: float = 0.2
    retrain: bool = False


class QuickModelComputed(BaseModel):
    """
    Quickmodel object
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    status: str = "trained"
    name: str
    features: list
    scheme: str
    labels: list
    user: str
    model_type: str
    model_params: dict
    time: datetime.datetime
    standardize: bool = False
    cv10: bool = False
    balance_classes: bool = False
    exclude_labels: list[str] = []
    test_size: float = 0.2
    retrain: bool = False
    optimize: bool = False
    dichotomize: str | None = None
    search: HyperparameterSearchModel | None = None
    proba: DataFrame | None = None
    model: BaseEstimator
    statistics_train: MLStatisticsModel | None = None
    statistics_test: MLStatisticsModel | None = None
    statistics_cv10: MLStatisticsModel | None = None


class QuickModelHistoryPoint(BaseModel):
    """
    Scores of a quickmodel at one (re)training
    """

    time: str
    n_tags: int | None = None
    train: dict[str, float | None] | None = None
    test: dict[str, float | None] | None = None
    cv10: dict[str, float | None] | None = None


class QuickModelOutModel(BaseModel):
    """
    Trained quickmodel
    """

    name: str
    features: list
    model: str
    params: (
        dict[str, str | float | bool | list | None]
        | dict[str, dict[str, str | float | bool | None]]
        | None
    )
    scheme: str
    username: str
    statistics_train: MLStatisticsModel | None = None
    statistics_test: MLStatisticsModel | None = None
    statistics_cv10: MLStatisticsModel | None = None
    balance_classes: bool = False
    exclude_labels: list[str] = []
    optimize: bool = False
    search: HyperparameterSearchModel | None = None
    history: list[QuickModelHistoryPoint] = []


class GenerationComputingOut(BaseModel):
    """
    Progress of a running generation
    """

    run_id: int
    pipeline_id: int
    pipeline_name: str
    progress: TaskProgressState | None


class TableOutModel(BaseModel):
    """
    Response for table of elements
    """

    items: list
    total: int | float


class TableInModel(BaseModel):
    """
    Requesting a table of elements
    """

    list_ids: list
    list_labels: list
    scheme: str
    action: str


class TableBatchInModel(BaseModel):
    """
    Requesting a batch of elements
    """

    scheme: str
    min: int = 0
    max: int = 0
    contains: str | None = None
    dataset: str = "train"
    on_users: list[str] | None = None
    on_labels: list[str] | None = None
    recent: bool = False


class ProjectsServerModel(BaseModel):
    """
    Response for available projects
    """

    projects: list[str]
    auth: list


class ProjectSummaryModel(BaseModel):
    project_slug: str
    parameters: ProjectModel
    user_right: str
    created_by: str
    created_at: str
    size: float | None = None
    last_activity: str | None = None
    n_users: int = 1


class AvailableProjectsModel(BaseModel):
    """
    Response for available projects
    """

    projects: list[ProjectSummaryModel]
    storage_used: float | None = None  # in GB
    storage_limit: float | None = None  # in GB


## State definition of the project


class NextProjectStateModel(BaseModel):
    methods_min: list[str]
    methods: list[str]
    sample: list[str]


class SchemesProjectStateModel(BaseModel):
    available: dict[str, SchemeModel]


class FeaturesProjectStateModel(BaseModel):
    options: dict[str, dict[str, Any]]
    available: list[str]
    training: dict[str, dict[str, str | None]]


class PromptsProjectStateModel(BaseModel):
    available: list[PromptOutModel]
    bindable_features: list[str]
    training: dict[str, dict[str, str | None]]
    similarity_computing: dict[str, dict[str, str | None]] = {}


class ModelDescriptionModel(BaseModel):
    name: str
    kind: str
    scheme: str | None = None
    parameters: dict[str, Any]
    path: str
    time: str
    predicted_all: bool = False
    predicted_external: bool = False


class QuickModelsProjectStateModel(BaseModel):
    options: dict[str, Any]
    # available: dict[str, dict[str, QuickModelOutModel]]
    # training: dict[str, list[str]]
    available: dict[str, list[ModelDescriptionModel]]
    training: dict[str, LMComputingOutModel]


class LanguageModelsProjectStateModel(BaseModel):
    options: list[dict[str, Any]]
    available: dict[str, dict[str, LMStatusModel]]
    training: dict[str, LMComputingOutModel]
    base_parameters: LMParametersModel


class ImageModelsProjectStateModel(BaseModel):
    options: list[dict[str, Any]]
    available: dict[str, dict[str, LMStatusModel]]
    training: dict[str, LMComputingOutModel]
    base_parameters: LMParametersModel


class NerModelsProjectStateModel(BaseModel):
    options: list[dict[str, Any]]
    available: dict[str, dict[str, LMStatusModel]]
    training: dict[str, LMComputingOutModel]
    base_parameters: LMParametersModel


class ProjectionsProjectStateModel(BaseModel):
    options: dict[str, dict[str, Any]]
    available: dict[str, str | int]
    training: dict[str, str]


class HistogramModel(BaseModel):
    bin_edges: list[float]
    counts: list[int]


class DistributionSummaryModel(BaseModel):
    count: int
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: float | None = None


class DistributionModel(BaseModel):
    summary: DistributionSummaryModel
    histogram: HistogramModel


class WordFrequencyModel(BaseModel):
    word: str
    count: int


class TfidfDocumentScoreModel(BaseModel):
    element_id: str
    score: float


class TfidfWordTopDocumentsModel(BaseModel):
    word: str
    n_documents: int
    top_documents: list[TfidfDocumentScoreModel]


class TfidfWordScoreModel(BaseModel):
    word: str
    score: float


class TfidfDocumentTopWordsModel(BaseModel):
    element_id: str
    top_words: list[TfidfWordScoreModel]


class LexicometricsStatisticsModel(BaseModel):
    """
    Statistics computed by the lexicometrics task. Future statistics are new
    optional fields, so older lexicometrics.json files still load.
    """

    words_per_doc: DistributionModel
    # None when the tokenizer could not be loaded when computing (non-fatal)
    tokens_per_doc: DistributionModel | None = None
    most_frequent_words: list[WordFrequencyModel]
    # tfidf_documents is None when the train set exceeds
    # LexicometricsParametersModel.tfidf_max_documents (size trade-off)
    tfidf_words: list[TfidfWordTopDocumentsModel] | None = None
    tfidf_documents: list[TfidfDocumentTopWordsModel] | None = None


class LexicometricsModel(BaseModel):
    """
    Lexicometry statistics of the annotable dataset.
    """

    version: int = 1
    computed_at: str
    user: str
    parameters: LexicometricsParametersModel
    statistics: LexicometricsStatisticsModel


class LexicometricsProjectStateModel(BaseModel):
    available: bool
    training: dict[str, str]


class BERTopicDescriptionModel(BaseModel):
    name: str
    time: str


class TrainingState(TypedDict):
    name: str
    status: Literal["training"]
    progress: TaskProgressState | None


class BertopicProjectStateModel(BaseModel):
    available: dict[str, BERTopicDescriptionModel]
    training: dict[str, TrainingState]
    bindable_features: list[str]


class GenerationsProjectStateModel(BaseModel):
    training: dict[str, GenerationComputingOut]
    available: list[GenPipelineOut] = []


class ErrorsProjectStateModel(BaseModel):
    errors: list[list]


class UsersStateModel(BaseModel):
    users: list[str]
    last_schemes: dict[str, str]


class ProjectStateModel(BaseModel):
    """
    Response for server state
    """

    params: ProjectModel
    next: NextProjectStateModel
    schemes: SchemesProjectStateModel
    features: FeaturesProjectStateModel
    prompts: PromptsProjectStateModel | None = None
    quickmodel: QuickModelsProjectStateModel
    languagemodels: LanguageModelsProjectStateModel
    imagemodels: ImageModelsProjectStateModel | None = None
    nermodels: NerModelsProjectStateModel | None = None
    projections: ProjectionsProjectStateModel
    lexicometrics: LexicometricsProjectStateModel
    generations: GenerationsProjectStateModel
    bertopic: BertopicProjectStateModel
    users: UsersStateModel
    errors: list[list]
    memory: float | None = None
    last_activity: str | None = None
    # rows of the corpus in no dataset, that can be added to the trainset
    n_available: int | None = None


class ProjectDescriptionModel(BaseModel):
    """
    Project description
    """

    users: list[str]
    train_set_n: int
    train_annotated_n: int
    train_annotated_distribution: dict[str, Any]
    test_set_n: int | None = None
    valid_set_n: int | None = None
    test_annotated_n: int | None = None
    valid_annotated_n: int | None = None
    test_annotated_distribution: dict[str, Any] | None = None
    valid_annotated_distribution: dict[str, Any] | None = None
    sm_10cv: Any | None = None


class ProjectAuthsModel(BaseModel):
    """
    Auth description for a project
    """

    auth: dict[str, str]


class WaitingModel(BaseModel):
    """
    Response for waiting
    """

    detail: str
    status: str = "waiting"


class DocumentationModel(BaseModel):
    """
    Documentation model
    """

    credits: list[str]
    page: str
    documentation: str
    contact: str


class ReconciliationModel(BaseModel):
    """
    list of elements to reconciliate
    """

    table: list[dict[str, str | dict[str, str | None] | None]]
    users: list[str]
    n_total: int = 0
    n_agreements: int = 0
    n_disagreements: int = 0
    agreement_percentage: float | None = None
    cohen_kappa: float | None = None


class ReconciliateElementInModel(BaseModel):
    """
    Reconciliate specific element
    """

    dataset: str
    scheme: str
    element_id: str
    label: str
    users: list[str]


class AuthActions(StrEnum):
    add = "add"
    delete = "delete"


class TableBatch(BaseModel):
    batch: DataFrame
    total: int
    min: int
    max: int
    filter: str | None

    class Config:
        arbitrary_types_allowed: bool = True  # Allow DataFrame type but switches off Pydantic here


class CodebookModel(BaseModel):
    content: str
    scheme: str
    time: str


class GpuInformationModel(BaseModel):
    gpu_available: bool
    total_memory: float
    available_memory: float


class MessagesInModel(BaseModel):
    kind: str
    content: str
    for_project: str | None = None
    for_user: str | None = None


class MessagesOutModel(BaseModel):
    id: int
    kind: str
    created_by: str
    time: str
    content: str
    for_project: str | None = None
    for_user: str | None = None


class ServerStateModel(BaseModel):
    version: str
    mode: str
    cpu_only: bool = False
    queue: dict[str, dict[str, str | None]]
    active_projects: dict[str, list]
    gpu: GpuInformationModel
    cpu: dict
    memory: dict
    disk: dict
    mail_available: bool
    allow_export: bool = True
    messages: list[MessagesOutModel]


class StaticFileModel(BaseModel):
    name: str
    path: str


class FeatureDescriptionModel(BaseModel):
    name: str
    parameters: dict[str, Any]
    user: str
    time: str
    kind: str
    cols: list[str]


class FeatureDescriptionModelOut(BaseModel):
    name: str
    parameters: dict[str, Any]
    user: str
    time: str
    kind: str


class TrainMLResults(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: Any
    proba: DataFrame
    statistics: MLStatisticsModel
    statistics_cv10: MLStatisticsModel | None = None


class EventsDict(TypedDict):
    events: dict[str, dict[str, str | None]]


class ModelScoresModel(BaseModel):
    internalvalid_scores: dict | None = None
    train_scores: dict | None = None
    valid_scores: dict | None = None
    test_scores: dict | None = None
    outofsample_scores: dict | None = None


class ModelInformationsModel(BaseModel):
    params: dict | None = None
    loss: dict | None = None
    scores: ModelScoresModel
    predicted: bool = False


class UserActivityPointModel(BaseModel):
    """
    Hourly annotation bucket for a single user (hour = ISO UTC hour start)
    """

    hour: str
    annotations: int


class UsageModel(BaseModel):
    """
    Completed processes of one kind, user or project (key)
    """

    key: str
    n: int
    duration: float  # seconds
    n_measured: int  # processes with an energy measure
    energy_kwh: float
    emissions_kg: float


class UserStatistics(BaseModel):
    username: str
    projects: dict[str, str]
    total_annotations: int = 0
    gpu_time_seconds: float = 0.0
    compute_time_seconds: float = 0.0  # all completed processes, fallback when no GPU
    usage_by_kind: list[UsageModel] = []
    median_annotation_time_seconds: float | None = None
    annotation_activity: list[UserActivityPointModel] = []


class ElementPredictionModel(BaseModel):
    """
    Prediction of a model on a single element
    """

    prediction: list[str]
    probabilities: dict[str, float]
    entropy: float


class TextDatasetModel(BaseModel):
    """
    External dataset for prediction
    sent beforehand through the chunked-upload protocol
    (image models: zip of images, id and cols_text are ignored)
    """

    id: str
    cols_text: list[str]
    upload_id: str
    filename: str | None = None
    path: Path | None = None


class TopicsOutModel(BaseModel):
    Topic: int
    Name: str
    Count: int
    Representation: str
    Representative_Docs: str


class BertopicOutModelParameters(BaseModel):
    bertopic_params: BertopicParamsModel
    col_text: str
    col_id: str | None
    name: str
    timestamp: str  # Not sure about this one, example: 20251027_104836 # Axel
    path_data: str
    path_embeddings: str
    path_projection: str


class BertopicTopicsOutModel(BaseModel):
    topics: list[TopicsOutModel]
    parameters: BertopicOutModelParameters


class DatasetModel(BaseModel):
    """
    Datasets authorized for a user
    """

    project_slug: str
    columns: list[str]
    n_rows: int


class AuthUserModel(BaseModel):
    """
    Information on auth
    """

    project_slug: str
    username: str
    status: str | None = None


class MonitoringQuickModelsModel(BaseModel):
    """
    Monitoring quickmodels
    """

    n: int
    mean: float
    std: float


class MonitoringLanguageModelsModel(BaseModel):
    """
    Monitoring language models
    """

    n: int
    mean: float
    std: float


class MonitoringGpuModel(BaseModel):
    """
    Monitoring GPU use per process, in GB-seconds (peak GB * duration s).
    """

    n: int
    mean: float
    std: float


class MonitoringEmissionsModel(BaseModel):
    """
    Monitoring carbon emissions per process, in kg CO2eq.
    Includes a `total` field summing across the window for sustainability dashboards.
    """

    n: int
    mean: float
    std: float
    total: float


class MonitoringMetricsModel(BaseModel):
    """
    Monitoring metrics
    """

    quickmodels: MonitoringQuickModelsModel
    languagemodels: MonitoringLanguageModelsModel
    gpu: MonitoringGpuModel
    emissions: MonitoringEmissionsModel


class MonitoringActivityPointModel(BaseModel):
    """
    Hourly activity bucket for the instance
    """

    hour: str
    annotations: int
    active_users: int


class MonitoringActivityModel(BaseModel):
    """
    Hourly activity over the last 7 days
    """

    activity: list[MonitoringActivityPointModel]


class BertopicProjectionNode(BaseModel):
    """
    Node metadata
    """

    x: float
    y: float
    cluster_id: int
    label: str
    node_id: str


class BertopicProjectionData(BaseModel):
    """
    The returned data when fetching the projection for a topic analysis
    """

    nodes: list[BertopicProjectionNode]
    cluster_id_label_mapper: dict


class PrepareSessionModel(BaseModel):
    """
    Response after uploading a file to the dataset preparation tool
    """

    session_id: str
    filename: str
    columns: list[str]
    n_rows: int
    preview: list[dict]


class PrepareSplitModel(BaseModel):
    """
    Request to split an uploaded dataset into text chunks
    """

    session_id: str
    cols_text: list[str]
    col_id: str = "row_number"
    cols_keep: list[str] = []
    method: Literal["chunk", "regex", "wtpsplit", "none"]
    chunk_size: int | None = None
    regex_pattern: str | None = None
    granularity: Literal["sentence", "paragraph"] | None = None
    min_chars: int = 10
    drop_duplicates: bool = False
    remove_html: bool = False
    remove_urls: bool = False


class PrepareTaskModel(BaseModel):
    """
    Response after launching a dataset preparation split task
    """

    task_id: str


class PrepareStatusModel(BaseModel):
    """
    Status of a dataset preparation split task
    """

    status: Literal["pending", "running", "done", "failed", "not found"] | str
    progress: float | None = None
    error: str | None = None
    n_rows: int | None = None
    preview: list[dict] | None = None
