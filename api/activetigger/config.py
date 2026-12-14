import os
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

import pytz
import yaml
from cryptography.fernet import Fernet
from dotenv import load_dotenv
from task_manager.config import load_or_create_task_callback_token

# Previously committed dev placeholder. Kept here so we can reject it
# explicitly — it is public on GitHub and any token signed with it is forgeable.
_LEAKED_DEV_SECRET = "Q__zz0ew00R_YSwCFl-6VgS9dPbfDtFDnzHfd57t0EY="


def _load_or_create_secret_key(data_path: str) -> str:
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        if env_key == _LEAKED_DEV_SECRET:
            raise RuntimeError(
                "SECRET_KEY is set to the published placeholder value. "
                "Rotate it immediately — tokens signed with this key are forgeable by anyone."
            )
        return env_key

    key_file = Path(data_path) / ".secret_key"
    if key_file.exists():
        stored = key_file.read_text().strip()
        if stored == _LEAKED_DEV_SECRET:
            raise RuntimeError(
                f"{key_file} contains the published placeholder secret. "
                "Delete the file (a new key will be generated) and revoke all tokens."
            )
        if stored:
            return stored

    new_key = Fernet.generate_key().decode()
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.write_text(new_key)
    key_file.chmod(0o600)
    return new_key


#  Singleton utils
class _Singleton(type):
    _instances: dict = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(_Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


# load .env variables if exists
load_dotenv()


# Enum for env mode
class MODE(StrEnum):
    DEV = "dev"
    PROD = "prod"

    @classmethod
    def parse(cls, value: str | None) -> "MODE":
        if value is None:
            return cls.DEV
        normalized = value.strip().lower()
        # accept "production" as an alias for "prod"
        if normalized == "production":
            return cls.PROD
        try:
            return cls(normalized)
        except ValueError:
            return cls.DEV


# utils to cast str env variables as int or float
def parse_environ(key: str, parse_method: Callable[[str], int | float], default: int | float):
    if key is None:
        raise ValueError(f"Key {key} is None")
    try:
        value = os.environ.get(key)
        if value is None:
            return default
        return parse_method(value)
    except Exception:
        return default


# per-model options are forwarded as kwargs to SentenceTransformer.encode
# (task / prompt_name); permissive licences first, jina is CC BY-NC 4.0
DEFAULT_EMBEDDINGS_MODELS = {
    "microsoft/harrier-oss-v1-0.6b": {},
    "microsoft/harrier-oss-v1-270m": {},
    "Qwen/Qwen3-Embedding-0.6B": {},
    "google/embeddinggemma-2": {"prompt_name": "Classification"},
    "jinaai/jina-embeddings-v5-text-small": {"task": "classification"},
    "Qwen/Qwen3-Embedding-8B": {},
}
DEFAULT_EMBEDDINGS_MODEL = "microsoft/harrier-oss-v1-0.6b"
DEFAULT_EMBEDDINGS_MODEL_CPU = "microsoft/harrier-oss-v1-270m"


class Config(metaclass=_Singleton):
    # type sage configuration specification with default values coming from env variables or defaults
    data_path: str = os.environ.get("DATA_PATH", ".")
    user_hdd_max: float
    mode: MODE = MODE.parse(os.environ.get("MODE"))
    secret_key: str
    task_callback_token: str
    database_url: str
    root_password: str | None = os.environ.get("ROOT_PASSWORD", None)
    # orchestrator
    jwt_algorithm: str = os.environ.get("JWT_ALGORITHM", "HS256")
    max_loaded_projects: int
    update_timeout: int
    mail_server_port: int
    random_seed: int
    timezone: pytz.BaseTzInfo
    mail_available: bool = False
    default_user: str = "root"
    train_file: str = "train.parquet"
    test_file: str = "test.parquet"
    valid_file: str = "valid.parquet"
    features_file: str = "features.parquet"
    data_all: str = "data_all.parquet"
    file_bert_models: str = "bert_models.csv"
    file_image_models: str = "image_models.csv"
    file_embeddings_models: str = "embeddings.yaml"
    file_generative_models: str = "generative.yaml"
    default_scheme: str = "default"
    mail_server: str | None = os.environ.get("MAIL_SERVER", None)
    mail_account: str | None = os.environ.get("MAIL_ACCOUNT", None)
    mail_password: str | None = os.environ.get("MAIL_PASSWORD", None)
    # Carbon footprint tracking via codecarbon. carbon_country is a 3-letter ISO
    # code (e.g. "FRA"); when None, codecarbon attempts geolocation on first use.
    carbon_enabled: bool = os.environ.get("CARBON_ENABLED", "false").lower() in (
        "true",
        "1",
        "yes",
    )
    carbon_country: str | None = os.environ.get("CARBON_COUNTRY", None)
    allow_export: bool = os.environ.get("ALLOW_EXPORT", "true").lower() in ("true", "1", "yes")

    def __init__(self):
        # for variables which needs cast or other treatment we do that work in the constructor
        self.cpu_only = os.environ.get("CPU_ONLY", "false").lower() in ("true", "1", "yes")
        self.mode = MODE.parse(os.environ.get("MODE"))
        self.user_hdd_max = parse_environ("ACTIVETIGGER_USER_HDD_MAX", float, 30.0)
        self.max_loaded_projects = parse_environ("MAX_LOADED_PROJECTS", int, 30)
        self.update_timeout = parse_environ("UPDATE_TIMEOUT", int, 1)
        self.random_seed = parse_environ("RANDOM_SEED", int, 42)
        self.database_url = os.environ.get(
            "DATABASE_URL",
            f"sqlite:///{os.path.join(self.data_path, 'projects', 'activetigger.db')}",
        )
        self.secret_key = _load_or_create_secret_key(self.data_path)
        self.task_callback_token = load_or_create_task_callback_token(self.data_path)
        self.model_path = os.environ.get("MODEL_PATH", os.path.join(self.data_path, "models"))
        self.timezone = pytz.timezone("Europe/Paris")
        if self.mail_server and self.mail_account and self.mail_password:
            self.mail_available = True
        self.mail_server_port = parse_environ("MAIL_SERVER_PORT", int, 465)
        self.models_embeddings = self._load_models_embeddings()
        self.generative_credentials = self._load_generative_credentials()

    def resolve_file(self, filename: str) -> str:
        """
        Resolve a bundled configuration file (model lists, etc.): a copy
        placed at DATA_PATH takes precedence over the file shipped with the
        code, so a deployment can customize it without rebuilding the image.
        """
        override = Path(self.data_path) / filename
        if override.exists():
            return str(override)
        return filename

    def _get_embeddings_path(self) -> Path:
        return Path(self.data_path) / self.file_embeddings_models

    def _load_models_embeddings(self) -> dict:
        """
        Load available sentence-transformers models
        (or create the file)
        """
        embeddings_path = self._get_embeddings_path()
        if embeddings_path.exists():
            with open(embeddings_path, "r") as f:
                content = yaml.safe_load(f)
            if not isinstance(content, dict) or "models" not in content:
                raise ValueError(
                    f"Invalid embeddings config {embeddings_path}: expected a 'models' key"
                )
            return content["models"]
        else:
            with open(embeddings_path, "w") as f:
                yaml.dump({"models": DEFAULT_EMBEDDINGS_MODELS}, f)
            return dict(DEFAULT_EMBEDDINGS_MODELS)

    def reload_embeddings(self) -> None:
        """Reload embeddings models from the YAML file without restarting."""
        self.models_embeddings = self._load_models_embeddings()

    def _get_generative_path(self) -> Path:
        return Path(self.data_path) / self.file_generative_models

    def _load_generative_credentials(self) -> dict:
        """
        Load the instance-level generative credentials shared with every user
        (synced into the gen_credentials table at startup).

        Expected YAML schema:
            credentials:
              <display-name>:
                endpoint: https://...   # OpenAI-compatible base URL
                key: <api-key>          # optional
                models: [slug, ...]     # optional: restrict/suggest models
        """
        path = self._get_generative_path()
        if not path.exists():
            return {}
        try:
            with open(path, "r") as f:
                content = yaml.safe_load(f)
        except Exception as e:
            print(f"Failed to read {path}: {e}")
            return {}
        if not isinstance(content, dict):
            print(f"Invalid generative config {path}: expected a mapping")
            return {}
        entries = content.get("credentials") or content.get("models") or {}
        if not isinstance(entries, dict):
            print(f"Invalid generative config {path}: 'credentials' must be a mapping")
            return {}
        credentials = {}
        for name, params in entries.items():
            params = params or {}
            endpoint = params.get("endpoint") or params.get("url")
            if not endpoint:
                print(f"Skipping generative credentials {name!r}: no endpoint")
                continue
            models = params.get("models") or ([params["model"]] if params.get("model") else None)
            credentials[str(name)] = {
                "endpoint": str(endpoint),
                "key": str(params.get("key", "") or ""),
                "models": models,
            }
        return credentials

    def reload_generative(self) -> None:
        """Reload the instance generative credentials from the YAML file."""
        self.generative_credentials = self._load_generative_credentials()


# the configuration is safe to share as it's a singleton (initialized only once)
config = Config()
