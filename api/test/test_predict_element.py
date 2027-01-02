import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizer,  # ty: ignore[possibly-missing-import]
)

import activetigger.task_registry as tr
from activetigger.errors import NotFoundError
from activetigger.languagemodels import LanguageModels

LABELS = ["neg", "pos", "neutral"]


def _tiny_model(path: Path, threshold: float | None = None) -> None:
    """Random tiny bert saved like a fine-tuned model (no download)"""
    path.mkdir(parents=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "test"]
    (path / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizer(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    )
    BertForSequenceClassification(config).save_pretrained(path)
    params = {"base_model": "tiny", "max_length": 16}
    if threshold is not None:
        params["threshold"] = threshold
    (path / "parameters.json").write_text(json.dumps(params))


@pytest.fixture
def languagemodels(tmp_path, monkeypatch) -> LanguageModels:
    monkeypatch.setattr(tr, "forget_celery_task", lambda task_id: None)
    lm = LanguageModels.__new__(LanguageModels)
    lm.path = tmp_path
    lm.task_registry = tr.TaskRegistry(monitoring=MagicMock())
    return lm


def _predict(lm: LanguageModels, kind: str):
    return lm.predict_element(
        project_slug="p",
        name="m",
        user="u",
        text="hello world",
        training_kind=kind,
        scheme_labels=LABELS,
    )


def test_predict_element_multiclass(languagemodels):
    _tiny_model(languagemodels.path / "m")
    r = _predict(languagemodels, "multiclass")
    assert list(r.probabilities) == LABELS
    assert sum(r.probabilities.values()) == pytest.approx(1, abs=1e-4)
    assert r.prediction == [max(r.probabilities, key=lambda k: r.probabilities[k])]
    # nothing left in the model folder
    assert list((languagemodels.path / "m").glob("predict_*")) == []


def test_predict_element_multilabel(languagemodels):
    _tiny_model(languagemodels.path / "m", threshold=0.5)
    r = _predict(languagemodels, "multilabel")
    assert list(r.probabilities) == LABELS
    assert r.prediction == [label for label, p in r.probabilities.items() if p >= 0.5]


def test_predict_element_unknown_model(languagemodels):
    with pytest.raises(NotFoundError):
        _predict(languagemodels, "multiclass")
