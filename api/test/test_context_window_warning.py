import logging
from typing import Any, cast

import pandas as pd
from task_manager.tasks.train_bert import TrainBert

from activetigger.tasks.utils import cap_max_length


class _Encoded:
    input_ids = list(range(12))


class _FakeTokenizer:
    def __call__(self, text, **kwargs):
        return _Encoded()


def test_cap_max_length_warns_and_caps_when_model_window_is_smaller(caplog):
    logger = logging.getLogger("test.context_window")

    with caplog.at_level(logging.WARNING, logger=logger.name):
        effective = cap_max_length(16, 8, logger)

    assert effective == 8
    assert "Maximum token length 16 exceeds the model context window of 8 tokens" in caplog.text


def test_cap_max_length_does_not_warn_within_model_window(caplog):
    logger = logging.getLogger("test.context_window")

    with caplog.at_level(logging.WARNING, logger=logger.name):
        effective = cap_max_length(8, 8, logger)

    assert effective == 8
    assert caplog.records == []


def test_train_bert_auto_length_warning_uses_tokenized_maximum(caplog):
    task = cast(Any, TrainBert.__new__(TrainBert))
    task.logger = logging.getLogger("test.train_bert_context_window")
    texts = pd.Series(["one two three"])

    with caplog.at_level(logging.WARNING, logger=task.logger.name):
        _, percentage_truncated, effective = task._TrainBert__cap_tokenizer_max_length(
            texts=texts,
            tokenizer=_FakeTokenizer(),
            auto_max_length=True,
            original_max_length=4,
            base_model_max_length=8,
            adapt=False,
        )

    assert effective == 8
    assert percentage_truncated == 100
    assert "Maximum token length 12 exceeds the model context window of 8 tokens" in caplog.text
