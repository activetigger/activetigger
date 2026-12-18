"""
Generation task: partial outputs are kept when a run is stopped or cut
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from celery.exceptions import TaskRevokedError
from task_manager.tasks.generate_call import generate_call

from activetigger.datamodels import GeneratedRow, GenerationParams
from activetigger.generations import Generations


def _row(element_id, *args, **kwargs) -> GeneratedRow:
    return GeneratedRow(element_id=element_id, prompt="p", raw="r", predicted="a")


def _run(tmp_path, monkeypatch, is_aborted):
    monkeypatch.setattr(Generations, "run_on_row", lambda row, eid, *a: _row(eid))
    path_input = tmp_path.joinpath("in.parquet")
    pd.DataFrame({"text": ["a", "b", "c"]}, index=["e1", "e2", "e3"]).to_parquet(path_input)
    path_output = tmp_path.joinpath("run.parquet")
    return path_output, lambda: generate_call(
        path_input,
        path_output,
        "prompt",
        "model",
        "http://endpoint",
        "key",
        GenerationParams(),
        [],
        None,
        [],
        update_progress=lambda progress, label=None: None,
        is_aborted=is_aborted,
    )


def test_generate_call_writes_the_run(tmp_path, monkeypatch):
    path_output, call = _run(tmp_path, monkeypatch, lambda: False)
    assert call() == (3, 0)
    assert len(pd.read_parquet(path_output)) == 3
    assert not path_output.with_suffix(".jsonl").exists()


def test_generate_call_stopped_keeps_the_rows(tmp_path, monkeypatch):
    path_output, call = _run(tmp_path, monkeypatch, lambda: True)
    with pytest.raises(TaskRevokedError):
        call()
    # the calls already sent are kept, the others never start
    assert 1 <= len(pd.read_parquet(path_output)) <= 2


def _failed(element_id) -> GeneratedRow:
    return GeneratedRow(element_id=element_id, prompt="p", raw="", error="generation failed: 401")


def test_generate_call_all_failed_is_an_error(tmp_path, monkeypatch):
    path_output, call = _run(tmp_path, monkeypatch, lambda: False)
    monkeypatch.setattr(Generations, "run_on_row", lambda row, eid, *a: _failed(eid))
    with pytest.raises(Exception, match="All 3 generation calls failed"):
        call()
    assert len(pd.read_parquet(path_output)) == 3


def test_generate_call_stops_on_consecutive_failures(tmp_path, monkeypatch):
    monkeypatch.setattr("task_manager.tasks.generate_call.MAX_CONSECUTIVE_FAILURES", 2)
    path_output, call = _run(tmp_path, monkeypatch, lambda: False)
    monkeypatch.setattr(Generations, "run_on_row", lambda row, eid, *a: _failed(eid))
    with pytest.raises(Exception, match="consecutive failed calls"):
        call()


def _generations(path_output) -> tuple[Generations, MagicMock]:
    generations = Generations.__new__(Generations)
    generations.project_slug = "p"
    service = MagicMock()
    service.get_run.return_value = SimpleNamespace(path=str(path_output))
    generations.generations_service = service
    return generations, service


def test_close_unfinished_run_recovers_the_jsonl(tmp_path):
    path_output = tmp_path.joinpath("run.parquet")
    path_output.with_suffix(".jsonl").write_text(json.dumps(_row("e1").model_dump()) + "\n")
    path_output.with_name("run_key").write_text("secret")
    generations, service = _generations(path_output)
    generations.close_unfinished_run(7)
    assert len(pd.read_parquet(path_output)) == 1
    assert not path_output.with_suffix(".jsonl").exists()
    assert not path_output.with_name("run_key").exists()
    service.update_run_status.assert_called_once_with(7, "interrupted", 1)


def test_close_unfinished_run_without_output_is_an_error(tmp_path):
    generations, service = _generations(tmp_path.joinpath("run.parquet"))
    generations.close_unfinished_run(7)
    service.update_run_status.assert_called_once_with(7, "error", None)
