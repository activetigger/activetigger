import json
from collections.abc import Callable, Hashable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd
import pyarrow.parquet
from activetigger.datamodels import GeneratedRow, GenerationParams, PostprocessStep
from celery.exceptions import TaskRevokedError

from task_manager.active_tigger_task import UpdateProgressMethod

# Flush results to a recovery file every N rows so a crash loses at most
# FLUSH_EVERY - 1 paid generations instead of the whole batch.
FLUSH_EVERY = 10
# a dead endpoint or a wrong key fails every call: stop instead of going through the dataset
MAX_CONSECUTIVE_FAILURES = 20


def _flush_to_jsonl(path_jsonl: Path, chunk: list[GeneratedRow]) -> None:
    with open(path_jsonl, "a") as f:
        for row in chunk:
            f.write(json.dumps(row.model_dump()) + "\n")


def generate_call(
    path_input: Path,
    path_output: Path,
    prompt: str,
    model_slug: str,
    endpoint: str,
    api_key: str,
    params: GenerationParams,
    steps: list[PostprocessStep],
    labels: list[str] | None,
    cols_context: list[str],
    update_progress: UpdateProgressMethod,
    n_workers: int = 1,
    is_aborted: Callable[[], bool] | None = None,
    multilabel: bool = False,
) -> tuple[int, int]:
    """
    Run a generative pipeline on the elements of path_input.

    The rows (element_id, prompt, raw, predicted, error) are written to
    path_output; a jsonl file next to it is the crash recovery buffer (read
    back by the API, deleted once the parquet is written).
    Returns (n_elements, n_na).
    """
    # imported here: activetigger.generations is also loaded by the API with the tasks
    from activetigger.generations import GENERATION_FAILED, Generations

    path_jsonl = path_output.with_suffix(".jsonl")
    n_workers = max(1, int(n_workers))
    results: list[GeneratedRow] = []
    last_flushed = 0
    interrupted = False
    failures = 0  # consecutive failed calls
    # only the columns of the prompt: the input can be the complete dataset
    available = pyarrow.parquet.read_schema(path_input).names
    columns = [c for c in dict.fromkeys(["text", *cols_context]) if c in available]
    df = pd.read_parquet(path_input, columns=columns)
    total = len(df)
    items = df.iterrows()

    def process_row(element_id: Hashable, row: pd.Series) -> GeneratedRow:
        return Generations.run_on_row(
            row,
            str(element_id),
            prompt,
            model_slug,
            endpoint,
            api_key,
            params,
            steps,
            labels,
            cols_context,
            multilabel,
        )

    def collect(row: GeneratedRow) -> None:
        nonlocal failures
        results.append(row)
        failed = row.error is not None and row.error.startswith(GENERATION_FAILED)
        failures = failures + 1 if failed else 0

    try:
        update_progress(0)
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            pending: set[Future] = set()
            try:
                while True:
                    # a bounded window of calls, not one future per element
                    while len(pending) < 2 * n_workers:
                        item = next(items, None)
                        if item is None:
                            break
                        element_id, row = item
                        pending.add(executor.submit(process_row, element_id, row))
                    if not pending:
                        break
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        collect(future.result())
                    update_progress(int((len(results) / total) * 100))
                    if len(results) - last_flushed >= FLUSH_EVERY:
                        _flush_to_jsonl(path_jsonl, results[last_flushed:])
                        last_flushed = len(results)
                    if failures >= MAX_CONSECUTIVE_FAILURES:
                        raise Exception(
                            f"Generation stopped after {failures} consecutive failed calls: "
                            f"{results[-1].error}"
                        )
                    if is_aborted is not None and is_aborted():
                        interrupted = True
                        break
            finally:
                for future in pending:
                    future.cancel()
        # calls already sent when the run stopped are paid for: keep their answers
        for future in pending:
            if future.done() and not future.cancelled() and future.exception() is None:
                collect(future.result())
        if results and failures == len(results) and not interrupted:
            raise Exception(f"All {failures} generation calls failed: {results[-1].error}")
    finally:
        # keep what was generated, whether the run completed, failed or was stopped
        if results:
            pd.DataFrame([r.model_dump() for r in results]).to_parquet(path_output, index=False)
        path_jsonl.unlink(missing_ok=True)

    if interrupted:
        raise TaskRevokedError()

    return len(results), sum(1 for r in results if r.predicted is None)
