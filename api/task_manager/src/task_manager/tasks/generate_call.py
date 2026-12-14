import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from activetigger.datamodels import GeneratedRow, GenerationParams, PostprocessStep
from celery.exceptions import TaskRevokedError

from task_manager.active_tigger_task import UpdateProgressMethod

# Flush results to a recovery file every N rows so a crash loses at most
# FLUSH_EVERY - 1 paid generations instead of the whole batch.
FLUSH_EVERY = 10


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
    from activetigger.generations import Generations

    path_jsonl = path_output.with_suffix(".jsonl")
    results: list[GeneratedRow] = []
    last_flushed = 0
    interrupted = False
    items = list(pd.read_parquet(path_input).iterrows())
    total = len(items)

    def process_row(element_id, row) -> GeneratedRow:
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

    try:
        update_progress(0)
        with ThreadPoolExecutor(max_workers=max(1, int(n_workers))) as executor:
            futures = [executor.submit(process_row, eid, row) for eid, row in items]
            try:
                for future in as_completed(futures):
                    if is_aborted is not None and is_aborted():
                        interrupted = True
                        for f in futures:
                            f.cancel()
                        break
                    results.append(future.result())
                    update_progress(int((len(results) / total) * 100))
                    if len(results) - last_flushed >= FLUSH_EVERY:
                        _flush_to_jsonl(path_jsonl, results[last_flushed:])
                        last_flushed = len(results)
            except Exception:
                for f in futures:
                    f.cancel()
                raise
    finally:
        # keep what was generated, whether the run completed, failed or was stopped
        if results:
            pd.DataFrame([r.model_dump() for r in results]).to_parquet(path_output, index=False)
        path_jsonl.unlink(missing_ok=True)

    if interrupted:
        raise TaskRevokedError()

    return len(results), sum(1 for r in results if r.predicted is None)
