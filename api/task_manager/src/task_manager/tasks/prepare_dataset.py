import gc
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from activetigger.datamodels import PrepareSplitModel
from activetigger.functions import concat_text_columns, get_device
from celery.exceptions import TaskRevokedError
from wtpsplit import SaT

from task_manager.active_tigger_task import UpdateProgressMethod

WTPSPLIT_MODEL = "sat-3l-sm"
WTPSPLIT_BATCH_CHARS = 500_000
WTPSPLIT_BATCH_SIZE = 8
# tolerant to malformed closing tags (</ p>, <\\p>)
HTML_TAG_PATTERN = r"<\s*[/\\]?\s*[a-zA-Z][^<>]*>|<!--.*?-->"


def split_by_chars(text: str, chunk_size: int) -> list[str]:
    """
    Split a text into chunks of about chunk_size characters without
    breaking words (a chunk can exceed chunk_size only for a single
    word longer than the limit).
    """
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in text.split():
        candidate = current_len + len(word) + (1 if current else 0)
        if current and candidate > chunk_size:
            chunks.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len = candidate
    if current:
        chunks.append(" ".join(current))
    return chunks


def split_by_regex(text: str, pattern: str) -> list[str]:
    """
    Split a text on a regex pattern, dropping empty segments
    """
    return [s.strip() for s in re.split(pattern, text) if s and s.strip()]


def _check_interrupt(is_aborted: Callable[[], bool] | None) -> None:
    if is_aborted is not None and is_aborted():
        raise TaskRevokedError()


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def split_wtpsplit(
    texts: list[str],
    granularity: str | None,
    update_progress: UpdateProgressMethod,
    is_aborted: Callable[[], bool] | None = None,
) -> list[list[str]]:
    device = get_device()
    sat = SaT(WTPSPLIT_MODEL)
    # half precision divides the activation memory by two
    if device.type in ("cuda", "mps"):
        sat.half().to(device)

    paragraphs = granularity == "paragraph"
    all_chunks: list[list[str]] = []
    total = len(texts)
    try:
        start = 0
        while start < total:
            _check_interrupt(is_aborted)
            # take documents until the character budget is reached (at least one)
            end = start + 1
            batch_chars = len(texts[start])
            while end < total and batch_chars + len(texts[end]) <= WTPSPLIT_BATCH_CHARS:
                batch_chars += len(texts[end])
                end += 1
            segmented = sat.split(
                texts[start:end],
                do_paragraph_segmentation=paragraphs,
                batch_size=WTPSPLIT_BATCH_SIZE,
            )
            for element in segmented:
                if paragraphs:
                    chunks = ["".join(sentences).strip() for sentences in element]
                else:
                    chunks = [s.strip() for s in element]
                all_chunks.append([c for c in chunks if c])
            start = end
            update_progress(round((start / max(total, 1)) * 100, 1))
            _empty_device_cache(device)
    finally:
        del sat
        gc.collect()
        _empty_device_cache(device)
    return all_chunks


def prepare_dataset(
    path_session: Path,
    params: PrepareSplitModel,
    update_progress: UpdateProgressMethod,
    is_aborted: Callable[[], bool] | None = None,
) -> Path:
    """
    Split the texts of an uploaded dataset (raw.parquet in the session
    directory) into chunks and write result.parquet, one row per chunk
    with id = old_id + chunk number and the kept columns duplicated.
    wtpsplit segmentation can use the GPU. Returns the result path.
    """
    path_raw = path_session.joinpath("raw.parquet")
    path_result = path_session.joinpath("result.parquet")

    if not path_raw.exists():
        raise Exception("Uploaded data not found, please upload the file again")

    try:
        df = pd.read_parquet(path_raw)
        texts = list(concat_text_columns(df, params.cols_text))

        # a missing id falls back to the row number
        if params.col_id in df.columns:
            ids = [str(v) if pd.notna(v) else str(n) for n, v in enumerate(df[params.col_id])]
        else:
            ids = [str(i) for i in range(len(df))]

        # suffix duplicated ids so every source row gets a distinct id
        seen_ids: set[str] = set()
        unique_ids = []
        for i in ids:
            candidate = i
            n = 1
            while candidate in seen_ids:
                n += 1
                candidate = f"{i}-{n}"
            seen_ids.add(candidate)
            unique_ids.append(candidate)
        ids = unique_ids

        # kept as a dataframe so the column types survive
        cols_keep = [c for c in params.cols_keep if c in df.columns and c not in ("id", "text")]
        keep_df = df[cols_keep].copy()
        # everything needed is extracted, free the dataframe before splitting
        del df
        gc.collect()

        # optional cleaning before splitting
        if params.remove_html:
            texts = [re.sub(HTML_TAG_PATTERN, "", t, flags=re.S) for t in texts]
        if params.remove_urls:
            texts = [re.sub(r"https?://\S+|www\.\S+", "", t) for t in texts]
        if params.remove_html or params.remove_urls:
            # collapse spaces left behind by the removals (newlines kept)
            texts = [re.sub(r"[ \t]{2,}", " ", t) for t in texts]

        if params.method == "chunk":
            if not params.chunk_size or params.chunk_size <= 0:
                raise Exception("A positive chunk size is required")
            all_chunks = []
            for i, text in enumerate(texts, 1):
                _check_interrupt(is_aborted)
                all_chunks.append(split_by_chars(text, params.chunk_size))
                if i % 1000 == 0:
                    update_progress(round((i / max(len(texts), 1)) * 100, 1))
        elif params.method == "regex":
            if not params.regex_pattern:
                raise Exception("A regex pattern is required")
            all_chunks = []
            for i, text in enumerate(texts, 1):
                _check_interrupt(is_aborted)
                all_chunks.append(split_by_regex(text, params.regex_pattern))
                if i % 1000 == 0:
                    update_progress(round((i / max(len(texts), 1)) * 100, 1))

        elif params.method == "wtpsplit":
            all_chunks = split_wtpsplit(texts, params.granularity, update_progress, is_aborted)
        elif params.method == "none":
            all_chunks = [[c for c in [text.strip()] if c] for text in texts]
        else:
            raise Exception(f"Unknown split method {params.method}")

        # drop the units that are too short
        min_chars = max(params.min_chars, 0)
        if min_chars > 0:
            all_chunks = [[c for c in chunks if len(c) >= min_chars] for chunks in all_chunks]

        # drop units whose trimmed text already appeared (first occurrence kept)
        if params.drop_duplicates:
            seen: set[str] = set()
            deduped = []
            for chunks in all_chunks:
                kept = []
                for c in chunks:
                    key = c.strip()
                    if key in seen:
                        continue
                    seen.add(key)
                    kept.append(c)
                deduped.append(kept)
            all_chunks = deduped

        del texts
        source_idx: list[int] = []
        new_ids: list[str] = []
        new_texts: list[str] = []
        for idx, (old_id, chunks) in enumerate(zip(ids, all_chunks)):
            for num, chunk in enumerate(chunks, 1):
                source_idx.append(idx)
                new_ids.append(f"{old_id}_{num}")
                new_texts.append(chunk)
        result = pd.DataFrame({"id": new_ids, "text": new_texts})
        kept = keep_df.take(source_idx).reset_index(drop=True)
        result = pd.concat([result, kept], axis=1)
        result.to_parquet(path_result, index=False)
        return path_result
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
