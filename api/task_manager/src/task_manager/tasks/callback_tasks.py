from typing import Any

import requests
from celery import Task
from celery.result import AsyncResult
from celery.utils.log import get_task_logger
from pydantic import BaseModel

from task_manager import config
from task_manager.active_tigger_task import QueueName
from task_manager.celery import celery_app
from task_manager.task_names import TaskNames


class TaskFailureReportForCallback(BaseModel):
    exception: str
    exception_type: str
    task_name: TaskNames


class CallbackDeliveryError(Exception):
    pass


CALLBACK_TIMEOUT = (5, 60)
# a refused callback is retried at this pace for config.callback_retry_window
CALLBACK_RETRY_DELAY = 30
CALLBACK_MAX_RETRIES = config.callback_retry_window // CALLBACK_RETRY_DELAY
# no callback for the task (404), unreadable payload (422), unattended exception when executing the callback (500)
PERMANENT_REFUSALS = (404, 422, 500)
# Note: the task callback execution is guarded and an exception in the task specific callback code will not generate a 500
# we keep 500 as refusal in case of exception in the glue code before reaching callback code. Such an exception does not worth retrying.


class SuccessCallbackPayload(BaseModel):
    task_id: str
    task_name: TaskNames
    results: Any


class FailureCallbackPayload(BaseModel):
    task_id: str
    task_name: TaskNames
    report: TaskFailureReportForCallback


class TaskResultForCallback[R](BaseModel):
    results: R
    task_name: TaskNames


def _post_callback(url: str, payload: BaseModel) -> None:
    """
    Deliver a callback to the API. A refusal raises CallbackDeliveryError so the
    task is retried, except a 404/422: a retry would not change it.
    """
    logger = get_task_logger("callback")
    logger.info(f"Sending callback {url} {payload}")
    body = payload.model_dump(mode="json")
    headers = {config.TASK_TOKEN_HEADER: config.task_callback_token}

    try:
        response = requests.post(url, json=body, headers=headers, timeout=CALLBACK_TIMEOUT)
    except requests.RequestException as e:
        logger.error(f"Callback {url} rejected: {type(e).__name__}:{e} ")
        raise CallbackDeliveryError(f"{type(e).__name__}: {e}") from e
    if response.status_code in PERMANENT_REFUSALS:
        logger.error(f"Callback {url} dropped: {response.status_code} - {response.text[:300]}")
        return
    if not response.ok:
        logger.error(f"Callback {url} refused: {response.status_code} - {response.text[:300]}")
        raise CallbackDeliveryError(f"HTTP {response.status_code}: {response.text[:300]}")
    logger.info(f"Callback response: {response.status_code} - {response.text}")


class SuccessCallbackTask(Task):
    queue: QueueName = QueueName.CPU
    name = "success_callback"
    autoretry_for = (CallbackDeliveryError,)
    default_retry_delay = CALLBACK_RETRY_DELAY
    max_retries = CALLBACK_MAX_RETRIES

    def run(self, retval, task_name: TaskNames, main_task_id: str):

        results = TaskResultForCallback(
            results=retval[0],
            task_name=task_name,
        )
        try:
            payload = SuccessCallbackPayload(
                task_id=main_task_id, task_name=results.task_name, results=results.results
            )
            _post_callback(config.api_task_success_route, payload)
        except Exception:
            raise CallbackDeliveryError(f"callback for task {main_task_id} not accepted by API")


celery_app.register_task(SuccessCallbackTask())


def _message_from_traceback(traceback: str | None, max_length: int = 1000) -> str | None:
    """
    Final exception message of a traceback (what follows the last frame)
    """
    if not traceback:
        return None
    lines = traceback.strip().splitlines()
    frames = [i for i, line in enumerate(lines) if line.startswith("  File ")]
    start = frames[-1] + 1 if frames else 0
    while start < len(lines) and lines[start].startswith(" "):
        start += 1
    return "\n".join(lines[start:])[:max_length] or None


class FailureCallbackTask(Task):
    name = "failure_callback"
    queue = QueueName.CPU
    autoretry_for = (CallbackDeliveryError,)
    default_retry_delay = CALLBACK_RETRY_DELAY
    max_retries = CALLBACK_MAX_RETRIES

    def run(
        self,
        failed_task_id: str,
        task_name: TaskNames,
        main_task_id: str,
    ):
        # single-arg errback style: dispatched as a task, receives ONLY the
        # id of the failed task — the exception is not passed, fetch it
        result = AsyncResult(failed_task_id, app=celery_app)
        exc = result.result
        message = str(exc)
        # exceptions the backend cannot rebuild (e.g. pydantic) lose their message
        if message.startswith("<class "):
            message = _message_from_traceback(result.traceback) or message
        report = TaskFailureReportForCallback(
            exception=message, exception_type=type(exc).__name__, task_name=task_name
        )
        try:
            payload = FailureCallbackPayload(
                task_id=failed_task_id, report=report, task_name=task_name
            )
            _post_callback(config.api_task_failure_route, payload)
        except Exception:
            raise CallbackDeliveryError(
                f"failure callback for task {main_task_id} not accepted by API"
            )


celery_app.register_task(FailureCallbackTask())
