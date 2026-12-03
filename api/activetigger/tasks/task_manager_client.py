import base64
import inspect
import json
import typing
from typing import Iterator, NamedTuple, cast

import redis
from celery.contrib.abortable import ABORTED
from celery.result import AsyncResult
from celery.states import REVOKED
from task_manager.active_tigger_task import ActiveTiggerTask, QueueName
from task_manager.celery import celery_app
from task_manager.task_input import TaskInputs

from task_manager import config

_client: redis.Redis | None = None

# redis keys where kombu keeps the messages prefetched by the workers
_transport_options = celery_app.conf.broker_transport_options or {}
UNACKED_KEY = _transport_options.get("unacked_key", "unacked")
UNACKED_INDEX_KEY = _transport_options.get("unacked_index_key", "unacked_index")


def redis_client() -> redis.Redis:
    """
    Shared client (lazy: created after the prefork fork in a worker child)
    """
    global _client
    if _client is None:
        _client = redis.Redis.from_url(config.redis_url, socket_timeout=5, socket_connect_timeout=5)
    return _client


# collections of utils methods to interact with celery task_manager


class HeldTask(NamedTuple):
    """
    A task celery holds, with what is needed to rebuild its registry entry
    """

    name: str
    kwargs: dict


def task_inputs_model(task_name: str) -> type[TaskInputs]:
    """
    Pydantic model of the `inputs` argument of a task
    """
    return typing.get_type_hints(inspect.unwrap(celery_app.tasks[task_name].run))["inputs"]


def celery_task_state(task_id: str) -> str:
    """
    Backend state of a task (PENDING for an unknown or expired id)
    """
    return AsyncResult(task_id, app=celery_app).state


def celery_task_record(task_id: str) -> dict:
    """
    Backend record of a task: status, worker, date_done (status PENDING when unknown)
    """
    return celery_app.backend.get_task_meta(task_id)


def forget_celery_task(task_id: str) -> None:
    """
    Delete the backend record of a task the API has ended
    """
    AsyncResult(task_id, app=celery_app).forget()


def celery_active_tasks() -> set[str]:
    """
    Ids of the tasks the workers are running; a dead or silent worker reports nothing
    """
    report = celery_app.control.inspect(timeout=2).active() or {}
    return {t["id"] for tasks in report.values() for t in tasks}


def _queued_messages() -> Iterator[dict]:
    """
    Messages waiting in a queue (kombu redis transport)
    """
    r = redis_client()
    for queue in QueueName:
        for raw in cast(list, r.lrange(str(queue), 0, -1)):
            try:
                yield json.loads(raw)
            except ValueError:
                continue


def _broker_messages() -> Iterator[dict]:
    """
    Messages waiting in a queue or prefetched by a worker
    """
    yield from _queued_messages()
    for raw in cast(list, redis_client().hvals(UNACKED_KEY)):
        yield json.loads(raw)[0]


def celery_waiting_tasks() -> set[str]:
    """
    Ids of the tasks waiting to run: in a queue, or prefetched by a live worker
    """
    # queues first: a message moving to a worker meanwhile is seen there
    waiting: set[str] = set()
    for message in _queued_messages():
        try:
            waiting.add(message["headers"]["id"])
        except (KeyError, TypeError):
            continue
    reserved = celery_app.control.inspect(timeout=2).reserved() or {}
    return waiting | {t["id"] for tasks in reserved.values() for t in tasks}


def discard_celery_task(task_id: str) -> None:
    """
    Make sure a lost task never runs: revoke it and drop the message a dead worker prefetched
    """
    celery_app.control.revoke(task_id)
    r = redis_client()
    for tag, raw in cast(dict, r.hgetall(UNACKED_KEY)).items():
        try:
            if json.loads(raw)[0]["headers"]["id"] != task_id:
                continue
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        r.hdel(UNACKED_KEY, tag)
        r.zrem(UNACKED_INDEX_KEY, tag)


def celery_held_tasks() -> dict[str, HeldTask]:
    """
    Application tasks celery still holds, by id. A task is in the broker until
    it starts, then in the backend until the API forgets it.
    """
    # the API imports task modules lazily: register them all before filtering on them
    celery_app.loader.import_default_modules()
    held: dict[str, HeldTask] = {}

    # not started yet: only the broker message knows the task
    for message in _broker_messages():
        try:
            _, kwargs, _ = json.loads(base64.b64decode(message["body"]))
            held[message["headers"]["id"]] = HeldTask(message["headers"]["task"], kwargs)
        except (ValueError, KeyError, TypeError):
            continue

    # started or finished: the record carries name and kwargs (result_extended)
    r = redis_client()
    for key in r.scan_iter("celery-task-meta-*"):
        raw = cast(bytes | None, r.get(key))
        if raw is None:
            continue
        record = json.loads(raw)
        task_id = record["task_id"]
        if record["status"] in (REVOKED, ABORTED):
            # stop requested: the record lost name and kwargs, the task is not restored
            held.pop(task_id, None)
        elif record.get("name"):
            held[task_id] = HeldTask(record["name"], record["kwargs"])

    # callbacks and celery internals are not tracked
    return {
        task_id: task
        for task_id, task in held.items()
        if isinstance(celery_app.tasks.get(task.name), ActiveTiggerTask)
    }
