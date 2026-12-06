import threading
import time
from datetime import datetime
from typing import Any, Iterator, cast

from celery import chord, uuid
from celery.contrib.abortable import AbortableAsyncResult, AbortableTask
from celery.exceptions import TimeoutError as CeleryTimeoutError
from celery.result import AsyncResult
from celery.states import FAILURE, PENDING, SUCCESS
from task_manager.active_tigger_task import (
    ActiveTiggerTask,
    QueueName,
    TaskScope,
)
from task_manager.celery import celery_app
from task_manager.config import callback_retry_window
from task_manager.task_input import TaskInputs
from task_manager.task_names import TaskNames
from task_manager.tasks.callback_tasks import FailureCallbackTask, SuccessCallbackTask

from activetigger.datamodels import (
    EventsModel,
    TaskComputing,
    TaskEndedEvent,
    TaskEndedReason,
    TaskEndObserver,
    TaskProgressState,
)
from activetigger.errors import ServerBusyError
from activetigger.monitoring import Monitoring
from activetigger.tasks.task_manager_client import (
    celery_active_tasks,
    celery_held_tasks,
    celery_task_record,
    celery_task_state,
    celery_waiting_tasks,
    discard_celery_task,
    forget_celery_task,
    task_inputs_model,
)


class TaskRegistry:
    """
    Single owner of the in-memory picture of tasks dispatched to workers.

    Protects the state by construction:
    - the underlying dicts are name-mangled private;
    - every accessor returns a snapshot (list copy), never the live dict;
    - all mutation goes through explicit methods, serialized by a lock
      (callbacks run in the FastAPI threadpool, the update loop in a thread).

    This class must stay a LEAF module: imports only datamodels / task_manager,
    never orchestrator / project / features / prompts.
    """

    def __init__(self, monitoring: Monitoring) -> None:
        self._lock = threading.RLock()
        self._computing_tasks: dict[str, TaskComputing] = {}
        self.monitoring = monitoring

        # orchestrator callbacks
        self._observers: list[TaskEndObserver] = []

        # reconcile ends the tasks no callback will ever report; a task must look
        # lost for the whole grace (worker too busy to answer, state changing)
        self._reconcile_interval = 60
        self._reconcile_grace = 180
        self._last_reconcile = 0.0
        self._orphaned_since: dict[str, float] = {}

    # ---------- public API ------------

    def restore(self) -> int:
        """
        Rebuild the registry from what celery holds, after an API restart.
        Best effort: a task that cannot be read is skipped, its callback will be ignored.
        """
        if celery_app.conf.task_always_eager:
            return 0
        for task_id, held in celery_held_tasks().items():
            try:
                # recreate the task in memory
                inputs = task_inputs_model(held.name).model_validate(held.kwargs["inputs"])
                computing_task = TaskComputing(
                    id=task_id,
                    callback_id=cast(str, held.kwargs.get("callback_id")),
                    kind=cast(TaskNames, held.name),
                    user=inputs.user,
                    project_slug=inputs.project_slug,
                    inputs=inputs,
                )
                # store it in registry
                with self._lock:
                    self._computing_tasks[task_id] = computing_task
            except Exception as e:
                print(f"Task {held.name} {task_id} not restored: {e}")
        return len(self._computing_tasks)

    def start_task(
        self, task_name: TaskNames, inputs: TaskInputs, queue: QueueName | None = None
    ) -> str:
        """
        Send a task to the workers. With a process, register it in computing first:
        a task that fails or finishes at once calls back before the dispatcher returns.
        """
        if task_name not in celery_app.tasks:
            raise Exception(
                f"task {task_name} not registered in celery app. Possible tasks are {celery_app.tasks.keys()}"
            )
        # create TaskComputing from tasks input
        task_class = cast(ActiveTiggerTask, celery_app.tasks[task_name])

        task_id = uuid()
        callback_task_id = uuid()
        computing_task = TaskComputing(
            id=task_id,
            callback_id=callback_task_id,
            kind=task_name,
            user=inputs.user,
            project_slug=inputs.project_slug,
            inputs=inputs,
        )
        print(f"add new task in registry {computing_task}")
        with self._lock:
            self._computing_tasks[task_id] = computing_task

        # TODO: monitoring does not support orchestrator scope tasks
        print(
            f"create task {computing_task.kind} {computing_task.project_slug} {computing_task.id}"
        )
        if task_class.scope == "project" and computing_task.project_slug:
            # registered before the send: a fast task calls back at once
            self.monitoring.register_process(
                process_name=task_id,
                project_slug=computing_task.project_slug,
                kind=task_name,
                parameters={},
                user_name=inputs.user,
            )

        # queue overrides the task default (e.g. GPU for a wtpsplit preparation)

        try:
            main_task = (
                task_class.s(inputs=inputs.model_dump(mode="json"), callback_id=callback_task_id)
                .set(queue=queue or task_class.queue, task_id=task_id)
                .on_error(FailureCallbackTask().s(task_name=task_name, main_task_id=task_id))
            )
            callback_task = (
                SuccessCallbackTask()
                .s(task_name=task_name, main_task_id=task_id)
                .set(task_id=callback_task_id)
            )

            chord(main_task)(callback_task)

        except Exception as e:
            print(e)
            self.on_task_end(computing_task.id, "error")
            raise
        return task_id

    def run_task_sync(
        self,
        task_name: TaskNames,
        inputs: TaskInputs,
        queue: QueueName | None = None,
        timeout: int = 30,
    ) -> Any:
        """
        EXPERIMENTAL Run a short task and wait for its result: not tracked, no callback
        """
        task_class = cast(ActiveTiggerTask, celery_app.tasks[task_name])
        result = task_class.apply_async(
            kwargs={"inputs": inputs.model_dump(mode="json")},
            queue=queue or task_class.queue,
            # dropped if no worker picked it in time
            expires=timeout,
        )
        try:
            output = result.get(timeout=timeout)
        except CeleryTimeoutError:
            # a revoked record is not restored at restart
            celery_app.control.revoke(result.id, terminate=True)
            raise ServerBusyError("Workers are busy, please try again later")
        except Exception:
            self._forget(result.id)
            raise
        self._forget(result.id)
        return output

    def on_task_end(
        self,
        task_id: str,
        reason: TaskEndedReason,
        events: EventsModel | None = None,
        error_message: str | None = None,
    ) -> None:
        """
        When task ends, this method must be called to delete the task representation from the orchestrator memory
        """
        with self._lock:
            computing_task = self._pop_computing_task(task_id)
        if computing_task is None:
            return
        print(f"terminating {computing_task}")
        self._forget(task_id)
        # TODO: monitoring does not support orchestrator scope tasks
        # bookkeeping and cleanup must not keep the observers from running
        if (
            TaskRegistry.task_scope(computing_task.kind) == "project"
            and computing_task.project_slug
        ):
            try:
                self.monitoring.close_process(task_id, events)
            except Exception as e:
                print(f"Could not close monitoring of task {task_id}: {e}")
        print(f"clean files {computing_task}")
        try:
            self._clean_temp_files(computing_task)
        except Exception as e:
            print(f"Could not clean temp files of task {task_id}: {e}")
        print(f"emit task _end {computing_task}")
        self._emit_task_end(
            TaskEndedEvent(
                computing_task=computing_task,
                reason=reason,
                events=events,
                error_message=error_message,
            )
        )

    @staticmethod
    def task_scope(task_name: TaskNames) -> TaskScope:
        task_class = cast(ActiveTiggerTask, celery_app.tasks[task_name])
        return task_class.scope

    @staticmethod
    def is_task_abortable(task_name: TaskNames) -> bool:
        task_class = cast(ActiveTiggerTask, celery_app.tasks[task_name])
        return isinstance(task_class, AbortableTask)

    def stop_task(self, computing_task: TaskComputing, kill: bool = False):
        """
        Stop a task; kill=True does not let a running task finish cleanly
        """
        task_id = computing_task.id
        abortable = TaskRegistry.is_task_abortable(computing_task.kind)
        # read before abort() overwrites the state; PENDING = not picked up by a worker
        started = celery_task_state(task_id) != "PENDING"

        if abortable:
            task = AbortableAsyncResult(task_id, app=celery_app)
            print(f"Aborting {task_id} {type(task).__name__}")
            # abort() is a fallback flag; revoke drops a task still in the queue
            task.abort()
        if abortable and not kill:
            celery_app.control.revoke(task_id)
        else:
            print(f"Revoke task {task_id}")
            celery_app.control.revoke(task_id, terminate=True, signal="SIGKILL")

        if abortable and started and not kill:
            # still using its files: ends when it sees the abort and calls back
            with self._lock:
                if task_id in self._computing_tasks:
                    self._computing_tasks[task_id].stopping = True
        else:
            # revoked or killed tasks never call back: end them here
            self.on_task_end(task_id, "stopped")

    # Stop one task by its id + project if appropriate
    def stop_task_by_id(self, task_id: str):
        computing_task = self.get_computing_task(task_id)

        if computing_task is None:
            # we don't raise here as it looks like the job has already been done
            print(f"Could not find task {task_id} in task_registry")
        else:
            self.stop_task(computing_task)

    def stop_user_tasks(
        self,
        username: str,
        only_project_slug: str | None = None,
        only_task_names: list[TaskNames] | None = None,
    ) -> None:
        """
        Stop all tasks created by a user with two options to restrict to project and/or kind
        """

        def should_stop_computing_task(ct: TaskComputing):
            return (
                ct.user == username
                and (only_project_slug is None or ct.project_slug == only_project_slug)
                and (only_task_names is None or ct.kind in only_task_names)
            )

        with self._lock:
            # find matching computing_tasks
            computing_tasks_to_stop: list[TaskComputing] = []
            for ct in self._computing_tasks.values():
                if should_stop_computing_task(ct):
                    computing_tasks_to_stop.append(ct)

        for ct in computing_tasks_to_stop:
            self.stop_task(ct)

    def stop_project_tasks(
        self, project_slug: str, username: str = "system", kill: bool = False
    ) -> None:
        """
        Stop every task of a project (deleted, cleaned or reset)
        """
        # copy: stop_process removes entries from the list
        for computing_task in self.project_computing_tasks(project_slug):
            self.stop_task(computing_task, kill=kill)

    def stop_all_tasks(self):
        """
        Stop every task
        """
        for ct in self.all_computing_tasks():
            self.stop_task(ct)

    # get computing_task object from its id, None if no longer tracked
    def get_computing_task(self, task_id: str) -> TaskComputing | None:
        with self._lock:
            return self._computing_tasks.get(task_id)

    def claim_task(self, task_id: str) -> TaskComputing | None:
        """
        Reserve a task for the callback processing its result. None if it is no
        longer tracked or already claimed: a callback delivered twice runs once.
        """
        with self._lock:
            computing_task = self._computing_tasks.get(task_id)
            if computing_task is not None and not computing_task.claimed:
                computing_task.claimed = True
                return computing_task
        if computing_task is None:
            # untracked (ended, or not restored): its record must not be restored later
            self._forget(task_id)
        return None

    def projects_with_running_tasks(self) -> set[str]:
        with self._lock:
            return set(
                computing_task.project_slug
                for computing_task in self._computing_tasks.values()
                if computing_task.project_slug is not None
            )

    def project_creation_ongoing_computing_tasks(
        self,
    ) -> set[str]:
        with self._lock:
            return set(
                (
                    ct.project_slug
                    for ct in self._computing_tasks.values()
                    if ct.kind == "create_project" and ct.project_slug
                )
            )

    def project_duplication_ongoing_computing_tasks(
        self,
    ) -> set[str]:
        with self._lock:
            return set(
                (
                    ct.project_slug
                    for ct in self._computing_tasks.values()
                    if ct.kind == "duplicate_project" and ct.project_slug
                )
            )

    def all_computing_tasks(self) -> Iterator[TaskComputing]:
        """Snapshot iterator over every task (both scopes)."""
        with self._lock:
            all_cts = list(self._computing_tasks.values())
        return iter(all_cts)

    def project_computing_tasks(
        self, project_slug: str, user: str | None = None, kinds: list[TaskNames] | None = None
    ) -> list[TaskComputing]:
        with self._lock:
            return [
                ct
                for ct in self._computing_tasks.values()
                if (not user or ct.user == user)
                and (not kinds or ct.kind in kinds)
                and ct.project_slug == project_slug
            ]

    def task_progress(self, task_id: str) -> TaskProgressState | None:
        r = AsyncResult(task_id, app=celery_app)
        if r.state == "PROGRESS":
            return r.info
        return None

    # ---------------- internals ----------------

    def _pop_computing_task(self, task_id: str) -> TaskComputing | None:
        """Caller must hold the lock (or accept the small race and tolerate
        a None return). Idempotent: a stop and a late callback can race."""
        if task_id in self._computing_tasks:
            return self._computing_tasks.pop(task_id, None)
        return None

    def _forget(self, task_id: str) -> None:
        """Drop the celery record: what celery still holds at a restart is unfinished"""
        try:
            forget_celery_task(task_id)
        except Exception as e:
            print(f"Could not forget celery task {task_id}: {e}")

    def _clean_temp_files(self, computing_task: TaskComputing):
        task_class = cast(ActiveTiggerTask, celery_app.tasks[computing_task.kind])
        # clean temp files
        if task_class.clean_temp_files:
            task_class.clean_temp_files(computing_task)

    # ---------------- subscription API ----------------

    def subscribe_task_end(self, observer: TaskEndObserver) -> None:
        """Register a hook fired after any task leaves the registry.

        Called with the registry lock NOT held, after state has been
        updated. Observers may call registry methods freely.
        """
        self._observers.append(observer)

    def _emit_task_end(self, event: TaskEndedEvent) -> None:
        """Fire observers, isolated from each other."""
        for observer in list(self._observers):
            try:
                observer(event)
            except Exception as e:
                print(f"TaskRegistry task-end observer failed: {e}")

    # ---------------- sync with celery ----------------

    def maybe_reconcile(self) -> None:
        """Cheap periodic sweep; call from the update loop."""
        if time.time() - self._last_reconcile < self._reconcile_interval:
            return
        self._last_reconcile = time.time()
        self._reconcile_tasks()

    def _reconcile_tasks(self) -> None:
        """
        End the tasks no callback will ever report: their worker is gone, or
        their callback never reached the API. A finished main task is judged
        by its chord callback: still held by a queue or a worker, it is alive;
        gone for longer than the retry window, only its result is lost.
        """
        if celery_app.conf.task_always_eager:
            return
        # waiting first: a task starting meanwhile is seen as active
        waiting = celery_waiting_tasks()
        active = celery_active_tasks()
        alive = waiting | active
        now = time.time()

        with self._lock:
            # a claimed task is held by its callback, however long that takes
            tracked = {
                ct.id: ct.callback_id for ct in self._computing_tasks.values() if not ct.claimed
            }
        # forget ids whose task left the registry meanwhile
        self._orphaned_since = {t: s for t, s in self._orphaned_since.items() if t in tracked}

        for task_id, callback_id in tracked.items():
            reason = (
                None
                if task_id in alive
                else self._lost_reason(celery_task_record(task_id), now, callback_id, alive)
            )
            if reason is None:
                self._orphaned_since.pop(task_id, None)
                continue
            if now - self._orphaned_since.setdefault(task_id, now) < self._reconcile_grace:
                continue

            del self._orphaned_since[task_id]
            computing_task = self.get_computing_task(task_id)
            print(f"LOST TASK — dropping {task_id}: {reason}. Investigate the workers/redis.")
            try:
                # a message held by a dead worker would be redelivered and run untracked
                discard_celery_task(task_id)
            except Exception as e:
                print(f"Could not discard celery task {task_id}: {e}")
            if computing_task is not None and computing_task.stopping:
                # the worker died before answering the stop
                self.on_task_end(task_id, "stopped")
            else:
                self.on_task_end(task_id, "lost", error_message=f"Task {task_id} lost ({reason})")

    @staticmethod
    def _lost_reason(
        record: dict, now: float, callback_id: str | None, alive: set[str]
    ) -> str | None:
        """
        Why a task no queue or worker holds is lost, None if it is not.
        Distinguishes the work lost (nothing ever completed it) from the
        callback lost (the task finished, but its result never reached the API).
        """
        state = record["status"]
        if state == PENDING:
            return "task lost: no queue or worker holds it"
        if state in (SUCCESS, FAILURE):
            # the chord callback may still be queued, running or between retries
            if callback_id is not None and callback_id in alive:
                return None

            done = record.get("date_done")
            if isinstance(done, str):
                done = datetime.fromisoformat(done)
            if done is None or now - done.timestamp() < callback_retry_window:
                return None
            return "callback lost: task finished, but its callback never reached the API"
        return (
            f"task lost: celery state {state}, but worker {record.get('worker')} no longer runs it"
        )
