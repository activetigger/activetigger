import os

from celery import Celery

from task_manager.config import redis_url, visibility_timeout

celery_app = Celery("activetigger", broker=redis_url, backend=redis_url)


# Task discovery: automatically discover tasks in the "tasks" folder
tasks_path = os.path.join(os.path.dirname(__file__), "tasks")
tasks_files = [
    f"task_manager.tasks.{f}"
    for f in os.listdir(tasks_path)
    if os.path.isfile(os.path.join(tasks_path, f))
]
celery_app.autodiscover_tasks(tasks_files)

# Optional configuration, see the application user guide.
celery_app.conf.update(
    task_default_queue="CPU",
    result_expires=24 * 3600,
    # STARTED state: lets the API tell a queued task from a running one
    task_track_started=True,
    # records also carry name, kwargs and worker: the API rebuilds its registry from them
    result_extended=True,
    # a task reserved longer than this is redelivered and would run twice
    broker_transport_options={"visibility_timeout": visibility_timeout},
    # reserve one task per process, the rest stay in the queue
    worker_prefetch_multiplier=1,
)

if __name__ == "__main__":
    celery_app.start()
