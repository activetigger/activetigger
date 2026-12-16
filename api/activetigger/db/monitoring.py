from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from sqlalchemy import ColumnElement, distinct, func
from sqlalchemy.orm import Session as SessionType
from sqlalchemy.orm import sessionmaker

from activetigger.db.models import NOT_RENAME, Annotations, Logs, Monitoring

UsageGroup = Literal["kind", "user_name", "project_slug"]


def extract_emissions(events: Any) -> tuple[float | None, float | None]:
    """
    (energy_kwh, emissions_kg) from the events of a process, None when not measured
    """
    entry = events.get("emissions") if isinstance(events, dict) else None
    if not isinstance(entry, dict) or entry.get("available") != "true":
        return None, None
    try:
        return float(entry.get("energy_kwh") or 0.0), float(entry.get("emissions_kg") or 0.0)
    except (TypeError, ValueError):
        return None, None


class MonitoringService:
    Session: sessionmaker[SessionType]

    def __init__(self, sessionmaker: sessionmaker[SessionType]):
        self.Session = sessionmaker

    def add_process(
        self,
        process_name: str,
        kind: str,
        parameters: dict = {},
        events: dict = {},
        project_slug: str | None = None,
        user_name: str | None = None,
    ):
        """
        Add a new process monitoring entry.
        status: running, stopped, error
        details: additional information about the process
        """
        session = self.Session()
        process = Monitoring(
            process_name=process_name,
            kind=kind,
            time=datetime.now(timezone.utc),
            parameters=parameters,
            events=events,
            project_slug=project_slug,
            user_name=user_name,
            duration=None,
        )
        session.add(process)
        session.commit()
        session.close()

    def get_element_by_process(self, process_name: str) -> Monitoring | None:
        """
        Get the latest monitoring entry for a given process name.
        """
        session = self.Session()
        element = (
            session.query(Monitoring)
            .filter(Monitoring.process_name == process_name)
            .order_by(Monitoring.time.desc())
            .first()
        )
        session.close()
        return element

    def update_process(
        self,
        process_name: str,
        events: dict | None = None,
        parameters: dict | None = None,
        duration: float | None = None,
        energy_kwh: float | None = None,
        emissions_kg: float | None = None,
    ):
        """
        Update the latest monitoring entry for a given process name.
        """
        session = self.Session()

        process = (
            session.query(Monitoring)
            .filter(Monitoring.process_name == process_name)
            .order_by(Monitoring.time.desc())
            .first()
        )

        if process:
            if events is not None:
                process.events = events
            if parameters is not None:
                process.parameters = parameters
            if duration is not None:
                process.duration = duration
            if energy_kwh is not None:
                process.energy_kwh = energy_kwh
            if emissions_kg is not None:
                process.emissions_kg = emissions_kg
            session.commit()
        session.close()

    def backfill_emissions(self) -> None:
        """
        Fill the energy/emissions columns from the events of older processes.
        """
        with self.Session() as session:
            processes = (
                session.query(Monitoring)
                .filter(Monitoring.duration.isnot(None), Monitoring.emissions_kg.is_(None))
                .all()
            )
            for process in processes:
                energy_kwh, emissions_kg = extract_emissions(process.events)
                if emissions_kg is not None:
                    process.energy_kwh = energy_kwh
                    process.emissions_kg = emissions_kg
            session.commit()

    def get_usage(self, group_by: UsageGroup, username: str | None = None) -> list[dict[str, Any]]:
        """
        Completed processes aggregated by kind, user or project: count, duration,
        measured energy and emissions (n_measured = processes with a measure).
        """
        column = getattr(Monitoring, group_by)
        filters: list[ColumnElement[bool]] = [Monitoring.duration.isnot(None)]
        if username is not None:
            filters.append(Monitoring.user_name == username)
        with self.Session() as session:
            rows = (
                session.query(
                    column,
                    func.count(Monitoring.id),
                    func.coalesce(func.sum(Monitoring.duration), 0.0),
                    func.count(Monitoring.emissions_kg),
                    func.coalesce(func.sum(Monitoring.energy_kwh), 0.0),
                    func.coalesce(func.sum(Monitoring.emissions_kg), 0.0),
                )
                .filter(*filters)
                .group_by(column)
                .order_by(func.sum(Monitoring.duration).desc())
                .all()
            )
        return [
            {
                "key": row[0] or "",
                "n": int(row[1]),
                "duration": float(row[2]),
                "n_measured": int(row[3]),
                "energy_kwh": float(row[4]),
                "emissions_kg": float(row[5]),
            }
            for row in rows
        ]

    def get_completed_processes(
        self, kind: str, username: str | None, limit: int = 100
    ) -> list[Monitoring]:
        """
        Get completed processes of a given kind (duration is not None)
        - for all users
        - for a specific user
        """
        session = self.Session()
        filters: list[ColumnElement[bool]] = [Monitoring.duration.isnot(None)]
        if kind != "all":
            filters.append(Monitoring.kind == kind)
        if username is not None:
            filters.append(Monitoring.user_name == username)
        processes = (
            session.query(Monitoring)
            .filter(*filters)
            .order_by(Monitoring.time.desc())
            .limit(limit)
            .all()
        )
        session.close()
        return processes

    def get_hourly_activity_counts(
        self, days: int = 7, user_name: str | None = None
    ) -> tuple[dict[datetime, int], dict[datetime, int]]:
        """
        Aggregated hourly counts over the last `days` days, computed in SQL so the
        result set is bounded by ~(days * 24) rows instead of every annotation/log row.

        Returns (annotations_by_hour, distinct_users_by_hour). Hours are UTC,
        aligned on the hour start. If `user_name` is given, annotation counts are
        restricted to that user and distinct_users_by_hour is empty.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        session = self.Session()
        try:
            dialect = session.bind.dialect.name if session.bind is not None else ""

            # Build a portable hour-bucket expression.
            # Postgres: date_trunc returns a timestamp; SQLite has no date_trunc,
            # so we use strftime which returns a 'YYYY-MM-DD HH' text token.
            if dialect == "postgresql":
                hour_ann = func.date_trunc("hour", Annotations.time)
                hour_log = func.date_trunc("hour", Logs.time)
            else:
                hour_ann = func.strftime("%Y-%m-%d %H", Annotations.time)
                hour_log = func.strftime("%Y-%m-%d %H", Logs.time)

            annotations_query = session.query(hour_ann.label("h"), func.count().label("c")).filter(
                Annotations.time >= cutoff, NOT_RENAME
            )
            if user_name is not None:
                annotations_query = annotations_query.filter(Annotations.user_name == user_name)
            annotations_rows = annotations_query.group_by(hour_ann).all()
            if user_name is None:
                logs_rows = (
                    session.query(
                        hour_log.label("h"),
                        func.count(distinct(Logs.user_name)).label("c"),
                    )
                    .filter(Logs.time >= cutoff)
                    .group_by(hour_log)
                    .all()
                )
            else:
                logs_rows = []
        finally:
            session.close()

        def to_utc_hour(h) -> datetime:
            if isinstance(h, str):
                # SQLite path: 'YYYY-MM-DD HH'
                dt = datetime.strptime(h, "%Y-%m-%d %H")
            else:
                dt = h
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)

        annotations_by_hour = {to_utc_hour(h): int(c) for h, c in annotations_rows}
        users_by_hour = {to_utc_hour(h): int(c) for h, c in logs_rows}
        return annotations_by_hour, users_by_hour
