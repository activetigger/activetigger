from datetime import datetime, timezone
from typing import Generic, TypeVar

from pydantic import BaseModel, Field

ProjectSlugGeneric = TypeVar("ProjectSlugGeneric", bound=str | None)


# Generic Task inputs
class TaskInputs(BaseModel, Generic[ProjectSlugGeneric]):
    project_slug: ProjectSlugGeneric
    user: str
    # default_factory: evaluated for each task, not once at import
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
