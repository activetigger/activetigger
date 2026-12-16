"""Monitoring: energy and emissions columns (issue #86)

Revision ID: b3d1f0a86c2e
Revises: 7040cea742f4
Create Date: 2026-12-16

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b3d1f0a86c2e"
down_revision: Union[str, None] = "7040cea742f4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # values are filled from the events at the next API start
    op.add_column("monitoring", sa.Column("energy_kwh", sa.Float(), nullable=True))
    op.add_column("monitoring", sa.Column("emissions_kg", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("monitoring", "emissions_kg")
    op.drop_column("monitoring", "energy_kwh")
