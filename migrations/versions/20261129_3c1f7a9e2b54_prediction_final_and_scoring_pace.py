"""prediction final and scoring pace

Revision ID: 3c1f7a9e2b54
Revises: eea5896e7642
Created: 2026-11-29 01:30:00
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '3c1f7a9e2b54'
down_revision: str | None = 'eea5896e7642'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Every prediction so far is final: the phone's, and score-hours' (it scored ended hours only).
    op.add_column('predictions', sa.Column('final', sa.Boolean(), server_default=sa.true(), nullable=False))
    op.add_column('enrollments', sa.Column('scoring_pace_minutes', sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column('enrollments', 'scoring_pace_minutes')
    op.drop_column('predictions', 'final')
