"""patient archive

Revision ID: 5e9a2c7d4b18
Revises: 8b2d4e6f1a37
Created: 2026-12-03 20:00:00
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '5e9a2c7d4b18'
down_revision: str | None = '8b2d4e6f1a37'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('patients', sa.Column('archived_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('patients', sa.Column('archived_by', sa.String(length=128), nullable=True))
    op.add_column('patients', sa.Column('restored_at', sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column('patients', 'restored_at')
    op.drop_column('patients', 'archived_by')
    op.drop_column('patients', 'archived_at')
