"""system alerts

Revision ID: 8b2d4e6f1a37
Revises: 3c1f7a9e2b54
Created: 2026-12-01 05:00:00
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '8b2d4e6f1a37'
down_revision: str | None = '3c1f7a9e2b54'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        'system_alerts',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('key', sa.String(length=200), nullable=False),
        sa.Column('source', sa.String(length=20), nullable=False),
        sa.Column('title', sa.String(length=200), nullable=False),
        sa.Column('detail', sa.String(length=1000), nullable=True),
        sa.Column('severity', sa.String(length=20), nullable=False),
        sa.Column('state', sa.String(length=20), nullable=False),
        sa.Column('opened_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('closed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('url', sa.String(length=1000), nullable=True),
        sa.Column('acknowledged_by', sa.String(length=100), nullable=True),
        sa.Column('acknowledged_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('key'),
    )
    op.create_index(op.f('ix_system_alerts_source'), 'system_alerts', ['source'])
    op.create_index(op.f('ix_system_alerts_state'), 'system_alerts', ['state'])
    op.create_index(op.f('ix_system_alerts_opened_at'), 'system_alerts', ['opened_at'])


def downgrade() -> None:
    op.drop_index(op.f('ix_system_alerts_opened_at'), table_name='system_alerts')
    op.drop_index(op.f('ix_system_alerts_state'), table_name='system_alerts')
    op.drop_index(op.f('ix_system_alerts_source'), table_name='system_alerts')
    op.drop_table('system_alerts')
