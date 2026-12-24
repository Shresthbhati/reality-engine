"""how good a site anchor is and where it came from (PL08, docs/BUILD_SPEC.md section 16)

Revision ID: 0011
Revises: 0010

Old anchors were typed in by a user with no stated accuracy: accuracy_m stays NULL, source becomes "manual".
Checks before it adds, like the earlier revisions, because init_db's create_all makes the same columns on dev databases.
"""
import sqlalchemy as sa
from alembic import op

revision = '0011'
down_revision = '0010'
branch_labels = None
depends_on = None


def upgrade() -> None:
    have = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("site_anchors")}
    if "accuracy_m" not in have:
        op.add_column("site_anchors", sa.Column("accuracy_m", sa.Float(), nullable=True))
    if "source" not in have:
        op.add_column("site_anchors", sa.Column("source", sa.String(length=16), nullable=True, server_default="manual"))


def downgrade() -> None:
    with op.batch_alter_table("site_anchors") as batch_op:
        batch_op.drop_column("source")
        batch_op.drop_column("accuracy_m")
