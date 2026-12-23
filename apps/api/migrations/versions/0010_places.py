"""administrative places and their borders (PL02, docs/BUILD_SPEC.md section 16)

Revision ID: 0010
Revises: 0009

Checks before it creates, like the earlier revisions, because init_db's create_all makes the same tables on dev
databases. Shapes are files under WORLDSTORE_ROOT/boundaries/; downgrade drops the tables and leaves the files.
"""
import sqlalchemy as sa
from alembic import op

revision = '0010'
down_revision = '0009'
branch_labels = None
depends_on = None


def upgrade() -> None:
    present = set(sa.inspect(op.get_bind()).get_table_names())
    if "boundary_sources" not in present:
        op.create_table(
            "boundary_sources",
            sa.Column("id", sa.String(length=64), primary_key=True),
            sa.Column("name", sa.String(length=200), nullable=False),
            sa.Column("url", sa.Text(), nullable=False),
            sa.Column("licence", sa.Text(), nullable=False),
            sa.Column("attribution", sa.Text(), nullable=False),
            sa.Column("year", sa.Integer(), nullable=True),
            sa.Column("retrieved_at", sa.String(length=40), nullable=False),
        )
    if "places" not in present:
        op.create_table(
            "places",
            sa.Column("id", sa.String(length=170), primary_key=True),
            sa.Column("name", sa.Text(), nullable=False),
            sa.Column("system", sa.String(length=16), nullable=False),
            sa.Column("level", sa.Integer(), nullable=True),
            sa.Column("country", sa.String(length=3), nullable=False),
            sa.Column("source_id", sa.String(length=64), sa.ForeignKey("boundary_sources.id"), nullable=False),
            sa.Column("valid_from", sa.String(length=32), nullable=True),
            sa.Column("valid_to", sa.String(length=32), nullable=True),
            sa.Column("min_lat", sa.Float(), nullable=False),
            sa.Column("max_lat", sa.Float(), nullable=False),
            sa.Column("min_lon", sa.Float(), nullable=False),
            sa.Column("max_lon", sa.Float(), nullable=False),
            sa.Column("geometry_path", sa.String(length=500), nullable=False),
        )
        op.create_index("ix_places_bbox", "places", ["min_lat", "max_lat", "min_lon", "max_lon"])
        op.create_index("ix_places_country_level", "places", ["country", "level"])
        op.create_index("ix_places_source_id", "places", ["source_id"])
    if "place_relations" not in present:
        op.create_table(
            "place_relations",
            sa.Column("child_id", sa.String(length=170), sa.ForeignKey("places.id"), primary_key=True),
            sa.Column("parent_id", sa.String(length=170), sa.ForeignKey("places.id"), primary_key=True),
            sa.Column("kind", sa.String(length=16), nullable=False),
            sa.Column("overlap_fraction", sa.Float(), nullable=False),
            sa.Column("source_id", sa.String(length=64), nullable=False),
        )
        op.create_index("ix_place_relations_parent_id", "place_relations", ["parent_id"])


def downgrade() -> None:
    for table in ("place_relations", "places", "boundary_sources"):
        op.drop_table(table)
