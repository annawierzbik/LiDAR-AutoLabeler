"""Detector model in sessions and jobs; the model is part of an assisted session's key (docs/adr/0040)

upgrade:
* `sessions.model`, `jobs.model` (String(64), NULL for manual sessions and jobs without a model);
* every assisted session gets the model that generated it: the registry entry whose recorded hashes
  equal the session's `detector` record (`document.detector`, written from the cache metadata); a
  session with no record, or with hashes of no entry, gets "unknown". The model is also written into
  the document. The hashes are frozen here (a migration must not depend on a later registry file);
* keys `..._assisted` become `..._assisted_<model>`; the foreign keys of session_frames,
  session_history and session_events get ON UPDATE CASCADE for that; `jobs.session_key` and the
  `session_key` in `jobs.result` (what a tab reads) follow; `jobs.model` is filled from the job's
  session.
downgrade: keys back to `..._assisted`, model columns and document field dropped, the foreign keys
without ON UPDATE CASCADE. If two sessions would get the same key (the same sequence opened with two
models), the downgrade stops with the list of keys and changes nothing.

Revision ID: 0006
Revises: 0005
"""
import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

# detection/registry.yaml as of this migration: model id -> (detector_config_hash, checkpoint_hash)
MODELS = {
    "pointpillars": ("e39199f912022cf9", "15ffe9d9c348af93"),
    "pointpillars_clean": ("1325212f227d204d", "8a36afd446665503"),
    "second": ("d846e512b2a7db8d", "e779f35c764e0b5e"),
    "pv_rcnn": ("e776473b341d2696", "e1b321e093223f2f"),
    "voxel_rcnn_car": ("e7ccc8e4cc4caa96", "3543eb1ac7d94506"),
    "pointpillars_nuscenes": ("1325212f227d204d", "e745f3304e02dada"),
}
UNKNOWN = "unknown"
CHILDREN = ("session_frames", "session_history", "session_events")


class DowngradeRefused(RuntimeError):
    pass


def _foreign_keys(on_update: str | None) -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    for table in CHILDREN:
        for fk in insp.get_foreign_keys(table):
            if fk["referred_table"] == "sessions":
                op.drop_constraint(fk["name"], table, type_="foreignkey")
        op.create_foreign_key(f"{table}_session_key_fkey", table, "sessions", ["session_key"], ["key"],
                              ondelete="CASCADE", onupdate=on_update)


def upgrade() -> None:
    op.add_column("sessions", sa.Column("model", sa.String(64), nullable=True))
    op.add_column("jobs", sa.Column("model", sa.String(64), nullable=True))
    _foreign_keys("CASCADE")
    values = ", ".join(f"('{m}', '{c}', '{k}')" for m, (c, k) in MODELS.items())
    op.execute(f"""
        UPDATE sessions AS s
           SET model = COALESCE(r.model, '{UNKNOWN}')
          FROM sessions AS s2
          LEFT JOIN (VALUES {values}) AS r(model, cfg, ckpt)
            ON s2.document -> 'detector' ->> 'detector_config_hash' = r.cfg
           AND s2.document -> 'detector' ->> 'checkpoint_hash' = r.ckpt
         WHERE s.key = s2.key AND s.document ->> 'mode' = 'assisted'
    """)
    op.execute("""
        UPDATE sessions SET document = document || jsonb_build_object('model', model) WHERE model IS NOT NULL
    """)
    # keys: jobs first (they hold no foreign key), then the sessions (children follow by ON UPDATE CASCADE)
    op.execute("""
        CREATE TEMPORARY TABLE lal_0006_keys ON COMMIT DROP AS
        SELECT key AS old_key, key || '_' || model AS new_key, model FROM sessions
         WHERE model IS NOT NULL AND key LIKE '%\\_assisted' ESCAPE '\\'
    """)
    op.execute("""
        UPDATE jobs AS j SET session_key = k.new_key FROM lal_0006_keys AS k WHERE j.session_key = k.old_key
    """)
    op.execute("""
        UPDATE jobs AS j SET result = jsonb_set(j.result, '{session_key}', to_jsonb(k.new_key))
          FROM lal_0006_keys AS k WHERE j.result ->> 'session_key' = k.old_key
    """)
    op.execute("UPDATE sessions AS s SET key = k.new_key FROM lal_0006_keys AS k WHERE s.key = k.old_key")
    op.execute("""
        UPDATE jobs AS j SET model = s.model FROM sessions AS s
         WHERE s.key = j.result ->> 'session_key' AND s.model IS NOT NULL
    """)
    op.execute("DROP TABLE IF EXISTS lal_0006_keys")


def downgrade() -> None:
    bind = op.get_bind()
    strip = "left(key, length(key) - length(model) - 1)"
    suffix = "key LIKE '%\\_assisted\\_' || replace(model, '_', '\\_') ESCAPE '\\'"
    clashes = bind.execute(sa.text(f"""
        SELECT old_key, array_agg(key ORDER BY key) FROM (
            SELECT key, CASE WHEN model IS NOT NULL AND {suffix} THEN {strip} ELSE key END AS old_key FROM sessions
        ) AS t GROUP BY old_key HAVING count(*) > 1 ORDER BY old_key
    """)).all()
    if clashes:
        lines = "; ".join(f"{old}: {', '.join(keys)}" for old, keys in clashes)
        raise DowngradeRefused(
            "downgrade 0006 refused: these sessions of the same sequence with different models would get the "
            f"same key without the model ({lines}). Delete or export one of each group first; nothing was changed.")
    op.execute(f"""
        CREATE TEMPORARY TABLE lal_0006_keys ON COMMIT DROP AS
        SELECT key AS new_key, {strip} AS old_key FROM sessions WHERE model IS NOT NULL AND {suffix}
    """)
    op.execute("""
        UPDATE jobs AS j SET session_key = k.old_key FROM lal_0006_keys AS k WHERE j.session_key = k.new_key
    """)
    op.execute("""
        UPDATE jobs AS j SET result = jsonb_set(j.result, '{session_key}', to_jsonb(k.old_key))
          FROM lal_0006_keys AS k WHERE j.result ->> 'session_key' = k.new_key
    """)
    op.execute("UPDATE sessions AS s SET key = k.old_key FROM lal_0006_keys AS k WHERE s.key = k.new_key")
    op.execute("DROP TABLE IF EXISTS lal_0006_keys")
    op.execute("UPDATE sessions SET document = document - 'model' WHERE document ? 'model'")
    _foreign_keys(None)
    op.drop_column("jobs", "model")
    op.drop_column("sessions", "model")
