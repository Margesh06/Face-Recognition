-- Migration 004: cluster_merges — soft merge table for reversible cluster corrections
--
-- Instead of directly updating face.cluster_id (irreversible), local_merge_check()
-- writes to this table. Face rows keep their original cluster_id. The canonical_faces
-- view resolves the final identity through the merge map.
--
-- Compaction: nightly_recluster_event materialises confirmed merges (>1 hour old)
-- into face.cluster_id and marks is_compacted=TRUE. Rollback before compaction:
-- just DELETE the row — faces snap back instantly.

BEGIN;

CREATE TABLE IF NOT EXISTS cluster_merges (
    id           UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    loser_id     UUID        NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
    winner_id    UUID        NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
    similarity   FLOAT       NOT NULL,
    reason       TEXT        NOT NULL CHECK (reason IN ('local_refine', 'nightly_batch', 'manual')),
    merged_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_compacted BOOLEAN     NOT NULL DEFAULT FALSE,
    UNIQUE (loser_id)   -- a cluster can only be merged into one winner
);

CREATE INDEX IF NOT EXISTS idx_cluster_merges_winner      ON cluster_merges(winner_id);
CREATE INDEX IF NOT EXISTS idx_cluster_merges_uncompacted ON cluster_merges(winner_id)
    WHERE is_compacted = FALSE;

-- canonical_faces view: resolves each face's effective cluster_id through the merge map.
-- Used by gallery and search queries during the soft-merge window (before compaction).
-- Single-hop only — no cycles possible because of UNIQUE(loser_id).
CREATE OR REPLACE VIEW canonical_faces AS
SELECT
    f.id,
    f.photo_id,
    f.event_id,
    f.cluster_id                                    AS raw_cluster_id,
    COALESCE(cm.winner_id, f.cluster_id)            AS canonical_cluster_id,
    f.detection_score,
    f.embedding,
    f.is_low_quality,
    f.blur_score,
    f.brightness,
    f.age_estimate,
    f.gender_estimate,
    f.pose_yaw,
    f.created_at
FROM faces f
LEFT JOIN cluster_merges cm
    ON cm.loser_id = f.cluster_id
   AND cm.is_compacted = FALSE;

COMMIT;
