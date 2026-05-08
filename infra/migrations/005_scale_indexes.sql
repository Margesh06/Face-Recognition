-- Migration 005: Add indexes to support 1 lakh+ photos without full table scans.
-- All indexes use CONCURRENTLY so they do not lock tables in production.
-- Run this migration OUTSIDE a transaction block (psql -c or via a dedicated script).

-- Most critical: covers main cluster_and_assign query
-- (unassigned HQ faces, ordered by detection_score)
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_faces_event_unassigned
  ON faces (event_id, detection_score)
  WHERE cluster_id IS NULL;

-- For LQ quality split query in cluster_and_assign
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_faces_event_quality
  ON faces (event_id, is_low_quality);

-- For nightly recluster query (HQ faces with cluster assigned)
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_faces_event_hq_assigned
  ON faces (event_id)
  WHERE is_low_quality = FALSE AND cluster_id IS NOT NULL;

-- For photo-to-clusters resolution in gallery (_photo_to_out)
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_faces_photo_cluster
  ON faces (photo_id, cluster_id)
  WHERE cluster_id IS NOT NULL;

-- For uncompacted soft-merge lookups (gallery canonical resolution)
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_merges_winner_uncompacted
  ON cluster_merges (winner_id)
  WHERE is_compacted = FALSE;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_merges_loser_uncompacted
  ON cluster_merges (loser_id)
  WHERE is_compacted = FALSE;
