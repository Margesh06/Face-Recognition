-- Rollback for migration 005

DROP INDEX CONCURRENTLY IF EXISTS idx_faces_event_unassigned;
DROP INDEX CONCURRENTLY IF EXISTS idx_faces_event_quality;
DROP INDEX CONCURRENTLY IF EXISTS idx_faces_event_hq_assigned;
DROP INDEX CONCURRENTLY IF EXISTS idx_faces_photo_cluster;
DROP INDEX CONCURRENTLY IF EXISTS idx_merges_winner_uncompacted;
DROP INDEX CONCURRENTLY IF EXISTS idx_merges_loser_uncompacted;
