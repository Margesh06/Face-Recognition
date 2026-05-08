-- Rollback 004: drop cluster_merges table and canonical_faces view

BEGIN;
DROP VIEW  IF EXISTS canonical_faces;
DROP TABLE IF EXISTS cluster_merges CASCADE;
COMMIT;
