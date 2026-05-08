-- Rollback for migration 003
DROP TABLE IF EXISTS cluster_anchors;
ALTER TABLE faces DROP COLUMN IF EXISTS pose_yaw;
