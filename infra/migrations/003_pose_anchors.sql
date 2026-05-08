-- Migration 003: pose_yaw on faces + cluster_anchors table for multi-vector identity
-- Requires: pgvector extension (already present), update_updated_at() trigger function (from init.sql)

-- 1. Add pose_yaw to faces (nullable — NULL = extracted before this migration)
ALTER TABLE faces ADD COLUMN IF NOT EXISTS pose_yaw FLOAT;

-- 2. Multi-anchor table: one best-quality embedding per (cluster, pose_type)
--    pose_type buckets:
--      'frontal'      — |yaw| <= 30°
--      'left_profile' — yaw < -30°
--      'right_profile'— yaw > 30°
--    UNIQUE(cluster_id, pose_type): only one anchor per pose bucket per person
CREATE TABLE IF NOT EXISTS cluster_anchors (
    id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    cluster_id    UUID NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
    pose_type     TEXT NOT NULL CHECK (pose_type IN ('frontal', 'left_profile', 'right_profile')),
    embedding     vector(512) NOT NULL,
    quality_score FLOAT NOT NULL DEFAULT 0.0,  -- detection * frontality * blur_norm; replaced only if incoming > stored
    face_count    INT  NOT NULL DEFAULT 1,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (cluster_id, pose_type)
);

-- 3. HNSW index on cluster_anchors.embedding — same settings as clusters index
CREATE INDEX idx_cluster_anchors_embedding_hnsw ON cluster_anchors
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 4. FK index for ON DELETE CASCADE lookups
CREATE INDEX idx_cluster_anchors_cluster_id ON cluster_anchors(cluster_id);

-- 5. Auto-update updated_at (reuses trigger function from init.sql)
CREATE TRIGGER trg_cluster_anchors_updated_at
    BEFORE UPDATE ON cluster_anchors
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();

-- 6. Transfer ownership to the app user so no separate GRANT is needed
--    (avoids "permission denied" when migrations run as a different OS user)
ALTER TABLE cluster_anchors OWNER TO photocluster;
