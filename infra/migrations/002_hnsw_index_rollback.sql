-- Rollback for 002_hnsw_index.sql
-- Reverts HNSW indexes back to original IVFFlat on clusters.centroid

-- 1. Drop HNSW indexes added in 002
DROP INDEX IF EXISTS idx_clusters_centroid_hnsw;
DROP INDEX IF EXISTS idx_faces_embedding_hnsw;

-- 2. Recreate original IVFFlat index on clusters.centroid
--    lists=100 matches the value that was in your local DB before migration
CREATE INDEX idx_clusters_centroid ON clusters
    USING ivfflat (centroid vector_cosine_ops) WITH (lists = 100);
