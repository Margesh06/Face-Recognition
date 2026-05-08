-- Migration 002: Replace IVFFlat with HNSW on clusters.centroid
--
-- Why HNSW over IVFFlat:
--   - O(log n) query time vs O(√n) for IVFFlat — critical when clusters exceed 100K
--   - No VACUUM needed to activate (IVFFlat requires 3× nlists rows before it kicks in)
--   - No probes tuning — ef_search controls recall/speed tradeoff at query time
--
-- Requires: pgvector >= 0.5.0 (HNSW support); pin to 0.8.0 in requirements.txt
--
-- Run on a live system:
--   CREATE INDEX is non-blocking by default in PostgreSQL (table remains readable).
--   DROP INDEX acquires AccessShareLock briefly — run during low-traffic window.

-- 1. Drop old IVFFlat index on clusters.centroid
DROP INDEX IF EXISTS idx_clusters_centroid;

-- 2. Create HNSW index on clusters.centroid (cosine distance)
--    m=16: graph connectivity (higher = better recall, more memory)
--    ef_construction=64: build-time search depth (higher = better index quality, slower build)
--    These are conservative defaults; raise m to 32 for >500K clusters.
CREATE INDEX idx_clusters_centroid_hnsw ON clusters
    USING hnsw (centroid vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 3. face-level embedding HNSW removed — no query currently uses it.
--    All ANN searches target clusters.centroid or cluster_anchors.embedding.
--    Add back when face-to-face search is implemented.
