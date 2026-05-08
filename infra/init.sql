-- Enable extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ── Events ───────────────────────────────────────────────────────────────────
CREATE TABLE events (
    id         UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    slug       TEXT NOT NULL UNIQUE,
    name       TEXT NOT NULL,
    owner_id   UUID,
    status     TEXT NOT NULL DEFAULT 'active',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_events_slug  ON events(slug);
CREATE INDEX idx_events_owner ON events(owner_id);

-- ── Photos ───────────────────────────────────────────────────────────────────
CREATE TABLE photos (
    id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    event_id      UUID NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    s3_key        TEXT NOT NULL UNIQUE,
    s3_thumb_key  TEXT,
    content_hash  TEXT,
    original_name TEXT,
    file_size     BIGINT,
    width         INT,
    height        INT,
    taken_at      TIMESTAMPTZ,
    status        TEXT NOT NULL DEFAULT 'pending',
    face_count    INT NOT NULL DEFAULT 0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_photos_event  ON photos(event_id);
CREATE INDEX idx_photos_status ON photos(status);
CREATE UNIQUE INDEX idx_photos_event_hash ON photos(event_id, content_hash)
    WHERE content_hash IS NOT NULL;

-- ── Clusters ─────────────────────────────────────────────────────────────────
-- One cluster = one person identity, global across all events.
-- cluster_id is the stable handle you pass to the frontend.
CREATE TABLE clusters (
    id                    UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    display_name          TEXT,           -- user-assigned label e.g. "Priya"
    representative_s3_key TEXT,           -- best face crop for avatar
    centroid              vector(512) NOT NULL,
    face_count            INT NOT NULL DEFAULT 0,
    event_count           INT NOT NULL DEFAULT 0,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- lists = 200 → tuned for ~50k clusters; probes set per-query via pgvector_probes config
CREATE INDEX idx_clusters_centroid ON clusters
    USING ivfflat (centroid vector_cosine_ops) WITH (lists = 200);

-- ── Faces ─────────────────────────────────────────────────────────────────────
-- One row per detected face.
-- Carries event_id directly (denormalised) so the gallery query is one index lookup:
--   SELECT DISTINCT photo_id FROM faces
--   WHERE cluster_id = $1
--   ORDER BY event_id, photo.taken_at
CREATE TABLE faces (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    photo_id        UUID NOT NULL REFERENCES photos(id)   ON DELETE CASCADE,
    event_id        UUID NOT NULL REFERENCES events(id)   ON DELETE CASCADE,
    cluster_id      UUID          REFERENCES clusters(id) ON DELETE SET NULL,
    bbox_x          FLOAT NOT NULL,
    bbox_y          FLOAT NOT NULL,
    bbox_w          FLOAT NOT NULL,
    bbox_h          FLOAT NOT NULL,
    detection_score FLOAT NOT NULL,
    embedding       vector(512) NOT NULL,
    is_low_quality  BOOLEAN NOT NULL DEFAULT FALSE,
    age_estimate    FLOAT,
    gender_estimate TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_faces_photo          ON faces(photo_id);
CREATE INDEX idx_faces_event          ON faces(event_id);
CREATE INDEX idx_faces_cluster        ON faces(cluster_id);
CREATE INDEX idx_faces_cluster_event  ON faces(cluster_id, event_id);  -- gallery query
-- Note: face-level embedding IVFFlat index removed; ANN search targets cluster centroids only.

-- ── Triggers ──────────────────────────────────────────────────────────────────
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN NEW.updated_at = NOW(); RETURN NEW; END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_events_updated_at   BEFORE UPDATE ON events   FOR EACH ROW EXECUTE FUNCTION update_updated_at();
CREATE TRIGGER trg_photos_updated_at   BEFORE UPDATE ON photos   FOR EACH ROW EXECUTE FUNCTION update_updated_at();
CREATE TRIGGER trg_clusters_updated_at BEFORE UPDATE ON clusters FOR EACH ROW EXECUTE FUNCTION update_updated_at();
