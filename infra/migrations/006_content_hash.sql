-- Add content_hash for per-event duplicate detection
ALTER TABLE photos ADD COLUMN content_hash TEXT;

CREATE UNIQUE INDEX idx_photos_event_hash ON photos(event_id, content_hash)
    WHERE content_hash IS NOT NULL;
