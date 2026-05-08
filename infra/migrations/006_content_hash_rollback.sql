DROP INDEX IF EXISTS idx_photos_event_hash;
ALTER TABLE photos DROP COLUMN IF EXISTS content_hash;
