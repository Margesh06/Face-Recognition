# PhotoCluster — Production Face Clustering System

Production-grade system to automatically cluster 800,000+ photos by face identity across events, built on InsightFace (ArcFace), FAISS, PostgreSQL/pgvector, Celery, and FastAPI.

---

## Architecture

```
Upload → S3 → Redis Queue → Celery Workers → InsightFace extraction
                                                 → pgvector storage
                                                 → FAISS index
                                             → DBSCAN clustering (per event)
                                             → Cross-event person merging
                                             → PostgreSQL (persons, clusters)
                                             → FastAPI gallery endpoints
```

### Key design decisions

**InsightFace buffalo_l (ArcFace R100)**
Best open-source face recognition model. Produces 512-dim L2-normalised embeddings. Accuracy ≈ 99.7% on LFW. Runs on GPU via ONNX Runtime.

**Two-stage clustering**
1. Within-event DBSCAN: groups similar faces in one event into Cluster rows.
2. Cross-event person merge: compares cluster centroids to existing Person centroids. Faces of the same person across 100 different events collapse to one Person row.

**FAISS IVFFlat index**
Approximate nearest-neighbour search across 800k+ embeddings in milliseconds. Rebuilt nightly for optimal IVF training. Persisted to disk so workers share the same index.

**pgvector as ground truth**
All embeddings stored in PostgreSQL with the vector column type. FAISS is a fast cache; pgvector is the authoritative store used for cluster centroid queries and exact searches.

**event_slug as primary key for uploads**
Each event has a URL-safe slug (e.g. `wedding-sharma-2024`). Photos are stored at `s3://bucket/events/{slug}/{hash[0:2]}/{hash[2:4]}/{photo_id}.jpg`. Gallery API endpoints use the slug directly.

---

## Quick start

```bash
# 1. Clone and configure
cp .env.example .env
# Edit: POSTGRES_PASSWORD, S3_BUCKET, AWS_*, SECRET_KEY

# 2. Start all services
docker compose up -d

# 3. Import existing 8 lakh photos (already on S3)
python scripts/bulk_import.py \
  --s3-prefix "events/archive/" \
  --event-slug "archive-2024" \
  --workers 16

# 4. Monitor
open http://localhost:5555  # Flower (Celery tasks)

# 5. Query the API
curl http://localhost:8000/api/v1/events/archive-2024/gallery
curl http://localhost:8000/api/v1/events/archive-2024/persons
```

---

## API Reference

### Upload photos for an event
```
POST /api/v1/events/{slug}/photos
Content-Type: multipart/form-data
Body: files[] (up to 500 files per request)
```

### Event gallery
```
GET /api/v1/events/{slug}/gallery?page=1&page_size=50
```
Returns paginated photos with presigned S3 URLs (valid 1 hour).

### All persons in an event
```
GET /api/v1/events/{slug}/persons
```
Returns persons with face thumbnails and photo counts.

### Photos of a person (cross-event)
```
GET /api/v1/persons/{person_id}/photos
```
All photos where this person appears, across all events.

### Photos of a person in one event
```
GET /api/v1/events/{slug}/persons/{person_id}/photos
```

### Label a person
```
POST /api/v1/persons/{person_id}/name
{"display_name": "Priya Sharma"}
```

### Re-trigger processing
```
POST /api/v1/admin/reprocess/{event_slug}
```

---

## Tuning for 8 lakh photos

### DBSCAN eps (clustering threshold)
`dbscan_eps = 0.35` means two faces within cosine distance 0.35 are in the same cluster.
- Too low (0.20): same person across different lighting → different clusters
- Too high (0.50): different people merge into one cluster
- Sweet spot: 0.30–0.40 for indoor event photos

### Cluster merge threshold
`cluster_merge_threshold = 0.30` for cross-event person merging (cosine similarity ≥ 0.70).
- Conservative (0.20): more person rows, fewer false merges
- Aggressive (0.40): fewer persons, higher false merge risk

### FAISS nlist and nprobe
For 800k embeddings:
- `nlist = 512` (≈ sqrt(800k) ≈ 894; power of 2 is faster)
- `nprobe = 32–64` (higher = more accurate, slower)
- Training requires `nlist × 39 = 19,968` minimum embeddings

### GPU workers
Each extraction worker can process ~5–10 photos/second on an A10G (ArcFace R100).
For 800k photos: ~22–45 hours on 1 GPU. Scale to 4 GPUs for 6–11 hours.

### Database indexes
The IVFFlat pgvector index (in init.sql) accelerates centroid similarity searches.
Rebuild after bulk import:
```sql
REINDEX INDEX idx_faces_embedding;
```

---

## Scaling to multi-tenant

Add `owner_id` to Event and filter all queries by it. Each organization gets its
own event namespace. Persons are currently global — for full isolation, add
`owner_id` to Person as well and scope cross-event merging per owner.

---

## File layout

```
photocluster/
├── app/
│   ├── main.py              FastAPI app + all endpoints
│   ├── config.py            Settings (pydantic-settings)
│   ├── db.py                Sync + async SQLAlchemy sessions
│   ├── models.py            ORM models
│   ├── core/
│   │   ├── face_extractor.py   InsightFace wrapper
│   │   ├── faiss_index.py      FAISS IVFFlat manager
│   │   └── clustering.py       DBSCAN + cross-event merge logic
│   ├── storage/
│   │   └── s3.py               S3 upload/download/presign
│   └── workers/
│       └── celery_app.py       All Celery tasks + beat schedule
├── infra/
│   ├── Dockerfile
│   └── init.sql             pgvector schema
├── scripts/
│   └── bulk_import.py       8L photo importer
├── docker-compose.yml
└── requirements.txt
```
