# PhotoCluster

**Upload a selfie, get back every photo of you across 800,000+ event photos.**

PhotoCluster is a self-running face-recognition pipeline for large photo archives (marathons, races, events). Photographers bulk-upload photos; background workers detect every face, group the faces into one identity per person across all events, and keep the search index fresh every night, with no one watching.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Celery](https://img.shields.io/badge/Celery-5.4-37814A?logo=celery&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-IVFFlat-0467DF)
![InsightFace](https://img.shields.io/badge/InsightFace-ArcFace-FF6F00)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

---

## What it does

| | |
|---|---|
| **Find yourself** | `POST /api/v1/search/selfie` with one photo returns all your photos, grouped by event. |
| **Runs unattended** | Uploads are queued, processed, clustered and indexed automatically; a nightly job rebuilds the vector index. |
| **One identity across events** | The same runner at 100 different races collapses into a single cluster. |
| **Built for scale** | Designed for an 800K+ photo archive: content-addressed S3 storage, GPU extraction workers, FAISS ANN search. |
| **Quality-aware** | Blurry faces are stored but never allowed to create or distort an identity (see [What broke](#what-broke-and-how-i-fixed-it)). |
| **Human-correctable** | Label a person, or merge two clusters that are the same person, through the API. |

---

## Architecture

```mermaid
flowchart LR
    U["Photographer upload<br/>(up to 500 files / request)"] --> API["FastAPI"]
    API -->|"store original<br/>(sha256-sharded key)"| S3[("Amazon S3")]
    API -->|"1 task per photo"| Q[["Redis queue: extract"]]
    Q --> W1["Extract workers (GPU)<br/>InsightFace buffalo_l"]
    W1 -->|"face crops"| S3
    W1 -->|"512-d embeddings<br/>+ blur score"| PG[("PostgreSQL + pgvector<br/>source of truth")]
    W1 -->|"incremental add"| F[("FAISS IVFFlat<br/>on shared volume")]
    W1 -->|"last photo of event done"| Q2[["Redis queue: cluster"]]
    Q2 --> W2["Cluster workers (CPU)<br/>DBSCAN + global match"]
    W2 --> PG
    B["Celery beat<br/>03:00 UTC"] -->|"nightly full rebuild"| F
    SELFIE["Selfie search"] --> API
    API -->|"nearest identity centroid"| PG
```

**Services** (all in `docker-compose.yml`): `api`, `worker_extract` (2 replicas, GPU), `worker_cluster`, `beat`, `postgres` (pgvector), `redis`, `flower`.

---

## How it runs unattended

1. **Upload**: the API validates type and size, writes each original to S3 under a key sharded by its SHA-256 hash (`events/{slug}/{h[0:2]}/{h[2:4]}/{photo_id}.jpg`), which spreads load across S3 prefixes, inserts a `pending` row and enqueues one `extract_faces_task` per photo. The request returns immediately.
2. **Extract** (GPU queue): download, detect faces (score ≥ 0.70), compute an L2-normalised 512-d ArcFace embedding, score blur, upload a 160×160 face crop, persist everything, add embeddings to FAISS.
3. **Auto-trigger**: when the last `pending/processing` photo of an event finishes, the worker enqueues `cluster_and_assign_task` for that event. No cron, no manual step.
4. **Cluster** (CPU queue): DBSCAN inside the event, then match each group to existing global identities (details below).
5. **Nightly maintenance**: Celery beat rebuilds the FAISS index from pgvector at 03:00 UTC, so IVF partitions stay well-trained as data grows.

### Reliability built in

| Failure | How the pipeline handles it |
|---|---|
| Worker dies mid-task | `task_acks_late=True` + `worker_prefetch_multiplier=1`: the task is only acknowledged after it finishes, so it is redelivered rather than lost. |
| Transient error (S3, DB) | Extract tasks retry 3× (60 s apart); cluster tasks retry 2× (120 s apart). |
| Flaky S3 | boto3 adaptive retry mode, 10 s connect / 30 s read timeouts. |
| Corrupt or unreadable image | Marked `failed` with an error; the rest of the batch continues. |
| Concurrent FAISS writers | Writes go to a temp file, then atomic `os.replace` under an `fcntl` file lock. Readers never see a half-written index. |
| Too few vectors to train IVF | Starts on an exact flat index; switches to IVFFlat automatically once there are ≥ 39 × nlist vectors. |
| Bulk import interrupted | Already-registered S3 keys are skipped, so `bulk_import.py` can simply be re-run to resume. |
| A service restarts | Every service is `restart: unless-stopped`, with health-checked Postgres and Redis dependencies. |

Live task monitoring: **Flower** at `http://localhost:5555`.

---

## Clustering design

```mermaid
flowchart TD
    A["Unassigned faces in event"] --> B{"Blur score ≥ 50?"}
    B -->|"yes: high quality"| C["DBSCAN, cosine, eps 0.50<br/>within this event"]
    C --> D{"Nearest global centroid<br/>similarity ≥ 0.55?"}
    D -->|"yes"| E["Join existing identity<br/>weighted centroid update"]
    D -->|"no"| F["Create new identity"]
    B -->|"no: low quality"| G{"Close to an existing identity?"}
    G -->|"yes"| H["Attach face only<br/>no centroid change"]
    G -->|"no"| I["Leave unassigned"]
```

- **Two levels.** DBSCAN runs only within one event (small N, fast, tight groups). Each group's centroid is then matched against every existing identity, so identities stay stable across events with no separate global re-clustering pass.
- **Identity = cluster.** `faces.event_id` is denormalised, so "all photos of this person, grouped by event" is a single indexed query on `(cluster_id, event_id)`.
- **Centroids stay clean.** Merging uses a face-count-weighted average, re-normalised to the unit sphere.
- **pgvector is the source of truth; FAISS is a rebuildable cache.** Losing the FAISS volume costs one rebuild, never data.

---

## What broke and how I fixed it

The first thresholds (DBSCAN `eps 0.35`, merge `0.30`) were too strict for outdoor race photos: the same runner under different light, angle and sweat ended up split across several identities. Loosening them to **eps 0.50 / merge 0.45** fixed that, but exposed a second problem: **blurry faces** (motion blur is everywhere at a finish line) produce noisy embeddings that sit *between* real people, and DBSCAN chained different runners through them into one identity, so people saw strangers in their gallery.

The fix was a **quality gate** (`face_extractor.py`): each face gets a Laplacian-variance blur score. Faces below `FACE_MIN_BLUR_SCORE` (50) are kept (they are still real photos of someone) but they **never take part in DBSCAN, never create an identity and never move a centroid**. They are only attached to an identity they are already clearly close to.

---

## Data model

```mermaid
erDiagram
    EVENTS ||--o{ PHOTOS : contains
    EVENTS ||--o{ FACES : "denormalised for gallery queries"
    PHOTOS ||--o{ FACES : has
    CLUSTERS ||--o{ FACES : identifies
    EVENTS {
        uuid id
        string slug
        string status
    }
    PHOTOS {
        uuid id
        string s3_key
        string status
        int face_count
    }
    FACES {
        uuid id
        vector_512 embedding
        float detection_score
        bool is_low_quality
    }
    CLUSTERS {
        uuid id
        string display_name
        vector_512 centroid
        int face_count
        int event_count
    }
```

Indexes include `faces(cluster_id, event_id)` for the gallery query and pgvector IVFFlat indexes on `faces.embedding` and `clusters.centroid` (`infra/init.sql`).

---

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/events/{slug}/photos` | Upload up to 500 photos; creates the event if needed and queues processing |
| `GET` | `/api/v1/events/{slug}/gallery?page=&page_size=` | Paginated event photos with presigned S3 URLs (1 h) |
| `GET` | `/api/v1/events/{slug}/clusters` | Everyone seen at this event, with avatar and photo count |
| `GET` | `/api/v1/clusters/{cluster_id}/gallery` | All photos of one person, **grouped by event** |
| `GET` | `/api/v1/clusters/{cluster_id}/events/{slug}/photos` | One person's photos at one event |
| `POST` | `/api/v1/search/selfie` | Upload a selfie, get back that person's full gallery |
| `POST` | `/api/v1/clusters/{cluster_id}/name` | Label an identity (`{"display_name": "Priya"}`) |
| `POST` | `/api/v1/clusters/{cluster_id}/merge` | Merge a duplicate identity into another (`{"into_cluster_id": "..."}`) |
| `POST` | `/api/v1/admin/reprocess/{slug}` | Re-run extraction and clustering for an event |
| `GET` | `/health` | Liveness check |

Interactive docs: `http://localhost:8000/docs`. A minimal test UI is served at `http://localhost:8000/`.

```bash
# Find all my photos from one selfie
curl -F "file=@me.jpg" http://localhost:8000/api/v1/search/selfie
```

---

## Quick start

**Requirements:** Docker with Compose, an S3 bucket, and (optionally) an NVIDIA GPU.

```bash
git clone https://github.com/Margesh06/Face-Recognition.git && cd Face-Recognition

cp .env.example .env          # set POSTGRES_PASSWORD, S3_BUCKET, AWS_* and SECRET_KEY
docker compose up -d --build  # api, workers, beat, postgres, redis, flower

# Upload an event
curl -F "files=@photo1.jpg" -F "files=@photo2.jpg" \
  http://localhost:8000/api/v1/events/city-marathon-2026/photos

# Watch the workers
open http://localhost:5555
```

> **No GPU?** Remove the `deploy:` block from `worker_extract` in `docker-compose.yml` and set `INSIGHTFACE_CTX_ID=-1` in `.env`; the API and extract workers then run InsightFace on CPU. **Using a GPU?** Swap in `onnxruntime-gpu` and `faiss-gpu` in `requirements.txt`.

### Bulk import an existing archive

```bash
# Photos already in S3: register them and queue processing
python scripts/bulk_import.py --s3-prefix "events/archive-2024/" --event-slug archive-2024 --workers 16

# Photos on local disk: upload, register and queue
python scripts/bulk_import.py --source-dir /mnt/photos --event-slug archive-2024 --workers 16 --batch-size 200
```

---

## Configuration

All settings live in `app/config.py` and can be overridden by environment variables of the same name in upper case (add them to a service's `environment:` in `docker-compose.yml`).

| Variable | Default | What it controls |
|---|---|---|
| `INSIGHTFACE_MODEL` | `buffalo_l` | Detection and recognition model (ArcFace R100) |
| `INSIGHTFACE_CTX_ID` | `0` | `0` = first GPU, `-1` = CPU |
| `FACE_DETECTION_MIN_SCORE` | `0.70` | Discard weak detections |
| `FACE_MIN_BLUR_SCORE` | `50.0` | Laplacian variance below this marks a face low-quality (`0` disables) |
| `DBSCAN_EPS` | `0.50` | Cosine distance for grouping faces within an event |
| `CLUSTER_MERGE_THRESHOLD` | `0.45` | Max cosine distance to join an existing identity (similarity ≥ 0.55) |
| `FAISS_NLIST` / `FAISS_NPROBE` | `256` / `32` | IVF partitions and partitions searched per query |
| `FAISS_REBUILD_THRESHOLD` | `50000` | New vectors before the index is persisted to disk |
| `MAX_UPLOAD_FILES` / `MAX_FILE_SIZE_MB` | `500` / `50` | Upload limits per request |
| `S3_PRESIGN_EXPIRY` | `3600` | Lifetime of returned image URLs, in seconds |

### Tuning notes

- **`DBSCAN_EPS`:** too low splits one person across lighting and angles; too high merges different people. Tune together with the blur gate, which is what makes a looser eps safe.
- **`CLUSTER_MERGE_THRESHOLD`:** lower is conservative (more identities, fewer false merges); duplicates can be fixed with the merge endpoint, but false merges are worse for users.
- **FAISS:** `nlist ≈ sqrt(N)` is the usual rule; raise `nprobe` for recall at the cost of latency. IVF training needs ≥ 39 × nlist vectors, which the manager handles automatically.

---

## Project structure

```
app/
├── main.py                 FastAPI app: upload, galleries, selfie search, admin
├── config.py               Typed settings (pydantic-settings, env overrides)
├── db.py                   Async engine (API) + sync engine (Celery)
├── models.py               Event, Photo, Face, Cluster (pgvector columns)
├── core/
│   ├── face_extractor.py   InsightFace singleton, blur quality gate, face crops
│   ├── clustering.py       Within-event DBSCAN, global centroid matcher
│   └── faiss_index.py      IVFFlat manager: bootstrap, atomic persist, rebuild
├── storage/s3.py           S3 I/O with adaptive retries and presigned URLs
├── workers/celery_app.py   extract → cluster tasks, retries, nightly beat
└── static/index.html       Minimal test UI
infra/
├── Dockerfile              Python 3.11, model pre-downloaded at build time
└── init.sql                Schema, pgvector extension and indexes
scripts/bulk_import.py      Parallel importer for existing archives
docker-compose.yml          Full stack: API, GPU/CPU workers, beat, DB, Redis, Flower
```

---

## Known limitations and next steps

- **Centroid matching is a linear scan** over all identities in memory. Fine for tens of thousands of identities; the next step is to query the pgvector IVFFlat index on `clusters.centroid` instead.
- **Low-quality faces with no clear match stay unassigned.** A periodic task could re-try them as identities grow.
- **Identities are global.** For multi-tenant use, scope clusters by `owner_id` (already on `events`).
- **FAISS deletes are tombstones** until the nightly rebuild cleans them up.
- **Schema migrations** are applied from `init.sql`; Alembic is in the requirements for evolving the schema.

---

Built by **[Margesh Modi](https://www.linkedin.com/in/margesh-modi-a7a184228)**. Questions or ideas: open an issue.
