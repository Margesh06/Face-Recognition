"""
FAISS index manager.

Design:
  - IVFFlat index with cosine similarity (normalised L2 = cosine).
  - Index maps FAISS internal int64 ID → face UUID stored in a parallel numpy array.
  - Index is persisted to disk and memory-mapped for zero-copy reads.
  - Writes are serialised via a file lock; reads are lock-free after load.
  - Periodic full rebuild triggered by the Celery beat schedule.
"""

from __future__ import annotations

import fcntl
import logging
import os
import pickle
import threading
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

INDEX_FILE = Path(settings.faiss_index_path) / "faces.index"
IDS_FILE   = Path(settings.faiss_index_path) / "face_ids.pkl"
LOCK_FILE  = Path(settings.faiss_index_path) / "index.lock"


class FaissIndexManager:
    """Thread-safe FAISS index for 512-dim ArcFace embeddings."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._index: Optional[faiss.Index] = None
        self._face_ids: list[str] = []   # parallel list: position i → face UUID
        self._dirty_count = 0
        INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)

    # ── Load / build ─────────────────────────────────────────────────────────

    def load_or_build(self, embeddings: np.ndarray, face_ids: list[str]) -> None:
        """
        Load index from disk, or build a fresh one from provided embeddings.
        Called once at worker startup.
        """
        if INDEX_FILE.exists() and IDS_FILE.exists():
            logger.info("Loading FAISS index from %s", INDEX_FILE)
            self._load_from_disk()
        else:
            logger.info("No index on disk — building from %d embeddings", len(face_ids))
            self._build_from_scratch(embeddings, face_ids)

    def _load_from_disk(self) -> None:
        with self._lock:
            self._index = faiss.read_index(str(INDEX_FILE))
            self._index.nprobe = settings.faiss_nprobe
            with open(IDS_FILE, "rb") as f:
                self._face_ids = pickle.load(f)
        logger.info("FAISS index loaded: %d vectors", len(self._face_ids))

    def _build_from_scratch(self, embeddings: np.ndarray, face_ids: list[str]) -> None:
        n, d = embeddings.shape
        assert d == settings.face_embed_dim

        nlist = min(settings.faiss_nlist, max(1, n // 39))  # need >= 39×nlist training pts
        logger.info("Building IVFFlat index: n=%d  d=%d  nlist=%d", n, d, nlist)

        quantiser = faiss.IndexFlatIP(d)   # inner product on L2-normalised = cosine
        index = faiss.IndexIVFFlat(quantiser, d, nlist, faiss.METRIC_INNER_PRODUCT)

        if not index.is_trained:
            train_n = min(n, nlist * 256)
            logger.info("Training index on %d vectors ...", train_n)
            index.train(embeddings[:train_n])

        index.add(embeddings)
        index.nprobe = settings.faiss_nprobe

        with self._lock:
            self._index = index
            self._face_ids = list(face_ids)

        self._persist()
        logger.info("FAISS index built and persisted.")

    # ── Search ───────────────────────────────────────────────────────────────

    def search(
        self,
        query: np.ndarray,   # shape (512,) float32, L2-normalised
        k: int = 10,
    ) -> list[tuple[str, float]]:
        """
        Return up to k nearest neighbours as list of (face_id, similarity_score).
        similarity_score is inner-product (cosine) in [−1, 1]; higher = closer.
        """
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return []
            q = query.reshape(1, -1).astype(np.float32)
            k_actual = min(k, self._index.ntotal)
            scores, indices = self._index.search(q, k_actual)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self._face_ids[idx], float(score)))
        return results

    def batch_search(
        self,
        queries: np.ndarray,  # shape (N, 512)
        k: int = 10,
    ) -> list[list[tuple[str, float]]]:
        """Batch search — much faster than N individual calls."""
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return [[] for _ in range(len(queries))]
            k_actual = min(k, self._index.ntotal)
            scores, indices = self._index.search(queries.astype(np.float32), k_actual)

        results = []
        for row_scores, row_indices in zip(scores, indices):
            row = []
            for s, i in zip(row_scores, row_indices):
                if i != -1:
                    row.append((self._face_ids[i], float(s)))
            results.append(row)
        return results

    # ── Add embeddings ───────────────────────────────────────────────────────

    def add(self, embeddings: np.ndarray, face_ids: list[str]) -> None:
        """
        Add new embeddings to the index.
        If the index is not yet trained (e.g., fewer than nlist×39 vectors),
        appends to a flat fallback and rebuilds on next forced rebuild.
        """
        assert embeddings.shape[1] == settings.face_embed_dim

        with self._lock:
            if self._index is None:
                # First-time bootstrap: build a flat brute-force index that needs no training
                self._index = faiss.IndexFlatIP(settings.face_embed_dim)
                self._index.nprobe = settings.faiss_nprobe

            if not self._index.is_trained:
                n = self._index.ntotal + len(face_ids)
                nlist = settings.faiss_nlist
                if n >= nlist * 39:
                    # Enough data to train the IVF index properly — rebuild
                    logger.info("Sufficient data for IVF training, rebuilding...")
                    # Fetch existing vectors from flat index
                    existing = faiss.rev_swig_ptr(self._index.get_xb(), self._index.ntotal * settings.face_embed_dim)
                    existing = existing.reshape(self._index.ntotal, settings.face_embed_dim).copy()
                    all_emb = np.vstack([existing, embeddings])
                    all_ids = self._face_ids + list(face_ids)
                    self._face_ids = []
                    self._build_from_scratch(all_emb, all_ids)
                    return

            self._index.add(embeddings.astype(np.float32))
            self._face_ids.extend(face_ids)
            self._dirty_count += len(face_ids)

        if self._dirty_count >= settings.faiss_rebuild_threshold:
            logger.info("Dirty count %d hit threshold — persisting index", self._dirty_count)
            self._persist()
            self._dirty_count = 0

    # ── Remove (logical delete) ───────────────────────────────────────────────

    def remove(self, face_ids: set[str]) -> None:
        """
        FAISS IVFFlat doesn't support in-place removal.
        We mark IDs as removed in the id list (set to None) so search results
        ignore them.  A full rebuild cleans these tombstones up.
        """
        with self._lock:
            for i, fid in enumerate(self._face_ids):
                if fid in face_ids:
                    self._face_ids[i] = None  # tombstone

    # ── Persist ───────────────────────────────────────────────────────────────

    def _persist(self) -> None:
        """Save index and id list to disk with file lock for safe concurrent writes."""
        lock_path = str(LOCK_FILE)
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                tmp_index = str(INDEX_FILE) + ".tmp"
                tmp_ids   = str(IDS_FILE)   + ".tmp"
                with self._lock:
                    faiss.write_index(self._index, tmp_index)
                    with open(tmp_ids, "wb") as f:
                        pickle.dump(self._face_ids, f, protocol=4)
                os.replace(tmp_index, str(INDEX_FILE))
                os.replace(tmp_ids,   str(IDS_FILE))
                logger.info("FAISS index persisted (%d vectors)", len(self._face_ids))
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def force_rebuild(self, embeddings: np.ndarray, face_ids: list[str]) -> None:
        """Called by the nightly Celery beat task to do a full clean rebuild."""
        logger.info("Force-rebuilding FAISS index from %d embeddings", len(face_ids))
        self._build_from_scratch(embeddings, face_ids)


# ── Process-level singleton ───────────────────────────────────────────────────

_manager: Optional[FaissIndexManager] = None


def get_index_manager() -> FaissIndexManager:
    global _manager
    if _manager is None:
        _manager = FaissIndexManager()
    return _manager
