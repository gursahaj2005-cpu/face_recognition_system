"""FaceNet embedding extraction.

Step 2 of the pipeline. Converts an aligned 160x160 face into a 512-d
embedding vector. The same identity produces nearby vectors; different
identities produce distant ones. We L2-normalize embeddings so that
Euclidean distance and cosine similarity become equivalent.
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np


def l2_normalize(vectors: np.ndarray, axis: int = -1, eps: float = 1e-10) -> np.ndarray:
    """L2-normalize vectors along an axis."""
    norm = np.linalg.norm(vectors, ord=2, axis=axis, keepdims=True)
    return vectors / np.maximum(norm, eps)


class FaceEmbedder:
    """Wraps keras-facenet to produce 512-d face embeddings."""

    def __init__(self, normalize: bool = True) -> None:
        """
        Args:
            normalize: L2-normalize each embedding before returning it.
        """
        from keras_facenet import FaceNet  # lazy import (pulls in TensorFlow)

        self._model = FaceNet()
        self.normalize = normalize
        self.embedding_dim = 512

    def embed_faces(self, faces: Iterable[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Embed a collection of 160x160x3 uint8 face crops.

        Returns an array of shape (N, 512).
        """
        face_list: List[np.ndarray] = [np.asarray(f) for f in faces]
        if not face_list:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        batch = np.stack(face_list).astype(np.float32)
        # keras-facenet handles its own prewhitening/standardization internally.
        embeddings = self._model.embeddings(batch)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if self.normalize:
            embeddings = l2_normalize(embeddings, axis=1)
        return embeddings

    def embed_face(self, face: np.ndarray) -> np.ndarray:
        """Embed a single face crop. Returns a (512,) vector."""
        return self.embed_faces([face])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)
