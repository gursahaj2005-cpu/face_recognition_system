"""Recognition / inference.

Steps 4-5 of the pipeline. Loads a trained model bundle, then for any
input image: detects faces, embeds them, and asks the SVM for the most
likely identity. If the best probability is below a confidence threshold
the face is reported as "unknown" rather than forced into a known class.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import joblib
import numpy as np

from .embeddings import FaceEmbedder
from .preprocessing import FaceDetector

UNKNOWN_LABEL = "unknown"


@dataclass
class Recognition:
    """One recognized face within an image."""

    name: str
    probability: float
    box: Tuple[int, int, int, int]
    detection_confidence: float


class FaceRecognizer:
    """End-to-end recognizer over a trained FaceNet+SVM bundle."""

    def __init__(
        self,
        model_path: str,
        detector: FaceDetector | None = None,
        embedder: FaceEmbedder | None = None,
        threshold: float = 0.50,
    ) -> None:
        """
        Args:
            model_path: path to a bundle saved by FaceClassifierTrainer.
            threshold: minimum SVM probability to accept an identity;
                       below this the face is labeled "unknown".
        """
        bundle = joblib.load(model_path)
        self.classifier = bundle["classifier"]
        self.label_encoder = bundle["label_encoder"]
        self.threshold = threshold
        self.detector = detector or FaceDetector()
        self.embedder = embedder or FaceEmbedder()

    def recognize(self, image_rgb: np.ndarray) -> List[Recognition]:
        """Detect and identify every face in an RGB image."""
        detected = self.detector.detect(image_rgb)
        if not detected:
            return []

        faces = [d.face for d in detected]
        embeddings = self.embedder.embed_faces(faces)
        probs = self._predict_proba(embeddings)

        results: List[Recognition] = []
        for det, prob_row in zip(detected, probs):
            best_idx = int(np.argmax(prob_row))
            best_prob = float(prob_row[best_idx])
            if best_prob < self.threshold:
                name = UNKNOWN_LABEL
            else:
                name = str(self.label_encoder.inverse_transform([best_idx])[0])
            results.append(
                Recognition(
                    name=name,
                    probability=best_prob,
                    box=det.box,
                    detection_confidence=det.confidence,
                )
            )
        return results

    def _predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        """Return per-class probabilities.

        Uses ``predict_proba`` when the classifier supports it (the calibrated
        SVM does). Otherwise falls back to a softmax over the SVM decision
        function so the confidence threshold still has something to compare.
        """
        if hasattr(self.classifier, "predict_proba"):
            return self.classifier.predict_proba(embeddings)

        scores = self.classifier.decision_function(embeddings)
        scores = np.atleast_2d(scores)
        if scores.shape[1] == 1:  # binary decision_function -> two columns
            scores = np.hstack([-scores, scores])
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)

    def annotate(self, image_rgb: np.ndarray, results: List[Recognition]) -> np.ndarray:
        """Draw labeled boxes onto a copy of the image (RGB in, RGB out)."""
        import cv2

        out = image_rgb.copy()
        for r in results:
            x, y, w, h = r.box
            color = (0, 200, 0) if r.name != UNKNOWN_LABEL else (220, 0, 0)
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            label = f"{r.name} {r.probability:.2f}"
            cv2.putText(
                out, label, (x, max(0, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
            )
        return out
