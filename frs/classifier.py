"""Training pipeline: build a dataset of embeddings and fit an SVM.

Step 3 of the pipeline. Walks a dataset directory laid out as one
subfolder per person:

    data/dataset/
        alice/   img1.jpg img2.jpg ...
        bob/     img1.jpg img2.jpg ...

For each image it detects the largest face, embeds it, then trains a
linear SVM (with probability estimates) to map embeddings -> identities.
The trained model, label encoder and metadata are saved together so they
can be reloaded for recognition.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from .embeddings import FaceEmbedder
from .preprocessing import FaceDetector, load_image

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class TrainReport:
    """Summary of a training run."""

    classes: List[str]
    n_images_seen: int = 0
    n_faces_used: int = 0
    skipped: List[Tuple[str, str]] = field(default_factory=list)  # (path, reason)
    train_accuracy: float = 0.0


class FaceClassifierTrainer:
    """Builds an embedding dataset and trains an SVM identity classifier."""

    def __init__(
        self,
        detector: FaceDetector | None = None,
        embedder: FaceEmbedder | None = None,
    ) -> None:
        self.detector = detector or FaceDetector()
        self.embedder = embedder or FaceEmbedder()

    def build_dataset(self, dataset_dir: str) -> Tuple[np.ndarray, np.ndarray, TrainReport]:
        """Detect + embed every image, returning (X, y, report)."""
        if not os.path.isdir(dataset_dir):
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

        people = sorted(
            d for d in os.listdir(dataset_dir)
            if os.path.isdir(os.path.join(dataset_dir, d))
        )
        if not people:
            raise ValueError(
                f"No class subfolders found in {dataset_dir}. "
                "Create one folder per person containing their photos."
            )

        report = TrainReport(classes=people)
        faces: List[np.ndarray] = []
        labels: List[str] = []

        for person in people:
            person_dir = os.path.join(dataset_dir, person)
            for fname in sorted(os.listdir(person_dir)):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in _IMAGE_EXTS:
                    continue
                path = os.path.join(person_dir, fname)
                report.n_images_seen += 1
                try:
                    image = load_image(path)
                except Exception as exc:  # noqa: BLE001 - report and continue
                    report.skipped.append((path, f"load error: {exc}"))
                    continue
                detected = self.detector.detect_largest(image)
                if detected is None:
                    report.skipped.append((path, "no face detected"))
                    continue
                faces.append(detected.face)
                labels.append(person)

        if not faces:
            raise RuntimeError(
                "No faces were detected in any image. Check your photos "
                "or lower FaceDetector(min_confidence=...)."
            )

        X = self.embedder.embed_faces(faces)
        y = np.array(labels)
        report.n_faces_used = len(faces)
        return X, y, report

    def train(
        self,
        dataset_dir: str,
        model_path: str,
        C: float = 1.0,
    ) -> TrainReport:
        """Build the dataset, fit the SVM, and persist the model bundle."""
        X, y, report = self.build_dataset(dataset_dir)

        encoder = LabelEncoder()
        y_enc = encoder.fit_transform(y)

        clf = self._build_classifier(y_enc, C=C)
        clf.fit(X, y_enc)

        report.train_accuracy = float(clf.score(X, y_enc))

        self.save(model_path, clf, encoder)
        return report

    @staticmethod
    def _build_classifier(y_enc: np.ndarray, C: float):
        """A linear SVM that also exposes calibrated probabilities.

        ``CalibratedClassifierCV`` is the supported replacement for the
        deprecated ``SVC(probability=True)``. Calibration needs at least
        ``cv`` samples in the smallest class, so we shrink the fold count to
        fit small datasets (and fall back to a plain SVM if a class has only
        a single example).
        """
        base = SVC(kernel="linear", C=C)
        _, counts = np.unique(y_enc, return_counts=True)
        min_per_class = int(counts.min())
        if min_per_class < 2:
            # Not enough samples to calibrate; decision_function still works,
            # but predict_proba won't be available. Warn the caller.
            return base
        cv = min(5, min_per_class)
        return CalibratedClassifierCV(base, method="sigmoid", cv=cv, ensemble=False)

    @staticmethod
    def save(model_path: str, clf, encoder: LabelEncoder) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
        bundle: Dict = {
            "classifier": clf,
            "label_encoder": encoder,
            "embedding_dim": 512,
            "format": "facenet-svm-v1",
        }
        joblib.dump(bundle, model_path)
