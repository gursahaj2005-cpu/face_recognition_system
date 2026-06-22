"""Consent-based facial recognition system.

Pipeline (matching the classic FaceNet design):

    image -> MTCNN face detection + alignment
          -> FaceNet 512-d embedding
          -> SVM classifier
          -> identity (or "unknown" below a confidence threshold)

Only use this on images of people who have consented (your own photos,
an opted-in team, or a properly licensed dataset such as LFW).
"""

from .preprocessing import FaceDetector
from .embeddings import FaceEmbedder
from .classifier import FaceClassifierTrainer
from .recognizer import FaceRecognizer

__all__ = [
    "FaceDetector",
    "FaceEmbedder",
    "FaceClassifierTrainer",
    "FaceRecognizer",
]

__version__ = "0.1.0"
