"""Face detection, alignment and normalization.

Step 1 of the pipeline. Uses MTCNN to localize faces, then crops and
resizes each face to the size FaceNet expects (160x160). Optional
eye-based alignment rotates the face so the eyes are level, which makes
embeddings more robust to head tilt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

# MTCNN is imported lazily inside FaceDetector so that importing this module
# (e.g. for type checking or tests) does not require TensorFlow to be loaded.


@dataclass
class DetectedFace:
    """A single detected face.

    Attributes:
        box: (x, y, width, height) in pixels, clamped to the image bounds.
        confidence: MTCNN detection confidence in [0, 1].
        keypoints: facial landmark coordinates (eyes, nose, mouth corners).
        face: the cropped + resized RGB face as a uint8 array (HxWx3).
    """

    box: Tuple[int, int, int, int]
    confidence: float
    keypoints: dict
    face: np.ndarray


def load_image(path: str) -> np.ndarray:
    """Load an image from disk as an RGB uint8 numpy array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


class FaceDetector:
    """Detect and extract faces using MTCNN."""

    def __init__(
        self,
        image_size: Tuple[int, int] = (160, 160),
        min_confidence: float = 0.90,
        margin: float = 0.0,
        align: bool = True,
    ) -> None:
        """
        Args:
            image_size: output (width, height) of each extracted face.
            min_confidence: discard detections below this MTCNN score.
            margin: fraction of the box size to add as padding around the face.
            align: if True, rotate each face so the eyes are horizontal.
        """
        from mtcnn import MTCNN  # lazy import (pulls in TensorFlow)

        self._detector = MTCNN()
        self.image_size = image_size
        self.min_confidence = min_confidence
        self.margin = margin
        self.align = align

    def detect(self, image_rgb: np.ndarray) -> List[DetectedFace]:
        """Detect all faces in an RGB image and return cropped faces."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image with shape (H, W, 3).")

        results = self._detector.detect_faces(image_rgb)
        faces: List[DetectedFace] = []
        for res in results:
            if res.get("confidence", 0.0) < self.min_confidence:
                continue
            box = self._clamp_box(res["box"], image_rgb.shape)
            keypoints = res.get("keypoints", {})
            face = self._extract(image_rgb, box, keypoints)
            faces.append(
                DetectedFace(
                    box=box,
                    confidence=float(res["confidence"]),
                    keypoints=keypoints,
                    face=face,
                )
            )
        return faces

    def detect_largest(self, image_rgb: np.ndarray) -> Optional[DetectedFace]:
        """Return only the largest detected face, or None if none found.

        Useful for enrollment, where each photo should contain one subject.
        """
        faces = self.detect(image_rgb)
        if not faces:
            return None
        return max(faces, key=lambda f: f.box[2] * f.box[3])

    # ----- internal helpers -------------------------------------------------

    def _clamp_box(self, box, shape) -> Tuple[int, int, int, int]:
        h, w = shape[0], shape[1]
        x, y, bw, bh = box
        # MTCNN can return slightly negative coordinates near the edges.
        x = max(0, int(x))
        y = max(0, int(y))
        bw = int(bw)
        bh = int(bh)
        if self.margin > 0:
            dx = int(bw * self.margin)
            dy = int(bh * self.margin)
            x = max(0, x - dx)
            y = max(0, y - dy)
            bw = bw + 2 * dx
            bh = bh + 2 * dy
        bw = min(bw, w - x)
        bh = min(bh, h - y)
        return (x, y, bw, bh)

    def _extract(self, image_rgb, box, keypoints) -> np.ndarray:
        if self.align and keypoints.get("left_eye") and keypoints.get("right_eye"):
            image_rgb = self._align_on_eyes(image_rgb, keypoints)
        x, y, bw, bh = box
        crop = image_rgb[y : y + bh, x : x + bw]
        if crop.size == 0:
            # Fallback to the full image if the crop collapsed.
            crop = image_rgb
        pil = Image.fromarray(crop).resize(self.image_size, Image.BILINEAR)
        return np.asarray(pil, dtype=np.uint8)

    @staticmethod
    def _align_on_eyes(image_rgb: np.ndarray, keypoints: dict) -> np.ndarray:
        """Rotate the whole image so the line between the eyes is horizontal."""
        import cv2

        left = np.array(keypoints["left_eye"], dtype=np.float32)
        right = np.array(keypoints["right_eye"], dtype=np.float32)
        dy = right[1] - left[1]
        dx = right[0] - left[0]
        angle = np.degrees(np.arctan2(dy, dx))
        eyes_center = ((left + right) / 2.0).tolist()
        h, w = image_rgb.shape[:2]
        matrix = cv2.getRotationMatrix2D(eyes_center, angle, scale=1.0)
        rotated = cv2.warpAffine(image_rgb, matrix, (w, h), flags=cv2.INTER_LINEAR)
        return rotated
