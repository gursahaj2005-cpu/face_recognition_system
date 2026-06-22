"""Command-line interface.

Examples:
    # Train from data/dataset/<person>/*.jpg into models/face_svm.joblib
    python -m frs.cli train --dataset data/dataset --model models/face_svm.joblib

    # Recognize faces in an image and print + save an annotated copy
    python -m frs.cli recognize --model models/face_svm.joblib \
        --image some_photo.jpg --out annotated.jpg

    # Verify the install + embedding/classifier path without real photos
    python -m frs.cli smoke-test
"""
from __future__ import annotations

import argparse
import sys


def _cmd_train(args: argparse.Namespace) -> int:
    from .classifier import FaceClassifierTrainer

    trainer = FaceClassifierTrainer()
    report = trainer.train(args.dataset, args.model, C=args.C)

    print("Training complete.")
    print(f"  classes        : {', '.join(report.classes)}")
    print(f"  images seen    : {report.n_images_seen}")
    print(f"  faces used     : {report.n_faces_used}")
    print(f"  train accuracy : {report.train_accuracy:.3f}")
    print(f"  model saved to : {args.model}")
    if report.skipped:
        print(f"  skipped ({len(report.skipped)}):")
        for path, reason in report.skipped:
            print(f"    - {path}: {reason}")
    return 0


def _cmd_recognize(args: argparse.Namespace) -> int:
    from .preprocessing import load_image
    from .recognizer import FaceRecognizer

    recognizer = FaceRecognizer(args.model, threshold=args.threshold)
    image = load_image(args.image)
    results = recognizer.recognize(image)

    if not results:
        print("No faces detected.")
        return 0

    print(f"Detected {len(results)} face(s):")
    for i, r in enumerate(results, 1):
        print(
            f"  {i}. {r.name:<15} prob={r.probability:.3f} "
            f"box={r.box} det_conf={r.detection_confidence:.3f}"
        )

    if args.out:
        from PIL import Image

        annotated = recognizer.annotate(image, results)
        Image.fromarray(annotated).save(args.out)
        print(f"Annotated image saved to: {args.out}")
    return 0


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    """Exercise embedding + SVM training/prediction without real photos.

    This bypasses MTCNN (random noise has no faces to detect) and feeds
    synthetic 160x160 images straight into FaceNet, then trains and queries
    an SVM. It confirms the heavy stack imports and the ML path run.
    """
    import numpy as np
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.preprocessing import LabelEncoder
    from sklearn.svm import SVC

    from .embeddings import FaceEmbedder

    print("Loading FaceNet (first run downloads weights)...")
    embedder = FaceEmbedder()

    rng = np.random.default_rng(0)
    # Two synthetic "identities": each is a base pattern plus small noise,
    # so embeddings of the same identity cluster together.
    base_a = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)
    base_b = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)

    def jitter(base):
        noise = rng.integers(-10, 11, size=base.shape)
        return np.clip(base.astype(int) + noise, 0, 255).astype(np.uint8)

    faces, labels = [], []
    for _ in range(5):
        faces.append(jitter(base_a)); labels.append("person_a")
        faces.append(jitter(base_b)); labels.append("person_b")

    print(f"Embedding {len(faces)} synthetic faces...")
    X = embedder.embed_faces(faces)
    print(f"  embedding matrix shape: {X.shape}")

    enc = LabelEncoder()
    y = enc.fit_transform(labels)
    clf = CalibratedClassifierCV(SVC(kernel="linear"), method="sigmoid", cv=5, ensemble=False)
    clf.fit(X, y)

    pred = clf.predict(X[:1])
    name = enc.inverse_transform(pred)[0]
    acc = clf.score(X, y)
    print(f"  train accuracy: {acc:.3f}")
    print(f"  sample prediction: {name}")
    print("Smoke test passed: install + embedding + classifier path all work.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frs",
        description="Consent-based facial recognition (MTCNN + FaceNet + SVM).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train an identity classifier from a dataset")
    p_train.add_argument("--dataset", default="data/dataset", help="Dataset directory")
    p_train.add_argument("--model", default="models/face_svm.joblib", help="Output model path")
    p_train.add_argument("--C", type=float, default=1.0, help="SVM regularization strength")
    p_train.set_defaults(func=_cmd_train)

    p_rec = sub.add_parser("recognize", help="Recognize faces in an image")
    p_rec.add_argument("--model", default="models/face_svm.joblib", help="Trained model path")
    p_rec.add_argument("--image", required=True, help="Image to recognize faces in")
    p_rec.add_argument("--out", default=None, help="Optional path for an annotated copy")
    p_rec.add_argument("--threshold", type=float, default=0.50, help="Min probability for a match")
    p_rec.set_defaults(func=_cmd_recognize)

    p_smoke = sub.add_parser("smoke-test", help="Verify the install and ML path")
    p_smoke.set_defaults(func=_cmd_smoke_test)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
