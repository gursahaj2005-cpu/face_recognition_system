"""End-to-end test on real faces using the LFW research dataset.

Builds a small data/dataset/<person>/ tree from scikit-learn's LFW download,
trains the full MTCNN+FaceNet+SVM pipeline, then recognizes held-out images.
This exercises the real detection path (not just embeddings).
"""
import os
import shutil

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people

from frs.classifier import FaceClassifierTrainer
from frs.preprocessing import load_image
from frs.recognizer import FaceRecognizer

DATASET_DIR = "data/dataset"
MODEL_PATH = "models/face_svm.joblib"
N_PER_PERSON = 6
N_PEOPLE = 3


def build_dataset():
    print("Downloading LFW (research dataset, first run only)...")
    lfw = fetch_lfw_people(min_faces_per_person=40, color=True, resize=1.0)
    images = (lfw.images * 255).astype(np.uint8)  # (N, H, W, 3)
    names = np.array(lfw.target_names)[lfw.target]

    chosen = list(dict.fromkeys(names))[:N_PEOPLE]
    print(f"Using people: {chosen}")

    if os.path.isdir(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)

    held_out = {}
    for person in chosen:
        idx = np.where(names == person)[0][: N_PER_PERSON + 1]
        person_dir = os.path.join(DATASET_DIR, person.replace(" ", "_"))
        os.makedirs(person_dir, exist_ok=True)
        for i, j in enumerate(idx[:N_PER_PERSON]):
            Image.fromarray(images[j]).save(os.path.join(person_dir, f"{i}.jpg"))
        # last one is held out for recognition
        ho_path = f"/tmp/heldout_{person.replace(' ', '_')}.jpg"
        Image.fromarray(images[idx[-1]]).save(ho_path)
        held_out[person] = ho_path
    return held_out


def main():
    held_out = build_dataset()

    print("\n=== Training full MTCNN + FaceNet + SVM pipeline ===")
    trainer = FaceClassifierTrainer()
    report = trainer.train(DATASET_DIR, MODEL_PATH)
    print(f"  classes: {report.classes}")
    print(f"  faces used: {report.n_faces_used}/{report.n_images_seen}")
    print(f"  train accuracy: {report.train_accuracy:.3f}")
    for path, reason in report.skipped:
        print(f"  skipped {path}: {reason}")

    print("\n=== Recognizing held-out images ===")
    rec = FaceRecognizer(MODEL_PATH, threshold=0.40)
    correct = 0
    for true_name, path in held_out.items():
        results = rec.recognize(load_image(path))
        if results:
            top = max(results, key=lambda r: r.probability)
            ok = top.name.replace("_", " ") == true_name
            correct += ok
            print(f"  truth={true_name:<20} pred={top.name:<20} "
                  f"prob={top.probability:.3f} {'OK' if ok else 'MISS'}")
        else:
            print(f"  truth={true_name:<20} no face detected")
    print(f"\nHeld-out accuracy: {correct}/{len(held_out)}")


if __name__ == "__main__":
    main()
