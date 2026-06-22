# Facial Recognition System (MTCNN + FaceNet + SVM)

A consent-based facial recognition pipeline in Python that follows the
classic deep-learning design:

```
image ─▶ MTCNN detection + alignment ─▶ FaceNet 512-d embedding ─▶ SVM ─▶ identity
                                                                         (or "unknown")
```

## Responsible use

Only run this on images of people who have **consented** — your own photos,
a team that opted in, or a properly licensed research dataset (e.g. LFW).
Do not use it to identify or track strangers or for surveillance.

## Project layout

```
frs/
  preprocessing.py   # MTCNN face detection, alignment, 160x160 crops
  embeddings.py      # FaceNet 512-d embeddings (L2-normalized)
  classifier.py      # build embedding dataset + train an SVM
  recognizer.py      # detect -> embed -> identify, with an "unknown" threshold
  cli.py             # train / recognize / smoke-test commands
data/dataset/        # one subfolder of images per person (your data)
models/              # saved model bundle (classifier + label encoder)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> The first run downloads the FaceNet weights (~90 MB) automatically.

## Quick verification (no photos needed)

```bash
python -m frs.cli smoke-test
```

This loads FaceNet, embeds synthetic inputs, and trains/queries an SVM to
confirm the whole stack works.

## Train on your own data

1. Create one folder per person under `data/dataset/`:

   ```
   data/dataset/
       alice/  a1.jpg a2.jpg a3.jpg ...
       bob/    b1.jpg b2.jpg ...
   ```

   Aim for 5+ varied photos per person (lighting, angle, expression).

2. Train:

   ```bash
   python -m frs.cli train --dataset data/dataset --model models/face_svm.joblib
   ```

## Recognize

```bash
python -m frs.cli recognize --model models/face_svm.joblib \
    --image test.jpg --out annotated.jpg
```

Faces whose top SVM probability is below `--threshold` (default 0.50) are
reported as `unknown` instead of being forced into a known identity.

## Use as a library

```python
from frs import FaceRecognizer
from frs.preprocessing import load_image

rec = FaceRecognizer("models/face_svm.joblib", threshold=0.6)
for r in rec.recognize(load_image("test.jpg")):
    print(r.name, round(r.probability, 3), r.box)
```
