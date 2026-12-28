# Face Recognition Pipeline (Siamese Network + MTCNN)

End-to-end **computer vision** pipeline combining face extraction & augmentation, a **Siamese Network (`InceptionResnetV1` pretrained on VGGFace2)** trained with **Triplet Margin Loss**, **MTCNN** multi-face detection, and **facial emotion classification** using Hugging Face Transformers (`dima806/facial_emotions_image_detection`).

## Key Results

Recorded in [`Face Extraction/model_test_results.csv`](Face%20Extraction/model_test_results.csv) across **240 augmented face samples** (**15 identities**, 16 images per identity):

| Metric | Value |
| --- | ---: |
| Total evaluated samples | 240 |
| Correct predictions | **212 / 240 (88.33%)** |
| Incorrect predictions | 28 (including **9** flagged as `Unknown`) |
| Best identity accuracy | 16 / 16 (`Nanda Aung`) |
| Lowest identity accuracy | 13 / 16 (`Moe Hein`, `Zwal Lin`) |
| Training loss (10 epochs) | `0.8456` (epoch 5) → **`0.4611`** (epoch 10) |

> **Important caveat on evaluation:** `model_test_results.csv` evaluates augmented images generated from the enrolled reference set. Adding an **unseen-photo holdout split** (no shared source image between enrollment and test) and reporting TAR/FAR across cosine similarity thresholds is the recommended next step before production use.

## Pipeline Architecture

```mermaid
flowchart LR
    IMG["Input Photo(s)"] --> DET["1. Face Extraction
(Ultralight640Detector)"]
    DET --> AUG["2. Data Augmentation
(FaceExtractionAndAugmentation.ipynb)"]
    AUG --> TRP["3. Triplet Generation
(Anchor / Positive / Negative)"]
    TRP --> SIA["4. Siamese Network
(InceptionResnetV1, VGGFace2
+ TripletMarginLoss)"]
    IMG --> MTCNN["5. Inference Detection
(MTCNN)"]
    MTCNN --> SIA
    SIA --> ID["Identity Match
(cosine similarity, threshold=0.3)"]
    MTCNN --> EMO["Emotion Classifier
(dima806/facial_emotions_image_detection)"]
```

## Repository Structure

```text
face-recognition-siamese/
├── Face Extraction/
│   ├── FaceExtractionAndAugmentation.ipynb  # Face detection, cropping, augmentation & unit tests
│   ├── FaceRecognitionWithMTCRNN.ipynb      # Siamese Network training, MTCNN + emotion inference
│   ├── Photos/                              # Sample input images
│   ├── face embeddings.csv                  # Saved reference embeddings
│   ├── image_paths_labels.csv               # Dataset path-to-label manifest (255 entries)
│   └── model_test_results.csv               # Evaluation log (240 samples, 15 identities)
├── Pipfile / Pipfile.lock                   # Dependency specification
└── README.md
```

## Tech Stack

- **PyTorch** & **`facenet-pytorch`** (`InceptionResnetV1`, pretrained on VGGFace2)
- **MTCNN** & **`face-detector-plus`** (`Ultralight640Detector`)
- **Hugging Face `transformers`** (`dima806/facial_emotions_image_detection`)
- **OpenCV**, **Pillow**, **pandas**, **matplotlib**

## Quickstart

```bash
git clone https://github.com/Phyo-Myat-Oo/face-recognition-siamese.git
cd face-recognition-siamese

pipenv install
pipenv shell
jupyter notebook
```

1. Run `Face Extraction/FaceExtractionAndAugmentation.ipynb` to detect, crop, and augment faces from sample photos.
2. Run `Face Extraction/FaceRecognitionWithMTCRNN.ipynb` to build triplets, train the Siamese Network with `Adam(lr=1e-4)` and `TripletMarginLoss` for 10 epochs, and run MTCNN + identity + emotion inference.

## Next Steps & Improvements

- Replace hardcoded local paths in the notebooks (e.g. `SPATH`, `/mnt/...`) with relative `pathlib.Path` variables driven by config.
- Evaluate on **strictly unseen photos** per identity (separate capture sessions) rather than augmented crops of enrolled faces, and tune the similarity threshold using an ROC/PR curve.
- Extract model definition, dataset, and inference code into reusable Python modules (`src/`).

## Contact

**Phyo Myat Oo** — [LinkedIn](https://www.linkedin.com/in/phyo-myat-oo-8aa753317/) · `phyomyatoo.work.1999@gmail.com`
