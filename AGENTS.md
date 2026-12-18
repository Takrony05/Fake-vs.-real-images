# AGENTS.md: Real vs. AI-Generated Image Detection (CSE 429 Final Project)

Read this whole file first. Then work only on the section for the person you are helping ("Person N"). If you are not told which person, ask.

## 1. Project in one paragraph

We compare four published approaches for detecting AI-generated images, using the CIFAKE dataset plus a small extra test set. We implement each paper's method, evaluate all of them with the **same code and the same data split**, and write a "paper claims vs. our results" comparison. The course is CSE 429 (Computer Vision and Pattern Recognition). The project type is **Review and implement a paper**.

- **Input:** one RGB image.
- **Output:** a probability that the image is AI-generated (FAKE), plus a Real/Fake label.
- **Deadline: 4 days total.** Speed and a working end-to-end pipeline matter more than perfection.

## 2. Papers and what each one claims

| Key | Paper | Link | Claim we test |
|---|---|---|---|
| `cifake` | Bird & Lotfi, *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images* (IEEE Access 2024) | https://arxiv.org/abs/2303.14126 | A CNN classifies real vs. latent-diffusion fakes at roughly 93% accuracy, and Grad-CAM shows what drives the decision. |
| `wang` | Wang et al., *CNN-generated images are surprisingly easy to spot... for now* (CVPR 2020) | https://arxiv.org/abs/1912.11035 | A standard classifier (ResNet-50) trained with blur/JPEG augmentation generalizes to unseen generators. |
| `ojha` | Ojha et al., *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (CVPR 2023) | https://arxiv.org/abs/2302.10174 | Nearest-neighbor / linear probe on large pretrained (CLIP) features generalizes better to unseen generators than a trained real-vs-fake classifier. |
| `handcrafted` | *Handcrafted Feature Fusion for Reliable Detection of AI-Generated Images* (2026) | https://arxiv.org/abs/2601.19262 | Handcrafted features (HOG, LBP, DCT, ...) with classical or boosted classifiers are competitive and cheap. |

Reference code: https://github.com/Yuheng-Li/UniversalFakeDetect (Ojha) and https://github.com/peterwang512/CNNDetection (Wang). Use it for guidance. Do not copy blindly, and explain deviations.

## 3. Methods to implement (one folder each)

| Folder | Method | Owner |
|---|---|---|
| `common/` | Data split, shared interface, evaluation, distortions | Person 1 |
| `wang_resnet/` | ResNet-50 fine-tuned, with and without blur/JPEG augmentation | Person 1 |
| `handcrafted/` | HOG + LBP + DCT features, LightGBM and linear SVM | Person 2 |
| `cnn/` | Small CNN on CIFAKE (+ optional fine-tuned MobileNet) | Person 3 |
| `clip/` | CLIP embeddings, linear probe, k-NN | Person 4 |
| `demo/` and `gradcam/` | Grad-CAM, upload demo (Gradio or Streamlit) | Person 5 |
| *(baseline)* | Random guess (50% on balanced data) | Person 1 (inside `common/`) |

## 4. Repo layout

```
repo/
├── AGENTS.md
├── README.md                 # how to run everything (Person 5 maintains)
├── requirements.txt
├── common/                   # split, interface, evaluate.py, distortions.py (Person 1)
├── data/                     # NOT committed (gitignored): cifake/, extra_test/, distorted/
├── splits/                   # committed: train.csv, val.csv, test.csv
├── handcrafted/              # Person 2
├── cnn/                      # Person 3
├── clip/                     # Person 4
├── wang_resnet/              # Person 1
├── gradcam/                  # Person 5
├── demo/                     # Person 5
├── models/                   # saved weights (large files: share via Drive, not git)
├── results/                  # committed: <method>__<dataset>.json and .csv
├── figures/                  # committed: PNG figures for the report
└── report/                   # report sections (markdown), one file per person
```

Each person edits **only their own folder**. If you need a change in `common/`, ask Person 1 instead of editing it.

## 5. Shared conventions (do not deviate)

**Labels:** `0 = REAL`, `1 = FAKE`. Positive class is FAKE.

**Interface:** every method exposes the same functions in `<folder>/predict.py`:

```python
from PIL import Image
import numpy as np

def load_model(path: str | None = None):
    """Load weights or a fitted classifier. Return an object used by the functions below."""

def predict(model, image: Image.Image) -> float:
    """Return probability that the image is FAKE, in [0, 1]."""

def predict_batch(model, images: list[Image.Image]) -> np.ndarray:
    """Return an array of shape (N,) with probabilities of FAKE."""
```

The demo and the evaluation script call only these functions.

**Data:**
- Dataset: CIFAKE (Kaggle: search "CIFAKE real and AI-generated synthetic images"). It ships with an official train/test split, with REAL and FAKE subfolders. Verify the folder structure after downloading and adapt paths.
- Person 1 creates `splits/train.csv`, `splits/val.csv`, `splits/test.csv` with columns `path,label`. Use the official train/test split and carve 10% of train as validation (seed 42, stratified). **Everyone uses these files. Nobody makes their own split.**
- Images are 32x32. Models may upscale internally (for example, to 224 for CLIP). That is part of each method, not of the data.
- Extra test set: `data/extra_test/{real,fake}/`, about 200 images (about 100 real photos and about 100 AI-generated from a generator other than CIFAKE's), all resized to 32x32. Also provide `splits/extra_test.csv`.
- Distorted test sets: `data/distorted/jpeg_q{90,70,50}/` and `data/distorted/blur_s{0.5,1.0,1.5}/`, made from the CIFAKE test set by `common/distortions.py`. Also provide a CSV for each under `splits/`.

**Reproducibility:** seed everything with `42`. Threshold for label is `0.5` on probability of FAKE. Pin versions in `requirements.txt`.

**Never train or tune on the test set or the extra test set.** Use validation for tuning. The extra test set is for generalization only.

**Compute:** code must run on Google Colab or Kaggle notebooks (GPU) and also on a normal laptop for small prototypes. Save checkpoints and cached features to disk after every run, because sessions disconnect.

**Data size policy ("develop small, run big"):**
- Prototype on about 5,000 images.
- Final runs use the full CIFAKE train set (about 100k) when a run takes under about 1 hour. Otherwise use 50k training images and **write that down in the report section**.
- Always evaluate on the full test set (about 20k), the extra test set, and the distorted sets.

**Evaluation outputs:** `common/evaluate.py` takes a method name, a CSV split, and a loaded model. It writes:
- `results/<method>__<dataset>.json` with accuracy, precision, recall, F1, confusion matrix, ROC-AUC, number of samples, and inference time per image.
- `results/<method>__<dataset>_preds.csv` with `path,label,prob_fake`.

Method names: `random`, `resnet50_noaug`, `resnet50_aug`, `handcrafted_lgbm`, `handcrafted_svm`, `cnn`, `clip_linear`, `clip_knn`.
Dataset names: `cifake_test`, `extra_test`, `jpeg_q90`, `jpeg_q70`, `jpeg_q50`, `blur_s0.5`, `blur_s1.0`, `blur_s1.5`.

**Code quality:** short, readable scripts. Each folder has a `README.md` with the exact commands to train and evaluate. Type hints and docstrings on public functions. No hidden global state. No hardcoded absolute paths (use a `DATA_DIR` environment variable or a config).

## 6. Day-by-day checkpoints

| Day | Goal | Checkpoint |
|---|---|---|
| 1 | Setup, prototypes, proposal | Splits and evaluation script shared by Person 1 within the first ~3 hours; proposal submitted |
| 2 | Full training and feature extraction | Every method produces results on `cifake_test` (critical day) |
| 3 | Comparison experiments, drafts | All results JSONs exist; all report sections drafted |
| 4 | Finish and present | Report PDF, poster, slides, 2-minute video, working demo |

**If time runs short, cut in this order:** (1) Person 2's parameter study, (2) use 50k training images for slow methods, (3) the heatmap in the demo, (4) train one ResNet instead of two, (5) shrink the extra test set to 100 images.

## 7. Person briefs

### Person 1: Data, evaluation, Wang-style ResNet (paper: `wang`)

**Day 1 (ship within ~3 hours):**
1. Download CIFAKE. Create `splits/*.csv` as defined above.
2. Write `common/evaluate.py`, `common/distortions.py`, and the random baseline (`random` method returning uniform random probabilities, seed 42).
3. Push, and tell the team the exact commands.
4. Then start the extra test set (about 200 images, resized to 32x32).

**Day 2:** finish the extra test set. Build the distorted sets. Fine-tune a pretrained ResNet-50 for 2-3 epochs at 64x64 or larger: (a) `resnet50_noaug`, (b) `resnet50_aug` with random Gaussian blur and JPEG compression applied during training (the Wang recipe; apply each with probability about 0.5). Save weights to `models/`.

**Day 3:** run every method on every dataset. Build `results/summary.csv` (rows are methods, columns are datasets) and the "paper claims vs. our results" table (`report/claims_vs_results.md`).

**Day 4:** finalize tables and figures. Verify that a fresh clone runs from the README.

**Deliverable for the report:** `report/person1_wang.md` containing a review of Wang et al., the dataset and split description, the evaluation protocol, and the robustness results.

**Note on scope:** Wang et al. trained on ProGAN/LSUN images. We train on CIFAKE with their augmentation recipe. State this deviation clearly in the report.

### Person 2: Handcrafted features (paper: `handcrafted`)

**Day 1:** prototype HOG, LBP, and DCT feature extraction on about 500 images. Check that the features are sane.

**Day 2:**
- Extract features for the full training set, with multiprocessing (CPU-bound). Cache to `models/handcrafted_features_*.npy`.
- Train LightGBM and a **linear** SVM. Avoid kernel SVMs on 100k samples (too slow).
- Record training time and per-image inference time.
- Implement `handcrafted/predict.py` with the shared interface.

**Day 3:** parameter study: two HOG cell sizes, with vs. without LBP, with vs. without DCT. Plot accuracy vs. setting (`figures/handcrafted_params.png`). Write the report section.

**Day 4:** finalize. Send your best figures to Person 5.

**Deliverable:** `report/person2_handcrafted.md` with a review of the paper, feature descriptions, the parameter study, and speed vs. accuracy.

### Person 3: CNN on CIFAKE (paper: `cifake`, model and accuracy focus)

**Day 1:** read the CIFAKE method section. Write the small CNN and confirm that it trains on about 5,000 images.

**Day 2:**
- Train on the full training set using `splits/train.csv` and `splits/val.csv`.
- **Save the model to `models/cnn.pt` by midday and tell Person 5**, who needs it for Grad-CAM.
- Record accuracy and training curves (`figures/cnn_training.png`).
- Implement `cnn/predict.py` with the shared interface.

**Day 3:** compare your accuracy with the paper's reported figure (about 93%) and note any differences and why. Optionally fine-tune MobileNet. Help Person 1 with the robustness runs. Write the report section.

**Day 4:** finalize.

**Deliverable:** `report/person3_cifake_cnn.md` with a review of CIFAKE (architecture, training, accuracy reproduction), training curves, and obstacles.

### Person 4: CLIP pretrained features (paper: `ojha`)

**Day 1:** read Ojha et al.'s method. Load CLIP (for example, via `open_clip` or Hugging Face `transformers`, ViT-L/14 as in the paper if memory allows, otherwise ViT-B/32 and say so). Extract embeddings for a few images.

**Day 2:**
- Extract embeddings for train, val, test, and the extra test set. Cache to disk (`models/clip_emb_*.npy`).
- Train a linear probe (logistic regression) and a nearest-neighbor classifier (cosine distance; probability of FAKE can come from the k nearest neighbors' vote fraction).
- Implement `clip/predict.py` with the shared interface.

**Day 3:**
- Generalization test: train on CIFAKE, test on the extra test set.
- Failure analysis: pick 8-10 misclassified examples and note patterns (class, image type) in `figures/clip_failures.png`.
- Write the report section.

**Day 4:** finalize.

**Deliverable:** `report/person4_ojha.md` with a review of the paper, the method description, generalization results, and failure cases.

### Person 5: Grad-CAM, demo, repo, report assembly (paper: `cifake`, explainability focus)

**Day 1:**
- Create the repo and folders. Write `.gitignore` (ignore `data/` and `models/`), `requirements.txt`, and the README skeleton.
- Help write and submit the 1-page proposal.
- Build the demo skeleton with a **dummy predictor** (Gradio or Streamlit): upload an image, show verdict and confidence.
- Test Grad-CAM on any pretrained model.

**Day 2:** when Person 3's `models/cnn.pt` arrives, run Grad-CAM on 10-20 real and 10-20 fake images (`gradcam/`, `figures/gradcam_*.png`).

**Day 3:** finish the Grad-CAM comparison. Do the CIFAKE paper's explainability observations hold on our model? Plug the best models into the demo through the shared interface. Start the report, poster, and slide templates.

**Day 4:** assemble the report PDF, poster, and slides from everyone's `report/*.md` files and figures. Record the 2-minute video (a screen recording of the demo with voiceover is enough).

**Deliverable:** `report/person5_cifake_explainability.md` with a review of CIFAKE (explainability focus), the Grad-CAM results, and the demo description. Also the final assembled report, poster, slides, and video.

## 8. Final report must contain

Following the course guidelines: abstract, teaser figure, introduction, approach, experiments and results, qualitative results (successes and failures), conclusion and future work, references.

**Results must include:**
- A table of all methods on all datasets (from `results/summary.csv`), including the random baseline.
- A "paper claims vs. our results" table with a verdict for each paper (reproduced / partly reproduced / not reproduced) and a one-line reason.
- A robustness plot (accuracy vs. distortion strength).
- A speed vs. accuracy comparison (inference time per image).
- Honest notes on deviations: subset sizes, 32x32 extra test set, Wang et al. trained on CIFAKE instead of ProGAN/LSUN, different generator families (GAN in Wang vs. diffusion in CIFAKE).

## 9. Rules for AI agents

1. Stay inside your person's folder. Do not rewrite the shared interface, splits, or evaluation script. Ask Person 1 for changes.
2. Never use test or extra-test data for training or tuning.
3. Do not invent numbers. Every number in the report comes from a file in `results/`. If a result is missing, say so.
4. Do not fabricate paper claims or citations. If unsure what a paper says, tell the human to check the paper.
5. Prefer simple, working code over clever code. Get an end-to-end baseline first, then improve.
6. Keep scripts runnable on Colab/Kaggle. Save intermediate outputs to disk.
7. After finishing a task, list the exact commands to reproduce it and the files you created.
8. When something is blocked or deviates from this plan, say so plainly and propose the smallest workaround.
9. Write plain, human-readable explanations in the report sections. The students must understand and be able to explain everything you write.
