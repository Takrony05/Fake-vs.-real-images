# Person 3 Handoff (`person3-cnn`)

Branch: `person3-cnn` | Model checkpoint (local, gitignored): `models/cnn.pt`
Size: `2,482,780` bytes (`2.37 MB`) | SHA-256: `5b83ce1347e29469b346f3f441da7a6051fab35142124ab6ad36478d175562ef`

---

## 1. Short Message for Person 5 (Grad-CAM & Demo)

> Hi Person 5, the trained CIFAKE CNN weights (`models/cnn.pt`, 2.37 MB, SHA-256 `5b83ce1347e29469b346f3f441da7a6051fab35142124ab6ad36478d175562ef`) are ready.
> **Download link:** https://drive.google.com/drive/folders/14Ek3d40XoJdabkGbm_M5pCZWUHHTgYHp
> Save the file to `models/cnn.pt`. It uses the shared interface in `cnn/predict.py` and exposes `net.conv3` (`Conv2d(64, 128, kernel_size=3, padding=1)`) for Grad-CAM:
>
> ```python
> from PIL import Image
> from cnn.predict import load_model, predict, predict_batch
>
> bundle = load_model("models/cnn.pt")
> net = bundle["net"]
> target_layer = net.conv3  # same as net.get_target_layer(); act/grad shape: (1, 128, 8, 8)
>
> img = Image.open("some_image.jpg").convert("RGB")
> prob_fake = predict(bundle, img)  # float in [0, 1]; 0 = REAL, 1 = FAKE
> ```

Verified locally on 6 images from `splits/test.csv`:
- `predict_batch` returned shape `(6,)`, `dtype=float64`, all values in `[0, 1]`.
- `predict` matched `predict_batch` within `1e-6`.
- Forward and backward hooks on `net.get_target_layer()` (`net.conv3`) returned activation and gradient shapes `(1, 128, 8, 8)` on a `(1, 3, 32, 32)` tensor.

---

## 2. Checklist for the Repo Owner to Merge

**What `person3-cnn` contains (28 files vs. `main`, plus this handoff file):**
- `cnn/` — `__init__.py`, `model.py`, `dataset.py`, `train.py`, `predict.py`, `plot_figures.py`, `README.md`.
- `results/` — `cnn_training_history.json` and `cnn__<dataset>.json` + `cnn__<dataset>_preds.csv` for all 8 datasets (`cifake_test`, `extra_test`, `jpeg_q90`, `jpeg_q70`, `jpeg_q50`, `blur_s0.5`, `blur_s1.0`, `blur_s1.5`).
- `figures/` — `cnn_training.png`, `cnn_robustness.png`, `cnn_confusion_matrix.png`.
- `report/` — `person3_cifake_cnn.md` and `person3_handoff.md`.
- No files in `common/`, `splits/`, `data/`, `models/`, or any other person's folder were edited or committed.

**After merging `person3-cnn` into `main`:**
1. Download `models/cnn.pt` from the shared Drive link if you want to rerun evaluation or Grad-CAM.
2. Run `python common/run_all.py` (or rebuild `results/summary.csv` from the existing `results/cnn__*.json` files) to populate the `cnn` row in `results/summary.csv`.
3. Run `python common/plot_results.py` to refresh `figures/robustness_plot.png` and `figures/speed_vs_accuracy.png` with `cnn` included.
4. Update `report/claims_vs_results.md` (currently shows `cnn` as Pending) using `results/cnn__cifake_test.json` (`96.48%` accuracy, `0.9950` ROC-AUC, `0.259 ms/img`).
5. Update `README.md` Current Results table for the `cnn` row.

---

## 3. Number Audit (`report/person3_cifake_cnn.md` and `cnn/README.md`)

| Number in Report / README | Source File | Match? |
|---|---|---|
| `618,497` trainable parameters | `results/cnn_training_history.json` (`trainable_params`) | Yes |
| `2.37 MB` checkpoint (`2,482,780` bytes) | Local `models/cnn.pt` file stat | Yes |
| `90,000` train / `10,000` val samples | `results/cnn_training_history.json` (`train_samples`, `val_samples`) | Yes |
| `12` epochs, batch size `128`, `lr = 0.001`, `weight_decay = 0.0001`, `dropout = 0.5`, `seed = 42` | `results/cnn_training_history.json` | Yes |
| `1,006.2 s` total training time (~16.8 min) | `results/cnn_training_history.json` (`total_train_time_sec`) | Yes |
| Best epoch `12`: `val_acc = 96.58%`, `val_loss = 0.0914`, `train_acc = 97.62%` | `results/cnn_training_history.json` | Yes |
| Epoch 2 `val_acc = 90.19%`, epoch 3 `93.69%`, epoch 8 `93.08%`, epochs 9–12 `96.24% -> 96.27% -> 96.46% -> 96.58%` | `results/cnn_training_history.json` (`history`) | Yes |
| Epoch time range `71.42–98.99 s` | `results/cnn_training_history.json` (`history[*].epoch_time_sec`) | Yes |
| `cifake_test`: `n=20,000`, acc `96.48%`, prec `96.51%`, rec `96.45%`, F1 `96.48%`, AUC `0.9950`, `0.259 ms/img`, CM `[[9651, 349], [355, 9645]]` | `results/cnn__cifake_test.json` | Yes |
| `extra_test`: `n=200`, acc `60.00%`, prec `83.33%`, rec `25.00%`, F1 `38.46%`, AUC `0.8323`, `0.371 ms/img`, CM `[[95, 5], [75, 25]]` | `results/cnn__extra_test.json` | Yes |
| `jpeg_q90`: `n=20,000`, acc `96.36%`, prec `96.56%`, rec `96.14%`, F1 `96.35%`, AUC `0.9945`, `0.341 ms/img`, CM `[[9657, 343], [386, 9614]]` | `results/cnn__jpeg_q90.json` | Yes |
| `jpeg_q70`: `n=20,000`, acc `96.11%`, prec `94.51%`, rec `97.92%`, F1 `96.18%`, AUC `0.9945`, `0.316 ms/img`, CM `[[9431, 569], [208, 9792]]` | `results/cnn__jpeg_q70.json` | Yes |
| `jpeg_q50`: `n=20,000`, acc `93.81%`, prec `90.67%`, rec `97.66%`, F1 `94.03%`, AUC `0.9888`, `0.290 ms/img`, CM `[[8995, 1005], [234, 9766]]` | `results/cnn__jpeg_q50.json` | Yes |
| `blur_s0.5`: `n=20,000`, acc `80.72%`, prec `99.58%`, rec `61.69%`, F1 `76.18%`, AUC `0.9777`, `0.299 ms/img`, CM `[[9974, 26], [3831, 6169]]` | `results/cnn__blur_s0.5.json` | Yes |
| `blur_s1.0`: `n=20,000`, acc `64.18%`, prec `96.19%`, rec `29.52%`, F1 `45.18%`, AUC `0.8156`, `0.339 ms/img`, CM `[[9883, 117], [7048, 2952]]` | `results/cnn__blur_s1.0.json` | Yes |
| `blur_s1.5`: `n=20,000`, acc `70.97%`, prec `83.98%`, rec `51.83%`, F1 `64.10%`, AUC `0.8082`, `0.340 ms/img`, CM `[[9011, 989], [4817, 5183]]` | `results/cnn__blur_s1.5.json` | Yes |
| JPEG drop clean -> Q=50: `2.67` pp | `96.48% - 93.81%` from `results/cnn__cifake_test.json` and `results/cnn__jpeg_q50.json` | Yes |
| `resnet50_aug` on `blur_s1.5`: `92.94%` | `results/resnet50_aug__blur_s1.5.json` | Yes |
| Prototype: `88.60%` val acc in `12.8 s` (~4.2 s/epoch) | Marked `[no source file]` in report (prototype JSON not committed) | Flagged |
| Windows NTFS preload speed (~110–135 img/s) | Marked `[no source file]` in report (observed from stdout progress bar) | Flagged |

---

## 4. Paper-Claim Flags: Human Must Verify Against the Paper

Every statement below describes what Bird & Lotfi (2024, `arXiv:2303.14126`) reportedly says or does. A human must check the PDF before final report submission:

| Location in `report/person3_cifake_cnn.md` | Exact Statement |
|---|---|
| §1, line 5 | "Jordan J. Bird and Ahmad Lotfi, *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*, IEEE Access, 2024 (`arXiv:2303.14126`)." |
| §1, line 7 | "The paper introduces **CIFAKE**, which reportedly contains 120,000 balanced `32x32` RGB images spanning the 10 CIFAR-10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)." |
| §1, line 7 | "Half of the images are real CIFAR-10 photographs (`label = 0`), and the other half are reported as synthetic images generated with a latent diffusion model (`label = 1`)." |
| §1, line 9 | "Bird & Lotfi train standard Convolutional Neural Networks (CNNs) described as using `Conv2D`, `MaxPooling2D`, `Flatten`, and `Dense` layers to classify real vs. AI-generated images." |
| §1, line 9 | "After tuning across a reported 36 network topologies, the paper reports a peak CNN accuracy of about **92.98%** (summarized as ~93% in `AGENTS.md`) on the CIFAKE test set." |
| §1, line 9 | "The paper also reports using Grad-CAM to highlight which regions of the image drive predictions" |
| §3, line 57 | "Validation accuracy crossed the paper's reported ~92.98% mark by **epoch 3** (93.69%)." |
| §5, line 94 | "A CNN classifies real vs. latent-diffusion fakes on CIFAKE at about 93% accuracy (the paper reports ~92.98%)." |

---

## 5. Extra-Test-Set Note

Because `data/` is gitignored and was not present locally, `data/extra_test/` was regenerated locally using Person 1's script without touching `splits/`:

- **Command:** `python common/prepare_extra_test.py --splits-dir "<scratch>/tmp_splits"` (default `--num-per-class 100`, `seed=42`).
- **Counts & sources:** 100 REAL images from `torchvision.datasets.CIFAR100(train=False)` + 100 FAKE images from Hugging Face `ehristoforu/midjourney-images` (resized to `32x32` and saved as JPEG quality 95).
- **Match check:** Comparing the regenerated `<scratch>/tmp_splits/extra_test.csv` and `extra_test_sources.csv` against the committed `splits/extra_test.csv` and `splits/extra_test_sources.csv` returned **0 differences** (exact same file paths, labels, and source rows).
- **Distorted sets:** Regenerated locally via `python common/distortions.py --splits-dir "<scratch>/tmp_splits"` so committed `splits/*.csv` were untouched.

**Question for Person 1:** Can you confirm that the `data/extra_test/` images on the team's Drive (or in your local run) are byte-identical (same Midjourney image downloads) to the ones matching `splits/extra_test_sources.csv`, so that our `60.00%` / `0.8323` AUC score is directly comparable with ResNet-50 and the other methods?

---

## 6. Plain-Language Explainer (12 Q&A for Instructors)

1. **What problem does our CNN solve?**
   It takes one `32x32` RGB image and outputs a probability between `0` and `1` that the image is AI-generated (`FAKE`). Values `>= 0.5` are labeled `FAKE` (`1`), and `< 0.5` are labeled `REAL` (`0`).

2. **Why use a small 3-block CNN instead of a giant pretrained model?**
   CIFAKE images are tiny (`32x32`). A compact CNN with `618,497` trainable parameters (`2.37 MB`) matches the input size naturally, trains from scratch on all `90,000` training images on CPU (`1,006.2 s`), and runs inference in `0.259 ms/image` on `cifake_test`.

3. **What does each convolutional block do?**
   Each block applies a `3x3` convolution (`32`, then `64`, then `128` channels) to detect local patterns (edges, textures, fine synthesis artifacts), `ReLU` to add non-linearity, and `MaxPool2d(2x2)` to halve the spatial size (`32x32 -> 16x16 -> 8x8 -> 4x4`) so later layers see larger patterns.

4. **What does the classifier head do?**
   It flattens the `128x4x4` feature map into `2,048` numbers, passes them through a `Linear(2048, 256)` + `ReLU` layer, and then outputs a single logit with `Linear(256, 1)`. Applying `sigmoid` turns that logit into a probability.

5. **Why did we add BatchNorm after each convolution?**
   BatchNorm normalizes activations inside each mini-batch, which stabilizes training and lets us use a standard `1e-3` Adam learning rate smoothly without diverging.

6. **Why did we use Dropout (`0.5`)?**
   Dropout randomly turns off half of the `256` hidden neurons during training. That prevents the model from memorizing training images and helps it generalize to unseen test images (`96.48%` test accuracy vs. `97.62%` final training accuracy).

7. **Why did we add random horizontal flip augmentation?**
   Flipping a photo or AI image left-to-right does not change whether it is real or fake. It doubles the visual variety during training at almost zero cost, without altering blur or JPEG characteristics.

8. **Why did we use cosine learning-rate decay?**
   We started with `lr = 0.001` to learn fast, then decayed the learning rate smoothly to `0` over `12` epochs. That calmed down the mid-training validation spikes (epoch 2: `90.19%`, epoch 8: `93.08%`) and pushed validation accuracy steadily to `96.58%` at epoch 12.

9. **Why is our accuracy (`96.48%`) higher than the paper's reported `~92.98%`?**
   We did not copy the paper's exact un-regularized baseline architecture or hyperparameter search. Adding `BatchNorm2d`, `Dropout(0.5)`, horizontal flip augmentation, and cosine LR decay in PyTorch gave a `+3.50` percentage-point boost on the same `20,000`-image `cifake_test` split.

10. **What do the JPEG and blur robustness numbers tell us?**
    Under JPEG compression down to `Q=50`, accuracy only drops from `96.48%` to `93.81%` (`-2.67` pp). Under Gaussian blur, however, accuracy drops sharply to `80.72%` (`sigma=0.5`), `64.18%` (`sigma=1.0`), and `70.97%` (`sigma=1.5`) because the CNN was not trained with blur augmentation — unlike `resnet50_aug`, which stays at `92.94%` at `sigma=1.5`.

11. **Why did `extra_test` have `60.00%` accuracy but `0.8323` ROC-AUC?**
    ROC-AUC measures ranking (whether fakes get higher scores than reals). Accuracy at threshold `0.5` measures calibration. On `extra_test`, the model caught `95/100` real images but only `25/100` Midjourney fakes at `0.5`, showing it still separates many fakes above reals by score, just shifted downward for a new generator.

12. **What are the main limits of this model?**
    First, it only trains on `32x32` CIFAKE images (one diffusion generator family), so it loses accuracy on unseen generators like Midjourney (`60.00%`). Second, it breaks under Gaussian blur (`64.18%` at `sigma=1.0`) without blur augmentation. Third, its `blur_s1.5` accuracy (`70.97%`) slightly rebounds over `blur_s1.0` (`64.18%`) even though ROC-AUC falls (`0.8156 -> 0.8082`), showing threshold sensitivity under heavy blur.

