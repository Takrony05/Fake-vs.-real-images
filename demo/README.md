# Upload demo (`demo/`), Person 5

Gradio app: upload an image (or pick an example) and see whether it looks real or AI-generated, what every model thinks, what the CIFAKE models actually see (the image at 32×32), and a Grad-CAM heatmap from the CIFAKE CNN.

## How the verdict is made

- **Small images (up to 64 px on the longest side)** look like CIFAKE, so every model votes. Each vote counts by how far that model's CIFAKE test accuracy is above chance (accuracy − 0.5).
- **Full-size photos** are judged by our general-photo detector (`general/`): a classifier we trained on CLIP image features from CIFAKE plus full-size real photos and images from several AI generators. The seven paper models are still listed for comparison, but they do not change this verdict, because they were trained only on 32×32 images.
- If the general detector's score is between 35% and 65%, the demo says **Hard to tell** instead of guessing. On the de-duplicated held-out test photos (`splits/general_test_clean.csv`) this happens for 5.2% of images, and the firm answers are 97.2% correct.

Every method is loaded through its shared `predict.py` (`load_model` / `predict`). Methods whose weights are missing from `models/` are skipped with a `[skip]` line in the terminal.

## Commands

```bash
pip install -r requirements.txt -r handcrafted/requirements.txt -r demo/requirements.txt open_clip_torch

# Weights in models/ (Drive links in each method's README):
#   cnn.pt, resnet50_aug.pt, resnet50_noaug.pt, clip_linear.joblib, clip_knn.joblib,
#   handcrafted_lgbm.joblib, handcrafted_svm.joblib, general_clip.joblib (general/README.md)

python demo/app.py            # open http://127.0.0.1:7860
python demo/app.py --share    # public link, e.g. when running on Colab
python demo/app.py --dummy    # no weights needed: random baseline only (UI check)
```

## Accessibility

- The verdict uses an icon **and** a text label, never colour alone, and is announced to screen readers (`role="status"`, `aria-live="polite"`).
- The confidence bar is a `meter` with its value in text and in its accessible name.
- The model table has a caption and column headers, and scrolls inside its own region on narrow screens.
- Example thumbnails have descriptive accessible names. Everything works with the keyboard, focus rings are visible, text meets WCAG AA contrast, and animations are turned off for users who ask for reduced motion.

## Notes

- Every CIFAKE model works at 32×32, so large uploads are downscaled. The "what the CIFAKE models see" panel makes this visible.
- The examples and their sources are listed in `examples/README.md`. None of them is used for training.
