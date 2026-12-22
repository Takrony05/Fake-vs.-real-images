# General-photo detector (`general/`), Person 5

The seven paper models only know 32×32 CIFAKE images, so they often fail on full-size photos. This folder trains **our own classifier on CLIP image features** that also works on full-size photos. The demo uses it as the verdict for any image larger than 64 px.

- **Backbone:** frozen, pretrained OpenAI CLIP image encoder (the same idea as Ojha et al. and Person 4's `clip/`). We do not train it.
- **Backbone size:** CLIP ViT-B/32 (as in `clip/`). We tried ViT-B/16 and ViT-L/14, but extracting their features for about 13,000 images takes 2 to 5 hours on a laptop CPU, so we kept ViT-B/32.
- **What we train:** a classifier on L2-normalised CLIP features. `train.py` tries logistic regression (C = 1, 10, 100), an RBF-kernel SVM with calibrated probabilities (C = 3, 10) and a one-hidden-layer MLP, and keeps the one with the best accuracy on a 15% validation slice of the training data (balanced class weights, seed 42). The RBF SVM with C = 10 won in both training rounds.
- **Same preprocessing for every image** (`common_prep.py`): resize the short side to 256 px, then a JPEG quality-90 round trip, so file format and size cannot separate real from fake.

## Data

| Class | Source | Licence |
|---|---|---|
| Real | COCO 2017 train photos (`images.cocodataset.org`, listed through the Hugging Face dataset `phiyodr/coco2017`) | COCO / Flickr licences per image |
| Real | Wikimedia Commons "Featured pictures", "Quality images" and their subcategories (professional photos: wildlife, birds, insects, dogs, people, food, flowers) | Per file, recorded in `splits/general_sources.csv` |
| Real | CIFAKE train (CIFAR-10), 2,000 images | as CIFAKE |
| Fake | ELSA D3 (`elsaEU/ELSA_D3`): Stable Diffusion 1.4, 2.1, XL and DeepFloyd IF | see dataset card |
| Fake | Midjourney (`ehristoforu/midjourney-images`, rows from 1000 on) | MIT |
| Fake | DALL-E 3 (`ehristoforu/dalle-3-images`) | MIT |
| Fake | CIFAKE train (Stable Diffusion 1.4), 2,000 images | as CIFAKE |

The full-size set (12,913 images: 7,113 real, 5,800 AI) is split 80 / 20, stratified by generator with seed 42, into `splits/general_train.csv` and `splits/general_test.csv`. The held-out 20% is never used for training or tuning. CIFAKE test and `extra_test` are evaluation only, as everywhere in the project.

**Two training rounds.** Round 1 used 8,551 full-size images. Professional real photos (shallow depth of field, wildlife) were its weakest real group (93.7%), and their nearest training images in CLIP space were a mix of real photos and Stable Diffusion images. Round 2 added about 2,500 professional photos and 2,600 AI images. Images that were already split kept their side (`train.py --keep-split _v1`), so round 1's test images were never trained on. Only the new images were split 80 / 20.

## Results (current model, round 2)

| Held-out set | Accuracy |
|---|---:|
| Full-size test photos, de-duplicated (2,179; ROC-AUC 0.992) | 95.50% |
| CIFAKE test, balanced 2,000-image subset | 92.85% |
| `extra_test` (200 files, 150 distinct images; Midjourney is not a new generator for this model) | 79.50% |

**De-duplication.** Midjourney and DALL-E 3 images often appear more than once in their source datasets, so some test photos had a near-identical copy in training. `dedup_eval.py` drops every test photo whose CLIP features have cosine similarity 0.95 or more with a training photo: 406 of 2,585 (171 Midjourney, 174 DALL-E 3, 60 real, 1 SDXL), leaving `splits/general_test_clean.csv`. On all 2,585 photos the model scored 96.09%, which overstates it.

By source (de-duplicated test photos): everyday photos 97.8%, professional photos 96.0%, Midjourney 98.0%, DALL-E 3 97.8%, SDXL 97.2%, DeepFloyd IF 95.6%, SD 1.4 90.0%, SD 2.1 86.1%.

**Round 1 vs round 2 on the same 2,179 de-duplicated test photos** (`dedup_eval.py`): accuracy 93.3% → 95.5%, AI images missed 93 → 58, real photos flagged as AI 52 → 40, "hard to tell" answers (score 0.35 to 0.65) 7.7% → 5.2%.

## Trained model

Download `general_clip.joblib` (3.6 MB) from [Google Drive](https://drive.google.com/file/d/1hedOipojl8w4-qhtIMrMn2AwtggOTSEP/view?usp=drivesdk) and put it in `models/`. The demo then uses it for full-size photos.

To fit Drive, the file is packed (`pack_model.py`): the SVM's support vectors are stored once, in half precision, and xz-compressed. `predict.py` unpacks it automatically. Half precision changes 1 of 19,104 cached predictions, and all results above are measured on the packed file (`evaluate_card.py`).

## Commands

```bash
python general/collect_data.py                       # round 0: 1,600 real + 1,600 AI images
python general/collect_data.py --round 1 --n-real 2400 --real-offset 1600 --n-elsa-rows 300 --elsa-offset 200 \
    --n-mj 400 --mj-offset 400 --n-dalle 400 --dalle-offset 400
python general/collect_wikimedia.py                  # professional real photos
python general/train.py                              # round 1: CLIP ViT-B/32 -> models/general_clip.joblib

# Round 2: more AI images and professional photos (deep: includes subcategories), keeping round 1's split
python general/collect_data.py --round 2 --n-real 0 --n-elsa-rows 400 --elsa-offset 500 --n-mj 300 --mj-offset 800 --n-dalle 300 --dalle-offset 800
python general/collect_wikimedia.py --per-category 50 --max-pages 16 --categories "deep:Quality images of mammals"
python general/collect_wikimedia.py --per-category 50 --max-pages 12 --categories "deep:Quality images of birds"
python general/collect_wikimedia.py --per-category 50 --max-pages 5 --categories "deep:Quality images of insects" \
    "deep:Quality images of reptiles" "deep:Quality images of dogs" "deep:Featured pictures of people"
python general/train.py --keep-split _v1 --tag _v2  # -> models/general_clip_v2.joblib
python general/compare.py --old models/general_clip_v1.joblib --new models/general_clip_v2.joblib

# Pack for Drive and score the packed file
python general/pack_model.py models/general_clip_v2.joblib models/general_clip.joblib
python general/evaluate_card.py models/general_clip.joblib
python general/dedup_eval.py --models models/general_clip_v1.joblib models/general_clip.joblib   # de-duplicated test score
```

Features are cached in `models/general_emb_*.npz`, so re-running only embeds new images. `compare.py`, `evaluate_card.py` and `dedup_eval.py` read this cache, so run `train.py` (with the data collected) before them. Only `predict.py` and the demo work with the Drive model alone.
