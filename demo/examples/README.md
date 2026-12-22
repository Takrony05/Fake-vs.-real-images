# Demo examples

Clickable examples shown under the upload box. None of these images is used for training or tuning.

| File | Label | Source |
|---|---|---|
| `ai_midjourney_1.jpg` | AI-generated | Midjourney, Hugging Face dataset `ehristoforu/midjourney-images` (MIT), row 200 |
| `ai_midjourney_2.jpg` | AI-generated | Midjourney, same dataset, row 208 |
| `real_photo_caracal.jpg` | Real | Wikimedia Commons, [Caracal Caracal-001.jpg](https://commons.wikimedia.org/wiki/File:Caracal_Caracal-001.jpg) (CC BY-SA 3.0) |
| `real_photo_ship.jpg` | Real | Wikimedia Commons, [MS Ocean Endeavour, Greenland](https://commons.wikimedia.org/wiki/File:2015-09-18_MS_OCEAN_ENDEAVOUR_-_IMO_7625811,_at_Qeqertarsuaq_Island_(Karrat_Fjord),_Greenland.jpg) (CC BY-SA 4.0) |
| `cifake_real.jpg` | Real | CIFAKE test set (CIFAR-10 photo), 32×32 |
| `cifake_ai.jpg` | AI-generated | CIFAKE test set (Stable Diffusion 1.4), 32×32 |

The general-photo detector's training code skips these files (`general/collect_wikimedia.py`), and the Midjourney rows used for training start at row 1000.
