"""Build extra_test (~100 real from CIFAR-100, ~100 AI from Midjourney) at 32x32."""

from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from torchvision.datasets import CIFAR100
from tqdm import tqdm

from evaluate import REPO_ROOT, get_data_dir

HF_DATASET = "ehristoforu/midjourney-images"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
HF_INFO_URL = f"https://huggingface.co/api/datasets/{HF_DATASET}"


def fetch_hf_license() -> str:
    try:
        resp = requests.get(HF_INFO_URL, timeout=15)
        if resp.ok:
            tags = resp.json().get("tags", [])
            for t in tags:
                if isinstance(t, str) and t.startswith("license:"):
                    return t.split("license:", 1)[1]
    except Exception:
        pass
    return "see https://huggingface.co/datasets/ehristoforu/midjourney-images"


def build_extra_test(
    data_dir: Path,
    splits_dir: Path,
    num_per_class: int = 100,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    real_dir = data_dir / "extra_test" / "real"
    fake_dir = data_dir / "extra_test" / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    source_rows: list[dict[str, object]] = []

    # 1. Real images from CIFAR-100 test set (disjoint from CIFAR-10 used in CIFAKE)
    cache_dir = data_dir / ".cache_cifar100"
    cifar100 = CIFAR100(root=str(cache_dir), train=False, download=True)
    indices = list(range(len(cifar100)))
    rng.shuffle(indices)
    selected_real = indices[:num_per_class]

    for i, idx in enumerate(tqdm(selected_real, desc="Saving extra_test real")):
        img, class_id = cifar100[idx]
        class_name = cifar100.classes[class_id]
        rel_path = Path("extra_test") / "real" / f"real_{i:03d}.jpg"
        dst_path = data_dir / rel_path
        img.convert("RGB").resize((32, 32), Image.Resampling.BICUBIC).save(dst_path, format="JPEG", quality=95)
        rows.append({"path": rel_path.as_posix(), "label": 0})
        source_rows.append(
            {
                "path": rel_path.as_posix(),
                "label": 0,
                "source": f"torchvision.datasets.CIFAR100(train=False)[{idx}] ({class_name})",
                "generator": "real_photo",
                "license": "MIT / CIFAR-100 academic benchmark",
            }
        )

    # 2. Fake images from Midjourney (non-CIFAKE generator) via Hugging Face datasets-server
    hf_license = fetch_hf_license()
    collected = 0
    offset = 0
    batch_len = 50
    pbar = tqdm(total=num_per_class, desc="Downloading extra_test fake (Midjourney)")
    while collected < num_per_class:
        resp = requests.get(
            HF_ROWS_URL,
            params={
                "dataset": HF_DATASET,
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": batch_len,
            },
            timeout=30,
        )
        resp.raise_for_status()
        batch_rows = resp.json().get("rows", [])
        if not batch_rows:
            break

        for item in batch_rows:
            if collected >= num_per_class:
                break
            row_idx = item["row_idx"]
            img_url = item["row"]["image"]["src"]
            try:
                img_resp = requests.get(img_url, timeout=20)
                img_resp.raise_for_status()
                with Image.open(io.BytesIO(img_resp.content)) as im:
                    resized = im.convert("RGB").resize((32, 32), Image.Resampling.BICUBIC)
                rel_path = Path("extra_test") / "fake" / f"fake_{collected:03d}.jpg"
                resized.save(data_dir / rel_path, format="JPEG", quality=95)
                rows.append({"path": rel_path.as_posix(), "label": 1})
                source_rows.append(
                    {
                        "path": rel_path.as_posix(),
                        "label": 1,
                        "source": f"hf:{HF_DATASET}[train][{row_idx}]",
                        "generator": "Midjourney (non-CIFAKE)",
                        "license": hf_license,
                    }
                )
                collected += 1
                pbar.update(1)
            except Exception:
                continue
        offset += batch_len
    pbar.close()

    splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(splits_dir / "extra_test.csv", index=False)
    pd.DataFrame(source_rows).to_csv(splits_dir / "extra_test_sources.csv", index=False)
    print(
        f"Saved {len(rows)} extra_test images -> {splits_dir / 'extra_test.csv'} "
        f"(sources: {splits_dir / 'extra_test_sources.csv'})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build extra_test (100 real, 100 Midjourney fake, 32x32).")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--splits-dir", default=str(REPO_ROOT / "splits"))
    parser.add_argument("--num-per-class", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_extra_test(
        data_dir=get_data_dir(args.data_dir),
        splits_dir=Path(args.splits_dir),
        num_per_class=args.num_per_class,
    )
