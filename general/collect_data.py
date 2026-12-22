"""Collect a full-size real vs. AI image set for the general-photo detector.

Real:  COCO 2017 train photos (images.cocodataset.org, listed via HF phiyodr/coco2017).
Fake:  ELSA D3 (elsaEU/ELSA_D3: DeepFloyd IF, SD 1.4, SD 2.1, SDXL),
       Midjourney (ehristoforu/midjourney-images, MIT, rows >= 1000 so it never
       overlaps extra_test or the demo samples), DALL-E 3 (ehristoforu/dalle-3-images, MIT).

Every image is normalised the same way (short side 256, JPEG q90) so that file
format and size cannot separate the classes. Output: data/general/{real,fake}/
and splits/general_sources.csv (path, label, source, generator).
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from evaluate import REPO_ROOT, get_data_dir  # noqa: E402

ROWS = "https://datasets-server.huggingface.co/rows"


def normalise(content: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(content)).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    return im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.Resampling.BICUBIC)


def rows(dataset: str, split: str, offset: int, n: int):
    out = []
    while len(out) < n:
        for attempt in range(8):
            r = requests.get(ROWS, params=dict(dataset=dataset, config="default", split=split, offset=offset, length=min(100, n - len(out))), timeout=60)
            if r.status_code != 429:
                break
            time.sleep(10 * (attempt + 1))
        r.raise_for_status()
        batch = r.json()["rows"]
        if not batch:
            break
        out += batch
        offset += len(batch)
    return out


def jobs(n_real: int, n_elsa_rows: int, n_mj: int, n_dalle: int, off: dict[str, int]):
    for it in rows("phiyodr/coco2017", "train", off["real"], n_real):
        yield it["row"]["coco_url"], 0, f"coco2017:{it['row']['file_name']}", "real_photo"
    for it in rows("elsaEU/ELSA_D3", "train", off["elsa"], n_elsa_rows):
        for g in range(4):
            yield it["row"][f"image_gen{g}"]["src"], 1, f"elsa_d3:{it['row']['id']}:gen{g}", it["row"][f"model_gen{g}"]
    for it in rows("ehristoforu/midjourney-images", "train", 1000 + off["mj"], n_mj):
        yield it["row"]["image"]["src"], 1, f"midjourney-images[{it['row_idx']}]", "Midjourney"
    for it in rows("ehristoforu/dalle-3-images", "train", off["dalle"], n_dalle):
        yield it["row"]["image"]["src"], 1, f"dalle-3-images[{it['row_idx']}]", "DALL-E 3"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-real", type=int, default=1600)
    p.add_argument("--n-elsa-rows", type=int, default=200)
    p.add_argument("--n-mj", type=int, default=400)
    p.add_argument("--n-dalle", type=int, default=400)
    p.add_argument("--round", type=int, default=0, help="collection round; later rounds skip rows used before")
    p.add_argument("--real-offset", type=int, default=0)
    p.add_argument("--elsa-offset", type=int, default=0)
    p.add_argument("--mj-offset", type=int, default=0)
    p.add_argument("--dalle-offset", type=int, default=0)
    a = p.parse_args()
    data_dir = get_data_dir(None)
    for c in ("real", "fake"):
        (data_dir / "general" / c).mkdir(parents=True, exist_ok=True)
    off = {"real": a.real_offset, "elsa": a.elsa_offset, "mj": a.mj_offset, "dalle": a.dalle_offset}
    todo = list(jobs(a.n_real, a.n_elsa_rows, a.n_mj, a.n_dalle, off))
    print(f"{len(todo)} images to fetch")

    def fetch(i_job):
        i, (url, label, source, gen) = i_job
        rel = Path("general") / ("fake" if label else "real") / f"r{a.round}_{i:05d}.jpg" if a.round else f"{i:05d}.jpg"
        dst = data_dir / rel
        try:
            if not dst.exists():
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                normalise(r.content).save(dst, format="JPEG", quality=90)
            return {"path": rel.as_posix(), "label": label, "source": source, "generator": gen}
        except Exception:
            return None

    with ThreadPoolExecutor(8) as ex:
        res = [r for r in ex.map(fetch, enumerate(todo)) if r]
    df = pd.DataFrame(res)
    out = REPO_ROOT / "splits" / "general_sources.csv"
    if a.round and out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old.path.isin(df.path)], df])
    df.to_csv(out, index=False)
    print(df.groupby(["label", "generator"]).size())


if __name__ == "__main__":
    main()
