"""Add high-quality real photos from Wikimedia Commons to the general set.

COCO photos are mostly casual snapshots; professional photos (shallow depth of
field, clean backgrounds) look different, so we add Commons "Featured pictures"
and "Quality images" of everyday subjects. Each file keeps its page URL and
licence in splits/general_sources.csv. Files used as demo samples are skipped.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from evaluate import REPO_ROOT, get_data_dir  # noqa: E402

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "cse429-course-project/1.0 (educational dataset build)"}
CATEGORIES = [
    "Featured pictures of animals", "Featured pictures of birds", "Featured pictures of mammals",
    "Featured pictures of people", "Featured pictures of food and drink", "Featured pictures of landscapes",
    "Featured pictures of architecture", "Featured pictures of vehicles", "Featured pictures of plants",
    "Featured pictures of objects", "Featured pictures of cities", "Featured pictures of insects",
    "Quality images of dogs", "Quality images of cats", "Quality images of people", "Quality images of food",
    "Quality images of cars", "Quality images of flowers", "Quality images of interiors", "Quality images of streets",
]
SKIP = {"File:Caracal Caracal-001.jpg", "File:Dalmatian fetching a stick.jpg",
        "File:Dülmen, Hausdülmen, Golden Retriever -- 2022 -- 5945.jpg",
        "File:2015-09-18 MS OCEAN ENDEAVOUR - IMO 7625811, at Qeqertarsuaq Island (Karrat Fjord), Greenland.jpg"}


def get(params: dict) -> dict:
    for attempt in range(8):
        r = requests.get(API, params={**params, "format": "json"}, headers=HEADERS, timeout=60)
        if r.status_code == 200 and r.text.startswith("{"):
            return r.json()
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=60)
    ap.add_argument("--categories", nargs="*", default=None, help="override the category list; prefix 'deep:' to include subcategories")
    ap.add_argument("--max-pages", type=int, default=1, help="result pages to read per category (gcmcontinue)")
    a = ap.parse_args()
    data_dir = get_data_dir(None)
    out_dir = data_dir / "general" / "real"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cat in a.categories or CATEGORIES:
        info = dict(prop="imageinfo", iiprop="url|extmetadata|mime", iiurlwidth=768)
        if cat.startswith("deep:"):
            # Search the category and all its subcategories (most wildlife photos sit in subcategories).
            params = dict(action="query", generator="search", gsrsearch=f'deepcat:"{cat[5:]}" filetype:bitmap',
                          gsrnamespace=6, gsrlimit=min(a.per_category, 50), **info)
        else:
            params = dict(action="query", generator="categorymembers", gcmtitle="Category:" + cat, gcmtype="file",
                          gcmlimit=a.per_category, **info)
        pages = []
        for _ in range(a.max_pages):
            res = get(params)
            pages += list(res.get("query", {}).get("pages", {}).values())
            if "continue" not in res:
                break
            params = {**params, **res["continue"]}
        n = 0
        for pg in pages:
            ii = pg.get("imageinfo", [{}])[0]
            if pg["title"] in SKIP or ii.get("mime") != "image/jpeg" or "thumburl" not in ii:
                continue
            rel = Path("general") / "real" / f"wm_{pg['pageid']}.jpg"
            try:
                if not (data_dir / rel).exists():
                    c = requests.get(ii["thumburl"], headers=HEADERS, timeout=60)
                    c.raise_for_status()
                    im = Image.open(io.BytesIO(c.content)).convert("RGB")
                    w, h = im.size
                    s = 256 / min(w, h)
                    im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.Resampling.BICUBIC).save(data_dir / rel, format="JPEG", quality=90)
                    time.sleep(0.5)
                lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
                rows.append({"path": rel.as_posix(), "label": 0, "source": f"{ii['descriptionurl']} ({lic})", "generator": "real_photo_pro"})
                n += 1
            except Exception:
                continue
        print(cat, n, flush=True)
        time.sleep(1)
    out = REPO_ROOT / "splits" / "general_sources.csv"
    old = pd.read_csv(out)
    df = pd.concat([old[~old.path.isin([r["path"] for r in rows])], pd.DataFrame(rows)])
    df.to_csv(out, index=False)
    print(f"added {len(rows)} Wikimedia photos; total {len(df)}")


if __name__ == "__main__":
    main()
