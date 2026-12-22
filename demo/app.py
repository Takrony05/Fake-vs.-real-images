"""Upload demo: real vs. AI-generated image detection with every trained method.

Each method is loaded through its shared ``<folder>/predict.py`` interface
(``load_model`` / ``predict``). Methods whose weights are missing from
``models/`` are skipped, so the demo runs with whatever you have downloaded.
The CIFAKE CNN also shows a Grad-CAM heatmap of the regions behind its verdict.

Usage:
    python demo/app.py                 # http://127.0.0.1:7860
    python demo/app.py --share         # public link (e.g. from Colab)
    python demo/app.py --dummy         # no weights needed: random predictor only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT, REPO_ROOT / "common"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate import load_predict_module  # noqa: E402

MODELS_DIR = REPO_ROOT / "models"

# (display name, method key, predict.py, weights file or None)
METHODS: list[tuple[str, str, Path, Path | None]] = [
    ("Small CNN (CIFAKE, Bird & Lotfi)", "cnn", REPO_ROOT / "cnn" / "predict.py", MODELS_DIR / "cnn.pt"),
    ("ResNet-50 + blur/JPEG aug (Wang et al.)", "resnet50_aug", REPO_ROOT / "wang_resnet" / "predict.py", MODELS_DIR / "resnet50_aug.pt"),
    ("ResNet-50, no aug (Wang et al.)", "resnet50_noaug", REPO_ROOT / "wang_resnet" / "predict.py", MODELS_DIR / "resnet50_noaug.pt"),
    ("CLIP linear probe (Ojha et al.)", "clip_linear", REPO_ROOT / "clip" / "predict.py", MODELS_DIR / "clip_linear.joblib"),
    ("CLIP k-NN (Ojha et al.)", "clip_knn", REPO_ROOT / "clip" / "predict.py", MODELS_DIR / "clip_knn.joblib"),
    ("Handcrafted + LightGBM", "handcrafted_lgbm", REPO_ROOT / "handcrafted" / "predict.py", MODELS_DIR / "handcrafted_lgbm.joblib"),
    ("Handcrafted + linear SVM", "handcrafted_svm", REPO_ROOT / "handcrafted" / "predict.py", MODELS_DIR / "handcrafted_svm.joblib"),
]
# Our general-photo detector: CLIP ViT-B/32 + logistic regression trained on CIFAKE plus
# full-size real/AI photos (general/). Used as the verdict for general photos.
GENERAL = ("General-photo detector (ours: CLIP + full-size training mix)", "general_clip", REPO_ROOT / "general" / "predict.py", MODELS_DIR / "general_clip.joblib")
CIFAKE_MAX_SIDE = 64  # images this small are treated as CIFAKE-like (CIFAKE is 32x32)
UNSURE_BAND = (0.35, 0.65)  # general-detector scores in this range are shown as "Hard to tell"
DUMMY = ("Random baseline (dummy)", "random", REPO_ROOT / "common" / "random_predict.py", None)


def load_accuracies() -> dict[str, dict[str, float]]:
    """Read clean and extra-test accuracy per method from results/summary.csv."""
    import pandas as pd

    accs: dict[str, dict[str, float]] = {}
    path = REPO_ROOT / "results" / "summary.csv"
    if path.exists():
        df = pd.read_csv(path).set_index("method")
        accs = {m: {"cifake_test": row.get("cifake_test"), "extra_test": row.get("extra_test")} for m, row in df.iterrows()}
    # summary.csv can lag behind; fill gaps from results/<method>__<dataset>.json.
    for _, key, _, _ in METHODS + [GENERAL]:
        for dataset in ("cifake_test", "extra_test"):
            current = accs.get(key, {}).get(dataset)
            if current is not None and current == current:
                continue
            json_path = REPO_ROOT / "results" / f"{key}__{dataset}.json"
            if key == "general_clip" and dataset == "cifake_test":
                json_path = REPO_ROOT / "results" / "general_clip__cifake_test_2k.json"
            if json_path.exists():
                accs.setdefault(key, {})[dataset] = json.loads(json_path.read_text())["accuracy"]
    return accs


def load_methods(dummy: bool) -> list[dict[str, Any]]:
    """Load every method whose weights exist. Print why the others were skipped."""
    specs = [DUMMY] if dummy else METHODS + [GENERAL]
    loaded = []
    for name, key, predict_path, weights in specs:
        if weights is not None and not weights.exists():
            print(f"[skip] {name}: {weights.relative_to(REPO_ROOT)} not found")
            continue
        try:
            module = load_predict_module(predict_path)
            model = module.load_model(str(weights) if weights else None)
        except Exception as exc:  # missing optional dependency, bad file, ...
            print(f"[skip] {name}: {type(exc).__name__}: {exc}")
            continue
        print(f"[ok]   {name}")
        loaded.append({"name": name, "key": key, "module": module, "model": model})
    if not loaded:
        print("No trained models found in models/. Falling back to the random baseline.")
        return load_methods(dummy=True) if not dummy else []
    return loaded


def gradcam_overlay(cnn_model: dict, image: Image.Image) -> tuple[Image.Image, str]:
    from gradcam.cam import cnn_gradcam, overlay

    # Maps from block 3 after BatchNorm + ReLU (what the classifier actually uses).
    res = cnn_gradcam(cnn_model, [image], layer="post_relu")[0]
    small = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    return overlay(small, res.cam, alpha=0.45, size=256), res.explained_class


CSS = """
:root { --verdict-fake: #b42318; --verdict-real: #067647; --verdict-unsure: #8a5a00; }
.gradio-container { max-width: 1180px !important; margin-inline: auto !important; overflow-x: clip; }
.toast-wrap { max-width: 100vw; }
html, body { overflow-x: clip; }
@media (max-width: 480px) { .gradio-container { padding-inline: 12px !important; } }
#app-header h1 { font-size: 1.75rem; line-height: 1.15; margin: 0 0 4px; text-wrap: balance; }
#app-header p { margin: 0; max-width: 68ch; color: var(--body-text-color-subdued); text-wrap: pretty; }
.verdict { border-radius: 14px; padding: 20px 22px; background: var(--block-background-fill);
  box-shadow: 0 0 0 1px var(--border-color-primary), 0 1px 2px rgb(0 0 0 / 0.04); }
.verdict-empty { color: var(--body-text-color-subdued); }
.verdict-head { display: flex; align-items: center; gap: 12px; margin-bottom: 8px; }
.verdict-badge { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px;
  font-weight: 650; font-size: 1.05rem; color: #fff; white-space: nowrap; }
.verdict-badge svg { width: 20px; height: 20px; flex: none; }
.v-fake .verdict-badge { background: var(--verdict-fake); }
.v-real .verdict-badge { background: var(--verdict-real); }
.v-unsure .verdict-badge { background: var(--verdict-unsure); }
.verdict-title { font-size: 1.5rem; font-weight: 700; line-height: 1.15; margin: 0; }
.verdict { overflow-wrap: break-word; }
.verdict p { margin: 6px 0 0; line-height: 1.55; max-width: 70ch; }
.meter { margin-top: 14px; }
.meter-labels { display: flex; flex-wrap: wrap; gap: 4px 12px; justify-content: space-between; font-size: 0.85rem;
  color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
.meter-track { position: relative; height: 10px; border-radius: 999px; margin-top: 6px;
  background: linear-gradient(90deg, var(--verdict-real), #d0d5dd 50%, var(--verdict-fake)); }
.meter-dot { position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%; background: var(--block-background-fill);
  border: 3px solid var(--body-text-color); transform: translate(-50%, -50%); }
.meter-value { font-variant-numeric: tabular-nums; font-weight: 600; }
.verdict-note { font-size: 0.9rem; color: var(--body-text-color-subdued); }
.table-scroll { overflow-x: auto; width: 100%; max-width: calc(100vw - 48px); }
.gradio-container .column, .gradio-container .block { min-width: 0; }
.models { width: 100%; min-width: 520px; border-collapse: collapse; font-size: 0.92rem; font-variant-numeric: tabular-nums; }
.models caption { text-align: start; font-weight: 600; padding: 0 0 8px; }
.models, .models tr, .models th, .models td { border: 0 !important; background: transparent !important; }
.models th, .models td { padding: 10px 10px; text-align: start; border-bottom: 1px solid var(--border-color-primary) !important; vertical-align: middle; }
.models th:first-child { width: 38%; }
.models th { font-weight: 600; color: var(--body-text-color-subdued); font-size: 0.82rem; }
.models td.num, .models th.num { text-align: end; }
.models tr.lead td { font-weight: 600; }
.tag { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.8rem; font-weight: 650; white-space: nowrap; }
.tag-fake { background: #fee4e2; color: #912018; }
.tag-real { background: #dcfae6; color: #085d3a; }
.role { font-size: 0.78rem; color: var(--body-text-color-subdued); display: block; }
.dark .tag-fake { background: #55160c; color: #fecdca; }
.dark .tag-real { background: #053321; color: #abefc6; }
.dark .meter-track { background: linear-gradient(90deg, #17b26a, #475467 50%, #f04438); }
.dark { --verdict-fake: #d92d20; --verdict-real: #079455; --verdict-unsure: #b54708; }
button:focus-visible, a:focus-visible, [tabindex]:focus-visible { outline: 3px solid #2e90fa !important; outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""

EXAMPLE_NAMES = {
    "ai_midjourney_1": "Example: AI-generated image (Midjourney)",
    "ai_midjourney_2": "Example: AI-generated image (Midjourney, toucan)",
    "real_photo_caracal": "Example: real photo of a caracal",
    "real_photo_ship": "Example: real photo of a ship",
    "cifake_real": "Example: small CIFAKE real photo",
    "cifake_ai": "Example: small CIFAKE AI-generated image",
}

# Give the example thumbnails accessible names (they render as unnamed buttons).
HEAD_JS = """
<script>
(() => {
  const names = %s;
  const label = () => document.querySelectorAll("button img").forEach((img) => {
    const btn = img.closest("button");
    const key = Object.keys(names).find((k) => (img.src || "").includes(k));
    if (btn && key && btn.getAttribute("aria-label") !== names[key]) {
      btn.setAttribute("aria-label", names[key]);
      img.setAttribute("alt", "");
    }
  });
  new MutationObserver(label).observe(document.documentElement, { childList: true, subtree: true });
})();
</script>
"""


ICON_FAKE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M12 9v4m0 4h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/></svg>'
ICON_REAL = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>'
ICON_UNSURE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3m.1 4h.01"/></svg>'
EMPTY_VERDICT = (
    '<div class="verdict verdict-empty" role="status" aria-live="polite">'
    "<p><strong>No image yet.</strong> Upload a photo or pick an example to see whether it looks real or AI-generated.</p></div>"
)


def _esc(text: str) -> str:
    import html

    return html.escape(text, quote=True)


def verdict_html(kind: str, title: str, body: str, p_fake: float | None, note: str, meter_label: str = "Chance it is AI-generated") -> str:
    """Verdict card: icon + text label (never colour alone), meter, and a live region for screen readers."""
    icon, badge = {"fake": (ICON_FAKE, "AI-generated"), "real": (ICON_REAL, "Real photo"), "unsure": (ICON_UNSURE, "Undecided")}[kind]
    meter = ""
    if p_fake is not None:
        pct = round(p_fake * 100)
        meter = (
            '<div class="meter">'
            f'<div class="meter-labels"><span>Real</span><span class="meter-value">{meter_label}: {pct}%</span><span>AI-generated</span></div>'
            f'<div class="meter-track" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{pct}" '
            f'aria-label="{meter_label}: {pct} percent"><span class="meter-dot" style="left:calc(9px + (100% - 18px) * {pct} / 100)"></span></div></div>'
        )
    return (
        f'<div class="verdict v-{kind}" role="status" aria-live="polite">'
        f'<div class="verdict-head"><span class="verdict-badge">{icon}{badge}</span></div>'
        f'<p class="verdict-title">{_esc(title)}</p><p>{body}</p>{meter}'
        f'<p class="verdict-note">{_esc(note)}</p></div>'
    )


def models_html(rows: list[dict[str, Any]], weighted: bool) -> str:
    head = (
        "<thead><tr><th scope='col'>Method</th><th scope='col'>Verdict</th><th scope='col' class='num'>Chance AI</th>"
        + ("<th scope='col' class='num'>Vote weight</th>" if weighted else "")
        + "<th scope='col' class='num'>Accuracy, CIFAKE test</th><th scope='col' class='num'>Accuracy, extra test (Midjourney)</th></tr></thead>"
    )
    body = []
    for r in rows:
        tag = '<span class="tag tag-fake">AI-generated</span>' if r["p"] >= 0.5 else '<span class="tag tag-real">Real</span>'
        role = f'<span class="role">{_esc(r["role"])}</span>' if r["role"] else ""
        body.append(
            f"<tr class='{'lead' if r['lead'] else ''}'><td>{_esc(r['name'])}{role}</td><td>{tag}</td>"
            f"<td class='num'>{r['p'] * 100:.0f}%</td>"
            + (f"<td class='num'>{r['w']:.2f}</td>" if weighted else "")
            + f"<td class='num'>{r['acc_c']}</td><td class='num'>{r['acc_e']}</td></tr>"
        )
    caption = "What each model thinks" + (" (sorted by vote weight)" if weighted else "")
    return (f"<div class='table-scroll' role='region' aria-label='{caption}' tabindex='0'>"
            f"<table class='models'><caption>{caption}</caption>{head}<tbody>{''.join(body)}</tbody></table></div>"
            "<p class='verdict-note'>The extra test is 200 Midjourney and real images at 32×32 (150 distinct pictures). Midjourney is an "
            "unseen generator for every model except the general-photo detector, which was trained on other Midjourney images.</p>")


def build_app(methods: list[dict[str, Any]]):
    import gradio as gr

    accs = load_accuracies()
    cnn = next((m for m in methods if m["key"] == "cnn"), None)

    def classify(image: Image.Image | None):
        if image is None:
            return EMPTY_VERDICT, "", None, gr.update(value=None, label="Grad-CAM heatmap (small CNN)")
        w0, h0 = image.size
        cifake_like = max(w0, h0) <= CIFAKE_MAX_SIDE
        image = image.convert("RGB")
        rows, general_p = [], None
        for m in methods:
            p = float(m["module"].predict(m["model"], image))
            acc = accs.get(m["key"], {})
            is_general = m["key"] == "general_clip"
            if is_general:
                general_p = p
            # Weighted vote: each model counts by how far its CIFAKE accuracy is above chance.
            w = max(float(acc.get("cifake_test") or 0.5) - 0.5, 0.0)
            rows.append({"name": m["name"], "p": p, "w": w, "lead": False,
                         "role": "Decides for full-size photos" if is_general else "",
                         "acc_c": _fmt(acc.get("cifake_test")), "acc_e": _fmt(acc.get("extra_test"))})

        size = f"{w0}×{h0} px"
        if cifake_like or general_p is None:
            wsum = sum(r["w"] for r in rows) or 1.0
            score = sum(r["w"] * (r["p"] >= 0.5) for r in rows) / wsum
            n_fake = sum(r["p"] >= 0.5 for r in rows)
            kind = "unsure" if abs(score - 0.5) < 1e-9 else ("fake" if score > 0.5 else "real")
            title = {"fake": "This image looks AI-generated", "real": "This image looks like a real photo", "unsure": "The models are split"}[kind]
            body = (f"Small image ({size}), the size our CIFAKE models were trained on, so every model votes. "
                    f"Votes count by each model's test accuracy: {score * 100:.0f}% of the vote weight says AI-generated "
                    f"({n_fake} of {len(rows)} models).")
            note = "Models trained on CIFAKE see every image at 32×32 pixels, so fine detail is lost."
            rows.sort(key=lambda r: -r["w"])
            for r in rows:
                r["lead"] = True
            card = verdict_html(kind, title, body, score, note, meter_label="Vote weight for AI-generated")
        else:
            # Close to 50% the detector is unreliable, so say so instead of guessing.
            if UNSURE_BAND[0] < general_p < UNSURE_BAND[1]:
                kind = "unsure"
                lean = "AI-generated" if general_p >= 0.5 else "a real photo"
                title = f"Hard to tell (leaning {lean})"
            else:
                kind = "fake" if general_p >= 0.5 else "real"
                title = "This image looks AI-generated" if kind == "fake" else "This image looks like a real photo"
            body = (f"Full-size photo ({size}). The verdict comes from our general-photo detector, which we trained on "
                    "full-size real photos and images from several AI generators."
                    + (" Its score is close to 50%, so we do not give a firm answer." if kind == "unsure" else ""))
            note = ("The other models were trained only on 32×32 CIFAKE images and often fail on large photos. "
                    "They are listed below for comparison and do not affect this verdict.")
            rows.sort(key=lambda r: r["role"] == "")
            rows[0]["lead"] = True
            card = verdict_html(kind, title, body, general_p, note)

        small = image.resize((32, 32), Image.Resampling.BILINEAR).resize((256, 256), Image.Resampling.NEAREST)
        heat, label = None, "Grad-CAM heatmap (small CNN weights not loaded)"
        if cnn is not None:
            heat, cls = gradcam_overlay(cnn["model"], image)
            label = f"Grad-CAM: regions that pushed the small CNN towards {'AI-generated' if cls == 'FAKE' else 'real photo'} (at 32×32)"
        return card, models_html(rows, weighted=cifake_like or general_p is None), small, gr.update(value=heat, label=label)

    examples_dir = Path(__file__).resolve().parent / "examples"
    examples = sorted(str(p) for p in examples_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})

    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate", radius_size="md",
                           font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]).set(
        body_text_color_subdued="#475467", body_text_color_subdued_dark="#c0c5ce",
        button_primary_background_fill="#1d4ed8", button_primary_background_fill_hover="#1e40af",
        button_primary_background_fill_dark="#2563eb", button_primary_background_fill_hover_dark="#1d4ed8",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
        block_label_text_color="#1e3a8a", block_label_text_color_dark="#dbeafe",
    )
    with gr.Blocks(title="Real or AI-generated? Image detector") as app:
        with gr.Column(elem_id="app-header"):
            gr.HTML(
                "<h1>Real or AI-generated?</h1>"
                "<p>Upload an image and compare how the four methods from our CSE 429 project judge it: "
                "a small CNN, ResNet-50, CLIP features and handcrafted features, plus our own detector for full-size photos.</p>"
            )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=280):
                inp = gr.Image(type="pil", label="Image to check", sources=["upload", "clipboard"], height=320)
                btn = gr.Button("Check image", variant="primary", size="lg")
                if examples:
                    gr.Examples(examples=examples, inputs=inp, label="Examples (click one to try it)", examples_per_page=8)
                with gr.Accordion("How the verdict is made", open=False):
                    gr.Markdown(
                        "- **Small images (up to 64 px wide)** look like CIFAKE, the 32×32 dataset every paper model "
                        "was trained on. All models vote, and each vote counts by that model's accuracy on the CIFAKE test set.\n"
                        "- **Full-size photos** go to our general-photo detector: a classifier we trained on CLIP image features "
                        "from CIFAKE plus full-size real photos (COCO, Wikimedia Commons) and AI images (Stable Diffusion 1.4, 2.1 "
                        "and XL, DeepFloyd IF, Midjourney, DALL-E 3).\n"
                        "- When our detector gives a score between 35% and 65%, the demo says **Hard to tell** instead of guessing.\n"
                        "- No detector is perfect, especially on generators it has never seen."
                    )
            with gr.Column(scale=7, min_width=280):
                verdict = gr.HTML(EMPTY_VERDICT)
                table = gr.HTML()
                with gr.Row():
                    seen = gr.Image(label="What the CIFAKE models see (32×32, enlarged)", interactive=False, height=256)
                    heat = gr.Image(label="Grad-CAM heatmap (small CNN)", interactive=False, height=256)
        outputs = [verdict, table, seen, heat]
        btn.click(classify, inputs=inp, outputs=outputs)
        inp.change(classify, inputs=inp, outputs=outputs)
    app.theme_args = (theme, CSS)
    return app


def _fmt(v: Any) -> str:
    try:
        return f"{float(v) * 100:.1f}%" if v == v else "n/a"
    except (TypeError, ValueError):
        return "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dummy", action="store_true", help="use only the random baseline (no weights needed)")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    methods = load_methods(args.dummy)
    app = build_app(methods)
    theme, css = app.theme_args
    head = HEAD_JS % json.dumps(EXAMPLE_NAMES)
    app.launch(share=args.share, server_port=args.port, theme=theme, css=css, head=head)


if __name__ == "__main__":
    main()
