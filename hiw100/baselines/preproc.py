"""Off-the-shelf document preprocessing baselines evaluated in Table 5 and Appendix D.

Implements:
  - `DocEnhance`: Morphological background illumination division (deshadowing) +
    percentile auto-contrast + unsharp mask stroke sharpening.
  - `AutoOrient`: Upstream 4-way orientation classification ({0, 90, 180, 270} deg CW)
    followed by lossless PIL transpose rectification.
  - `AutoOrient + DocEnhance`: Cascaded pipeline.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage


def apply_doc_enhance(im: Image.Image) -> Image.Image:
    """Apply morphological deshadowing, percentile auto-contrast, and unsharp masking."""
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    k = int(np.clip(round(min(h, w) * 0.035), 21, 51))
    if k % 2 == 0:
        k += 1
    sigma = max(6.0, k * 0.35)
    out = np.empty_like(rgb)
    for c in range(3):
        bg = ndimage.maximum_filter(rgb[:, :, c], size=k, mode="nearest")
        bg = ndimage.gaussian_filter(bg, sigma=sigma, mode="nearest")
        norm = 255.0 * rgb[:, :, c] / np.maximum(bg, 32.0)
        out[:, :, c] = np.clip(norm, 0.0, 255.0)
    pil_out = Image.fromarray(out.astype(np.uint8), mode="RGB")
    pil_out = ImageOps.autocontrast(pil_out, cutoff=0.4)
    pil_out = pil_out.filter(ImageFilter.UnsharpMask(radius=1.1, percent=75, threshold=4))
    return pil_out


def rotate_cw(im: Image.Image, deg_cw: int) -> Image.Image:
    """Lossless right-angle clockwise rotation via PIL transpose."""
    deg_cw = deg_cw % 360
    if deg_cw == 90:
        return im.transpose(Image.Transpose.ROTATE_270)
    if deg_cw == 180:
        return im.transpose(Image.Transpose.ROTATE_180)
    if deg_cw == 270:
        return im.transpose(Image.Transpose.ROTATE_90)
    return im


def detect_upright_angle_cw(
    im: Image.Image,
    base_url: str,
    api_key: str,
    osd_model: str = "gpt-5.4-2026-03-05",
    timeout: int = 60,
) -> int:
    """Classify clockwise rotation angle in {0, 90, 180, 270} required to upright printed text."""
    thumb = im.convert("RGB").copy()
    thumb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    prompt = (
        "Determine the clockwise rotation angle (0, 90, 180, or 270) required to make the "
        "PRINTED homework problem text upright and readable left-to-right. "
        "Reply with ONLY a single integer: 0, 90, 180, or 270."
    )
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    body = {
        "model": osd_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": 16,
        "temperature": 0,
    }
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                txt = (obj["choices"][0]["message"].get("content") or "").strip()
                for cand in (270, 180, 90, 0):
                    if str(cand) in txt:
                        return cand
                return 0
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return 0


def preprocess_wild_bytes(
    raw_bytes: bytes,
    mode: str,
    osd_angle_cw: int = 0,
) -> bytes:
    """Apply `raw_wild`, `doc_enhance`, `auto_orient`, or `auto_orient_doc_enhance`."""
    if mode == "raw_wild":
        return raw_bytes
    with Image.open(io.BytesIO(raw_bytes)) as im0:
        im = im0.convert("RGB")
        if mode == "doc_enhance":
            im = apply_doc_enhance(im)
        elif mode == "auto_orient":
            im = rotate_cw(im, osd_angle_cw)
        elif mode == "auto_orient_doc_enhance":
            im = apply_doc_enhance(rotate_cw(im, osd_angle_cw))
        else:
            raise ValueError(f"Unsupported preprocessing mode: {mode!r}")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=95)
        return buf.getvalue()


def main() -> None:
    import argparse
    from hiw100.data import load_hiw100

    parser = argparse.ArgumentParser(description="Materialize front-end preprocessed HIW-100 wild images.")
    parser.add_argument("--dataset", required=True, help="Local HIW-100 Parquet path/dir or HF repo ID")
    parser.add_argument("--output-dir", required=True, help="Directory to export preprocessed images")
    parser.add_argument(
        "--mode",
        default="doc_enhance",
        choices=["doc_enhance", "auto_orient", "auto_orient_doc_enhance"],
    )
    parser.add_argument("--osd-model", default="gpt-5.4-2026-03-05")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    args = parser.parse_args()

    out_dir = Path(args.output_dir) / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_hiw100(args.dataset)
    for rec in records:
        angle = 0
        if "auto_orient" in args.mode:
            with Image.open(io.BytesIO(rec["wild_image_bytes"])) as im:
                angle = detect_upright_angle_cw(im, args.base_url, args.api_key, args.osd_model)
        out_bytes = preprocess_wild_bytes(rec["wild_image_bytes"], args.mode, osd_angle_cw=angle)
        (out_dir / f"{rec['id']}_wild.jpg").write_bytes(out_bytes)
    print(f"Exported {len(records)} '{args.mode}' images to {out_dir}")


if __name__ == "__main__":
    main()
