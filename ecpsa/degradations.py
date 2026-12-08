"""Physically motivated synthetic degradation operators for ECPSA (Sec. 5.4, App. C).

Pure PIL + NumPy implementation emulating the three HIW-100 failure categories:
  1. Optical & glyph perturbations: warm-paper tint, radial cast shadows, graphite
     pencil smudging, directional/radial defocus blur, RGB Moire, JPEG compression.
  2. Geometric & viewpoint perturbations: cylindrical 3D page-curl, pitch/yaw
     perspective homography, and 90/180/270-degree rotations.
  3. Co-planar handwritten overlays: synthetic vector equations, circled wrong
     options, wavy underlines, and scratch-outs in graphite/blue/red/black ink.
"""
from __future__ import annotations

import io
import math
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DISTRACTOR_EQUATIONS = [
    "x = 2",
    "y = 3x - 1",
    "2x + 1 = 5",
    "x + 4 = 9",
    "a = 2",
    "3 + 5 = 9",
    "12 + 8 = 20",
    "y = -2",
]
WRONG_OPTIONS = ["A", "B", "C", "D"]
FILL_NUMBERS = ["2", "3", "-1", "0", "4", "8", "9"]

VECTOR_GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "0": [[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8), (0.2, 0.2)]],
    "1": [[(0.35, 0.3), (0.5, 0.15), (0.5, 0.88)], [(0.3, 0.88), (0.7, 0.88)]],
    "2": [[(0.2, 0.3), (0.5, 0.15), (0.8, 0.3), (0.8, 0.48), (0.2, 0.85), (0.85, 0.85)]],
    "3": [[(0.2, 0.2), (0.8, 0.2), (0.45, 0.48), (0.8, 0.52), (0.75, 0.85), (0.2, 0.82)]],
    "4": [[(0.65, 0.15), (0.18, 0.65), (0.85, 0.65)], [(0.65, 0.15), (0.65, 0.88)]],
    "5": [[(0.8, 0.18), (0.24, 0.18), (0.22, 0.46), (0.75, 0.48), (0.78, 0.84), (0.2, 0.82)]],
    "6": [[(0.75, 0.22), (0.35, 0.18), (0.2, 0.55), (0.2, 0.82), (0.78, 0.82), (0.78, 0.55), (0.22, 0.55)]],
    "7": [[(0.18, 0.18), (0.82, 0.18), (0.38, 0.88)], [(0.32, 0.52), (0.65, 0.52)]],
    "8": [[(0.5, 0.15), (0.22, 0.32), (0.5, 0.5), (0.78, 0.68), (0.5, 0.88), (0.22, 0.68), (0.5, 0.5), (0.78, 0.32), (0.5, 0.15)]],
    "9": [[(0.78, 0.5), (0.22, 0.5), (0.22, 0.2), (0.78, 0.2), (0.78, 0.85), (0.35, 0.88)]],
    "+": [[(0.2, 0.5), (0.8, 0.5)], [(0.5, 0.2), (0.5, 0.8)]],
    "-": [[(0.2, 0.52), (0.8, 0.52)]],
    "=": [[(0.2, 0.42), (0.8, 0.42)], [(0.2, 0.62), (0.8, 0.62)]],
    "x": [[(0.2, 0.28), (0.8, 0.86)], [(0.8, 0.28), (0.2, 0.86)]],
    "y": [[(0.22, 0.28), (0.5, 0.62)], [(0.8, 0.28), (0.3, 0.95)]],
    "a": [[(0.72, 0.36), (0.28, 0.36), (0.22, 0.65), (0.72, 0.78)], [(0.74, 0.34), (0.76, 0.86)]],
    "A": [[(0.5, 0.12), (0.18, 0.88)], [(0.5, 0.12), (0.82, 0.88)], [(0.28, 0.62), (0.72, 0.62)]],
    "B": [[(0.25, 0.12), (0.23, 0.88)], [(0.25, 0.14), (0.72, 0.24), (0.68, 0.45), (0.25, 0.5), (0.76, 0.62), (0.72, 0.85), (0.23, 0.88)]],
    "C": [[(0.78, 0.22), (0.45, 0.12), (0.2, 0.35), (0.2, 0.68), (0.48, 0.88), (0.8, 0.78)]],
    "D": [[(0.24, 0.14), (0.22, 0.88)], [(0.24, 0.14), (0.72, 0.28), (0.78, 0.55), (0.68, 0.82), (0.22, 0.88)]],
}


def load_image_white_bg(img_bytes: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(img_bytes))
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def _draw_vector_handwriting(
    draw: ImageDraw.ImageDraw,
    text: str,
    x0: int,
    y0: int,
    char_h: int,
    ink_rgba: tuple[int, int, int, int],
    rng: random.Random,
) -> int:
    cx, cy = float(x0), float(y0)
    char_w = max(10, int(char_h * 0.62))
    stroke_w = max(2, int(round(char_h / 10.5)))

    for ch in text:
        if ch == " ":
            cx += char_w * 0.55
            continue
        glyph = VECTOR_GLYPHS.get(ch)
        jy = rng.uniform(-char_h * 0.08, char_h * 0.08)
        slant = rng.uniform(-0.14, 0.14)
        w_scale = rng.uniform(0.88, 1.15)
        h_scale = rng.uniform(0.90, 1.12)
        if glyph:
            for stroke in glyph:
                pts: list[tuple[float, float]] = []
                for idx, (px, py) in enumerate(stroke):
                    if idx > 0:
                        px0, py0 = stroke[idx - 1]
                        mx_n = (px0 + px) * 0.5 + rng.uniform(-0.04, 0.04)
                        my_n = (py0 + py) * 0.5 + rng.uniform(-0.04, 0.04)
                        pts.append((cx + (mx_n + (0.5 - my_n) * slant) * char_w * w_scale, cy + jy + my_n * char_h * h_scale))
                    jx, jpy = rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03)
                    pts.append((cx + (px + jx + (0.5 - py) * slant) * char_w * w_scale, cy + jy + (py + jpy) * char_h * h_scale))
                if len(pts) >= 2:
                    draw.line(pts, fill=ink_rgba, width=stroke_w, joint="curve")
        cx += char_w * w_scale * rng.uniform(0.85, 1.08)
        cy += rng.uniform(-1.2, 1.4)
    return int(cx - x0)


def _find_candidate_anchors(img: Image.Image, rng: random.Random, intrusive: bool = True) -> list[tuple[int, int]]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.int32)
    lum = (299 * arr[:, :, 0] + 587 * arr[:, :, 1] + 114 * arr[:, :, 2]) // 1000
    bg_thresh = float(np.percentile(lum, 75)) - 18.0
    box_w = max(60, min(w // 3, 240))
    box_h = max(24, min(h // 6, 64))
    anchors: list[tuple[float, int, int]] = []
    for _ in range(36):
        x = rng.randint(max(6, w // 12), max(8, w - box_w - 6))
        y = rng.randint(max(6, h // 6), max(8, h - box_h - 6))
        white_frac = float(np.mean(lum[y : y + box_h, x : x + box_w] >= bg_thresh))
        anchors.append((white_frac, x, y))
    if intrusive:
        text_anchors = [a for a in anchors if 0.35 <= a[0] <= 0.85]
        if text_anchors:
            return [(x, y) for _, x, y in text_anchors[:6]]
    anchors.sort(key=lambda item: item[0], reverse=True)
    return [(x, y) for _, x, y in anchors[:6]]


def apply_paper_tint_and_cast_shadow(img: Image.Image, rng: random.Random) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.float32)

    paper_rgb = np.array(
        rng.choice([(248, 243, 228), (242, 239, 230), (236, 236, 232), (245, 240, 222)]),
        dtype=np.float32,
    ) / 255.0
    arr = arr * paper_rgb[None, None, :]

    if rng.random() < 0.35:
        spacing = rng.randint(28, 42)
        rule_color = np.array([195.0, 210.0, 228.0], dtype=np.float32)
        alpha = rng.uniform(0.12, 0.25)
        for y in range(spacing, h - 10, spacing):
            ly = min(h - 1, max(0, y + rng.randint(-1, 1)))
            arr[ly : ly + 1, :] = arr[ly : ly + 1, :] * (1.0 - alpha) + rule_color * alpha

    lamp_cx, lamp_cy = rng.uniform(-0.1, 1.1) * w, rng.uniform(-0.2, 0.4) * h
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    dist = np.sqrt((xx - lamp_cx) ** 2 + (yy - lamp_cy) ** 2)
    illum = 1.05 - 0.28 * (dist / max(math.sqrt(w**2 + h**2), 1.0))
    arr = arr * np.clip(illum, 0.70, 1.05)[..., None]

    if rng.random() < 0.75:
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        if rng.choice(["trapezoid", "ellipse"]) == "trapezoid":
            tx1 = rng.randint(int(-0.2 * w), int(0.5 * w))
            tx2 = tx1 + rng.randint(int(0.4 * w), int(0.8 * w))
            bx1 = tx1 + rng.randint(int(-0.3 * w), int(0.3 * w))
            bx2 = bx1 + rng.randint(int(0.4 * w), int(0.8 * w))
            draw.polygon([(tx1, 0), (tx2, 0), (bx2, h), (bx1, h)], fill=255)
        else:
            ecx, ecy = rng.randint(int(0.1 * w), int(0.9 * w)), rng.randint(int(0.3 * h), int(1.1 * h))
            erx, ery = rng.randint(int(0.35 * w), int(0.75 * w)), rng.randint(int(0.30 * h), int(0.65 * h))
            draw.ellipse([ecx - erx, ecy - ery, ecx + erx, ecy + ery], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(radius=rng.randint(18, 36)))
        s_arr = np.asarray(mask, dtype=np.float32) / 255.0
        shadow_factor = rng.uniform(0.45, 0.70)
        arr = arr * (1.0 - s_arr * (1.0 - shadow_factor))[..., None]

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def overlay_handwriting_distractors(img: Image.Image, rng: random.Random, intrusive: bool = True) -> Image.Image:
    base = img.convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    ink_rgba = rng.choice(
        [
            (48, 52, 60, rng.randint(185, 235)),
            (30, 44, 98, rng.randint(185, 230)),
            (175, 38, 38, rng.randint(175, 220)),
            (38, 38, 42, rng.randint(190, 235)),
        ]
    )
    char_h = max(16, min(34, int(min(w, h) * 0.065)))
    anchors = _find_candidate_anchors(img, rng, intrusive=intrusive)
    eq = rng.choice(DISTRACTOR_EQUATIONS)
    ax0, ay0 = anchors[0] if anchors else (max(10, w // 4), max(10, h // 2))
    ax0 = max(8, min(ax0, max(8, w - int(len(eq) * char_h * 0.58) - 16)))
    ay0 = max(8, min(ay0, max(8, h - char_h - 14)))
    _draw_vector_handwriting(draw, eq, ax0, ay0, char_h, ink_rgba, rng)

    ax1, ay1 = anchors[1] if len(anchors) > 1 else (max(10, w // 2), max(10, int(h * 0.68)))
    second = f"{rng.choice(WRONG_OPTIONS)} {rng.choice(FILL_NUMBERS)}"
    ax1 = max(8, min(ax1, max(8, w - int(len(second) * char_h * 0.56) - 16)))
    ay1 = max(8, min(ay1, max(8, h - char_h - 14)))
    span_w = _draw_vector_handwriting(draw, second, ax1, ay1, max(15, int(char_h * 0.92)), ink_rgba, rng)

    cx, cy = ax1 + char_h * 0.45, ay1 + char_h * 0.5
    oval = [
        (
            cx + math.cos((2.0 * math.pi * s) / 19.0 + rng.uniform(-0.08, 0.08)) * char_h * 0.68 * rng.uniform(0.9, 1.12),
            cy + math.sin((2.0 * math.pi * s) / 19.0 + rng.uniform(-0.08, 0.08)) * char_h * 0.58 * rng.uniform(0.9, 1.12),
        )
        for s in range(22)
    ]
    draw.line(oval, fill=ink_rgba, width=max(2, char_h // 11), joint="curve")

    ux0 = max(12, min(w - 80, ax0 + rng.randint(-20, 30)))
    uy0 = min(h - 8, ay0 + char_h + rng.randint(3, 10))
    ux1 = min(w - 10, ux0 + max(55, min(180, span_w + 40)))
    wave = [
        (ux0 + (ux1 - ux0) * (i / 12.0), uy0 + math.sin((i / 12.0) * math.pi * 3.0) * rng.uniform(1.2, 3.2))
        for i in range(13)
    ]
    draw.line(wave, fill=ink_rgba, width=max(2, char_h // 12), joint="curve")

    if intrusive and rng.random() < 0.60:
        sx0 = rng.randint(max(8, int(w * 0.12)), max(12, int(w * 0.55)))
        sy0 = rng.randint(max(8, int(h * 0.22)), max(12, int(h * 0.72)))
        sw = rng.randint(55, max(65, min(190, int(w * 0.42))))
        for l_idx in range(rng.choice([2, 3])):
            cur_y = sy0 + l_idx * rng.randint(3, 6)
            pts = [(sx0 + (s / 7.0) * sw, cur_y + rng.uniform(-2.2, 2.2)) for s in range(8)]
            draw.line(pts, fill=ink_rgba, width=rng.choice([2, 3]), joint="curve")

    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.35))
    return Image.alpha_composite(base, overlay).convert("RGB")


def overlay_pencil_shading(img: Image.Image, rng: random.Random) -> Image.Image:
    base = img.convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    pw = rng.randint(max(48, int(w * 0.16)), max(64, int(w * 0.30)))
    ph = rng.randint(max(32, int(h * 0.14)), max(48, int(h * 0.26)))
    px0 = rng.randint(max(8, int(w * 0.12)), max(12, w - pw - 8))
    py0 = rng.randint(max(8, int(h * 0.18)), max(12, h - ph - 8))

    alpha = rng.randint(28, 48)
    gray = rng.randint(95, 130)
    for _ in range(5):
        ex0, ey0 = px0 + rng.randint(0, max(2, pw // 6)), py0 + rng.randint(0, max(2, ph // 6))
        ex1, ey1 = px0 + pw - rng.randint(0, max(2, pw // 6)), py0 + ph - rng.randint(0, max(2, ph // 6))
        if ex1 > ex0 and ey1 > ey0:
            draw.ellipse([ex0, ey0, ex1, ey1], fill=(gray, gray, gray + 4, alpha // 2))

    hatch: list[tuple[float, float]] = []
    num_strokes = rng.randint(14, 24)
    angle_dx = rng.uniform(0.18, 0.35) * pw
    for s in range(num_strokes):
        t = s / max(1, num_strokes - 1)
        if s % 2 == 0:
            hatch.append((px0 + rng.uniform(0.0, 0.12) * pw, py0 + t * ph + rng.uniform(-3.0, 3.0)))
        else:
            hatch.append((px0 + pw - rng.uniform(0.0, 0.12) * pw, py0 + max(0.0, t * ph - angle_dx * 0.35)))
    s_gray = rng.randint(70, 105)
    draw.line(hatch, fill=(s_gray, s_gray, s_gray + 3, rng.randint(60, 95)), width=2, joint="curve")
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.65))
    return Image.alpha_composite(base, overlay).convert("RGB")


def apply_3d_page_curl_and_perspective(img: Image.Image, rng: random.Random, mild: bool = False) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    pad_y, pad_x = int(h * (0.10 if mild else 0.16)), int(w * (0.08 if mild else 0.14))
    desk = np.array(
        rng.choice([[150.0, 118.0, 88.0], [105.0, 95.0, 88.0], [175.0, 145.0, 115.0], [85.0, 88.0, 92.0]]),
        dtype=np.float32,
    )
    canvas = np.empty((h + 2 * pad_y, w + 2 * pad_x, 3), dtype=np.float32)
    canvas[:] = desk[None, None, :]
    canvas[pad_y : pad_y + h, pad_x : pad_x + w] = arr
    hc, wc, _ = canvas.shape

    yy, xx = np.meshgrid(np.arange(hc, dtype=np.float32), np.arange(wc, dtype=np.float32), indexing="ij")
    nx, ny = xx / float(wc), yy / float(hc)
    amp = 0.65 if mild else 1.0
    curl_freq = rng.uniform(1.0, 1.35) * math.pi
    curl_phase = rng.uniform(-0.25, 0.25)
    dy = rng.uniform(0.040, 0.075) * hc * amp * np.sin(curl_freq * nx + curl_phase) * (0.65 + 0.45 * (ny - 0.5))
    dx = rng.uniform(0.012, 0.024) * wc * np.cos(curl_freq * nx + curl_phase) * (ny - 0.5) * amp
    pitch = rng.uniform(0.14, 0.26) * rng.choice([-1.0, 1.0]) * amp
    yaw = rng.uniform(0.06, 0.14) * rng.choice([-1.0, 1.0]) * amp
    dx_p = (nx - 0.5) * wc * (pitch * (ny - 0.5)) + yaw * (ny - 0.5) * wc
    dy_p = yaw * (nx - 0.5) * hc * 0.45

    src_x = np.clip(np.round(xx - dx - dx_p).astype(np.int32), 0, wc - 1)
    src_y = np.clip(np.round(yy - dy - dy_p).astype(np.int32), 0, hc - 1)
    warped = canvas[src_y, src_x]
    illum = 0.93 + 0.09 * np.sin(curl_freq * nx + curl_phase) - 0.07 * np.exp(-((nx - 0.08) / 0.12) ** 2)
    warped = np.clip(warped * illum[..., None], 0, 255)
    mask = (xx - dx - dx_p < 3) | (xx - dx - dx_p > wc - 4) | (yy - dy - dy_p < 3) | (yy - dy - dy_p > hc - 4)
    warped[mask] = desk
    return Image.fromarray(warped.astype(np.uint8))


def apply_optical_blur_and_moire(img: Image.Image, rng: random.Random, mode: str = "both") -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape

    if mode in ("blur", "both"):
        klen = rng.choice([7, 9, 11])
        rad = math.radians(rng.uniform(12.0, 48.0))
        acc = np.zeros_like(arr)
        for s in range(klen):
            off = (s - (klen - 1) / 2.0) * 0.85
            acc += np.roll(np.roll(arr, int(round(off * math.sin(rad))), axis=0), int(round(off * math.cos(rad))), axis=1)
        blurred = acc / float(klen)
        yy, xx = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
        radial = np.clip(np.sqrt(xx**2 + yy**2), 0.0, 1.4)
        extra = np.asarray(
            Image.fromarray(blurred.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.2, 3.6))),
            dtype=np.float32,
        )
        w_edge = np.clip((radial - 0.20) / 0.90, 0.25, 0.85)[..., None]
        arr = blurred * (1.0 - w_edge) + extra * w_edge

    if mode in ("moire", "both"):
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        t1, t2 = math.radians(rng.uniform(6.0, 14.0)), math.radians(rng.uniform(-18.0, -8.0))
        f1, f2 = 2.0 * math.pi / rng.uniform(14.0, 22.0), 2.0 * math.pi / rng.uniform(32.0, 48.0)
        u1, u2 = xx * math.cos(t1) + yy * math.sin(t1), xx * math.cos(t2) + yy * math.sin(t2)
        curve = 0.00038 * ((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2)
        moire = np.zeros_like(arr)
        for c, ph in enumerate([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]):
            w1 = np.sin(f1 * u1 + curve + ph)
            w2 = np.cos(f2 * u2 - 0.5 * ph)
            moire[..., c] = 1.0 + 0.070 * w1 + 0.050 * (w1 * w2)
        vignette = 0.94 - 0.12 * (((xx / float(w)) - 0.5) ** 2 + ((yy / float(h)) - 0.5) ** 2)
        arr = arr * moire * vignette[..., None] * np.array([0.96, 0.98, 1.02], dtype=np.float32)[None, None, :]

    grain = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0.0, 5.0, size=arr.shape).astype(np.float32)
    return Image.fromarray(np.clip(arr + grain, 0, 255).astype(np.uint8))


def rotate_90_180_270(img: Image.Image, deg: int) -> Image.Image:
    if deg == 90:
        return img.transpose(Image.Transpose.ROTATE_90)
    if deg == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if deg == 270:
        return img.transpose(Image.Transpose.ROTATE_270)
    return img


def synthesize_ecpsa_view(
    clean_img: Image.Image,
    variant_type: str,
    rng: random.Random,
) -> tuple[Image.Image, dict[str, Any]]:
    """Synthesize a single ECPSA degraded view from a clean problem image.

    Supported `variant_type`:
      - `optical_blur_shadow_0deg` (Category I: paper tint + cast shadow + pencil shading + defocus/moire)
      - `geom_rot90_270_persp` (Category II: 3D page curl + perspective + 90 or 270 deg rotation)
      - `geom_rot180_persp` (Category II: 3D page curl + perspective + 180 deg rotation)
      - `handwriting_scratchpad_0deg` (Category III: paper tint + intrusive co-planar handwritten overlays)
      - `cross_hw_rot_persp` (Coupled: handwriting + 3D perspective + 90/180/270 deg rotation)
    """
    paper = apply_paper_tint_and_cast_shadow(clean_img, rng)
    meta: dict[str, Any] = {"variant_type": variant_type, "rotation_deg": 0}

    if variant_type == "optical_blur_shadow_0deg":
        out = apply_optical_blur_and_moire(overlay_pencil_shading(paper, rng), rng, mode="both")
    elif variant_type == "geom_rot90_270_persp":
        deg = rng.choice([90, 270])
        out = rotate_90_180_270(apply_3d_page_curl_and_perspective(paper, rng, mild=False), deg)
        meta["rotation_deg"] = deg
    elif variant_type == "geom_rot180_persp":
        out = rotate_90_180_270(apply_3d_page_curl_and_perspective(paper, rng, mild=False), 180)
        meta["rotation_deg"] = 180
    elif variant_type == "handwriting_scratchpad_0deg":
        out = overlay_handwriting_distractors(paper, rng, intrusive=True)
    elif variant_type == "cross_hw_rot_persp":
        deg = rng.choice([90, 180, 270])
        hw = overlay_handwriting_distractors(paper, rng, intrusive=True)
        out = rotate_90_180_270(apply_3d_page_curl_and_perspective(hw, rng, mild=True), deg)
        meta["rotation_deg"] = deg
    else:
        raise ValueError(f"Unsupported ECPSA variant_type: {variant_type!r}")

    # Apply realistic mobile JPEG compression (quality 55-68, Appendix C)
    buf = io.BytesIO()
    out.convert("RGB").save(buf, format="JPEG", quality=rng.randint(55, 68), optimize=True)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), meta
