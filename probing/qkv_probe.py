"""Post-RoPE QKV attention probing and 256-box ROI enrichment computation (Sec. 5.1, App. C).

Computes cross-modal attention density from first-divergence decoder tokens onto
annotated bounding boxes (e.g., Printed Stem ROI vs. Student Handwriting/Shading ROI),
normalized against 256 randomly translated equal-area control boxes (Uniform Baseline = 1.0x).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NormalizedBox:
    """Normalized [0, 1] bounding box (x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)


def compute_cross_modal_attention_grid(
    q_post_rope: np.ndarray,
    k_visual_post_rope: np.ndarray,
    grid_h: int,
    grid_w: int,
    head_reduce: str = "mean",
) -> np.ndarray:
    """Reconstruct exact post-RoPE cross-modal attention over a (grid_h, grid_w) visual grid.

    Args:
        q_post_rope: Post-RoPE decoder query states at target token span, shape [H_q, T_q, D]
            or [H_q, D].
        k_visual_post_rope: Post-RoPE key states for visual tokens, shape [H_kv, N_vis, D],
            where N_vis == grid_h * grid_w.
        grid_h: Visual token grid height after spatial patch merging.
        grid_w: Visual token grid width after spatial patch merging.
        head_reduce: Aggregation over attention heads ("mean" or "max").

    Returns:
        2D attention density map of shape (grid_h, grid_w) summing to 1.0.
    """
    q = np.asarray(q_post_rope, dtype=np.float32)
    k = np.asarray(k_visual_post_rope, dtype=np.float32)
    if q.ndim == 2:
        q = q[:, None, :]
    h_q, _, dim = q.shape
    h_kv, n_vis, dim_k = k.shape
    if dim != dim_k:
        raise ValueError(f"Head dim mismatch: q={dim}, k={dim_k}")
    if n_vis != grid_h * grid_w:
        raise ValueError(f"Visual token count {n_vis} != grid_h * grid_w ({grid_h}*{grid_w})")
    if h_q % h_kv != 0:
        raise ValueError(f"GQA head ratio invalid: h_q={h_q}, h_kv={h_kv}")

    # Expand GQA KV heads to match query heads
    repeat = h_q // h_kv
    if repeat > 1:
        k = np.repeat(k, repeat, axis=0)

    # Scaled dot-product logits: [H_q, T_q, N_vis]
    logits = np.einsum("htd,hnd->htn", q, k) / math.sqrt(float(dim))
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)

    # Reduce over target token span T_q, then heads H_q
    token_avg = probs.mean(axis=1)  # [H_q, N_vis]
    if head_reduce == "mean":
        vis_weights = token_avg.mean(axis=0)
    elif head_reduce == "max":
        vis_weights = token_avg.max(axis=0)
    else:
        raise ValueError(f"Unsupported head_reduce: {head_reduce!r}")

    vis_weights = vis_weights / max(float(vis_weights.sum()), 1e-12)
    return vis_weights.reshape(grid_h, grid_w)


def _box_mean_density(attn_grid: np.ndarray, box: NormalizedBox) -> float:
    h, w = attn_grid.shape
    ix0 = max(0, min(w - 1, int(math.floor(box.x0 * w))))
    ix1 = max(ix0 + 1, min(w, int(math.ceil(box.x1 * w))))
    iy0 = max(0, min(h - 1, int(math.floor(box.y0 * h))))
    iy1 = max(iy0 + 1, min(h, int(math.ceil(box.y1 * h))))
    return float(attn_grid[iy0:iy1, ix0:ix1].mean())


def compute_roi_enrichment(
    attn_grid: np.ndarray,
    roi: NormalizedBox,
    num_controls: int = 256,
    seed: int = 42,
) -> dict[str, float]:
    """Compute ROI attention enrichment normalized against equal-area translated control boxes.

    Matches Section 5.1 / Appendix C:
        enrichment = mean_density(ROI) / mean_{c=1..256} mean_density(ControlBox_c)
    where Uniform Baseline = 1.0x.
    """
    rng = np.random.default_rng(seed)
    roi_density = _box_mean_density(attn_grid, roi)
    bw = min(1.0, max(1e-4, roi.width))
    bh = min(1.0, max(1e-4, roi.height))

    ctrl_densities = np.empty(num_controls, dtype=np.float64)
    for i in range(num_controls):
        cx0 = float(rng.uniform(0.0, max(0.0, 1.0 - bw)))
        cy0 = float(rng.uniform(0.0, max(0.0, 1.0 - bh)))
        ctrl_densities[i] = _box_mean_density(attn_grid, NormalizedBox(cx0, cy0, cx0 + bw, cy0 + bh))

    ctrl_mean = float(ctrl_densities.mean())
    enrichment = roi_density / max(ctrl_mean, 1e-12)
    return {
        "roi_density": roi_density,
        "control_mean_density": ctrl_mean,
        "enrichment_x": round(enrichment, 4),
    }


def register_post_rope_qkv_hooks(
    model: Any,
    layer_names: list[str],
) -> tuple[dict[str, dict[str, Any]], list[Any]]:
    """Attach PyTorch forward hooks to capture post-RoPE Q/K tensors at target layers.

    Example target layers for Qwen3.5-397B-A17B (Sec. 5.1):
      - Vision encoder: `visual.blocks.23.attn`
      - Language decoder: `model.layers.3.self_attn`, `model.layers.31.self_attn`, `model.layers.59.self_attn`
    """
    store: dict[str, dict[str, Any]] = {}
    handles: list[Any] = []
    modules = dict(model.named_modules())

    for name in layer_names:
        if name not in modules:
            raise KeyError(f"Module {name!r} not found in model; inspect model.named_modules().")

        def _make_hook(layer_key: str):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                # Capture detached CPU float32 copy if attention module exposes q/k or attn weights
                if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                    store[layer_key] = {"attn_or_kv": out[1].detach().float().cpu().numpy()}
                else:
                    store[layer_key] = {"output_shape": tuple(out.shape) if hasattr(out, "shape") else None}

            return _hook

        handles.append(modules[name].register_forward_hook(_make_hook(name)))

    return store, handles
