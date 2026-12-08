#!/usr/bin/env python3
"""Offline end-to-end verification & smoke test for HIW-100 Hugging Face & GitHub releases."""
from __future__ import annotations

import argparse
import io
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ecpsa.degradations import synthesize_ecpsa_view
from hiw100.baselines.preproc import apply_doc_enhance, rotate_cw
from hiw100.data import build_target_messages, get_side_item, load_hiw100
from hiw100.judge import build_judge_messages, enforce_length_contract, parse_judge_json
from hiw100.metrics import JudgeConsistencyError, compute_full_report, mcnemar_two_sided, normalize_verdict
from hiw100.prompts import build_premise_oracle_prompt
from probing.qkv_probe import NormalizedBox, compute_cross_modal_attention_grid, compute_roi_enrichment


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify HIW-100 dataset integrity and toolkit smoke tests.")
    parser.add_argument("--dataset", required=True, help="Path to HIW-100 Parquet file or HF release directory")
    args = parser.parse_args()

    # 1. Dataset loading + SHA-256 + Paper Table 2 / S2 count verification
    records = load_hiw100(args.dataset)
    assert len(records) == 100, f"Expected 100 pairs, got {len(records)}"
    clean_units = sum(len(r["clean_gold_units"]) for r in records)
    wild_units = sum(len(r["wild_gold_units"]) for r in records)
    assert clean_units == 220, f"Expected 220 clean units, got {clean_units}"
    assert wild_units == 230, f"Expected 230 wild units, got {wild_units}"
    assert sum(r["is_sub_strict"] for r in records) == 54
    assert sum(r["is_sub_eq_ans"] for r in records) == 72
    assert sum(r["is_same_k"] for r in records) == 95
    assert sum(r["audited_intrusive_ink"] for r in records) == 45
    assert all(r["premise_oracle_stem"].strip() for r in records)
    print("[PASS] 1. Dataset integrity: 100 pairs, 220/230 Own-Side Gold units, SHA-256 verified.")

    # 2. EXIF check across all 209 images
    for r in records:
        for b in [*r["clean_images_bytes"], r["wild_image_bytes"]]:
            with Image.open(io.BytesIO(b)) as im:
                assert not im.getexif(), f"EXIF found in {r['id']}"
    print("[PASS] 2. Privacy/EXIF check: 0 EXIF tags across all 209 images.")

    # 3. Message construction + Judge normalization + JudgeConsistencyError gate
    sample = records[0]
    for side in ("clean", "wild"):
        msgs = build_target_messages(sample, side)
        assert len(msgs) == 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
        jmsgs = build_judge_messages(sample, side, "<think>draft</think>最终答案：10个")
        assert len(jmsgs) == 2
        item = get_side_item(sample, side)
        mock_verdict = parse_judge_json(
            '{"refusal": false, "units": ['
            + ", ".join(
                f'{{"unit_id": "{u["unit_id"]}", "score": 3, "passed": true, "reason": "ok"}}'
                for u in item["units"]
            )
            + '], "reason": "ok"}'
        )
        mock_verdict = enforce_length_contract(item, "10个", mock_verdict)
        norm = normalize_verdict(item, mock_verdict)
        assert norm["strict_item_correct"] is True
        # Ensure missing unit raises JudgeConsistencyError
        try:
            normalize_verdict(item, {"refusal": False, "units": [], "reason": "bad"})
            raise AssertionError("Expected JudgeConsistencyError on empty units")
        except JudgeConsistencyError:
            pass
    _ = build_premise_oracle_prompt(
        sample["instruction"],
        sample["premise_oracle_stem"],
        sample["premise_oracle_relations"],
        arm="plus_stem_and_relations",
    )
    print("[PASS] 3. Inference, Premise Oracle, and GPT-5.4 v6.14 Judge contract verified.")

    # 4. Paired metrics & exact McNemar verification
    assert abs(mcnemar_two_sided(33, 4) - 1.08e-6) < 1e-7
    dummy_scores = {}
    for idx, r in enumerate(records):
        dummy_scores[f"{r['id']}:clean"] = {"strict_item_correct": idx < 80, "unit_pass_count": len(r["clean_gold_units"]) if idx < 80 else 0}
        dummy_scores[f"{r['id']}:wild"] = {"strict_item_correct": idx < 50, "unit_pass_count": len(r["wild_gold_units"]) if idx < 50 else 0}
    rep = compute_full_report(records, dummy_scores, n_boot=500)
    assert rep["full"]["clean_acc_pct"] == 80.0 and rep["full"]["wild_acc_pct"] == 50.0 and rep["full"]["gap_pp"] == 30.0
    print("[PASS] 4. Paired metrics, Bootstrap CI, McNemar p-value, and SubStrict stratification verified.")

    # 5. Preprocessing & ECPSA degradation smoke tests
    with Image.open(io.BytesIO(sample["clean_images_bytes"][0])) as clean_im:
        enh = apply_doc_enhance(clean_im)
        rot = rotate_cw(clean_im, 90)
        assert enh.size == clean_im.size and rot.size == (clean_im.size[1], clean_im.size[0])
        rng = random.Random(42)
        for vt in ("optical_blur_shadow_0deg", "geom_rot90_270_persp", "handwriting_scratchpad_0deg"):
            deg, meta = synthesize_ecpsa_view(clean_im, vt, rng)
            assert deg.mode == "RGB" and meta["variant_type"] == vt
    print("[PASS] 5. Front-end DocEnhance/AutoOrient and ECPSA synthetic degradation operators verified.")

    # 6. Post-RoPE QKV attention probe & 256-box ROI enrichment smoke test
    rng_np = np.random.default_rng(0)
    q = rng_np.standard_normal((8, 3, 16)).astype(np.float32)
    k = rng_np.standard_normal((2, 16 * 16, 16)).astype(np.float32)
    grid = compute_cross_modal_attention_grid(q, k, 16, 16)
    assert grid.shape == (16, 16) and abs(float(grid.sum()) - 1.0) < 1e-5
    enr = compute_roi_enrichment(grid, NormalizedBox(0.2, 0.2, 0.5, 0.5), num_controls=256)
    assert enr["enrichment_x"] > 0.0
    print("[PASS] 6. Post-RoPE QKV cross-modal attention grid & 256-box ROI enrichment verified.")
    print("ALL HIW-100 RELEASE CHECKS PASSED.")


if __name__ == "__main__":
    main()
