<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./figures/allspark-lockup-dark.svg">
    <img src="./figures/allspark-lockup.svg" width="210" alt="AllSpark Research"/>
  </picture>
</div>

---

<div align="center">
  <h1>HIW-100: Homework in the Wild</h1>
  <p><strong>Revealing the Perception–Reasoning Imbalance in Multimodal Foundation Models</strong></p>
  <p>AllSpark Research · Pevek Multimodal Foundation Team</p>
  <p>
    <a href="https://huggingface.co/datasets/AllSpark-Research/HIW-100"><img src="https://img.shields.io/badge/🤗_Hugging_Face-HIW--100-FFD21E?style=for-the-badge" alt="Hugging Face Dataset"/></a>
    <a href="https://github.com/AllSpark-Research/HIW-100"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repository"/></a>
    <a href="#citation"><img src="https://img.shields.io/badge/Paper-arXiv_Forthcoming-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper"/></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/Code-Apache_2.0-2563EB?style=for-the-badge" alt="Code License"/></a>
    <a href="https://huggingface.co/datasets/AllSpark-Research/HIW-100"><img src="https://img.shields.io/badge/Data-CC_BY--NC_4.0-475569?style=for-the-badge" alt="Data License"/></a>
  </p>
  <p>
    <a href="#overview">Overview</a> ·
    <a href="#benchmark">Benchmark</a> ·
    <a href="#leaderboard">Leaderboard</a> ·
    <a href="#perceptual-analysis">Perceptual Analysis</a> ·
    <a href="#ecpsa">ECPSA</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#citation">Citation</a>
  </p>
</div>

**Frontier multimodal models solve up to 93% of clean digital STEM problems, yet drop by 21–60 percentage points when the exact same homework is photographed on a student's desk.** **HIW-100** pairs 100 de-identified student homework photographs with their digital question-bank originals under blind human legibility verification (κ = 0.98) and image-specific **Own-Side Gold** rubrics (99.3% judge–human agreement), exposing a systemic perception–reasoning imbalance that extended test-time thinking (+96K tokens) cannot overcome.

<p align="center">
  <img src="./figures/fig1_teaser.png" width="98%" alt="Clean vs. Wild performance gap across frontier MLLMs on HIW-100"/>
</p>
<p align="center">
  <em><strong>Figure 1. The clean–wild performance gap on HIW-100.</strong> Standard-inference (<code>NoThink</code>) strict accuracy on digital originals vs. student photographs drops by 21.0–60.0 pp across 15 frontier MLLMs—far exceeding staged camera benchmarks (MathScape)—while extended reasoning (<code>+96K Think</code>) caps at 69.0% wild accuracy despite 100% blind human legibility (κ = 0.98).</em>
</p>

<div align="center">
<table>
  <tr>
    <td align="center" width="25%"><strong>100 Pairs</strong><br/><sub>220 Clean / 230 Wild Own-Side Gold units · 100% blind-legible (κ = 0.98)</sub></td>
    <td align="center" width="25%"><strong>21–60 pp Drop</strong><br/><sub>33.9 pp mean clean–wild gap across 15 frontier MLLMs</sub></td>
    <td align="center" width="25%"><strong>87.8% Perceptual</strong><br/><sub>Attributed to 3 visual primitives vs. 1.4% primary math errors</sub></td>
    <td align="center" width="25%"><strong>−31.6% Gap</strong><br/><sub>Teacher-free ECPSA (+VisLR) lifts wild acc +9.0 pp on 5K views</sub></td>
  </tr>
</table>
</div>

---

## Overview

This repository provides the official evaluation harness, GPT-5.4 hybrid judge (`v6.14`), front-end preprocessing and Premise Oracle baselines, post-RoPE QKV attention probing toolkit, and **ECPSA** self-alignment pipeline for **HIW-100**.

- **Paired Clean–Wild Evaluation (`HIW-100`):** 100 de-identified student desk photographs paired with their digital question-bank originals, evaluated strictly against each image's visibly printed premises via frozen **Own-Side Gold** rubrics (**99.3%** human agreement across 6,000 outputs).
- **Universal Collapse & Ranking Inversion:** Every evaluated MLLM drops sharply on photographs (mean **80.8% → 46.9%**, −33.9 pp). Clean-image leaders (`Kimi-k2.6`, `GPT-6-Astra` at 93.0%) trail models with lower clean scores on wild captures.
- **Limits of Extended Reasoning:** Scaling test-time reasoning up to `+96K` tokens yields at most **69.0%** wild accuracy (`Qwen3.8-Max`), leaves a **30.9 pp** mean gap, and regresses up to **−13.0 pp** (`Gemini-3.1-Pro`) when chains of thought rationalize misread premises.
- **Mechanistic Diagnosis & Self-Alignment (`ECPSA`):** Post-RoPE QKV probing traces failures to visual-token attention dilution on degraded strokes. Training a model on its own verified clean solutions from public `CMM-Math` paired with synthetic degradations lifts wild accuracy by **+7.0 to +9.0 pp** and shrinks the clean–wild gap by **23.7%–31.6%** (**−40.0%** on single-factor items).

---

## Benchmark

<p align="center">
  <img src="./figures/fig2_curation_artifacts.png" width="84%" alt="HIW-100 four-stage curation funnel and co-occurring real-world visual artifacts"/>
</p>
<p align="center">
  <em><strong>Figure 2. Benchmark curation and real-world artifact profile.</strong> (a) Four-stage curation funnel from 1.072M mobile queries to 100 blind-verified pairs with 99.3% GPT-5.4 judge agreement. (b) Co-occurring degradations in wild photographs: handwriting presence (85%), intrusive ink (61%), rotation/skew (49%), spatial/3D diagrams (31%), cast shadows (22%), and defocus (14%).</em>
</p>

| Dimension | Specification | Count / Metric |
| :--- | :--- | :---: |
| **Paired Items** | Digital question-bank clean vs. handheld student desk photo | **100** (`109` clean / `100` wild images) |
| **Own-Side Gold Units** | Frozen rubrics annotated strictly on visible printed content | **220** clean / **230** wild (`95` Same-K) |
| **Subject Coverage** | Math (`73`), Structured Reading (`19`), Physics (`3`), Univ. EE/CS/Bio/Other (`5`) | **100** |
| **Edition Strata** | `SubStrict` (`54`), `SameAns_DiffText` (`18`, `SubEqAns=72`), `DiffAns_SameK` (`23`), `DiffK` (`5`) | **100** |
| **Blind Legibility & Judge** | Two-annotator blind transcription + GPT-5.4 `v6.14` hybrid verifier | **κ = 0.98** · **99.3%** agreement |
| **Diagnostic Annotations** | Audited intrusive-ink slice (`N=45`) + Premise Oracle stem/relations | **100 / 100** · **0 EXIF** |

---

## Leaderboard

Deterministic single-run evaluation (`temperature=0`) across all **15 frontier and open-weight MLLMs** on **HIW-100** (`N=100`, Paper Table 2). Accuracies and relative retention (R<sub>ret</sub> = Wild / Clean) are percentages; gaps (Δ<sub>gap</sub> = Clean − Wild) and thinking gains (Δ<sub>think</sub>) are percentage points (pp).

| Model | Category | NoThink Clean | NoThink Wild | Δ<sub>gap</sub> ↓ | R<sub>ret</sub> ↑ | +96K Clean | +96K Wild | Δ<sub>think</sub> ↑ | +96K Δ<sub>gap</sub> ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kimi-k2.6** | Proprietary Flagship | **93.0** | 58.0 | 35.0 | 62.4 | 81.0 | 55.0 | −3.0 | 26.0 |
| **GPT-6-Astra** | Commercial Flagship | **93.0** | 55.0 | 38.0 | 59.1 | **96.0** | 60.0 | +5.0 | 36.0 |
| **Gemini-3.1-Pro** | Commercial Flagship | 91.0 | 57.0 | 34.0 | 62.6 | 77.0 | 44.0 | −13.0 | 33.0 |
| **Qwen3.8-Max** | Proprietary Flagship | 89.0 | 62.0 | 27.0 | 69.7 | 87.0 | **69.0** | +7.0 | **18.0** |
| **Kimi-K3** | Proprietary Flagship | 89.0 | 60.0 | 29.0 | 67.4 | 91.0 | 63.0 | +3.0 | 28.0 |
| **Qwen3.5-397B-A17B** | Open-Weight MoE | 85.0 | **63.0** | 22.0 | **74.1** | 84.0 | 62.0 | −1.0 | 22.0 |
| **Claude-Opus-5.5** | Commercial Flagship | 85.0 | 60.0 | 25.0 | 70.6 | 89.0 | 60.0 | +0.0 | 29.0 |
| **Doubao-Seed-2.1-Pro** | Proprietary Flagship | 81.0 | 60.0 | **21.0** | **74.1** | 83.0 | 57.0 | −3.0 | 26.0 |
| *Top-8 Flagship Mean* | — | *88.3* | *59.4* | *28.9* | *67.5* | *86.0* | *58.8* | *−0.6* | *27.2* |
| **Qwen3.8-Flash-Next** | Proprietary Flash | 77.0 | 47.0 | 30.0 | 61.0 | 87.0 | 62.0 | +15.0 | 25.0 |
| **GLM-5.3-Flash** | Proprietary Flash | 76.0 | 34.0 | 42.0 | 44.7 | 78.0 | 36.0 | +2.0 | 42.0 |
| **Qwen3.6-35B-A3B** | Open-Weight MoE | 74.0 | 36.0 | 38.0 | 48.6 | 77.0 | 46.0 | +10.0 | 31.0 |
| **DeepSeek-v4.1-flash** | Open-Weight MoE | 73.0 | 41.0 | 32.0 | 56.2 | 73.0 | 45.0 | +4.0 | 28.0 |
| **GPT-5.4** | Commercial Baseline | 73.0 | 13.0 | 60.0 | 17.8 | 84.0 | 30.0 | **+17.0** | 54.0 |
| **Qwen3.5-35B-A3B-Instruct** | Open-Weight MoE | 70.0 | 34.0 | 36.0 | 48.6 | 75.0 | 45.0 | +11.0 | 30.0 |
| **Gemma-4-31B-IT** | Open-Weight Dense | 63.0 | 23.0 | 40.0 | 36.5 | 69.0 | 33.0 | +10.0 | 36.0 |
| ***All 15 Models Mean*** | — | ***80.8*** | ***46.9*** | ***33.9*** | ***56.9*** | ***82.1*** | ***51.1*** | ***+4.3*** | ***30.9*** |

---

## Perceptual Analysis

Auditing **288** clean-correct / wild-incorrect drops attributes **87.8%** of failures to three visual primitives—**glyph recognition (35.1%)**, **spatial relation binding (34.4%)**, and **printed/handwritten separation (28.1%)**—versus only **1.4%** primary mathematical reasoning errors.

<p align="center">
  <img src="./figures/fig3_failure_triptych.png" width="98%" alt="Qualitative failure triptych across glyph recognition, spatial relation binding, and printed/handwritten separation"/>
</p>
<p align="center">
  <em><strong>Figure 3. Qualitative failure taxonomy on HIW-100.</strong> Representative cases where frontier MLLMs solve the clean digital original but fail on the corresponding student photograph due to (a) fine-grained glyph misreading, (b) rotated/3D spatial relation binding errors, and (c) intrusive handwriting contamination.</em>
</p>

To test whether failures originate in visual grounding rather than downstream reasoning, we hook post-RoPE query–key attention on `Qwen3.5-397B-A17B` across selected vision and decoder layers (`V-L23`, `L3`, `L31`, `L59`) and compare ROI enrichment against 256 same-size random control boxes:

<table>
  <tr>
    <td width="56%" align="center" valign="bottom">
      <img src="./figures/fig4_qkv_probe.png" alt="Post-RoPE QKV cross-modal attention probe on clean vs. wild pairs"/>
      <br/><sub><strong>Figure 4. Post-RoPE QKV attention localization.</strong> Wild degradations divert visual-token attention away from critical premises onto surrounding clutter and ink.</sub>
    </td>
    <td width="44%" align="center" valign="bottom">
      <img src="./figures/fig5_layer_trajectory.png" alt="Cross-layer ROI attention enrichment trajectory across decoder layers"/>
      <br/><sub><strong>Figure 5. Cross-layer ROI enrichment.</strong> Grounding divergence emerges across middle-to-late cross-modal fusion layers where visual premises enter symbolic reasoning.</sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>Front-End Image Preprocessing Baselines (Paper Table 5)</strong> — <em>Why naive enhancement hurts (-4.0 to -7.0 pp)</em></summary>
<br/>

On a matched live `Qwen3.8-Max` snapshot (`N=100`), off-the-shelf deshadowing, sharpening, and 4-way orientation correction destroy faint strokes or misrotate dense diagrams, reducing overall wild accuracy:

| Front-End Pipeline | Wild Acc (%) | Unit Acc (%) | Δ<sub>wild</sub> (pp) | +Rescues / −New Failures (McNemar *p*) | Prim. I (Glyph) | Prim. II (Relations) | Prim. III (Separation) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Raw Wild Input** | **68.0** | **80.5** | 0.0 | — | 78.9 | **55.6** | 73.9 |
| 1. `DocEnhance` (Deshadow + Sharp) | 64.0 | 73.5 | −4.0 | +7 / −11 (0.48) | 81.6 | 48.1 | 73.9 |
| 2. `AutoOrient` (4-Way OSD) | 62.0 | 67.4 | −6.0 | +7 / −13 (0.26) | **84.2** | 51.9 | **80.4** |
| 3. `AutoOrient + DocEnhance` | 61.0 | 77.2 | −7.0 | +6 / −13 (0.17) | 81.6 | **55.6** | 73.9 |

</details>

---

## ECPSA

**Endogenous Counterfactual Perceptual Self-Alignment (`ECPSA`)** trains a model on its own verified clean-image solutions from **2,500** non-overlapping public `CMM-Math` problems paired with **2,500** synthetically degraded views (**5,000** views total; 83% single-factor optical/geometric perturbations, 17% co-planar handwritten overlays) for **one epoch** without any external teacher model (Paper Table 6).

| Subset / Regime (`Qwen3.6-35B-A3B`) | *N* (Drops) | Base C / W (Δ<sub>gap</sub>) | Aligned C / W (Δ<sub>gap</sub>) | Δ<sub>wild</sub> ↑ | ΔGap<sub>rel</sub> ↓ | Drop Recovery ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall (Uniform LR, `1e-5`)** | 100 (41) | 74.0 / 36.0 (38.0) | 72.0 / 43.0 (29.0) | **+7.0 pp** | **−23.7%** | **34.1%** |
| 1. Single-Factor Subset | 38 (18) | 76.3 / 36.8 (39.5) | 76.3 / **52.6** (**23.7**) | **+15.8 pp** | **−40.0%** | **44.4%** |
| 2. Prim. I (Glyph Recognition) | 38 (15) | 79.0 / 44.7 (34.2) | 84.2 / **55.3** (**28.9**) | **+10.5 pp** | **−15.4%** | **40.0%** |
| 3. Prim. II (Spatial Relations) | 27 (16) | 63.0 / 14.8 (48.1) | 55.6 / 18.5 (37.0) | +3.7 pp | −23.1% | 25.0% |
| 4. Prim. III (Ink Separation) | 19 (6) | 79.0 / 52.6 (26.3) | 79.0 / **63.2** (**15.8**) | **+10.5 pp** | **−40.0%** | **50.0%** |
| **Overall (`+VisLR`: `2e-5` Vis / `5e-6` LLM)** | 100 (41) | 74.0 / 36.0 (38.0) | 71.0 / **45.0** (**26.0**) | **+9.0 pp** | **−31.6%** | **29.3%** |

---

## Quick Start

### 1. Installation & Dataset Access

```bash
git clone https://github.com/AllSpark-Research/HIW-100.git
cd HIW-100
pip install -e ".[hf]"
```

Request instant academic access on [Hugging Face (`AllSpark-Research/HIW-100`)](https://huggingface.co/datasets/AllSpark-Research/HIW-100), then authenticate:

```bash
huggingface-cli login
```

### 2. Deterministic Inference (`NoThink` & `+96K Think`)

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"

# Standard Direct Inference (NoThink)
python -m hiw100.infer \
  --dataset AllSpark-Research/HIW-100 \
  --model qwen3.8-max \
  --max-tokens 4096 \
  --temperature 0.0 \
  --output runs/qwen38_max_nothink_preds.jsonl

# Extended Reasoning (+96K Think)
python -m hiw100.infer \
  --dataset AllSpark-Research/HIW-100 \
  --model qwen3.8-max \
  --max-tokens 98304 \
  --temperature 0.0 \
  --extra-body '{"enable_thinking": true}' \
  --output runs/qwen38_max_think_preds.jsonl
```

### 3. Own-Side Gold Evaluation (`GPT-5.4` Hybrid Judge `v6.14`)

```bash
python -m hiw100.judge \
  --dataset AllSpark-Research/HIW-100 \
  --predictions runs/qwen38_max_nothink_preds.jsonl \
  --judge-model gpt-5.4-2026-03-05 \
  --output runs/qwen38_max_nothink_scores.jsonl \
  --report runs/qwen38_max_nothink_report.json
```

The report automatically computes exact paired problem/unit accuracy, clean–wild gap, relative retention, 10,000-resample paired Bootstrap 95% CI, exact two-sided McNemar *p*-value, and stratifications over `Full (N=100)`, `SubStrict (N=54)`, `SubEqAns (N=72)`, `Audited Intrusive Ink (N=45)`, and `Objective (N=40) vs. Subjective/Mixed (N=60)`.

<details>
<summary><strong>Diagnostic Baselines (DocEnhance / AutoOrient / Premise Oracle)</strong></summary>
<br/>

```bash
# Front-end preprocessing baseline (Paper Table 5)
python -m hiw100.baselines.preproc \
  --dataset AllSpark-Research/HIW-100 \
  --mode doc_enhance \
  --output-dir runs/preproc_media

# Premise Oracle recovery ablation (Table S6: raw_wild / plus_stem / plus_stem_and_relations)
python -m hiw100.baselines.premise_oracle \
  --dataset AllSpark-Research/HIW-100 \
  --model qwen3.8-max \
  --output-dir runs/premise_oracle_qwen38_max
```

</details>

<details>
<summary><strong>Teacher-Free ECPSA Self-Alignment (Public CMM-Math + ms-swift)</strong></summary>
<br/>

```bash
# Step 1: Build 5,000 paired clean + degraded views (83% single-factor, 17% handwritten overlay)
python -m ecpsa.build_dataset \
  --clean-verified-jsonl /path/to/cmm_math_verified_clean_solutions.jsonl \
  --output-dir ./ecpsa_data \
  --max-problems 2500

# Step 2: One-epoch self-alignment with ms-swift (Uniform LR or decoupled +VisLR)
NPROC_PER_NODE=8 swift sft --config ecpsa/train_configs/ecpsa_vislr.yaml
```

</details>

<details>
<summary><strong>Repository Layout & Offline Release Verification</strong></summary>
<br/>

```text
HIW-100/
├── figures/                       # AllSpark brand lockups & paper figures for documentation
├── hiw100/
│   ├── data.py                    # HF / local Parquet loader + SHA-256 verification + ordered content builder
│   ├── prompts.py                 # Frozen Chinese inference, Premise Oracle, and GPT-5.4 v6.14 Judge prompts
│   ├── infer.py                   # OpenAI-compatible deterministic inference CLI (NoThink / +96K Think)
│   ├── judge.py                   # GPT-5.4 hybrid judge (v6.14) + JudgeConsistencyError gate + length contract
│   ├── metrics.py                 # Problem/Unit Acc, Gap, Retention, Bootstrap 95% CI, McNemar, SubStrict strata
│   └── baselines/
│       ├── preproc.py             # DocEnhance / AutoOrient / Cascade preprocessing baselines (Table 5)
│       └── premise_oracle.py      # Raw Wild / +Stem / +Stem+Rel recovery ablation (Table S6)
├── probing/
│   └── qkv_probe.py               # Post-RoPE QKV cross-modal attention grid & 256-box ROI enrichment (Sec. 5.1)
├── ecpsa/
│   ├── degradations.py            # Procedural optical, 3D perspective/rotation, and handwritten overlay operators
│   ├── build_dataset.py           # Teacher-free ECPSA paired view builder from public CMM-Math (Sec. 5.4)
│   └── train_configs/             # Uniform LR (1e-5) and decoupled +VisLR (2e-5 / 5e-6) ms-swift configs
└── scripts/
    └── verify_release.py          # Offline 6-stage integrity & smoke verification suite
```

Run the offline verification suite against a local Parquet or HF snapshot:

```bash
python scripts/verify_release.py --dataset /path/to/hiw100-hf
```

</details>

---

## Citation

If you find **HIW-100**, the **Own-Side Gold** protocol, or **ECPSA** helpful in your research, please cite:

```bibtex
@article{hiw100_2026,
  title   = {Homework in the Wild: Revealing the Perception--Reasoning Imbalance in Multimodal Foundation Models},
  author  = {AllSpark Research and Pevek Multimodal Foundation Team},
  journal = {arXiv preprint},
  year    = {2026}
}
```

---

## License & Ethics

- **Code:** Released under the [Apache License 2.0](./LICENSE).
- **Dataset (`HIW-100`):** Released under [`CC-BY-NC-4.0`](https://huggingface.co/datasets/AllSpark-Research/HIW-100) for non-commercial academic research and model evaluation only. All photographs were double-checked, tightly cropped to remove PII, and verified to contain zero EXIF/GPS metadata. Please do **not** include `HIW-100` in any pretraining, fine-tuning, or RL corpus.
