# HIW-100: Homework in the Wild

Official evaluation harness, diagnostic probing tools, and self-alignment code for:

> **Homework in the Wild: Revealing the Perception--Reasoning Imbalance in Multimodal Foundation Models**
> AllSpark Research $\cdot$ Pevek Multimodal Foundation Team

[![Dataset](https://img.shields.io/badge/HuggingFace-HIW--100-ffd21e.svg)](https://huggingface.co/datasets/AllSpark-Research/HIW-100)
[![License: Code](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![License: Data](https://img.shields.io/badge/Data%20License-CC%20BY--NC%204.0-lightgrey.svg)](https://huggingface.co/datasets/AllSpark-Research/HIW-100)

---

## Highlights

- **Paired Clean--Wild Benchmark (`HIW-100`):** 100 de-identified student homework photographs paired with corresponding digital question-bank originals, backed by **100% blind human legibility verification** ($\kappa=0.98$) and frozen **Own-Side Gold** rubrics (220 clean / 230 wild scoring units; **99.3% GPT-5.4 hybrid judge agreement**).
- **Universal Clean--Wild Collapse:** Across 15 frontier MLLMs, standard-inference accuracy drops by **21.0–60.0 pp** (mean **33.9 pp**). Extended reasoning (up to `+96K` tokens) yields at most **69.0%** wild accuracy and can regress by up to **-13.0 pp**.
- **Perceptual Attribution & Probing:** Auditing 288 clean-correct/wild-incorrect drops attributes **87.8%** to three perceptual difficulties—*glyph recognition* (35.1%), *spatial relation binding* (34.4%), and *printed/handwritten separation* (28.1%)—versus **1.4%** primary mathematical reasoning errors.
- **Endogenous Counterfactual Perceptual Self-Alignment (`ECPSA`):** Training a model on its own verified clean solutions from public `CMM-Math` paired with synthetically degraded views improves wild accuracy by **+7.0 to +9.0 pp** and compresses the clean--wild gap by **23.7%–31.6%** (**40.0%** on single-factor degradations).

---

## Leaderboard Summary (Paper Table 2)

| Model | NoThink Clean (%) | NoThink Wild (%) | Gap (pp) | +96K Think Clean (%) | +96K Think Wild (%) | Think Gain (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Kimi-k2.6 | **93.0** | 58.0 | 35.0 | 81.0 | 55.0 | -3.0 |
| GPT-6-Astra | **93.0** | 55.0 | 38.0 | **96.0** | 60.0 | +5.0 |
| Gemini-3.1-Pro | 91.0 | 57.0 | 34.0 | 77.0 | 44.0 | -13.0 |
| Qwen3.8-Max | 89.0 | 62.0 | 27.0 | 87.0 | **69.0** | +7.0 |
| Kimi-K3 | 89.0 | 60.0 | 29.0 | 91.0 | 63.0 | +3.0 |
| Qwen3.5-397B-A17B | 85.0 | **63.0** | 22.0 | 84.0 | 62.0 | -1.0 |
| Claude-Opus-5.5 | 85.0 | 60.0 | 25.0 | 89.0 | 60.0 | +0.0 |
| Doubao-Seed-2.1-Pro | 81.0 | 60.0 | **21.0** | 83.0 | 57.0 | -3.0 |
| *All 15 Models Mean* | *80.8* | *46.9* | *33.9* | *82.1* | *51.1* | *+4.3* |

---

## Installation

```bash
git clone https://github.com/AllSpark-Research/HIW-100.git
cd HIW-100
pip install -e ".[hf]"
```

Access the gated `HIW-100` dataset on Hugging Face (`https://huggingface.co/datasets/AllSpark-Research/HIW-100`), then log in:

```bash
huggingface-cli login
```

---

## Repository Structure

```text
HIW-100/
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
│   └── train_configs/             # Uniform LR (`1e-5`) and decoupled `+VisLR` (`2e-5`/`5e-6`) ms-swift configs
└── scripts/
    └── verify_release.py          # Offline integrity & smoke verification suite
```

---

## Quick Start

### 1. Run Deterministic Inference (`NoThink` or `+96K Think`)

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

### 2. Evaluate with Own-Side Gold GPT-5.4 Hybrid Judge (`v6.14`)

```bash
python -m hiw100.judge \
  --dataset AllSpark-Research/HIW-100 \
  --predictions runs/qwen38_max_nothink_preds.jsonl \
  --judge-model gpt-5.4-2026-03-05 \
  --output runs/qwen38_max_nothink_scores.jsonl \
  --report runs/qwen38_max_nothink_report.json
```

The generated report automatically includes exact paired accuracy, unit accuracy, clean--wild gap, relative retention, 10,000-resample Bootstrap 95% CI, exact two-sided McNemar $p$-value, and stratifications across `Full (N=100)`, `SubStrict (N=54)`, `SubEqAns (N=72)`, `Audited Intrusive Ink (N=45)`, and `Objective (N=40) vs. Subjective/Mixed (N=60)`.

### 3. Diagnostic Baselines (`DocEnhance` / `AutoOrient` / `Premise Oracle`)

```bash
# Front-end preprocessing baseline (Table 5)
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

### 4. Teacher-Free ECPSA Self-Alignment (Public `CMM-Math`)

```bash
# Step 1: Build 5,000 paired clean + degraded views (83% single-factor, 17% co-planar handwriting)
python -m ecpsa.build_dataset \
  --clean-verified-jsonl /path/to/cmm_math_verified_clean_solutions.jsonl \
  --output-dir ./ecpsa_data \
  --max-problems 2500

# Step 2: Train with ms-swift (Uniform LR or decoupled +VisLR)
NPROC_PER_NODE=8 swift sft --config ecpsa/train_configs/ecpsa_vislr.yaml
```

### 5. Offline Release Verification

```bash
python scripts/verify_release.py --dataset /path/to/hiw100-hf
```

---

## Citation

```bibtex
@article{hiw100_2026,
  title   = {Homework in the Wild: Revealing the Perception--Reasoning Imbalance in Multimodal Foundation Models},
  author  = {AllSpark Research and Pevek Multimodal Foundation Team},
  journal = {arXiv preprint},
  year    = {2026}
}
```

---

## License

- **Code:** Licensed under the [Apache License 2.0](LICENSE).
- **Dataset (`HIW-100`):** Licensed under `CC-BY-NC-4.0` for non-commercial academic evaluation and research only (see Hugging Face Dataset Card for full anti-contamination terms).
