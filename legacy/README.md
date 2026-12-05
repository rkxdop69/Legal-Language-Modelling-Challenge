# Legacy Full-Scale Experimental & Pipeline Code (Phases 1–7)

This directory contains the complete end-to-end training, continual pretraining, fine-tuning, adaptation benchmarking, calibration, error analysis, data exploration, and CodaBench submission generation scripts executed across Phases 1–7.

While [`../code/`](../code/) holds the clean modularized submission code corresponding to the ZIP deliverable and [`../phase1_complete_pipeline.ipynb`](../phase1_complete_pipeline.ipynb)–[`../phase7_complete_pipeline.ipynb`](../phase7_complete_pipeline.ipynb) hold the consolidated notebooks, the scripts in `legacy/` capture the full raw experimentation history needed to reconstruct the project end-to-end.

## Prerequisites & Dataset Paths
1. Copy `.env.example` at the repository root to `.env` and populate `HF_TOKEN` with a Hugging Face token authorized for `Exploration-Lab/CS-781-Capstone`.
2. Install dependencies from the root [`../requirements.txt`](../requirements.txt).
3. Update dataset snapshot paths if your local Hugging Face cache snapshot path differs from `~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/...`.
4. Note: Model checkpoints (`.pt`, `.bin`, `.safetensors`) and prediction archives (`.zip`) are excluded from Git tracking; Phase 1 must be run first to generate the base `LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M` checkpoint before running Phases 2–7 fine-tuning scripts.

## Directory Breakdown

- **`phase_1/`** — Legal LM Pretraining from Scratch & 30M Multi-Source Continual Pretraining:
  - `CS781_Phase1_Starter_Code_Original.ipynb`, `CS781_Phase1_Starter_Code.ipynb`, `CS781_Phase1_Starter_Code.py`
  - `run_experiments.py` (4-architecture bakeoff: LLaMA-181M, GPT-2-182M, Mistral-SWA-181M, BART-158M)
  - `train_llama_multisource_30m.py` (30M multi-source continual pretraining across Acts, High Courts, Tribunals)
  - `phase1_complete_pipeline.py`, `generate_temperature_submissions.py`, `PHASE_1_DESIGN_CHOICES_AND_ANALYSIS.md`
  - Generation speed, batch decoding, vocab, and repetition penalty diagnostics
- **`phase_2/`** — Legal Named Entity Recognition (L-NER):
  - `phase2_lner_pipeline.py` (bidirectional adapter, sliding window, multi-paradigm training)
  - `train_improved_phase2.py`, `train_12layer_experiment.py`, `evaluate_enhanced_pipeline.py` (Fold 1+2 fine-tuning, word-boundary snapping, connector bridging, stopword filtering)
  - `test_preamble_grounding.py`, `generate_phase2_notebook.py`
- **`phase_3/`** — Rhetorical Role Prediction (RR):
  - `phase3_rr_pipeline.py` (6-paradigm benchmark: Baseline FT, LoRMA, LoRA, KD, IA3, rsLoRA + smoothed class weights)
  - `train_improved_phase3.py` (Hierarchical BiLSTM & Boundary Shift structural discourse engine — 0.5735 Macro-F1)
- **`phase_4/`** — Court Judgment Prediction & Explanation (CJPE / ILDC):
  - `phase4_cjpe_pipeline.py` (Head-Tail windowing + 4x512 Hierarchical Chunk Attention Pooling + 6-paradigm benchmark — 0.6136 Macro-F1)
- **`phase_5/`** — Legal Statute Identification (LSI):
  - `phase5_lsi_pipeline.py` (neural LLaMA + LoRMA / LoRA / rsLoRA / KD / Hierarchical Attention)
  - `build_phase5_master_pipeline.py`, `experiment_improved_lsi.py`, `tune_lsi_classifiers.py` (Full-corpus 60k n-gram calibration + adaptive per-statute thresholding — 0.4014 Macro-F1)
  - Class imbalance diagnostics, stacking/fusion ablations, chunking/VRAM benchmarks, notebook builder (`generate_notebook.py`)
- **`phase_6/`** — Abstractive Legal Summarization (IN-Abs):
  - `build_phase6_master_pipeline.py`, `run_phase6_experiments.py`, `prepare_phase6_splits.py` (Top-4 FT, LoRMA, LoRA, KD, Hierarchical Chunking, rsLoRA — 0.8074 BERTScore F1)
  - `benchmark_extractive_baselines.py`, `save_phase6_results.py`, `generate_phase6_notebook.py`, validation/verification scripts
- **`phase_7/`** — Prior Case Retrieval (PCR):
  - `build_phase7_breakthrough_submissions.py`, `build_phase7_master_pipeline.py`, `evaluate_all_6_paradigms.py`, `push_dev_score.py` (Self-Match Masking + Full-Text TF-IDF + BM25 + Kanoon Citator Graph + Statutory Jaccard + Temporal Filtering — 0.4548 Micro-F1@7)
  - Dense LLaMA bi-encoder vs sparse hybrid studies, RRF, Rocchio PRF, error analysis, notebook generators
- **`utils/`** — Environment diagnostics (`check_cuda_myenv.py`, `check_imports.py`), Hugging Face exploration (`check_iltur.py`, `inspect_statutes_parquet.py`), and submission archive builder (`build_zip.py`).
