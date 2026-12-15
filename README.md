# Robustness Evaluation of IndoBERT for Cross-Domain Indonesian Clickbait Detection

## Overview

This repository provides a robustness evaluation framework for Indonesian clickbait detection using IndoBERT model variants (`base`, `large`, and `lite`). The system fine-tunes domain-specialist classifiers across five news domains, and rigorously assesses performance under domain shift (cross-domain transfer) and contextual semantic perturbations (word substitutions) backed by Bayesian statistical tests.

---

## Key Features

- **Multi-Model Support:** Fine-tune and benchmark 3 IndoBERT variants (`indobenchmark/indobert-base-p1`, `indobenchmark/indobert-large-p1`, and `indobenchmark/indobert-lite-base-p1`).
- **Domain-Shift Matrix (RQ1 & RQ2):** Complete 5×5 cross-domain evaluation across Technology, Politics, Health, Sport, and Education domains, quantifying **Source Drop (SD)** and **Target Drop (TD)**.
- **Contextual Semantic Perturbation (RQ3):** 3-level perturbation testing using masked contextual synonym substitution via IndoBERT embedding cosine similarity (target interval $[0.80, 0.95]$) at **Low (10%)**, **Medium (20%)**, and **High (30%)** word change intensities.
- **Strictly Separated Evaluation Bases:**
  - **Full Test Set (750 headlines; 150/domain):** Used for primary in-domain, cross-domain, SD, and TD metrics.
  - **Matched Subset (361 headlines):** Only headlines successfully perturbed across all 3 levels simultaneously to ensure controlled, identical headline comparisons (`Clean`, `Low`, `Medium`, `High`) without sample bias.
- **Bayesian Statistical Analysis:** Hierarchical/paired Bayesian estimation comparing models, domains, and perturbation levels with 95% Credible Intervals (CI), ROPE analysis, and MCMC convergence diagnostics ($\hat{R}$, ESS, divergences).
- **Linguistic Error & Pattern Analysis:** Rule-based pattern detection (sensational wording, numerical claims, rhetorical questions, named entities, domain jargon) in misclassifications.
- **Interactive UI/UX Streamlit Dashboard (RQ4 & Deployment):** Modern dark-themed dashboard (`src/dashboard_app.py`) featuring 7 dedicated tabs matching research questions, live headline inference (local or remote via Hugging Face Space), and one-click data downloads.
- **Pipeline Debug Observability:** Structured zero-overhead logging across all pipeline stages with `DEBUG_PIPELINE=1`.

---

## Project Structure

```
ths_test/
├── dataset/
│   ├── data/                          # Per-domain CSV files + thesaurus
│   │   ├── technology.csv
│   │   ├── politic.csv
│   │   ├── health.csv
│   │   ├── sport.csv
│   │   ├── education.csv
│   │   └── dict.json                  # Indonesian Thesaurus (victoriasovereigne/tesaurus)
│   ├── Dataset-description.md         # Dataset specifications and annotation details
│   ├── dataset_eda.ipynb              # Exploratory data analysis notebook
│   └── scrap.py                       # Web scraping utilities
├── deploy/
│   └── gradio_space/                  # Hugging Face Space inference backend
│       ├── app.py                     # Gradio app for remote prediction
│       ├── requirements.txt           # Inference dependencies (torch, transformers)
│       └── README.md
├── src/                               # Core modules
│   ├── config.py                      # Central configuration (paths, hyperparameters, thresholds)
│   ├── data_manager.py                # Dataset loading, schema validation, 70/15/15 stratified split
│   ├── model_trainer.py               # Fine-tuning loop, linear warmup, checkpoint management
│   ├── perturbation_engine.py         # Contextual semantic synonym substitution engine
│   ├── evaluation_engine.py           # Evaluation runner (in-domain, cross-domain, perturbation)
│   ├── statistical_analyzer.py        # Bayesian analysis, 95% CI, ROPE, bootstrap tests
│   ├── error_analyzer.py              # Linguistic pattern analysis for misclassified headlines
│   ├── pattern_analysis.py            # Pattern feature extraction utilities
│   ├── run_pattern_analysis.py        # Script for batch pattern extraction
│   ├── print_evaluation_summary.py    # Summary printer and console visualisations
│   ├── dashboard_app.py               # Modernised Streamlit dashboard (7 interactive tabs)
│   ├── dashboard_data.py              # Data loader and aggregation layer for dashboard
│   ├── dashboard_guide.py             # Guidance, methodology notes, glossary, and tab texts
│   ├── debug_logger.py                # Zero-overhead structured logging
│   ├── train_pipeline.py              # Training CLI orchestrator
│   ├── evaluate_pipeline.py           # Evaluation CLI orchestrator
│   ├── smoke_test.py                  # Quick smoke test for core components
│   ├── test_suite.py                  # Pytest unit and integration test suite
│   └── utils.py                       # Common helper functions
├── tools/                             # Automation and deployment tools
│   ├── check_deployed_dashboard.py    # Health check for deployed dashboard and HF space
│   ├── deploy_gradio_space.py         # Deployment script to sync code to HF Space
│   └── extract_weights.py             # Checkpoint packaging utility
├── run_base.ipynb                     # Notebook: train & evaluate IndoBERT base
├── run_large.ipynb                    # Notebook: train & evaluate IndoBERT large
├── run_lite.ipynb                     # Notebook: train & evaluate IndoBERT lite
├── run_bayesian_statistics.ipynb      # Notebook: joint Bayesian statistical synthesis
├── requirements.txt                   # Dashboard dependencies (Streamlit Community Cloud)
├── requirements-live.txt              # Local live prediction dependencies (torch + transformers)
├── requirements-full.txt              # Full suite (training, evaluation, statistical modelling)
└── README.md
```

---

## System Architecture

```mermaid
graph TD
    A[Raw Dataset<br/>5,000 headlines across 5 domains] --> B[Data Manager<br/>validate · stratified split 70/15/15 · tokenise]
    B --> C{5 Domain Specialists}
    C --> D[Technology]
    C --> E[Politics]
    C --> F[Health]
    C --> G[Sport]
    C --> H[Education]

    D & E & F & G & H --> I[Model Trainer<br/>AdamW · Linear Schedule · Early Stopping]
    I --> J[IndoBERT Base / Large / Lite Checkpoints]

    J --> K[Evaluation Engine]
    K --> L[Full Test Set: In-Domain 150/domain]
    K --> M[Full Test Set: Cross-Domain 5×5 Matrix]

    J --> N[Perturbation Engine<br/>Contextual Semantic Substitution]
    N --> O[Low: 10% words]
    N --> P[Medium: 20% words]
    N --> Q[High: 30% words]
    O & P & Q --> R[Matched Subset Robustness: 361 headlines]

    L & M & R --> S[Statistical Analyzer<br/>Bayesian Estimation · 95% CI · ROPE]
    S --> T[Error Analyzer<br/>Linguistic Pattern Breakdown]

    S & T --> U[Streamlit Dashboard / Hugging Face Inference Space]
    U --> V[1. Overall Accuracy]
    U --> W[2. New Domains / Heatmap]
    U --> X[3. Title Replaced with Synonyms]
    U --> Y[4. Statistical Evidence]
    U --> Z[5. Test Your Own Title]
```

---

## Dataset

- **Volume:** 5,000 Indonesian news headlines from 5 major publishers (CNN Indonesia, Kompas, Detik, Tempo, Tribun News).
- **Domains:** 5 balanced domains (1,000 headlines each): `Technology`, `Politics`, `Health`, `Sport`, and `Education`.
- **Annotations:** Labelled as `clickbait` (1) or `non-clickbait` (0) by 3 annotators with majority voting (Fleiss' $\kappa = 0.72$, agreement rate 87%).
- **Split:** Stratified 70% train (700/domain), 15% validation (150/domain), and 15% test (150/domain $\rightarrow$ 750 total test set).

See [`dataset/Dataset-description.md`](dataset/Dataset-description.md) for full annotation details and guidelines.

---

## Perturbation Methodology

The perturbation engine applies contextual semantic word substitution:

1. **Candidate Extraction:** Queries Indonesian Thesaurus (`dataset/data/dict.json`) via exact match, reverse synonym, and Sastrawi root-word lookup.
2. **Filtering Criteria:**
   - Same POS / syntactic role.
   - Word cosine similarity within **$[0.80, 0.95]$** using IndoBERT contextual embeddings.
   - Candidate with the highest similarity $\le 0.95$ is selected.
3. **Levels:**
   - **Clean:** Original matched headline.
   - **Low:** 10% of eligible words replaced.
   - **Medium:** 20% of eligible words replaced.
   - **High:** 30% of eligible words replaced.

---

## Dashboard Overview

The Streamlit dashboard (`src/dashboard_app.py`) follows a dark theme with dedicated views matching the thesis research questions:

| Tab | Title | Content & Functionality | Evaluation Basis |
|---|---|---|---|
| **0** | **Mulai di sini** | Executive KPI summary (In-domain F1, Cross-domain F1, $\Delta$ High perturbation), research question mapping, glossary, and data basis guide. | Both |
| **1** | **1. Akurasi keseluruhan** | RQ2: In-domain vs. Cross-domain comparison across all 3 models with Plotly bar charts and full metric tables (Accuracy, Precision, Recall, Macro-F1). | Full Test Set (750) |
| **2** | **2. Domain baru** | RQ1: 5×5 Transfer matrix heatmap, Source Drop (SD), Target Drop (TD) tables, and top vulnerable domain pairs. | Full Test Set (750) |
| **3** | **3. Judul dengan kata diganti** | RQ3: Macro-F1 degradation curves across Clean $\rightarrow$ Low $\rightarrow$ Medium $\rightarrow$ High and prediction flip rates (Flip %). | Matched Subset (361) |
| **4** | **4. Bukti statistik** | Bayesian credible intervals (95% CI), R-hat convergence, ESS, and contrast effect estimates. | Matched Subset (361) |
| **5** | **5. Coba judul sendiri** | RQ4: Live interactive headline classification with optional real-time synonym substitution (local or HF Space inference). | Interactive |
| **6** | **6. Ringkasan & unduhan** | Plain-language key takeaways, limitations, and one-click export for `.txt` findings and `.csv` comparisons. | Both |

---

## Installation & Setup

### Prerequisites

- Python 3.8+
- CUDA GPU recommended for model training (evaluation and dashboard can run on CPU).

### Installation

```bash
# Clone the repository
git clone https://github.com/gredss/responsible-ai-toolkit
cd responsible-ai-toolkit/ths_test

# Option A: Full environment (training, evaluation, statistical analysis)
pip install -r requirements-full.txt

# Option B: Dashboard only
pip install -r requirements.txt

# Option C: Local live prediction with dashboard
pip install -r requirements-live.txt
```

---

## Usage Guide

### 1. Model Training

```bash
# Train a specific variant (base / large / lite)
python src/train_pipeline.py --model base

# Train all three variants sequentially
python src/train_pipeline.py --model all

# Train with hyperparameter grid search
python src/train_pipeline.py --model base --grid-search
```

### 2. Comprehensive Evaluation

```bash
# Run evaluation across all scenarios
python src/evaluate_pipeline.py --model base

# Run evaluation for all models
python src/evaluate_pipeline.py --model all

# Skip perturbation testing for faster evaluation
python src/evaluate_pipeline.py --model base --skip-perturbation
```

### 3. Launching the Dashboard

```bash
streamlit run src/dashboard_app.py
```

- **Data Auto-Detection:** Automatically discovers results from `final-result-T4/results/` or `results/`. Set `DASHBOARD_RESULTS_DIR` to override.
- **Inference Mode:**
  - **Remote (default for deployment):** Set `DASHBOARD_SPACE="Gredss/indobert-clickbait-inference"` (environment variable or Streamlit secret).
  - **Local:** Provide checkpoint files in `<DASHBOARD_CHECKPOINT_DIR>/<model>/<Domain>/best_model.pt`.

### 4. Running Unit & Integration Tests

```bash
pytest src/test_suite.py -v
```

---

## Deployment Architecture

The production deployment consists of:

1. **Dashboard UI:** Hosted on Streamlit Community Cloud running `src/dashboard_app.py`.
2. **Inference Backend:** Hosted on Hugging Face Space (`Gredss/indobert-clickbait-inference`) running `deploy/gradio_space/app.py`.
3. **Model Checkpoints:** Hosted on Hugging Face Model Hub (`Gredss/indobert-clickbait-models`) storing 15 fine-tuned domain specialists.

Deploy or sync the Hugging Face Space backend with:
```bash
python tools/deploy_gradio_space.py --repo-id Gredss/indobert-clickbait-inference
```

---

## Debug Logging

Enable comprehensive debug observability without modifying code:

```bash
# Enable via environment variable
DEBUG_PIPELINE=1 python src/evaluate_pipeline.py --model base

# Enable via CLI argument
python src/evaluate_pipeline.py --model base --debug
```

Stages instrumented: `[DataManager]`, `[Tokenizer]`, `[ClickbaitDataset]`, `[ModelTrainer]`, `[Evaluation]`, `[Perturbation]`, `[Statistics]`, and `[ErrorAnalysis]`.

---

## Evaluation Metrics Summary

- **Classification:** Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Matthews Correlation Coefficient (MCC), ROC-AUC.
- **Domain Shift Robustness:**
  - $\text{Source Drop (SD)} = \text{Score}_{\text{source}\to\text{source}} - \text{Score}_{\text{source}\to\text{target}}$
  - $\text{Target Drop (TD)} = \text{Score}_{\text{target}\to\text{target}} - \text{Score}_{\text{source}\to\text{target}}$
- **Perturbation Robustness:** Macro-F1 degradation $(\text{Clean} - \text{Level})$, Prediction Flip Rate ($\text{Flip \%}$).
- **Statistical Significance:** Bayesian parameter estimation, 95% Credible Intervals, Region of Practical Equivalence (ROPE $= [-0.01, +0.01]$), MCMC convergence ($\hat{R} \le 1.01$, ESS bulk $> 400$).

---

## License

See [`LICENSE`](LICENSE) for details.
