# Dinealyze

Every dining experience, analyzed.

Dinealyze is an Aspect-Based Sentiment Analysis (ABSA) web app for restaurant reviews. A single review often praises one part of a meal and criticizes another, so a single overall label hides what went right or wrong. Dinealyze pulls out each aspect mentioned in a review, scores it as positive, neutral, or negative, and groups it into seven operational categories: Food, Taste, Portion, Atmosphere, Service, Value/Price, and Cleanliness (unmatched terms go to Other).

## Example

Input review:
`"Great food but the service was dreadful!"`

- Baseline (NLTK + VADER) assigns the whole sentence one negative score, so both `food` and `service` come out negative.
- Dinealyze (BERT BIO + DeBERTa-v3) scores each aspect in context: `food` is positive (Food) and `service` is negative (Service).

## Features

Review analyzer tab:
- Single review analysis with inline aspect highlights, per-aspect confidence bars, category tags, and an optional side-by-side check against the NLTK + VADER baseline.
- Batch CSV upload inside a centered pop-up dialog, with a downloadable sample file (`data/sample_reviews.csv`), column selector, merged results table grouped by review, and CSV export.
- Local SQLite history (`data/dinealyze.db`) managed with SQLAlchemy so analyzed reviews stay saved between runs, with an automatic fallback to the system temp directory on read-only cloud hosts.

Analytics tab:
- Summary KPI cards showing total reviews, total aspects, positive share, and the strongest and weakest categories.
- Seven-category health scoreboard, radar chart (0 to 100 scale), sentiment breakdown bar chart, historical trend chart, and an expandable table of saved reviews.

Benchmark tab:
- Side-by-side metrics comparing NLTK + VADER against BERT BIO + DeBERTa-v3 on the SemEval-2014 Task 4 test set, with hover tooltips explaining each score.
- Grouped metric bar chart, sentiment confusion matrix, and real mixed-sentiment test examples showing gold labels next to baseline and model predictions.

## How the pipeline works

1. Text cleanup (`src/normalizer.py`) collapses stretched letters such as `foooood` into `food` and expands common review slang, shorthand, and Indonesian dining words (`w8er`, `ambynce`, `delish`, `enak`, `mahal`, `pelayanan`).
2. Aspect extraction (`src/train_extractor.py`, `src/extractor.py`) runs a fine-tuned `bert-base-uncased` BIO token classifier (`O`, `B-ASP`, `I-ASP`) trained on SemEval-2014 spans. If no local trained weights exist in `models/aspect_extractor/`, it falls back to spaCy dependency parsing (`en_core_web_sm`). For reviews without explicit nouns (such as `"Too expensive and slow"`), spaCy rules infer implicit aspects like `price` and `service`.
3. Sentiment classification (`src/classifier.py`, `src/predict.py`) passes each `(review, aspect)` pair into `yangheng/deberta-v3-base-absa-v1.1` to get a polarity label and confidence score per aspect. At runtime, `src/predict.py` loads the weights with `low_cpu_mem_usage=True` to limit memory spikes during startup.
4. Category mapping (`src/mapper.py`) maps each aspect into one of the seven categories using keyword dictionaries, spaCy modifier and verb context (for example, `table` with `dirty` maps to `Cleanliness`, and `pasta` with `salty` maps to `Taste`), fuzzy typo matching via `difflib`, and `sentence-transformers/all-MiniLM-L6-v2` embeddings for unseen dishes. The MiniLM model loads lazily with `low_cpu_mem_usage=True` only when the rule-based steps find no match.
5. Baseline (`src/baseline.py`) extracts noun chunks with NLTK POS tagging and applies a single VADER sentence score to every extracted term.

## Tech stack

| Layer | Tools and models | Purpose |
|---|---|---|
| Aspect extraction | `bert-base-uncased`, spaCy `en_core_web_sm` | Explicit BIO span tagging and implicit aspect rules |
| Sentiment classification | `yangheng/deberta-v3-base-absa-v1.1` | Aspect-level positive, neutral, and negative scoring |
| Category mapping | `sentence-transformers/all-MiniLM-L6-v2`, `difflib`, spaCy | Hybrid 7-category aspect grouping |
| Baseline | NLTK POS tagger, VADER | Sentence-level comparison benchmark |
| Web interface | Streamlit, Plotly | Interactive dashboard and charts |
| Storage | SQLite, SQLAlchemy | Local persistence for analyzed reviews |

## Evaluation results

All scores below come from the held-out SemEval-2014 Task 4 Restaurant Reviews test set (600 sentences, 1,120 aspect terms, with `conflict` labels removed):

| Metric | Baseline (NLTK + VADER) | BERT BIO + DeBERTa-v3 | Change |
|---|---:|---:|---:|
| Aspect Extraction Precision | 0.4361 | 0.8502 | +0.4141 |
| Aspect Extraction Recall | 0.7216 | 0.9042 | +0.1826 |
| Aspect Extraction F1 | 0.5437 | 0.8764 | +0.3327 |
| End-to-End ABSA Precision | 0.3323 | 0.7197 | +0.3874 |
| End-to-End ABSA Recall | 0.5497 | 0.7654 | +0.2157 |
| End-to-End ABSA F1 | 0.4142 | 0.7419 | +0.3277 |
| Negative F1 (End-to-End) | 0.3169 | 0.7494 | +0.4325 |
| Neutral F1 (End-to-End) | 0.2317 | 0.5472 | +0.3155 |
| Positive F1 (End-to-End) | 0.4865 | 0.8099 | +0.3234 |

When evaluated on gold test aspects alone, `yangheng/deberta-v3-base-absa-v1.1` achieves 83.66% accuracy and 0.7932 Macro-F1.

## Project structure

```text
.
├── app.py                        # Streamlit web application
├── requirements.txt              # Python package dependencies
├── .streamlit/config.toml        # Streamlit dark theme configuration
├── assets/logo.svg               # Dinealyze header icon
├── data/
│   ├── sample_reviews.csv        # Sample CSV file for batch upload testing
│   ├── raw/                      # SemEval-2014 Task 4 XML files
│   └── processed/                # Train/val/test splits and evaluation_report.json
└── src/
    ├── preprocess.py             # Converts raw XML into train/val/test JSON
    ├── baseline.py               # NLTK POS + VADER baseline
    ├── train_extractor.py        # Fine-tunes the BERT BIO aspect extractor
    ├── extractor.py              # BIO, spaCy fallback, and implicit extraction
    ├── normalizer.py             # Slang and stretched-letter normalization
    ├── mapper.py                 # 7-category hybrid aspect mapper
    ├── classifier.py             # Runs DeBERTa-v3 on test aspects
    ├── evaluate.py               # Computes metrics and writes evaluation_report.json
    ├── predict.py                # Shared inference pipeline and CLI demo
    └── database.py               # SQLite + SQLAlchemy schema and queries
```

## Installation and setup

Prerequisites: Python 3.10 or newer, pip, and internet access on the first run to download Hugging Face weights and NLTK data.

1. Clone the repository and create a virtual environment:

```bash
git clone https://github.com/bertgil888/nlpProject.git
cd nlpProject
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

2. Install Python packages (this also installs the spaCy `en_core_web_sm` model wheel):

```bash
pip install -r requirements.txt
```

3. Train the local BERT BIO aspect extractor (optional, recommended):

```bash
python -m src.train_extractor
```

Trained weights are saved locally to `models/aspect_extractor/` (ignored by git). If you skip this step, Dinealyze still runs using the spaCy fallback extractor.

## Usage

### Run the web app

Start Streamlit using the virtual environment's Python binary:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. For batch analysis, upload any CSV with a text column (for example, `review`) or download `data/sample_reviews.csv` from the upload pop-up.

### Run the offline pipeline and CLI

Run any stage from the project root:

```bash
python -m src.preprocess        # Rebuild train/val/test JSON splits from XML
python -m src.baseline          # Run NLTK + VADER on the test set
python -m src.train_extractor   # Train BERT BIO extractor and save test spans
python -m src.classifier        # Score extracted test spans with DeBERTa-v3
python -m src.evaluate          # Print metrics and update evaluation_report.json
python -m src.predict           # Interactive terminal demo
```

## Troubleshooting

- `ModuleNotFoundError: No module named 'torch'` when running `streamlit run app.py`: your shell may be calling a global or Anaconda `streamlit` binary outside `.venv`. Run `python -m streamlit run app.py` with `.venv` active.
- Slow first startup: the first run downloads `yangheng/deberta-v3-base-absa-v1.1` and `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face into your local cache. Later startups load from cache.
- Missing spaCy model error: run `python -m spacy download en_core_web_sm` inside `.venv`.

## Dataset and team

Dataset: SemEval-2014 Task 4 Restaurant Reviews (`Restaurants_Train_v2.xml` and `Restaurants_Test_Gold.xml`).

Built by Group 3: Gilbert Laine Austin Wiharsa, Jovanna, Gryffyn Teh, Aaron Leonardi, and Khalisha Ramadhany.
