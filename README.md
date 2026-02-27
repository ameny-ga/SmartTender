# SmartTender AI — CV-to-Tender Matching Engine

> **A production-structured MVP built for the Inetum Student Innovation Challenge.**
> Automates the first stage of tender evaluation using Explainable AI.

---

## Overview

SmartTender AI ranks candidates by how closely their CV matches the requirements
of a given call-for-tender, using **TF-IDF vectorisation** and **cosine similarity**.

No GPT. No black box. Every score is mathematically transparent and fully explainable.

---

## Features

- Upload any tender document (`.txt`) and multiple CVs (`.txt`)
- Automatic text preprocessing (lowercasing, punctuation removal, stopword filtering)
- Top keyword extraction from the tender via TF-IDF
- Cosine similarity scoring — length-invariant, corpus-consistent
- Ranked candidate table with colour-coded assessment labels
- Score distribution bar chart
- Bundled demo mode with a realistic EU IT services tender + 5 synthetic profiles

---

## Project Structure

```
smarttender/
├── app.py            # Streamlit UI — zero business logic
├── utils.py          # AI engine: TF-IDF + cosine similarity
├── data_loader.py    # File I/O, encoding handling, validation
├── requirements.txt  # Dependencies
└── sample_data/
    ├── tender.txt    # Sample EU IT services tender (Cloud/DevOps)
    ├── cv_alice.txt  # Senior DevOps Engineer
    ├── cv_bob.txt    # Cloud Architect
    ├── cv_carol.txt  # AI/ML Specialist
    ├── cv_dan.txt    # Junior Developer
    └── cv_eve.txt    # Project Manager
```

---

## AI Method

| Component | Technology | Why |
|---|---|---|
| Vectorisation | `TfidfVectorizer` (scikit-learn) | No training data needed; rare terms amplified; fully interpretable |
| Similarity | `cosine_similarity` (scikit-learn) | Length-invariant; bounded [0,1]; canonical for sparse vectors |
| Tokenisation | Unigrams + Bigrams (`ngram_range=(1,2)`) | Captures compound terms like "cloud infrastructure" |

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/smarttender.git
cd smarttender

# 2. (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

**Demo mode**: tick *"Use bundled sample data"* in the sidebar → click *"Run Matching Analysis"*.

---

## Dependencies

```
streamlit>=1.32.0
scikit-learn>=1.4.0
pandas>=2.0.0
nltk>=3.8.1
```

No external APIs. No cloud services. Runs entirely on your local machine.

---

## Architecture

Three-layer separation of concerns:

```
app.py          → UI only (Streamlit rendering)
utils.py        → AI logic (TF-IDF, cosine similarity, preprocessing)
data_loader.py  → I/O only (file reading, validation, encoding)
```

No layer contains the logic of another. This makes each module independently testable and replaceable.

---

## Roadmap

| Phase | Improvement |
|---|---|
| 1 | Replace TF-IDF with Sentence-BERT for semantic matching |
| 2 | Add PDF parsing (`pdfminer.six`) for native CV upload |
| 3 | Multi-criteria weighted scoring (Technical 60% / Experience 30% / Soft 10%) |
| 4 | Faiss index for sub-millisecond search at scale |
| 5 | REST API (FastAPI) for third-party integration |

---

## Limitations

- Bag-of-words model — no synonym resolution ("ML" ≠ "machine learning")
- No semantic or contextual understanding
- Plain text only — PDFs must be converted first

---

## License

MIT — free to use, modify, and distribute.

---

*Built for the Inetum Student Innovation Challenge · 2024*
