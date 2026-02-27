"""
utils.py — AI Logic for SmartTender Matching Engine
=====================================================
This module contains all the AI and NLP logic, completely
decoupled from the UI layer.

Why TF-IDF?
-----------
TF-IDF (Term Frequency–Inverse Document Frequency) is a classical,
explainable weighting scheme that emphasises rare-but-relevant terms
(e.g. "Kubernetes", "Terraform") while down-weighting ubiquitous words
(e.g. "the", "and", "experience").

It is chosen here because:
  - No training data is required → zero-shot matching
  - The weights are mathematically transparent → fully explainable to a jury
  - It is computationally trivial (O(n·d) where n = docs, d = vocab size)
  - sklearn's implementation is battle-tested and production-grade

Why Cosine Similarity?
----------------------
Cosine similarity measures the angle between two TF-IDF vectors.
Unlike Euclidean distance it is length-invariant, meaning a short CV
and a long one are compared fairly on content, not raw word count.

Limitations and Roadmap:
  - Does not handle synonyms (e.g. "ML" vs "machine learning")
  - No semantic understanding (sentences order is lost)
  - Improvement path: swap TF-IDF for SBERT embeddings for semantic search
"""

import re
import string
import logging
from typing import List, Tuple, Dict

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Module-level logger — propagates to the root handler configured by the app
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


# ============================================================================
# SECTION 1: TEXT PREPROCESSING
# ============================================================================

# Words that carry no semantic value and would pollute the TF-IDF vocabulary.
# Combining sklearn's built-in English stopwords with domain-specific ones.
_EXTRA_STOPWORDS: List[str] = [
    "please", "also", "must", "shall", "well", "including", "etc",
    "may", "using", "use", "experience", "work", "years", "year",
    "minimum", "mandatory", "desirable", "preferred", "good",
    "strong", "excellent", "ability", "team", "project", "projects",
]


def preprocess_text(raw_text: str) -> str:
    """
    Normalise raw document text into a clean token string suitable for
    TF-IDF vectorisation.

    Pipeline (order matters):
      1. Lowercase → ensures "Docker" and "docker" are the same token
      2. Remove punctuation → avoids fragmented tokens like "CI/CD"
         being split into ["CI", "CD"] losing the slash as noise
      3. Remove standalone digits → years, IDs add noise without meaning
      4. Collapse whitespace → canonical format

    Parameters
    ----------
    raw_text : str
        The unprocessed document content (tender or CV).

    Returns
    -------
    str
        Cleaned, lowercase string ready for vectorisation.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        logger.warning("preprocess_text received empty or non-string input.")
        return ""

    # Step 1 — lowercase normalisation
    text = raw_text.lower()

    # Step 2 — replace punctuation with whitespace (preserve word boundaries)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))

    # Step 3 — remove standalone digit tokens (e.g. "2024", "3", "600")
    text = re.sub(r"\b\d+\b", "", text)

    # Step 4 — collapse multiple whitespace characters into single space
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================================
# SECTION 2: KEYWORD EXTRACTION
# ============================================================================

def extract_top_keywords(
    tender_text: str,
    top_n: int = 20,
) -> List[str]:
    """
    Extract the most relevant keywords from the tender document using TF-IDF.

    A single-document TF-IDF is equivalent to Term Frequency weighting when
    there is only one document.  We fit the vectoriser on the tender alone
    so the scores reflect the tender's internal term distribution.

    This is used purely for the UI "Extracted Skills" panel — it is NOT
    the same vectoriser used for candidate scoring (which is fitted on all
    documents jointly).

    Parameters
    ----------
    tender_text : str
        The preprocessed tender document text.
    top_n : int
        Number of top keywords to return (default 20).

    Returns
    -------
    List[str]
        Sorted list of the most discriminative terms in the tender.
    """
    if not tender_text:
        return []

    # Unigrams + bigrams capture compound concepts like "cloud infrastructure"
    vectoriser = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_features=500,
    )

    try:
        tfidf_matrix = vectoriser.fit_transform([tender_text])
    except ValueError as exc:
        logger.error("Keyword extraction failed: %s", exc)
        return []

    feature_names = vectoriser.get_feature_names_out()
    # Dense array: shape (1, n_features) → flatten to 1-D
    scores = tfidf_matrix.toarray()[0]

    # Sort by descending score and return top_n term strings
    ranked_indices = scores.argsort()[::-1][:top_n]
    keywords = [feature_names[i] for i in ranked_indices if scores[i] > 0]

    return keywords


# ============================================================================
# SECTION 3: MATCHING ENGINE
# ============================================================================

def compute_match_scores(
    tender_text: str,
    cv_texts: Dict[str, str],
) -> pd.DataFrame:
    """
    Core matching function: vectorise all documents jointly with TF-IDF and
    compute cosine similarity between the tender and each CV.

    Joint Vectorisation Rationale
    ------------------------------
    Fitting TF-IDF on the full corpus (tender + all CVs) ensures the IDF
    component is consistent across all documents.  A term like "Kubernetes"
    that appears in only two CVs will receive a high IDF weight, correctly
    amplifying its importance in those profiles.

    Cosine Similarity Rationale
    ----------------------------
    cosine_sim(a, b) = (a · b) / (||a|| × ||b||)
    The result is in [0, 1].  A score of 1 means the two documents have
    identical TF-IDF distributions; 0 means no shared vocabulary at all.
    Multiplying by 100 converts it to a percentage for display.

    Parameters
    ----------
    tender_text : str
        Preprocessed tender document.
    cv_texts : Dict[str, str]
        Mapping of {candidate_name: preprocessed_cv_text}.

    Returns
    -------
    pd.DataFrame
        Columns: ["Rank", "Candidate", "Match Score (%)", "Assessment"]
        Sorted by descending match score.

    Raises
    ------
    ValueError
        If fewer than one CV is provided (matching is meaningless).
    """
    if not cv_texts:
        raise ValueError("At least one CV is required for matching.")

    candidate_names = list(cv_texts.keys())
    candidate_bodies = list(cv_texts.values())

    # The tender is always the first document in the corpus so its index is 0
    all_documents = [tender_text] + candidate_bodies

    # -----------------------------------------------------------------------
    # Vectorisation — jointly fitted on the entire corpus
    # min_df=1 ensures no term is silently discarded (small corpus scenario)
    # max_features caps vocabulary to avoid memory issues at scale
    # -----------------------------------------------------------------------
    vectoriser = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_features=5000,
    )
    tfidf_matrix = vectoriser.fit_transform(all_documents)

    # Tender vector (row 0) vs all CV vectors (rows 1 onward)
    tender_vector = tfidf_matrix[0:1]
    cv_vectors = tfidf_matrix[1:]

    # cosine_similarity returns shape (1, n_cvs); flatten to 1-D
    raw_scores = cosine_similarity(tender_vector, cv_vectors)[0]

    # Convert to percentage and round for clean display
    percentage_scores = [round(float(score) * 100, 1) for score in raw_scores]

    # Build results DataFrame
    results_df = pd.DataFrame({
        "Candidate": candidate_names,
        "Match Score (%)": percentage_scores,
    })

    # Sort best-first and assign rank
    results_df = results_df.sort_values("Match Score (%)", ascending=False)
    results_df.insert(0, "Rank", range(1, len(results_df) + 1))

    # Qualitative assessment label — thresholds are tunable
    results_df["Assessment"] = results_df["Match Score (%)"].apply(_score_to_label)

    results_df = results_df.reset_index(drop=True)
    logger.info("Matching complete. Top score: %.1f%%", results_df["Match Score (%)"].iloc[0])

    return results_df


# ============================================================================
# SECTION 4: HELPERS
# ============================================================================

def _score_to_label(score: float) -> str:
    """
    Convert a numerical match score to a human-readable assessment label.

    Thresholds are deliberately conservative to avoid false positives.

    Parameters
    ----------
    score : float
        Match score as a percentage (0–100).

    Returns
    -------
    str
        One of: "Strong Match", "Good Match", "Partial Match", "Low Match".
    """
    if score >= 55:
        return "Strong Match"
    elif score >= 35:
        return "Good Match"
    elif score >= 20:
        return "Partial Match"
    else:
        return "Low Match"


def get_score_color(score: float) -> str:
    """
    Return an HTML hex colour code associated with the match quality.
    Used by the Streamlit UI to colour-code the results table.

    Parameters
    ----------
    score : float
        Match score as a percentage.

    Returns
    -------
    str
        CSS hex colour string (e.g. "#2ecc71").
    """
    if score >= 55:
        return "#2ecc71"   # green
    elif score >= 35:
        return "#f39c12"   # amber
    elif score >= 20:
        return "#e67e22"   # orange
    else:
        return "#e74c3c"   # red
